"""Canonical dataset contract and causal 15-D temporal-motif feature extractor.

Every plug-and-play dataset adapter emits ``RawCascade`` objects containing
chronological ``CanonicalEdge`` records. ``extract_causal_features_from_cascade``
then runs Pipeline W's exact streaming pre-insertion causal motif engine
(``CascadeGraph`` + ``detect_motifs``) so any dataset—Weibo, Twitter, APS,
Reddit, or a user-uploaded CSV—produces identical 15-D feature sequences.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from pipeline_w.weibo_parser import (
    FEATURE_DIM,
    FEATURE_NAMES,
    REACTIVATION_IDLE_SECONDS,
    CascadeGraph,
    ParsedCascade,
    detect_motifs,
)


@dataclass(frozen=True)
class CanonicalEdge:
    """Single directed propagation event ``src -> dst`` at relative time ``t`` (seconds)."""

    src: str
    dst: str
    t: float
    depth: int | None = None  # Optional ground-truth depth from path datasets


@dataclass
class RawCascade:
    """Dataset-agnostic representation of one information cascade."""

    cascade_id: str
    publish_time: int
    edges: list[CanonicalEdge]
    root_user: str | None = None
    observed_size_override: int | None = None
    total_horizon_override: int | None = None


@dataclass
class DatasetConfig:
    """Self-contained configuration for a plug-and-play cascade dataset."""

    name: str
    adapter: str
    source_path: str = ""
    enabled: bool = True
    description: str = ""
    observation_time: int = 900          # T_obs in seconds (e.g. 900 = 15m, 3600 = 1h)
    horizon_seconds: int = 24 * 3600     # Prediction horizon in seconds (default 24h)
    min_observed: int = 10               # Min observed events/nodes in window
    max_observed: int = 1000             # Max observed events/nodes in window
    target: str = "increment"            # "increment" (total - observed) or "total"
    splits: tuple[float, float, float] = (0.70, 0.15, 0.15)
    hour_filter: bool = False            # DeepHawkes Beijing 08:00-18:59 filter (Weibo only)
    reactivation_idle_seconds: float = REACTIVATION_IDLE_SECONDS
    download_url: str = ""               # Optional mirror URL for Colab/Cloud auto-fetch
    hf_repo_id: str = ""                 # Optional Hugging Face dataset repo id
    adapter_kwargs: dict[str, Any] = field(default_factory=dict)

    def cache_key(self) -> str:
        """Deterministic hash for caching Stage 1 extracted motif features."""
        payload = {
            "name": self.name,
            "adapter": self.adapter,
            "source_path": self.source_path,
            "observation_time": self.observation_time,
            "horizon_seconds": self.horizon_seconds,
            "min_observed": self.min_observed,
            "max_observed": self.max_observed,
            "hour_filter": self.hour_filter,
            "splits": list(self.splits),
            "adapter_kwargs": self.adapter_kwargs,
        }
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["splits"] = list(self.splits)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetConfig":
        d = dict(data)
        if "splits" in d and d["splits"] is not None:
            d["splits"] = tuple(float(x) for x in d["splits"])
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in d.items() if k in valid_fields}
        return cls(**filtered)


def extract_causal_features_from_cascade(
    cascade: RawCascade,
    observation_time: int,
    horizon_seconds: int,
    min_observed: int = 10,
    max_observed: int = 1000,
    reactivation_idle_seconds: float = REACTIVATION_IDLE_SECONDS,
) -> ParsedCascade | None:
    """Convert a ``RawCascade`` into Pipeline W's 15-D causal motif sequence.

    Evaluates all 5 motif indicators strictly on ``G_{t^-}`` *before* inserting
    edge ``u -> v`` to prevent any future lookahead leakage.
    """
    edges = sorted(cascade.edges, key=lambda e: e.t)

    observed_edges = [e for e in edges if e.t < observation_time]
    horizon_edges = [e for e in edges if e.t < horizon_seconds]

    # Count includes root node (+1) to match DeepHawkes/Weibo convention when not overridden.
    observed_size = (
        cascade.observed_size_override
        if cascade.observed_size_override is not None
        else len(observed_edges) + 1
    )
    total_horizon = (
        cascade.total_horizon_override
        if cascade.total_horizon_override is not None
        else len(horizon_edges) + 1
    )

    if observed_size < min_observed or observed_size > max_observed:
        return None
    if not observed_edges:
        return None

    graph = CascadeGraph()
    root_name = cascade.root_user or observed_edges[0].src
    root_id = graph.node_id(root_name)
    graph.node_depth[root_id] = 0
    graph.node_history[root_id] = [0.0]

    rows: list[list[float]] = []
    t_prev = 0.0

    for idx, edge in enumerate(observed_edges, start=1):
        u = graph.node_id(edge.src)
        v = graph.node_id(edge.dst)
        t_f = float(max(0.0, edge.t))

        if edge.depth is not None and edge.depth >= 1:
            v_depth = int(edge.depth)
            parent_depth = v_depth - 1
        else:
            parent_depth = graph.node_depth.get(u, 0)
            v_depth = parent_depth + 1

        motifs = detect_motifs(graph, u, v, parent_depth)

        history_u = graph.node_history.get(u)
        dt_motif = max(0.0, t_f - min(history_u)) if history_u else 0.0

        prior_v = [t for t in graph.node_history.get(v, []) if t < t_f]
        if prior_v:
            t_idle = max(0.0, t_f - max(prior_v))
            i_reactivate = 1.0 if t_idle > reactivation_idle_seconds else 0.0
        else:
            t_idle = t_f
            i_reactivate = 0.0

        parent_out_degree = float(len(graph.neighbors(u)))
        descendant_count = float(graph.descendant_counts.get(u, 0))

        graph.add_edge(u, v, t_f, v_depth)

        rows.append([
            *motifs,                        # 0-4: single, star, chain, dyad, cycle
            float(v_depth),                 # 5: tree_depth
            parent_out_degree,              # 6: parent_out_degree
            float(len(graph.node_to_id)),   # 7: node_count
            t_f,                            # 8: t_from_root
            i_reactivate,                   # 9: i_reactivate
            t_idle,                         # 10: t_idle
            descendant_count,               # 11: descendant_count
            dt_motif,                       # 12: dt_motif
            float(idx),                     # 13: cumulative_prior
            max(0.0, t_f - t_prev),         # 14: dt_edge
        ])
        t_prev = t_f

    if not rows:
        return None

    graph.build_csr()
    return ParsedCascade(
        cascade_id=str(cascade.cascade_id),
        publish_time=int(cascade.publish_time),
        features=np.asarray(rows, dtype=np.float32),
        observed_size=int(observed_size),
        total_24h=int(total_horizon),
        increment=max(0, int(total_horizon) - int(observed_size)),
    )


__all__ = [
    "CanonicalEdge",
    "DatasetConfig",
    "FEATURE_DIM",
    "FEATURE_NAMES",
    "ParsedCascade",
    "RawCascade",
    "extract_causal_features_from_cascade",
]
