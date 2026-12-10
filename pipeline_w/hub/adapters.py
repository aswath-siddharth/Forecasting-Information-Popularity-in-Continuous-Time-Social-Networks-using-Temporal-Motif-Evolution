"""Plug-and-play dataset adapter registry for Pipeline W (CasMotif).

Adding support for a new raw format is a single ``@register_adapter("name")``
class implementing ``iter_parsed(config) -> Iterator[ParsedCascade]``.
Most custom social-network datasets need zero Python code: just point
``adapter: "edge_list_csv"`` or ``"jsonl_cascades"`` at your file.
"""

from __future__ import annotations

import csv
import json
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Iterator, Type

import numpy as np

from pipeline_w.weibo_parser import ParsedCascade, parse_line

from .schema import CanonicalEdge, DatasetConfig, RawCascade, extract_causal_features_from_cascade

ADAPTER_REGISTRY: dict[str, Type["BaseDatasetAdapter"]] = {}


def register_adapter(name: str):
    """Decorator to register a plug-and-play dataset adapter."""

    def decorator(cls: Type["BaseDatasetAdapter"]) -> Type["BaseDatasetAdapter"]:
        ADAPTER_REGISTRY[name] = cls
        return cls

    return decorator


def get_adapter(name: str) -> "BaseDatasetAdapter":
    if name not in ADAPTER_REGISTRY:
        available = ", ".join(sorted(ADAPTER_REGISTRY))
        raise KeyError(f"Unknown dataset adapter '{name}'. Available: {available}")
    return ADAPTER_REGISTRY[name]()


class BaseDatasetAdapter(ABC):
    """Contract for converting any raw cascade dataset into ParsedCascade items."""

    @abstractmethod
    def iter_parsed(self, config: DatasetConfig) -> Iterator[ParsedCascade]:
        """Yield ``ParsedCascade`` objects ready for chronological splitting & saving."""


@register_adapter("weibo_paths")
class WeiboPathsAdapter(BaseDatasetAdapter):
    """DeepHawkes / CCGL propagation-path text format (Weibo, Twitter, APS).

    Each line is tab-separated:
        <cascade_id>\\t<root_user>\\t<publish_unixtime>\\t<n_nodes>\\t<u1/u2/...:t ...>
    Delegates directly to ``pipeline_w.weibo_parser.parse_line`` for exact
    protocol fidelity with published DeepHawkes / CasMotif benchmarks.
    """

    def iter_parsed(self, config: DatasetConfig) -> Iterator[ParsedCascade]:
        src = Path(config.source_path)
        if not src.exists():
            raise FileNotFoundError(
                f"Dataset source file not found: {src}\n"
                + (f"Download mirror: {config.download_url}" if config.download_url else "")
            )
        max_lines = config.adapter_kwargs.get("max_lines")
        with open(src, "r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh, start=1):
                if max_lines and idx > int(max_lines):
                    break
                parsed = parse_line(
                    line,
                    observation_time=config.observation_time,
                    horizon_seconds=config.horizon_seconds,
                    min_observed=config.min_observed,
                    max_observed=config.max_observed,
                    hour_filter=config.hour_filter,
                )
                if parsed is not None:
                    yield parsed


@register_adapter("edge_list_csv")
class EdgeListCSVAdapter(BaseDatasetAdapter):
    """Universal plug-and-play CSV/TSV edge-list adapter for ANY social network.

    Required columns (customizable via ``adapter_kwargs.columns``):
        cascade_id, src, dst, timestamp
    Optional columns:
        publish_time (defaults to earliest timestamp in cascade)
        total_popularity (if provided, overrides horizon edge count)
    """

    def iter_parsed(self, config: DatasetConfig) -> Iterator[ParsedCascade]:
        src = Path(config.source_path)
        if not src.exists():
            raise FileNotFoundError(f"CSV dataset not found: {src}")

        kwargs = config.adapter_kwargs
        cols = kwargs.get("columns", {})
        c_cid = cols.get("cascade_id", "cascade_id")
        c_src = cols.get("src", "src")
        c_dst = cols.get("dst", "dst")
        c_ts = cols.get("timestamp", "timestamp")
        c_pub = cols.get("publish_time", "publish_time")
        c_tot = cols.get("total_popularity", "total_popularity")
        delimiter = kwargs.get("delimiter", "\t" if src.suffix.lower() == ".tsv" else ",")
        time_scale = float(kwargs.get("time_scale_to_seconds", 1.0))
        relative_ts = bool(kwargs.get("relative_timestamps", False))

        grouped_edges: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
        pub_times: dict[str, int] = {}
        total_overrides: dict[str, int] = {}

        with open(src, "r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            if reader.fieldnames is None:
                return
            missing = [c for c in (c_cid, c_src, c_dst, c_ts) if c not in reader.fieldnames]
            if missing:
                raise ValueError(
                    f"CSV {src} is missing required columns {missing}. "
                    f"Found: {reader.fieldnames}. Map them via adapter_kwargs.columns."
                )
            for row in reader:
                cid = str(row[c_cid]).strip()
                u = str(row[c_src]).strip()
                v = str(row[c_dst]).strip()
                if not cid or not u or not v:
                    continue
                try:
                    ts = float(row[c_ts]) * time_scale
                except (ValueError, TypeError):
                    continue
                grouped_edges[cid].append((u, v, ts))

                if c_pub in row and row[c_pub] not in ("", None):
                    try:
                        pub_times[cid] = int(float(row[c_pub]))
                    except (ValueError, TypeError):
                        pass
                if c_tot in row and row[c_tot] not in ("", None):
                    try:
                        total_overrides[cid] = int(float(row[c_tot]))
                    except (ValueError, TypeError):
                        pass

        for cid, raw_edges in grouped_edges.items():
            raw_edges.sort(key=lambda x: x[2])
            min_ts = raw_edges[0][2]
            pub_t = pub_times.get(cid, int(min_ts))
            t0 = 0.0 if relative_ts else min_ts

            edges = [
                CanonicalEdge(src=u, dst=v, t=max(0.0, ts - t0))
                for u, v, ts in raw_edges
            ]
            cascade = RawCascade(
                cascade_id=cid,
                publish_time=pub_t,
                edges=edges,
                root_user=edges[0].src if edges else None,
                total_horizon_override=total_overrides.get(cid),
            )
            parsed = extract_causal_features_from_cascade(
                cascade,
                observation_time=config.observation_time,
                horizon_seconds=config.horizon_seconds,
                min_observed=config.min_observed,
                max_observed=config.max_observed,
                reactivation_idle_seconds=config.reactivation_idle_seconds,
            )
            if parsed is not None:
                yield parsed


@register_adapter("jsonl_cascades")
class JSONLCascadesAdapter(BaseDatasetAdapter):
    """Universal JSONL cascade stream adapter.

    One JSON object per line:
        {
          "cascade_id": "c_001",
          "publish_time": 1700000000,
          "edges": [["u0", "u1", 12.0], ["u1", "u2", 45.0]],
          "total_popularity": 120   // optional
        }
    """

    def iter_parsed(self, config: DatasetConfig) -> Iterator[ParsedCascade]:
        src = Path(config.source_path)
        if not src.exists():
            raise FileNotFoundError(f"JSONL dataset not found: {src}")

        time_scale = float(config.adapter_kwargs.get("time_scale_to_seconds", 1.0))
        with open(src, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                cid = str(obj["cascade_id"])
                pub_t = int(obj.get("publish_time", 0))
                edges = [
                    CanonicalEdge(
                        src=str(e[0]),
                        dst=str(e[1]),
                        t=float(e[2]) * time_scale,
                        depth=int(e[3]) if len(e) > 3 and e[3] is not None else None,
                    )
                    for e in obj.get("edges", [])
                ]
                tot_override = obj.get("total_popularity")
                cascade = RawCascade(
                    cascade_id=cid,
                    publish_time=pub_t,
                    edges=edges,
                    root_user=obj.get("root_user") or (edges[0].src if edges else None),
                    total_horizon_override=int(tot_override) if tot_override is not None else None,
                )
                parsed = extract_causal_features_from_cascade(
                    cascade,
                    observation_time=config.observation_time,
                    horizon_seconds=config.horizon_seconds,
                    min_observed=config.min_observed,
                    max_observed=config.max_observed,
                    reactivation_idle_seconds=config.reactivation_idle_seconds,
                )
                if parsed is not None:
                    yield parsed


@register_adapter("synthetic_demo")
class SyntheticDemoAdapter(BaseDatasetAdapter):
    """Built-in synthetic temporal-motif cascade generator (zero external data).

    Generates realistic social cascades where early structural motifs (broad
    star bursts, deep multi-hop chains, triadic closures) correlate with future
    24h popularity—ideal for instant Colab/HF Spaces demos and CI smoke tests.
    """

    def iter_parsed(self, config: DatasetConfig) -> Iterator[ParsedCascade]:
        n_cascades = int(config.adapter_kwargs.get("n_cascades", 400))
        seed = int(config.adapter_kwargs.get("seed", 42))
        rng = np.random.default_rng(seed)
        base_pub = 1_700_000_000

        for i in range(n_cascades):
            pub_t = base_pub + i * 60
            # Latent virality regime: organic (0), bursty hub (1), viral multi-hop (2)
            regime = int(rng.choice([0, 1, 2], p=[0.55, 0.30, 0.15]))
            n_obs_edges = int(rng.integers(
                max(config.min_observed, 10),
                min(config.max_observed, 25 if regime == 0 else (55 if regime == 1 else 95)),
            ))

            edges: list[CanonicalEdge] = []
            nodes = ["u0"]
            t_curr = 0.0
            step_scale = 28.0 if regime == 0 else (12.0 if regime == 1 else 5.0)

            for e_idx in range(n_obs_edges):
                t_curr += float(rng.exponential(step_scale))
                if t_curr >= config.observation_time:
                    t_curr = float(config.observation_time - 1e-3 * (n_obs_edges - e_idx))

                if regime == 0:
                    # Mostly shallow single/dyad interactions
                    src = "u0" if rng.random() < 0.65 else nodes[-1]
                    dst = f"u{e_idx + 1}" if rng.random() < 0.85 else nodes[0]
                elif regime == 1:
                    # Star broadcasts from hub + occasional dyads
                    src = "u0" if rng.random() < 0.55 else str(rng.choice(nodes[: min(5, len(nodes))]))
                    dst = f"u{e_idx + 1}"
                else:
                    # Deep chains + triadic cycles + star hubs
                    r = rng.random()
                    if r < 0.50:
                        src = nodes[-1]  # chain extension
                        dst = f"u{e_idx + 1}"
                    elif r < 0.80:
                        src = str(rng.choice(nodes[: min(4, len(nodes))]))  # hub star
                        dst = f"u{e_idx + 1}"
                    else:
                        src = nodes[-1]
                        dst = nodes[max(0, len(nodes) - 3)]  # cycle / dyad closure

                if dst not in nodes:
                    nodes.append(dst)
                edges.append(CanonicalEdge(src=src, dst=dst, t=t_curr))

            # Future 24h growth correlated with early regime + observed activity
            growth_mult = (
                float(rng.lognormal(mean=0.6, sigma=0.5))
                if regime == 0
                else (
                    float(rng.lognormal(mean=1.8, sigma=0.5))
                    if regime == 1
                    else float(rng.lognormal(mean=3.0, sigma=0.45))
                )
            )
            future_inc = max(0, int(round(n_obs_edges * growth_mult)))
            total_24h = (len(edges) + 1) + future_inc

            cascade = RawCascade(
                cascade_id=f"syn_{i:05d}",
                publish_time=pub_t,
                edges=edges,
                root_user="u0",
                total_horizon_override=total_24h,
            )
            parsed = extract_causal_features_from_cascade(
                cascade,
                observation_time=config.observation_time,
                horizon_seconds=config.horizon_seconds,
                min_observed=config.min_observed,
                max_observed=config.max_observed,
                reactivation_idle_seconds=config.reactivation_idle_seconds,
            )
            if parsed is not None:
                yield parsed
