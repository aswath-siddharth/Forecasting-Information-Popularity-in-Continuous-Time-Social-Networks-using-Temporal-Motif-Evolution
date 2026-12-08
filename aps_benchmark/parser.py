"""Parse APS citation cascades into per-event temporal motif features for CasMotif
and raw diffusion paths for DeepHawkes.

Protocol specification (APS Citation Cascade Benchmark):
  - Observation window: T_obs in {1095 days (3 years), 1825 days (5 years)}
  - Prediction horizon: T_pred = 7300 days (20 years post-publication)
  - Target: Future increment Delta P = R_{20y} - R_{T_obs}, log2(Delta P + 1)
  - Pre-1997 cutoff: published < '1997-01-01' (ensures un-truncated 20-year horizon)
  - Filtering: 10 <= N(T_obs) <= 1,000 early citations
  - Split: Strictly chronological by publication date t_0 (70% train / 15% val / 15% test)
"""

from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

# 15 Causal Motif Features
FEATURE_NAMES = (
    "motif_broadcast",         # 0: 021D Out-star
    "motif_convergence",       # 1: 021U In-star
    "motif_seq_or_ff",         # 2: 021C + 030T (excluding 030C cycle witnesses)
    "motif_coadoption_4node",  # 3: 4-node Bi-parallel (Diamond) + Bi-fan
    "motif_mutual",            # 4: 111D, 111U, 120U, 201 reciprocal/mutual triads
    "tree_depth",          # 5
    "parent_out_degree",   # 6
    "node_count",          # 7
    "t_from_root",         # 8
    "i_reactivate",        # 9
    "t_idle",              # 10
    "descendant_count",    # 11
    "dt_parent",           # 12
    "cumulative_prior",    # 13
    "dt_edge",             # 14
)
FEATURE_DIM = len(FEATURE_NAMES)
UNBOUNDED_COLS = (5, 6, 7, 8, 10, 11, 12, 13, 14)
REACTIVATION_IDLE_DAYS = 365.0  # 1 year in citation dynamics
CHAIN_DEPTH_THRESHOLD = 3


@dataclass
class CitationGraph:
    """Directed citation graph for causal motif detection."""

    node_to_id: dict[str, int] = field(default_factory=dict)
    adj: dict[int, list[int]] = field(default_factory=dict)
    adj_out: dict[int, set[int]] = field(default_factory=dict)
    adj_in: dict[int, set[int]] = field(default_factory=dict)
    edge_set: set[tuple[int, int]] = field(default_factory=set)
    edge_time: dict[tuple[int, int], float] = field(default_factory=dict)
    node_history: dict[int, list[float]] = field(default_factory=dict)
    node_depth: dict[int, int] = field(default_factory=dict)
    parent_map: dict[int, int] = field(default_factory=dict)
    descendant_counts: dict[int, int] = field(default_factory=dict)

    def node_id(self, name: str) -> int:
        nid = self.node_to_id.get(name)
        if nid is None:
            nid = len(self.node_to_id)
            self.node_to_id[name] = nid
            self.adj[nid] = []
            self.adj_out[nid] = set()
            self.adj_in[nid] = set()
        return nid

    def neighbors(self, nid: int) -> list[int]:
        return self.adj.get(nid, [])

    def add_edge(self, u: int, v: int, t: float, v_depth: int) -> None:
        self.adj.setdefault(u, []).append(v)
        if u != v and (u, v) not in self.edge_set:
            self.adj_out.setdefault(u, set()).add(v)
            self.adj_in.setdefault(v, set()).add(u)
            self.edge_time[(u, v)] = t
        self.edge_set.add((u, v))
        self.node_history.setdefault(v, []).append(t)

        if v not in self.node_depth or v_depth < self.node_depth[v]:
            self.node_depth[v] = v_depth
        self.node_depth.setdefault(u, max(0, v_depth - 1))

        if u != v and v not in self.parent_map:
            self.parent_map[v] = u

        curr: int | None = u
        visited: set[int] = set()
        while curr is not None and curr not in visited:
            visited.add(curr)
            self.descendant_counts[curr] = self.descendant_counts.get(curr, 0) + 1
            curr = self.parent_map.get(curr)


def detect_motifs(graph: CitationGraph, u: int, v: int, parent_depth: int) -> list[float]:
    out_u = graph.adj_out.get(u, set())
    in_u = graph.adj_in.get(u, set())
    out_v = graph.adj_out.get(v, set())
    in_v = graph.adj_in.get(v, set())

    other_out_u = out_u - {v}
    other_in_u = in_u - {v}
    other_out_v = out_v - {u}
    other_in_v = in_v - {u}

    is_broadcast = 1.0 if len(other_out_u) >= 1 else 0.0
    is_convergence = 1.0 if len(other_in_v) >= 1 else 0.0
    is_seq_or_ff = 1.0 if (
        bool(other_in_u - out_v)
        or bool(other_out_v - in_u)
        or bool(other_out_u & other_in_v)
    ) else 0.0

    bip_bottom = bool(other_in_u) and bool(other_in_v) and any(
        (other_in_u & graph.adj_in.get(u2, set())) for u2 in other_in_v
    )
    bip_top = bool(other_out_u) and bool(other_out_v) and any(
        (other_out_v & graph.adj_out.get(c, set())) for c in other_out_u
    )
    is_bifan = bool(other_out_u) and bool(other_in_v) and any(
        (other_in_v & graph.adj_in.get(v2, set())) for v2 in other_out_u
    )
    is_coadoption_4node = 1.0 if (bip_bottom or bip_top or is_bifan) else 0.0

    is_mutual = 1.0 if (
        (v, u) in graph.edge_set
        or bool(out_u & in_u)
        or bool(out_v & in_v)
    ) else 0.0

    return [is_broadcast, is_convergence, is_seq_or_ff, is_coadoption_4node, is_mutual]


def motif_completion_time(
    graph: CitationGraph, u: int, v: int, t_f: float, motifs: list[float]
) -> float:
    """Minimum completion span (t_f - t_start) across all motif groups that fired."""
    if not any(motifs):
        return 0.0
    et = graph.edge_time
    out_u = graph.adj_out.get(u, set())
    in_u = graph.adj_in.get(u, set())
    out_v = graph.adj_out.get(v, set())
    in_v = graph.adj_in.get(v, set())
    other_out_u = out_u - {v}
    other_in_u = in_u - {v}
    other_out_v = out_v - {u}
    other_in_v = in_v - {u}

    spans: list[float] = []
    if motifs[0] and other_out_u:
        spans.append(t_f - max(et[(u, c)] for c in other_out_u))
    if motifs[1] and other_in_v:
        spans.append(t_f - max(et[(u2, v)] for u2 in other_in_v))
    if motifs[2]:
        for w in (other_in_u - out_v):
            spans.append(t_f - et[(w, u)])
        for w in (other_out_v - in_u):
            spans.append(t_f - et[(v, w)])
        for w in (other_out_u & other_in_v):
            spans.append(t_f - min(et[(u, w)], et[(w, v)]))
    if motifs[3]:
        for u2 in other_in_v:
            for w in (other_in_u & graph.adj_in.get(u2, set())):
                spans.append(t_f - min(et[(w, u)], et[(w, u2)], et[(u2, v)]))
        for c in other_out_u:
            for d in (other_out_v & graph.adj_out.get(c, set())):
                spans.append(t_f - min(et[(u, c)], et[(c, d)], et[(v, d)]))
        for v2 in other_out_u:
            for u2 in (other_in_v & graph.adj_in.get(v2, set())):
                spans.append(t_f - min(et[(u, v2)], et[(u2, v)], et[(u2, v2)]))
    if motifs[4]:
        if u != v and (v, u) in et:
            spans.append(t_f - et[(v, u)])
        for x in (out_u & in_u):
            spans.append(t_f - min(et[(u, x)], et[(x, u)]))
        for x in (out_v & in_v):
            spans.append(t_f - min(et[(v, x)], et[(x, v)]))

    return max(0.0, min(spans)) if spans else 0.0


@dataclass
class ParsedAPSCascade:
    cascade_id: str
    publish_time: str          # 'YYYY-MM-DD'
    features: np.ndarray       # [K, 15]
    raw_paths: list[list[str]] # diffusion paths for DeepHawkes
    raw_times: list[float]     # event timestamps (days) for DeepHawkes
    observed_size: int
    total_20y: int
    increment: int             # Delta P = max(0, total_20y - observed_size)
    z_prior: list[float] | None = None


def parse_single_cascade(
    row: dict,
    observation_days: int,
    horizon_days: int,
    min_observed: int,
    max_observed: int,
) -> ParsedAPSCascade | None:
    pub_str = str(row["published"])
    if pub_str >= "1997-01-01":
        return None

    events = row["events"]
    observed_events = [e for e in events if e["elapsed"] <= observation_days]
    n_obs = len(observed_events)
    if n_obs < min_observed or n_obs > max_observed:
        return None

    total_20y = sum(1 for e in events if e["elapsed"] <= horizon_days)
    observed_events.sort(key=lambda it: it["elapsed"])

    graph = CitationGraph()
    root_id = graph.node_id("-1")
    graph.node_depth[root_id] = 0

    rows: list[list[float]] = []
    raw_paths: list[list[str]] = []
    raw_times: list[float] = []
    t_prev = 0.0

    for idx, e in enumerate(observed_events):
        path = [str(x) for x in e["path"]]
        t_f = float(e["elapsed"])
        raw_paths.append(path)
        raw_times.append(t_f)

        src_name = path[-2] if len(path) >= 2 else "-1"
        dst_name = path[-1]

        u = graph.node_id(src_name)
        v = graph.node_id(dst_name)
        v_depth = len(path) - 1
        parent_depth = v_depth - 1

        motifs = detect_motifs(graph, u, v, parent_depth)
        history_u = graph.node_history.get(u, [])
        dt_parent = (t_f - min(history_u)) if history_u else 0.0

        prior_v = [t for t in graph.node_history.get(v, []) if t < t_f]
        if prior_v:
            t_idle = t_f - max(prior_v)
            i_reactivate = 1.0 if t_idle > REACTIVATION_IDLE_DAYS else 0.0
        else:
            t_idle = t_f
            i_reactivate = 0.0

        parent_out_degree = float(len(graph.neighbors(u)))
        descendant_count = float(graph.descendant_counts.get(u, 0))

        graph.add_edge(u, v, t_f, v_depth)

        rows.append([
            *motifs,
            float(v_depth),
            parent_out_degree,
            float(len(graph.node_to_id)),
            t_f,
            i_reactivate,
            t_idle,
            descendant_count,
            dt_parent,
            float(idx),
            t_f - t_prev,
        ])
        t_prev = t_f

    if not rows:
        return None

    return ParsedAPSCascade(
        cascade_id=str(row["cascade_id"]),
        publish_time=pub_str,
        features=np.asarray(rows, dtype=np.float32),
        raw_paths=raw_paths,
        raw_times=raw_times,
        observed_size=n_obs,
        total_20y=total_20y,
        increment=max(0, total_20y - n_obs),
    )


def save_npz(path: Path, cascades: list[ParsedAPSCascade]) -> None:
    lengths = np.asarray([len(c.features) for c in cascades], dtype=np.int32)
    offsets = np.zeros(len(cascades) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    flat_feat = np.concatenate([c.features for c in cascades], axis=0) if cascades else np.zeros((0, FEATURE_DIM), dtype=np.float32)

    np.savez_compressed(
        path,
        X_flat=flat_feat.astype(np.float32),
        offsets=offsets,
        y_increment=np.asarray([c.increment for c in cascades], dtype=np.float32),
        y_total=np.asarray([c.total_20y for c in cascades], dtype=np.float32),
        observed_size=np.asarray([c.observed_size for c in cascades], dtype=np.int32),
        publish_time=np.asarray([c.publish_time for c in cascades], dtype=object),
        cascade_id=np.asarray([c.cascade_id for c in cascades], dtype=object),
        feature_names=np.asarray(FEATURE_NAMES, dtype=object),
        z_prior=np.asarray([c.z_prior if c.z_prior is not None else [0.0, 0.0, 0.0] for c in cascades], dtype=np.float32),
    )


def save_raw_paths_json(path: Path, cascades: list[ParsedAPSCascade]) -> None:
    data = {
        c.cascade_id: {
            "paths": c.raw_paths,
            "times": c.raw_times,
            "y_increment": c.increment,
            "publish_time": c.publish_time,
        }
        for c in cascades
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def parse_aps_dataset(
    input_path: Path,
    output_dir: Path,
    observation_days: int = 1095,
    horizon_days: int = 7300,
    min_observed: int = 10,
    max_observed: int = 1000,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    years_obs = observation_days // 365
    print(f"• Loading APS dataset from {input_path} (T_obs={observation_days}d [{years_obs}y], T_pred={horizon_days}d [20y])...", flush=True)

    if input_path.suffix == ".zip":
        with zipfile.ZipFile(input_path) as z:
            f = io.BytesIO(z.read("cascades/aps.parquet"))
            pf = pq.ParquetFile(f)
    else:
        pf = pq.ParquetFile(input_path)

    parsed_cascades: list[ParsedAPSCascade] = []
    total_scanned = 0

    for batch in pf.iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            total_scanned += 1
            c = parse_single_cascade(
                row,
                observation_days=observation_days,
                horizon_days=horizon_days,
                min_observed=min_observed,
                max_observed=max_observed,
            )
            if c is not None:
                parsed_cascades.append(c)

        if total_scanned % 50000 == 0:
            print(f"  Scanned {total_scanned:,}/{pf.metadata.num_rows:,} cascades | Kept {len(parsed_cascades):,}...", flush=True)

    print(f"• Filtering complete: kept {len(parsed_cascades):,} cascades from {total_scanned:,} ({time.time()-t0:.1f}s)", flush=True)

    # Strictly chronological sort by publish date t_0
    parsed_cascades.sort(key=lambda c: (c.publish_time, c.cascade_id))

    n_total = len(parsed_cascades)
    n_train = int(n_total * 0.70)
    n_val = int(n_total * 0.15)
    n_test = n_total - n_train - n_val

    splits = {
        "train": parsed_cascades[:n_train],
        "val": parsed_cascades[n_train : n_train + n_val],
        "test": parsed_cascades[n_train + n_val :],
    }

    # Build train-only cascade-level parent_global_prior summaries (zero leakage)
    import math
    from collections import Counter
    train_parent_prior: Counter[str] = Counter()
    for c in splits["train"]:
        for p in c.raw_paths:
            src_name = p[-2] if len(p) >= 2 else "-1"
            train_parent_prior[src_name] += 1
    for split_list in splits.values():
        for c in split_list:
            parents = [p[-2] if len(p) >= 2 else "-1" for p in c.raw_paths]
            vals = [math.log1p(train_parent_prior.get(p, 0)) for p in parents]
            seen = [1.0 if p in train_parent_prior else 0.0 for p in parents]
            c.z_prior = [
                float(sum(vals) / len(vals)),
                float(max(vals)),
                float(sum(seen) / len(seen)),
            ]

    print(f"• Chronological Splits: Train={n_train:,} (70%), Val={n_val:,} (15%), Test={n_test:,} (15%)")
    for s_name, s_data in splits.items():
        npz_p = output_dir / f"aps_{s_name}.npz"
        raw_p = output_dir / f"raw_paths_{s_name}.json"
        save_npz(npz_p, s_data)
        save_raw_paths_json(raw_p, s_data)
        print(f"  Saved {s_name:<5} -> {npz_p.name} ({len(s_data):,} cascades) & {raw_p.name}")

    summary = {
        "dataset": "aps",
        "observation_time_days": observation_days,
        "prediction_horizon_days": horizon_days,
        "pre_1997_cutoff": "published < '1997-01-01'",
        "min_observed": min_observed,
        "max_observed": max_observed,
        "total_filtered_cascades": n_total,
        "split_counts": {"train": n_train, "val": n_val, "test": n_test},
        "target_definition": f"Delta P = max(0, R_{horizon_days}d - R_{observation_days}d)",
        "chronological_ranges": {
            "train": [splits["train"][0].publish_time, splits["train"][-1].publish_time] if splits["train"] else [],
            "val": [splits["val"][0].publish_time, splits["val"][-1].publish_time] if splits["val"] else [],
            "test": [splits["test"][0].publish_time, splits["test"][-1].publish_time] if splits["test"] else [],
        },
    }
    (output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"• Summary written to {output_dir / 'split_summary.json'}\n", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Parse APS dataset for CasMotif and DeepHawkes benchmarks.")
    p.add_argument("--input", type=Path, default=Path("cascades.zip"), help="Path to aps.parquet or cascades.zip")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for processed splits")
    p.add_argument("--observation-time", type=int, default=1095, help="Observation window in days (1095 for 3y, 1825 for 5y)")
    p.add_argument("--horizon-days", type=int, default=7300, help="Prediction horizon in days (7300 for 20y)")
    p.add_argument("--min-observed", type=int, default=10)
    p.add_argument("--max-observed", type=int, default=1000)
    args = p.parse_args()

    parse_aps_dataset(
        input_path=args.input,
        output_dir=args.output_dir,
        observation_days=args.observation_time,
        horizon_days=args.horizon_days,
        min_observed=args.min_observed,
        max_observed=args.max_observed,
    )


if __name__ == "__main__":
    main()
