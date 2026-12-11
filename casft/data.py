"""Unified zero-leakage dataset preparation & tensor caching for CasFT.

Supports:
  - weibo   : 900s, 3600s, 7200s -> 86400s (Beijing daylight 08:00-18:59)
  - aps     : 1095d, 1825d       -> 7300d  (published < '1997-01-01')
  - twitter : 86400s, 172800s    -> 1296000s (15d)
  - reddit  : 900s, 3600s, 7200s -> 86400s (24h)

All datasets strictly sort cascades chronologically by publication timestamp before
splitting 70% Train / 15% Val / 15% Test, and construct the Global User Interaction
Graph SVD embeddings exclusively from Train cascades (zero data leakage).
"""

from __future__ import annotations

import datetime as dt
import io
import json
import math
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch

from .graph import global_embeddings, local_wavelet_embeddings

BEIJING_TZ = dt.timezone(dt.timedelta(hours=8))

DATASET_CONFIGS: Dict[str, Dict] = {
    "weibo": {
        "windows": [900, 3600, 7200],
        "prediction_horizon": 86400.0,
        "min_obs": 10,
        "max_obs": 1000,
    },
    "aps": {
        "windows": [1095, 1825],
        "prediction_horizon": 7300.0,
        "min_obs": 10,
        "max_obs": 1000,
    },
    "twitter": {
        "windows": [86400, 172800],
        "prediction_horizon": 1296000.0,
        "min_obs": 10,
        "max_obs": 1000,
    },
    "reddit": {
        "windows": [3600, 7200],
        "all_windows": [900, 3600, 7200],
        "prediction_horizon": 86400.0,
        "min_obs": 10,
        "max_obs": 1000,
    },
}


@dataclass
class CascadeRecord:
    cascade_id: str
    pub_key: object  # float timestamp or ISO date string for chronological sorting
    events: List[Tuple[List[str], float]]  # observed events (<= T_obs), sorted by time
    obs_count: int
    future_inc: float
    future_trend: List[float]


def _make_future_trend(fut_times: Sequence[float], obs_time: float, pred_time: float, interval_num: int) -> List[float]:
    if interval_num <= 0:
        return []
    span = max(float(pred_time) - float(obs_time), 1.0)
    counts = np.zeros(interval_num, dtype=np.float32)
    if fut_times:
        arr = np.asarray(fut_times, dtype=np.float64)
        bins = np.floor(((arr - float(obs_time)) / span) * interval_num).astype(np.int64)
        bins = np.clip(bins, 0, interval_num - 1)
        np.add.at(counts, bins, 1.0)
    # log2(count + 1) keeps trend scale commensurate with log2 popularity target
    return np.log2(counts + 1.0).tolist()


def _parse_weibo_hour_bj(pub_ts: float) -> int:
    return dt.datetime.fromtimestamp(pub_ts, tz=BEIJING_TZ).hour


def _iter_parquet_rows(
    dataset: str,
    root: Path,
    batch_size: int = 16384,
) -> Iterable[dict]:
    """Yield row dicts from local parquet files or `cascades.zip`."""
    candidates = {
        "twitter": [root / "twitter_data" / "twitter.parquet", root / "twitter.parquet"],
        "reddit": [root / "reddit_data" / "reddit.parquet", root / "reddit.parquet"],
        "aps": [root / "aps_data" / "aps.parquet", root / "aps.parquet"],
        "weibo": [root / "weibo_data" / "weibo.parquet", root / "weibo.parquet"],
    }[dataset]

    for p in candidates:
        if p.exists():
            pf = pq.ParquetFile(str(p))
            for batch in pf.iter_batches(batch_size=batch_size):
                cols = batch.to_pydict()
                n = len(cols["cascade_id"])
                for i in range(n):
                    yield {
                        "cascade_id": cols["cascade_id"][i],
                        "published": cols["published"][i],
                        "events": cols["events"][i],
                    }
            return

    zip_path = root / "cascades.zip"
    zip_member = f"cascades/{dataset}.parquet"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            if zip_member in zf.namelist():
                raw = zf.read(zip_member)
                pf = pq.ParquetFile(io.BytesIO(raw))
                for batch in pf.iter_batches(batch_size=batch_size):
                    cols = batch.to_pydict()
                    n = len(cols["cascade_id"])
                    for i in range(n):
                        yield {
                            "cascade_id": cols["cascade_id"][i],
                            "published": cols["published"][i],
                            "events": cols["events"][i],
                        }
                return

    raise FileNotFoundError(f"Could not find data source for '{dataset}' under {root}")


def _iter_weibo_txt(root: Path) -> Iterable[dict]:
    txt_path = root / "weibo_data" / "dataset_weibo.txt"
    if not txt_path.exists():
        return
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            cid = parts[0]
            pub_ts = float(parts[2])
            events = []
            for tok in parts[4].split():
                if ":" not in tok:
                    continue
                path_str, t_str = tok.rsplit(":", 1)
                events.append({"path": path_str.split("/"), "elapsed": float(t_str)})
            yield {"cascade_id": cid, "published": pub_ts, "events": events}


def load_raw_cascades(
    dataset: str,
    observation: float,
    root: Path | str = ".",
    interval_num: int = 10,
    max_seq: int = 100,
    max_cascades: int = 0,
) -> List[CascadeRecord]:
    """Load, filter, and chronologically sort cascades for any benchmark dataset."""
    root = Path(root)
    cfg = DATASET_CONFIGS[dataset]
    horizon = float(cfg["prediction_horizon"])
    min_obs = int(cfg["min_obs"])
    max_obs = int(cfg["max_obs"])
    obs = float(observation)

    if dataset == "weibo" and (root / "weibo_data" / "dataset_weibo.txt").exists():
        row_iter = _iter_weibo_txt(root)
    else:
        row_iter = _iter_parquet_rows(dataset, root)

    records: List[CascadeRecord] = []
    seen = 0
    for row in row_iter:
        seen += 1
        pub = row["published"]
        if dataset == "aps":
            pub_str = str(pub)
            if pub_str >= "1997-01-01":
                continue
            pub_key: object = pub_str
        elif dataset == "weibo":
            pub_ts = float(pub)
            hr = _parse_weibo_hour_bj(pub_ts)
            if hr < 8 or hr > 18:
                continue
            pub_key = pub_ts
        else:
            pub_key = float(pub)

        raw_events = row["events"] or []
        obs_events: List[Tuple[List[str], float]] = []
        fut_times: List[float] = []
        for ev in raw_events:
            t = float(ev["elapsed"])
            if t < 0.0:
                continue
            if t <= obs:
                p = [str(x) for x in ev["path"]]
                if p:
                    obs_events.append((p, t))
            elif t <= horizon:
                fut_times.append(t)

        obs_count = len(obs_events)
        if obs_count < min_obs or obs_count > max_obs:
            continue

        obs_events.sort(key=lambda x: x[1])
        obs_events_capped = obs_events[:max_seq]
        fut_inc = float(len(fut_times))
        trend = _make_future_trend(fut_times, obs, horizon, interval_num)

        records.append(
            CascadeRecord(
                cascade_id=str(row["cascade_id"]),
                pub_key=pub_key,
                events=obs_events_capped,
                obs_count=obs_count,
                future_inc=fut_inc,
                future_trend=trend,
            )
        )
        if max_cascades > 0 and len(records) >= max_cascades:
            break

    # Strictly chronological sort + stable cascade_id tie-breaker
    records.sort(key=lambda r: (r.pub_key, r.cascade_id))
    print(
        f"[CasFT Data] {dataset} obs={int(obs)} scanned={seen:,} kept={len(records):,}",
        flush=True,
    )
    return records


def _pack_split(
    records: List[CascadeRecord],
    local_list: List[torch.Tensor],
    time_list: List[torch.Tensor],
    node_index: Dict[str, int],
) -> Dict[str, object]:
    """Pack variable-length cascades into a compact CSR tensor dict."""
    offsets = [0]
    node_ids: List[int] = []
    event_times: List[torch.Tensor] = []
    local_chunks: List[torch.Tensor] = []
    labels = np.empty(len(records), dtype=np.float32)
    trends = np.empty((len(records), len(records[0].future_trend) if records else 0), dtype=np.float32)

    for i, (rec, loc_t, tm_t) in enumerate(zip(records, local_list, time_list)):
        n_ev = len(rec.events)
        for path, _ in rec.events:
            # Map node ID strictly via train-only vocab (+1 offset so 0 = UNK / OOV zero vector)
            nid = node_index.get(path[-1], -1) + 1
            node_ids.append(nid)
        offsets.append(offsets[-1] + n_ev)
        event_times.append(tm_t.to(torch.float32))
        local_chunks.append(loc_t.to(torch.float16))
        labels[i] = rec.future_inc
        if trends.shape[1] > 0:
            trends[i] = rec.future_trend

    return {
        "offsets": torch.tensor(offsets, dtype=torch.int64),
        "node_ids": torch.tensor(node_ids, dtype=torch.int32),
        "event_times": torch.cat(event_times, dim=0) if event_times else torch.empty(0, dtype=torch.float32),
        "local_emb": torch.cat(local_chunks, dim=0) if local_chunks else torch.empty(0, 40, dtype=torch.float16),
        "labels": torch.from_numpy(labels),
        "trends": torch.from_numpy(trends),
    }


def prepare_casft_cache(
    dataset: str,
    observation: int,
    root: Path | str = ".",
    cache_dir: Optional[Path | str] = None,
    interval_num: int = 10,
    max_seq: int = 100,
    local_dim: int = 40,
    global_dim: int = 40,
    wavelet_batch_size: int = 64,
    max_cascades: int = 0,
    force_rebuild: bool = False,
    device: Optional[torch.device] = None,
) -> Path:
    """Build (or reuse) cached `prepared_casft.pt` for a dataset + window."""
    root = Path(root)
    if cache_dir is None:
        cache_dir = root / "casft" / "cache" / f"{dataset}_{observation}"
    else:
        cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "prepared_casft.pt"
    meta_file = cache_dir / "meta.json"

    if cache_file.exists() and not force_rebuild and max_cascades == 0:
        return cache_file

    t0 = time.time()
    records = load_raw_cascades(
        dataset=dataset,
        observation=observation,
        root=root,
        interval_num=interval_num,
        max_seq=max_seq,
        max_cascades=max_cascades,
    )
    n_total = len(records)
    if n_total < 20:
        raise RuntimeError(f"Too few cascades ({n_total}) for {dataset} obs={observation}")

    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)
    train_rec = records[:n_train]
    val_rec = records[n_train : n_train + n_val]
    test_rec = records[n_train + n_val :]

    print(
        f"[CasFT Split] train={len(train_rec):,} val={len(val_rec):,} test={len(test_rec):,}",
        flush=True,
    )

    # 1) Global SVD embeddings STRICTLY on training cascades (row 0 = OOV/UNK zeros)
    node_index, global_vecs, graph_stats = global_embeddings(
        train_rec, dimension=global_dim, seed=0
    )
    global_table = np.zeros((global_vecs.shape[0] + 1, global_dim), dtype=np.float32)
    global_table[1:] = global_vecs

    # 2) Local GraphWave spectral signatures (intrinsic per-cascade topology, GPU batched)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loc_train, tm_train = local_wavelet_embeddings(
        train_rec, observation=observation, device=device, local_dim=local_dim, batch_size=wavelet_batch_size, max_seq=max_seq
    )
    loc_val, tm_val = local_wavelet_embeddings(
        val_rec, observation=observation, device=device, local_dim=local_dim, batch_size=wavelet_batch_size, max_seq=max_seq
    )
    loc_test, tm_test = local_wavelet_embeddings(
        test_rec, observation=observation, device=device, local_dim=local_dim, batch_size=wavelet_batch_size, max_seq=max_seq
    )

    payload = {
        "dataset": dataset,
        "observation": int(observation),
        "interval_num": int(interval_num),
        "max_seq": int(max_seq),
        "d_model": int(local_dim + global_dim),
        "global_table": torch.from_numpy(global_table),
        "train": _pack_split(train_rec, loc_train, tm_train, node_index),
        "val": _pack_split(val_rec, loc_val, tm_val, node_index),
        "test": _pack_split(test_rec, loc_test, tm_test, node_index),
        "meta": {
            "n_total": n_total,
            "n_train": len(train_rec),
            "n_val": len(val_rec),
            "n_test": len(test_rec),
            "graph_stats": graph_stats,
            "prep_seconds": round(time.time() - t0, 2),
        },
    }
    torch.save(payload, cache_file)
    meta_file.write_text(json.dumps(payload["meta"], indent=2), encoding="utf-8")
    print(f"[CasFT Cache] saved {cache_file} in {time.time() - t0:.1f}s", flush=True)
    return cache_file
