"""Cohort selection, interaction stream and per-batch index tables for CTCP.

Cohort rules are identical to the other baselines (see ``casft/data.py`` on
``casft-all-benchmarks``): events with ``0 <= t <= T_obs`` are observed, events with
``T_obs < t <= T_pred`` are the label, cascades need 10..1000 observed events, and the
split is a strict chronological 70/15/15 by (publication time, cascade id).

CTCP consumes one global, time-ordered stream of (src, dst, cascade, time) interactions
in fixed batches of 50. Nothing is shuffled, so every index needed by a batch can be
computed once here and reused by every epoch and every seed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numba as nb
import numpy as np
import pyarrow.parquet as pq

DAY = 86400
CONFIGS = {
    # unit: length of CTCP's internal time unit, in the dataset's own elapsed unit (upstream config.json)
    "weibo": {"windows": [900, 3600, 7200], "horizon": 86400, "unit": 3600},
    "aps": {"windows": [1095, 1825], "horizon": 7300, "unit": 365},
    "twitter": {"windows": [DAY, 2 * DAY], "horizon": 15 * DAY, "unit": DAY},
    "reddit": {"windows": [3600, 7200], "horizon": 86400, "unit": 3600},
}
# (train, val, test) from the benchmark specification
EXPECTED = {
    ("weibo", 900): (16519, 3539, 3541), ("weibo", 3600): (29531, 6328, 6329),
    ("weibo", 7200): (35403, 7586, 7587), ("aps", 1095): (18588, 3983, 3984),
    ("aps", 1825): (32101, 6879, 6880), ("twitter", DAY): (13765, 2949, 2951),
    ("twitter", 2 * DAY): (17217, 3689, 3690), ("reddit", 3600): (172438, 36951, 36951),
    ("reddit", 7200): (354746, 76017, 76018),
}
MIN_OBS, MAX_OBS, MAX_SEQ, BATCH = 10, 1000, 100, 50


def _publication(dataset: str, published: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (integer publication time in the elapsed unit, eligibility mask)."""
    if dataset == "aps":
        epoch = dt.date(1970, 1, 1).toordinal()
        pub = np.array([dt.date.fromisoformat(p).toordinal() - epoch for p in published], dtype=np.int64)
        return pub, np.array([p < "1997-01-01" for p in published])
    pub = np.array([int(float(p)) for p in published], dtype=np.int64)
    if dataset == "weibo":
        hour = (pub + 8 * 3600) // 3600 % 24
        return pub, (hour >= 8) & (hour <= 18)
    return pub, np.ones(len(pub), dtype=bool)


def load_reddit(window: int, root: Path) -> dict:
    """Cohort from ``reddit_events.npz`` (see ``ctcp/reddit.py``), same rules and keys as ``load_cohort``."""
    z = np.load(root / "reddit_events.npz")
    counts, ids, pub = z["counts"], z["cascade_id"], z["pub"].astype(np.int64)
    seen = counts[:, {3600: 1, 7200: 3}[window]]  # events with dt <= window
    ok = np.flatnonzero((seen >= MIN_OBS) & (seen <= MAX_OBS))
    ok = ok[np.lexsort((ids[ok], pub[ok]))]
    start = np.concatenate([[0], np.cumsum(z["lens"])])[ok]
    n = np.minimum(seen[ok], MAX_SEQ).astype(np.int64)  # stored time-sorted, so the window is a prefix
    take = np.repeat(start - np.concatenate([[0], np.cumsum(n)[:-1]]), n) + np.arange(n.sum())
    tim = z["time"][take]
    assert tim.max() <= window
    return {"cascade_id": ids[ok], "pub": pub[ok], "label": (counts[ok, 5] - seen[ok]).astype(np.float32),
            "count": n, "src": z["src"][take], "dst": z["dst"][take], "time": tim.astype(np.int64)}


def load_cohort(dataset: str, window: int, root: Path) -> dict:
    """Stream the parquet file and keep the first MAX_SEQ observed interactions per eligible cascade."""
    if dataset == "reddit":
        return load_reddit(window, root)
    horizon = CONFIGS[dataset]["horizon"]
    ids, pubs, labels, counts = [], [], [], []
    srcs, dsts, times = [], [], []
    for batch in pq.ParquetFile(root / f"{dataset}.parquet").iter_batches(
            batch_size=8192, columns=["cascade_id", "published", "events"], use_threads=False):
        pub, ok = _publication(dataset, batch.column("published").to_pylist())
        cid = batch.column("cascade_id").to_pylist()
        events = batch.column("events")
        eo = events.offsets.to_numpy()
        flat = events.values
        paths, elapsed = flat.field("path"), flat.field("elapsed").to_numpy()
        po, nodes = paths.offsets.to_numpy(), paths.values.to_numpy()
        # An event's interaction is (parent -> adopter); the root post itself is a self-loop.
        end = po[1:]
        plen = np.diff(po)
        dst = nodes[end - 1]
        src = nodes[np.where(plen > 1, end - 2, end - 1)]
        for i in np.flatnonzero(ok):
            lo, hi = eo[i], eo[i + 1]
            t = elapsed[lo:hi]
            seen = np.flatnonzero((t >= 0) & (t <= window))
            if not MIN_OBS <= len(seen) <= MAX_OBS:
                continue
            keep = lo + seen[np.argsort(t[seen], kind="stable")[:MAX_SEQ]]
            ids.append(cid[i])
            pubs.append(pub[i])
            labels.append(int(((t > window) & (t <= horizon)).sum()))
            counts.append(len(keep))
            srcs.append(src[keep])
            dsts.append(dst[keep])
            times.append(elapsed[keep])
    order = sorted(range(len(ids)), key=lambda i: (pubs[i], ids[i]))
    pick = lambda xs: np.concatenate([xs[i] for i in order])
    return {
        "cascade_id": np.array([ids[i] for i in order]),
        "pub": np.array(pubs, dtype=np.int64)[order],
        "label": np.array(labels, dtype=np.float32)[order],
        "count": np.array(counts, dtype=np.int64)[order],
        "src": pick(srcs), "dst": pick(dsts), "time": pick(times),
    }


@nb.njit(cache=True)
def _build_graphs(off, src, dst, tim, n_out, e_out):
    """Port of upstream ``Cascade.insert``/``get_graph`` for every cascade.

    Returns node user-ids, node/edge offsets, edges (parent, child, time) without
    self-loops, and the longest path length (number of propagation levels - 1).
    """
    C = len(off) - 1
    node_user = np.empty(n_out, np.int64)
    eu = np.empty(e_out, np.int32); ev = np.empty(e_out, np.int32); et = np.empty(e_out, np.float32)
    noff = np.zeros(C + 1, np.int64); eoff = np.zeros(C + 1, np.int64)
    depth = np.zeros(C, np.int32)
    n = 0; e = 0
    for c in range(C):
        base = n; ebase = e
        local = nb.typed.Dict.empty(nb.int64, nb.int64)
        ntime = np.empty(2 * (off[c + 1] - off[c]), np.float64)
        for k in range(off[c], off[c + 1]):
            u, v, t = src[k], dst[k], tim[k]
            if v in local:
                if u not in local:
                    continue
                if ntime[local[u]] >= ntime[local[v]]:
                    continue
            for x in (u, v):
                if x not in local:
                    local[x] = len(local)
                    ntime[local[x]] = t
                    node_user[n] = x
                    n += 1
            if u != v:
                eu[e] = local[u]; ev[e] = local[v]; et[e] = t
                e += 1
        lvl = np.zeros(n - base, np.int32)
        changed = True
        while changed:
            changed = False
            for k in range(ebase, e):
                if lvl[ev[k]] < lvl[eu[k]] + 1:
                    lvl[ev[k]] = lvl[eu[k]] + 1
                    changed = True
        depth[c] = lvl.max()
        noff[c + 1] = n; eoff[c + 1] = e
    return node_user[:n], noff, eu[:e], ev[:e], et[:e], eoff, depth


@nb.njit(cache=True)
def _user_time_gaps(src, dst, tim, n_users, bs):
    """Time since each user's last interaction, with the clock advanced once per batch (as upstream)."""
    clock = np.zeros(n_users, np.float64)
    gap = np.zeros((2, len(tim)), np.float32)
    for lo in range(0, len(tim), bs):
        hi = min(lo + bs, len(tim))
        for k in range(lo, hi):
            gap[0, k] = tim[k] - clock[src[k]]
            gap[1, k] = tim[k] - clock[dst[k]]
        for k in range(lo, hi):
            clock[src[k]] = max(clock[src[k]], tim[k])
            clock[dst[k]] = max(clock[dst[k]], tim[k])
    return gap


def _role_slots(ids: np.ndarray, pad: int):
    """Per batch: unique ids (padded), slot of each interaction, mean-aggregation weight."""
    nb_ = (len(ids) + BATCH - 1) // BATCH
    uniq = np.full((nb_, BATCH), pad, np.int64)
    slot = np.zeros((nb_, BATCH), np.int64)
    weight = np.zeros((nb_, BATCH), np.float32)
    for b in range(nb_):
        s = slice(b * BATCH, min((b + 1) * BATCH, len(ids)))
        u, inv, cnt = np.unique(ids[s], return_inverse=True, return_counts=True)
        m = len(inv)
        uniq[b, :len(u)] = u
        slot[b, :m] = inv
        weight[b, :m] = 1.0 / cnt[inv]
    return uniq, slot, weight


def build(dataset: str, window: int, root: Path, cache: Path, force: bool = False) -> Path:
    out = cache / f"{dataset}_{window}.npz"
    if out.exists() and not force:
        return out
    t0 = time.time()
    unit = float(CONFIGS[dataset]["unit"])
    co = load_cohort(dataset, window, root)
    C = len(co["count"])
    n_train, n_val = int(0.70 * C), int(0.15 * C)
    split = np.full(C, 3, np.int8)
    split[:n_train] = 1
    split[n_train:n_train + n_val] = 2
    sizes = (n_train, n_val, C - n_train - n_val)

    off = np.concatenate([[0], np.cumsum(co["count"])])
    cas = np.repeat(np.arange(C), co["count"])
    # Users of training cascades get the lowest ids: only those rows ever receive gradients.
    raw = np.concatenate([co["src"], co["dst"]])
    is_train = np.tile(cas < n_train, 2)
    uid, inv = np.unique(raw, return_inverse=True)
    in_train = np.zeros(len(uid), bool)
    in_train[inv[is_train]] = True
    rank = np.empty(len(uid), np.int64)
    rank[np.argsort(~in_train, kind="stable")] = np.arange(len(uid))
    inv = rank[inv]
    src, dst = inv[:len(cas)], inv[len(cas):]
    U = len(uid)

    rel = (co["time"] / unit).astype(np.float32)
    pub0 = co["pub"].min()
    abs_int = (co["pub"] - pub0)[cas] + co["time"]
    node_user, noff, eu, ev, et, eoff, depth = _build_graphs(
        off, src, dst, co["time"].astype(np.float64), 2 * len(cas), len(cas))
    et = et / np.float32(unit)

    order = np.lexsort((np.arange(len(cas)), abs_int))
    is_last = np.zeros(len(cas), bool)
    is_last[off[1:] - 1] = True
    s_abs = (abs_int[order] / unit).astype(np.float32)
    s_src, s_dst, s_cas = src[order], dst[order], cas[order]

    # One state table: [src-role users][dst-role users][cascades][always-zero row][scratch row]
    def compact(x):
        u = np.unique(x)
        m = np.full(U, -1, np.int64)
        m[u] = np.arange(len(u))
        return m, len(u)
    src_row, n_src = compact(src)
    dst_row, n_dst = compact(dst)
    zero = n_src + n_dst + C
    scratch = zero + 1
    dst_row = np.where(dst_row >= 0, dst_row + n_src, zero)
    src_row = np.where(src_row >= 0, src_row, zero)
    roles = [src_row[s_src], dst_row[s_dst], n_src + n_dst + s_cas]
    slots = [_role_slots(r, scratch) for r in roles]
    nb_ = slots[0][0].shape[0]
    pad = nb_ * BATCH - len(s_abs)
    padded = lambda x, v: np.concatenate([x, np.full(pad, v, x.dtype)]).reshape(nb_, BATCH)

    s_pub = ((co["pub"] - pub0) / unit).astype(np.float32)[s_cas]
    # Gaps are taken in double precision: Reddit spans 14 years, where float32 hours are only good to
    # 28 s. Upstream subtracts float32 times; on the other datasets the difference is negligible.
    exact = abs_int[order] / unit
    gaps = [*_user_time_gaps(s_src, s_dst, exact, U, BATCH), (co["time"][order] / unit).astype(np.float32)]
    pos = np.flatnonzero(is_last[order])  # stream position at which each cascade is predicted
    data = dict(
        read=np.stack([padded(r, scratch) for r in roles], 1).astype(np.int32),
        uniq=np.stack([s[0] for s in slots], 1).astype(np.int32),
        slot=(np.stack([s[1] for s in slots], 1) + np.arange(3)[None, :, None] * BATCH).astype(np.int32),
        weight=np.stack([s[2] for s in slots], 1),
        gap=np.stack([padded(g, 0.0) for g in gaps], 1),
        tgt_pos=pos, tgt_cas=s_cas[pos],
        off=off, seq_user=dst.astype(np.int32), seq_time=rel,
        noff=noff, node_user=node_user.astype(np.int32), eoff=eoff, eu=eu, ev=ev, et=et, depth=depth,
        src_row=src_row.astype(np.int32), dst_row=dst_row.astype(np.int32),
        first_abs=np.array([abs_int[o] / unit for o in off[:-1]], np.float32),
        s_src=s_src.astype(np.int32), s_dst=s_dst.astype(np.int32), s_cas=s_cas.astype(np.int32),
        s_abs=s_abs, s_pub=s_pub,
        label=co["label"], split=split, cascade_id=co["cascade_id"], pub=co["pub"],
    )
    meta = dict(dataset=dataset, window=window, unit=unit, users=U, train_users=int(in_train.sum()),
                cascades=C, interactions=len(cas), batches=nb_, state_rows=scratch + 1, zero_row=zero,
                split=sizes, expected=EXPECTED[(dataset, window)], observe=window / unit,
                max_global_time=float(abs_int.max() / unit), mean_seq=float(co["count"].mean()),
                max_depth=int(depth.max()), median_label=float(np.median(co["label"])))
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(out, meta=json.dumps(meta), **data)
    meta["prep_seconds"] = round(time.time() - t0, 1)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(CONFIGS))
    p.add_argument("--window", type=int, required=True)
    p.add_argument("--root", type=Path, default=Path("cascades"))
    p.add_argument("--cache", type=Path, default=Path("ctcp/cache"))
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    build(a.dataset, a.window, a.root, a.cache, a.force)
