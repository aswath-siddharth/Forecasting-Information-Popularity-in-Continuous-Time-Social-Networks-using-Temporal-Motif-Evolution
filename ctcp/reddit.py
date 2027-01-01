"""Extract compact Reddit cascades for both windows from the raw subreddit JSON files, in one pass.

    python -m ctcp.reddit --data D:/reddit/data --out <dir>

Tree walk, user filter, ids and ordering follow ``reddit_benchmark/parser.py`` on
``casft-all-benchmarks``: comments by deleted/bot accounts are dropped and their replies
attach to the nearest valid ancestor. Counts are kept for both boundary conventions
(dt < T and dt <= T) so the cohort rule can be checked against the specification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SPECIAL = {"[deleted]", "[removed]", "automoderator", ""}
HORIZON, MAX_SEQ, MIN_OBS = 86400, 100, 10
EDGES = (3600, 7200, HORIZON)


def _valid(u) -> bool:
    return isinstance(u, str) and u.strip().lower() not in SPECIAL


def _uid(u: str) -> int:
    return int.from_bytes(hashlib.blake2b(u.encode("utf-8", "replace"), digest_size=8).digest(), "little", signed=True)


def _walk(comments, parent, t0, out):
    for c in comments:
        if not isinstance(c, dict):
            continue
        user, when, here = c.get("user"), c.get("time"), parent
        if _valid(user) and when is not None:
            try:
                dt = float(when) - t0
            except (TypeError, ValueError):
                dt = -1.0
            if dt >= 0.0:
                here = user.strip()
                if dt <= HORIZON:
                    out.append((dt, parent, here))
        replies = c.get("replies")
        if replies and isinstance(replies, list):
            _walk(replies, here, t0, out)


def parse_files(paths):
    sys.setrecursionlimit(20000)
    ids, pubs, counts, lens, src, dst, tim, bad = [], [], [], [], [], [], [], []
    posts_seen = 0
    for path in map(Path, paths):
        try:
            posts = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except Exception as e:  # reported by the caller, never silent
            bad.append(f"{path}: {type(e).__name__}")
            continue
        if not isinstance(posts, list):
            bad.append(f"{path}: not a list")
            continue
        for i, post in enumerate(posts):
            posts_seen += 1
            if not isinstance(post, dict) or not _valid(post.get("post_user")):
                continue
            try:
                t0 = float(post.get("post_time"))
            except (TypeError, ValueError):
                continue
            if not t0 > 0:
                continue
            root = post["post_user"].strip()
            ev = [(0.0, root, root)]
            if isinstance(post.get("comments"), list):
                _walk(post["comments"], root, t0, ev)
            t = np.array([e[0] for e in ev])
            if (t <= EDGES[1]).sum() < MIN_OBS:
                continue
            counts.append([int(f(t, w)) for w in EDGES for f in (lambda a, w: (a < w).sum(), lambda a, w: (a <= w).sum())])
            keep = [k for k in np.argsort(t, kind="stable")[:MAX_SEQ] if t[k] <= EDGES[1]]
            ids.append(f"{path.parent.name}/{path.stem}_{i}_{int(t0)}")
            pubs.append(t0)
            lens.append(len(keep))
            for k in keep:
                tim.append(ev[k][0]); src.append(_uid(ev[k][1])); dst.append(_uid(ev[k][2]))
    return (ids, np.array(pubs, np.float64), np.array(counts, np.int32).reshape(-1, 6), np.array(lens, np.int32),
            np.array(src, np.int64), np.array(dst, np.int64), np.array(tim, np.float64), bad, posts_seen)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--max-files", type=int, default=0)
    a = p.parse_args()
    t0 = time.time()
    files = sorted(str(f) for f in a.data.rglob("*.json"))
    files = files[:a.max_files] if a.max_files else files
    chunks = [files[i:i + 8] for i in range(0, len(files), 8)]
    parts, bad, posts = [], [], 0
    with ProcessPoolExecutor(a.workers) as pool:
        for n, r in enumerate(pool.map(parse_files, chunks), 1):
            parts.append(r[:7]); bad += r[7]; posts += r[8]
            if n % 50 == 0 or n == len(chunks):
                print(f"{n * 8}/{len(files)} files, {posts:,} posts, {sum(len(x[0]) for x in parts):,} kept, {time.time() - t0:.0f}s", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    cat = lambda k: np.concatenate([x[k] for x in parts])
    np.savez(a.out / "reddit_events.npz", cascade_id=np.array([c for x in parts for c in x[0]]),
             pub=cat(1), counts=cat(2), lens=cat(3), src=cat(4), dst=cat(5), time=cat(6))
    print(f"[done] files={len(files)} unreadable={len(bad)} {bad[:5]} posts={posts:,} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
