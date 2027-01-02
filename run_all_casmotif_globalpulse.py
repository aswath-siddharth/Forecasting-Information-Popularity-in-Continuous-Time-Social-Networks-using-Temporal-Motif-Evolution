"""Single-command 3-seed benchmark runner for CasMotif (OptA + GlobalPulse, +98 params).

Covers all datasets and all benchmark windows previously evaluated:
  - Sina Weibo : 900s (15m), 3600s (1h), 7200s (2h) -> 24h
  - APS        : 1095d (3y), 1825d (5y)             -> 20y
  - Twitter    : 86400s (1d), 172800s (2d)          -> 15d
  - Reddit     : 900s (15m), 3600s (1h), 7200s (2h) -> 24h

Usage:
  python run_all_casmotif_globalpulse.py
  python run_all_casmotif_globalpulse.py --dry-run
  python run_all_casmotif_globalpulse.py --skip-15m
  python run_all_casmotif_globalpulse.py --datasets twitter aps --seeds 42 43 44

Automatically:
  1. Builds missing OptA caches (with Milo5 + dt_parent + z_prior) under `casmotif_gp_cache/`
     and reuses `reddit_benchmark/cache/casmotif_<window>/` for Reddit.
  2. Skips already-completed `(dataset, window, seed)` runs (resume-safe unless `--force`).
  3. Commits results LOCALLY to `casmotif-globalpulse` after each window (NEVER pushes).
  4. Writes `results_globalpulse/GLOBALPULSE_BENCHMARK_RESULTS.md` and JSON summary.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent

DEFAULT_BENCHMARKS: list[tuple[str, list[int]]] = [
    ("weibo", [900, 3600, 7200]),
    ("aps", [1095, 1825]),
    ("twitter", [86400, 172800]),
    ("reddit", [900, 3600, 7200]),
]

# Reference MSLE_log2 means (from origin/casmotif-all-benchmarks & origin/ctcp-all-benchmarks)
REF_BASE = {
    ("weibo", 900): 2.4494, ("weibo", 3600): 1.9446, ("weibo", 7200): 1.8086,
    ("aps", 1095): 1.2773, ("aps", 1825): 1.1963,
    ("twitter", 86400): 3.0450, ("twitter", 172800): 2.6150,
    ("reddit", 900): 0.5725, ("reddit", 3600): 0.6224, ("reddit", 7200): 0.7136,
}
REF_OPTA = {
    ("weibo", 3600): 1.9503, ("weibo", 7200): 1.8243,
    ("aps", 1095): 1.1898, ("aps", 1825): 1.1618,
    ("twitter", 86400): 2.9353, ("twitter", 172800): 2.6365,
    ("reddit", 3600): 0.6215, ("reddit", 7200): 0.7144,
}
REF_CTCP = {
    ("weibo", 900): 2.587, ("weibo", 3600): 2.215, ("weibo", 7200): 2.235,
    ("aps", 1095): 1.224, ("aps", 1825): 1.294,
    ("twitter", 86400): 1.892, ("twitter", 172800): 1.946,
    ("reddit", 3600): 0.637,
}

EXPECTED_SPLITS = {
    ("weibo", 900): (16519, 3539, 3541),
    ("weibo", 3600): (29531, 6328, 6329),
    ("weibo", 7200): (35403, 7586, 7587),
    ("aps", 1095): (18588, 3983, 3984),
    ("aps", 1825): (32101, 6879, 6880),
    ("twitter", 86400): (13765, 2949, 2951),
    ("twitter", 172800): (17217, 3689, 3690),
    ("reddit", 900): (23485, 5032, 5034),
    ("reddit", 3600): (172362, 36934, 36936),
    ("reddit", 7200): (354746, 76017, 76018),
}


def _cache_dir(dataset: str, window: int) -> Path:
    if dataset == "reddit":
        return ROOT / "reddit_benchmark" / "cache" / f"casmotif_{window}"
    return ROOT / "casmotif_gp_cache" / f"{dataset}_{window}"


def _cache_ready(dataset: str, window: int) -> bool:
    cdir = _cache_dir(dataset, window)
    req = [cdir / f"{dataset}_{sp}.npz" for sp in ("train", "val", "test")]
    if not all(p.exists() for p in req):
        return False
    if dataset == "reddit":
        return True
    # Ensure OptA cache actually contains z_prior
    with np.load(req[0], allow_pickle=True) as z:
        return "z_prior" in z.files


def _build_cache_cmd(dataset: str, window: int) -> list[str]:
    py = sys.executable
    cdir = _cache_dir(dataset, window)
    if dataset == "weibo":
        src = ROOT / "weibo_data" / "dataset_weibo.txt"
        return [py, "-m", "casmotif.weibo_parser", "--input", str(src), "--output-dir", str(cdir), "--observation-time", str(window)]
    if dataset == "aps":
        aps_pq = ROOT / "aps_data" / "aps.parquet"
        src = aps_pq if aps_pq.exists() else (ROOT / "cascades.zip")
        return [py, "-m", "aps_benchmark.parser", "--input", str(src), "--output-dir", str(cdir), "--observation-time", str(window)]
    if dataset == "twitter":
        tw_pq = ROOT / "twitter_data" / "twitter.parquet"
        src = tw_pq if tw_pq.exists() else (ROOT / "cascades.zip")
        return [py, "-m", "twitter_benchmark.parser", "--input", str(src), "--output-dir", str(cdir), "--observation-time", str(window)]
    if dataset == "reddit":
        return [py, "-m", "reddit_benchmark.parser", "--data-dir", "data", "--cache-root", "reddit_benchmark/cache", "--observation-time", str(window)]
    raise ValueError(f"Unknown dataset: {dataset}")


def _aggregate_reports(benchmarks: list[tuple[str, list[int]]], seeds: list[int]) -> Path:
    rows = []
    md = [
        "# CasMotif (OptA + GlobalPulse) Multi-Dataset Benchmark Summary",
        "",
        f"Seeds: `{seeds}` · Metric: `MSLE_log2` ↓ (`mean ± pop. std`, `ddof=0`)",
        "",
        "| Dataset | Window | Done | OptA+GP (`MSLE_log2`) | OptA Ref | Base Ref | CTCP Ref | `PCC` | `R²` | `Bias²` | `p_gate` | `g_gate` | Mean Time | Params | Splits |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for ds, wins in benchmarks:
        for w in wins:
            reps = []
            for s in seeds:
                rp = ROOT / "results_globalpulse" / f"{ds}_{w}" / f"s{s}" / "casmotif_gp_evaluation_report.json"
                if rp.exists():
                    reps.append(json.loads(rp.read_text(encoding="utf-8")))
            if not reps:
                continue
            ms = [r["test_metrics"]["MSLE_log2"] for r in reps]
            pccs = [r["test_metrics"]["PCC_log2"] for r in reps]
            r2s = [r["test_metrics"]["R2_log2"] for r in reps]
            b2s = [r["test_metrics"]["Bias2_log2"] for r in reps]
            pgs = [r["prior_gate"] for r in reps if r.get("prior_gate") is not None]
            ggs = [r["global_gate"] for r in reps if r.get("global_gate") is not None]
            ts = [r["wall_time_seconds"] for r in reps]
            sc = reps[0]["split_counts"]
            sp_tuple = (sc["train"], sc["val"], sc["test"])
            exp = EXPECTED_SPLITS.get((ds, w))
            sp_str = f"{sc['train']}/{sc['val']}/{sc['test']}" + ("" if exp is None or sp_tuple == exp else f" (exp {exp})")
            params = reps[0]["trainable_params"]

            row = {
                "dataset": ds, "window": w,
                "seeds_completed": [r["seed"] for r in reps],
                "msle_log2_mean": float(np.mean(ms)), "msle_log2_std": float(np.std(ms)),
                "pcc_mean": float(np.mean(pccs)), "r2_mean": float(np.mean(r2s)),
                "bias2_mean": float(np.mean(b2s)),
                "prior_gate_mean": float(np.mean(pgs)) if pgs else None,
                "global_gate_mean": float(np.mean(ggs)) if ggs else None,
                "mean_wall_seconds": float(np.mean(ts)),
                "total_wall_seconds": float(np.sum(ts)),
                "trainable_params": params,
                "split_counts": sc,
            }
            rows.append(row)
            fmt_ref = lambda d: f"{d[(ds, w)]:.4f}" if (ds, w) in d else "—"
            pg_s = f"{row['prior_gate_mean']:.4f}" if row["prior_gate_mean"] is not None else "—"
            gg_s = f"{row['global_gate_mean']:.4f}" if row["global_gate_mean"] is not None else "—"
            md.append(
                f"| {ds} | {w} | {len(reps)}/{len(seeds)} | "
                f"**{row['msle_log2_mean']:.4f} ± {row['msle_log2_std']:.4f}** | "
                f"{fmt_ref(REF_OPTA)} | {fmt_ref(REF_BASE)} | {fmt_ref(REF_CTCP)} | "
                f"{row['pcc_mean']:.4f} | {row['r2_mean']:.4f} | {row['bias2_mean']:.4f} | "
                f"{pg_s} | {gg_s} | {row['mean_wall_seconds']:.1f}s | {params:,} | {sp_str} |"
            )

    out_dir = ROOT / "results_globalpulse"
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "GLOBALPULSE_BENCHMARK_RESULTS.md"
    json_path = out_dir / "globalpulse_all_summary.json"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps({"benchmarks": rows}, indent=2), encoding="utf-8")
    print(f"[Summary] Wrote {md_path} and {json_path}", flush=True)
    return md_path


def _git_commit_local(message: str) -> None:
    """Commit results locally on the current branch (NEVER pushes)."""
    st = subprocess.run(["git", "status", "--porcelain", "results_globalpulse"], cwd=ROOT, capture_output=True, text=True)
    if st.returncode != 0 or not st.stdout.strip():
        return
    subprocess.run(["git", "add", "results_globalpulse"], cwd=ROOT, check=False)
    cm = subprocess.run(["git", "commit", "-m", message], cwd=ROOT, capture_output=True, text=True)
    if cm.returncode == 0:
        br = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        print(f"[Git Local] Committed on '{br}': {message}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Run 3-seed CasMotif OptA + GlobalPulse across all datasets and windows.")
    p.add_argument("--datasets", nargs="+", choices=["weibo", "aps", "twitter", "reddit"], default=None)
    p.add_argument("--windows", type=int, nargs="+", default=None, help="Optional filter of observation windows.")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--skip-15m", action="store_true", help="Skip 900s (15m) windows on Weibo and Reddit (run 8 core tracks only).")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--early-stop", type=int, default=8)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true", help="Re-run even if evaluation report already exists.")
    p.add_argument("--rebuild-cache", action="store_true", help="Force rebuild of non-Reddit OptA caches.")
    p.add_argument("--no-local-commit", action="store_true", help="Skip automatic local git commits.")
    p.add_argument("--dry-run", action="store_true", help="Print plan without building caches or training.")
    args = p.parse_args()

    benchmarks = []
    for ds, wins in DEFAULT_BENCHMARKS:
        if args.datasets and ds not in args.datasets:
            continue
        sel = [w for w in wins if (not args.skip_15m or w != 900) and (not args.windows or w in args.windows)]
        if sel:
            benchmarks.append((ds, sel))

    total_runs = sum(len(w) * len(args.seeds) for _, w in benchmarks)
    print("=" * 76)
    print(f" CasMotif (OptA + GlobalPulse) BENCHMARK SUITE | {len(benchmarks)} datasets | {total_runs} runs")
    print("=" * 76)
    for ds, wins in benchmarks:
        for w in wins:
            ready = _cache_ready(ds, w)
            done = sum(
                (ROOT / "results_globalpulse" / f"{ds}_{w}" / f"s{s}" / "casmotif_gp_evaluation_report.json").exists()
                for s in args.seeds
            )
            print(f"  {ds:8s} w={w:6d} | cache={'READY' if ready else 'BUILD'} -> {_cache_dir(ds, w).relative_to(ROOT)} | done={done}/{len(args.seeds)}")
    if args.dry_run:
        print("\n[Dry Run] No caches built and no training executed.")
        return

    t_all = time.time()
    py = sys.executable
    for ds, wins in benchmarks:
        for w in wins:
            cdir = _cache_dir(ds, w)
            if (args.rebuild_cache and ds != "reddit") or not _cache_ready(ds, w):
                cmd = _build_cache_cmd(ds, w)
                print(f"\n[Cache Build] {' '.join(cmd)}", flush=True)
                rc = subprocess.run(cmd, cwd=ROOT).returncode
                if rc != 0:
                    raise SystemExit(f"Cache build failed for {ds} w={w} (exit {rc})")

            ran_any = False
            for s in args.seeds:
                out_dir = ROOT / "results_globalpulse" / f"{ds}_{w}" / f"s{s}"
                rep_file = out_dir / "casmotif_gp_evaluation_report.json"
                if rep_file.exists() and not args.force:
                    print(f"• Skip {ds} w={w} s={s} (already done)", flush=True)
                    continue
                cmd = [
                    py, "-m", "casmotif.train_globalpulse",
                    "--dataset", ds,
                    "--window", str(w),
                    "--data-dir", str(cdir),
                    "--output-dir", str(out_dir),
                    "--epochs", str(args.epochs),
                    "--early-stop", str(args.early_stop),
                    "--patience", str(args.patience),
                    "--batch-size", str(args.batch_size),
                    "--lr", str(args.lr),
                    "--weight-decay", str(args.weight_decay),
                    "--seed", str(s),
                    "--device", args.device,
                ]
                if args.force:
                    cmd.append("--force")
                rc = subprocess.run(cmd, cwd=ROOT).returncode
                if rc != 0:
                    raise SystemExit(f"Training failed for {ds} w={w} s={s} (exit {rc})")
                ran_any = True

            # Rebuild summary after every window (uses ALL default tracks so partial runs never wipe full summary)
            _aggregate_reports(DEFAULT_BENCHMARKS, sorted(set([42, 43, 44, *args.seeds])))
            if ran_any and not args.no_local_commit:
                _git_commit_local(f"results(globalpulse): {ds} w={w} seeds={args.seeds}")

    elapsed = time.time() - t_all
    print(f"\n[All Done] Total wall time: {elapsed / 60:.1f} min ({elapsed:.1f}s)")
    print("Note: All commits are LOCAL ONLY on this branch. Push manually when ready.")


if __name__ == "__main__":
    main()
