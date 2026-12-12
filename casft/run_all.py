"""Multi-dataset, multi-window, 3-seed benchmark orchestrator for CasFT."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from .data import DATASET_CONFIGS
from .train import build_argparser, train_and_eval

DEFAULT_BENCHMARKS = [
    ("weibo", [900, 3600, 7200]),
    ("aps", [1095, 1825]),
    ("twitter", [86400, 172800]),
    ("reddit", [3600, 7200]),
]


def _aggregate_reports(root: Path, benchmarks: List[tuple[str, List[int]]], seeds: List[int]) -> Path:
    summary_rows: List[Dict] = []
    md_lines = [
        "# CasFT Multi-Dataset Benchmark Summary",
        "",
        f"Seeds: `{seeds}`",
        "",
        "| Dataset | Window | Seeds Done | MSLE_log2 (Mean +/- Std) | MSLE_ln | R2_log2 | PCC_log2 | MAE | Mean Wall Time (s) | Params |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for dataset, windows in benchmarks:
        for win in windows:
            reports = []
            for seed in seeds:
                rpath = root / "casft" / f"runs_{dataset}" / f"{dataset}_{win}" / f"seed_{seed}" / "casft_evaluation_report.json"
                if rpath.exists():
                    reports.append(json.loads(rpath.read_text(encoding="utf-8")))

            if not reports:
                continue

            msle2 = [r["test_metrics"]["MSLE_log2"] for r in reports]
            msle_ln = [r["test_metrics"]["MSLE_ln"] for r in reports]
            r2 = [r["test_metrics"]["R2_log2"] for r in reports]
            pcc = [r["test_metrics"]["PCC_log2"] for r in reports]
            mae = [r["test_metrics"]["MAE_count"] for r in reports]
            times = [r["wall_time_seconds"] for r in reports]
            params = reports[0]["trainable_params"]

            row = {
                "dataset": dataset,
                "window": win,
                "seeds_completed": [r["seed"] for r in reports],
                "msle_log2_mean": float(np.mean(msle2)),
                "msle_log2_std": float(np.std(msle2)),
                "msle_ln_mean": float(np.mean(msle_ln)),
                "r2_log2_mean": float(np.mean(r2)),
                "pcc_log2_mean": float(np.mean(pcc)),
                "mae_count_mean": float(np.mean(mae)),
                "mean_wall_time_seconds": float(np.mean(times)),
                "total_wall_time_seconds": float(np.sum(times)),
                "trainable_params": params,
            }
            summary_rows.append(row)
            md_lines.append(
                f"| {dataset} | {win} | {len(reports)}/{len(seeds)} | "
                f"{row['msle_log2_mean']:.4f} +/- {row['msle_log2_std']:.4f} | "
                f"{row['msle_ln_mean']:.4f} | {row['r2_log2_mean']:.4f} | "
                f"{row['pcc_log2_mean']:.4f} | {row['mae_count_mean']:.2f} | "
                f"{row['mean_wall_time_seconds']:.1f}s | {params:,} |"
            )

    summary_json = root / "casft" / "casft_all_summary.json"
    summary_md = root / "casft" / "CASFT_BENCHMARK_RESULTS.md"
    summary_json.write_text(json.dumps({"benchmarks": summary_rows}, indent=2), encoding="utf-8")
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[CasFT Summary] Wrote {summary_md} and {summary_json}", flush=True)
    return summary_md


def _run_git(root: Path, args: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(root), capture_output=True, text=True)


def _git_commit_local(root: Path, message: str, dataset_branch: str | None = None) -> bool:
    """Stage CasFT code/results and store them as a local commit (never pushes)."""
    status = _run_git(root, ["status", "--porcelain", "casft", "run_all_casft.py"])
    if status.returncode != 0 or not status.stdout.strip():
        return False

    add_proc = _run_git(root, ["add", "casft", "run_all_casft.py"])
    if add_proc.returncode != 0:
        print(f"  [Git Warn] git add failed: {add_proc.stderr.strip()}", flush=True)
        return False

    commit_proc = _run_git(root, ["commit", "-m", message])
    if commit_proc.returncode != 0:
        # Clean failure message without aborting benchmark loop
        msg = commit_proc.stderr.strip() or commit_proc.stdout.strip()
        if "nothing to commit" not in msg.lower():
            print(f"  [Git Warn] git commit failed: {msg}", flush=True)
        return False

    cur_branch = _run_git(root, ["rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()
    print(f"[Git Local] Committed to '{cur_branch}': {message}", flush=True)

    if dataset_branch and dataset_branch != cur_branch:
        br_proc = _run_git(root, ["branch", "-f", dataset_branch, "HEAD"])
        if br_proc.returncode == 0:
            print(f"[Git Local] Updated local branch '{dataset_branch}' -> HEAD", flush=True)
        else:
            print(f"  [Git Warn] could not update branch '{dataset_branch}': {br_proc.stderr.strip()}", flush=True)
    return True


def _git_push_results(root: Path, branches: List[str]) -> None:
    print(f"[Git] Pushing local branches {branches} to 'origin'...", flush=True)
    for branch in dict.fromkeys(branches):
        proc = _run_git(root, ["push", "-u", "origin", branch])
        print(f"  $ git push -u origin {branch} -> exit {proc.returncode}", flush=True)
        if proc.stdout.strip():
            print("   ", proc.stdout.strip(), flush=True)
        if proc.stderr.strip():
            print("   ", proc.stderr.strip(), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Run all CasFT benchmarks across Weibo, APS, Twitter, and Reddit.")
    p.add_argument("--root", default=".")
    p.add_argument("--datasets", nargs="+", default=["weibo", "aps", "twitter", "reddit"], choices=sorted(DATASET_CONFIGS.keys()))
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--include-reddit-900", action="store_true", help="Also run 900s (15m) window on Reddit.")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ode-solver", default="rk4", choices=["euler", "midpoint", "rk4", "dopri5"])
    p.add_argument("--diffusion-steps", type=int, default=100)
    p.add_argument("--sampling-timesteps", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-cascades", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-local-commit", action="store_true", help="Disable automatic per-run local git commits.")
    p.add_argument("--no-dataset-branches", action="store_true", help="Do not update per-dataset local branches (casft-<dataset>).")
    p.add_argument("--push", action="store_true", help="Push local branches to origin after all runs finish (off by default).")
    p.add_argument("--branch", default="casft-all-benchmarks")
    args = p.parse_args()

    root = Path(args.root).resolve()
    local_commit = not args.no_local_commit
    update_ds_branches = not args.no_dataset_branches

    # Ensure we are on args.branch if local commits are enabled
    if local_commit:
        cur_branch = _run_git(root, ["rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()
        if cur_branch and cur_branch != args.branch:
            chk = _run_git(root, ["checkout", args.branch])
            if chk.returncode != 0:
                _run_git(root, ["checkout", "-b", args.branch])

    benchmarks: List[tuple[str, List[int]]] = []
    for ds in args.datasets:
        if ds == "reddit" and args.include_reddit_900:
            wins = [900, 3600, 7200]
        else:
            wins = list(DATASET_CONFIGS[ds]["windows"])
        benchmarks.append((ds, wins))

    t0 = time.time()
    train_parser = build_argparser()
    touched_branches: List[str] = [args.branch]

    for dataset, windows in benchmarks:
        ds_branch = f"casft-{dataset}" if update_ds_branches else None
        for win in windows:
            for seed in args.seeds:
                t_args = train_parser.parse_args(
                    [
                        "--dataset", dataset,
                        "--window", str(win),
                        "--seed", str(seed),
                        "--root", str(root),
                        "--device", args.device,
                        "--epochs", str(args.epochs),
                        "--patience", str(args.patience),
                        "--batch-size", str(args.batch_size),
                        "--lr", str(args.lr),
                        "--ode-solver", args.ode_solver,
                        "--diffusion-steps", str(args.diffusion_steps),
                        "--sampling-timesteps", str(args.sampling_timesteps),
                        "--max-cascades", str(args.max_cascades),
                    ]
                    + (["--force"] if args.force else [])
                )
                train_and_eval(t_args)
                _aggregate_reports(root, benchmarks, args.seeds)
                if local_commit:
                    committed = _git_commit_local(
                        root,
                        f"results(casft): {dataset} obs={win} seed={seed}",
                        dataset_branch=ds_branch,
                    )
                    if committed and ds_branch:
                        touched_branches.append(ds_branch)

    if local_commit:
        _git_commit_local(root, "docs(casft): update aggregated benchmark summary")

    print(f"[CasFT All Done] Total elapsed wall time: {time.time() - t0:.1f}s", flush=True)
    if args.push:
        _git_push_results(root, touched_branches)
    else:
        print(
            f"[Git Local] Changes saved locally on {touched_branches}. Push later with:\n"
            f"  git push -u origin {' '.join(dict.fromkeys(touched_branches))}",
            flush=True,
        )


if __name__ == "__main__":
    main()
