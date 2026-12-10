#!/usr/bin/env python3
"""Controlled 3-seed ablation study runner for CasMotif on Twitter (1d) and APS (3y).

Runs all feature-group and architecture ablations across seeds [42, 43, 44] on CUDA,
preserving baseline checkpoints and writing all outputs under results/.
"""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class AblationSpec:
    ablation_id: str
    group: str
    label: str
    arch: str = "attention_gru"
    hidden_size: int = 64
    use_prior_gate: bool = True
    drop_cols: tuple[int, ...] = ()


ABLATIONS: tuple[AblationSpec, ...] = (
    # --- Feature-Group Ablations ---
    AblationSpec("full_15d", "feature", "Full 15D Baseline"),
    AblationSpec("wo_all_motifs_10d", "feature", "w/o All 5 Motifs (10D)", drop_cols=(0, 1, 2, 3, 4)),
    AblationSpec("lomo_broadcast_14d", "feature", "w/o motif_broadcast (0, 14D)", drop_cols=(0,)),
    AblationSpec("lomo_convergence_14d", "feature", "w/o motif_convergence (1, 14D)", drop_cols=(1,)),
    AblationSpec("lomo_seq_or_ff_14d", "feature", "w/o motif_seq_or_ff (2, 14D)", drop_cols=(2,)),
    AblationSpec("lomo_coadoption_14d", "feature", "w/o motif_coadoption_4node (3, 14D)", drop_cols=(3,)),
    AblationSpec("lomo_mutual_14d", "feature", "w/o motif_mutual (4, 14D)", drop_cols=(4,)),
    AblationSpec("wo_structural_10d", "feature", "w/o Structural (5,6,7,11,13; 10D)", drop_cols=(5, 6, 7, 11, 13)),
    AblationSpec("wo_temporal_10d", "feature", "w/o Temporal (8,9,10,12,14; 10D)", drop_cols=(8, 9, 10, 12, 14)),
    AblationSpec("wo_i_reactivate_14d", "feature", "w/o i_reactivate (9, 14D)", drop_cols=(9,)),
    AblationSpec("wo_t_idle_14d", "feature", "w/o t_idle (10, 14D)", drop_cols=(10,)),
    AblationSpec("wo_dormancy_13d", "feature", "w/o Dormancy (9,10; 13D)", drop_cols=(9, 10)),
    # --- Architecture Ablations ---
    AblationSpec("bigru_mean", "arch", "BiGRU + Masked Mean Pool", arch="bigru_mean"),
    AblationSpec("bigru_max", "arch", "BiGRU + Masked Max Pool", arch="bigru_max"),
    AblationSpec("uni_gru_h64_last", "arch", "Uni-GRU (h=64) + Last Hidden", arch="uni_gru_last", hidden_size=64),
    AblationSpec("uni_gru_h64_attn", "arch", "Uni-GRU (h=64) + Attention", arch="uni_gru_attn", hidden_size=64),
    AblationSpec("uni_gru_h128_last", "arch", "Uni-GRU (h=128) + Last Hidden", arch="uni_gru_last", hidden_size=128),
    AblationSpec("uni_gru_h128_attn", "arch", "Uni-GRU (h=128) + Attention", arch="uni_gru_attn", hidden_size=128),
    AblationSpec("wo_prior_gate", "arch", "w/o Prior Gate (no z_prior)", arch="attention_gru", use_prior_gate=False),
    AblationSpec("mean_pool", "arch", "Seq-Free Mean Pool (15D)", arch="mean_pool", use_prior_gate=False),
    AblationSpec("max_pool", "arch", "Seq-Free Max Pool (15D)", arch="max_pool", use_prior_gate=False),
)


def verify_dataset_15d(data_dir: Path, prefix: str) -> None:
    for split in ("train", "val", "test"):
        p = data_dir / f"{prefix}_{split}.npz"
        if not p.exists():
            raise FileNotFoundError(f"Missing parsed split: {p}")
        with np.load(p, allow_pickle=True) as d:
            x_shape = d["X_flat"].shape
            if x_shape[1] != 15:
                raise ValueError(f"{p} has {x_shape[1]} features, expected 15")
            if "z_prior" not in d:
                raise ValueError(f"{p} missing z_prior array (re-parse with latest 15D parser)")


def summarize_ablation(spec: AblationSpec, per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    metric_keys = ("MSLE_log2", "R2_log2", "PCC_log2", "MAE_count", "MedAE_count")
    summary_metrics: dict[str, dict[str, float]] = {}
    for k in metric_keys:
        vals = [float(r["metrics"][k]) for r in per_seed]
        summary_metrics[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    gate_vals = [r["metrics"].get("prior_gate") for r in per_seed if r["metrics"].get("prior_gate") is not None]
    if gate_vals:
        prior_gate_summary: dict[str, float] | None = {
            "mean": float(np.mean(gate_vals)),
            "std": float(np.std(gate_vals)),
        }
    else:
        prior_gate_summary = None

    train_times = [float(r["timing"]["train_wall_seconds"]) for r in per_seed]
    infer_times = [float(r["timing"]["test_inference_seconds"]) for r in per_seed]

    return {
        "ablation_id": spec.ablation_id,
        "group": spec.group,
        "label": spec.label,
        "arch": spec.arch,
        "hidden_size": spec.hidden_size,
        "use_prior_gate": spec.use_prior_gate,
        "drop_cols": list(spec.drop_cols),
        "parameters": int(per_seed[0]["parameters"]),
        "metrics": summary_metrics,
        "prior_gate": prior_gate_summary,
        "timing": {
            "train_wall_seconds": {"mean": float(np.mean(train_times)), "std": float(np.std(train_times))},
            "test_inference_seconds": {"mean": float(np.mean(infer_times)), "std": float(np.std(infer_times))},
        },
        "per_seed": {f"s{r['seed']}": r for r in per_seed},
    }


def run_dataset_ablations(
    dataset: str,
    data_dir: Path,
    results_dir: Path,
    seeds: list[int],
    device: str,
    force: bool,
    only_ids: set[str] | None = None,
) -> dict[str, Any]:
    if dataset == "twitter":
        from twitter_benchmark.train_casmotif import train_casmotif as train_fn
        prefix = "twitter"
        obs_arg_key = "observation_time"
        obs_val = 86400
    elif dataset == "aps":
        from aps_benchmark.train_casmotif import train_casmotif as train_fn
        prefix = "aps"
        obs_arg_key = "observation_days"
        obs_val = 1095
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    verify_dataset_15d(data_dir, prefix)
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_path = results_dir / "ablation_summary.json"
    all_summaries: dict[str, Any] = {}
    if summary_path.exists() and not force:
        all_summaries = json.loads(summary_path.read_text(encoding="utf-8"))

    for spec in ABLATIONS:
        if only_ids is not None and spec.ablation_id not in only_ids:
            continue
        per_seed: list[dict[str, Any]] = []
        for s in seeds:
            run_dir = results_dir / spec.ablation_id / f"s{s}"
            report_file = run_dir / "casmotif_evaluation_report.json"
            if not force and report_file.exists():
                print(f"[{dataset}] Reusing {spec.ablation_id} s{s}", flush=True)
                rep = json.loads(report_file.read_text(encoding="utf-8"))
            else:
                kwargs: dict[str, Any] = {
                    "data_dir": data_dir,
                    "output_dir": run_dir,
                    obs_arg_key: obs_val,
                    "batch_size": 64,
                    "lr": 1e-3,
                    "weight_decay": 1e-4,
                    "patience": 3,
                    "early_stop": 8,
                    "epochs": 60,
                    "seed": s,
                    "device_name": device,
                    "drop_cols": spec.drop_cols,
                    "arch": spec.arch,
                    "hidden_size": spec.hidden_size,
                    "attention_dim": 64,
                    "dropout": 0.3,
                    "use_prior_gate": spec.use_prior_gate,
                }
                rep = train_fn(**kwargs)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            per_seed.append(rep)

        all_summaries[spec.ablation_id] = summarize_ablation(spec, per_seed)
        summary_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")

    return all_summaries


def main() -> None:
    p = argparse.ArgumentParser(description="Run 3-seed CasMotif ablations for Twitter (1d) and APS (3y).")
    p.add_argument("--datasets", nargs="+", default=["twitter", "aps"], choices=["twitter", "aps"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--device", default="cuda")
    p.add_argument("--twitter-data-dir", type=Path, default=Path("twitter_data/processed_86400"))
    p.add_argument("--aps-data-dir", type=Path, default=Path("aps_data/processed_1095"))
    p.add_argument("--results-root", type=Path, default=Path("results"))
    p.add_argument("--only", nargs="*", default=None, help="Optional subset of ablation_id values to run.")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested (--device cuda) but torch.cuda.is_available() is False!")

    only_ids = set(args.only) if args.only else None

    for ds in args.datasets:
        if ds == "twitter":
            run_dataset_ablations(
                dataset="twitter",
                data_dir=args.twitter_data_dir,
                results_dir=args.results_root / "twitter_86400_ablation",
                seeds=args.seeds,
                device=args.device,
                force=args.force,
                only_ids=only_ids,
            )
        elif ds == "aps":
            run_dataset_ablations(
                dataset="aps",
                data_dir=args.aps_data_dir,
                results_dir=args.results_root / "aps_1095_ablation",
                seeds=args.seeds,
                device=args.device,
                force=args.force,
                only_ids=only_ids,
            )


if __name__ == "__main__":
    main()
