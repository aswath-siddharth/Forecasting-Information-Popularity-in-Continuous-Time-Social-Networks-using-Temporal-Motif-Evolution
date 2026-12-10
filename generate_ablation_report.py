#!/usr/bin/env python3
"""Aggregate 3-seed CasMotif ablation reports and emit Markdown summary tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


ORDERED_FEATURE_IDS = [
    "full_15d",
    "wo_all_motifs_10d",
    "lomo_broadcast_14d",
    "lomo_convergence_14d",
    "lomo_seq_or_ff_14d",
    "lomo_coadoption_14d",
    "lomo_mutual_14d",
    "wo_structural_10d",
    "wo_temporal_10d",
    "wo_i_reactivate_14d",
    "wo_t_idle_14d",
    "wo_dormancy_13d",
]

ORDERED_ARCH_IDS = [
    "full_15d",
    "bigru_mean",
    "bigru_max",
    "uni_gru_h64_last",
    "uni_gru_h64_attn",
    "uni_gru_h128_last",
    "uni_gru_h128_attn",
    "wo_prior_gate",
    "mean_pool",
    "max_pool",
]


def fmt_ms(d: dict[str, float], prec: int = 4) -> str:
    return f"{d['mean']:.{prec}f} ± {d['std']:.{prec}f}"


def fmt_delta(val: float, prec: int = 4) -> str:
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.{prec}f}"


def paired_p_vs_baseline(base_dir: Path, abl_dir: Path, seeds: list[int]) -> float | None:
    base_errs = []
    abl_errs = []
    for s in seeds:
        bp = base_dir / f"s{s}" / "test_predictions.npz"
        ap = abl_dir / f"s{s}" / "test_predictions.npz"
        if not bp.exists() or not ap.exists():
            return None
        db = np.load(bp, allow_pickle=True)
        da = np.load(ap, allow_pickle=True)
        if not np.array_equal(db["cascade_id"].ravel(), da["cascade_id"].ravel()):
            return None
        base_errs.append((db["pred_log2"].ravel() - db["true_log2"].ravel()) ** 2)
        abl_errs.append((da["pred_log2"].ravel() - da["true_log2"].ravel()) ** 2)
    b_mean = np.mean(base_errs, axis=0)
    a_mean = np.mean(abl_errs, axis=0)
    _, p_val = stats.ttest_rel(a_mean, b_mean)
    return float(p_val)


def build_table(
    summary: dict[str, Any],
    ids: list[str],
    results_dir: Path,
    seeds: list[int],
) -> str:
    base = summary["full_15d"]
    base_msle = base["metrics"]["MSLE_log2"]["mean"]
    base_r2 = base["metrics"]["R2_log2"]["mean"]
    base_dir = results_dir / "full_15d"

    header = (
        "| Variant | Params | MSLE_log2 | ΔMSLE | R2_log2 | ΔR2 | PCC_log2 | "
        "MAE_count | MedAE_count | prior_gate | Train (s) | Infer (s) | p vs Base |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    rows = [header]
    for aid in ids:
        if aid not in summary:
            continue
        item = summary[aid]
        m = item["metrics"]
        msle = m["MSLE_log2"]
        r2 = m["R2_log2"]
        d_msle = msle["mean"] - base_msle
        d_r2 = r2["mean"] - base_r2
        pg = item.get("prior_gate")
        pg_str = fmt_ms(pg, 4) if pg is not None else "N/A"
        t_tr = fmt_ms(item["timing"]["train_wall_seconds"], 1)
        t_inf = fmt_ms(item["timing"]["test_inference_seconds"], 2)
        if aid == "full_15d":
            d_msle_str = "0.0000"
            d_r2_str = "0.0000"
            p_str = "—"
        else:
            d_msle_str = fmt_delta(d_msle, 4)
            d_r2_str = fmt_delta(d_r2, 4)
            p_val = paired_p_vs_baseline(base_dir, results_dir / aid, seeds)
            p_str = f"{p_val:.2e}" if p_val is not None else "—"

        rows.append(
            f"| {item['label']} | {item['parameters']:,} | {fmt_ms(msle, 4)} | {d_msle_str} | "
            f"{fmt_ms(r2, 4)} | {d_r2_str} | {fmt_ms(m['PCC_log2'], 4)} | "
            f"{fmt_ms(m['MAE_count'], 2)} | {fmt_ms(m['MedAE_count'], 2)} | "
            f"{pg_str} | {t_tr} | {t_inf} | {p_str} |"
        )
    return "\n".join(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", type=Path, default=Path("results"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--output", type=Path, default=Path("results/ABLATION_TWITTER_APS_SUMMARY.md"))
    args = p.parse_args()

    sections: list[str] = [
        "# CasMotif 15D Controlled Ablation Study: Twitter (1d) & APS (3y)\n",
        "All metrics reported as **3-seed `mean ± std`** (`seeds = 42, 43, 44`, `device = cuda`). "
        "`ΔMSLE = MSLE_ablation − MSLE_baseline` (positive = worse); `ΔR2 = R2_ablation − R2_baseline` (negative = worse).\n",
    ]

    for title, subdir in [
        ("Twitter (`1d`, `T_obs = 86,400s` -> `15d`)", "twitter_86400_ablation"),
        ("APS (`3y`, `T_obs = 1,095d` -> `20y`)", "aps_1095_ablation"),
    ]:
        rdir = args.results_root / subdir
        spath = rdir / "ablation_summary.json"
        if not spath.exists():
            continue
        summary = json.loads(spath.read_text(encoding="utf-8"))
        sections.append(f"## {title}\n")
        sections.append("### Feature-Group Ablations\n")
        sections.append(build_table(summary, ORDERED_FEATURE_IDS, rdir, args.seeds))
        sections.append("\n### Architecture Ablations\n")
        sections.append(build_table(summary, ORDERED_ARCH_IDS, rdir, args.seeds))
        sections.append("")

    args.output.write_text("\n".join(sections), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
