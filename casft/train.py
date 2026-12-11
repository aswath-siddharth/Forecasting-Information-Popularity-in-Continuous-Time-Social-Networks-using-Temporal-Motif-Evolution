"""Single-seed training & evaluation script for CasFT across all datasets/windows."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from .data import DATASET_CONFIGS, prepare_casft_cache
from .datasets import get_t0_t1, load_casft_dataloaders
from .model import CasFT


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.maximum(np.asarray(y_true, dtype=np.float64), 0.0)
    y_pred = np.maximum(np.asarray(y_pred, dtype=np.float64), 0.0)

    log2_t = np.log2(y_true + 1.0)
    log2_p = np.log2(y_pred + 1.0)
    ln_t = np.log1p(y_true)
    ln_p = np.log1p(y_pred)

    msle_log2 = float(np.mean((log2_p - log2_t) ** 2))
    msle_ln = float(np.mean((ln_p - ln_t) ** 2))
    rmsle_log2 = float(math.sqrt(msle_log2))

    abs_err = np.abs(y_pred - y_true)
    mae_count = float(np.mean(abs_err))
    rmse_count = float(math.sqrt(np.mean((y_pred - y_true) ** 2)))
    medae_count = float(np.median(abs_err))

    ss_res = float(np.sum((log2_t - log2_p) ** 2))
    ss_tot = float(np.sum((log2_t - np.mean(log2_t)) ** 2))
    r2_log2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    if np.std(log2_t) > 1e-12 and np.std(log2_p) > 1e-12:
        pcc_log2 = float(np.corrcoef(log2_t, log2_p)[0, 1])
    else:
        pcc_log2 = 0.0

    pos_mask = log2_t > 1e-6
    mape_log2 = float(np.mean(np.abs(log2_p[pos_mask] - log2_t[pos_mask]) / log2_t[pos_mask])) if pos_mask.any() else 0.0

    return {
        "MSLE_log2": round(msle_log2, 6),
        "MSLE_ln": round(msle_ln, 6),
        "RMSLE_log2": round(rmsle_log2, 6),
        "MAE_count": round(mae_count, 4),
        "RMSE_count": round(rmse_count, 4),
        "MedAE_count": round(medae_count, 4),
        "R2_log2": round(r2_log2, 6),
        "PCC_log2": round(pcc_log2, 6),
        "MAPE_log2": round(mape_log2, 6),
    }


def msle_log2_loss(pred_raw: torch.Tensor, target_raw: torch.Tensor) -> torch.Tensor:
    pred_log2 = torch.log2(pred_raw.squeeze(-1).clamp(min=0.0) + 1.0)
    true_log2 = torch.log2(target_raw.clamp(min=0.0) + 1.0)
    return torch.mean((pred_log2 - true_log2) ** 2)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    t0: torch.Tensor,
    t1: torch.Tensor,
    device: torch.device,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    preds = []
    trues = []
    for seq_emb, times, mask, labels, _trends in loader:
        seq_emb = seq_emb.to(device, non_blocking=True)
        times = times.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        pred_raw, _ = model(seq_emb, times, mask, t0, t1, future_trend=None)
        preds.append(pred_raw.squeeze(-1).detach().cpu().numpy())
        trues.append(labels.numpy())
    y_pred = np.concatenate(preds, axis=0)
    y_true = np.concatenate(trues, axis=0)
    return compute_metrics(y_true, y_pred), y_true, y_pred


def train_and_eval(args: argparse.Namespace) -> Path:
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu")

    root = Path(args.root).resolve()
    out_dir = Path(args.output_dir) if args.output_dir else (root / "casft" / f"runs_{args.dataset}" / f"{args.dataset}_{args.window}" / f"seed_{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "casft_evaluation_report.json"

    if report_path.exists() and not args.force:
        print(f"[CasFT Skip] Already completed: {report_path}", flush=True)
        return report_path

    cache_file = prepare_casft_cache(
        dataset=args.dataset,
        observation=args.window,
        root=root,
        interval_num=args.interval_num,
        max_seq=args.max_seq,
        wavelet_batch_size=args.wavelet_batch_size,
        max_cascades=args.max_cascades,
        force_rebuild=args.rebuild_cache,
        device=device,
    )

    train_loader, val_loader, test_loader, info = load_casft_dataloaders(
        cache_file,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = CasFT(
        d_model=int(info["d_model"]),
        d_inner=args.d_inner,
        n_layers=args.n_layers,
        n_head=args.n_head,
        d_k=args.d_k,
        d_v=args.d_v,
        dropout=args.dropout,
        t_scale=args.t_scale,
        global_attention=args.global_attention,
        ode_hidden_dim=args.ode_hidden_dim,
        ode_solver=args.ode_solver,
        ode_style=args.ode_style,
        interval_num=args.interval_num,
        diffusion_steps=args.diffusion_steps,
        sampling_timesteps=args.sampling_timesteps,
        loss_scale=args.loss_scale,
        nll_weight=args.nll_weight,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)

    t0, t1 = get_t0_t1(args.interval_num, device)

    best_val_msle = float("inf")
    best_val_metrics: Dict[str, float] = {}
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    patience_cnt = 0

    train_start = time.time()
    print("=" * 72)
    print(
        f"CasFT | dataset={args.dataset} window={args.window} seed={args.seed} "
        f"| params={n_params:,} | device={device}"
    )
    print("=" * 72, flush=True)

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        total_loss = 0.0
        total_msle = 0.0
        n_batches = 0

        for seq_emb, times, mask, labels, trends in train_loader:
            seq_emb = seq_emb.to(device, non_blocking=True)
            times = times.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            trends = trends.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred_raw, aux_loss = model(seq_emb, times, mask, t0, t1, future_trend=trends)
            msle = msle_log2_loss(pred_raw, labels)
            loss = msle + aux_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += float(loss.item())
            total_msle += float(msle.item())
            n_batches += 1

        scheduler.step()
        val_metrics, _, _ = evaluate(model, val_loader, t0, t1, device)
        val_msle = val_metrics["MSLE_log2"]
        ep_sec = time.time() - ep_t0

        improved = ""
        if val_msle < best_val_msle:
            best_val_msle = val_msle
            best_val_metrics = val_metrics
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            patience_cnt = 0
            improved = " *"
        else:
            patience_cnt += 1

        print(
            f"  Epoch {epoch:02d}/{args.epochs} ({ep_sec:.1f}s) | "
            f"train_msle={total_msle / max(1, n_batches):.4f} | "
            f"val_MSLE={val_msle:.4f} | val_R2={val_metrics['R2_log2']:.4f}{improved}",
            flush=True,
        )
        if patience_cnt >= args.patience:
            print(f"  [Early Stop] No val improvement for {args.patience} epochs.", flush=True)
            break

    wall_seconds = round(time.time() - train_start, 2)
    model.load_state_dict(best_state)
    torch.save(best_state, out_dir / "best_casft.pt")

    test_metrics, y_true, y_pred = evaluate(model, test_loader, t0, t1, device)
    np.savez_compressed(out_dir / "predictions.npz", y_true=y_true, y_pred=y_pred)

    report = {
        "model": "CasFT",
        "dataset": args.dataset,
        "window": int(args.window),
        "seed": int(args.seed),
        "device": str(device),
        "trainable_params": int(n_params),
        "best_epoch": int(best_epoch),
        "wall_time_seconds": wall_seconds,
        "meta": info["meta"],
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "hyperparams": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "ode_solver": args.ode_solver,
            "ode_style": args.ode_style,
            "interval_num": args.interval_num,
            "diffusion_steps": args.diffusion_steps,
            "sampling_timesteps": args.sampling_timesteps,
            "max_seq": args.max_seq,
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[CasFT Done] {args.dataset} obs={args.window} seed={args.seed} | "
        f"Test MSLE_log2={test_metrics['MSLE_log2']:.4f} | R2={test_metrics['R2_log2']:.4f} | "
        f"Time={wall_seconds:.1f}s",
        flush=True,
    )
    return report_path


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train & evaluate CasFT on a single dataset/window/seed.")
    p.add_argument("--dataset", required=True, choices=sorted(DATASET_CONFIGS.keys()))
    p.add_argument("--window", type=int, required=True, help="Observation window (e.g. 900, 3600, 7200, 1095, 1825, 86400, 172800)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--root", default=".")
    p.add_argument("--output-dir", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--d-inner", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--d-k", type=int, default=32)
    p.add_argument("--d-v", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--t-scale", type=float, default=1.0)
    p.add_argument("--global-attention", action="store_true")
    p.add_argument("--ode-hidden-dim", type=int, default=64)
    p.add_argument("--ode-solver", default="rk4", choices=["euler", "midpoint", "rk4", "dopri5"])
    p.add_argument("--ode-style", default="gru", choices=["gru", "split", "simple"])
    p.add_argument("--interval-num", type=int, default=10)
    p.add_argument("--diffusion-steps", type=int, default=100)
    p.add_argument("--sampling-timesteps", type=int, default=20)
    p.add_argument("--loss-scale", type=float, default=0.1)
    p.add_argument("--nll-weight", type=float, default=0.05)
    p.add_argument("--max-seq", type=int, default=100)
    p.add_argument("--wavelet-batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--max-cascades", type=int, default=0)
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--force", action="store_true")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    train_and_eval(args)


if __name__ == "__main__":
    main()
