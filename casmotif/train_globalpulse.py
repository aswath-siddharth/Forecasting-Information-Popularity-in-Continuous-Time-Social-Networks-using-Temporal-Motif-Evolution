"""Unified trainer & evaluator for CasMotif OptA + GlobalPulse (+98 params) across all datasets.

Supports: weibo (900/3600/7200s), aps (1095/1825d), twitter (86400/172800s), reddit (900/3600/7200s).
Reuses the exact CasMotif optimization harness:
  - Target: future increment Delta P = R_{T_pred} - R_{T_obs}, log2(Delta P + 1)
  - Loss: MSELoss in log2 space (= MSLE_log2)
  - Batch size: 64 with length-grouped bucketing
  - Optimizer: AdamW(lr=1e-3, weight_decay=1e-4)
  - Scheduler: ReduceLROnPlateau(factor=0.5, patience=3)
  - Gradient clipping: max_norm=1.0
  - Early stopping: patience=8, max_epochs=60, restore best val MSLE_log2 checkpoint
  - Zero leakage: SequenceScaler, z_prior scaler, and GlobalPulse scaler fitted on Train ONLY.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .data import LengthGroupedBatchSampler, SequenceScaler
from .global_pulse import (
    GLOBAL_FEATURE_DIM,
    build_causal_global_features,
    parse_pub_numeric,
)
from .model import CascadeAttentionGRURegressor
from .weibo_parser import FEATURE_DIM, UNBOUNDED_COLS

DEFAULT_RECENT_WINDOW = {
    "weibo": None,    # uses observation window (900 / 3600 / 7200 s)
    "twitter": None,  # uses observation window (86400 / 172800 s)
    "reddit": None,   # uses observation window (900 / 3600 / 7200 s)
    "aps": 365.0,     # 1 year (days)
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_split_arrays(npz_path: Path) -> tuple[dict, bool]:
    with np.load(npz_path, allow_pickle=True) as z:
        n = len(z["offsets"]) - 1
        has_prior = "z_prior" in z
        arrs = {
            "X_flat": np.asarray(z["X_flat"], dtype=np.float32),
            "offsets": np.asarray(z["offsets"], dtype=np.int64),
            "y_raw": np.asarray(z["y_increment"], dtype=np.float32),
            "observed_size": (
                np.asarray(z["observed_size"], dtype=np.float64)
                if "observed_size" in z
                else np.diff(z["offsets"]).astype(np.float64)
            ),
            "publish_time": np.asarray(z["publish_time"]),
            "cascade_id": np.asarray([str(c) for c in z["cascade_id"]]),
            "z_prior": (
                np.asarray(z["z_prior"], dtype=np.float32)
                if has_prior
                else np.zeros((n, 3), dtype=np.float32)
            ),
        }
    if arrs["X_flat"].shape[1] != FEATURE_DIM:
        raise ValueError(f"{npz_path}: expected {FEATURE_DIM} features, got {arrs['X_flat'].shape[1]}")
    return arrs, has_prior


class GlobalPulseDataset(Dataset):
    def __init__(
        self,
        arrs: dict,
        g_feat: np.ndarray,
        scaler: SequenceScaler,
        has_prior: bool,
    ) -> None:
        self.X_flat = arrs["X_flat"]
        self.offsets = arrs["offsets"]
        self.y_raw = arrs["y_raw"]
        self.y_log = np.log2(np.maximum(self.y_raw, 0.0) + 1.0).astype(np.float32)
        self.z_prior = arrs["z_prior"]
        self.g_feat = g_feat.astype(np.float32)
        self.cascade_id = arrs["cascade_id"]
        self.scaler = scaler
        self.has_prior = has_prior
        self.lengths = np.diff(self.offsets).astype(np.int32)

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, idx: int):
        s, e = int(self.offsets[idx]), int(self.offsets[idx + 1])
        seq = self.scaler.transform(self.X_flat[s:e])
        zp = self.scaler.transform_prior(self.z_prior[idx]) if self.has_prior else self.z_prior[idx]
        gf = self.g_feat[idx]
        return (
            torch.from_numpy(np.ascontiguousarray(seq)),
            torch.from_numpy(np.ascontiguousarray(zp)),
            torch.from_numpy(np.ascontiguousarray(gf)),
            torch.tensor([self.y_log[idx]], dtype=torch.float32),
            torch.tensor([self.y_raw[idx]], dtype=torch.float32),
        )


def collate_fn(items):
    seqs, zps, gfs, yls, yrs = zip(*items)
    lengths = torch.tensor([s.shape[0] for s in seqs], dtype=torch.long)
    padded = pad_sequence(seqs, batch_first=True, padding_value=0.0)
    mask = torch.arange(padded.shape[1]).unsqueeze(0) >= lengths.unsqueeze(1)
    return padded, mask, torch.stack(zps), torch.stack(gfs), torch.stack(yls), torch.stack(yrs)


def compute_metrics(pred_log2: np.ndarray, true_log2: np.ndarray, true_raw: np.ndarray) -> dict[str, float]:
    pred_log2 = np.asarray(pred_log2, dtype=np.float64).ravel()
    true_log2 = np.asarray(true_log2, dtype=np.float64).ravel()
    true_raw = np.asarray(true_raw, dtype=np.float64).ravel()

    res = pred_log2 - true_log2
    msle_log2 = float(np.mean(res ** 2))
    bias = float(np.mean(res))

    pred_raw = np.clip(np.exp2(np.clip(pred_log2, -30.0, 30.0)) - 1.0, 0.0, None)
    raw_err = pred_raw - true_raw

    ss_res = float(np.sum(res ** 2))
    ss_tot = float(np.sum((true_log2 - true_log2.mean()) ** 2))
    pcc = (
        float(np.corrcoef(pred_log2, true_log2)[0, 1])
        if len(pred_log2) > 1 and pred_log2.std() > 1e-12 and true_log2.std() > 1e-12
        else 0.0
    )
    pos = true_log2 > 1e-6
    mape_log2 = float(np.mean(np.abs(res[pos]) / true_log2[pos])) if pos.any() else 0.0

    return {
        "MSLE_log2": round(msle_log2, 6),
        "MSLE_ln": round(msle_log2 * (math.log(2.0) ** 2), 6),
        "RMSLE_log2": round(math.sqrt(msle_log2), 6),
        "R2_log2": round(float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0, 6),
        "PCC_log2": round(pcc, 6),
        "MAPE_log2": round(mape_log2, 6),
        "MAE_count": round(float(np.mean(np.abs(raw_err))), 4),
        "RMSE_count": round(float(math.sqrt(np.mean(raw_err ** 2))), 4),
        "MedAE_count": round(float(np.median(np.abs(raw_err))), 4),
        "Bias_log2": round(bias, 6),
        "Bias2_log2": round(bias ** 2, 6),
        "n_samples": int(len(true_raw)),
    }


def _run_epoch(
    model: CascadeAttentionGRURegressor,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_prior: bool,
    use_global: bool,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total, batches = 0.0, 0
    for x, mask, zp, gf, yl, _ in loader:
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        zp_in = zp.to(device, non_blocking=True) if use_prior else None
        gf_in = gf.to(device, non_blocking=True) if use_global else None
        yl = yl.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            pred = model(x, mask, z_prior=zp_in, z_global=gf_in)
            loss = criterion(pred, yl)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        total += float(loss.item())
        batches += 1
    return total / max(batches, 1)


@torch.no_grad()
def _collect_predictions(
    model: CascadeAttentionGRURegressor,
    loader: DataLoader,
    device: torch.device,
    use_prior: bool,
    use_global: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    preds, tlogs, traws = [], [], []
    for x, mask, zp, gf, yl, yr in loader:
        zp_in = zp.to(device, non_blocking=True) if use_prior else None
        gf_in = gf.to(device, non_blocking=True) if use_global else None
        out = model(x.to(device, non_blocking=True), mask.to(device, non_blocking=True), z_prior=zp_in, z_global=gf_in)
        preds.append(out.cpu().numpy().ravel())
        tlogs.append(yl.numpy().ravel())
        traws.append(yr.numpy().ravel())
    return np.concatenate(preds), np.concatenate(tlogs), np.concatenate(traws)


def train_and_eval(args: argparse.Namespace) -> Path:
    out_dir = Path(args.output_dir)
    report_path = out_dir / "casmotif_gp_evaluation_report.json"
    if report_path.exists() and not args.force:
        print(f"• Skipping completed run: {report_path}", flush=True)
        return report_path

    set_seed(args.seed)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    data_dir = Path(args.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = args.dataset
    tr_arr, has_prior_tr = _load_split_arrays(data_dir / f"{prefix}_train.npz")
    va_arr, has_prior_va = _load_split_arrays(data_dir / f"{prefix}_val.npz")
    te_arr, has_prior_te = _load_split_arrays(data_dir / f"{prefix}_test.npz")
    has_prior = bool(has_prior_tr and has_prior_va and has_prior_te)
    if args.dataset != "reddit" and not has_prior:
        print(f"  [WARN] {data_dir} is missing z_prior; OptA prior branch will stay inactive.", flush=True)

    is_aps = args.dataset == "aps"
    recent_win = (
        float(args.recent_window)
        if args.recent_window > 0
        else (DEFAULT_RECENT_WINDOW[args.dataset] if DEFAULT_RECENT_WINDOW[args.dataset] is not None else float(args.window))
    )
    pub_tr = parse_pub_numeric(tr_arr["publish_time"], is_aps=is_aps)
    pub_va = parse_pub_numeric(va_arr["publish_time"], is_aps=is_aps)
    pub_te = parse_pub_numeric(te_arr["publish_time"], is_aps=is_aps)

    g_tr, g_va, g_te, g_stats = build_causal_global_features(
        pub_tr, tr_arr["observed_size"],
        pub_va, va_arr["observed_size"],
        pub_te, te_arr["observed_size"],
        recent_win=recent_win,
    )

    scaler = SequenceScaler(UNBOUNDED_COLS).fit(
        tr_arr["X_flat"],
        tr_arr["z_prior"] if has_prior else None,
    )

    d_tr = GlobalPulseDataset(tr_arr, g_tr, scaler, has_prior)
    d_va = GlobalPulseDataset(va_arr, g_va, scaler, has_prior)
    d_te = GlobalPulseDataset(te_arr, g_te, scaler, has_prior)

    l_tr = DataLoader(
        d_tr,
        batch_sampler=LengthGroupedBatchSampler(d_tr.lengths.tolist(), args.batch_size, shuffle=True),
        collate_fn=collate_fn,
        num_workers=0,
    )
    l_va_buck = DataLoader(
        d_va,
        batch_sampler=LengthGroupedBatchSampler(d_va.lengths.tolist(), args.batch_size, shuffle=False),
        collate_fn=collate_fn,
        num_workers=0,
    )
    l_va_ord = DataLoader(d_va, batch_size=128, shuffle=False, collate_fn=collate_fn, num_workers=0)
    l_te_ord = DataLoader(d_te, batch_size=128, shuffle=False, collate_fn=collate_fn, num_workers=0)

    use_global = not args.no_global_pulse
    model = CascadeAttentionGRURegressor(
        input_dim=FEATURE_DIM,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        attention_dim=args.attention_dim,
        dropout=args.dropout,
        use_global_pulse=use_global,
        global_dim=GLOBAL_FEATURE_DIM,
    ).to(device)
    mean_log_target = float(d_tr.y_log.mean())
    model.init_target_bias(mean_log_target)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=args.patience)

    print("=" * 74)
    print(f" CasMotif OptA{' + GlobalPulse' if use_global else ''} | {args.dataset} w={args.window} | seed={args.seed}")
    print("=" * 74)
    print(
        f"• Device={device} | params={n_params:,} | has_z_prior={has_prior} | "
        f"recent_win={recent_win} | splits={len(d_tr):,}/{len(d_va):,}/{len(d_te):,}",
        flush=True,
    )

    best_val = float("inf")
    best_epoch = 0
    stale = 0
    history = []
    ckpt_path = out_dir / "best_casmotif_gp.pt"
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        tr_loss = _run_epoch(model, l_tr, criterion, device, has_prior, use_global, optimizer)
        va_loss = _run_epoch(model, l_va_buck, criterion, device, has_prior, use_global, None)
        scheduler.step(va_loss)
        lr_now = optimizer.param_groups[0]["lr"]
        ep_s = time.time() - ep_t0
        history.append({"epoch": ep, "train_msle": tr_loss, "val_msle": va_loss, "lr": lr_now, "elapsed_sec": round(ep_s, 2)})
        mark = " *" if va_loss < best_val - 1e-5 else ""
        print(f"  ep {ep:02d}/{args.epochs:02d} | train_MSLE={tr_loss:.4f} | val_MSLE={va_loss:.4f}{mark} | lr={lr_now:.2e} ({ep_s:.1f}s)", flush=True)
        if va_loss < best_val - 1e-5:
            best_val = va_loss
            best_epoch = ep
            stale = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            stale += 1
            if stale >= args.early_stop:
                print(f"  [Early Stop] No val improvement for {args.early_stop} epochs (best ep {best_epoch}).", flush=True)
                break

    wall_s = round(time.time() - t0, 2)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    val_pred, val_tlog, val_traw = _collect_predictions(model, l_va_ord, device, has_prior, use_global)
    test_pred, test_tlog, test_traw = _collect_predictions(model, l_te_ord, device, has_prior, use_global)
    val_metrics = compute_metrics(val_pred, val_tlog, val_traw)
    test_metrics = compute_metrics(test_pred, test_tlog, test_traw)

    prior_gate = float(torch.sigmoid(model.prior_gate).item()) if has_prior else None
    global_gate = float(torch.sigmoid(model.global_pulse.gate).item()) if model.global_pulse is not None else None

    np.savez_compressed(
        out_dir / "val_predictions.npz",
        cascade_id=d_va.cascade_id,
        pred_log2=val_pred.astype(np.float32),
        true_log2=val_tlog.astype(np.float32),
        true_raw=val_traw.astype(np.float32),
    )
    np.savez_compressed(
        out_dir / "test_predictions.npz",
        cascade_id=d_te.cascade_id,
        pred_log2=test_pred.astype(np.float32),
        true_log2=test_tlog.astype(np.float32),
        true_raw=test_traw.astype(np.float32),
    )

    scaler_state = scaler.state_dict()
    scaler_state["global_pulse"] = g_stats
    (out_dir / "scaler.json").write_text(json.dumps(scaler_state, indent=2), encoding="utf-8")
    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    report = {
        "model": "CasMotif (OptA + GlobalPulse)" if use_global else "CasMotif (OptA)",
        "dataset": args.dataset,
        "window": int(args.window),
        "seed": int(args.seed),
        "device": str(device),
        "trainable_params": int(n_params),
        "has_z_prior": has_prior,
        "use_global_pulse": use_global,
        "prior_gate": round(prior_gate, 6) if prior_gate is not None else None,
        "global_gate": round(global_gate, 6) if global_gate is not None else None,
        "best_epoch": int(best_epoch),
        "best_val_MSLE_log2": round(float(best_val), 6),
        "wall_time_seconds": wall_s,
        "split_counts": {"train": len(d_tr), "val": len(d_va), "test": len(d_te)},
        "global_pulse_stats": g_stats,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "hyperparams": {
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "attention_dim": args.attention_dim,
            "dropout": args.dropout,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
            "early_stop": args.early_stop,
            "epochs": args.epochs,
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[Done] {args.dataset} w={args.window} s={args.seed} | "
        f"Test MSLE={test_metrics['MSLE_log2']:.4f} | PCC={test_metrics['PCC_log2']:.4f} | "
        f"Bias2={test_metrics['Bias2_log2']:.4f} | p_gate={prior_gate} | g_gate={global_gate} | {wall_s:.1f}s",
        flush=True,
    )
    return report_path


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train CasMotif OptA + GlobalPulse on one dataset/window/seed.")
    p.add_argument("--dataset", required=True, choices=["weibo", "aps", "twitter", "reddit"])
    p.add_argument("--window", type=int, required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--recent-window", type=float, default=0.0, help="Override GlobalPulse window (0 = default per dataset).")
    p.add_argument("--hidden-size", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=1)
    p.add_argument("--attention-dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--early-stop", type=int, default=8)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-global-pulse", action="store_true")
    p.add_argument("--force", action="store_true")
    return p


if __name__ == "__main__":
    train_and_eval(build_argparser().parse_args())
