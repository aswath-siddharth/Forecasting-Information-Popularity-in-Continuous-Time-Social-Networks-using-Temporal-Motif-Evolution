"""Controlled Sequence Ablations for CasMotif on Sina Weibo (3600s / 1h window).

Uses the exact same splits (29,530 / 6,328 / 6,328), train-only SequenceScaler,
LengthGroupedBatchSampler, AdamW(lr=1e-3, wd=1e-4), ReduceLROnPlateau(factor=0.5, patience=3),
grad clip max_norm=1.0, early_stop=8, max_epochs=60, and seeds [42, 43, 44] as CasMotif.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader

from pipeline_c.data import LengthGroupedBatchSampler
from pipeline_c.model import BottleneckHead, LearnedAttentionPooling

from .data import SequenceScaler, WeiboCascadeDataset, pad_collate_fn
from .model import CascadeAttentionGRURegressor, PoolingRegressor
from .train_weibo import collect_predictions, pick_device, regression_metrics, run_epoch
from .weibo_parser import FEATURE_DIM


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class UniGRUAttentionRegressor(nn.Module):
    """Unidirectional GRU(64) + LearnedAttentionPooling + BottleneckHead."""

    def __init__(
        self,
        input_dim: int = 15,
        hidden_size: int = 64,
        num_layers: int = 1,
        attention_dim: int = 64,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.pooling = LearnedAttentionPooling(hidden_size, attention_dim)
        self.head = BottleneckHead(hidden_size, dropout)

    def init_target_bias(self, mean_log_target: float) -> None:
        last = self.head.layers[-1]
        if isinstance(last, nn.Linear) and last.bias is not None:
            nn.init.constant_(last.bias, float(mean_log_target))

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        lengths = (~padding_mask).sum(dim=1).clamp_min(1).detach().cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.gru(packed)
        hidden, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=x.shape[1])
        context, _ = self.pooling(hidden, padding_mask)
        return self.head(context)


class BiGRULastHiddenRegressor(nn.Module):
    """BiGRU(64 -> 128) taking final hidden state [h_fwd(L); h_bwd(1)] without attention."""

    def __init__(
        self,
        input_dim: int = 15,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = BottleneckHead(hidden_size * 2, dropout)

    def init_target_bias(self, mean_log_target: float) -> None:
        last = self.head.layers[-1]
        if isinstance(last, nn.Linear) and last.bias is not None:
            nn.init.constant_(last.bias, float(mean_log_target))

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        lengths = (~padding_mask).sum(dim=1).clamp_min(1).detach().cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, hn = self.gru(packed)
        context = torch.cat((hn[-2], hn[-1]), dim=-1)
        return self.head(context)


class BiGRUPoolRegressor(nn.Module):
    """BiGRU(64 -> 128) followed by masked mean or max pooling over valid timesteps."""

    def __init__(
        self,
        mode: str,
        input_dim: int = 15,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if mode not in {"mean", "max"}:
            raise ValueError(f"Unsupported pooling mode: {mode}")
        self.mode = mode
        self.input_norm = nn.LayerNorm(input_dim)
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = BottleneckHead(hidden_size * 2, dropout)

    def init_target_bias(self, mean_log_target: float) -> None:
        last = self.head.layers[-1]
        if isinstance(last, nn.Linear) and last.bias is not None:
            nn.init.constant_(last.bias, float(mean_log_target))

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        lengths = (~padding_mask).sum(dim=1).clamp_min(1).detach().cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.gru(packed)
        hidden, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=x.shape[1])
        valid = (~padding_mask).unsqueeze(-1)
        if self.mode == "mean":
            context = (hidden * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        else:
            context = torch.nan_to_num(hidden.masked_fill(~valid, -torch.inf).amax(dim=1), neginf=0.0)
        return self.head(context)


def build_ablation_model(
    name: str,
    input_dim: int,
    hidden_size: int,
    num_layers: int,
    attention_dim: int,
    dropout: float,
) -> nn.Module:
    if name == "attention_gru":
        return CascadeAttentionGRURegressor(input_dim, hidden_size, num_layers, attention_dim, dropout)
    if name == "uni_gru_attn":
        return UniGRUAttentionRegressor(input_dim, hidden_size, num_layers, attention_dim, dropout)
    if name == "bigru_last":
        return BiGRULastHiddenRegressor(input_dim, hidden_size, num_layers, dropout)
    if name == "bigru_mean":
        return BiGRUPoolRegressor("mean", input_dim, hidden_size, num_layers, dropout)
    if name == "bigru_max":
        return BiGRUPoolRegressor("max", input_dim, hidden_size, num_layers, dropout)
    if name == "mean_pool":
        return PoolingRegressor("mean", input_dim, dropout)
    if name == "max_pool":
        return PoolingRegressor("max", input_dim, dropout)
    raise ValueError(f"Unknown ablation model: {name}")


def train_single_run(
    name: str,
    seed: int,
    loaders: tuple[DataLoader, DataLoader, DataLoader],
    mean_log_target: float,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
) -> dict:
    set_seed(seed)
    run_dir = out_dir / name / f"s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path = run_dir / "evaluation_report.json"

    if not args.force and report_path.exists():
        print(f"• Reusing existing report: {report_path}", flush=True)
        return json.loads(report_path.read_text(encoding="utf-8"))

    train_loader, val_loader, test_loader = loaders
    model = build_ablation_model(
        name, FEATURE_DIM, args.hidden_size, args.num_layers, args.attention_dim, args.dropout
    ).to(device)
    model.init_target_bias(mean_log_target)
    n_params = sum(p.numel() for p in model.parameters())

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=args.patience, factor=0.5
    )

    best_val, best_epoch, stale = float("inf"), 0, 0
    ckpt = run_dir / f"best_{name}.pt"
    history = []
    t0 = time.perf_counter()

    print(f"\n--- [{name} | seed={seed} | params={n_params:,}] ---", flush=True)
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer)
        va = run_epoch(model, val_loader, criterion, device)
        scheduler.step(va)
        lr_now = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_msle": tr, "val_msle": va, "lr": lr_now})

        mark = ""
        if va < best_val - 1e-5:
            best_val, best_epoch, stale = va, epoch, 0
            torch.save(model.state_dict(), ckpt)
            mark = " *"
        else:
            stale += 1

        print(
            f"[{name} s{seed}] ep {epoch:02d}/{args.epochs:02d}  train={tr:.4f}  val={va:.4f}  lr={lr_now:.2e}{mark}",
            flush=True,
        )
        if stale >= args.early_stop:
            print(f"[{name} s{seed}] early stop at epoch {epoch} (best epoch {best_epoch})", flush=True)
            break

    elapsed = time.perf_counter() - t0
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    pred, true_log, true_raw = collect_predictions(model, test_loader, device)
    metrics = regression_metrics(pred, true_log, true_raw)
    metrics["best_val_MSLE_log2"] = float(best_val)
    metrics["best_epoch"] = int(best_epoch)
    metrics["params"] = int(n_params)
    metrics["train_time_sec"] = round(elapsed, 2)

    report = {
        "model": name,
        "seed": seed,
        "dataset": "Sina Weibo (3600s / 1h -> 24h)",
        "metrics": metrics,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (run_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    np.savez_compressed(run_dir / "test_predictions.npz", pred_log2=pred, true_log2=true_log, true_raw=true_raw)

    print(
        f"[{name} s{seed} DONE] time={elapsed:.1f}s | MSLE_log2={metrics['MSLE_log2']:.4f} | "
        f"R2={metrics['R2_log2']:.4f} | PCC={metrics['PCC_log2']:.4f} | MAE={metrics['MAE_count']:.2f} | MedAE={metrics['MedAE_count']:.2f}",
        flush=True,
    )
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Weibo 3600s sequence ablations.")
    p.add_argument("--data-dir", default="weibo_data/processed_3600")
    p.add_argument("--output-dir", default="results/weibo_3600_seq_ablation")
    p.add_argument("--models", nargs="+", default=["uni_gru_attn", "bigru_last"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--hidden-size", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=1)
    p.add_argument("--attention-dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--early-stop", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--device", default=None)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    device = pick_device(args.device)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = WeiboCascadeDataset(data_dir / "weibo_train.npz", target="increment")
    scaler = SequenceScaler().fit(train_ds.X_flat)
    train_ds.scaler = scaler
    val_ds = WeiboCascadeDataset(data_dir / "weibo_val.npz", scaler=scaler, target="increment")
    test_ds = WeiboCascadeDataset(data_dir / "weibo_test.npz", scaler=scaler, target="increment")
    mean_log_target = float(train_ds.log_targets().mean())

    print("=" * 74)
    print(f" WEIBO 3600s SEQUENCE ABLATIONS | models={args.models} | seeds={args.seeds} | device={device}")
    print(f" Splits: train={len(train_ds):,}  val={len(val_ds):,}  test={len(test_ds):,}")
    print("=" * 74, flush=True)

    summary = {}
    metric_keys = ["MSLE_log2", "MSLE_ln", "RMSLE_log2", "R2_log2", "PCC_log2", "MAE_count", "MedAE_count"]

    for name in args.models:
        per_seed = []
        for seed in args.seeds:
            set_seed(seed)
            train_loader = DataLoader(
                train_ds,
                batch_sampler=LengthGroupedBatchSampler(
                    lengths=train_ds.lengths.tolist(), batch_size=args.batch_size, shuffle=True
                ),
                collate_fn=pad_collate_fn,
                num_workers=0,
            )
            val_loader = DataLoader(
                val_ds,
                batch_sampler=LengthGroupedBatchSampler(
                    lengths=val_ds.lengths.tolist(), batch_size=args.batch_size, shuffle=False
                ),
                collate_fn=pad_collate_fn,
                num_workers=0,
            )
            test_loader = DataLoader(
                test_ds,
                batch_sampler=LengthGroupedBatchSampler(
                    lengths=test_ds.lengths.tolist(), batch_size=args.batch_size, shuffle=False
                ),
                collate_fn=pad_collate_fn,
                num_workers=0,
            )
            rep = train_single_run(
                name, seed, (train_loader, val_loader, test_loader), mean_log_target, args, device, out_dir
            )
            per_seed.append(rep)

        mean_m = {k: float(np.mean([r["metrics"][k] for r in per_seed])) for k in metric_keys}
        std_m = {k: float(np.std([r["metrics"][k] for r in per_seed])) for k in metric_keys}
        summary[name] = {
            "params": per_seed[0]["metrics"]["params"],
            "mean_train_time_sec": float(np.mean([r["metrics"]["train_time_sec"] for r in per_seed])),
            "mean_metrics": mean_m,
            "std_metrics": std_m,
            "per_seed": {f"s{r['seed']}": r["metrics"] for r in per_seed},
        }

    summary_file = out_dir / "sequence_ablation_summary.json"
    if summary_file.exists():
        existing = json.loads(summary_file.read_text(encoding="utf-8"))
        existing.update(summary)
        summary = existing
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 74)
    print(" WEIBO 3600s SEQUENCE ABLATION SUMMARY (3 SEEDS)")
    print("=" * 74)
    for name, payload in summary.items():
        mm, sm = payload["mean_metrics"], payload["std_metrics"]
        print(
            f"{name:<15} | params={payload['params']:>6,} | "
            f"MSLE_log2={mm['MSLE_log2']:.4f}+/-{sm['MSLE_log2']:.4f} | "
            f"R2={mm['R2_log2']:.4f}+/-{sm['R2_log2']:.4f} | "
            f"PCC={mm['PCC_log2']:.4f}+/-{sm['PCC_log2']:.4f} | "
            f"MAE={mm['MAE_count']:.2f} | MedAE={mm['MedAE_count']:.2f}"
        )
    print(f"• Saved summary -> {summary_file}", flush=True)


if __name__ == "__main__":
    main()
