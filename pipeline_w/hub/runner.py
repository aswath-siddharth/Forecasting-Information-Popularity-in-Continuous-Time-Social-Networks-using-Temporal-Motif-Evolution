"""Unified Stage 1 (Cached Motif Extraction) + Stage 2 (Train/Eval/Inference) runner.

Reuses Pipeline W's exact model architecture (``CascadeAttentionGRURegressor``),
train-only ``SequenceScaler``, ``WeiboCascadeDataset``, and DeepHawkes-comparable
metrics across any registered dataset—locally, in Google Colab, or on Cloud/HF Spaces.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from pipeline_c.data import LengthGroupedBatchSampler
from pipeline_w.data import SequenceScaler, WeiboCascadeDataset, pad_collate_fn
from pipeline_w.model import CascadeAttentionGRURegressor, MeanPredictor, build_model
from pipeline_w.train_weibo import (
    classification_metrics,
    pick_device,
    regression_metrics,
    set_seed,
    train_one,
)
from pipeline_w.weibo_parser import FEATURE_DIM, FEATURE_NAMES, ParsedCascade, save_split

from .adapters import get_adapter
from .registry import DatasetRegistry
from .schema import CanonicalEdge, DatasetConfig, RawCascade, extract_causal_features_from_cascade


def prepare_dataset(
    config: DatasetConfig,
    cache_root: str | Path = "hub_cache",
    force_rebuild: bool = False,
) -> Path:
    """Stage 1: Parse raw dataset via its adapter and cache CSR-packed .npz splits."""
    cache_dir = Path(cache_root) / f"{config.name}_{config.cache_key()}"
    split_files = [cache_dir / f"weibo_{s}.npz" for s in ("train", "val", "test")]
    meta_file = cache_dir / "dataset_meta.json"

    if not force_rebuild and all(p.exists() for p in split_files) and meta_file.exists():
        print(f"• [Cache hit] Using cached Stage 1 motifs at {cache_dir}", flush=True)
        return cache_dir

    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    adapter = get_adapter(config.adapter)
    kept: list[ParsedCascade] = list(adapter.iter_parsed(config))

    if len(kept) < 3:
        raise ValueError(
            f"Dataset '{config.name}' produced only {len(kept)} valid cascades after filtering "
            f"(min_observed={config.min_observed}, observation_time={config.observation_time}s)."
        )

    # Chronological split prevents any cross-split cascade or temporal leakage.
    kept.sort(key=lambda c: c.publish_time)
    n = len(kept)
    tr_frac, va_frac, _ = config.splits
    n_train = max(1, int(n * tr_frac))
    n_val = max(n_train + 1, int(n * (tr_frac + va_frac)))
    if n_val >= n:
        n_val = max(n_train + 1, n - 1)

    splits = {
        "train": kept[:n_train],
        "val": kept[n_train:n_val],
        "test": kept[n_val:],
    }
    for split_name, group in splits.items():
        if not group:
            raise ValueError(f"Split '{split_name}' is empty for dataset '{config.name}' (total={n}).")
        save_split(cache_dir / f"weibo_{split_name}.npz", group)

    elapsed = time.perf_counter() - t0
    meta = {
        "config": config.to_dict(),
        "counts": {k: len(v) for k, v in splits.items()},
        "stage1_seconds": round(elapsed, 3),
    }
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"• [Stage 1] {config.name}: {n:,} cascades "
        f"(train={len(splits['train']):,}, val={len(splits['val']):,}, test={len(splits['test']):,}) "
        f"extracted in {elapsed:.2f}s -> {cache_dir}",
        flush=True,
    )
    return cache_dir


class _TrainArgs:
    """Lightweight namespace compatible with ``pipeline_w.train_weibo.train_one``."""

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 1,
        attention_dim: int = 64,
        dropout: float = 0.3,
        epochs: int = 40,
        patience: int = 3,
        early_stop: int = 8,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> None:
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.attention_dim = attention_dim
        self.dropout = dropout
        self.epochs = epochs
        self.patience = patience
        self.early_stop = early_stop
        self.lr = lr
        self.weight_decay = weight_decay


def train_and_evaluate_dataset(
    config: DatasetConfig,
    cache_root: str | Path = "hub_cache",
    output_root: str | Path = "hub_outputs",
    models: list[str] | None = None,
    epochs: int = 40,
    batch_size: int = 64,
    hidden_size: int = 64,
    num_layers: int = 1,
    attention_dim: int = 64,
    dropout: float = 0.3,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 3,
    early_stop: int = 8,
    classify_top_pct: float = 5.0,
    seed: int = 42,
    device: str | None = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Run full Stage 1 (cached) + Stage 2 training & evaluation for one dataset."""
    set_seed(seed)
    torch_device = pick_device(device)
    model_names = models or ["attention_gru", "mean_pool", "max_pool"]

    data_dir = prepare_dataset(config, cache_root=cache_root, force_rebuild=force_rebuild)
    out_dir = Path(output_root) / config.name
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = WeiboCascadeDataset(data_dir / "weibo_train.npz", target=config.target)
    scaler = SequenceScaler().fit(train_ds.X_flat)
    train_ds.scaler = scaler
    val_ds = WeiboCascadeDataset(data_dir / "weibo_val.npz", scaler=scaler, target=config.target)
    test_ds = WeiboCascadeDataset(data_dir / "weibo_test.npz", scaler=scaler, target=config.target)

    def make_loader(ds: WeiboCascadeDataset, shuffle: bool) -> DataLoader:
        bs = min(batch_size, max(1, len(ds)))
        return DataLoader(
            ds,
            batch_sampler=LengthGroupedBatchSampler(
                lengths=ds.lengths.tolist(), batch_size=bs, shuffle=shuffle
            ),
            collate_fn=pad_collate_fn,
            num_workers=0,
        )

    loaders = (make_loader(train_ds, True), make_loader(val_ds, False), make_loader(test_ds, False))
    mean_log_target = float(train_ds.log_targets().mean())

    baseline = MeanPredictor(mean_log_target)
    results: dict[str, Any] = {
        "mean_baseline": {
            "metrics": regression_metrics(
                baseline.predict(len(test_ds)).numpy().ravel(),
                test_ds.log_targets(),
                test_ds.y_raw,
            )
        }
    }

    train_args = _TrainArgs(
        hidden_size=hidden_size,
        num_layers=num_layers,
        attention_dim=attention_dim,
        dropout=dropout,
        epochs=epochs,
        patience=patience,
        early_stop=early_stop,
        lr=lr,
        weight_decay=weight_decay,
    )

    t_train = time.perf_counter()
    all_history = []
    best_preds = None
    best_val_preds = None
    for name in model_names:
        res = train_one(name, train_args, loaders, mean_log_target, torch_device, out_dir)
        all_history.extend(res["history"])
        if name == "attention_gru":
            best_preds = res["predictions"]
            best_val_preds = res["val_predictions"]
        results[name] = {"metrics": res["metrics"]}

    train_seconds = time.perf_counter() - t_train

    if classify_top_pct > 0 and best_preds is not None and best_val_preds is not None:
        cutoff = float(np.percentile(train_ds.y_raw, 100.0 - classify_top_pct))
        pred, _, true_raw = best_preds
        val_pred, val_true_raw = best_val_preds
        results["attention_gru"]["classification"] = classification_metrics(
            val_pred, val_true_raw, pred, true_raw, cutoff
        )

    report = {
        "dataset": config.name,
        "adapter": config.adapter,
        "observation_time_sec": config.observation_time,
        "horizon_seconds": config.horizon_seconds,
        "target": config.target,
        "device": str(torch_device),
        "stage2_seconds": round(train_seconds, 2),
        "data": {
            "train_cascades": len(train_ds),
            "val_cascades": len(val_ds),
            "test_cascades": len(test_ds),
            "mean_events_per_cascade": float(train_ds.lengths.mean()),
        },
        "hyperparameters": {
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "attention_dim": attention_dim,
            "dropout": dropout,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
        },
        "results": results,
    }

    (out_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "training_history.json").write_text(json.dumps(all_history, indent=2), encoding="utf-8")
    (out_dir / "scaler.json").write_text(json.dumps(scaler.state_dict(), indent=2), encoding="utf-8")
    (out_dir / "model_config.json").write_text(
        json.dumps(
            {
                "input_dim": FEATURE_DIM,
                "hidden_size": hidden_size,
                "num_layers": num_layers,
                "attention_dim": attention_dim,
                "dropout": dropout,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return report


def run_benchmark(
    datasets: list[str] | None = None,
    config_dir: str | Path | None = None,
    cache_root: str | Path = "hub_cache",
    output_root: str | Path = "hub_outputs",
    **train_kwargs: Any,
) -> dict[str, Any]:
    """Run Pipeline W across any subset of registered datasets and write a leaderboard."""
    registry = DatasetRegistry(config_dir)
    selected = registry.resolve(datasets)
    if not selected:
        raise ValueError("No enabled datasets selected. Enable or add a dataset first.")

    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    reports: dict[str, Any] = {}
    leaderboard: list[dict[str, Any]] = []

    for cfg in selected:
        print(f"\n{'=' * 70}\n RUNNING PIPELINE W ON DATASET: {cfg.name} ({cfg.adapter})\n{'=' * 70}", flush=True)
        rep = train_and_evaluate_dataset(
            cfg,
            cache_root=cache_root,
            output_root=out_root,
            **train_kwargs,
        )
        reports[cfg.name] = rep
        m_gru = rep["results"].get("attention_gru", {}).get("metrics", {})
        m_base = rep["results"].get("mean_baseline", {}).get("metrics", {})
        c_gru = rep["results"].get("attention_gru", {}).get("classification", {})
        leaderboard.append({
            "dataset": cfg.name,
            "adapter": cfg.adapter,
            "obs_sec": cfg.observation_time,
            "test_n": rep["data"]["test_cascades"],
            "MSLE_log2": m_gru.get("MSLE_log2"),
            "Baseline_MSLE_log2": m_base.get("MSLE_log2"),
            "MAE_count": m_gru.get("MAE_count"),
            "R2_log2": m_gru.get("R2_log2"),
            "PCC_log2": m_gru.get("PCC_log2"),
            "ROC_AUC": c_gru.get("roc_auc"),
            "train_sec": rep["stage2_seconds"],
        })

    summary = {"leaderboard": leaderboard, "reports": reports}
    (out_root / "benchmark_leaderboard.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Live Inference & Motif Attention Inspector (for Gradio / API / Colab)
# ---------------------------------------------------------------------------

def load_pretrained_bundle(
    checkpoint_dir: str | Path,
    model_name: str = "attention_gru",
    device: str | None = None,
) -> tuple[torch.nn.Module, SequenceScaler, torch.device]:
    """Load any Pipeline W checkpoint directory (including outputs_900/3600/7200)."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_path = ckpt_dir / f"best_{model_name}.pt"
    scaler_path = ckpt_dir / "scaler.json"
    cfg_path = ckpt_dir / "model_config.json"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler not found: {scaler_path}")

    torch_device = pick_device(device)
    scaler_state = json.loads(scaler_path.read_text(encoding="utf-8"))
    scaler = SequenceScaler(tuple(scaler_state["cols"]))
    scaler.mean = np.asarray(scaler_state["mean"], dtype=np.float32)
    scaler.scale = np.asarray(scaler_state["scale"], dtype=np.float32)

    mcfg = (
        json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg_path.exists()
        else {"input_dim": FEATURE_DIM, "hidden_size": 64, "num_layers": 1, "attention_dim": 64, "dropout": 0.3}
    )
    model = build_model(
        model_name,
        input_dim=int(mcfg.get("input_dim", FEATURE_DIM)),
        hidden_size=int(mcfg.get("hidden_size", 64)),
        num_layers=int(mcfg.get("num_layers", 1)),
        attention_dim=int(mcfg.get("attention_dim", 64)),
        dropout=float(mcfg.get("dropout", 0.3)),
    ).to(torch_device)
    model.load_state_dict(torch.load(ckpt_path, map_location=torch_device, weights_only=True))
    model.eval()
    return model, scaler, torch_device


@torch.no_grad()
def predict_cascade_edges(
    edges: list[tuple[str, str, float]],
    checkpoint_dir: str | Path,
    observation_time: int = 3600,
    device: str | None = None,
) -> dict[str, Any]:
    """Run causal motif extraction + Bi-GRU inference on a single live cascade."""
    if not edges:
        raise ValueError("Provide at least one (src, dst, timestamp_sec) edge.")

    canonical = [CanonicalEdge(src=str(u), dst=str(v), t=float(t)) for u, v, t in edges]
    cascade = RawCascade(
        cascade_id="live_query",
        publish_time=0,
        edges=canonical,
        root_user=canonical[0].src,
    )
    parsed = extract_causal_features_from_cascade(
        cascade,
        observation_time=observation_time,
        horizon_seconds=max(observation_time + 1, 24 * 3600),
        min_observed=1,
        max_observed=100_000,
    )
    if parsed is None:
        raise ValueError("No valid edges inside the observation window.")

    model, scaler, torch_device = load_pretrained_bundle(checkpoint_dir, "attention_gru", device)
    seq_scaled = scaler.transform(parsed.features)
    x = torch.from_numpy(np.ascontiguousarray(seq_scaled)).unsqueeze(0).to(torch_device)
    mask = torch.zeros((1, seq_scaled.shape[0]), dtype=torch.bool, device=torch_device)

    pred_log2 = float(model(x, mask).item())
    pred_increment = max(0.0, float(math.pow(2.0, min(max(pred_log2, -30.0), 30.0)) - 1.0))

    attn_weights: list[float] = []
    if isinstance(model, CascadeAttentionGRURegressor):
        attn_weights = model.attention_weights(x, mask).squeeze(0).cpu().numpy().tolist()

    motif_counts = {
        FEATURE_NAMES[i]: int(parsed.features[:, i].sum())
        for i in range(5)
    }

    return {
        "predicted_log2_increment": round(pred_log2, 4),
        "predicted_increment_count": round(pred_increment, 2),
        "observed_events": int(parsed.features.shape[0]),
        "motif_counts": motif_counts,
        "attention_weights": [round(w, 5) for w in attn_weights],
    }
