"""End-to-end verification of the plug-and-play multi-dataset Pipeline W Hub."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from pipeline_w.hub import (
    DatasetConfig,
    DatasetRegistry,
    predict_cascade_edges,
    run_benchmark,
)


def _write_sample_csv(path: Path, n_cascades: int = 30) -> None:
    """Create a realistic custom edge-list CSV dataset to test plug-and-play ingestion."""
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["cascade_id", "src", "dst", "timestamp", "publish_time", "total_popularity"])
        for c in range(n_cascades):
            cid = f"custom_{c:03d}"
            pub = 1_700_000_000 + c * 120
            is_viral = (c % 3 == 0)
            n_edges = 18 if is_viral else 11
            tot_pop = 250 if is_viral else 20
            t = 5.0
            for e in range(n_edges):
                u = "root" if (is_viral and e % 2 == 0) else f"u{e}"
                v = f"u{e + 1}"
                writer.writerow([cid, u, v, round(pub + t, 2), pub, tot_pop])
                t += 15.0 if is_viral else 45.0


def test_plug_and_play_lifecycle(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "datasets"
    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "outputs"
    reg = DatasetRegistry(cfg_dir)

    # 1. Add built-in synthetic dataset
    reg.add(DatasetConfig(
        name="syn_small",
        adapter="synthetic_demo",
        enabled=True,
        observation_time=900,
        adapter_kwargs={"n_cascades": 40, "seed": 7},
    ))

    # 2. Plug in a brand-new custom CSV dataset (zero model code edits)
    csv_path = tmp_path / "custom_social.csv"
    _write_sample_csv(csv_path, n_cascades=30)
    reg.add(DatasetConfig(
        name="custom_csv",
        adapter="edge_list_csv",
        source_path=str(csv_path),
        enabled=True,
        observation_time=900,
        min_observed=10,
    ))
    assert set(reg.names(enabled_only=True)) == {"syn_small", "custom_csv"}

    # 3. Run multi-dataset benchmark (Stage 1 cached + Stage 2 train/eval)
    summary = run_benchmark(
        datasets=["syn_small", "custom_csv"],
        config_dir=cfg_dir,
        cache_root=cache_dir,
        output_root=out_dir,
        models=["attention_gru", "mean_pool"],
        epochs=3,
        batch_size=16,
        hidden_size=32,
    )
    assert len(summary["leaderboard"]) == 2
    assert (out_dir / "benchmark_leaderboard.json").exists()
    for name in ("syn_small", "custom_csv"):
        assert (out_dir / name / "best_attention_gru.pt").exists()
        assert (out_dir / name / "scaler.json").exists()
        assert (out_dir / name / "evaluation_report.json").exists()

    # 4. Run live single-cascade inference using newly trained checkpoint
    pred = predict_cascade_edges(
        edges=[("u0", "u1", 10.0), ("u0", "u2", 25.0), ("u1", "u3", 45.0), ("u3", "u0", 80.0)],
        checkpoint_dir=out_dir / "custom_csv",
        observation_time=900,
    )
    assert pred["observed_events"] == 4
    assert len(pred["attention_weights"]) == 4
    assert abs(sum(pred["attention_weights"]) - 1.0) < 1e-3

    # 5. Remove custom dataset cleanly without affecting the other dataset
    assert reg.remove("custom_csv") is True
    assert reg.names() == ["syn_small"]


def test_pretrained_weibo_checkpoint_inference() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ckpt_dir = repo_root / "pipeline_w" / "outputs_3600"
    if not (ckpt_dir / "best_attention_gru.pt").exists():
        return
    pred = predict_cascade_edges(
        edges=[
            ("u0", "u1", 12.0), ("u0", "u2", 25.0), ("u0", "u3", 40.0),
            ("u1", "u4", 75.0), ("u4", "u5", 110.0), ("u2", "u0", 190.0),
        ],
        checkpoint_dir=ckpt_dir,
        observation_time=3600,
    )
    assert pred["observed_events"] == 6
    assert pred["predicted_increment_count"] >= 0.0
    assert pred["motif_counts"]["motif_star"] >= 2
    assert pred["motif_counts"]["motif_dyad"] >= 1
    assert abs(sum(pred["attention_weights"]) - 1.0) < 1e-3


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        test_plug_and_play_lifecycle(Path(td))
    test_pretrained_weibo_checkpoint_inference()
    print("ALL PLUG-AND-PLAY HUB TESTS PASSED!")
