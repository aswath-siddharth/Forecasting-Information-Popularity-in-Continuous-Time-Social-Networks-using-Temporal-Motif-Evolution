"""Gradio Cloud & Hugging Face Spaces Web App for CasMotif (Pipeline W).

Launch locally or in Google Colab (with public share link):
    python app.py --share

Or push directly to Hugging Face Spaces (SDK: Gradio, Python 3.10+).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import gradio as gr
import pandas as pd

from pipeline_w.hub import (
    ADAPTER_REGISTRY,
    DatasetConfig,
    DatasetRegistry,
    predict_cascade_edges,
    run_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = REPO_ROOT / "hub_uploads"
CACHE_DIR = REPO_ROOT / "hub_cache"
OUTPUT_DIR = REPO_ROOT / "hub_outputs"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

registry = DatasetRegistry(REPO_ROOT / "configs" / "datasets")


def _datasets_df() -> pd.DataFrame:
    rows = []
    for c in registry.list_datasets():
        rows.append({
            "Name": c.name,
            "Enabled": c.enabled,
            "Adapter": c.adapter,
            "Obs Window (s)": c.observation_time,
            "Horizon (s)": c.horizon_seconds,
            "Target": c.target,
            "Source": c.source_path or "(built-in)",
        })
    return pd.DataFrame(rows)


def _available_checkpoints() -> list[str]:
    candidates: list[Path] = []
    for base in (REPO_ROOT / "pipeline_w", OUTPUT_DIR):
        if not base.exists():
            continue
        for ckpt in sorted(base.rglob("best_attention_gru.pt")):
            if (ckpt.parent / "scaler.json").exists():
                candidates.append(ckpt.parent)
    return [str(p.relative_to(REPO_ROOT)) for p in candidates]


def _refresh_all():
    df = _datasets_df()
    names = registry.names()
    enabled = registry.names(enabled_only=True)
    ckpts = _available_checkpoints()
    return (
        df,
        gr.update(choices=names, value=names[0] if names else None),
        gr.update(choices=names, value=enabled),
        gr.update(choices=ckpts, value=ckpts[0] if ckpts else None),
    )


def ui_add_dataset(
    name: str,
    adapter: str,
    uploaded_file,
    source_path: str,
    obs_time: int,
    horizon: int,
    min_obs: int,
    max_obs: int,
    target: str,
    description: str,
):
    name = (name or "").strip().replace(" ", "_")
    if not name:
        return "Error: Please enter a dataset name.", *_refresh_all()

    resolved_source = (source_path or "").strip()
    if uploaded_file is not None:
        src_p = Path(uploaded_file.name if hasattr(uploaded_file, "name") else str(uploaded_file))
        dest_p = UPLOAD_DIR / f"{name}{src_p.suffix or '.csv'}"
        shutil.copy2(src_p, dest_p)
        resolved_source = str(dest_p.relative_to(REPO_ROOT))

    cfg = DatasetConfig(
        name=name,
        adapter=adapter,
        source_path=resolved_source,
        enabled=True,
        description=description or "",
        observation_time=int(obs_time),
        horizon_seconds=int(horizon),
        min_observed=int(min_obs),
        max_observed=int(max_obs),
        target=target,
    )
    saved = registry.add(cfg, overwrite=True)
    return f"Registered dataset '{cfg.name}' at {saved.relative_to(REPO_ROOT)}", *_refresh_all()


def ui_remove_dataset(name: str):
    if not name:
        return "Select a dataset to remove.", *_refresh_all()
    ok = registry.remove(name)
    msg = f"Removed dataset '{name}'." if ok else f"Dataset '{name}' not found."
    return msg, *_refresh_all()


def ui_toggle_dataset(name: str, enable: bool):
    if not name:
        return "Select a dataset first.", *_refresh_all()
    cfg = registry.set_enabled(name, enable)
    return f"Set '{cfg.name}' enabled={cfg.enabled}.", *_refresh_all()


def ui_run_benchmark(
    selected_datasets: list[str],
    models: list[str],
    epochs: int,
    hidden_size: int,
    batch_size: int,
):
    if not selected_datasets:
        return pd.DataFrame(), "Please select at least one dataset.", gr.update()
    if not models:
        models = ["attention_gru"]
    summary = run_benchmark(
        datasets=selected_datasets,
        config_dir=registry.config_dir,
        cache_root=CACHE_DIR,
        output_root=OUTPUT_DIR,
        models=models,
        epochs=int(epochs),
        hidden_size=int(hidden_size),
        batch_size=int(batch_size),
    )
    lb_df = pd.DataFrame(summary["leaderboard"])
    ckpts = _available_checkpoints()
    return (
        lb_df,
        json.dumps(summary["leaderboard"], indent=2),
        gr.update(choices=ckpts, value=ckpts[0] if ckpts else None),
    )


SAMPLE_EDGES = """u0, u1, 12
u0, u2, 25
u0, u3, 40
u1, u4, 75
u4, u5, 110
u5, u6, 155
u2, u0, 190
u3, u1, 230
u1, u0, 260
u0, u7, 310"""


def ui_predict_live(checkpoint_rel: str, obs_time: int, edges_text: str):
    if not checkpoint_rel:
        return "No checkpoint available.", pd.DataFrame(), pd.DataFrame()
    edges = []
    for line in (edges_text or "").strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        edges.append((parts[0], parts[1], float(parts[2])))

    res = predict_cascade_edges(
        edges=edges,
        checkpoint_dir=REPO_ROOT / checkpoint_rel,
        observation_time=int(obs_time),
    )
    summary_md = (
        f"### Forecast Result (`{checkpoint_rel}`)\n"
        f"- **Predicted 24h Popularity Increment:** `{res['predicted_increment_count']:.1f}` events "
        f"(`log2(y+1) = {res['predicted_log2_increment']:.4f}`)\n"
        f"- **Observed Events Processed:** `{res['observed_events']}`"
    )
    motif_df = pd.DataFrame(
        [{"Motif Class": k, "Count": v} for k, v in res["motif_counts"].items()]
    )
    attn_rows = [
        {"Event #": i + 1, "Edge": f"{u} -> {v}", "t (s)": t, "Attention Weight (alpha_j)": w}
        for i, ((u, v, t), w) in enumerate(zip(edges, res["attention_weights"]))
    ]
    return summary_md, motif_df, pd.DataFrame(attn_rows)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="CasMotif (Pipeline W) — Plug & Play Cloud Hub") as demo:
        gr.Markdown(
            "# CasMotif (Pipeline W) — Plug & Play Multi-Dataset Hub\n"
            "Causal Temporal Motifs ($G_{t^-}$) + Attentive Bi-GRU (49,824 params). "
            "Add/remove datasets without changing code, run controlled benchmarks, or inspect live cascade forecasts."
        )

        with gr.Tab("1. Plug & Play Datasets"):
            ds_table = gr.Dataframe(value=_datasets_df(), interactive=False, label="Registered Datasets")
            status_box = gr.Textbox(label="Status", interactive=False)

            with gr.Row():
                manage_dd = gr.Dropdown(choices=registry.names(), label="Select Dataset")
                btn_enable = gr.Button("Enable")
                btn_disable = gr.Button("Disable")
                btn_remove = gr.Button("Remove Dataset", variant="stop")

            gr.Markdown("### Add a New Dataset (Upload CSV/JSONL/Path File or Synthetic)")
            with gr.Row():
                new_name = gr.Textbox(label="Dataset Name", placeholder="e.g. my_reddit_2026")
                new_adapter = gr.Dropdown(
                    choices=sorted(ADAPTER_REGISTRY.keys()),
                    value="edge_list_csv",
                    label="Adapter",
                )
                new_target = gr.Dropdown(choices=["increment", "total"], value="increment", label="Target")
            with gr.Row():
                new_file = gr.File(label="Upload Raw Dataset File (Optional)")
                new_source = gr.Textbox(label="Or Local/Mounted Path", placeholder="data/my_edges.csv")
            with gr.Row():
                new_obs = gr.Number(value=900, label="Observation Window (s)")
                new_hor = gr.Number(value=86400, label="Prediction Horizon (s)")
                new_min = gr.Number(value=10, label="Min Observed")
                new_max = gr.Number(value=1000, label="Max Observed")
            new_desc = gr.Textbox(label="Description", placeholder="Short note about this dataset")
            btn_add = gr.Button("Add / Register Dataset", variant="primary")

        with gr.Tab("2. Train & Multi-Dataset Benchmark"):
            run_ds = gr.CheckboxGroup(
                choices=registry.names(),
                value=registry.names(enabled_only=True),
                label="Datasets to Benchmark (toggle any combination)",
            )
            with gr.Row():
                run_models = gr.CheckboxGroup(
                    choices=["attention_gru", "mean_pool", "max_pool"],
                    value=["attention_gru", "mean_pool"],
                    label="Models",
                )
                run_epochs = gr.Slider(1, 60, value=10, step=1, label="Epochs")
                run_hidden = gr.Slider(16, 128, value=64, step=16, label="GRU Hidden Size")
                run_bs = gr.Slider(16, 128, value=64, step=16, label="Batch Size")
            btn_run = gr.Button("Run Stage 1 (Cached Motifs) + Stage 2 (Train & Eval)", variant="primary")
            lb_table = gr.Dataframe(label="Multi-Dataset Leaderboard", interactive=False)
            lb_json = gr.Code(language="json", label="Raw Leaderboard JSON")

        with gr.Tab("3. Live Cascade Inference & Motif Inspector"):
            ckpts = _available_checkpoints()
            with gr.Row():
                ckpt_dd = gr.Dropdown(
                    choices=ckpts,
                    value=ckpts[0] if ckpts else None,
                    label="Pretrained Checkpoint (includes repo Weibo 900s/3600s/7200s)",
                )
                pred_obs = gr.Number(value=3600, label="Observation Window (s)")
            edges_in = gr.Textbox(
                value=SAMPLE_EDGES,
                lines=8,
                label="Cascade Edges (one per line: src, dst, timestamp_sec)",
            )
            btn_pred = gr.Button("Predict 24h Popularity & Inspect Motifs", variant="primary")
            pred_md = gr.Markdown()
            with gr.Row():
                motif_tbl = gr.Dataframe(label="Causal Temporal Motif Counts", interactive=False)
                attn_tbl = gr.Dataframe(label="Per-Event Attention Weights (alpha_j)", interactive=False)

        # Wire callbacks
        btn_add.click(
            ui_add_dataset,
            inputs=[new_name, new_adapter, new_file, new_source, new_obs, new_hor, new_min, new_max, new_target, new_desc],
            outputs=[status_box, ds_table, manage_dd, run_ds, ckpt_dd],
        )
        btn_remove.click(
            ui_remove_dataset,
            inputs=[manage_dd],
            outputs=[status_box, ds_table, manage_dd, run_ds, ckpt_dd],
        )
        btn_enable.click(
            lambda n: ui_toggle_dataset(n, True),
            inputs=[manage_dd],
            outputs=[status_box, ds_table, manage_dd, run_ds, ckpt_dd],
        )
        btn_disable.click(
            lambda n: ui_toggle_dataset(n, False),
            inputs=[manage_dd],
            outputs=[status_box, ds_table, manage_dd, run_ds, ckpt_dd],
        )
        btn_run.click(
            ui_run_benchmark,
            inputs=[run_ds, run_models, run_epochs, run_hidden, run_bs],
            outputs=[lb_table, lb_json, ckpt_dd],
        )
        btn_pred.click(
            ui_predict_live,
            inputs=[ckpt_dd, pred_obs, edges_in],
            outputs=[pred_md, motif_tbl, attn_tbl],
        )

    return demo


def main() -> None:
    p = argparse.ArgumentParser(description="Launch the CasMotif Pipeline W Gradio Cloud App.")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="Create a public Gradio share link (great for Colab).")
    args = p.parse_args()
    demo = build_demo()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
