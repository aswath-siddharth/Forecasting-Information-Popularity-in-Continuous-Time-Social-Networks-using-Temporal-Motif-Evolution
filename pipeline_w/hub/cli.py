"""CLI for the plug-and-play multi-dataset Pipeline W (CasMotif) Hub.

Examples:
    python -m pipeline_w.hub list
    python -m pipeline_w.hub add --name my_reddit --adapter edge_list_csv --source data/reddit.csv
    python -m pipeline_w.hub remove --name my_reddit
    python -m pipeline_w.hub run --datasets demo_synthetic --epochs 10
    python -m pipeline_w.hub predict --checkpoint-dir pipeline_w/outputs_3600 --edges "u0,u1,10;u0,u2,25;u1,u3,40"
"""

from __future__ import annotations

import argparse
import json
import sys

from .adapters import ADAPTER_REGISTRY
from .registry import DatasetRegistry
from .runner import predict_cascade_edges, run_benchmark
from .schema import DatasetConfig


def _cmd_list(args: argparse.Namespace) -> None:
    reg = DatasetRegistry(args.config_dir)
    items = reg.list_datasets()
    if not items:
        print(f"No datasets registered in {reg.config_dir}.")
        return
    print(f"{'NAME':<22}{'ENABLED':<10}{'ADAPTER':<16}{'OBS(s)':<10}{'SOURCE'}")
    print("-" * 86)
    for c in items:
        print(f"{c.name:<22}{str(c.enabled):<10}{c.adapter:<16}{c.observation_time:<10}{c.source_path or '(built-in)'}")


def _cmd_add(args: argparse.Namespace) -> None:
    reg = DatasetRegistry(args.config_dir)
    extra = json.loads(args.adapter_kwargs) if args.adapter_kwargs else {}
    cfg = DatasetConfig(
        name=args.name,
        adapter=args.adapter,
        source_path=args.source or "",
        enabled=not args.disabled,
        description=args.description or "",
        observation_time=args.observation_time,
        horizon_seconds=args.horizon,
        min_observed=args.min_observed,
        max_observed=args.max_observed,
        target=args.target,
        hour_filter=args.hour_filter,
        download_url=args.download_url or "",
        adapter_kwargs=extra,
    )
    path = reg.add(cfg, overwrite=True)
    print(f"Registered dataset '{cfg.name}' -> {path}")


def _cmd_remove(args: argparse.Namespace) -> None:
    reg = DatasetRegistry(args.config_dir)
    ok = reg.remove(args.name)
    if ok:
        print(f"Removed dataset '{args.name}'.")
    else:
        print(f"Dataset '{args.name}' was not found.", file=sys.stderr)
        sys.exit(1)


def _cmd_toggle(args: argparse.Namespace) -> None:
    reg = DatasetRegistry(args.config_dir)
    cfg = reg.set_enabled(args.name, args.enable)
    print(f"Dataset '{cfg.name}' enabled={cfg.enabled}")


def _cmd_run(args: argparse.Namespace) -> None:
    summary = run_benchmark(
        datasets=args.datasets if args.datasets else None,
        config_dir=args.config_dir,
        cache_root=args.cache_dir,
        output_root=args.output_dir,
        models=args.models,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_size=args.hidden_size,
        lr=args.lr,
        device=args.device,
        seed=args.seed,
        force_rebuild=args.force_rebuild,
    )
    print("\n" + "=" * 80)
    print(" MULTI-DATASET PIPELINE W LEADERBOARD")
    print("=" * 80)
    print(f"{'DATASET':<20}{'MSLE(log2)':>12}{'BASELINE':>12}{'MAE':>10}{'R2':>9}{'PCC':>8}{'AUC':>8}")
    print("-" * 80)
    for row in summary["leaderboard"]:
        msle = f"{row['MSLE_log2']:.4f}" if row["MSLE_log2"] is not None else "n/a"
        base = f"{row['Baseline_MSLE_log2']:.4f}" if row["Baseline_MSLE_log2"] is not None else "n/a"
        mae = f"{row['MAE_count']:.2f}" if row["MAE_count"] is not None else "n/a"
        r2 = f"{row['R2_log2']:.4f}" if row["R2_log2"] is not None else "n/a"
        pcc = f"{row['PCC_log2']:.4f}" if row["PCC_log2"] is not None else "n/a"
        auc = f"{row['ROC_AUC']:.4f}" if row["ROC_AUC"] is not None else "n/a"
        print(f"{row['dataset']:<20}{msle:>12}{base:>12}{mae:>10}{r2:>9}{pcc:>8}{auc:>8}")


def _cmd_predict(args: argparse.Namespace) -> None:
    edges = []
    for item in args.edges.split(";"):
        item = item.strip()
        if not item:
            continue
        u, v, t = [p.strip() for p in item.split(",")]
        edges.append((u, v, float(t)))
    out = predict_cascade_edges(
        edges=edges,
        checkpoint_dir=args.checkpoint_dir,
        observation_time=args.observation_time,
        device=args.device,
    )
    print(json.dumps(out, indent=2))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="casmotif-hub", description="Plug-and-play multi-dataset hub for Pipeline W.")
    p.add_argument("--config-dir", default=None, help="Directory containing dataset config files.")
    sub = p.add_subparsers(dest="command", required=True)

    sp_list = sub.add_parser("list", help="List all registered datasets.")
    sp_list.set_defaults(func=_cmd_list)

    sp_add = sub.add_parser("add", help="Register a new dataset.")
    sp_add.add_argument("--name", required=True)
    sp_add.add_argument("--adapter", required=True, choices=sorted(ADAPTER_REGISTRY.keys()))
    sp_add.add_argument("--source", default="")
    sp_add.add_argument("--description", default="")
    sp_add.add_argument("--observation-time", type=int, default=900)
    sp_add.add_argument("--horizon", type=int, default=24 * 3600)
    sp_add.add_argument("--min-observed", type=int, default=10)
    sp_add.add_argument("--max-observed", type=int, default=1000)
    sp_add.add_argument("--target", choices=["increment", "total"], default="increment")
    sp_add.add_argument("--hour-filter", action="store_true")
    sp_add.add_argument("--download-url", default="")
    sp_add.add_argument("--disabled", action="store_true")
    sp_add.add_argument("--adapter-kwargs", default="", help="JSON dict of adapter-specific kwargs.")
    sp_add.set_defaults(func=_cmd_add)

    sp_rm = sub.add_parser("remove", help="Remove a dataset from the registry.")
    sp_rm.add_argument("--name", required=True)
    sp_rm.set_defaults(func=_cmd_remove)

    sp_tg = sub.add_parser("toggle", help="Enable or disable a dataset.")
    sp_tg.add_argument("--name", required=True)
    grp = sp_tg.add_mutually_exclusive_group(required=True)
    grp.add_argument("--enable", action="store_true", dest="enable")
    grp.add_argument("--disable", action="store_false", dest="enable")
    sp_tg.set_defaults(func=_cmd_toggle)

    sp_run = sub.add_parser("run", help="Run Stage 1 + Stage 2 on selected or all enabled datasets.")
    sp_run.add_argument("--datasets", nargs="*", default=None, help="Dataset names (default: all enabled).")
    sp_run.add_argument("--cache-dir", default="hub_cache")
    sp_run.add_argument("--output-dir", default="hub_outputs")
    sp_run.add_argument("--models", nargs="+", default=["attention_gru", "mean_pool", "max_pool"])
    sp_run.add_argument("--epochs", type=int, default=30)
    sp_run.add_argument("--batch-size", type=int, default=64)
    sp_run.add_argument("--hidden-size", type=int, default=64)
    sp_run.add_argument("--lr", type=float, default=1e-3)
    sp_run.add_argument("--device", default=None)
    sp_run.add_argument("--seed", type=int, default=42)
    sp_run.add_argument("--force-rebuild", action="store_true")
    sp_run.set_defaults(func=_cmd_run)

    sp_pred = sub.add_parser("predict", help="Predict 24h popularity for a single cascade edge stream.")
    sp_pred.add_argument("--checkpoint-dir", default="pipeline_w/outputs_3600")
    sp_pred.add_argument("--edges", required=True, help="Semicolon-separated 'src,dst,t_sec' triples.")
    sp_pred.add_argument("--observation-time", type=int, default=3600)
    sp_pred.add_argument("--device", default=None)
    sp_pred.set_defaults(func=_cmd_predict)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
