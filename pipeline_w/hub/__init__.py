"""Plug-and-play multi-dataset cloud & Colab hub for Pipeline W (CasMotif)."""

from .adapters import ADAPTER_REGISTRY, BaseDatasetAdapter, get_adapter, register_adapter
from .registry import DatasetRegistry
from .runner import (
    load_pretrained_bundle,
    predict_cascade_edges,
    prepare_dataset,
    run_benchmark,
    train_and_evaluate_dataset,
)
from .schema import (
    CanonicalEdge,
    DatasetConfig,
    RawCascade,
    extract_causal_features_from_cascade,
)

__all__ = [
    "ADAPTER_REGISTRY",
    "BaseDatasetAdapter",
    "CanonicalEdge",
    "DatasetConfig",
    "DatasetRegistry",
    "RawCascade",
    "extract_causal_features_from_cascade",
    "get_adapter",
    "load_pretrained_bundle",
    "predict_cascade_edges",
    "prepare_dataset",
    "register_adapter",
    "run_benchmark",
    "train_and_evaluate_dataset",
]
