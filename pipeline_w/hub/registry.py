"""Dynamic file-backed dataset registry for plug-and-play add / remove / toggle.

Datasets live as standalone JSON (or YAML if PyYAML is installed) files inside
``configs/datasets/``. Adding a dataset creates one config file; removing it
deletes that file—zero changes to model or training code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .schema import DatasetConfig


def _load_config_file(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise ImportError(
                f"PyYAML is required to read {path}. Install with `pip install pyyaml` or use .json."
            ) from exc
        return yaml.safe_load(text) or {}
    return json.loads(text)


class DatasetRegistry:
    """Manages plug-and-play dataset configs stored in a directory."""

    def __init__(self, config_dir: str | Path | None = None) -> None:
        if config_dir is None:
            # Default to <repo_root>/configs/datasets
            repo_root = Path(__file__).resolve().parents[2]
            config_dir = repo_root / "configs" / "datasets"
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)

    def _config_files(self) -> list[Path]:
        files: list[Path] = []
        for pattern in ("*.json", "*.yaml", "*.yml"):
            files.extend(self.config_dir.glob(pattern))
        return sorted(files)

    def list_datasets(self, enabled_only: bool = False) -> list[DatasetConfig]:
        configs: list[DatasetConfig] = []
        for path in self._config_files():
            data = _load_config_file(path)
            cfg = DatasetConfig.from_dict(data)
            if not enabled_only or cfg.enabled:
                configs.append(cfg)
        return configs

    def names(self, enabled_only: bool = False) -> list[str]:
        return [c.name for c in self.list_datasets(enabled_only=enabled_only)]

    def get(self, name: str) -> DatasetConfig:
        for cfg in self.list_datasets():
            if cfg.name == name:
                return cfg
        raise KeyError(
            f"Dataset '{name}' not found in {self.config_dir}. "
            f"Registered: {self.names()}"
        )

    def add(self, config: DatasetConfig, overwrite: bool = True) -> Path:
        safe_name = config.name.strip().replace(" ", "_")
        if not safe_name:
            raise ValueError("Dataset name cannot be empty.")
        config.name = safe_name
        out_path = self.config_dir / f"{safe_name}.json"
        if out_path.exists() and not overwrite:
            raise FileExistsError(f"Dataset config already exists: {out_path}")
        out_path.write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
        return out_path

    def remove(self, name: str) -> bool:
        removed = False
        for path in self._config_files():
            data = _load_config_file(path)
            if data.get("name") == name or path.stem == name:
                path.unlink()
                removed = True
        return removed

    def set_enabled(self, name: str, enabled: bool) -> DatasetConfig:
        cfg = self.get(name)
        cfg.enabled = bool(enabled)
        self.add(cfg, overwrite=True)
        return cfg

    def resolve(self, names: Iterable[str] | None = None) -> list[DatasetConfig]:
        if not names:
            return self.list_datasets(enabled_only=True)
        return [self.get(n) for n in names]
