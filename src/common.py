"""Shared helpers: repo paths and config loading."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
CONFIG_DIR = REPO_ROOT / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "nasa_pcoe.yaml"


@lru_cache(maxsize=8)
def _load(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    return _load(str(Path(path).resolve()))


def cell_registry(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Flatten the regimes block into {cell_id: {regime, regime_group, cutoff_v, ...}}."""
    registry: dict[str, dict[str, Any]] = {}
    for regime_name, spec in cfg["regimes"].items():
        for cell_id, cutoff_v in spec["cells"].items():
            if cell_id in registry:
                raise ValueError(f"{cell_id} is assigned to more than one regime")
            registry[cell_id] = {
                "regime": regime_name,
                "regime_group": spec["regime_group"],
                "config_ambient_temp_c": spec.get("ambient_temp_c"),
                "discharge_profile": spec["discharge_profile"],
                "cutoff_v": float(cutoff_v),
            }
    return registry
