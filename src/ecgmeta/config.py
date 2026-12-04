"""Configuration loading. Every YAML under configs/ is read through here so that paths and
values have exactly one source of truth (RULES.md points to these files)."""
from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(os.environ.get("ECGMETA_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_DIR = REPO_ROOT / "configs"


@functools.lru_cache(maxsize=None)
def load_yaml(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / (name if name.endswith(".yaml") else f"{name}.yaml")
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def thresholds() -> dict[str, Any]:
    return load_yaml("thresholds")


def taxonomy() -> dict[str, Any]:
    return load_yaml("taxonomy")


def consistency() -> dict[str, Any]:
    return load_yaml("consistency")


def lexicon() -> dict[str, Any]:
    return load_yaml("scp_lexicon")["codes"]


def certainty_cfg() -> dict[str, Any]:
    return load_yaml("certainty")


def models() -> dict[str, Any]:
    return load_yaml("models")


def experiments() -> dict[str, Any]:
    return load_yaml("experiments")


def ptbxl_plus_columns() -> dict[str, Any]:
    return load_yaml("ptbxl_plus_columns")


class Paths:
    """Resolved project paths (configs/paths.yaml). ECGMETA_DATA_ROOT overrides data_root."""

    def __init__(self) -> None:
        cfg = load_yaml("paths")
        data_root_env = os.environ.get("ECGMETA_DATA_ROOT")
        self._cfg = dict(cfg)
        if data_root_env:
            old = cfg["data_root"]
            for k, v in cfg.items():
                if isinstance(v, str) and v.startswith(old):
                    self._cfg[k] = v.replace(old, data_root_env, 1)

    def __getattr__(self, key: str) -> Path:
        try:
            value = self._cfg[key]
        except KeyError as exc:  # pragma: no cover
            raise AttributeError(key) from exc
        p = Path(value)
        return p if p.is_absolute() else REPO_ROOT / p


PATHS = Paths()

MEAS_FIELDS = ["HR", "PR", "QRS", "QT", "QTc", "AXIS"]
RENDER_FIELDS = ["HR", "PR", "QRS", "QTc", "AXIS"]


def error_split(error_type: str) -> str:
    return taxonomy()["error_types"][error_type]["split"]


def error_family(error_type: str) -> str:
    return taxonomy()["error_types"][error_type]["family"]


def all_error_types() -> list[str]:
    return list(taxonomy()["error_types"].keys())


def severity_weight(severity: str) -> float:
    return float(thresholds()["severity_weights"][severity])


def score_from_weight(total_weight: float) -> float:
    """Shared Struct-Rule / ECGJudge aggregation: 1 - W/(W+K) (RULES.md)."""
    k = float(thresholds()["score_K"])
    return 1.0 - total_weight / (total_weight + k)
