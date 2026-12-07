"""Load config/neuroroute.yaml and expose repo paths."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
CONFIG_PATH = ROOT / "config" / "neuroroute.yaml"
DATA = ROOT / "data"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
ARTIFACTS = ROOT / "artifacts"
LOGS = ROOT / "logs"


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def reload_config() -> dict[str, Any]:
    load_config.cache_clear()
    return load_config()


def save_config(cfg: dict[str, Any]) -> None:
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True, width=120)
    load_config.cache_clear()


def model_tag(ladder_id: str) -> str:
    return load_config()["ladder"][ladder_id]["tag"]


def config_ids() -> list[str]:
    return list(load_config()["configs"].keys())
