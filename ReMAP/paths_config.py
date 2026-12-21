"""Workspace and raw-data path resolution for the ReMAP subproject."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.paths import SubprojectPaths

paths = SubprojectPaths(__file__, subproject_name="ReMAP").ensure_dirs()

RAW_CACHE_DIR = paths.cache_dir / "remap_raw_v1"
MODEL_DATA_DIR = paths.get_raw_data("model_data")


def get_station_dir() -> Path:
    env = os.getenv("STATION_DATA_PATH")
    return Path(env) if env else paths.get_raw_data("原始站点资料（有华南）")


def get_seas5_dir() -> Path:
    env = os.getenv("MODESV21_DATA_PATH")
    return Path(env) if env else (MODEL_DATA_DIR / "MODESv21_ecmwf_seas51")


def get_ersst_dir() -> Path:
    env = os.getenv("ERSST_DATA_PATH")
    return Path(env) if env else paths.get_raw_data("ersst_data")
