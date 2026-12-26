"""HydroDiff v3 Daily S2S Forecasting & Terrain-Guided 0.5° -> 0.1° CorrDiff Package.

Owns:
- Deliverable A: HydroDiff-Daily-Direct (Lead-0, Days 1-30 / Weeks 1-4)
- Deliverable B: TerrainCorrDiff-0p1deg (0.5° -> 0.1° downscaling & L0-L5 cascade)
"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from HydroDiff.project_paths import experiment_dir, paths

DAILY_CACHE_DIR = paths.cache_dir
DAILY_RESULTS_DIR = experiment_dir("daily_v3")
DAILY_CKPT_DIR = DAILY_RESULTS_DIR / "checkpoints"
DAILY_FIG_DIR = DAILY_RESULTS_DIR / "figures"
DAILY_LOG_DIR = DAILY_RESULTS_DIR / "logs"

CHM_DAILY_DIR = paths.get_raw_data("中国逐日0.1°格点降水数据集V2/daily")
OMI_TXT_PATH = paths.get_raw_data("climate_indices/omi.1x.txt")
CHINA_SHP_PATH = REPO_ROOT / "utils" / "china0.shp"
CN_BORDER_GMT_PATH = REPO_ROOT / "utils" / "CN-border-La.gmt"

DAILY_0P5_CACHE = DAILY_CACHE_DIR / "daily_0p5deg_1994_2024.npz"
DAILY_0P1_DATA_NPY = DAILY_CACHE_DIR / "chm_daily_0p1_land_f16.npy"
DAILY_0P1_META_NPZ = DAILY_CACHE_DIR / "chm_daily_0p1_meta.npz"
HANDOFF_AGG_NPZ = DAILY_RESULTS_DIR / "daily_agg_multilead_preds.npz"
