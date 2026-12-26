"""Causal Climate Indices, MJO (OMI), Land Memory & CHM_PRE_V2 Cache Builder (HydroDiff v3).

Strictly causal (``< init_dt``) for every feature indexed by ``init_dates``
(``1993-07-01 .. 2024-09-01``, 375 monthly initializations covering targets
``1994-01 .. 2024-09`` across all leads 0..5).

Outputs (under ``D:\\Hydro_Workspace\\cache\\HydroDiff\\``):
  1. ``causal_climate_land_memory.npz``
  2. ``chm_pre_v2_monthly_0p5deg_1960_2024.npz``
  3. ``chm_pre_v2_monthly_0p1deg_1994_2024.npz``

Strictly read-only with respect to ``D:\\DATA``. Handles Windows non-ASCII
NetCDF4 paths via ``open_nc_safe`` and filters CMFD V2.0 browser duplicates.
"""

from __future__ import annotations

import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import netCDF4 as nc
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from HydroDiff.project_paths import paths

CACHE_DIR = paths.cache_dir
ERSST_DIR = paths.get_raw_data("ersst_data")
CI_DIR = paths.get_raw_data("climate_indices")
CMFD_DIR = paths.get_raw_data("中国区域地面气象要素驱动数据集/Data_derived_01dy_010deg")
CHM_DIR = paths.get_raw_data("中国逐日0.1°格点降水数据集V2/daily")
HR_OBS_PATH = (
    paths.workspace_root
    / "cache"
    / "U_Net_3D"
    / "station_observations"
    / "hr_observations_ref1994_2010.npz"
)

OUT_CAUSAL = CACHE_DIR / "causal_climate_land_memory.npz"
OUT_CHM_0P5 = CACHE_DIR / "chm_pre_v2_monthly_0p5deg_1960_2024.npz"
OUT_CHM_0P1 = CACHE_DIR / "chm_pre_v2_monthly_0p1deg_1994_2024.npz"

CMFD_REGEX = re.compile(
    r"^(bcpr|rain|snow)_CMFD_V0200_B-01_01dy_010deg_(\d{6}-\d{6})\.nc$"
)

INIT_START = "1993-07-01"
INIT_END = "2024-09-01"
INIT_DATES = pd.date_range(INIT_START, INIT_END, freq="MS")

# ERSST v5 canonical regional boxes (lat_min, lat_max, lon_min, lon_max)
ERSST_BOXES: Dict[str, Tuple[float, float, float, float]] = {
    "nino34": (-5.0, 5.0, 190.0, 240.0),
    "nino3": (-5.0, 5.0, 210.0, 270.0),
    "nino4": (-5.0, 5.0, 160.0, 210.0),
    "nino12": (-10.0, 0.0, 270.0, 280.0),
    "wtio": (-10.0, 10.0, 50.0, 70.0),
    "setio": (-10.0, 0.0, 90.0, 110.0),
    "iobw": (-20.0, 20.0, 40.0, 110.0),
    "wnp": (10.0, 30.0, 120.0, 160.0),
    "kuroshio": (25.0, 42.0, 130.0, 165.0),
    "scs": (5.0, 22.0, 105.0, 122.0),
    "natl": (25.0, 45.0, 290.0, 340.0),
    "pdo_n": (30.0, 50.0, 150.0, 220.0),
    "eq_ind": (-10.0, 10.0, 40.0, 100.0),
}
# Extra EMI helper boxes (Ashok et al. 2007)
_EMI_C = (-10.0, 10.0, 165.0, 220.0)
_EMI_W = (-10.0, 20.0, 125.0, 145.0)
_EMI_E = (-15.0, 5.0, 250.0, 290.0)

ERSST_INDEX_NAMES: Tuple[str, ...] = tuple(ERSST_BOXES.keys()) + ("iod", "ip_grad", "emi")
ERSST_LAGS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)

PSL_INDEX_NAMES: Tuple[str, ...] = (
    "nino12",
    "nino3",
    "nino34",
    "nino4",
    "oni",
    "dmi",
    "pdo",
    "soi",
)
PSL_LAGS: Tuple[int, ...] = (1, 2, 3)

OMI_FEATURE_NAMES: Tuple[str, ...] = (
    "omi1_15d",
    "omi2_15d",
    "amp_15d",
    "omi1_5d",
    "omi2_5d",
    "amp_5d",
    "domi1_10d",
    "domi2_10d",
    "damp_10d",
    "phase_sin",
    "phase_cos",
)

# Regional summary boxes on 0.5° HR grid: (lat_min, lat_max, lon_min, lon_max)
REGION_NAMES: Tuple[str, ...] = ("tp_west", "tp_east", "ne_china", "nw_china", "china_mean")
REGION_BOXES: Dict[str, Tuple[float, float, float, float]] = {
    "tp_west": (27.0, 39.0, 78.0, 92.0),
    "tp_east": (27.0, 39.0, 92.0, 104.0),
    "ne_china": (40.0, 53.0, 118.0, 135.0),
    "nw_china": (36.0, 49.0, 75.0, 96.0),
    "china_mean": (18.0, 54.0, 72.0, 136.0),
}


@contextmanager
def open_nc_safe(path: Path) -> Iterator[nc.Dataset]:
    p = Path(path)
    cwd = os.getcwd()
    ds = None
    try:
        os.chdir(p.parent)
        ds = nc.Dataset(p.name, "r")
        yield ds
    finally:
        if ds is not None:
            try:
                ds.close()
            except Exception:
                pass
        os.chdir(cwd)


def _area_weighted_mean(
    field: np.ndarray, lats: np.ndarray, lons: np.ndarray, box: Tuple[float, float, float, float]
) -> float:
    lat0, lat1, lon0, lon1 = box
    lm = (lats >= lat0) & (lats <= lat1)
    xm = (lons >= lon0) & (lons <= lon1)
    sub = field[np.ix_(lm, xm)]
    w = np.repeat(np.cos(np.deg2rad(lats[lm]))[:, None], sub.shape[1], axis=1)
    fin = np.isfinite(sub)
    if not np.any(fin):
        return 0.0
    return float(np.sum(sub[fin] * w[fin]) / np.sum(w[fin]))


def build_ersst_features() -> Dict[str, np.ndarray]:
    print("[1/5] Building causal ERSST v5 features (lags 1..6 + 2° Indo-Pacific lag-1 field) ...")
    needed_yms = sorted(
        {
            (dt - pd.DateOffset(months=lag)).strftime("%Y%m")
            for dt in INIT_DATES
            for lag in ERSST_LAGS
        }
    )
    idx_map: Dict[str, np.ndarray] = {}
    field_map: Dict[str, np.ndarray] = {}
    ip_lats = None
    ip_lons = None

    for ym in needed_yms:
        fp = ERSST_DIR / f"ersst.v5.{ym}.nc"
        if not fp.exists():
            raise FileNotFoundError(f"Missing ERSST v5 file: {fp}")
        with open_nc_safe(fp) as ds:
            ssta = np.ma.filled(ds.variables["ssta"][0, 0, :, :], np.nan).astype(np.float32)
            ssta[ssta <= -900.0] = np.nan
            lats = np.asarray(ds.variables["lat"][:], dtype=np.float32)
            lons = np.asarray(ds.variables["lon"][:], dtype=np.float32)

        vals = {name: _area_weighted_mean(ssta, lats, lons, box) for name, box in ERSST_BOXES.items()}
        vals["iod"] = vals["wtio"] - vals["setio"]
        vals["ip_grad"] = vals["iobw"] - vals["nino34"]
        ec = _area_weighted_mean(ssta, lats, lons, _EMI_C)
        ew = _area_weighted_mean(ssta, lats, lons, _EMI_W)
        ee = _area_weighted_mean(ssta, lats, lons, _EMI_E)
        vals["emi"] = ec - 0.5 * (ew + ee)
        idx_map[ym] = np.asarray([vals[k] for k in ERSST_INDEX_NAMES], dtype=np.float32)

        lm = (lats >= -20.0) & (lats <= 60.0)
        xm = (lons >= 40.0) & (lons <= 280.0)
        field_map[ym] = ssta[np.ix_(lm, xm)]
        if ip_lats is None:
            ip_lats = lats[lm]
            ip_lons = lons[xm]

    ocean_mask = np.all(np.isfinite(np.stack(list(field_map.values()), axis=0)), axis=0)
    for ym in field_map:
        field_map[ym] = np.where(ocean_mask, field_map[ym], 0.0).astype(np.float32)

    ersst_idx_lags = np.empty((len(INIT_DATES), len(ERSST_LAGS), len(ERSST_INDEX_NAMES)), dtype=np.float32)
    ersst_field_lag1 = np.empty((len(INIT_DATES), len(ip_lats), len(ip_lons)), dtype=np.float32)
    for i, dt in enumerate(INIT_DATES):
        for li, lag in enumerate(ERSST_LAGS):
            ym = (dt - pd.DateOffset(months=lag)).strftime("%Y%m")
            ersst_idx_lags[i, li] = idx_map[ym]
        ersst_field_lag1[i] = field_map[(dt - pd.DateOffset(months=1)).strftime("%Y%m")]

    assert np.all(np.isfinite(ersst_idx_lags)) and np.all(np.isfinite(ersst_field_lag1))
    print(f"  ersst_idx_lags={ersst_idx_lags.shape}, ersst_field_lag1={ersst_field_lag1.shape}, ocean_px={int(ocean_mask.sum())}")
    return {
        "ersst_idx_lags": ersst_idx_lags,
        "ersst_index_names": np.asarray(ERSST_INDEX_NAMES),
        "ersst_lags": np.asarray(ERSST_LAGS, dtype=np.int32),
        "ersst_field_lag1": ersst_field_lag1,
        "ersst_ocean_mask": ocean_mask.astype(bool),
        "ersst_lats": ip_lats.astype(np.float32),
        "ersst_lons": ip_lons.astype(np.float32),
    }


def _parse_psl_data(fpath: Path) -> Dict[Tuple[int, int], float]:
    out: Dict[Tuple[int, int], float] = {}
    for line in fpath.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) == 13 and re.match(r"^(18|19|20)\d{2}$", parts[0]):
            yr = int(parts[0])
            for m in range(1, 13):
                try:
                    v = float(parts[m])
                except ValueError:
                    continue
                if v <= -90.0 or abs(v + 99.99) < 1e-3 or abs(v + 9999.0) < 1e-2:
                    out[(yr, m)] = np.nan
                else:
                    out[(yr, m)] = v
    return out


def build_psl_features() -> Dict[str, np.ndarray]:
    print("[2/5] Building causal PSL climate indices (lags 1..3, sentinel-verified) ...")
    file_map = {
        "nino12": "nina1.anom.data",
        "nino3": "nina3.anom.data",
        "nino34": "nina34.anom.data",
        "nino4": "nina4.anom.data",
        "oni": "oni.data",
        "dmi": "dmi.had.long.data",
        "pdo": "pdo.data",
        "soi": "soi.data",
    }
    tables = {k: _parse_psl_data(CI_DIR / fn) for k, fn in file_map.items()}
    arr = np.full((len(INIT_DATES), len(PSL_LAGS), len(PSL_INDEX_NAMES)), np.nan, dtype=np.float32)
    for i, dt in enumerate(INIT_DATES):
        for li, lag in enumerate(PSL_LAGS):
            lag_dt = dt - pd.DateOffset(months=lag)
            key = (lag_dt.year, lag_dt.month)
            for ji, name in enumerate(PSL_INDEX_NAMES):
                v = tables[name].get(key, np.nan)
                if np.isfinite(v):
                    arr[i, li, ji] = np.float32(v)
    valid = np.isfinite(arr)
    miss_total = int((~valid).sum())
    print(f"  psl_indices_lag1_to_lag3={arr.shape}, valid={int(valid.sum())}/{arr.size}, missing={miss_total}")
    if miss_total > 0:
        for ji, name in enumerate(PSL_INDEX_NAMES):
            nm = int((~valid[:, :, ji]).sum())
            if nm:
                print(f"    WARNING: {name} missing {nm} cells across init x lag")
    return {
        "psl_indices_lag1_to_lag3": np.nan_to_num(arr, nan=0.0).astype(np.float32),
        "psl_valid_mask": valid.astype(bool),
        "psl_index_names": np.asarray(PSL_INDEX_NAMES),
        "psl_lags": np.asarray(PSL_LAGS, dtype=np.int32),
    }


def build_omi_features() -> Dict[str, np.ndarray]:
    print("[3/5] Building strictly causal OMI (MJO) features from [init-15d, init-1d] ...")
    raw = np.loadtxt(CI_DIR / "omi.1x.txt")
    dates = pd.to_datetime(
        {"year": raw[:, 0].astype(int), "month": raw[:, 1].astype(int), "day": raw[:, 2].astype(int)}
    )
    df = pd.DataFrame({"omi1": raw[:, 3], "omi2": raw[:, 4], "amp": raw[:, 5]}, index=dates).sort_index()
    feats = np.empty((len(INIT_DATES), len(OMI_FEATURE_NAMES)), dtype=np.float32)

    for i, init_dt in enumerate(INIT_DATES):
        end_dt = init_dt - pd.Timedelta(days=1)
        start_15 = init_dt - pd.Timedelta(days=15)
        start_5 = init_dt - pd.Timedelta(days=5)
        end_first5 = init_dt - pd.Timedelta(days=11)

        w15 = df.loc[start_15:end_dt]
        w5 = df.loc[start_5:end_dt]
        w_early5 = df.loc[start_15:end_first5]
        if len(w15) != 15 or len(w5) != 5 or len(w_early5) != 5:
            raise ValueError(f"Incomplete OMI window for init={init_dt:%Y-%m-%d}: {len(w15)}, {len(w5)}, {len(w_early5)}")

        m15 = w15.mean().to_numpy(dtype=np.float64)
        m5 = w5.mean().to_numpy(dtype=np.float64)
        m_e5 = w_early5.mean().to_numpy(dtype=np.float64)
        tend = m5 - m_e5  # 10-day tendency (center day -3 minus center day -13)
        mag = max(float(np.hypot(m5[0], m5[1])), 1e-6)
        phase_sin = m5[1] / mag
        phase_cos = m5[0] / mag
        feats[i] = np.concatenate([m15, m5, tend, [phase_sin, phase_cos]]).astype(np.float32)

    assert np.all(np.isfinite(feats))
    print(f"  omi_features={feats.shape} (100% complete, zero NaNs)")
    return {
        "omi_features": feats,
        "omi_feature_names": np.asarray(OMI_FEATURE_NAMES),
    }


def _build_conservative_bin_matrix(
    src_coords: np.ndarray, dst_coords: np.ndarray, src_half: float, dst_half: float
) -> np.ndarray:
    """Exact 1D overlap-length conservative regridding matrix ``W`` of shape ``(len(dst), len(src))``."""
    w = np.zeros((len(dst_coords), len(src_coords)), dtype=np.float64)
    s_lo = src_coords - src_half
    s_hi = src_coords + src_half
    for i, dc in enumerate(dst_coords):
        d_lo = dc - dst_half
        d_hi = dc + dst_half
        ov = np.maximum(0.0, np.minimum(s_hi, d_hi) - np.maximum(s_lo, d_lo))
        w[i] = ov
    return w


def _regrid_conservative_2d(
    src_arr: np.ndarray,
    w_lat: np.ndarray,
    w_lon: np.ndarray,
    src_valid: np.ndarray | None = None,
) -> np.ndarray:
    """Conservatively area-average ``(..., H_src, W_src)`` -> ``(..., H_dst, W_dst)``."""
    is_2d = src_arr.ndim == 2
    x = src_arr[None, :, :] if is_2d else src_arr
    x64 = x.astype(np.float64)
    if src_valid is None:
        v = np.isfinite(x64)
    else:
        v = np.broadcast_to(src_valid, x64.shape) & np.isfinite(x64)
    xv = np.where(v, x64, 0.0)
    num = np.einsum("ih,thw,jw->tij", w_lat, xv, w_lon, optimize=True)
    den = np.einsum("ih,thw,jw->tij", w_lat, v.astype(np.float64), w_lon, optimize=True)
    out = np.where(den > 1e-9, num / np.maximum(den, 1e-9), np.nan).astype(np.float32)
    return out[0] if is_2d else out


def _regional_summaries(
    fields_0p5: np.ndarray, lats: np.ndarray, lons: np.ndarray, china_mask: np.ndarray
) -> np.ndarray:
    """Compute cos(lat)-weighted mean over 5 canonical regions for ``(N, C, H, W)``."""
    n, c, _, _ = fields_0p5.shape
    out = np.zeros((n, c, len(REGION_NAMES)), dtype=np.float32)
    cos_w = np.cos(np.deg2rad(lats.astype(np.float64)))[:, None]
    for ri, rname in enumerate(REGION_NAMES):
        lat0, lat1, lon0, lon1 = REGION_BOXES[rname]
        lm = (lats >= lat0) & (lats <= lat1)
        xm = (lons >= lon0) & (lons <= lon1)
        rm = china_mask & lm[:, None] & xm[None, :]
        w = np.where(rm, cos_w, 0.0)
        sub = np.nan_to_num(fields_0p5, nan=0.0)
        fin = np.isfinite(fields_0p5)
        num = np.einsum("nchw,hw->nc", sub * fin, w)
        den = np.einsum("nchw,hw->nc", fin.astype(np.float32), w.astype(np.float32))
        out[:, :, ri] = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
    return out


def build_cmfd_snow_features(
    hr_lats: np.ndarray, hr_lons: np.ndarray, china_mask: np.ndarray
) -> Dict[str, np.ndarray]:
    print("[4/5] Building causal CMFD V2.0 snow_30d / snow_90d (strictly < init_dt, regex filtered) ...")
    t0 = time.time()
    snow_files: Dict[int, Path] = {}
    ignored = []
    for p in sorted(CMFD_DIR.iterdir()):
        m = CMFD_REGEX.match(p.name)
        if not m:
            if p.name.startswith("snow"):
                ignored.append(p.name)
            continue
        if m.group(1) == "snow":
            yr = int(m.group(2)[:4])
            if 1993 <= yr <= 2024:
                snow_files[yr] = p
    assert len(snow_files) == 32, f"Expected 32 CMFD snow files 1993..2024, got {len(snow_files)}"

    # Read CMFD coordinates from 1993 file and build conservative regridder to (120, 140)
    with open_nc_safe(snow_files[1993]) as ds:
        c_lats = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        c_lons = np.asarray(ds.variables["lon"][:], dtype=np.float64)
    w_lat = _build_conservative_bin_matrix(c_lats, hr_lats.astype(np.float64), 0.05, 0.25)
    w_lon = _build_conservative_bin_matrix(c_lons, hr_lons.astype(np.float64), 0.05, 0.25)

    # Stream annual files into daily 0.5° snow (mm/day) via sliding deque/array (1993-01-01..2024-08-31)
    # Using a single contiguous float32 buffer of ~11566 x 120 x 140 = 777 MB? Even cleaner:
    # keep ONLY a rolling 90-day ring buffer! Tiny memory (~10 MB) and exact!
    ring = np.zeros((90, len(hr_lats), len(hr_lons)), dtype=np.float32)
    ring_pos = 0
    days_seen = 0
    init_set = {pd.Timestamp(d).date(): i for i, d in enumerate(INIT_DATES)}
    snow_feats = np.zeros((len(INIT_DATES), 2, len(hr_lats), len(hr_lons)), dtype=np.float32)
    filled = np.zeros(len(INIT_DATES), dtype=bool)
    cmfd_valid_mask = None

    for yr in range(1993, 2025):
        with open_nc_safe(snow_files[yr]) as ds:
            v = ds.variables["snow"]
            raw = np.ma.filled(v[:], np.nan).astype(np.float32)
        raw[raw > 1e10] = np.nan
        raw = np.maximum(raw, 0.0) * 86400.0  # kg m-2 s-1 -> mm/day
        if cmfd_valid_mask is None:
            cmfd_valid_mask = np.any(np.isfinite(raw), axis=0)
        # Regrid entire year to 0.5° in one vectorized einsum call
        year_0p5 = _regrid_conservative_2d(raw, w_lat, w_lon, src_valid=None)
        year_0p5 = np.nan_to_num(year_0p5, nan=0.0).astype(np.float32)

        n_days = year_0p5.shape[0]
        dates_yr = pd.date_range(f"{yr}-01-01", periods=n_days, freq="D")
        for di in range(n_days):
            cur_date = dates_yr[di].date()
            # If cur_date is an init_date (YYYY-MM-01), ring currently holds strictly < cur_date!
            idx = init_set.get(cur_date)
            if idx is not None:
                if days_seen >= 90:
                    s90 = ring.sum(axis=0)
                    last30_idx = (ring_pos - 1 - np.arange(30)) % 90
                    s30 = ring[last30_idx].sum(axis=0)
                    snow_feats[idx, 0] = s30
                    snow_feats[idx, 1] = s90
                    filled[idx] = True
            ring[ring_pos] = year_0p5[di]
            ring_pos = (ring_pos + 1) % 90
            days_seen += 1
        if yr == 2024:
            # Handle 2024-09-01 if it wasn't reached yet (file covers through 2024-12-31 so it was!)
            pass

    assert np.all(filled), f"Missing CMFD init dates: {int((~filled).sum())}"
    # Exclude CMFD V2.0 post-2019-12 border snowfall artifact (<=42.5N, >=125.0E)
    clean_mask = china_mask & ~((hr_lats[:, None] <= 42.5) & (hr_lons[None, :] >= 125.0))
    reg_raw = _regional_summaries(snow_feats, hr_lats, hr_lons, china_mask)
    reg = _regional_summaries(snow_feats, hr_lats, hr_lons, clean_mask)
    print(f"  cmfd_snow_0p5deg={snow_feats.shape}, regional={reg.shape}, elapsed={time.time()-t0:.1f}s, max={snow_feats.max():.1f} mm")
    return {
        "cmfd_snow_0p5deg": snow_feats,
        "cmfd_snow_regional": reg,
        "cmfd_snow_regional_raw": reg_raw,
        "cmfd_snow_clean_mask": clean_mask.astype(bool),
        "cmfd_snow_channel_names": np.asarray(["snow_30d_mm", "snow_90d_mm"]),
    }


def _max_rolling_5d(arr: np.ndarray) -> np.ndarray:
    """Max 5-day rolling sum along axis=0 of ``(D, H, W)`` (NaN-safe, zero-filled)."""
    x = np.nan_to_num(arr, nan=0.0).astype(np.float32)
    if x.shape[0] < 5:
        return x.sum(axis=0)
    cs = np.concatenate([np.zeros((1,) + x.shape[1:], dtype=np.float32), np.cumsum(x, axis=0)], axis=0)
    r5 = cs[5:] - cs[:-5]
    return r5.max(axis=0)


def build_chm_outputs(
    hr_lats: np.ndarray, hr_lons: np.ndarray, china_mask: np.ndarray
) -> Dict[str, np.ndarray]:
    print("[5/5] Processing CHM_PRE_V2 (1960..2024) -> monthly 0.5°/0.1° & causal API ...")
    t0 = time.time()

    with open_nc_safe(CHM_DIR / "CHM_PRE_V2_daily_1960.nc") as ds:
        chm_lats = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        chm_lons = np.asarray(ds.variables["lon"][:], dtype=np.float64)
    w_lat = _build_conservative_bin_matrix(chm_lats, hr_lats.astype(np.float64), 0.05, 0.25)
    w_lon = _build_conservative_bin_matrix(chm_lons, hr_lons.astype(np.float64), 0.05, 0.25)

    # 1960-01..2024-12 monthly 0.5° (780 months)
    m05_dates = pd.date_range("1960-01-01", "2024-12-01", freq="MS")
    chm_m05 = np.full((len(m05_dates), len(hr_lats), len(hr_lons)), np.nan, dtype=np.float32)
    m05_idx = 0

    # 1994-01..2024-09 monthly 0.1° (369 months)
    m01_dates = pd.date_range("1994-01-01", "2024-09-01", freq="MS")
    n01 = len(m01_dates)
    h01, w01 = len(chm_lats), len(chm_lons)
    chm_01_prec = np.full((n01, h01, w01), np.nan, dtype=np.float32)
    chm_01_r1 = np.zeros((n01, h01, w01), dtype=np.uint8)
    chm_01_r10 = np.zeros((n01, h01, w01), dtype=np.uint8)
    chm_01_r25 = np.zeros((n01, h01, w01), dtype=np.uint8)
    chm_01_rx1 = np.zeros((n01, h01, w01), dtype=np.float32)
    chm_01_rx5 = np.zeros((n01, h01, w01), dtype=np.float32)
    chm_01_sdii = np.zeros((n01, h01, w01), dtype=np.float32)
    m01_idx = 0
    valid_mask_0p1 = np.ones((h01, w01), dtype=bool)

    # Causal API state on 0.5° (exact exponential recursion starting 1992-01-01)
    k15, k45, k90 = np.float32(np.exp(-1.0 / 15.0)), np.float32(np.exp(-1.0 / 45.0)), np.float32(np.exp(-1.0 / 90.0))
    api15 = np.zeros((len(hr_lats), len(hr_lons)), dtype=np.float32)
    api45 = np.zeros((len(hr_lats), len(hr_lons)), dtype=np.float32)
    api90 = np.zeros((len(hr_lats), len(hr_lons)), dtype=np.float32)
    wet_ring = np.zeros((15, len(hr_lats), len(hr_lons)), dtype=np.float32)
    wet_pos = 0
    init_set = {pd.Timestamp(d).date(): i for i, d in enumerate(INIT_DATES)}
    api_feats = np.zeros((len(INIT_DATES), 4, len(hr_lats), len(hr_lons)), dtype=np.float32)
    api_filled = np.zeros(len(INIT_DATES), dtype=bool)

    for yr in range(1960, 2025):
        fp = CHM_DIR / f"CHM_PRE_V2_daily_{yr}.nc"
        with open_nc_safe(fp) as ds:
            daily = np.ma.filled(ds.variables["prec"][:], np.nan).astype(np.float32)
        # Clamp tiny negative numerical artifacts if any, keep real NaN mask
        daily = np.where(np.isfinite(daily), np.maximum(daily, 0.0), np.nan)
        if yr >= 1994:
            valid_mask_0p1 &= np.all(np.isfinite(daily), axis=0)

        dates_yr = pd.date_range(f"{yr}-01-01", periods=daily.shape[0], freq="D")

        # Update causal API strictly day-by-day for 1992..2024
        if yr >= 1992:
            d05 = _regrid_conservative_2d(daily, w_lat, w_lon)
            d05_z = np.nan_to_num(d05, nan=0.0).astype(np.float32)
            for di in range(d05_z.shape[0]):
                cur_d = dates_yr[di].date()
                idx = init_set.get(cur_d)
                if idx is not None:
                    api_feats[idx, 0] = api15
                    api_feats[idx, 1] = api45
                    api_feats[idx, 2] = api90
                    api_feats[idx, 3] = wet_ring.mean(axis=0)
                    api_filled[idx] = True
                p_day = d05_z[di]
                api15 = api15 * k15 + p_day
                api45 = api45 * k45 + p_day
                api90 = api90 * k90 + p_day
                wet_ring[wet_pos] = (p_day >= 1.0).astype(np.float32)
                wet_pos = (wet_pos + 1) % 15

        # Monthly aggregations
        for m in range(1, 13):
            sel = dates_yr.month == m
            sub = daily[sel]
            # 0.5° monthly sum: regrid monthly sum directly (exact linearity!)
            m_sum_01 = np.where(np.all(np.isfinite(sub), axis=0), np.nansum(sub, axis=0), np.nan).astype(np.float32)
            chm_m05[m05_idx] = _regrid_conservative_2d(m_sum_01, w_lat, w_lon)
            m05_idx += 1

            if (yr > 1994 or (yr == 1994 and m >= 1)) and (yr < 2024 or (yr == 2024 and m <= 9)):
                sub_z = np.nan_to_num(sub, nan=0.0)
                w1 = sub_z >= 1.0
                r1 = w1.sum(axis=0)
                chm_01_prec[m01_idx] = m_sum_01
                chm_01_r1[m01_idx] = r1.astype(np.uint8)
                chm_01_r10[m01_idx] = (sub_z >= 10.0).sum(axis=0).astype(np.uint8)
                chm_01_r25[m01_idx] = (sub_z >= 25.0).sum(axis=0).astype(np.uint8)
                chm_01_rx1[m01_idx] = sub_z.max(axis=0).astype(np.float32)
                chm_01_rx5[m01_idx] = _max_rolling_5d(sub_z)
                wet_sum = np.where(w1, sub_z, 0.0).sum(axis=0)
                chm_01_sdii[m01_idx] = np.where(r1 > 0, wet_sum / np.maximum(r1, 1), 0.0).astype(np.float32)
                m01_idx += 1

    assert m05_idx == len(m05_dates) and m01_idx == n01 and np.all(api_filled)
    valid_mask_0p5 = np.all(np.isfinite(chm_m05), axis=0)

    # Save 0.5° monthly CHM_PRE_V2
    np.savez_compressed(
        OUT_CHM_0P5,
        prec_mm=chm_m05,
        dates=np.asarray([d.strftime("%Y-%m-%d") for d in m05_dates], dtype="<U10"),
        latitudes=hr_lats.astype(np.float32),
        longitudes=hr_lons.astype(np.float32),
        valid_mask=valid_mask_0p5.astype(bool),
    )

    # Save 0.1° monthly CHM_PRE_V2 (mask non-China pixels to 0/NaN cleanly)
    np.savez_compressed(
        OUT_CHM_0P1,
        prec_mm=np.where(valid_mask_0p1[None, :, :], chm_01_prec, np.nan).astype(np.float32),
        r1mm=chm_01_r1,
        r10mm=chm_01_r10,
        r25mm=chm_01_r25,
        rx1day=chm_01_rx1,
        rx5day=chm_01_rx5,
        sdii=chm_01_sdii,
        dates=np.asarray([d.strftime("%Y-%m-%d") for d in m01_dates], dtype="<U10"),
        latitudes=chm_lats.astype(np.float32),
        longitudes=chm_lons.astype(np.float32),
        valid_mask_0p1=valid_mask_0p1.astype(bool),
    )

    # Cross-dataset verification: CHM_PRE_V2 (0.5°) vs hr_observations_ref1994_2010.npz
    hr_z = np.load(HR_OBS_PATH)
    hr_dates = pd.to_datetime(hr_z["dates"])
    hr_keep = hr_dates <= pd.Timestamp("2024-09-01")
    hr_mm = np.asarray(hr_z["precipitation_mm"][hr_keep], dtype=np.float32)
    m05_keep = (m05_dates >= pd.Timestamp("1994-01-01")) & (m05_dates <= pd.Timestamp("2024-09-01"))
    chm_cmp = chm_m05[m05_keep]
    both_mask = china_mask & valid_mask_0p5 & np.all(np.isfinite(hr_mm), axis=0) & np.all(np.isfinite(chm_cmp), axis=0)
    a = chm_cmp[:, both_mask].ravel()
    b = hr_mm[:, both_mask].ravel()
    corr_all = float(np.corrcoef(a, b)[0, 1])
    mae_all = float(np.mean(np.abs(a - b)))
    bias_all = float(np.mean(a - b))
    # Also compute monthly pattern corr mean
    m_corrs = [float(np.corrcoef(chm_cmp[t, both_mask], hr_mm[t, both_mask])[0, 1]) for t in range(chm_cmp.shape[0])]
    print(
        f"  CHM_PRE_V2 0.5° vs HR obs (1994-01..2024-09, n_cells={int(both_mask.sum())}):\n"
        f"    pooled corr={corr_all:.5f}, mean monthly spatial corr={np.mean(m_corrs):.5f}, "
        f"MAE={mae_all:.2f} mm/mo, bias={bias_all:+.2f} mm/mo"
    )
    print(f"  Saved {OUT_CHM_0P5.name} ({OUT_CHM_0P5.stat().st_size/1e6:.1f} MB, land_0p5={int(valid_mask_0p5.sum())})")
    print(f"  Saved {OUT_CHM_0P1.name} ({OUT_CHM_0P1.stat().st_size/1e6:.1f} MB, land_0p1={int(valid_mask_0p1.sum())})")
    print(f"  CHM processing elapsed={time.time()-t0:.1f}s")

    reg = _regional_summaries(api_feats, hr_lats, hr_lons, china_mask)
    return {
        "chm_api_0p5deg": api_feats,
        "chm_api_regional": reg,
        "chm_api_channel_names": np.asarray(["api_15d", "api_45d", "api_90d", "wet_freq_15d"]),
    }


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    hr_z = np.load(HR_OBS_PATH)
    hr_lats = np.asarray(hr_z["latitudes"], dtype=np.float32)
    hr_lons = np.asarray(hr_z["longitudes"], dtype=np.float32)
    hr_dates = pd.to_datetime(hr_z["dates"])
    hr_keep = hr_dates <= pd.Timestamp("2024-09-01")
    hr_mm = np.asarray(hr_z["precipitation_mm"][hr_keep], dtype=np.float32)
    china_mask = np.asarray(hr_z["valid_mask"], dtype=bool) & np.all(np.isfinite(hr_mm), axis=0)

    payload: Dict[str, np.ndarray] = {
        "init_dates": np.asarray([d.strftime("%Y-%m-%d") for d in INIT_DATES], dtype="<U10"),
        "region_names": np.asarray(REGION_NAMES),
        "latitudes": hr_lats,
        "longitudes": hr_lons,
        "china_mask": china_mask.astype(bool),
    }
    payload.update(build_ersst_features())
    payload.update(build_psl_features())
    payload.update(build_omi_features())
    payload.update(build_cmfd_snow_features(hr_lats, hr_lons, china_mask))
    payload.update(build_chm_outputs(hr_lats, hr_lons, china_mask))

    np.savez_compressed(OUT_CAUSAL, **payload)
    print(f"Saved {OUT_CAUSAL} ({OUT_CAUSAL.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
