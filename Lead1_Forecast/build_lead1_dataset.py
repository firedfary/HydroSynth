"""Build strictly causal Lead-1 dataset cache from raw SEAS5, ERSST v5, and CMA stations.

All outputs are written to `<HYDRO_WORKSPACE>/cache/Lead1_Forecast/` via SubprojectPaths.
No train/val/test statistics are baked into the raw cache; every climatology, EOF, quantile
mapping, and scaler is fitted strictly on each fold's training split downstream.
"""

from __future__ import annotations

import calendar
import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xarray as xr
from scipy.interpolate import griddata

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.paths import SubprojectPaths

ATM_VARS = ("tp", "h200", "h500", "slp", "t2m", "t850", "u200", "u850", "v200", "v850")
# Wide Indo-Pacific-Eurasian domain: 20S-70N (90 pts), 30E-180E (150 pts) at 1 deg
WIDE_LAT_SLICE = slice(70.0, -20.0)   # 69.5 .. -19.5 (90 pts)
WIDE_LON_SLICE = slice(30.0, 180.0)   # 30.5 .. 179.5 (150 pts)
# China interior inside wide domain: 0-60N (lat idx 10:70), 70-140E (lon idx 40:110)
CHINA_LAT_IDX = slice(10, 70)
CHINA_LON_IDX = slice(40, 110)


def build_lead1_dates() -> pd.DatetimeIndex:
    """366 valid Lead-1 target months (1994-01..2024-09) excluding corrupt init(M-1) months."""
    all_dates = pd.date_range("1994-01-01", "2024-09-01", freq="MS")
    # Init files 201109, 201110 are HDF-corrupt; 201701 misses h200/u200/v200.
    # Their Lead-1 targets are 2011-10, 2011-11, 2017-02.
    excluded = pd.to_datetime(["2011-10-01", "2011-11-01", "2017-02-01"])
    dates = pd.DatetimeIndex(sorted(all_dates.difference(excluded)))
    assert len(dates) == 366, f"Expected 366 Lead-1 target months, got {len(dates)}"
    return dates


def _read_one_station_file(fpath: str) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(
            fpath,
            sep=r"\s+",
            header=None,
            usecols=[0, 1, 2, 4, 5, 9],
            names=["Stn_No", "Lat", "Long", "Year", "Month", "Precip"],
            encoding="utf-8",
            engine="c",
        )
        df["Precip"] = df["Precip"].replace([32700, 32766, 32001, 30001, 9999900], np.nan)
        df["Precip"] = df["Precip"] / 10.0  # 0.1 mm -> mm
        return df.groupby(["Stn_No", "Lat", "Long", "Year", "Month"], as_index=False)["Precip"].sum(
            min_count=1
        )
    except Exception:
        return None


def _degmin_to_dec(raw: pd.Series) -> np.ndarray:
    deg = raw.abs() // 100
    minute = raw.abs() % 100
    dec = deg + minute / 60.0
    return np.where(raw >= 0, dec, -dec)


def build_obs_grid(obs_dir: Path, dates: pd.DatetimeIndex, existing_hr_mask: np.ndarray | None):
    """Grid raw monthly station precipitation (mm/month) onto 0.5-deg China grid (120x140)."""
    t0 = time.time()
    files = sorted(glob.glob(str(obs_dir / "SURF_CLI_CHN_MUL_DAY-PRE-13011-*.TXT")))
    print(f"Reading {len(files)} raw station files...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        parts = list(ex.map(_read_one_station_file, files))
    df = pd.concat([p for p in parts if p is not None and not p.empty], ignore_index=True)
    df["Lat"] = _degmin_to_dec(df["Lat"])
    df["Long"] = _degmin_to_dec(df["Long"])
    df["time"] = pd.to_datetime(
        df["Year"].astype(str) + "-" + df["Month"].astype(str).str.zfill(2) + "-01"
    )
    print(f"Loaded {len(df)} station-month rows in {time.time() - t0:.1f}s", flush=True)

    target_lats = np.linspace(59.75, 0.25, 120, dtype=np.float32)
    target_lons = np.linspace(70.25, 139.75, 140, dtype=np.float32)
    lon2d, lat2d = np.meshgrid(target_lons, target_lats)

    stn_counts = df.groupby("Stn_No")["time"].count()
    stable_stns = stn_counts[stn_counts >= 100].index
    stn_meta = df[df["Stn_No"].isin(stable_stns)].groupby("Stn_No")[["Long", "Lat"]].median()
    china_hull = np.isfinite(
        griddata(stn_meta[["Long", "Lat"]].to_numpy(), np.ones(len(stn_meta)), (lon2d, lat2d), method="linear")
    )

    if existing_hr_mask is not None and existing_hr_mask.shape == china_hull.shape:
        valid_mask = china_hull & existing_hr_mask
    else:
        valid_mask = china_hull

    by_date = {d: frame for d, frame in df.groupby("time")}
    obs_mm = np.full((len(dates), 120, 140), np.nan, dtype=np.float32)
    for i, d in enumerate(dates):
        cur = by_date.get(d)
        if cur is None or len(cur) < 50:
            raise ValueError(f"Insufficient station records for {d:%Y-%m}")
        cur = cur.dropna(subset=["Precip"])
        pts = cur[["Long", "Lat"]].to_numpy()
        vals = np.maximum(cur["Precip"].to_numpy(dtype=np.float64), 0.0)
        g = griddata(pts, vals, (lon2d, lat2d), method="linear")
        miss = valid_mask & ~np.isfinite(g)
        if np.any(miss):
            g_near = griddata(pts, vals, (lon2d, lat2d), method="nearest")
            g = np.where(miss, g_near, g)
        g = np.where(valid_mask, np.maximum(g, 0.0), np.nan)
        obs_mm[i] = g.astype(np.float32)

    assert np.isfinite(obs_mm[:, valid_mask]).all(), "Non-finite observed mm on valid mask"
    print(f"Gridded obs_mm {obs_mm.shape}, valid cells={int(valid_mask.sum())}", flush=True)
    return obs_mm, valid_mask, target_lats, target_lons


def load_seas5_lead1(seas_dir: Path, dates: pd.DatetimeIndex):
    """Load wide-domain SEAS5 Lead-1 (time=1) & Lead-0 (time=0) from init(M-1) files."""
    t0 = time.time()
    n = len(dates)
    atm_l1 = np.empty((n, len(ATM_VARS), 90, 150), dtype=np.float32)
    atm_l0 = np.empty((n, len(ATM_VARS), 90, 150), dtype=np.float32)
    # Forecasted SST (downsampled to 2 deg: 90x180 global) at time=0 and time=1
    fcst_sst_l0 = np.empty((n, 90, 180), dtype=np.float32)
    fcst_sst_l1 = np.empty((n, 90, 180), dtype=np.float32)
    seas5_tp_mm_china = np.empty((n, 120, 140), dtype=np.float32)

    for i, dt in enumerate(dates):
        init_dt = dt - pd.DateOffset(months=1)
        fpath = seas_dir / f"MODESv21_ecmwf_seas51_{init_dt:%Y%m}_monthly_em.nc"
        if not fpath.is_file():
            raise FileNotFoundError(fpath)
        with xr.open_dataset(fpath) as ds:
            t0_ts = pd.Timestamp(ds.time.values[0])
            t1_ts = pd.Timestamp(ds.time.values[1])
            if (t0_ts.year, t0_ts.month) != (init_dt.year, init_dt.month):
                raise ValueError(f"time[0] mismatch in {fpath}: {t0_ts}")
            if (t1_ts.year, t1_ts.month) != (dt.year, dt.month):
                raise ValueError(f"time[1] mismatch in {fpath}: {t1_ts}")

            wide = ds[list(ATM_VARS)].sel(latitude=WIDE_LAT_SLICE, longitude=WIDE_LON_SLICE)
            a0 = wide.isel(time=0).to_array().values.astype(np.float32)
            a1 = wide.isel(time=1).to_array().values.astype(np.float32)
            if a1.shape != (10, 90, 150) or not np.isfinite(a1).all() or not np.isfinite(a0).all():
                raise ValueError(f"Bad wide shape or NaN in {fpath}: {a1.shape}")

            # Convert tp from m/s to mm/month using actual calendar days
            days_l0 = calendar.monthrange(init_dt.year, init_dt.month)[1]
            days_l1 = calendar.monthrange(dt.year, dt.month)[1]
            a0[0] = np.maximum(a0[0] * (days_l0 * 86400.0 * 1000.0), 0.0)
            a1[0] = np.maximum(a1[0] * (days_l1 * 86400.0 * 1000.0), 0.0)
            atm_l0[i] = a0
            atm_l1[i] = a1

            # Bilinear 2x upsample of China interior tp (60x70 -> 120x140), non-negative
            china_tp = torch.from_numpy(a1[0, CHINA_LAT_IDX, CHINA_LON_IDX])[None, None]
            up_tp = F.interpolate(china_tp, size=(120, 140), mode="bilinear", align_corners=False)[0, 0].numpy()
            seas5_tp_mm_china[i] = np.maximum(up_tp, 0.0)

            # Forecasted global SST at 1 deg -> 2 deg average (masking land < 200 K)
            for idx_t, out_arr in ((0, fcst_sst_l0), (1, fcst_sst_l1)):
                s = ds["sst"].isel(time=idx_t).values.astype(np.float32)
                s = np.where((s > 200.0) & (s < 330.0), s - 273.15, np.nan)
                # 180x360 -> 90x180 via 2x2 nanmean
                s_blk = s.reshape(90, 2, 180, 2)
                with np.errstate(invalid="ignore"):
                    s_2deg = np.nanmean(s_blk, axis=(1, 3))
                out_arr[i] = s_2deg.astype(np.float32)

        if (i + 1) % 60 == 0 or i + 1 == n:
            print(f"Loaded SEAS5 {i + 1}/{n} ({time.time() - t0:.1f}s)", flush=True)

    return atm_l1, atm_l0, seas5_tp_mm_china, fcst_sst_l1, fcst_sst_l0


def load_causal_ersst(ersst_dir: Path, dates: pd.DatetimeIndex):
    """Load strictly causal ERSST v5 lags M-7..M-2 (6 lags, oldest to newest) for Lead-1."""
    t0 = time.time()
    # Read all unique needed months once
    needed_yms = set()
    for dt in dates:
        for lag in range(2, 8):
            needed_yms.add((dt - pd.DateOffset(months=lag)).strftime("%Y%m"))
    cache = {}
    ersst_lats = None
    ersst_lons = None
    for ym in sorted(needed_yms):
        fpath = ersst_dir / f"ersst.v5.{ym}.nc"
        if not fpath.is_file():
            raise FileNotFoundError(fpath)
        with xr.open_dataset(fpath) as ds:
            if ersst_lats is None:
                ersst_lats = ds["lat"].values.astype(np.float32)
                ersst_lons = ds["lon"].values.astype(np.float32)
            sst = ds["sst"].isel(time=0, lev=0).values.astype(np.float32)
            sst = np.where((sst > -5.0) & (sst < 45.0), sst, np.nan)
            cache[ym] = sst

    n = len(dates)
    ersst_lags = np.empty((n, 6, 89, 180), dtype=np.float32)
    for i, dt in enumerate(dates):
        # lags [M-7, M-6, M-5, M-4, M-3, M-2] -> oldest to newest
        for k, lag in enumerate((7, 6, 5, 4, 3, 2)):
            ym = (dt - pd.DateOffset(months=lag)).strftime("%Y%m")
            ersst_lags[i, k] = cache[ym]

    print(f"Loaded causal ERSST lags {ersst_lags.shape} in {time.time() - t0:.1f}s", flush=True)
    return ersst_lags, ersst_lats, ersst_lons


def main():
    paths = SubprojectPaths(__file__).ensure_dirs()
    out_dir = paths.cache_dir / "lead1_raw_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        print(f"Cache already exists at {out_dir}; skipping rebuild.")
        return

    dates = build_lead1_dates()
    obs_dir = Path(os.environ["STATION_DATA_PATH"])
    seas_dir = Path(os.environ["MODESV21_DATA_PATH"])
    ersst_dir = Path(os.environ["ERSST_DATA_PATH"])

    # Load existing hr_data valid mask for exact China boundary consistency
    existing_hr_path = paths.workspace_root / "cache" / "U_Net_3D" / "prepared" / "hr_unet" / "hr_data.npy"
    existing_hr_mask = None
    if existing_hr_path.exists():
        hr_old = np.load(existing_hr_path, mmap_mode="r")
        existing_hr_mask = np.isfinite(hr_old).all(axis=0)
        print(f"Loaded reference hr_data valid mask: {int(existing_hr_mask.sum())} cells", flush=True)

    obs_mm, valid_mask, china_lats, china_lons = build_obs_grid(obs_dir, dates, existing_hr_mask)
    atm_l1, atm_l0, seas5_tp_mm, fcst_sst_l1, fcst_sst_l0 = load_seas5_lead1(seas_dir, dates)
    ersst_lags, ersst_lats, ersst_lons = load_causal_ersst(ersst_dir, dates)

    np.save(out_dir / "obs_mm.npy", obs_mm)
    np.save(out_dir / "valid_mask.npy", valid_mask)
    np.save(out_dir / "china_lats.npy", china_lats)
    np.save(out_dir / "china_lons.npy", china_lons)
    np.save(out_dir / "seas5_tp_mm.npy", seas5_tp_mm)
    np.save(out_dir / "atm_l1.npy", atm_l1)
    np.save(out_dir / "atm_l0.npy", atm_l0)
    np.save(out_dir / "fcst_sst_l1.npy", fcst_sst_l1)
    np.save(out_dir / "fcst_sst_l0.npy", fcst_sst_l0)
    np.save(out_dir / "ersst_lags.npy", ersst_lags)
    np.save(out_dir / "ersst_lats.npy", ersst_lats)
    np.save(out_dir / "ersst_lons.npy", ersst_lons)

    manifest = {
        "dates": [d.strftime("%Y-%m-%d") for d in dates],
        "n_months": len(dates),
        "excluded_target_months": ["2011-10-01", "2011-11-01", "2017-02-01"],
        "atm_vars": list(ATM_VARS),
        "wide_domain": {"lat": [69.5, -19.5], "lon": [30.5, 179.5], "shape": [90, 150]},
        "china_interior_slice": {"lat_idx": [10, 70], "lon_idx": [40, 110]},
        "china_grid": {"lat": [59.75, 0.25], "lon": [70.25, 139.75], "shape": [120, 140]},
        "valid_grid_count": int(valid_mask.sum()),
        "ersst_lag_offsets_months": [-7, -6, -5, -4, -3, -2],
        "causality_note": "Target month M is predicted from SEAS5 init(M-1) [time=0 is M-1, time=1 is M] and observed ERSST up to M-2.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved Lead-1 raw cache to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
