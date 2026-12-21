"""Build strictly causal, zero-leakage multi-lead cache for ReMAP (Lead 0-5).

Reads raw CMA station daily rainfall, ECMWF SEAS5.1 multi-lead atmospheric/SST fields,
NOAA ERSST v5 monthly SST, and auxiliary NCEP CFSv2 / JMA CPS3 precipitation fields.
All outputs are written to `<HYDRO_WORKSPACE>/cache/ReMAP/remap_raw_v1/`.
No train/test climatologies, scalers, or EOF bases are baked into the raw cache.
"""

from __future__ import annotations

import calendar
import glob
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import RegularGridInterpolator, griddata

from ReMAP.paths_config import (
    MODEL_DATA_DIR,
    RAW_CACHE_DIR,
    get_ersst_dir,
    get_seas5_dir,
    get_station_dir,
    paths,
)

ATM_VARS = ("tp", "h200", "h500", "slp", "t2m", "t850", "u200", "u850", "v200", "v850")
WIDE_LAT_SLICE = slice(70.0, -20.0)   # 69.5 .. -19.5 (90 pts, 1 deg)
WIDE_LON_SLICE = slice(30.0, 180.0)   # 30.5 .. 179.5 (150 pts, 1 deg)
CHINA_LAT_IDX = slice(10, 70)         # 0-60N inside wide domain
CHINA_LON_IDX = slice(40, 110)        # 70-140E inside wide domain

# Corrupt or missing upper-level SEAS5 init files identified in raw audit
EXCLUDED_EC_INITS = {"201109", "201110", "201701"}


def _degmin_to_dec(raw: pd.Series) -> np.ndarray:
    deg = raw.abs() // 100
    minute = raw.abs() % 100
    if (minute > 60).any():
        bad = raw[minute > 60].head().tolist()
        raise ValueError(f"Invalid degree-minute coordinates: {bad}")
    dec = deg + minute / 60.0
    return np.where(raw >= 0, dec, -dec)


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


def build_obs_grid(
    obs_dir: Path,
    obs_dates: pd.DatetimeIndex,
    ref_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Grid monthly CMA station totals (mm/month) onto 0.5-deg China grid (120x140)."""
    t0 = time.time()
    files = sorted(glob.glob(str(obs_dir / "SURF_CLI_CHN_MUL_DAY-PRE-13011-*.TXT")))
    if not files:
        raise FileNotFoundError(f"No CMA station files found in {obs_dir}")
    print(f"Reading {len(files)} raw CMA station files...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        parts = list(ex.map(_read_one_station_file, files))
    df = pd.concat([p for p in parts if p is not None and not p.empty], ignore_index=True)
    df["Lat"] = _degmin_to_dec(df["Lat"])
    df["Long"] = _degmin_to_dec(df["Long"])
    df["time"] = pd.to_datetime(
        df["Year"].astype(str) + "-" + df["Month"].astype(str).str.zfill(2) + "-01"
    )

    target_lats = np.linspace(59.75, 0.25, 120, dtype=np.float32)
    target_lons = np.linspace(70.25, 139.75, 140, dtype=np.float32)
    lon2d, lat2d = np.meshgrid(target_lons, target_lats)

    stn_counts = df.groupby("Stn_No")["time"].count()
    stable_stns = stn_counts[stn_counts >= 100].index
    stn_meta = df[df["Stn_No"].isin(stable_stns)].groupby("Stn_No")[["Long", "Lat"]].median()
    china_hull = np.isfinite(
        griddata(stn_meta[["Long", "Lat"]].to_numpy(), np.ones(len(stn_meta)), (lon2d, lat2d), method="linear")
    )
    valid_mask = (china_hull & ref_mask) if (ref_mask is not None and ref_mask.shape == china_hull.shape) else china_hull

    by_date = {d: frame for d, frame in df.groupby("time")}
    obs_mm = np.full((len(obs_dates), 120, 140), np.nan, dtype=np.float32)
    for i, d in enumerate(obs_dates):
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
        obs_mm[i] = np.where(valid_mask, np.maximum(g, 0.0), np.nan).astype(np.float32)

    assert np.isfinite(obs_mm[:, valid_mask]).all(), "Non-finite obs_mm on valid_mask"
    print(f"Gridded obs_mm {obs_mm.shape}, valid={int(valid_mask.sum())} ({time.time() - t0:.1f}s)", flush=True)
    return obs_mm, valid_mask, target_lats, target_lons


def load_seas5_inits(seas_dir: Path, init_dates: pd.DatetimeIndex):
    """Load SEAS5.1 init(1993-08..2024-09) for leads 0..5 (tp in mm/day, atm wide, sst 2-deg)."""
    t0 = time.time()
    valid_inits = [d for d in init_dates if d.strftime("%Y%m") not in EXCLUDED_EC_INITS]
    n = len(valid_inits)
    ec_atm = np.empty((n, 6, len(ATM_VARS), 90, 150), dtype=np.float32)
    ec_sst = np.empty((n, 6, 90, 180), dtype=np.float32)

    for i, init_dt in enumerate(valid_inits):
        fpath = seas_dir / f"MODESv21_ecmwf_seas51_{init_dt:%Y%m}_monthly_em.nc"
        if not fpath.is_file():
            raise FileNotFoundError(fpath)
        with xr.open_dataset(fpath) as ds:
            t0_ts = pd.Timestamp(ds.time.values[0])
            if (t0_ts.year, t0_ts.month) != (init_dt.year, init_dt.month):
                raise ValueError(f"time[0] mismatch in {fpath}: {t0_ts}")
            wide = ds[list(ATM_VARS)].sel(latitude=WIDE_LAT_SLICE, longitude=WIDE_LON_SLICE).isel(time=slice(0, 6))
            arr = wide.to_array().transpose("time", "variable", "latitude", "longitude").values.astype(np.float32)
            if arr.shape != (6, 10, 90, 150) or not np.isfinite(arr).all():
                raise ValueError(f"Invalid SEAS5 wide shape or NaN in {fpath}: {arr.shape}")
            # Convert tp (channel 0) from m/s to mm/month using exact target calendar days
            for lead in range(6):
                t_dt = init_dt + pd.DateOffset(months=lead)
                days = calendar.monthrange(t_dt.year, t_dt.month)[1]
                arr[lead, 0] = np.maximum(arr[lead, 0] * (days * 86400.0 * 1000.0), 0.0)
            ec_atm[i] = arr

            sst = ds["sst"].isel(time=slice(0, 6)).values.astype(np.float32)
            sst = np.where((sst > 200.0) & (sst < 330.0), sst - 273.15, np.nan)
            s_blk = sst.reshape(6, 90, 2, 180, 2)
            with np.errstate(invalid="ignore"):
                ec_sst[i] = np.nanmean(s_blk, axis=(2, 4)).astype(np.float32)

        if (i + 1) % 60 == 0 or i + 1 == n:
            print(f"Loaded SEAS5 inits {i + 1}/{n} ({time.time() - t0:.1f}s)", flush=True)

    return pd.DatetimeIndex(valid_inits), ec_atm, ec_sst


def _issue_month(path: Path) -> pd.Timestamp:
    m = re.search(r"((?:19|20)\d{4})", path.name)
    if m is None:
        raise ValueError(f"No YYYYMM in {path.name}")
    return pd.Timestamp(f"{m.group(1)[:4]}-{m.group(1)[4:]}-01")


def _read_aux_tp_china(path: Path) -> np.ndarray:
    """Read auxiliary model (NCEP/JMA) precipitation (6, 60, 70) in mm/day on 1-deg China grid."""
    with xr.open_dataset(path) as ds:
        if "tp" in ds:
            var_name, factor = "tp", 86400.0 * 1000.0
        elif "precsfc" in ds:
            var_name, factor = "precsfc", 1.0
        else:
            raise KeyError(f"No precip var in {path}")
        lat_name = "latitude" if "latitude" in ds else "lat"
        lon_name = "longitude" if "longitude" in ds else "lon"
        lats = np.asarray(ds[lat_name].values)
        lons = np.asarray(ds[lon_name].values)
        coarse = np.median(np.abs(np.diff(lats))) > 1.1
        lat_idx = np.where((lats >= -3.0) & (lats <= 63.0))[0] if coarse else np.where((lats > 0.0) & (lats <= 60.0))[0]
        lon_idx = np.where((lons >= 67.0) & (lons <= 143.0))[0] if coarse else np.where((lons >= 70.0) & (lons < 140.0))[0]
        data = ds[var_name]
        lead_dim = [d for d in data.dims if d not in (lat_name, lon_name)][0]
        vals = (
            data.isel({lead_dim: slice(0, 6), lat_name: slice(lat_idx[0], lat_idx[-1] + 1), lon_name: slice(lon_idx[0], lon_idx[-1] + 1)})
            .transpose(lead_dim, lat_name, lon_name)
            .values.astype(np.float32)
            * factor
        )
        reg_lats, reg_lons = lats[lat_idx], lons[lon_idx]
    if vals.shape[1:] != (60, 70):
        t_lats = np.arange(59.5, -0.5, -1.0)
        t_lons = np.arange(70.5, 140.5, 1.0)
        if reg_lats[0] > reg_lats[-1]:
            reg_lats = reg_lats[::-1]
            vals = vals[:, ::-1]
        lg, xg = np.meshgrid(t_lats, t_lons, indexing="ij")
        pts = np.column_stack([lg.ravel(), xg.ravel()])
        vals = np.asarray(
            [RegularGridInterpolator((reg_lats, reg_lons), f, bounds_error=False, fill_value=None)(pts).reshape(60, 70) for f in vals],
            dtype=np.float32,
        )
    return np.maximum(vals, 0.0)


def load_aux_model_inits(model: str, init_dates: pd.DatetimeIndex):
    """Load NCEP or JMA monthly precip (mm/month) for leads 0..5 on China 60x70 grid."""
    t0 = time.time()
    if model == "NCEP":
        files = { _issue_month(p): p for p in sorted((MODEL_DATA_DIR / "MODESv2_ncep_cfs2").glob("*.nc")) }
        files.update({ _issue_month(p): p for p in sorted((MODEL_DATA_DIR / "MODESv21_ncep_cfs2").glob("*.nc")) })
    elif model == "JMA":
        files = { _issue_month(p): p for p in sorted((MODEL_DATA_DIR / "MODESv2_jma_cps3").glob("*.nc")) }
        files.update({ _issue_month(p): p for p in sorted((MODEL_DATA_DIR / "补全").glob("MODESv21_jma_cps3_*.nc")) })
    else:
        raise ValueError(model)

    out_dates, out_arr = [], []
    for init_dt in init_dates:
        if init_dt.strftime("%Y%m") in EXCLUDED_EC_INITS or init_dt not in files:
            continue
        try:
            vals = _read_aux_tp_china(files[init_dt])
            if vals.shape != (6, 60, 70) or not np.isfinite(vals).all():
                continue
            for lead in range(6):
                t_dt = init_dt + pd.DateOffset(months=lead)
                days = calendar.monthrange(t_dt.year, t_dt.month)[1]
                vals[lead] = np.maximum(vals[lead] * days, 0.0)
            out_dates.append(init_dt)
            out_arr.append(vals)
        except Exception:
            continue

    arr = np.asarray(out_arr, dtype=np.float32)
    print(f"Loaded {model} inits {arr.shape} in {time.time() - t0:.1f}s", flush=True)
    return pd.DatetimeIndex(out_dates), arr


def load_ersst_series(ersst_dir: Path, ersst_dates: pd.DatetimeIndex):
    """Load monthly NOAA ERSST v5 (1993-01..2024-09) on (89, 180) grid."""
    t0 = time.time()
    arr = np.empty((len(ersst_dates), 89, 180), dtype=np.float32)
    lats, lons = None, None
    for i, dt in enumerate(ersst_dates):
        fpath = ersst_dir / f"ersst.v5.{dt:%Y%m}.nc"
        if not fpath.is_file():
            raise FileNotFoundError(fpath)
        with xr.open_dataset(fpath) as ds:
            if lats is None:
                lats = ds["lat"].values.astype(np.float32)
                lons = ds["lon"].values.astype(np.float32)
            sst = ds["sst"].isel(time=0, lev=0).values.astype(np.float32)
            arr[i] = np.where((sst > -5.0) & (sst < 45.0), sst, np.nan)
    print(f"Loaded ERSST {arr.shape} in {time.time() - t0:.1f}s", flush=True)
    return arr, lats, lons


def build_raw_cache(force: bool = False) -> Path:
    RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW_CACHE_DIR / "manifest.json"
    if manifest_path.exists() and not force:
        print(f"Raw cache already exists at {RAW_CACHE_DIR}; skipping rebuild.", flush=True)
        return RAW_CACHE_DIR

    obs_dates = pd.date_range("1994-01-01", "2024-09-01", freq="MS")
    init_dates = pd.date_range("1993-08-01", "2024-09-01", freq="MS")
    ersst_dates = pd.date_range("1993-01-01", "2024-09-01", freq="MS")

    # Reuse exact China reference land mask if available for comparability
    ref_mask_path = paths.workspace_root / "cache" / "Lead1_Forecast" / "lead1_raw_v1" / "valid_mask.npy"
    ref_mask = np.load(ref_mask_path) if ref_mask_path.exists() else None

    obs_mm, valid_mask, china_lats, china_lons = build_obs_grid(get_station_dir(), obs_dates, ref_mask)
    ec_init_dates, ec_atm, ec_sst = load_seas5_inits(get_seas5_dir(), init_dates)
    ncep_init_dates, ncep_tp = load_aux_model_inits("NCEP", init_dates)
    jma_init_dates, jma_tp = load_aux_model_inits("JMA", init_dates)
    ersst_all, ersst_lats, ersst_lons = load_ersst_series(get_ersst_dir(), ersst_dates)

    np.save(RAW_CACHE_DIR / "obs_mm.npy", obs_mm)
    np.save(RAW_CACHE_DIR / "valid_mask.npy", valid_mask)
    np.save(RAW_CACHE_DIR / "china_lats.npy", china_lats)
    np.save(RAW_CACHE_DIR / "china_lons.npy", china_lons)
    np.save(RAW_CACHE_DIR / "ec_atm_by_init.npy", ec_atm)
    np.save(RAW_CACHE_DIR / "ec_sst_by_init.npy", ec_sst)
    np.save(RAW_CACHE_DIR / "ncep_tp_by_init.npy", ncep_tp)
    np.save(RAW_CACHE_DIR / "jma_tp_by_init.npy", jma_tp)
    np.save(RAW_CACHE_DIR / "ersst_monthly.npy", ersst_all)
    np.save(RAW_CACHE_DIR / "ersst_lats.npy", ersst_lats)
    np.save(RAW_CACHE_DIR / "ersst_lons.npy", ersst_lons)

    manifest = {
        "obs_dates": [d.strftime("%Y-%m-%d") for d in obs_dates],
        "ec_init_dates": [d.strftime("%Y-%m-%d") for d in ec_init_dates],
        "ncep_init_dates": [d.strftime("%Y-%m-%d") for d in ncep_init_dates],
        "jma_init_dates": [d.strftime("%Y-%m-%d") for d in jma_init_dates],
        "ersst_dates": [d.strftime("%Y-%m-%d") for d in ersst_dates],
        "excluded_ec_inits": sorted(EXCLUDED_EC_INITS),
        "atm_vars": list(ATM_VARS),
        "valid_grid_count": int(valid_mask.sum()),
        "causality_rule": "Target month M at Lead L is predicted strictly from init(M-L) forecasts and ERSST/obs lags <= min(M-L-1, M-2).",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved ReMAP raw cache to {RAW_CACHE_DIR}", flush=True)
    return RAW_CACHE_DIR


if __name__ == "__main__":
    build_raw_cache()
