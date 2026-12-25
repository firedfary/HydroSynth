"""Leak-free Multi-Lead Raw Condition & Physics Feature Builder for HydroDiff v2.

Extracts raw ECMWF SEAS5 monthly ensemble mean fields across leads 0..5 from
``D:\\DATA\\model_data\\MODESv21_ecmwf_seas51\\``, aligns strictly to
``hr_observations_ref1994_2010.npz`` raw ``precipitation_mm``, and pairs with
strictly causal observed ERSST v5 SST/SSTA fields (``init - 1`` through ``init - 4``).

Zero cross-time statistics (no climatology, Z-score, EOF, or min-max) are computed
here. All temporal statistics are deferred strictly to ``build_fold_data`` (per fold)
in ``dataset.py`` to guarantee zero data leakage.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from HydroDiff.project_paths import paths

# Clean 8 core variables (drops noisy t2m, v200)
CORE_VARIABLES: Tuple[str, ...] = (
    "tp",
    "h200",
    "h500",
    "slp",
    "t850",
    "u200",
    "u850",
    "v850",
)
# Backward-compatibility alias for legacy scripts
VARIABLES_ORDER: Tuple[str, ...] = (
    "tp",
    "h200",
    "h500",
    "slp",
    "t2m",
    "t850",
    "u200",
    "u850",
    "v200",
    "v850",
)

LOCAL_DERIVED_NAMES: Tuple[str, ...] = (
    "wspd850",
    "ushear",
    "mfc_proxy",
    "tadv850",
    "h500_gx",
    "h500_gy",
)
WIDE_DERIVED_NAMES: Tuple[str, ...] = (
    "wspd850",
    "ushear",
    "mfc_proxy",
)

LOCAL_VAR_NAMES: Tuple[str, ...] = CORE_VARIABLES + LOCAL_DERIVED_NAMES
WIDE_VAR_NAMES: Tuple[str, ...] = CORE_VARIABLES + WIDE_DERIVED_NAMES

# Corrupt / incomplete SEAS5 init files verified on disk:
# 201109 & 201110: HDF read errors; 201701: missing h200, u200, v200
CORRUPT_INIT_YMS = frozenset({"201109", "201110", "201701"})
DEFAULT_EXCLUDED_DATES = ("2011-09-01", "2011-10-01", "2017-01-01")
DEFAULT_RAW_LR_CACHE = paths.cache_dir / "lr_ecmwf_lead0_raw.npz"
DEFAULT_MAX_TARGET_DATE = "2024-09-01"

# Wide Indo-Pacific-Eurasian domain
WIDE_LAT_RANGE = (70.0, -20.0)  # descending in SEAS5
WIDE_LON_RANGE = (30.0, 180.0)
WIDE_POOL_FACTOR = 4

# Causal ERSST v5 regional index definitions (lat_min, lat_max, lon_min, lon_max)
ERSST_REGIONS: Dict[str, Tuple[float, float, float, float]] = {
    "nino34": (-5.0, 5.0, 190.0, 240.0),
    "nino3": (-5.0, 5.0, 210.0, 270.0),
    "nino4": (-5.0, 5.0, 160.0, 210.0),
    "wtio": (-10.0, 10.0, 50.0, 70.0),
    "setio": (-10.0, 0.0, 90.0, 110.0),
    "wnp": (10.0, 30.0, 120.0, 160.0),
    "kuroshio": (25.0, 42.0, 130.0, 165.0),
    "scs": (5.0, 22.0, 105.0, 122.0),
    "natl": (25.0, 45.0, 290.0, 340.0),
    "pdo_n": (30.0, 50.0, 150.0, 220.0),
    "eq_ind": (-10.0, 10.0, 40.0, 100.0),
}
ERSST_INDEX_NAMES: Tuple[str, ...] = tuple(ERSST_REGIONS.keys()) + ("iod",)
ERSST_LAGS: Tuple[int, ...] = (1, 2, 3, 4)  # relative to init_month (init-1 .. init-4)

# Earth radius (m)
_R_EARTH = 6_371_000.0


def get_multilead_cache_path(lead_time: int, cache_dir: Optional[Path] = None) -> Path:
    """Canonical path for per-lead raw HydroDiff v2 cache."""
    base = Path(cache_dir) if cache_dir is not None else paths.cache_dir
    return base / f"hydrodiff_multilead_l{int(lead_time)}_raw.npz"


def get_hr_metadata_and_raw_mm(
    hr_npz_path: Optional[Path] = None,
    max_date: str = DEFAULT_MAX_TARGET_DATE,
) -> Dict[str, np.ndarray | pd.DatetimeIndex]:
    """Load target observation coordinates, dates, raw mm precip, and fixed land mask."""
    if hr_npz_path is None:
        hr_npz_path = (
            paths.workspace_root
            / "cache"
            / "U_Net_3D"
            / "station_observations"
            / "hr_observations_ref1994_2010.npz"
        )
    if not hr_npz_path.exists():
        raise FileNotFoundError(f"HR observation archive not found: {hr_npz_path}")

    npz = np.load(hr_npz_path)
    dates = pd.to_datetime(npz["dates"])
    keep = dates <= pd.Timestamp(max_date)

    aligned_dates = pd.DatetimeIndex(dates[keep])
    hr_mm = np.maximum(np.asarray(npz["precipitation_mm"][keep], dtype=np.float32), 0.0)
    hr_frac = np.asarray(npz["anomaly_fraction"][keep], dtype=np.float32)
    latitudes = np.asarray(npz["latitudes"], dtype=np.float32)
    longitudes = np.asarray(npz["longitudes"], dtype=np.float32)

    if "valid_mask" in npz:
        valid_mask = np.asarray(npz["valid_mask"], dtype=bool)
    else:
        valid_mask = np.all(np.isfinite(hr_mm), axis=0)
    # Guarantee zero NaNs inside valid_mask across all retained months
    valid_mask = valid_mask & np.all(np.isfinite(hr_mm), axis=0)

    return {
        "dates": aligned_dates,
        "hr_mm": hr_mm,
        "hr_frac": hr_frac,
        "latitudes": latitudes,
        "longitudes": longitudes,
        "valid_mask": valid_mask,
    }


def get_hr_metadata_and_aligned_dates(
    hr_npz_path: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """Backward-compatible helper returning legacy Lead-0 HR anomaly array."""
    meta = get_hr_metadata_and_raw_mm(hr_npz_path=hr_npz_path)
    dates = meta["dates"]
    excluded = set(pd.to_datetime(DEFAULT_EXCLUDED_DATES))
    mask = ~dates.isin(excluded)
    return (
        meta["latitudes"],
        meta["longitudes"],
        pd.DatetimeIndex(dates[mask]),
        meta["hr_frac"][mask],
    )


def _spherical_gradients(
    field: np.ndarray,
    lats_1d: np.ndarray,
    lons_1d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (df/dx, df/dy) in SI units per meter on a regular lat-lon grid.

    Handles both ascending and descending latitude arrays safely.
    """
    lat_rad = np.deg2rad(np.asarray(lats_1d, dtype=np.float64))
    lon_rad = np.deg2rad(np.asarray(lons_1d, dtype=np.float64))
    cos_lat = np.maximum(np.cos(lat_rad), 0.1)  # prevent pole blow-up

    df_dy = np.gradient(field.astype(np.float64), lat_rad, axis=0, edge_order=1) / _R_EARTH
    df_dx = (
        np.gradient(field.astype(np.float64), lon_rad, axis=1, edge_order=1)
        / (_R_EARTH * cos_lat[:, None])
    )
    return df_dx.astype(np.float32), df_dy.astype(np.float32)


def _compute_physics_channels(
    core_arr: np.ndarray,
    lats_1d: np.ndarray,
    lons_1d: np.ndarray,
    include_full: bool = True,
) -> np.ndarray:
    """Append zero-new-data physics-guided derived channels to ``CORE_VARIABLES``.

    Input ``core_arr`` shape: ``(8, H, W)`` ordered as
    ``[tp, h200, h500, slp, t850, u200, u850, v850]``.
    Returns shape ``(14, H, W)`` if ``include_full=True`` else ``(11, H, W)``.
    """
    h500 = core_arr[2]
    t850 = core_arr[4]
    u200 = core_arr[5]
    u850 = core_arr[6]
    v850 = core_arr[7]

    # 1. 850 hPa wind speed
    wspd850 = np.sqrt(u850 * u850 + v850 * v850).astype(np.float32)
    # 2. Vertical zonal wind shear (200 - 850 hPa)
    ushear = (u200 - u850).astype(np.float32)
    # 3. Moisture flux convergence proxy: -div(e_s(t850) * V850)
    t_c = np.clip(t850.astype(np.float64) - 273.15, -80.0, 60.0)
    es = 6.112 * np.exp(17.67 * t_c / (t_c + 243.5))  # hPa (Clausius-Clapeyron)
    qu = (es * u850).astype(np.float32)
    qv = (es * v850).astype(np.float32)
    dqu_dx, _ = _spherical_gradients(qu, lats_1d, lons_1d)
    _, dqv_dy = _spherical_gradients(qv, lats_1d, lons_1d)
    mfc_proxy = -(dqu_dx + dqv_dy).astype(np.float32)

    if not include_full:
        derived = np.stack([wspd850, ushear, mfc_proxy], axis=0)
        return np.concatenate([core_arr.astype(np.float32), derived], axis=0)

    # 4. 850 hPa thermal advection: -(u * dT/dx + v * dT/dy)
    dt_dx, dt_dy = _spherical_gradients(t850, lats_1d, lons_1d)
    tadv850 = -(u850 * dt_dx + v850 * dt_dy).astype(np.float32)
    # 5. 500 hPa geopotential height gradients (steering flow proxy)
    h500_gx, h500_gy = _spherical_gradients(h500, lats_1d, lons_1d)

    derived = np.stack([wspd850, ushear, mfc_proxy, tadv850, h500_gx, h500_gy], axis=0)
    return np.concatenate([core_arr.astype(np.float32), derived], axis=0)


def _pool_wide_grid(arr: np.ndarray, lats: np.ndarray, lons: np.ndarray, factor: int = 4):
    """Block average-pool (C, H, W) array by factor x factor."""
    c, h, w = arr.shape
    h_trim = (h // factor) * factor
    w_trim = (w // factor) * factor
    arr_t = arr[:, :h_trim, :w_trim]
    pooled = arr_t.reshape(c, h_trim // factor, factor, w_trim // factor, factor).mean(axis=(2, 4))
    lat_p = lats[:h_trim].reshape(h_trim // factor, factor).mean(axis=1)
    lon_p = lons[:w_trim].reshape(w_trim // factor, factor).mean(axis=1)
    return pooled.astype(np.float32), lat_p.astype(np.float32), lon_p.astype(np.float32)


def _load_ersst_month(
    ersst_dir: Path,
    ym_str: str,
    pool_factor: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load one ERSST v5 month and return (regional_indices[12], ssta_indo_pac_pooled, lat_p, lon_p)."""
    fpath = ersst_dir / f"ersst.v5.{ym_str}.nc"
    if not fpath.exists():
        raise FileNotFoundError(f"Missing ERSST v5 file: {fpath}")

    with xr.open_dataset(fpath) as ds:
        ssta = ds["ssta"].isel(time=0, lev=0).to_numpy().astype(np.float32)
        lats = ds["lat"].to_numpy().astype(np.float32)
        lons = ds["lon"].to_numpy().astype(np.float32)

    # Regional indices using area-weighted cos(lat) nanmean
    cos_lat = np.cos(np.deg2rad(lats))
    reg_vals = {}
    for name, (lat0, lat1, lon0, lon1) in ERSST_REGIONS.items():
        lat_m = (lats >= lat0) & (lats <= lat1)
        lon_m = (lons >= lon0) & (lons <= lon1)
        sub = ssta[np.ix_(lat_m, lon_m)]
        w_sub = np.repeat(cos_lat[lat_m][:, None], sub.shape[1], axis=1)
        finite = np.isfinite(sub)
        if np.any(finite):
            reg_vals[name] = float(np.sum(sub[finite] * w_sub[finite]) / np.sum(w_sub[finite]))
        else:
            reg_vals[name] = 0.0
    reg_vals["iod"] = reg_vals["wtio"] - reg_vals["setio"]
    idx_vec = np.asarray([reg_vals[k] for k in ERSST_INDEX_NAMES], dtype=np.float32)

    # Indo-Pacific SSTA field (20S..60N, 40E..280E) pooled 2x2 -> ~4° grid
    lat_m = (lats >= -20.0) & (lats <= 60.0)
    lon_m = (lons >= 40.0) & (lons <= 280.0)
    sub = ssta[np.ix_(lat_m, lon_m)]
    sub_lats = lats[lat_m]
    sub_lons = lons[lon_m]
    h_t = (sub.shape[0] // pool_factor) * pool_factor
    w_t = (sub.shape[1] // pool_factor) * pool_factor
    blocks = sub[:h_t, :w_t].reshape(h_t // pool_factor, pool_factor, w_t // pool_factor, pool_factor)
    with np.errstate(all="ignore"):
        pooled = np.nanmean(blocks, axis=(1, 3)).astype(np.float32)
    lat_p = sub_lats[:h_t].reshape(h_t // pool_factor, pool_factor).mean(axis=1).astype(np.float32)
    lon_p = sub_lons[:w_t].reshape(w_t // pool_factor, pool_factor).mean(axis=1).astype(np.float32)
    return idx_vec, pooled, lat_p, lon_p


def _tp_ms_to_mm_month(tp_ms: np.ndarray, dt: pd.Timestamp) -> np.ndarray:
    """Convert precipitation rate (m/s) to mm/month using exact calendar days."""
    return (tp_ms * (float(dt.days_in_month) * 86400.0 * 1000.0)).astype(np.float32)


def build_all_multilead_caches(
    leads: Sequence[int] = (0, 1, 2, 3),
    cache_dir: Optional[Path] = None,
    hr_npz_path: Optional[Path] = None,
    overwrite: bool = False,
) -> Dict[int, Path]:
    """Build per-lead raw caches in a single pass over SEAS5 & ERSST NetCDF files."""
    leads_tuple = tuple(int(k) for k in leads)
    for k in leads_tuple:
        if k < 0 or k > 5:
            raise ValueError(f"SEAS5 lead_time must be in 0..5, got {k}")

    out_paths = {k: get_multilead_cache_path(k, cache_dir=cache_dir) for k in leads_tuple}
    missing_leads = [k for k in leads_tuple if overwrite or not out_paths[k].exists()]
    if not missing_leads:
        return out_paths

    meta = get_hr_metadata_and_raw_mm(hr_npz_path=hr_npz_path)
    hr_dates: pd.DatetimeIndex = meta["dates"]
    hr_mm: np.ndarray = meta["hr_mm"]
    hr_lats: np.ndarray = meta["latitudes"]
    hr_lons: np.ndarray = meta["longitudes"]
    valid_mask: np.ndarray = meta["valid_mask"]

    nc_dir = paths.get_raw_data("model_data/MODESv21_ecmwf_seas51")
    ersst_dir = paths.get_raw_data("ersst_data")
    if not nc_dir.exists():
        raise FileNotFoundError(f"ECMWF SEAS5 directory not found: {nc_dir}")
    if not ersst_dir.exists():
        raise FileNotFoundError(f"ERSST v5 directory not found: {ersst_dir}")

    # Map target timestamp -> HR index
    date_to_hr_idx = {(d.year, d.month): i for i, d in enumerate(hr_dates)}

    # Collect required init dates per lead
    lead_records: Dict[int, List[Tuple[int, pd.Timestamp, pd.Timestamp]]] = {k: [] for k in missing_leads}
    needed_inits: set[pd.Timestamp] = set()
    needed_ersst_yms: set[str] = set()

    for hr_idx, target_dt in enumerate(hr_dates):
        for k in missing_leads:
            init_dt = target_dt - pd.DateOffset(months=k)
            init_ym = init_dt.strftime("%Y%m")
            if init_ym in CORRUPT_INIT_YMS:
                continue
            fpath = nc_dir / f"MODESv21_ecmwf_seas51_{init_ym}_monthly_em.nc"
            if not fpath.exists():
                continue
            lead_records[k].append((hr_idx, target_dt, init_dt))
            needed_inits.add(init_dt)
            for lag in ERSST_LAGS:
                lag_dt = init_dt - pd.DateOffset(months=lag)
                needed_ersst_yms.add(lag_dt.strftime("%Y%m"))

    # Pre-load all needed ERSST v5 months once
    ersst_idx_map: Dict[str, np.ndarray] = {}
    ersst_field_map: Dict[str, np.ndarray] = {}
    ersst_lats = None
    ersst_lons = None
    for ym_str in sorted(needed_ersst_yms):
        idx_vec, field_p, lat_p, lon_p = _load_ersst_month(ersst_dir, ym_str, pool_factor=2)
        ersst_idx_map[ym_str] = idx_vec
        ersst_field_map[ym_str] = field_p
        if ersst_lats is None:
            ersst_lats, ersst_lons = lat_p, lon_p

    # Determine ocean mask across ERSST fields (True where finite in all months)
    stacked_sst = np.stack(list(ersst_field_map.values()), axis=0)
    ersst_ocean_mask = np.all(np.isfinite(stacked_sst), axis=0)
    for ym_str in ersst_field_map:
        ersst_field_map[ym_str] = np.nan_to_num(ersst_field_map[ym_str], nan=0.0).astype(np.float32)

    # Pre-allocate per-lead buffers
    buffers: Dict[int, Dict[str, list]] = {
        k: {
            "lr_local": [],
            "lr_wide": [],
            "adj_tp_local": [],
            "adj_months": [],
            "hr_mm": [],
            "ersst_idx_lags": [],
            "ersst_field_lag1": [],
            "dates": [],
            "init_dates": [],
            "months": [],
        }
        for k in missing_leads
    }
    wide_lats = None
    wide_lons = None

    # Map init_dt -> list of (k, hr_idx, target_dt)
    init_to_tasks: Dict[pd.Timestamp, List[Tuple[int, int, pd.Timestamp]]] = {}
    for k, recs in lead_records.items():
        for hr_idx, target_dt, init_dt in recs:
            init_to_tasks.setdefault(init_dt, []).append((k, hr_idx, target_dt))

    # Single pass over SEAS5 init files
    for init_dt in sorted(init_to_tasks.keys()):
        init_ym = init_dt.strftime("%Y%m")
        fpath = nc_dir / f"MODESv21_ecmwf_seas51_{init_ym}_monthly_em.nc"
        tasks = init_to_tasks[init_dt]

        # Precompute ERSST causal features for this init_dt
        idx_lags = np.stack(
            [ersst_idx_map[(init_dt - pd.DateOffset(months=lag)).strftime("%Y%m")] for lag in ERSST_LAGS],
            axis=0,
        ).astype(np.float32)  # (4, 12)
        field_lag1 = ersst_field_map[(init_dt - pd.DateOffset(months=1)).strftime("%Y%m")]

        with xr.open_dataset(fpath) as ds:
            time_vals = [pd.Timestamp(t) for t in ds["time"].values]

            # Local China slice for interpolation
            loc_sel = ds[list(CORE_VARIABLES)].sel(
                longitude=slice(float(hr_lons.min()) - 1.0, float(hr_lons.max()) + 1.5),
                latitude=slice(float(hr_lats.max()) + 1.0, float(hr_lats.min()) - 0.5),
            )
            # Wide Indo-Pacific-Eurasian slice
            wide_sel = ds[list(CORE_VARIABLES)].sel(
                latitude=slice(WIDE_LAT_RANGE[0], WIDE_LAT_RANGE[1]),
                longitude=slice(WIDE_LON_RANGE[0], WIDE_LON_RANGE[1]),
            )

            # Cache interpolated local tp for all leads needed by adjacent LP filter
            tp_local_by_lead: Dict[int, np.ndarray] = {}
            tp_month_by_lead: Dict[int, int] = {}
            needed_tp_leads = set()
            for k, _, _ in tasks:
                needed_tp_leads.update([max(0, k - 1), k, min(5, k + 1)])

            for j in sorted(needed_tp_leads):
                t_j = time_vals[j]
                expected_j = init_dt + pd.DateOffset(months=j)
                if t_j.year != expected_j.year or t_j.month != expected_j.month:
                    raise ValueError(
                        f"Date mismatch in {fpath} time={j}: expected {expected_j:%Y-%m}, got {t_j:%Y-%m}"
                    )
                tp_interp = (
                    loc_sel["tp"]
                    .isel(time=j)
                    .interp(latitude=hr_lats, longitude=hr_lons, method="linear")
                    .to_numpy()
                    .astype(np.float32)
                )
                tp_interp = np.maximum(_tp_ms_to_mm_month(tp_interp, expected_j), 0.0)
                tp_local_by_lead[j] = tp_interp
                tp_month_by_lead[j] = int(expected_j.month)

            for k, hr_idx, target_dt in tasks:
                t_k = time_vals[k]
                if t_k.year != target_dt.year or t_k.month != target_dt.month:
                    raise ValueError(
                        f"Date mismatch in {fpath} lead={k}: expected {target_dt:%Y-%m}, got {t_k:%Y-%m}"
                    )

                # Local 8 core variables interpolated to HR (120, 140)
                loc_k = loc_sel.isel(time=k).interp(
                    latitude=hr_lats, longitude=hr_lons, method="linear"
                )
                loc_core = np.stack(
                    [loc_k[v].to_numpy().astype(np.float32) for v in CORE_VARIABLES],
                    axis=0,
                )
                loc_core[0] = np.maximum(_tp_ms_to_mm_month(loc_core[0], target_dt), 0.0)
                if not np.all(np.isfinite(loc_core)):
                    raise ValueError(f"Non-finite local values in {fpath} lead={k}")
                loc_full = _compute_physics_channels(loc_core, hr_lats, hr_lons, include_full=True)

                # Wide 8 core variables pooled 4x4 to (22, 37)
                wide_k = wide_sel.isel(time=k)
                w_lats_raw = wide_k["latitude"].to_numpy().astype(np.float32)
                w_lons_raw = wide_k["longitude"].to_numpy().astype(np.float32)
                wide_core_raw = np.stack(
                    [wide_k[v].to_numpy().astype(np.float32) for v in CORE_VARIABLES],
                    axis=0,
                )
                wide_core_raw[0] = np.maximum(_tp_ms_to_mm_month(wide_core_raw[0], target_dt), 0.0)
                wide_core_p, wl_p, wlon_p = _pool_wide_grid(
                    wide_core_raw, w_lats_raw, w_lons_raw, factor=WIDE_POOL_FACTOR
                )
                if wide_lats is None:
                    wide_lats, wide_lons = wl_p, wlon_p
                wide_full = _compute_physics_channels(wide_core_p, wl_p, wlon_p, include_full=False)

                # Adjacent leads within the SAME init file for causal low-pass filtering
                j_prev, j_cur, j_next = max(0, k - 1), k, min(5, k + 1)
                adj_tp = np.stack(
                    [tp_local_by_lead[j_prev], tp_local_by_lead[j_cur], tp_local_by_lead[j_next]],
                    axis=0,
                ).astype(np.float32)
                adj_m = np.asarray(
                    [tp_month_by_lead[j_prev], tp_month_by_lead[j_cur], tp_month_by_lead[j_next]],
                    dtype=np.int32,
                )

                buf = buffers[k]
                buf["lr_local"].append(loc_full)
                buf["lr_wide"].append(wide_full)
                buf["adj_tp_local"].append(adj_tp)
                buf["adj_months"].append(adj_m)
                buf["hr_mm"].append(hr_mm[hr_idx])
                buf["ersst_idx_lags"].append(idx_lags)
                buf["ersst_field_lag1"].append(field_lag1)
                buf["dates"].append(target_dt.strftime("%Y-%m-%d"))
                buf["init_dates"].append(init_dt.strftime("%Y-%m-%d"))
                buf["months"].append(int(target_dt.month))

    # Save each lead cache sorted chronologically by target date
    for k in missing_leads:
        buf = buffers[k]
        order = np.argsort(np.asarray(buf["dates"], dtype="<U10"))
        out_path = out_paths[k]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            lr_local=np.stack(buf["lr_local"], axis=0)[order].astype(np.float32),
            lr_wide=np.stack(buf["lr_wide"], axis=0)[order].astype(np.float32),
            adj_tp_local=np.stack(buf["adj_tp_local"], axis=0)[order].astype(np.float32),
            adj_months=np.stack(buf["adj_months"], axis=0)[order].astype(np.int32),
            adj_lead_ids=np.asarray([max(0, k - 1), k, min(5, k + 1)], dtype=np.int32),
            hr_mm=np.stack(buf["hr_mm"], axis=0)[order].astype(np.float32),
            valid_mask=valid_mask.astype(bool),
            ersst_idx_lags=np.stack(buf["ersst_idx_lags"], axis=0)[order].astype(np.float32),
            ersst_field_lag1=np.stack(buf["ersst_field_lag1"], axis=0)[order].astype(np.float32),
            ersst_ocean_mask=ersst_ocean_mask.astype(bool),
            ersst_lats=ersst_lats.astype(np.float32),
            ersst_lons=ersst_lons.astype(np.float32),
            ersst_lags=np.asarray(ERSST_LAGS, dtype=np.int32),
            ersst_index_names=np.asarray(ERSST_INDEX_NAMES),
            dates=np.asarray(buf["dates"], dtype="<U10")[order],
            init_dates=np.asarray(buf["init_dates"], dtype="<U10")[order],
            months=np.asarray(buf["months"], dtype=np.int32)[order],
            local_var_names=np.asarray(LOCAL_VAR_NAMES),
            wide_var_names=np.asarray(WIDE_VAR_NAMES),
            latitudes=hr_lats.astype(np.float32),
            longitudes=hr_lons.astype(np.float32),
            wide_lats=wide_lats.astype(np.float32),
            wide_lons=wide_lons.astype(np.float32),
            lead_time=np.int32(k),
        )

    return out_paths


def build_multilead_cache(
    lead_time: int,
    output_path: Optional[Path] = None,
    hr_npz_path: Optional[Path] = None,
    overwrite: bool = False,
) -> Path:
    """Build (or load if present) a single-lead raw HydroDiff v2 cache."""
    if output_path is not None:
        out_path = Path(output_path)
        if out_path.exists() and not overwrite:
            return out_path
        res = build_all_multilead_caches(
            leads=(lead_time,),
            cache_dir=out_path.parent,
            hr_npz_path=hr_npz_path,
            overwrite=overwrite,
        )
        built = res[int(lead_time)]
        if built != out_path:
            # Save copy if custom filename was requested
            with np.load(built) as d:
                np.savez_compressed(out_path, **{k: d[k] for k in d.files})
        return out_path
    return build_all_multilead_caches(
        leads=(lead_time,),
        hr_npz_path=hr_npz_path,
        overwrite=overwrite,
    )[int(lead_time)]


def build_raw_lr_condition_cache(
    output_path: Optional[Path] = None,
    hr_npz_path: Optional[Path] = None,
    overwrite: bool = False,
) -> Path:
    """Backward-compatible wrapper: builds Lead-0 raw cache using exact calendar days."""
    out_path = Path(output_path) if output_path is not None else DEFAULT_RAW_LR_CACHE
    if out_path.exists() and not overwrite:
        return out_path

    latitudes, longitudes, aligned_dates, _ = get_hr_metadata_and_aligned_dates(hr_npz_path)
    nc_dir = paths.get_raw_data("model_data/MODESv21_ecmwf_seas51")
    if not nc_dir.exists():
        raise FileNotFoundError(f"ECMWF SEAS5 directory not found: {nc_dir}")

    cond_list = []
    months = []
    date_strs = []

    for dt in aligned_dates:
        ym_str = dt.strftime("%Y%m")
        fpath = nc_dir / f"MODESv21_ecmwf_seas51_{ym_str}_monthly_em.nc"
        with xr.open_dataset(fpath) as ds:
            lead0_time = pd.Timestamp(ds["time"].values[0])
            if lead0_time.year != dt.year or lead0_time.month != dt.month:
                raise ValueError(
                    f"Date mismatch in {fpath}: expected {dt:%Y-%m}, got {lead0_time:%Y-%m}"
                )
            sel = ds[list(VARIABLES_ORDER)].isel(time=0).sel(
                longitude=slice(float(longitudes.min()) - 1.0, float(longitudes.max()) + 1.5),
                latitude=slice(float(latitudes.max()) + 1.0, float(latitudes.min()) - 0.5),
            )
            interp_ds = sel.interp(latitude=latitudes, longitude=longitudes, method="linear")
            arr = interp_ds.to_array().to_numpy().astype(np.float32)

        arr[0] = np.maximum(_tp_ms_to_mm_month(arr[0], dt), 0.0)
        cond_list.append(arr)
        months.append(int(dt.month))
        date_strs.append(dt.strftime("%Y-%m-%d"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        lr_raw=np.stack(cond_list, axis=0).astype(np.float32),
        dates=np.asarray(date_strs, dtype="<U10"),
        months=np.asarray(months, dtype=np.int32),
        variables=np.asarray(VARIABLES_ORDER),
        latitudes=latitudes,
        longitudes=longitudes,
        lead_time=np.int32(0),
    )
    return out_path


def load_raw_paired_arrays(
    hr_npz_path: Optional[Path] = None,
    lr_cache_path: Optional[Path] = None,
    rebuild_lr_cache: bool = False,
) -> dict:
    """Backward-compatible loader for unnormalized HR observations and Lead-0 LR fields."""
    latitudes, longitudes, aligned_dates, hr_aligned = get_hr_metadata_and_aligned_dates(
        hr_npz_path
    )
    cache_path = build_raw_lr_condition_cache(
        output_path=lr_cache_path,
        hr_npz_path=hr_npz_path,
        overwrite=rebuild_lr_cache,
    )
    lr_npz = np.load(cache_path)
    lr_raw = np.asarray(lr_npz["lr_raw"], dtype=np.float32)
    dates_lr = pd.to_datetime(lr_npz["dates"])
    months_lr = np.asarray(lr_npz["months"], dtype=np.int32)

    if len(dates_lr) != len(aligned_dates) or not np.all(dates_lr == aligned_dates):
        raise ValueError("Aligned HR dates and cached LR dates do not match!")

    return {
        "hr": hr_aligned,
        "lr_raw": lr_raw,
        "dates": aligned_dates,
        "months": months_lr,
        "latitudes": latitudes,
        "longitudes": longitudes,
        "lr_cache_path": str(cache_path),
    }


if __name__ == "__main__":
    built = build_all_multilead_caches(leads=(0, 1, 2, 3), overwrite=True)
    for lead_k, p in built.items():
        d = np.load(p)
        print(
            f"Lead-{lead_k}: {p.name} | N={len(d['dates'])} "
            f"({d['dates'][0]}..{d['dates'][-1]}) | "
            f"local={d['lr_local'].shape} wide={d['lr_wide'].shape} "
            f"sst_lags={d['ersst_idx_lags'].shape} land={int(d['valid_mask'].sum())}"
        )
