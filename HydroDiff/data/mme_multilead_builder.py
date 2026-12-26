"""Zero-Stat Multi-Lead MME Raw Cache Builder for HydroDiff v3.

Builds aligned, leak-free raw condition caches for ALL 6 leads (``0..5``) over
the target window ``1994-01-01 .. 2024-09-01`` (369 months) in a single pass per
model archive:
  ``D:\\Hydro_Workspace\\cache\\HydroDiff\\mme_multilead_l{0..5}_raw.npz``

Combines:
  - Target HR observations (``hr_observations_ref1994_2010.npz``, 120x140 China grid)
  - ``ECMWF SEAS5.1`` (100% minus corrupt init files verified by audit: 201109, 201110, 201701)
  - ``NCEP CFSv2`` (3-folder priority union: ``MODESv21_ncep_cfs2`` > ``补全`` masked
    > ``MODESv2_ncep_cfs2`` 201701..201909 fallback with exact unit/grid harmonization)
  - ``JMA CPS3`` (availability-masked: ``MODESv2_jma_cps3`` where ``time[0]==init+1``,
    plus ``补全/MODESv21_jma_cps3`` for ``tp`` ONLY with ``-9999.9`` masked)
  - ``NCC CSM1.1`` (availability-masked: ``MODESv2_ncc_csm11`` through 202303)
  - Static terrain slopes (``static_terrain_0p5deg.npz``) for physical orographic
    uplift (``oro_uplift = u850 * slope_dx + v850 * slope_dy``) and moist upslope
    flow (``moist_upslope = e_s(t850) * oro_uplift``).

Zero cross-time statistics (no climatology, Z-score, EOF, or anomaly) are computed
in this module; every derivation is strictly single-snapshot physical arithmetic.
"""

from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import cftime
import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from HydroDiff.project_paths import paths

CACHE_DIR = paths.cache_dir
DATA_ROOT = paths.raw_data_dir
HR_OBS_PATH = (
    paths.workspace_root
    / "cache"
    / "U_Net_3D"
    / "station_observations"
    / "hr_observations_ref1994_2010.npz"
)
STATIC_TERRAIN_0P5 = CACHE_DIR / "static_terrain_0p5deg.npz"

SEAS5_DIR = DATA_ROOT / "model_data" / "MODESv21_ecmwf_seas51"
CFSV2_V21_DIR = DATA_ROOT / "model_data" / "MODESv21_ncep_cfs2"
PATCH_DIR = DATA_ROOT / "model_data" / "补全"
CFSV2_V2_DIR = DATA_ROOT / "model_data" / "MODESv2_ncep_cfs2"
JMA_V2_DIR = DATA_ROOT / "model_data" / "MODESv2_jma_cps3"
NCC_V2_DIR = DATA_ROOT / "model_data" / "MODESv2_ncc_csm11"

MAX_TARGET_DATE = "2024-09-01"
ALL_LEADS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5)
CORRUPT_SEAS5_YMS = frozenset({"201109", "201110", "201701"})

CORE_VARS: Tuple[str, ...] = ("tp", "h200", "h500", "slp", "t850", "u200", "u850", "v850")
LOCAL_DERIVED_VARS: Tuple[str, ...] = (
    "wspd850",
    "ushear",
    "mfc_proxy",
    "tadv850",
    "h500_gx",
    "h500_gy",
    "oro_uplift",
    "moist_upslope",
)
WIDE_DERIVED_VARS: Tuple[str, ...] = ("wspd850", "ushear", "mfc_proxy")
LOCAL_VAR_NAMES: Tuple[str, ...] = CORE_VARS + LOCAL_DERIVED_VARS  # 16
WIDE_VAR_NAMES: Tuple[str, ...] = CORE_VARS + WIDE_DERIVED_VARS  # 11

# Wide Indo-Pacific-Eurasian domain (matches legacy HydroDiff v2 22x37 pooled grid)
WIDE_LAT_MIN, WIDE_LAT_MAX = -20.0, 70.0
WIDE_LON_MIN, WIDE_LON_MAX = 30.0, 180.0
WIDE_POOL_FACTOR = 4

# Forecast SST Indo-Pacific domain & canonical index names
SST_IP_LAT_MIN, SST_IP_LAT_MAX = -20.0, 60.0
SST_IP_LON_MIN, SST_IP_LON_MAX = 40.0, 280.0
SST_POOL_FACTOR = 2
FCST_SST_BOXES: Dict[str, Tuple[float, float, float, float]] = {
    "iobw": (-20.0, 20.0, 40.0, 110.0),
    "nino34": (-5.0, 5.0, 190.0, 240.0),
    "nino12": (-10.0, 0.0, 270.0, 280.0),
    "wnp_scs": (5.0, 28.0, 105.0, 150.0),
    "wtio": (-10.0, 10.0, 50.0, 70.0),
    "setio": (-10.0, 0.0, 90.0, 110.0),
    "emi_c": (-10.0, 10.0, 165.0, 220.0),
    "emi_w": (-10.0, 20.0, 125.0, 145.0),
    "emi_e": (-15.0, 5.0, 250.0, 290.0),
}
FCST_SST_IDX_NAMES: Tuple[str, ...] = (
    "iobw",
    "nino34",
    "nino12",
    "wnp_scs",
    "dmi",
    "emi",
    "ip_grad",
)

G_STD = 9.80665
R_EARTH = 6_371_000.0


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


def _decode_ym_list(ds: nc.Dataset) -> List[Tuple[int, int]]:
    tv = ds.variables["time"]
    dts = cftime.num2date(tv[:], tv.units, calendar=getattr(tv, "calendar", "standard"))
    return [(int(d.year), int(d.month)) for d in dts]


def _get_coords(ds: nc.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    lat_name = "latitude" if "latitude" in ds.variables else "lat"
    lon_name = "longitude" if "longitude" in ds.variables else "lon"
    return (
        np.asarray(ds.variables[lat_name][:], dtype=np.float64),
        np.asarray(ds.variables[lon_name][:], dtype=np.float64),
    )


def _clean_array(arr: np.ndarray, mask_low_sentinel: bool = True) -> np.ndarray:
    """Convert masked NetCDF array to float32 NaN-filled array.

    Note: ``netCDF4`` already masks declared ``_FillValue`` (including ``32767.0``
    in MODESv2). NEVER mask ``>= 32766.0`` globally because ``h500`` (~55,000 m2/s2),
    ``h200`` (~120,000 m2/s2), and ``slp`` (~101,325 Pa) legitimately exceed 32,766!
    """
    a = np.ma.filled(arr, np.nan).astype(np.float32)
    if mask_low_sentinel:
        a = np.where(a <= -999.0, np.nan, a)
    return a


def _spherical_gradients(
    field: np.ndarray, lats_1d: np.ndarray, lons_1d: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    lat_rad = np.deg2rad(lats_1d.astype(np.float64))
    lon_rad = np.deg2rad(lons_1d.astype(np.float64))
    cos_lat = np.maximum(np.cos(lat_rad), 0.1)
    df_dy = np.gradient(field.astype(np.float64), lat_rad, axis=0, edge_order=1) / R_EARTH
    df_dx = (
        np.gradient(field.astype(np.float64), lon_rad, axis=1, edge_order=1)
        / (R_EARTH * cos_lat[:, None])
    )
    return df_dx.astype(np.float32), df_dy.astype(np.float32)


def _compute_physics_channels(
    core_arr: np.ndarray,
    lats_1d: np.ndarray,
    lons_1d: np.ndarray,
    slope_dx: Optional[np.ndarray] = None,
    slope_dy: Optional[np.ndarray] = None,
    include_full: bool = True,
) -> np.ndarray:
    h500 = core_arr[2]
    t850 = core_arr[4]
    u200 = core_arr[5]
    u850 = core_arr[6]
    v850 = core_arr[7]

    wspd850 = np.sqrt(u850 * u850 + v850 * v850).astype(np.float32)
    ushear = (u200 - u850).astype(np.float32)

    t_c = np.clip(t850.astype(np.float64) - 273.15, -80.0, 60.0)
    es = (6.112 * np.exp(17.67 * t_c / (t_c + 243.5))).astype(np.float32)  # hPa
    qu = es * u850
    qv = es * v850
    dqu_dx, _ = _spherical_gradients(qu, lats_1d, lons_1d)
    _, dqv_dy = _spherical_gradients(qv, lats_1d, lons_1d)
    mfc_proxy = -(dqu_dx + dqv_dy).astype(np.float32)

    if not include_full:
        return np.concatenate(
            [core_arr.astype(np.float32), np.stack([wspd850, ushear, mfc_proxy], axis=0)],
            axis=0,
        )

    dt_dx, dt_dy = _spherical_gradients(t850, lats_1d, lons_1d)
    tadv850 = -(u850 * dt_dx + v850 * dt_dy).astype(np.float32)
    h500_gx, h500_gy = _spherical_gradients(h500, lats_1d, lons_1d)
    if slope_dx is None or slope_dy is None:
        raise ValueError("slope_dx and slope_dy are required for full local physics channels")
    oro_uplift = (u850 * slope_dx + v850 * slope_dy).astype(np.float32)
    moist_upslope = (es * oro_uplift).astype(np.float32)

    derived = np.stack(
        [wspd850, ushear, mfc_proxy, tadv850, h500_gx, h500_gy, oro_uplift, moist_upslope],
        axis=0,
    )
    return np.concatenate([core_arr.astype(np.float32), derived], axis=0)


def _interp_2d(
    field_2d: np.ndarray,
    src_lats: np.ndarray,
    src_lons: np.ndarray,
    dst_pts: np.ndarray,
    dst_shape: Tuple[int, int],
) -> np.ndarray:
    """Bilinear interpolation handling descending lats & cyclic 0..360 longitude."""
    lats = src_lats
    arr = field_2d
    if lats[0] > lats[-1]:
        lats = lats[::-1]
        arr = arr[::-1, :]
    # Wrap longitude by appending +360 column if needed
    lons = src_lons
    if dst_pts[:, 1].max() > lons[-1] or dst_pts[:, 1].min() < lons[0]:
        lons = np.concatenate([lons, [lons[0] + 360.0]])
        arr = np.concatenate([arr, arr[:, :1]], axis=1)
    rgi = RegularGridInterpolator(
        (lats, lons), arr.astype(np.float64), method="linear", bounds_error=False, fill_value=np.nan
    )
    return rgi(dst_pts).reshape(dst_shape).astype(np.float32)


def _pool_wide(
    arr: np.ndarray, lats: np.ndarray, lons: np.ndarray, factor: int = 4
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    c, h, w = arr.shape
    ht = (h // factor) * factor
    wt = (w // factor) * factor
    p = arr[:, :ht, :wt].reshape(c, ht // factor, factor, wt // factor, factor).mean(axis=(2, 4))
    lp = lats[:ht].reshape(ht // factor, factor).mean(axis=1)
    xp = lons[:wt].reshape(wt // factor, factor).mean(axis=1)
    return p.astype(np.float32), lp.astype(np.float32), xp.astype(np.float32)


def _fcst_sst_indices(sst_2d: np.ndarray, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Area-weighted raw forecast SST box means + derived indices (no cross-time stats)."""
    cos_lat = np.cos(np.deg2rad(lats.astype(np.float64)))
    raw_box: Dict[str, float] = {}
    for name, (lat0, lat1, lon0, lon1) in FCST_SST_BOXES.items():
        lm = (lats >= lat0) & (lats <= lat1)
        xm = (lons >= lon0) & (lons <= lon1)
        sub = sst_2d[np.ix_(lm, xm)]
        w = np.repeat(cos_lat[lm][:, None], sub.shape[1], axis=1)
        fin = np.isfinite(sub)
        if np.any(fin):
            raw_box[name] = float(np.sum(sub[fin] * w[fin]) / np.sum(w[fin]))
        else:
            raw_box[name] = np.nan
    dmi = raw_box["wtio"] - raw_box["setio"]
    emi = raw_box["emi_c"] - 0.5 * (raw_box["emi_w"] + raw_box["emi_e"])
    ip_grad = raw_box["iobw"] - raw_box["nino34"]
    return np.asarray(
        [raw_box["iobw"], raw_box["nino34"], raw_box["nino12"], raw_box["wnp_scs"], dmi, emi, ip_grad],
        dtype=np.float32,
    )


def _pool_sst_ip(
    sst_2d: np.ndarray, lats: np.ndarray, lons: np.ndarray, factor: int = 2
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lm = (lats >= SST_IP_LAT_MIN) & (lats <= SST_IP_LAT_MAX)
    xm = (lons >= SST_IP_LON_MIN) & (lons <= SST_IP_LON_MAX)
    sub = sst_2d[np.ix_(lm, xm)]
    sl, sx = lats[lm], lons[xm]
    ht = (sub.shape[0] // factor) * factor
    wt = (sub.shape[1] // factor) * factor
    blk = sub[:ht, :wt].reshape(ht // factor, factor, wt // factor, factor)
    with np.errstate(all="ignore"):
        pooled = np.nanmean(blk, axis=(1, 3)).astype(np.float32)
    lp = sl[:ht].reshape(ht // factor, factor).mean(axis=1).astype(np.float32)
    xp = sx[:wt].reshape(wt // factor, factor).mean(axis=1).astype(np.float32)
    return pooled, lp, xp


def _make_wide_target_pts(
    wide_lats_target: np.ndarray, wide_lons_target: np.ndarray
) -> Tuple[np.ndarray, Tuple[int, int]]:
    lon_g, lat_g = np.meshgrid(wide_lons_target, wide_lats_target)
    return np.stack([lat_g.ravel(), lon_g.ravel()], axis=-1), (len(wide_lats_target), len(wide_lons_target))


def _load_target_hr() -> Dict[str, np.ndarray | pd.DatetimeIndex]:
    z = np.load(HR_OBS_PATH)
    dates = pd.to_datetime(z["dates"])
    keep = dates <= pd.Timestamp(MAX_TARGET_DATE)
    hr_dates = pd.DatetimeIndex(dates[keep])
    hr_mm = np.maximum(np.asarray(z["precipitation_mm"][keep], dtype=np.float32), 0.0)
    hr_lats = np.asarray(z["latitudes"], dtype=np.float32)
    hr_lons = np.asarray(z["longitudes"], dtype=np.float32)
    valid_mask = np.asarray(z["valid_mask"], dtype=bool) & np.all(np.isfinite(hr_mm), axis=0)
    return {
        "dates": hr_dates,
        "hr_mm": hr_mm,
        "lats": hr_lats,
        "lons": hr_lons,
        "valid_mask": valid_mask,
    }


def _extract_v21_sample(
    ds: nc.Dataset,
    t_idx: int,
    target_dt: pd.Timestamp,
    src_lats: np.ndarray,
    src_lons: np.ndarray,
    loc_pts: np.ndarray,
    loc_shape: Tuple[int, int],
    wide_lat_mask: np.ndarray,
    wide_lon_mask: np.ndarray,
    slope_dx: np.ndarray,
    slope_dy: np.ndarray,
    hr_lats: np.ndarray,
    hr_lons: np.ndarray,
    mask_low_sentinel: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Extract (loc_full[16], wide_full[11], tp_loc, sst_idx[7], sst_ip, sst_ok)."""
    days = float(target_dt.days_in_month)
    # Raw core fields
    raw_core = []
    for v in CORE_VARS:
        arr = _clean_array(ds.variables[v][t_idx], mask_low_sentinel=mask_low_sentinel)
        if v == "tp":
            arr = np.maximum(arr * (days * 86400.0 * 1000.0), 0.0)
        raw_core.append(arr)

    loc_core = np.stack(
        [_interp_2d(a, src_lats, src_lons, loc_pts, loc_shape) for a in raw_core], axis=0
    )
    loc_full = _compute_physics_channels(loc_core, hr_lats, hr_lons, slope_dx, slope_dy, include_full=True)

    # Wide pooled 4x4 (exact match to v2 for standard 180x360 89.5..-89.5 / 0.5..359.5 grid)
    wide_raw = np.stack([a[np.ix_(wide_lat_mask, wide_lon_mask)] for a in raw_core], axis=0)
    wide_core_p, wl_p, wx_p = _pool_wide(
        wide_raw, src_lats[wide_lat_mask], src_lons[wide_lon_mask], factor=WIDE_POOL_FACTOR
    )
    wide_full = _compute_physics_channels(wide_core_p, wl_p, wx_p, include_full=False)

    # SST
    sst_ok = False
    sst_idx = np.zeros(len(FCST_SST_IDX_NAMES), dtype=np.float32)
    sst_ip = np.full((40, 120), np.nan, dtype=np.float32)
    if "sst" in ds.variables:
        sst_2d = _clean_array(ds.variables["sst"][t_idx], mask_low_sentinel=mask_low_sentinel)
        if np.any(np.isfinite(sst_2d)):
            sst_idx = _fcst_sst_indices(sst_2d, src_lats, src_lons)
            sst_ip, _, _ = _pool_sst_ip(sst_2d, src_lats, src_lons, factor=SST_POOL_FACTOR)
            sst_ok = bool(np.all(np.isfinite(sst_idx)))

    return loc_full, wide_full, loc_core[0], sst_idx, sst_ip, sst_ok


def _extract_v2_sample(
    ds: nc.Dataset,
    t_idx: int,
    target_dt: pd.Timestamp,
    src_lats: np.ndarray,
    src_lons: np.ndarray,
    loc_pts: np.ndarray,
    loc_shape: Tuple[int, int],
    wide_pts: np.ndarray,
    wide_shape: Tuple[int, int],
    wide_lats_target: np.ndarray,
    wide_lons_target: np.ndarray,
    slope_dx: np.ndarray,
    slope_dy: np.ndarray,
    hr_lats: np.ndarray,
    hr_lons: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract CFSv2 MODESv2 fallback with exact unit & grid harmonization."""
    days = float(target_dt.days_in_month)
    v2_map = {
        "tp": "precsfc",
        "h200": "h200",
        "h500": "h500",
        "slp": "slp",
        "t850": "t850",
        "u200": "u200",
        "u850": "u850",
        "v850": "v850",
    }
    raw_core = []
    for v in CORE_VARS:
        arr = _clean_array(ds.variables[v2_map[v]][t_idx], mask_low_sentinel=True)
        if v == "tp":
            arr = np.maximum(arr * days, 0.0)  # mm/day -> mm/month
        elif v in ("h200", "h500"):
            arr = arr * G_STD  # gpm -> m**2 s**-2
        raw_core.append(arr)

    loc_core = np.stack(
        [_interp_2d(a, src_lats, src_lons, loc_pts, loc_shape) for a in raw_core], axis=0
    )
    loc_full = _compute_physics_channels(loc_core, hr_lats, hr_lons, slope_dx, slope_dy, include_full=True)

    # Interpolate directly onto the exact canonical v21 pooled wide grid (22, 37)
    wide_core_p = np.stack(
        [_interp_2d(a, src_lats, src_lons, wide_pts, wide_shape) for a in raw_core], axis=0
    )
    wide_full = _compute_physics_channels(
        wide_core_p, wide_lats_target, wide_lons_target, include_full=False
    )
    return loc_full, wide_full, loc_core[0]


def _resolve_cfsv2_source(ym: str) -> Tuple[Optional[Path], int]:
    """Return ``(path, source_code)``: 1=v21_main, 2=v21_patch, 3=v2_fallback, 0=none."""
    p1 = CFSV2_V21_DIR / f"MODESv21_ncep_cfs2_{ym}_monthly_em.nc"
    if p1.exists():
        return p1, 1
    p2 = PATCH_DIR / f"MODESv21_ncep_cfs2_{ym}_monthly_em.nc"
    if p2.exists():
        return p2, 2
    p3 = CFSV2_V2_DIR / f"MODESv2_ncep_cfs2_{ym}_monthly_em.nc"
    if p3.exists():
        return p3, 3
    return None, 0


def build_all_leads(
    leads: Sequence[int] = ALL_LEADS,
    overwrite: bool = True,
) -> Dict[int, Path]:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    leads_tuple = tuple(int(k) for k in leads)
    out_paths = {k: CACHE_DIR / f"mme_multilead_l{k}_raw.npz" for k in leads_tuple}
    if not overwrite and all(p.exists() for p in out_paths.values()):
        return out_paths

    hr = _load_target_hr()
    hr_dates: pd.DatetimeIndex = hr["dates"]
    hr_mm: np.ndarray = hr["hr_mm"]
    hr_lats: np.ndarray = hr["lats"]
    hr_lons: np.ndarray = hr["lons"]
    valid_mask: np.ndarray = hr["valid_mask"]
    n_t = len(hr_dates)
    h_loc, w_loc = len(hr_lats), len(hr_lons)
    print(f"Target HR window: {hr_dates[0]:%Y-%m-%d}..{hr_dates[-1]:%Y-%m-%d} (T={n_t}), strict land cells={int(valid_mask.sum())}")

    # Load static terrain slopes for physical orographic uplift
    terr_z = np.load(STATIC_TERRAIN_0P5)
    t_names = list(terr_z["channel_names"])
    slope_dx = np.asarray(terr_z["terrain"][t_names.index("slope_dx")], dtype=np.float32)
    slope_dy = np.asarray(terr_z["terrain"][t_names.index("slope_dy")], dtype=np.float32)
    assert slope_dx.shape == (h_loc, w_loc)

    # Precompute target interpolation points for local grid
    lon_lg, lat_lg = np.meshgrid(hr_lons.astype(np.float64), hr_lats.astype(np.float64))
    loc_pts = np.stack([lat_lg.ravel(), lon_lg.ravel()], axis=-1)
    loc_shape = (h_loc, w_loc)

    # Determine canonical v21 wide grid coordinates (22, 37) and SST IP coords (40, 120)
    with open_nc_safe(SEAS5_DIR / "MODESv21_ecmwf_seas51_202001_monthly_em.nc") as ds0:
        ref_lats, ref_lons = _get_coords(ds0)
        wide_lat_mask = (ref_lats >= WIDE_LAT_MIN) & (ref_lats <= WIDE_LAT_MAX)
        wide_lon_mask = (ref_lons >= WIDE_LON_MIN) & (ref_lons <= WIDE_LON_MAX)
        dummy_w = np.zeros((1, int(wide_lat_mask.sum()), int(wide_lon_mask.sum())), dtype=np.float32)
        _, wide_lats, wide_lons = _pool_wide(
            dummy_w, ref_lats[wide_lat_mask], ref_lons[wide_lon_mask], factor=WIDE_POOL_FACTOR
        )
        dummy_sst = np.zeros((len(ref_lats), len(ref_lons)), dtype=np.float32)
        _, sst_lats, sst_lons = _pool_sst_ip(dummy_sst, ref_lats, ref_lons, factor=SST_POOL_FACTOR)
    h_wide, w_wide = len(wide_lats), len(wide_lons)
    h_sst, w_sst = len(sst_lats), len(sst_lons)
    wide_pts, wide_shape = _make_wide_target_pts(wide_lats.astype(np.float64), wide_lons.astype(np.float64))
    print(f"Canonical grids: local=({h_loc},{w_loc}), wide=({h_wide},{w_wide}), sst_ip=({h_sst},{w_sst})")

    # Allocate per-lead arrays
    stores: Dict[int, Dict[str, np.ndarray]] = {}
    for k in leads_tuple:
        adj_ids = np.asarray([max(0, k - 1), k, min(5, k + 1)], dtype=np.int32)
        stores[k] = {
            "adj_lead_ids": adj_ids,
            "seas5_local": np.zeros((n_t, len(LOCAL_VAR_NAMES), h_loc, w_loc), dtype=np.float32),
            "seas5_wide": np.zeros((n_t, len(WIDE_VAR_NAMES), h_wide, w_wide), dtype=np.float32),
            "seas5_adj_tp": np.zeros((n_t, 3, h_loc, w_loc), dtype=np.float32),
            "seas5_adj_months": np.zeros((n_t, 3), dtype=np.int32),
            "seas5_fcst_sst_wide": np.full((n_t, h_sst, w_sst), np.nan, dtype=np.float32),
            "seas5_fcst_sst_idx": np.zeros((n_t, len(FCST_SST_IDX_NAMES)), dtype=np.float32),
            "seas5_valid": np.zeros(n_t, dtype=bool),
            "cfsv2_local": np.zeros((n_t, len(LOCAL_VAR_NAMES), h_loc, w_loc), dtype=np.float32),
            "cfsv2_wide": np.zeros((n_t, len(WIDE_VAR_NAMES), h_wide, w_wide), dtype=np.float32),
            "cfsv2_adj_tp": np.zeros((n_t, 3, h_loc, w_loc), dtype=np.float32),
            "cfsv2_adj_months": np.zeros((n_t, 3), dtype=np.int32),
            "cfsv2_fcst_sst_idx": np.zeros((n_t, len(FCST_SST_IDX_NAMES)), dtype=np.float32),
            "cfsv2_sst_valid": np.zeros(n_t, dtype=bool),
            "cfsv2_valid": np.zeros(n_t, dtype=bool),
            "cfsv2_source_code": np.zeros(n_t, dtype=np.int8),
            "jma_tp_local": np.zeros((n_t, h_loc, w_loc), dtype=np.float32),
            "jma_h500_local": np.zeros((n_t, h_loc, w_loc), dtype=np.float32),
            "jma_tp_valid": np.zeros(n_t, dtype=bool),
            "jma_h500_valid": np.zeros(n_t, dtype=bool),
            "ncc_tp_local": np.zeros((n_t, h_loc, w_loc), dtype=np.float32),
            "ncc_h500_local": np.zeros((n_t, h_loc, w_loc), dtype=np.float32),
            "ncc_valid": np.zeros(n_t, dtype=bool),
        }

    # Build init_dt -> list of (k, t_idx, target_dt)
    init_tasks: Dict[pd.Timestamp, List[Tuple[int, int, pd.Timestamp]]] = {}
    for t_idx, target_dt in enumerate(hr_dates):
        for k in leads_tuple:
            init_dt = target_dt - pd.DateOffset(months=k)
            init_tasks.setdefault(init_dt, []).append((k, t_idx, target_dt))
    all_inits = sorted(init_tasks.keys())

    # ---------- 1. ECMWF SEAS5.1 ----------
    print(f"[1/4] Extracting ECMWF SEAS5.1 across {len(all_inits)} init months ...")
    s_t0 = time.time()
    seas5_ocean_mask = np.ones((h_sst, w_sst), dtype=bool)
    for init_dt in all_inits:
        ym = init_dt.strftime("%Y%m")
        if ym in CORRUPT_SEAS5_YMS:
            continue
        fp = SEAS5_DIR / f"MODESv21_ecmwf_seas51_{ym}_monthly_em.nc"
        if not fp.exists():
            continue
        tasks = init_tasks[init_dt]
        with open_nc_safe(fp) as ds:
            ym_list = _decode_ym_list(ds)
            src_lats, src_lons = _get_coords(ds)
            tp_cache: Dict[int, Tuple[np.ndarray, int]] = {}
            needed_j = set()
            for k, _, _ in tasks:
                needed_j.update([max(0, k - 1), k, min(5, k + 1)])
            for j in sorted(needed_j):
                exp_dt = init_dt + pd.DateOffset(months=j)
                if ym_list[j] != (exp_dt.year, exp_dt.month):
                    raise ValueError(f"SEAS5 date mismatch {fp.name} j={j}: {ym_list[j]} != {(exp_dt.year, exp_dt.month)}")
                tp_arr = _clean_array(ds.variables["tp"][j], mask_low_sentinel=False)
                tp_arr = np.maximum(tp_arr * (float(exp_dt.days_in_month) * 86400.0 * 1000.0), 0.0)
                tp_cache[j] = (_interp_2d(tp_arr, src_lats, src_lons, loc_pts, loc_shape), int(exp_dt.month))

            for k, t_idx, target_dt in tasks:
                if ym_list[k] != (target_dt.year, target_dt.month):
                    raise ValueError(f"SEAS5 date mismatch {fp.name} k={k}")
                loc_f, wide_f, _, sst_idx, sst_ip, sst_ok = _extract_v21_sample(
                    ds, k, target_dt, src_lats, src_lons, loc_pts, loc_shape,
                    wide_lat_mask, wide_lon_mask, slope_dx, slope_dy, hr_lats, hr_lons,
                    mask_low_sentinel=True,
                )
                assert np.all(np.isfinite(loc_f)) and np.all(np.isfinite(wide_f)), f"NaN in SEAS5 {ym} k={k}"
                st = stores[k]
                st["seas5_local"][t_idx] = loc_f
                st["seas5_wide"][t_idx] = wide_f
                st["seas5_fcst_sst_idx"][t_idx] = sst_idx
                if sst_ok:
                    st["seas5_fcst_sst_wide"][t_idx] = sst_ip
                    seas5_ocean_mask &= np.isfinite(sst_ip)
                jp, jc, jn = max(0, k - 1), k, min(5, k + 1)
                st["seas5_adj_tp"][t_idx] = np.stack([tp_cache[jp][0], tp_cache[jc][0], tp_cache[jn][0]], axis=0)
                st["seas5_adj_months"][t_idx] = [tp_cache[jp][1], tp_cache[jc][1], tp_cache[jn][1]]
                st["seas5_valid"][t_idx] = True

    # Zero-fill land pixels in seas5_fcst_sst_wide using unified ocean mask
    for k in leads_tuple:
        sw = stores[k]["seas5_fcst_sst_wide"]
        stores[k]["seas5_fcst_sst_wide"] = np.where(seas5_ocean_mask[None, :, :], np.nan_to_num(sw, nan=0.0), 0.0).astype(np.float32)
    print(f"  SEAS5 done in {time.time()-s_t0:.1f}s (ocean_px={int(seas5_ocean_mask.sum())})")

    # ---------- 2. NCEP CFSv2 (3-folder priority union) ----------
    print(f"[2/4] Extracting NCEP CFSv2 (3-folder union) across {len(all_inits)} init months ...")
    s_t0 = time.time()
    src_counts = {1: 0, 2: 0, 3: 0, 0: 0}
    for init_dt in all_inits:
        ym = init_dt.strftime("%Y%m")
        fp, scode = _resolve_cfsv2_source(ym)
        src_counts[scode] += 1
        if fp is None:
            continue
        tasks = init_tasks[init_dt]
        with open_nc_safe(fp) as ds:
            ym_list = _decode_ym_list(ds)
            ym_to_j = {ym_pair: j for j, ym_pair in enumerate(ym_list)}
            src_lats, src_lons = _get_coords(ds)

            if scode in (1, 2):
                mask_low = True
                tp_cache = {}
                needed_j = set()
                for k, _, _ in tasks:
                    needed_j.update([max(0, k - 1), k, min(5, k + 1)])
                for j in sorted(needed_j):
                    exp_dt = init_dt + pd.DateOffset(months=j)
                    if ym_list[j] != (exp_dt.year, exp_dt.month):
                        raise ValueError(f"CFSv2 v21 mismatch {fp.name} j={j}")
                    tp_arr = _clean_array(ds.variables["tp"][j], mask_low_sentinel=mask_low)
                    tp_arr = np.maximum(tp_arr * (float(exp_dt.days_in_month) * 86400.0 * 1000.0), 0.0)
                    tp_cache[j] = (_interp_2d(tp_arr, src_lats, src_lons, loc_pts, loc_shape), int(exp_dt.month))

                for k, t_idx, target_dt in tasks:
                    loc_f, wide_f, _, sst_idx, _, sst_ok = _extract_v21_sample(
                        ds, k, target_dt, src_lats, src_lons, loc_pts, loc_shape,
                        wide_lat_mask, wide_lon_mask, slope_dx, slope_dy, hr_lats, hr_lons,
                        mask_low_sentinel=mask_low,
                    )
                    if not (np.all(np.isfinite(loc_f)) and np.all(np.isfinite(wide_f))):
                        continue
                    st = stores[k]
                    st["cfsv2_local"][t_idx] = loc_f
                    st["cfsv2_wide"][t_idx] = wide_f
                    st["cfsv2_fcst_sst_idx"][t_idx] = sst_idx
                    st["cfsv2_sst_valid"][t_idx] = sst_ok
                    jp, jc, jn = max(0, k - 1), k, min(5, k + 1)
                    st["cfsv2_adj_tp"][t_idx] = np.stack([tp_cache[jp][0], tp_cache[jc][0], tp_cache[jn][0]], axis=0)
                    st["cfsv2_adj_months"][t_idx] = [tp_cache[jp][1], tp_cache[jc][1], tp_cache[jn][1]]
                    st["cfsv2_valid"][t_idx] = True
                    st["cfsv2_source_code"][t_idx] = scode
            else:
                # MODESv2_ncep_cfs2 fallback (201701..201909)
                tp_cache = {}
                needed_j = set()
                for k, _, _ in tasks:
                    needed_j.update([max(0, k - 1), k, min(5, k + 1)])
                for j in sorted(needed_j):
                    exp_dt = init_dt + pd.DateOffset(months=j)
                    j_actual = ym_to_j.get((exp_dt.year, exp_dt.month))
                    if j_actual is None:
                        continue
                    tp_arr = _clean_array(ds.variables["precsfc"][j_actual], mask_low_sentinel=True)
                    tp_arr = np.maximum(tp_arr * float(exp_dt.days_in_month), 0.0)
                    tp_cache[j] = (_interp_2d(tp_arr, src_lats, src_lons, loc_pts, loc_shape), int(exp_dt.month))

                for k, t_idx, target_dt in tasks:
                    j_k = ym_to_j.get((target_dt.year, target_dt.month))
                    if j_k is None:
                        continue
                    loc_f, wide_f, _ = _extract_v2_sample(
                        ds, j_k, target_dt, src_lats, src_lons, loc_pts, loc_shape,
                        wide_pts, wide_shape, wide_lats, wide_lons, slope_dx, slope_dy, hr_lats, hr_lons,
                    )
                    if not (np.all(np.isfinite(loc_f)) and np.all(np.isfinite(wide_f))):
                        continue
                    st = stores[k]
                    st["cfsv2_local"][t_idx] = loc_f
                    st["cfsv2_wide"][t_idx] = wide_f
                    jp, jc, jn = max(0, k - 1), k, min(5, k + 1)
                    if jp in tp_cache and jc in tp_cache and jn in tp_cache:
                        st["cfsv2_adj_tp"][t_idx] = np.stack([tp_cache[jp][0], tp_cache[jc][0], tp_cache[jn][0]], axis=0)
                        st["cfsv2_adj_months"][t_idx] = [tp_cache[jp][1], tp_cache[jc][1], tp_cache[jn][1]]
                    st["cfsv2_valid"][t_idx] = True
                    st["cfsv2_source_code"][t_idx] = 3
    print(f"  CFSv2 done in {time.time()-s_t0:.1f}s (init sources: v21_main={src_counts[1]}, v21_patch={src_counts[2]}, v2_fb={src_counts[3]}, miss={src_counts[0]})")

    # ---------- 3. JMA CPS3 (availability-masked) ----------
    print("[3/4] Extracting availability-masked JMA CPS3 ...")
    s_t0 = time.time()
    for init_dt in all_inits:
        ym = init_dt.strftime("%Y%m")
        fp_v2 = JMA_V2_DIR / f"MODESv2_jma_cps3_{ym}_monthly_em.nc"
        fp_p = PATCH_DIR / f"MODESv21_jma_cps3_{ym}_monthly_em.nc"
        tasks = init_tasks[init_dt]
        if fp_v2.exists():
            with open_nc_safe(fp_v2) as ds:
                ym_to_j = {p: j for j, p in enumerate(_decode_ym_list(ds))}
                src_lats, src_lons = _get_coords(ds)
                for k, t_idx, target_dt in tasks:
                    j = ym_to_j.get((target_dt.year, target_dt.month))
                    if j is None:
                        continue
                    tp_raw = _clean_array(ds.variables["precsfc"][j], mask_low_sentinel=True) * float(target_dt.days_in_month)
                    tp_loc = _interp_2d(np.maximum(tp_raw, 0.0), src_lats, src_lons, loc_pts, loc_shape)
                    h_raw = _clean_array(ds.variables["h500"][j], mask_low_sentinel=True) * G_STD
                    h_loc_f = _interp_2d(h_raw, src_lats, src_lons, loc_pts, loc_shape)
                    st = stores[k]
                    if np.all(np.isfinite(tp_loc)):
                        st["jma_tp_local"][t_idx] = tp_loc
                        st["jma_tp_valid"][t_idx] = True
                    if np.all(np.isfinite(h_loc_f)):
                        st["jma_h500_local"][t_idx] = h_loc_f
                        st["jma_h500_valid"][t_idx] = True
        elif fp_p.exists():
            # Patch files carry undeclared -9999.9 over 1080 cells -> mask_low_sentinel=True
            with open_nc_safe(fp_p) as ds:
                ym_to_j = {p: j for j, p in enumerate(_decode_ym_list(ds))}
                src_lats, src_lons = _get_coords(ds)
                for k, t_idx, target_dt in tasks:
                    j = ym_to_j.get((target_dt.year, target_dt.month))
                    if j is None:
                        continue
                    tp_raw = _clean_array(ds.variables["tp"][j], mask_low_sentinel=True) * (
                        float(target_dt.days_in_month) * 86400.0 * 1000.0
                    )
                    tp_loc = _interp_2d(np.maximum(tp_raw, 0.0), src_lats, src_lons, loc_pts, loc_shape)
                    h_raw = _clean_array(ds.variables["h500"][j], mask_low_sentinel=True)
                    h_loc_f = _interp_2d(h_raw, src_lats, src_lons, loc_pts, loc_shape)
                    st = stores[k]
                    if np.all(np.isfinite(tp_loc)):
                        st["jma_tp_local"][t_idx] = tp_loc
                        st["jma_tp_valid"][t_idx] = True
                    if np.all(np.isfinite(h_loc_f)):
                        st["jma_h500_local"][t_idx] = h_loc_f
                        st["jma_h500_valid"][t_idx] = True
    print(f"  JMA CPS3 done in {time.time()-s_t0:.1f}s")

    # ---------- 4. NCC CSM1.1 (availability-masked) ----------
    print("[4/4] Extracting availability-masked NCC CSM1.1 ...")
    s_t0 = time.time()
    for init_dt in all_inits:
        ym = init_dt.strftime("%Y%m")
        fp = NCC_V2_DIR / f"MODESv2_ncc_csm11_{ym}_monthly_em.nc"
        if not fp.exists():
            continue
        tasks = init_tasks[init_dt]
        with open_nc_safe(fp) as ds:
            ym_to_j = {p: j for j, p in enumerate(_decode_ym_list(ds))}
            src_lats, src_lons = _get_coords(ds)
            for k, t_idx, target_dt in tasks:
                j = ym_to_j.get((target_dt.year, target_dt.month))
                if j is None:
                    continue
                tp_raw = _clean_array(ds.variables["precsfc"][j], mask_low_sentinel=True) * float(target_dt.days_in_month)
                tp_loc = _interp_2d(np.maximum(tp_raw, 0.0), src_lats, src_lons, loc_pts, loc_shape)
                h_raw = _clean_array(ds.variables["h500"][j], mask_low_sentinel=True) * G_STD
                h_loc_f = _interp_2d(h_raw, src_lats, src_lons, loc_pts, loc_shape)
                if np.all(np.isfinite(tp_loc)) and np.all(np.isfinite(h_loc_f)):
                    st = stores[k]
                    st["ncc_tp_local"][t_idx] = tp_loc
                    st["ncc_h500_local"][t_idx] = h_loc_f
                    st["ncc_valid"][t_idx] = True
    print(f"  NCC CSM1.1 done in {time.time()-s_t0:.1f}s")

    # ---------- Save per-lead caches ----------
    date_strs = np.asarray([d.strftime("%Y-%m-%d") for d in hr_dates], dtype="<U10")
    months_arr = np.asarray([d.month for d in hr_dates], dtype=np.int32)
    for k in leads_tuple:
        st = stores[k]
        init_strs = np.asarray([(d - pd.DateOffset(months=k)).strftime("%Y-%m-%d") for d in hr_dates], dtype="<U10")
        out_p = out_paths[k]
        np.savez_compressed(
            out_p,
            **st,
            jma_valid=st["jma_tp_valid"],
            seas5_sst_ocean_mask=seas5_ocean_mask.astype(bool),
            seas5_sst_lats=sst_lats.astype(np.float32),
            seas5_sst_lons=sst_lons.astype(np.float32),
            fcst_sst_idx_names=np.asarray(FCST_SST_IDX_NAMES),
            hr_mm=hr_mm.astype(np.float32),
            valid_mask=valid_mask.astype(bool),
            dates=date_strs,
            init_dates=init_strs,
            months=months_arr,
            local_var_names=np.asarray(LOCAL_VAR_NAMES),
            wide_var_names=np.asarray(WIDE_VAR_NAMES),
            latitudes=hr_lats.astype(np.float32),
            longitudes=hr_lons.astype(np.float32),
            wide_lats=wide_lats.astype(np.float32),
            wide_lons=wide_lons.astype(np.float32),
            lead_time=np.int32(k),
        )
        print(
            f"Saved L{k}: {out_p.name} ({out_p.stat().st_size/1e6:.1f} MB) | "
            f"SEAS5={int(st['seas5_valid'].sum())}/{n_t} "
            f"CFSv2={int(st['cfsv2_valid'].sum())}/{n_t} (sst={int(st['cfsv2_sst_valid'].sum())}) "
            f"JMA_tp={int(st['jma_tp_valid'].sum())}/{n_t} (h500={int(st['jma_h500_valid'].sum())}) "
            f"NCC={int(st['ncc_valid'].sum())}/{n_t}"
        )

    print(f"All leads {leads_tuple} complete in {time.time()-t0:.1f}s")
    return out_paths


if __name__ == "__main__":
    build_all_leads(leads=ALL_LEADS, overwrite=True)
