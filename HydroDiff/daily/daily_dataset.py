"""Fast Daily CHM_PRE_V2, OMI MJO, Terrain, and Strict-Causal Fold Dataset Builders.

Key safeguards:
1. Windows Chinese-path NetCDF files opened via ``open_nc_safe(path)``.
2. CMFD V2.0 snow strictly masked by ``cmfd_snow_clean_mask`` + ``log1p`` to remove
   the 2019-12..2024 Korea/Changbai snowfall spike caught during data audit (#11).
3. All climatologies, wet-day thresholds, scalers, and AR(1) autocorrelations are
   fitted STRICTLY on each fold's ``train_mask`` (zero leakage, zero F4_blind peek).
4. Fast caches stored strictly under ``D:\\Hydro_Workspace\\cache\\HydroDiff\\``.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import netCDF4 as nc
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import laplace
from torch.utils.data import Dataset

from HydroDiff.daily import (
    CHM_DAILY_DIR,
    DAILY_0P1_DATA_NPY,
    DAILY_0P1_META_NPZ,
    DAILY_0P5_CACHE,
    DAILY_CACHE_DIR,
    OMI_TXT_PATH,
)

# Tight China crop on the 0.5° (120, 140) grid (lats 60.0..0.5, lons 70.0..139.5)
# Divisible by 8 for clean 3-scale U-Net pooling: 80 x 136
# lat rows 10..90 -> 55.0..15.5 N; lon cols 2..138 -> 71.0..139.0 E
CROP_R0, CROP_R1 = 10, 90
CROP_C0, CROP_C1 = 2, 138
CROP_H = CROP_R1 - CROP_R0  # 80
CROP_W = CROP_C1 - CROP_C0  # 136

# Exact 4-fold expanding OOS specs matching get_4fold_splits in HydroDiff/data/dataset.py
FOLD_SPECS: Tuple[Tuple[str, str, str, str], ...] = (
    ("F1", "2013-12-31", "2014-01-01", "2016-12-31"),
    ("F2", "2016-12-31", "2017-01-01", "2019-12-31"),
    ("F3", "2019-12-31", "2020-01-01", "2022-12-31"),
    ("F4_blind", "2022-12-31", "2023-01-01", "2024-09-30"),
)


@contextmanager
def open_nc_safe(path: Path | str) -> Iterator[nc.Dataset]:
    """Open NetCDF4 files safely even when Windows paths contain Chinese characters."""
    p = Path(path).resolve()
    prev_cwd = os.getcwd()
    ds = None
    try:
        os.chdir(str(p.parent))
        ds = nc.Dataset(p.name, "r")
        yield ds
    finally:
        if ds is not None:
            try:
                ds.close()
            except Exception:
                pass
        os.chdir(prev_cwd)


def load_omi_daily(dates: pd.DatetimeIndex) -> np.ndarray:
    """Parse raw daily OMI (1991-01-01..2026-06-24) aligned strictly to ``dates``.

    Returns array ``(T, 3)`` float32 with columns ``[OMI1, OMI2, amp]``.
    """
    rows = []
    with open(OMI_TXT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
            o1, o2, amp = float(parts[3]), float(parts[4]), float(parts[5])
            rows.append((f"{y:04d}-{m:02d}-{d:02d}", o1, o2, amp))
    df = pd.DataFrame(rows, columns=["date", "omi1", "omi2", "amp"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    # Sentinel check (e.g. -999 / 999)
    for col in ("omi1", "omi2", "amp"):
        bad = df[col].abs() > 50.0
        if bad.any():
            df.loc[bad, col] = np.nan
    df = df.reindex(dates).ffill().bfill()
    arr = df[["omi1", "omi2", "amp"]].to_numpy(dtype=np.float32)
    assert np.isfinite(arr).all(), "OMI daily contains non-finite values after alignment!"
    return arr


def estimate_omi_dynamics_train(omi_daily: np.ndarray, tr_mask: np.ndarray) -> Tuple[float, float]:
    """Fit damped-oscillator decay timescale ``tau_d`` (days) and angular frequency ``omega`` (rad/day)
    strictly on ``tr_mask`` daily transitions.
    """
    idx = np.where(tr_mask)[0]
    # Keep consecutive day pairs strictly within training period
    pairs = idx[(idx + 1 < len(omi_daily)) & tr_mask[np.minimum(idx + 1, len(omi_daily) - 1)]]
    x0 = omi_daily[pairs, :2].astype(np.float64)
    x1 = omi_daily[pairs + 1, :2].astype(np.float64)
    # Fit 2x2 propagator A: x1 ~ x0 @ A^T
    A, _, _, _ = np.linalg.lstsq(x0, x1, rcond=None)
    # Extract mean rotation angle and damping radius from A^T
    cos_avg = 0.5 * (A[0, 0] + A[1, 1])
    sin_avg = 0.5 * (A[0, 1] - A[1, 0])  # row-vector convention
    r = float(np.clip(np.hypot(cos_avg, sin_avg), 0.90, 0.999))
    omega = float(np.arctan2(sin_avg, cos_avg))
    tau_d = float(-1.0 / np.log(r))
    tau_d = float(np.clip(tau_d, 8.0, 45.0))
    return tau_d, omega


def propagate_omi_damped(
    omi_vec: np.ndarray,
    lead_days: np.ndarray,
    tau_d: float,
    omega: float,
) -> np.ndarray:
    """Analytical damped-oscillator propagation of OMI(t_0-1) across lead days ``tau``.

    Args:
        omi_vec: ``(N, 2)`` [OMI1, OMI2] at ``t_0 - 1``
        lead_days: ``(L,)`` positive lead days (e.g. ``1..30``)
    Returns:
        ``(N, L, 3)`` array ``[omi1(tau), omi2(tau), amp(tau)]``.
    """
    tau = np.asarray(lead_days, dtype=np.float32)  # (L,)
    decay = np.exp(-tau / float(tau_d))
    c = np.cos(float(omega) * tau)
    s = np.sin(float(omega) * tau)
    o1 = omi_vec[:, 0:1]  # (N, 1)
    o2 = omi_vec[:, 1:2]
    # Note row-vector rotation matching fit in estimate_omi_dynamics_train
    p1 = decay[None, :] * (o1 * c[None, :] - o2 * s[None, :])
    p2 = decay[None, :] * (o1 * s[None, :] + o2 * c[None, :])
    amp = np.hypot(p1, p2)
    return np.stack([p1, p2, amp], axis=-1).astype(np.float32)


def _compute_0p1_to_0p5_mapping(
    lats_0p1: np.ndarray,
    lons_0p1: np.ndarray,
    valid_mask_0p1: np.ndarray,
    lats_0p5: np.ndarray,
    lons_0p5: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map every valid 0.1° cell to its enclosing 0.5° (120, 140) cell index."""
    yy, xx = np.where(valid_mask_0p1)
    lat_v = lats_0p1[yy]
    lon_v = lons_0p1[xx]
    # 0.5° grid: lats = 60.0, 59.5, ..., 0.5; lons = 70.0, 70.5, ..., 139.5
    r05 = np.rint((lats_0p5[0] - lat_v) / 0.5).astype(np.int32)
    c05 = np.rint((lon_v - lons_0p5[0]) / 0.5).astype(np.int32)
    in_bounds = (r05 >= 0) & (r05 < len(lats_0p5)) & (c05 >= 0) & (c05 < len(lons_0p5))
    assert in_bounds.all(), f"Found {(~in_bounds).sum()} 0.1° pixels outside 0.5° grid!"
    flat_0p5 = r05 * len(lons_0p5) + c05
    counts = np.zeros((len(lats_0p5), len(lons_0p5)), dtype=np.int32)
    np.add.at(counts, (r05, c05), 1)
    return r05, c05, flat_0p5


def build_daily_caches(force: bool = False) -> Dict[str, Path]:
    """Build compact fast daily caches (0.5° npz + packed 0.1° land float16 npy) once."""
    if (
        not force
        and DAILY_0P5_CACHE.exists()
        and DAILY_0P1_DATA_NPY.exists()
        and DAILY_0P1_META_NPZ.exists()
    ):
        print(f"[daily_dataset] Reusing existing daily caches under {DAILY_CACHE_DIR}")
        return {
            "daily_0p5": DAILY_0P5_CACHE,
            "daily_0p1_data": DAILY_0P1_DATA_NPY,
            "daily_0p1_meta": DAILY_0P1_META_NPZ,
        }

    t0 = time.time()
    print("[daily_dataset] Building fast daily CHM_PRE_V2 caches (1994-01-01..2024-09-30)...")

    c01_meta = np.load(DAILY_CACHE_DIR / "chm_pre_v2_monthly_0p1deg_1994_2024.npz")
    valid_mask_0p1 = np.asarray(c01_meta["valid_mask_0p1"], dtype=bool)
    lats_0p1 = np.asarray(c01_meta["latitudes"], dtype=np.float32)
    lons_0p1 = np.asarray(c01_meta["longitudes"], dtype=np.float32)
    monthly_0p1_prec = np.asarray(c01_meta["prec_mm"], dtype=np.float32)
    monthly_dates = pd.to_datetime(c01_meta["dates"])

    m0 = np.load(DAILY_CACHE_DIR / "mme_multilead_l0_raw.npz")
    hr_valid_mask = np.asarray(m0["valid_mask"], dtype=bool)
    lats_0p5 = np.asarray(m0["latitudes"], dtype=np.float32)
    lons_0p5 = np.asarray(m0["longitudes"], dtype=np.float32)

    r05, c05, flat_0p5 = _compute_0p1_to_0p5_mapping(
        lats_0p1, lons_0p1, valid_mask_0p1, lats_0p5, lons_0p5
    )
    h05, w05 = len(lats_0p5), len(lons_0p5)
    n_grid_0p5 = h05 * w05
    counts_flat = np.bincount(flat_0p5, minlength=n_grid_0p5).astype(np.int32)
    chm_0p5_mask = (counts_flat >= 1).reshape(h05, w05)
    chm_0p5_flat_idx = np.where(chm_0p5_mask.ravel())[0]
    remap = np.full(n_grid_0p5, -1, dtype=np.int32)
    remap[chm_0p5_flat_idx] = np.arange(len(chm_0p5_flat_idx), dtype=np.int32)
    pixel_to_compact = remap[flat_0p5]
    cell_counts_compact = counts_flat[chm_0p5_flat_idx].astype(np.float32)
    n_0p5 = len(chm_0p5_flat_idx)
    n_0p1 = int(valid_mask_0p1.sum())

    target_dates = pd.date_range("1994-01-01", "2024-09-30", freq="D")
    n_days = len(target_dates)

    # Pre-allocate compact arrays
    prec_0p5_mm = np.zeros((n_days, n_0p5), dtype=np.float32)
    wet1mm_frac_0p5 = np.zeros((n_days, n_0p5), dtype=np.float32)
    max01_0p5_mm = np.zeros((n_days, n_0p5), dtype=np.float32)
    land_0p1_f16 = np.zeros((n_days, n_0p1), dtype=np.float16)

    # Index mapping for fast scatter-add per day
    valid_yy, valid_xx = np.where(valid_mask_0p1)
    day_cursor = 0
    neg_count = 0
    nan_count = 0

    for yr in range(1994, 2025):
        nc_path = CHM_DAILY_DIR / f"CHM_PRE_V2_daily_{yr}.nc"
        if not nc_path.exists():
            raise FileNotFoundError(f"Missing CHM_PRE_V2 file: {nc_path}")
        with open_nc_safe(nc_path) as ds:
            arr = np.ma.filled(ds["prec"][:], np.nan).astype(np.float32)
            # 2024 only up to Sep 30 (274 days in leap year 2024)
            if yr == 2024:
                arr = arr[:274]
            t_yr = arr.shape[0]
            # Extract land pixels: (t_yr, n_0p1)
            p_land = arr[:, valid_yy, valid_xx]
            bad = ~np.isfinite(p_land)
            nan_count += int(bad.sum())
            neg_count += int((p_land[~bad] < 0.0).sum())
            np.nan_to_num(p_land, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            np.clip(p_land, 0.0, 1000.0, out=p_land)
            land_0p1_f16[day_cursor : day_cursor + t_yr] = p_land.astype(np.float16)

            # Vectorized aggregation to compact 0.5° cells
            for k in range(t_yr):
                pk = p_land[k]
                sums = np.bincount(pixel_to_compact, weights=pk, minlength=n_0p5)
                wets = np.bincount(
                    pixel_to_compact, weights=(pk >= 1.0).astype(np.float32), minlength=n_0p5
                )
                prec_0p5_mm[day_cursor + k] = (sums / cell_counts_compact).astype(np.float32)
                wet1mm_frac_0p5[day_cursor + k] = (wets / cell_counts_compact).astype(np.float32)
                mx = np.zeros(n_0p5, dtype=np.float32)
                np.maximum.at(mx, pixel_to_compact, pk)
                max01_0p5_mm[day_cursor + k] = mx

            day_cursor += t_yr
            if yr in (1994, 2000, 2010, 2020, 2024):
                print(f"  loaded {yr} ({t_yr} days, cursor={day_cursor}/{n_days})")

    assert day_cursor == n_days, f"Expected {n_days} days, got {day_cursor}"
    print(f"  raw CHM anomalies fixed: nan_count={nan_count}, neg_count={neg_count}")

    # Cross-check monthly sums vs chm_pre_v2_monthly_0p1deg_1994_2024.npz
    m_keys = target_dates.to_period("M")
    test_months = [0, 180, 368]
    for mi in test_months:
        sel = m_keys == monthly_dates[mi].to_period("M")
        s_day = land_0p1_f16[sel].astype(np.float32).sum(axis=0)
        s_ref = np.nan_to_num(monthly_0p1_prec[mi][valid_mask_0p1], nan=0.0)
        corr = float(np.corrcoef(s_day, s_ref)[0, 1])
        mae = float(np.mean(np.abs(s_day - s_ref)))
        print(f"  cross-check month {monthly_dates[mi].strftime('%Y-%m')}: r={corr:.6f}, MAE={mae:.4f} mm")
        assert corr > 0.9999, f"Daily-to-monthly mismatch: r={corr}"

    # Load daily OMI aligned to target_dates
    omi_daily = load_omi_daily(target_dates)

    # Save caches
    np.save(DAILY_0P1_DATA_NPY, land_0p1_f16)
    np.savez_compressed(
        DAILY_0P1_META_NPZ,
        dates=target_dates.strftime("%Y-%m-%d").to_numpy(),
        valid_mask_0p1=valid_mask_0p1,
        latitudes=lats_0p1,
        longitudes=lons_0p1,
        pixel_to_coarse_flat=flat_0p5.astype(np.int32),
        pixel_to_compact=pixel_to_compact.astype(np.int32),
        cell_counts_0p5=counts_flat.reshape(h05, w05).astype(np.int32),
    )
    np.savez_compressed(
        DAILY_0P5_CACHE,
        prec_0p5_mm=prec_0p5_mm,
        wet1mm_frac_0p5=wet1mm_frac_0p5,
        max01_0p5_mm=max01_0p5_mm,
        chm_0p5_mask=chm_0p5_mask,
        hr_valid_mask=hr_valid_mask,
        chm_0p5_flat_idx=chm_0p5_flat_idx.astype(np.int32),
        cell_counts_0p5=counts_flat.reshape(h05, w05).astype(np.int32),
        dates=target_dates.strftime("%Y-%m-%d").to_numpy(),
        latitudes=lats_0p5,
        longitudes=lons_0p5,
        omi_daily=omi_daily,
    )
    dt = time.time() - t0
    print(
        f"[daily_dataset] Built caches in {dt:.1f}s: "
        f"daily_0p5={DAILY_0P5_CACHE.stat().st_size/1e6:.1f} MB ({n_days}x{n_0p5}), "
        f"daily_0p1_f16={DAILY_0P1_DATA_NPY.stat().st_size/1e6:.1f} MB ({n_days}x{n_0p1})"
    )
    return {
        "daily_0p5": DAILY_0P5_CACHE,
        "daily_0p1_data": DAILY_0P1_DATA_NPY,
        "daily_0p1_meta": DAILY_0P1_META_NPZ,
    }


def load_daily_0p5_bundle() -> Dict:
    """Load the compact 0.5° daily precip, OMI, terrain, causal snow, and Lead-0 MME bundle."""
    d05 = np.load(DAILY_0P5_CACHE, allow_pickle=True)
    prec_compact = np.asarray(d05["prec_0p5_mm"], dtype=np.float32)  # (D, N_chm)
    chm_mask = np.asarray(d05["chm_0p5_mask"], dtype=bool)            # (120, 140)
    hr_mask = np.asarray(d05["hr_valid_mask"], dtype=bool)            # (120, 140)
    dates = pd.to_datetime(d05["dates"])
    lats = np.asarray(d05["latitudes"], dtype=np.float32)
    lons = np.asarray(d05["longitudes"], dtype=np.float32)
    omi_daily = np.asarray(d05["omi_daily"], dtype=np.float32)
    wet1_compact = np.asarray(d05["wet1mm_frac_0p5"], dtype=np.float32)

    # Static terrain (10, 120, 140)
    terr_d = np.load(DAILY_CACHE_DIR / "static_terrain_0p5deg.npz")
    terrain_0p5 = np.asarray(terr_d["terrain"], dtype=np.float32)

    # Causal CMFD snow (clean-masked!)
    clm_d = np.load(DAILY_CACHE_DIR / "causal_climate_land_memory.npz")
    init_dates_clm = pd.to_datetime(clm_d["init_dates"])
    snow_raw = np.asarray(clm_d["cmfd_snow_0p5deg"], dtype=np.float32)  # (375, 2, 120, 140)
    snow_clean_mask = np.asarray(clm_d["cmfd_snow_clean_mask"], dtype=bool)
    snow_clean = np.nan_to_num(snow_raw, nan=0.0, posinf=0.0, neginf=0.0)
    snow_clean = np.maximum(snow_clean, 0.0) * snow_clean_mask[None, None, :, :].astype(np.float32)
    snow_clean = np.log1p(snow_clean)

    # Lead-0 MME raw guidance (issued at init_date = target_date)
    mme0 = np.load(DAILY_CACHE_DIR / "mme_multilead_l0_raw.npz")
    mme_dates = pd.to_datetime(mme0["dates"])
    local_vars = [str(x) for x in mme0["local_var_names"]]
    # Select informative physical channels: tp, h500, u850, v850, t850, oro_uplift, moist_upslope
    keep_names = ["tp", "h500", "u850", "v850", "t850", "oro_uplift", "moist_upslope"]
    keep_idx = [local_vars.index(n) for n in keep_names]
    seas5_loc = np.asarray(mme0["seas5_local"][:, keep_idx], dtype=np.float32)
    cfsv2_loc = np.asarray(mme0["cfsv2_local"][:, keep_idx], dtype=np.float32)
    seas5_valid = np.asarray(mme0["seas5_valid"], dtype=bool)
    cfsv2_valid = np.asarray(mme0["cfsv2_valid"], dtype=bool)

    # Reconstruct cropped (D, H_c, W_c) float16? Let's keep compact (D, N_chm) float32
    # and scatter into crop mask on demand for tiny RAM footprint.
    crop_mask = chm_mask[CROP_R0:CROP_R1, CROP_C0:CROP_C1]
    yy_full, xx_full = np.where(chm_mask)
    crop_yy = yy_full - CROP_R0
    crop_xx = xx_full - CROP_C0
    assert (
        (crop_yy >= 0) & (crop_yy < CROP_H) & (crop_xx >= 0) & (crop_xx < CROP_W)
    ).all(), "Some CHM 0.5° cells fall outside CROP box!"

    return {
        "prec_compact": prec_compact,        # (D, N_chm)
        "wet1_compact": wet1_compact,        # (D, N_chm)
        "chm_mask": chm_mask,                # (120, 140)
        "hr_mask": hr_mask,                  # (120, 140)
        "crop_mask": crop_mask,              # (80, 136)
        "crop_yy": crop_yy,                  # (N_chm,)
        "crop_xx": crop_xx,                  # (N_chm,)
        "dates": dates,                      # (D,)
        "lats": lats,                        # (120,)
        "lons": lons,                        # (140,)
        "lats_crop": lats[CROP_R0:CROP_R1],
        "lons_crop": lons[CROP_C0:CROP_C1],
        "omi_daily": omi_daily,              # (D, 3)
        "terrain_crop": terrain_0p5[:, CROP_R0:CROP_R1, CROP_C0:CROP_C1],  # (10, 80, 136)
        "snow_init_dates": init_dates_clm,
        "snow_clean_crop": snow_clean[:, :, CROP_R0:CROP_R1, CROP_C0:CROP_C1],  # (375, 2, 80, 136)
        "snow_clean_mask_crop": snow_clean_mask[CROP_R0:CROP_R1, CROP_C0:CROP_C1],
        "mme_dates": mme_dates,
        "mme_var_names": keep_names,
        "seas5_crop": seas5_loc[:, :, CROP_R0:CROP_R1, CROP_C0:CROP_C1],   # (369, 7, 80, 136)
        "cfsv2_crop": cfsv2_loc[:, :, CROP_R0:CROP_R1, CROP_C0:CROP_C1],   # (369, 7, 80, 136)
        "seas5_valid": seas5_valid,
        "cfsv2_valid": cfsv2_valid,
    }


def compute_doy_climatology_train(
    prec_compact: np.ndarray,
    dates: pd.DatetimeIndex,
    tr_mask: np.ndarray,
    sigma_days: float = 15.0,
) -> Dict[str, np.ndarray]:
    """Compute circular Gaussian-smoothed daily DOY climatologies strictly on ``tr_mask``."""
    p_tr = prec_compact[tr_mask].astype(np.float64)
    sq_tr = np.sqrt(np.maximum(p_tr, 0.0))
    doy_tr = np.minimum(dates[tr_mask].dayofyear.to_numpy() - 1, 364)  # 0..364
    n_c = prec_compact.shape[1]

    # Sum per raw DOY
    cnt = np.bincount(doy_tr, minlength=365).astype(np.float64)  # (365,)
    sum_mm = np.zeros((365, n_c), dtype=np.float64)
    sum_sq = np.zeros((365, n_c), dtype=np.float64)
    sum_sq2 = np.zeros((365, n_c), dtype=np.float64)
    thresholds = (0.1, 1.0, 10.0, 25.0)
    sum_wet = {th: np.zeros((365, n_c), dtype=np.float64) for th in thresholds}
    sum_wet1_sq = np.zeros((365, n_c), dtype=np.float64)
    sum_wet1_cnt = np.zeros((365, n_c), dtype=np.float64)

    np.add.at(sum_mm, doy_tr, p_tr)
    np.add.at(sum_sq, doy_tr, sq_tr)
    np.add.at(sum_sq2, doy_tr, sq_tr ** 2)
    wet1 = (p_tr >= 0.1).astype(np.float64)
    np.add.at(sum_wet1_sq, doy_tr, sq_tr * wet1)
    np.add.at(sum_wet1_cnt, doy_tr, wet1)
    for th in thresholds:
        np.add.at(sum_wet[th], doy_tr, (p_tr >= th).astype(np.float64))

    # Circular Gaussian smoothing kernel over 365 days
    idx = np.arange(365, dtype=np.float64)
    dist = np.abs(idx[:, None] - idx[None, :])
    dist = np.minimum(dist, 365.0 - dist)
    K = np.exp(-0.5 * (dist / float(sigma_days)) ** 2)

    den = np.maximum(K @ cnt, 1e-8)[:, None]
    clim_mm = ((K @ sum_mm) / den).astype(np.float32)
    clim_sq = ((K @ sum_sq) / den).astype(np.float32)
    var_sq = np.maximum((K @ sum_sq2) / den - clim_sq.astype(np.float64) ** 2, 0.01)
    std_sq = np.sqrt(var_sq).astype(np.float32)

    den_w = np.maximum(K @ sum_wet1_cnt, 1e-6)
    clim_wet_sq = ((K @ sum_wet1_sq) / den_w).astype(np.float32)

    clim_p_wet = {}
    for th in thresholds:
        clim_p_wet[th] = np.clip((K @ sum_wet[th]) / den, 1e-4, 1.0 - 1e-4).astype(np.float32)

    return {
        "clim_mm": clim_mm,          # (365, N_chm)
        "clim_sq": clim_sq,          # (365, N_chm)
        "std_sq": std_sq,            # (365, N_chm)
        "clim_wet_sq": clim_wet_sq,  # (365, N_chm) conditional on >=0.1 mm/day
        "clim_p_wet": clim_p_wet,    # dict[th -> (365, N_chm)]
    }


def compute_antecedent_compact(prec_compact: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute strictly causal antecedent daily precipitation features on (D, N_chm).

    For issue index ``t_0``, every feature uses ONLY days ``<= t_0 - 1``!
    Specifically, output[t_0] contains:
      - ``lag1``: P(t_0 - 1)
      - ``lag3``: P(t_0 - 3)
      - ``api7``: EMA with decay 0.85 ending at t_0 - 1
      - ``api15``: EMA with decay 0.92 ending at t_0 - 1
      - ``api45``: EMA with decay 0.96 ending at t_0 - 1
      - ``wet15``: fraction of wet days (>=0.1 mm/day) in [t_0-15, t_0-1]
    """
    D, N = prec_compact.shape
    lag1 = np.zeros_like(prec_compact, dtype=np.float32)
    lag3 = np.zeros_like(prec_compact, dtype=np.float32)
    lag1[1:] = prec_compact[:-1]
    lag3[3:] = prec_compact[:-3]

    def _ema(k: float) -> np.ndarray:
        out = np.zeros((D, N), dtype=np.float32)
        cur = np.zeros(N, dtype=np.float32)
        w = 1.0 - k
        for t in range(1, D):
            cur = k * cur + w * prec_compact[t - 1]
            out[t] = cur
        return out

    api7 = _ema(0.85)
    api15 = _ema(0.92)
    api45 = _ema(0.96)

    wet_ind = (prec_compact >= 0.1).astype(np.float32)
    csum = np.zeros((D + 1, N), dtype=np.float32)
    np.cumsum(wet_ind, axis=0, out=csum[1:])
    wet15 = np.zeros((D, N), dtype=np.float32)
    for t in range(1, D):
        s0 = max(0, t - 15)
        wet15[t] = (csum[t] - csum[s0]) / float(t - s0)

    return {
        "lag1": np.sqrt(np.maximum(lag1, 0.0)),
        "lag3": np.sqrt(np.maximum(lag3, 0.0)),
        "api7": np.sqrt(np.maximum(api7, 0.0)),
        "api15": np.sqrt(np.maximum(api15, 0.0)),
        "api45": np.sqrt(np.maximum(api45, 0.0)),
        "wet15": wet15,
    }


def _fit_field_scaler(arr: np.ndarray, mask_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-channel mean/std strictly over valid spatial cells and training samples."""
    # arr: (T, C, H, W)
    c = arr.shape[1]
    mean = np.zeros(c, dtype=np.float32)
    std = np.ones(c, dtype=np.float32)
    for i in range(c):
        vals = arr[:, i][:, mask_2d]
        vals = vals[np.isfinite(vals)]
        if vals.size > 0:
            mean[i] = float(vals.mean())
            std[i] = max(float(vals.std()), 1e-4)
    return mean, std


def prepare_daily_fold_context(
    bundle: Dict,
    antecedent: Dict[str, np.ndarray],
    train_end: str,
    test_start: str,
    test_end: str,
    train_stride: int = 3,
    lead_days: int = 30,
) -> Dict:
    """Prepare strictly zero-leakage per-fold features, scalers, climatologies, and indices."""
    dates: pd.DatetimeIndex = bundle["dates"]
    mme_dates: pd.DatetimeIndex = bundle["mme_dates"]
    snow_dates: pd.DatetimeIndex = bundle["snow_init_dates"]
    crop_mask = bundle["crop_mask"]

    tr_day_mask = np.asarray(dates <= pd.Timestamp(train_end), dtype=bool)
    te_day_mask = np.asarray(
        (dates >= pd.Timestamp(test_start)) & (dates <= pd.Timestamp(test_end)),
        dtype=bool,
    )

    # Monthly train mask strictly for MME/snow scalers & monthly anomaly climatologies
    mme_tr_mask = np.asarray(mme_dates <= pd.Timestamp(train_end), dtype=bool)
    snow_tr_mask = np.asarray(snow_dates < pd.Timestamp(test_start), dtype=bool)

    # 1. Fit daily smoothed climatology strictly on tr_day_mask
    doy_clim = compute_doy_climatology_train(bundle["prec_compact"], dates, tr_day_mask)

    # 2. Fit OMI damped oscillator dynamics strictly on tr_day_mask
    tau_d, omega = estimate_omi_dynamics_train(bundle["omi_daily"], tr_day_mask)

    # 3. Map every calendar date t_0 -> causal month index for MME (issued at month start <= t_0)
    #    and snow (issued at month start <= t_0, whose values are strictly < month start <= t_0!)
    mme_map = {d.to_period("M"): i for i, d in enumerate(mme_dates)}
    snow_map = {d.to_period("M"): i for i, d in enumerate(snow_dates)}
    date_periods = dates.to_period("M")
    mme_idx_for_day = np.array([mme_map.get(p, -1) for p in date_periods], dtype=np.int32)
    snow_idx_for_day = np.array([snow_map.get(p, -1) for p in date_periods], dtype=np.int32)

    # 4. Fit strict per-fold scalers for SEAS5, CFSv2, Snow, Terrain
    s5 = np.nan_to_num(bundle["seas5_crop"].copy(), nan=0.0, posinf=0.0, neginf=0.0)
    cf = np.nan_to_num(bundle["cfsv2_crop"].copy(), nan=0.0, posinf=0.0, neginf=0.0)
    # sqrt transform on tp (channel 0)
    s5[:, 0] = np.sqrt(np.maximum(s5[:, 0], 0.0))
    cf[:, 0] = np.sqrt(np.maximum(cf[:, 0], 0.0))

    s5_tr_valid = mme_tr_mask & bundle["seas5_valid"]
    cf_tr_valid = mme_tr_mask & bundle["cfsv2_valid"]

    # Deseasonalized monthly anomaly for tp (channel 0) strictly on train
    mme_months = mme_dates.month.to_numpy()
    s5_tp_anom = np.zeros_like(s5[:, 0])
    cf_tp_anom = np.zeros_like(cf[:, 0])
    for m in range(1, 13):
        ms5 = s5_tr_valid & (mme_months == m)
        mcf = cf_tr_valid & (mme_months == m)
        s5_mu = s5[ms5, 0].mean(axis=0)
        s5_sd = np.maximum(s5[ms5, 0].std(axis=0), 0.25)
        cf_mu = cf[mcf, 0].mean(axis=0)
        cf_sd = np.maximum(cf[mcf, 0].std(axis=0), 0.25)
        sel = mme_months == m
        s5_tp_anom[sel] = np.clip((s5[sel, 0] - s5_mu[None]) / s5_sd[None], -4.0, 4.0)
        cf_tp_anom[sel] = np.clip((cf[sel, 0] - cf_mu[None]) / cf_sd[None], -4.0, 4.0)
    # Zero out invalid SEAS5 months
    s5_tp_anom[~bundle["seas5_valid"]] = 0.0

    s5_mean, s5_std = _fit_field_scaler(s5[s5_tr_valid], crop_mask)
    cf_mean, cf_std = _fit_field_scaler(cf[cf_tr_valid], crop_mask)
    s5_z = np.clip((s5 - s5_mean[None, :, None, None]) / s5_std[None, :, None, None], -4.0, 4.0)
    cf_z = np.clip((cf - cf_mean[None, :, None, None]) / cf_std[None, :, None, None], -4.0, 4.0)
    s5_z[~bundle["seas5_valid"]] = 0.0

    # Availability-masked MME consensus (tp_anom, h500_z, oro_uplift_z, moist_upslope_z) & spread |S5-CF|
    s5w = bundle["seas5_valid"].astype(np.float32)[:, None, None]
    cfw = bundle["cfsv2_valid"].astype(np.float32)[:, None, None]
    denom = np.maximum(s5w + cfw, 1.0)
    mme_tp_anom = (s5w * s5_tp_anom + cfw * cf_tp_anom) / denom
    tp_spread = np.abs(s5_tp_anom - cf_tp_anom) * s5w
    mme_h500 = (s5w * s5_z[:, 1] + cfw * cf_z[:, 1]) / denom
    mme_u850 = (s5w * s5_z[:, 2] + cfw * cf_z[:, 2]) / denom
    mme_v850 = (s5w * s5_z[:, 3] + cfw * cf_z[:, 3]) / denom
    mme_oro = (s5w * s5_z[:, 5] + cfw * cf_z[:, 5]) / denom
    mme_mups = (s5w * s5_z[:, 6] + cfw * cf_z[:, 6]) / denom
    # Compact MME stack: (369, 9, 80, 136)
    mme_feat = np.stack(
        [mme_tp_anom, s5_tp_anom, cf_tp_anom, tp_spread, mme_h500, mme_u850, mme_v850, mme_oro, mme_mups],
        axis=1,
    ).astype(np.float32)

    # Terrain normalized strictly over crop_mask
    terr = bundle["terrain_crop"].copy()  # (10, 80, 136)
    t_mean = np.zeros(terr.shape[0], dtype=np.float32)
    t_std = np.ones(terr.shape[0], dtype=np.float32)
    for i in range(terr.shape[0]):
        vals = terr[i][crop_mask]
        t_mean[i] = float(vals.mean())
        t_std[i] = max(float(vals.std()), 1e-4)
    terr_z = np.clip((terr - t_mean[:, None, None]) / t_std[:, None, None], -4.0, 4.0)
    # Keep 8 core static channels (elev, roughness, slope_dx, slope_dy, aspect_sin, aspect_cos, tpi, lsm)
    terr_feat = terr_z[[0, 1, 2, 3, 5, 6, 7, 8]].astype(np.float32)

    # Snow normalized strictly on snow_tr_mask & clean mask
    snow = bundle["snow_clean_crop"]
    snow_mask = bundle["snow_clean_mask_crop"] & crop_mask
    sn_mean, sn_std = _fit_field_scaler(snow[snow_tr_mask], snow_mask)
    snow_z = np.clip((snow - sn_mean[None, :, None, None]) / sn_std[None, :, None, None], -4.0, 4.0)
    snow_z = snow_z * bundle["snow_clean_mask_crop"][None, None, :, :].astype(np.float32)

    # Antecedent scalers strictly on tr_day_mask
    ant_keys = ("lag1", "lag3", "api7", "api15", "api45", "wet15")
    ant_stats = {}
    for k in ant_keys:
        v = antecedent[k][tr_day_mask]
        ant_stats[k] = (float(v.mean()), max(float(v.std()), 1e-4))

    # Build issue date indices
    # Training: start at day 45 (so api45 fully warmed up), stride=train_stride,
    # STRICTLY ensuring t_0 + lead_days <= last training day!
    tr_idx_all = np.where(tr_day_mask)[0]
    tr_last = int(tr_idx_all[-1])
    train_issues = np.arange(45, tr_last - lead_days + 1, train_stride, dtype=np.int32)
    # Filter only those with valid MME & snow index
    train_issues = train_issues[
        (mme_idx_for_day[train_issues] >= 0) & (snow_idx_for_day[train_issues] >= 0)
    ]

    # Evaluation: 1st-of-month issue dates inside [test_start, test_end]
    # matching monthly 128m OOS (F1-F3: 36 each, F4: 20 or 21 months; last month ends 2024-09-30)
    te_idx_all = np.where(te_day_mask & (dates.day == 1))[0]
    te_last = int(np.where(te_day_mask)[0][-1])
    test_issues = te_idx_all[
        (mme_idx_for_day[te_idx_all] >= 0) & (snow_idx_for_day[te_idx_all] >= 0)
    ].astype(np.int32)

    # Fit lag-1 AR(1) autocorrelation of daily normalized sqrt anomalies strictly on train
    doy_all = np.minimum(dates.dayofyear.to_numpy() - 1, 364)
    p_tr = bundle["prec_compact"][tr_day_mask]
    sq_tr = np.sqrt(np.maximum(p_tr, 0.0))
    res_tr = (sq_tr - doy_clim["clim_sq"][doy_all[tr_day_mask]]) / np.maximum(
        doy_clim["std_sq"][doy_all[tr_day_mask]], 0.25
    )
    r0 = res_tr[:-1]
    r1 = res_tr[1:]
    num = float(np.mean(r0 * r1))
    den = float(np.sqrt(np.mean(r0 ** 2) * np.mean(r1 ** 2)) + 1e-8)
    ar1_rho = float(np.clip(num / den, 0.25, 0.78))

    # Also fit wet-day lag-1 correlation (for correlated probit occurrence sampling)
    w_tr = (p_tr >= 0.1).astype(np.float32)
    w0 = w_tr[:-1] - w_tr[:-1].mean(axis=0, keepdims=True)
    w1 = w_tr[1:] - w_tr[1:].mean(axis=0, keepdims=True)
    wet_rho = float(np.clip(np.sum(w0 * w1) / (np.sqrt(np.sum(w0 ** 2) * np.sum(w1 ** 2)) + 1e-8), 0.20, 0.75))

    return {
        "train_issues": train_issues,
        "test_issues": test_issues,
        "te_last_idx": te_last,
        "tr_day_mask": tr_day_mask,
        "te_day_mask": te_day_mask,
        "doy_clim": doy_clim,
        "doy_all": doy_all,
        "tau_d": tau_d,
        "omega": omega,
        "mme_feat": mme_feat,              # (369, 9, 80, 136)
        "mme_idx_for_day": mme_idx_for_day,
        "seas5_valid": bundle["seas5_valid"],
        "terr_feat": terr_feat,            # (8, 80, 136)
        "snow_z": snow_z,                  # (375, 2, 80, 136)
        "snow_idx_for_day": snow_idx_for_day,
        "ant_stats": ant_stats,
        "ant_keys": ant_keys,
        "ar1_rho": ar1_rho,
        "wet_rho": wet_rho,
    }


def scatter_compact_to_crop(
    vec: np.ndarray,
    crop_yy: np.ndarray,
    crop_xx: np.ndarray,
    fill: float = 0.0,
) -> np.ndarray:
    """Scatter ``(N_chm,)`` -> ``(CROP_H, CROP_W)``."""
    out = np.full((CROP_H, CROP_W), fill, dtype=np.float32)
    out[crop_yy, crop_xx] = vec
    return out


def build_daily_input_tensor(
    t0_idx: int,
    lead_day: int,
    bundle: Dict,
    antecedent: Dict[str, np.ndarray],
    ctx: Dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble ``(x_spatial [28, 80, 136], c_vec [13], clim_sq_crop [80, 136])`` for ``(t0, tau)``.

    Strictly causal: every antecedent/snow/OMI/MME input is <= t_0 (no target leakage).
    """
    yy, xx = bundle["crop_yy"], bundle["crop_xx"]
    target_idx = min(t0_idx + lead_day, len(bundle["dates"]) - 1)
    doy_tgt = int(ctx["doy_all"][target_idx])

    # 1. Antecedent precip (6 ch)
    ant_maps = []
    for k in ctx["ant_keys"]:
        mu, sd = ctx["ant_stats"][k]
        z = np.clip((antecedent[k][t0_idx] - mu) / sd, -4.0, 4.0)
        ant_maps.append(scatter_compact_to_crop(z, yy, xx))

    # 2. Clean snow (2 ch)
    si = int(ctx["snow_idx_for_day"][t0_idx])
    snow_map = ctx["snow_z"][si]  # (2, 80, 136)

    # 3. MME Lead-0 guidance (9 ch)
    mi = int(ctx["mme_idx_for_day"][t0_idx])
    mme_map = ctx["mme_feat"][mi]  # (9, 80, 136)

    # 4. Static terrain (8 ch)
    terr_map = ctx["terr_feat"]  # (8, 80, 136)

    # 5. Climatology prior context at target DOY (3 ch: clim_sq, std_sq, clim_p_wet_1.0)
    clim_sq_c = scatter_compact_to_crop(ctx["doy_clim"]["clim_sq"][doy_tgt], yy, xx)
    std_sq_c = scatter_compact_to_crop(ctx["doy_clim"]["std_sq"][doy_tgt], yy, xx)
    pw1_c = scatter_compact_to_crop(ctx["doy_clim"]["clim_p_wet"][1.0][doy_tgt], yy, xx)

    # Normalize climatology channels lightly for conditioning
    clim_sq_n = (clim_sq_c - 1.0) / 1.5
    std_sq_n = (std_sq_c - 1.0) / 1.5
    pw1_n = (pw1_c - 0.25) / 0.25

    x_sp = np.concatenate(
        [
            np.stack(ant_maps, axis=0),     # 6
            snow_map,                        # 2
            mme_map,                         # 9
            terr_map,                        # 8
            np.stack([clim_sq_n, std_sq_n, pw1_n], axis=0),  # 3 -> total 28
        ],
        axis=0,
    ).astype(np.float32)

    # Scalar conditioning vector (13 dims)
    omi0 = bundle["omi_daily"][max(t0_idx - 1, 0), :2]
    omi_tau = propagate_omi_damped(omi0[None, :], np.array([lead_day]), ctx["tau_d"], ctx["omega"])[0, 0]
    ang = 2.0 * np.pi * (float(doy_tgt) / 365.25)
    c_vec = np.array(
        [
            lead_day / 30.0,
            np.exp(-lead_day / 7.0),
            np.exp(-lead_day / 14.0),
            omi_tau[0],
            omi_tau[1],
            omi_tau[2],
            omi0[0],
            omi0[1],
            np.sin(ang),
            np.cos(ang),
            np.sin(2.0 * ang),
            np.cos(2.0 * ang),
            float(ctx["seas5_valid"][mi]),
        ],
        dtype=np.float32,
    )
    return x_sp, c_vec, clim_sq_c


class DailyS2STrainDataset(Dataset):
    """Randomly samples `(issue_idx, lead_day)` daily transitions strictly inside `train_issues`."""

    def __init__(
        self,
        bundle: Dict,
        antecedent: Dict[str, np.ndarray],
        ctx: Dict,
        lead_days: int = 30,
        samples_per_epoch: int = 8192,
        seed: int = 42,
    ):
        self.bundle = bundle
        self.antecedent = antecedent
        self.ctx = ctx
        self.train_issues = ctx["train_issues"]
        self.lead_days = lead_days
        self.samples_per_epoch = samples_per_epoch
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int):
        # Mix uniform lead days with slight oversampling of Days 1-14 (high skill window)
        t0 = int(self.train_issues[self.rng.integers(0, len(self.train_issues))])
        if self.rng.random() < 0.35:
            lead = int(self.rng.integers(1, 11))
        else:
            lead = int(self.rng.integers(1, self.lead_days + 1))

        x_sp, c_vec, clim_sq_c = build_daily_input_tensor(t0, lead, self.bundle, self.antecedent, self.ctx)
        tgt_idx = t0 + lead
        doy_tgt = int(self.ctx["doy_all"][tgt_idx])
        p_tgt_compact = self.bundle["prec_compact"][tgt_idx]
        yy, xx = self.bundle["crop_yy"], self.bundle["crop_xx"]

        p_mm = scatter_compact_to_crop(p_tgt_compact, yy, xx)
        std_sq = scatter_compact_to_crop(self.ctx["doy_clim"]["std_sq"][doy_tgt], yy, xx)
        pw01 = scatter_compact_to_crop(self.ctx["doy_clim"]["clim_p_wet"][0.1][doy_tgt], yy, xx)
        pw1 = scatter_compact_to_crop(self.ctx["doy_clim"]["clim_p_wet"][1.0][doy_tgt], yy, xx)
        pw10 = scatter_compact_to_crop(self.ctx["doy_clim"]["clim_p_wet"][10.0][doy_tgt], yy, xx)
        pw25 = scatter_compact_to_crop(self.ctx["doy_clim"]["clim_p_wet"][25.0][doy_tgt], yy, xx)
        clim_p_stack = np.stack([pw01, pw1, pw10, pw25], axis=0)
        clim_logit_stack = np.log(
            np.clip(clim_p_stack, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(clim_p_stack, 1e-4, 1.0 - 1e-4))
        ).astype(np.float32)

        return (
            torch.from_numpy(x_sp),
            torch.from_numpy(c_vec),
            torch.from_numpy(clim_sq_c),
            torch.from_numpy(clim_logit_stack),
            torch.from_numpy(std_sq),
            torch.from_numpy(p_mm),
        )


def load_0p1_terrain_features() -> Dict[str, np.ndarray]:
    """Load 0.1° static terrain (10 ch) + EdgeGeoDiff DEM Laplacian edge channel."""
    t1 = np.load(DAILY_CACHE_DIR / "static_terrain_0p1deg.npz")
    terrain = np.asarray(t1["terrain"], dtype=np.float32)  # (10, 360, 640)
    meta = np.load(DAILY_0P1_META_NPZ, allow_pickle=True)
    valid_mask = np.asarray(meta["valid_mask_0p1"], dtype=bool)
    elev = terrain[0]
    dem_edge = laplace(elev).astype(np.float32)
    full = np.concatenate([terrain, dem_edge[None, :, :]], axis=0)  # (11, 360, 640)

    # Standardize strictly over valid China 0.1° land pixels (static terrain has zero time leakage!)
    mean = np.zeros(full.shape[0], dtype=np.float32)
    std = np.ones(full.shape[0], dtype=np.float32)
    for c in range(full.shape[0]):
        vals = full[c][valid_mask]
        mean[c] = float(vals.mean())
        std[c] = max(float(vals.std()), 1e-4)
    full_z = np.clip((full - mean[:, None, None]) / std[:, None, None], -5.0, 5.0).astype(np.float32)
    return {
        "terrain_z": full_z,           # (11, 360, 640)
        "valid_mask_0p1": valid_mask,  # (360, 640)
        "lats_0p1": np.asarray(meta["latitudes"], dtype=np.float32),
        "lons_0p1": np.asarray(meta["longitudes"], dtype=np.float32),
        "dates": pd.to_datetime(meta["dates"]),
        "pixel_to_coarse_flat": np.asarray(meta["pixel_to_coarse_flat"], dtype=np.int32),
        "pixel_to_compact": np.asarray(meta["pixel_to_compact"], dtype=np.int32),
        "cell_counts_0p5": np.asarray(meta["cell_counts_0p5"], dtype=np.int32),
    }


def upsample_0p5_to_0p1_bilinear(
    field_0p5_120x140: np.ndarray,
    lats_0p5: np.ndarray,
    lons_0p5: np.ndarray,
    lats_0p1: np.ndarray,
    lons_0p1: np.ndarray,
) -> np.ndarray:
    """Fast exact bilinear interpolation from (120, 140) (lat descending!) -> (360, 640)."""
    # lats_0p5 goes 60.0 -> 0.5 (step -0.5); lons_0p5 goes 70.0 -> 139.5 (step +0.5)
    f = np.asarray(field_0p5_120x140, dtype=np.float32)
    y = (lats_0p5[0] - lats_0p1) / 0.5
    x = (lons_0p1 - lons_0p5[0]) / 0.5
    y0 = np.clip(np.floor(y).astype(np.int32), 0, f.shape[0] - 2)
    x0 = np.clip(np.floor(x).astype(np.int32), 0, f.shape[1] - 2)
    wy = np.clip(y - y0, 0.0, 1.0).astype(np.float32)[:, None]
    wx = np.clip(x - x0, 0.0, 1.0).astype(np.float32)[None, :]
    v00 = f[y0[:, None], x0[None, :]]
    v01 = f[y0[:, None], x0[None, :] + 1]
    v10 = f[y0[:, None] + 1, x0[None, :]]
    v11 = f[y0[:, None] + 1, x0[None, :] + 1]
    return (
        (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01)
        + wy * ((1.0 - wx) * v10 + wx * v11)
    ).astype(np.float32)


class TerrainPatchDataset(Dataset):
    """Translation-equivariant random 128x128 patch dataset from packed 0.1° CHM_PRE_V2 + 0.5° pairs."""

    def __init__(
        self,
        land_0p1_mmap: np.ndarray,
        prec_0p5_compact: np.ndarray,
        chm_0p5_mask: np.ndarray,
        lats_0p5: np.ndarray,
        lons_0p5: np.ndarray,
        terr_info: Dict[str, np.ndarray],
        day_indices: np.ndarray,
        patch_size: int = 128,
        samples_per_epoch: int = 4096,
        seed: int = 42,
    ):
        self.land_0p1 = land_0p1_mmap
        self.prec_0p5 = prec_0p5_compact
        self.chm_0p5_mask = chm_0p5_mask
        self.lats_0p5 = lats_0p5
        self.lons_0p5 = lons_0p5
        self.terr_z = terr_info["terrain_z"]
        self.valid_mask = terr_info["valid_mask_0p1"]
        self.lats_0p1 = terr_info["lats_0p1"]
        self.lons_0p1 = terr_info["lons_0p1"]
        self.dates = terr_info["dates"]
        self.day_indices = np.asarray(day_indices, dtype=np.int32)
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch
        self.rng = np.random.default_rng(seed)

        # Precompute mapping of valid pixels for fast scattering
        self.valid_yy, self.valid_xx = np.where(self.valid_mask)
        # Precompute valid patch top-left corners with >= 25% China land pixels
        H, W = self.valid_mask.shape
        candidates = []
        for r0 in range(0, H - patch_size + 1, 16):
            for c0 in range(0, W - patch_size + 1, 16):
                frac = float(self.valid_mask[r0 : r0 + patch_size, c0 : c0 + patch_size].mean())
                if frac >= 0.25:
                    candidates.append((r0, c0))
        self.patch_corners = np.array(candidates, dtype=np.int32)

        # Precompute bilinear indices from 0.5° -> 0.1° for O(1) patch interpolation
        y = (lats_0p5[0] - self.lats_0p1) / 0.5
        x = (self.lons_0p1 - lons_0p5[0]) / 0.5
        self.y0 = np.clip(np.floor(y).astype(np.int32), 0, len(lats_0p5) - 2)
        self.x0 = np.clip(np.floor(x).astype(np.int32), 0, len(lons_0p5) - 2)
        self.wy = np.clip(y - self.y0, 0.0, 1.0).astype(np.float32)
        self.wx = np.clip(x - self.x0, 0.0, 1.0).astype(np.float32)

        # Full 0.5° grid index for mass-conservation block IDs
        self.coarse_id_grid = np.full((H, W), -1, dtype=np.int32)
        self.coarse_id_grid[self.valid_yy, self.valid_xx] = terr_info["pixel_to_compact"]

        # Cache full-grid rainy day weights lightly (bias slightly toward rainy days for sharper extremes)
        day_means = self.prec_0p5[self.day_indices].mean(axis=1)
        w = 0.5 + 0.5 * (day_means / max(float(day_means.mean()), 1e-3))
        self.day_probs = w / w.sum()

        # Precompute chm_0p5 index buffer
        self.m05_yy, self.m05_xx = np.where(chm_0p5_mask)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int):
        di = int(self.rng.choice(self.day_indices, p=self.day_probs))
        r0, c0 = self.patch_corners[self.rng.integers(0, len(self.patch_corners))]
        ps = self.patch_size
        r1, c1 = r0 + ps, c0 + ps

        # Build coarse 0.5° grid and bilinearly interpolate only patch slice
        g05 = np.zeros((len(self.lats_0p5), len(self.lons_0p5)), dtype=np.float32)
        g05[self.m05_yy, self.m05_xx] = self.prec_0p5[di]
        y0 = self.y0[r0:r1]
        x0 = self.x0[c0:c1]
        wy = self.wy[r0:r1, None]
        wx = self.wx[c0:c1][None, :]
        c_mm = (
            (1.0 - wy) * ((1.0 - wx) * g05[y0[:, None], x0[None, :]] + wx * g05[y0[:, None], x0[None, :] + 1])
            + wy * ((1.0 - wx) * g05[y0[:, None] + 1, x0[None, :]] + wx * g05[y0[:, None] + 1, x0[None, :] + 1])
        ).astype(np.float32)
        c_sq = np.sqrt(np.maximum(c_mm, 0.0))
        c_l1 = np.log1p(np.maximum(c_mm, 0.0))

        # Scatter target 0.1° patch cleanly from packed land vector
        m_patch = self.valid_mask[r0:r1, c0:c1]
        t_mm = np.zeros((ps, ps), dtype=np.float32)
        # Fast lookup using row-wise flat index? Actually copy slice via cached mask:
        # Build flat lookup lazily once if needed — here vectorized searchsorted on row bounds is fast!
        p_day = self.land_0p1[di].astype(np.float32)
        t_full_view = np.zeros(self.valid_mask.shape, dtype=np.float32)
        t_full_view[self.valid_yy, self.valid_xx] = p_day
        t_mm = t_full_view[r0:r1, c0:c1]

        doy = float(self.dates[di].dayofyear)
        ang = 2.0 * np.pi * (doy / 365.25)
        sin_c = np.full((1, ps, ps), np.sin(ang), dtype=np.float32)
        cos_c = np.full((1, ps, ps), np.cos(ang), dtype=np.float32)

        x_in = np.concatenate(
            [
                c_sq[None, :, :],                # 1
                c_l1[None, :, :],                # 1
                self.terr_z[:, r0:r1, c0:c1],    # 11
                sin_c,                           # 1
                cos_c,                           # 1 -> 15 channels
            ],
            axis=0,
        ).astype(np.float32)

        return (
            torch.from_numpy(x_in),
            torch.from_numpy(c_sq),
            torch.from_numpy(c_mm),
            torch.from_numpy(t_mm),
            torch.from_numpy(m_patch.astype(np.float32)),
        )
