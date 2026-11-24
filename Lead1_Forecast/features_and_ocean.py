"""Strictly train-fitted large-domain atmospheric, oceanic, tendency, and seasonal features."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.decomposition import PCA


def _box_mean(field: np.ndarray, lats: np.ndarray, lons: np.ndarray,
              lat_min: float, lat_max: float, lon_min: float, lon_max: float) -> np.ndarray:
    """Cos(lat)-weighted spatial mean over a lat/lon box for field shape (T, H, W)."""
    lm = (lats >= lat_min) & (lats <= lat_max)
    xm = (lons >= lon_min) & (lons <= lon_max)
    sub = field[:, lm, :][:, :, xm]  # (T, h, w)
    w_lat = np.cos(np.deg2rad(lats[lm]))[:, None]
    w2d = np.broadcast_to(w_lat, sub.shape[1:])
    valid = np.isfinite(sub)
    w_full = np.where(valid, w2d[None, :, :], 0.0)
    num = np.sum(np.where(valid, sub, 0.0) * w_full, axis=(1, 2))
    den = np.maximum(np.sum(w_full, axis=(1, 2)), 1e-12)
    return (num / den).astype(np.float32)


def deseasonalize_field(field: np.ndarray, months: np.ndarray, train_mask: np.ndarray,
                        detrend: bool = False, standardize: bool = False,
                        min_std: float = 1e-3) -> np.ndarray:
    """Per-calendar-month anomaly (and optional linear detrending / standardization) fitted on train_mask."""
    out = field.astype(np.float64).copy()
    T = out.shape[0]
    t_idx = np.arange(T, dtype=np.float64)
    t_tr = t_idx[train_mask]
    t_mean = t_tr.mean()
    t_var = np.sum((t_tr - t_mean) ** 2)

    for m in range(1, 13):
        tr_m = train_mask & (months == m)
        all_m = months == m
        with np.errstate(invalid="ignore"):
            clim = np.nanmean(out[tr_m], axis=0, keepdims=True)
        out[all_m] = out[all_m] - clim

    if detrend:
        # Remove linear trend estimated strictly on train_mask per grid cell
        flat = out.reshape(T, -1)
        flat_tr = flat[train_mask]
        ok = np.isfinite(flat_tr)
        # Compute slope ignoring NaNs
        dt_c = (t_tr - t_mean)[:, None]
        num = np.sum(np.where(ok, flat_tr * dt_c, 0.0), axis=0)
        den = np.sum(np.where(ok, dt_c ** 2, 0.0), axis=0)
        slope = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
        out = (flat - (t_idx - t_mean)[:, None] * slope[None, :]).reshape(out.shape)

    if standardize:
        for m in range(1, 13):
            tr_m = train_mask & (months == m)
            all_m = months == m
            with np.errstate(invalid="ignore"):
                sd = np.nanstd(out[tr_m], axis=0, keepdims=True)
            sd = np.where(np.isfinite(sd), np.maximum(sd, min_std), 1.0)
            out[all_m] = out[all_m] / sd

    return out.astype(np.float32)


def build_atm_features(
    atm_l1: np.ndarray,
    atm_l0: np.ndarray,
    months: np.ndarray,
    train_mask: np.ndarray,
    detrend: bool = False,
) -> Dict[str, np.ndarray]:
    """Build wide-domain (90x150) standardized Lead-1 anomalies, dynamical tendencies, and derived fields.

    Channel order of atm_l1/atm_l0: (tp, h200, h500, slp, t2m, t850, u200, u850, v200, v850).
    """
    a1 = atm_l1.astype(np.float32).copy()
    a0 = atm_l0.astype(np.float32).copy()
    # Variance-stabilize model precipitation via sqrt before deseasonalizing
    a1[:, 0] = np.sqrt(np.maximum(a1[:, 0], 0.0))
    a0[:, 0] = np.sqrt(np.maximum(a0[:, 0], 0.0))

    # 10 Lead-1 standardized monthly anomalies
    anom_l1 = np.empty_like(a1)
    for c in range(a1.shape[1]):
        anom_l1[:, c] = deseasonalize_field(
            a1[:, c], months, train_mask, detrend=detrend, standardize=True, min_std=1e-2
        )
    anom_l1 = np.clip(anom_l1, -4.0, 4.0)

    # 10 Lead-0 standardized monthly anomalies (for dynamical persistence & tendency)
    anom_l0 = np.empty_like(a0)
    for c in range(a0.shape[1]):
        anom_l0[:, c] = deseasonalize_field(
            a0[:, c], months, train_mask, detrend=detrend, standardize=True, min_std=1e-2
        )
    anom_l0 = np.clip(anom_l0, -4.0, 4.0)

    # Key dynamical tendencies (L1 - L0): tp(0), h500(2), slp(3), t850(5), u850(7), v850(9)
    tend_idx = [0, 2, 3, 5, 7, 9]
    tend = np.clip((anom_l1[:, tend_idx] - anom_l0[:, tend_idx]) / np.sqrt(2.0), -4.0, 4.0)

    # Derived physical circulation fields on wide domain:
    # 1) Monsoon vertical wind shear: u850 - u200 (Webster-Yang style)
    shear_u = deseasonalize_field(
        atm_l1[:, 7] - atm_l1[:, 6], months, train_mask, detrend=detrend, standardize=True, min_std=0.2
    )
    # 2) Low-level horizontal wind convergence: -(du850/dx + dv850/dy) (lat descending!)
    du_dx = np.gradient(atm_l1[:, 7], axis=2)
    dv_dy = -np.gradient(atm_l1[:, 9], axis=1)  # minus because lat is descending 69.5..-19.5
    conv850 = deseasonalize_field(
        -(du_dx + dv_dy), months, train_mask, detrend=detrend, standardize=True, min_std=0.05
    )
    # 3) 850 hPa relative vorticity: dv850/dx - du850/dy
    dv_dx = np.gradient(atm_l1[:, 9], axis=2)
    du_dy = -np.gradient(atm_l1[:, 7], axis=1)
    vort850 = deseasonalize_field(
        dv_dx - du_dy, months, train_mask, detrend=detrend, standardize=True, min_std=0.05
    )
    # 4) 500-200 hPa thickness proxy (h200 - h500, tropospheric warmth)
    thick = deseasonalize_field(
        atm_l1[:, 1] - atm_l1[:, 2], months, train_mask, detrend=detrend, standardize=True, min_std=10.0
    )
    derived = np.clip(np.stack([shear_u, conv850, vort850, thick], axis=1), -4.0, 4.0).astype(np.float32)

    return {
        "anom_l1": anom_l1.astype(np.float32),      # (T, 10, 90, 150)
        "anom_l0": anom_l0.astype(np.float32),      # (T, 10, 90, 150)
        "tend_dyn": tend.astype(np.float32),        # (T, 6, 90, 150)
        "derived": derived,                         # (T, 4, 90, 150)
    }


def build_ocean_features(
    ersst_lags: np.ndarray,
    ersst_lats: np.ndarray,
    ersst_lons: np.ndarray,
    fcst_sst_l1: np.ndarray,
    fcst_sst_l0: np.ndarray,
    months: np.ndarray,
    train_mask: np.ndarray,
    detrend: bool = True,
) -> Dict[str, np.ndarray]:
    """Build causal regional ocean indices, tendencies (dSST), spatial SST maps, and EOF PCs.

    ersst_lags shape: (T, 6, 89, 180) ordered [M-7, M-6, M-5, M-4, M-3, M-2].
    fcst_sst_l1/l0 shape: (T, 90, 180) with lats [89..-89 step -2], lons [1..359 step 2].
    """
    T = ersst_lags.shape[0]
    # Deseasonalize each ERSST lag strictly on train_mask (optional linear detrend)
    ssta_lags = np.empty_like(ersst_lags, dtype=np.float32)
    for k in range(6):
        ssta_lags[:, k] = deseasonalize_field(
            ersst_lags[:, k], months, train_mask, detrend=detrend, standardize=False
        )

    # Forecasted SST coordinates (2 deg from 180x360 mean)
    fl1_lats = np.arange(89.0, -90.0, -2.0, dtype=np.float32)
    fl1_lons = np.arange(1.0, 360.0, 2.0, dtype=np.float32)
    fssta_l1 = deseasonalize_field(fcst_sst_l1, months, train_mask, detrend=detrend, standardize=False)
    fssta_l0 = deseasonalize_field(fcst_sst_l0, months, train_mask, detrend=detrend, standardize=False)

    # Key ERSST time slices: M-2 (idx 5), M-3 (idx 4), M-5 (idx 2), M-7 (idx 0)
    s_m2 = ssta_lags[:, 5]
    s_m3 = ssta_lags[:, 4]
    s_m5 = ssta_lags[:, 2]
    s_m7 = ssta_lags[:, 0]
    s_3m_mean = np.nanmean(ssta_lags[:, 3:6], axis=1)
    dsst_3m = s_m2 - s_m5     # 3-month tendency (M-2 minus M-5)
    dsst_5m = s_m2 - s_m7     # 5-month tendency (e.g. winter->spring / spring->summer!)
    dsst_1m = s_m2 - s_m3     # 1-month recent tendency

    # Named physical ocean boxes
    boxes = {
        "nino34": (-5, 5, 190, 240),
        "nino3": (-5, 5, 210, 270),
        "nino4": (-5, 5, 160, 210),
        "nino12": (-10, 0, 270, 280),
        "iobw": (-20, 20, 40, 100),
        "iod_w": (-10, 10, 50, 70),
        "iod_e": (-10, 0, 90, 110),
        "wnp_scs": (5, 25, 105, 145),
        "kuroshio": (25, 42, 125, 165),
        "np_central": (30, 50, 160, 210),
        "np_east": (20, 50, 220, 245),
        "tna": (5, 25, 300, 345),
        "nat_north": (40, 60, 310, 350),
    }

    idx_list = []
    idx_names = []

    def add_idx(name: str, vals: np.ndarray):
        m = float(np.mean(vals[train_mask]))
        s = float(np.std(vals[train_mask])) + 1e-6
        idx_list.append(((vals - m) / s).astype(np.float32))
        idx_names.append(name)

    # Compute raw basin series for ERSST state, tendencies, and SEAS5 L1 forecast
    obs_state = {k: _box_mean(s_m2, ersst_lats, ersst_lons, *b) for k, b in boxes.items()}
    obs_d3 = {k: _box_mean(dsst_3m, ersst_lats, ersst_lons, *b) for k, b in boxes.items()}
    obs_d5 = {k: _box_mean(dsst_5m, ersst_lats, ersst_lons, *b) for k, b in boxes.items()}
    fcst_state = {k: _box_mean(fssta_l1, fl1_lats, fl1_lons, *b) for k, b in boxes.items()}
    fcst_d1 = {k: _box_mean(fssta_l1 - fssta_l0, fl1_lats, fl1_lons, *b) for k, b in boxes.items()}

    # Derived canonical indices
    for prefix, d in (("obs", obs_state), ("d3", obs_d3), ("d5", obs_d5), ("fcst", fcst_state), ("fd1", fcst_d1)):
        d["dmi"] = d["iod_w"] - d["iod_e"]
        d["pdo_proxy"] = d["np_east"] - d["np_central"]
        d["emi"] = d["nino4"] - 0.5 * d["nino3"] - 0.5 * d["wnp_scs"]
        d["ip_grad"] = d["iobw"] - d["nino34"]  # Indo-Pacific thermal contrast!

    # Core physical index vector (concise, high-signal)
    core_keys = ("nino34", "nino4", "nino12", "emi", "iobw", "dmi", "wnp_scs", "kuroshio", "pdo_proxy", "tna", "ip_grad")
    for k in core_keys:
        add_idx(f"{k}_obs", obs_state[k])
        add_idx(f"{k}_d3m", obs_d3[k])
        add_idx(f"{k}_d5m", obs_d5[k])
        add_idx(f"{k}_fcstL1", fcst_state[k])
        add_idx(f"{k}_fcst_tend", fcst_state[k] - obs_state[k])

    ocean_indices = np.stack(idx_list, axis=1)  # (T, 55)

    # 2D Spatial Ocean Grid (Indo-Pacific: 30S-60N, 30E-290E) on ERSST 2-deg grid (46 x 131)
    # Downsampled 2x to 4-deg (23 x 65) for compact CNN/Ocean encoder without overfitting
    lat_ip = (ersst_lats >= -30.0) & (ersst_lats <= 60.0)
    lon_ip = (ersst_lons >= 30.0) & (ersst_lons <= 290.0)
    # Also align SEAS5 forecasted SST onto the same 30S-60N, 30E-290E region (flip lat to ascending)
    fl1_asc = fssta_l1[:, ::-1, :]
    fl0_asc = fssta_l0[:, ::-1, :]
    fl_lats_asc = fl1_lats[::-1]
    flat_ip = (fl_lats_asc >= -30.0) & (fl_lats_asc <= 60.0)
    flon_ip = (fl1_lons >= 30.0) & (fl1_lons <= 290.0)

    def _sub_clean(arr, lm, xm):
        s = arr[:, lm, :][:, :, xm]
        return np.where(np.isfinite(s), s, 0.0).astype(np.float32)

    # ERSST sub-domain (T, 46, 131) -> stride-2 downsample to (T, 23, 65)
    e_m2 = _sub_clean(s_m2, lat_ip, lon_ip)[:, ::2, ::2]
    e_3m = _sub_clean(s_3m_mean, lat_ip, lon_ip)[:, ::2, ::2]
    e_d3 = _sub_clean(dsst_3m, lat_ip, lon_ip)[:, ::2, ::2]
    e_d5 = _sub_clean(dsst_5m, lat_ip, lon_ip)[:, ::2, ::2]
    # SEAS5 forecasted SST sub-domain (T, 45, 130) -> stride-2 -> pad/slice to (23, 65)
    f_l1 = _sub_clean(fl1_asc, flat_ip, flon_ip)[:, ::2, ::2]
    f_dt = _sub_clean(fl1_asc - fl0_asc, flat_ip, flon_ip)[:, ::2, ::2]
    H_o = min(e_m2.shape[1], f_l1.shape[1])
    W_o = min(e_m2.shape[2], f_l1.shape[2])
    ocean_maps = np.stack([
        e_m2[:, :H_o, :W_o],
        e_3m[:, :H_o, :W_o],
        e_d3[:, :H_o, :W_o],
        e_d5[:, :H_o, :W_o],
        f_l1[:, :H_o, :W_o],
        f_dt[:, :H_o, :W_o],
    ], axis=1)
    # Standardize each ocean map channel using train SD
    for c in range(ocean_maps.shape[1]):
        sd = float(np.std(ocean_maps[train_mask, c])) + 1e-6
        ocean_maps[:, c] = np.clip(ocean_maps[:, c] / sd, -4.0, 4.0)

    # Basin EOF PCs (train-fitted) on Indo-Pacific state + tendency + SEAS5 forecast SST
    # (1) Indo-Pacific ERSST state (8 PCs)
    X_state = ocean_maps[:, 0].reshape(T, -1)
    pca_st = PCA(n_components=8, svd_solver="full").fit(X_state[train_mask])
    pcs_st = pca_st.transform(X_state)
    pcs_st = (pcs_st - pcs_st[train_mask].mean(0)) / (pcs_st[train_mask].std(0) + 1e-6)

    # (2) Indo-Pacific ERSST 5m tendency (6 PCs)
    X_tend = ocean_maps[:, 3].reshape(T, -1)
    pca_td = PCA(n_components=6, svd_solver="full").fit(X_tend[train_mask])
    pcs_td = pca_td.transform(X_tend)
    pcs_td = (pcs_td - pcs_td[train_mask].mean(0)) / (pcs_td[train_mask].std(0) + 1e-6)

    # (3) SEAS5 Forecasted SST L1 (8 PCs)
    X_fcst = ocean_maps[:, 4].reshape(T, -1)
    pca_fc = PCA(n_components=8, svd_solver="full").fit(X_fcst[train_mask])
    pcs_fc = pca_fc.transform(X_fcst)
    pcs_fc = (pcs_fc - pcs_fc[train_mask].mean(0)) / (pcs_fc[train_mask].std(0) + 1e-6)

    ocean_pcs = np.concatenate([pcs_st, pcs_td, pcs_fc], axis=1).astype(np.float32)  # (T, 22)

    return {
        "ocean_indices": ocean_indices.astype(np.float32),
        "ocean_index_names": idx_names,
        "ocean_maps": ocean_maps.astype(np.float32),   # (T, 6, 23, 65)
        "ocean_pcs": ocean_pcs,                        # (T, 22)
    }


def build_season_features(months: np.ndarray) -> np.ndarray:
    """Cyclic month harmonics: [sin(2pi m/12), cos(2pi m/12), sin(4pi m/12), cos(4pi m/12)]."""
    ang = 2.0 * np.pi * (months.astype(np.float32) - 1.0) / 12.0
    return np.stack([np.sin(ang), np.cos(ang), np.sin(2.0 * ang), np.cos(2.0 * ang)], axis=1).astype(np.float32)
