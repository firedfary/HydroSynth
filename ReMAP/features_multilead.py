"""Strictly causal, per-lead and per-fold feature engineering for multi-lead ReMAP."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA

from ReMAP.data_builder import CHINA_LAT_IDX, CHINA_LON_IDX, EXCLUDED_EC_INITS
from ReMAP.targets_and_metrics import PrecipitationTransforms

# 8 clean wide-domain atmospheric channels: tp(0), h200(1), h500(2), slp(3), t850(5), u200(6), u850(7), v850(9)
CLEAN_WIDE_IDS = [0, 1, 2, 3, 5, 6, 7, 9]
CANONICAL_OCEAN_10 = [
    "ip_grad_fcstL", "nino34_fcstL", "nino34_d5m", "nino12_fcstL",
    "iobw_fcstL", "wnp_scs_fcst_tend", "dmi_d5m", "pdo_proxy_obs",
    "kuroshio_obs", "emi_fcst_tend",
]


def _box_mean(field: np.ndarray, lats: np.ndarray, lons: np.ndarray,
              lat_min: float, lat_max: float, lon_min: float, lon_max: float) -> np.ndarray:
    lm = (lats >= lat_min) & (lats <= lat_max)
    xm = (lons >= lon_min) & (lons <= lon_max)
    sub = field[:, lm, :][:, :, xm]
    w2d = np.broadcast_to(np.cos(np.deg2rad(lats[lm]))[:, None], sub.shape[1:])
    valid = np.isfinite(sub)
    w_full = np.where(valid, w2d[None, :, :], 0.0)
    num = np.sum(np.where(valid, sub, 0.0) * w_full, axis=(1, 2))
    den = np.maximum(np.sum(w_full, axis=(1, 2)), 1e-12)
    return (num / den).astype(np.float32)


def deseasonalize_field(
    field: np.ndarray,
    months: np.ndarray,
    train_mask: np.ndarray,
    detrend: bool = False,
    standardize: bool = False,
    min_std: float = 1e-3,
) -> np.ndarray:
    """In-fold monthly deseasonalization (and optional linear detrending/standardization)."""
    out = field.astype(np.float32).copy()
    T = out.shape[0]
    t_idx = np.arange(T, dtype=np.float32)
    t_tr = t_idx[train_mask]
    t_mean = t_tr.mean()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for m in range(1, 13):
            tr_m = train_mask & (months == m)
            all_m = months == m
            clim = np.nanmean(out[tr_m], axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
            out[all_m] = out[all_m] - clim

        if detrend:
            flat = out.reshape(T, -1)
            flat_tr = flat[train_mask]
            ok = np.isfinite(flat_tr)
            dt_c = (t_tr - t_mean)[:, None]
            num = np.sum(np.where(ok, flat_tr * dt_c, 0.0), axis=0, dtype=np.float64)
            den = np.sum(np.where(ok, dt_c ** 2, 0.0), axis=0, dtype=np.float64)
            slope = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
            out = (flat - (t_idx - t_mean)[:, None] * slope[None, :]).reshape(out.shape)

        if standardize:
            for m in range(1, 13):
                tr_m = train_mask & (months == m)
                all_m = months == m
                sd = np.nanstd(out[tr_m], axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
                sd = np.where(np.isfinite(sd), np.maximum(sd, min_std), 1.0)
                out[all_m] = out[all_m] / sd

    return out


def build_season_features(months: np.ndarray) -> np.ndarray:
    ang = 2.0 * np.pi * (months.astype(np.float32) - 1.0) / 12.0
    return np.stack([np.sin(ang), np.cos(ang), np.sin(2.0 * ang), np.cos(2.0 * ang)], axis=1).astype(np.float32)


def _std_atm_tensor(raw_arr: np.ndarray, months: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    a = raw_arr.astype(np.float32).copy()
    a[:, 0] = np.sqrt(np.maximum(a[:, 0], 0.0))
    out = np.empty_like(a)
    for c in range(a.shape[1]):
        out[:, c] = deseasonalize_field(a[:, c], months, train_mask, detrend=False, standardize=True, min_std=1e-2)
    return np.clip(out, -4.0, 4.0).astype(np.float32)


def build_ocean_features_causal(
    ersst_lags: np.ndarray,
    ersst_lats: np.ndarray,
    ersst_lons: np.ndarray,
    fcst_sst_cur: np.ndarray,
    fcst_sst_prev: np.ndarray,
    months: np.ndarray,
    train_mask: np.ndarray,
) -> np.ndarray:
    """Build CANONICAL_OCEAN_10 (T, 10) strictly fitted on train_mask."""
    ssta_lags = np.empty_like(ersst_lags, dtype=np.float32)
    for k in range(ersst_lags.shape[1]):
        ssta_lags[:, k] = deseasonalize_field(ersst_lags[:, k], months, train_mask, detrend=True, standardize=False)

    fl_lats = np.arange(89.0, -90.0, -2.0, dtype=np.float32)
    fl_lons = np.arange(1.0, 360.0, 2.0, dtype=np.float32)
    fssta_cur = deseasonalize_field(fcst_sst_cur, months, train_mask, detrend=True, standardize=False)

    s_latest = ssta_lags[:, 5]
    s_early = ssta_lags[:, 0]
    dsst_5m = s_latest - s_early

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
    }

    obs_state = {k: _box_mean(s_latest, ersst_lats, ersst_lons, *b) for k, b in boxes.items()}
    obs_d5 = {k: _box_mean(dsst_5m, ersst_lats, ersst_lons, *b) for k, b in boxes.items()}
    fcst_state = {k: _box_mean(fssta_cur, fl_lats, fl_lons, *b) for k, b in boxes.items()}

    for d in (obs_state, obs_d5, fcst_state):
        d["dmi"] = d["iod_w"] - d["iod_e"]
        d["pdo_proxy"] = d["np_east"] - d["np_central"]
        d["emi"] = d["nino4"] - 0.5 * d["nino3"] - 0.5 * d["wnp_scs"]
        d["ip_grad"] = d["iobw"] - d["nino34"]

    raw_map = {
        "ip_grad_fcstL": fcst_state["ip_grad"],
        "nino34_fcstL": fcst_state["nino34"],
        "nino34_d5m": obs_d5["nino34"],
        "nino12_fcstL": fcst_state["nino12"],
        "iobw_fcstL": fcst_state["iobw"],
        "wnp_scs_fcst_tend": fcst_state["wnp_scs"] - obs_state["wnp_scs"],
        "dmi_d5m": obs_d5["dmi"],
        "pdo_proxy_obs": obs_state["pdo_proxy"],
        "kuroshio_obs": obs_state["kuroshio"],
        "emi_fcst_tend": fcst_state["emi"] - obs_state["emi"],
    }

    cols = []
    for k in CANONICAL_OCEAN_10:
        v = raw_map[k]
        m = float(np.mean(v[train_mask]))
        s = float(np.std(v[train_mask])) + 1e-6
        cols.append(((v - m) / s).astype(np.float32))
    return np.stack(cols, axis=1)


def load_lead_aligned_raw(cache_dir: Path, lead: int) -> Dict[str, object]:
    """Load strictly aligned causal raw arrays for a given lead L in 0..5."""
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    obs_dates = pd.DatetimeIndex(manifest["obs_dates"])
    ec_inits = pd.DatetimeIndex(manifest["ec_init_dates"])
    ncep_inits = pd.DatetimeIndex(manifest["ncep_init_dates"])
    jma_inits = pd.DatetimeIndex(manifest["jma_init_dates"])
    ersst_dates = pd.DatetimeIndex(manifest["ersst_dates"])

    obs_idx = {d: i for i, d in enumerate(obs_dates)}
    ec_idx = {d: i for i, d in enumerate(ec_inits)}
    ncep_idx = {d: i for i, d in enumerate(ncep_inits)}
    jma_idx = {d: i for i, d in enumerate(jma_inits)}
    er_idx = {d: i for i, d in enumerate(ersst_dates)}

    # Keep target months whose init(M - L) is valid in SEAS5
    valid_targets = []
    for dt in obs_dates:
        init_dt = dt - pd.DateOffset(months=lead)
        if init_dt in ec_idx and init_dt.strftime("%Y%m") not in EXCLUDED_EC_INITS:
            valid_targets.append(dt)
    dates = pd.DatetimeIndex(valid_targets)
    T = len(dates)

    obs_mm_full = np.load(cache_dir / "obs_mm.npy")
    valid_mask = np.load(cache_dir / "valid_mask.npy")
    china_lats = np.load(cache_dir / "china_lats.npy")
    china_lons = np.load(cache_dir / "china_lons.npy")
    ersst_lats = np.load(cache_dir / "ersst_lats.npy")
    ersst_lons = np.load(cache_dir / "ersst_lons.npy")
    ersst_all = np.load(cache_dir / "ersst_monthly.npy")

    ec_atm_mm = np.load(cache_dir / "ec_atm_by_init.npy", mmap_mode="r")
    ec_sst_mm = np.load(cache_dir / "ec_sst_by_init.npy", mmap_mode="r")
    ncep_tp_raw = np.load(cache_dir / "ncep_tp_by_init.npy")
    jma_tp_raw = np.load(cache_dir / "jma_tp_by_init.npy")

    # Select causal adjacent leads from the SAME init(M-L) run
    if lead == 0:
        lp_specs = [(0, 0.70), (1, 0.30)]
    elif lead < 5:
        lp_specs = [(lead - 1, 0.20), (lead, 0.55), (lead + 1, 0.25)]
    else:
        lp_specs = [(4, 0.30), (5, 0.70)]

    obs_mm = np.empty((T, 120, 140), dtype=np.float32)
    ec_atm_l = np.empty((T, 10, 90, 150), dtype=np.float32)
    ec_atm_nbrs = {ll: np.empty((T, 10, 90, 150), dtype=np.float32) for ll, _ in lp_specs if ll != lead}
    ec_sst_l = np.empty((T, 90, 180), dtype=np.float32)
    ec_sst_prev = np.empty((T, 90, 180), dtype=np.float32)
    ec_tp_china = np.empty((T, 120, 140), dtype=np.float32)
    ersst_lags = np.empty((T, 6, 89, 180), dtype=np.float32)

    ncep_tp_china = np.full((T, 120, 140), np.nan, dtype=np.float32)
    jma_tp_china = np.full((T, 120, 140), np.nan, dtype=np.float32)
    ncep_valid = np.zeros(T, dtype=bool)
    jma_valid = np.zeros(T, dtype=bool)

    lag_end = max(lead + 1, 2)  # Issue at start of (M-L): ERSST stops at min(M-L-1, M-2)

    for i, dt in enumerate(dates):
        obs_mm[i] = obs_mm_full[obs_idx[dt]]
        init_dt = dt - pd.DateOffset(months=lead)
        ei = ec_idx[init_dt]
        ec_atm_l[i] = ec_atm_mm[ei, lead]
        for ll in ec_atm_nbrs:
            ec_atm_nbrs[ll][i] = ec_atm_mm[ei, ll]
        ec_sst_l[i] = ec_sst_mm[ei, lead]
        ec_sst_prev[i] = ec_sst_mm[ei, max(lead - 1, 0)]

        china_tp = torch.from_numpy(ec_atm_l[i, 0, CHINA_LAT_IDX, CHINA_LON_IDX])[None, None]
        ec_tp_china[i] = np.maximum(
            F.interpolate(china_tp, size=(120, 140), mode="bilinear", align_corners=False)[0, 0].numpy(), 0.0
        )

        for k, off in enumerate(range(lag_end + 5, lag_end - 1, -1)):
            ersst_lags[i, k] = ersst_all[er_idx[dt - pd.DateOffset(months=off)]]

        if init_dt in ncep_idx:
            nt = torch.from_numpy(ncep_tp_raw[ncep_idx[init_dt], lead])[None, None]
            ncep_tp_china[i] = np.maximum(
                F.interpolate(nt, size=(120, 140), mode="bilinear", align_corners=False)[0, 0].numpy(), 0.0
            )
            ncep_valid[i] = True
        if init_dt in jma_idx:
            jt = torch.from_numpy(jma_tp_raw[jma_idx[init_dt], lead])[None, None]
            jma_tp_china[i] = np.maximum(
                F.interpolate(jt, size=(120, 140), mode="bilinear", align_corners=False)[0, 0].numpy(), 0.0
            )
            jma_valid[i] = True

    return {
        "lead": lead,
        "dates": dates,
        "months": np.asarray(dates.month),
        "obs_mm": obs_mm,
        "obs_mm_full": obs_mm_full,
        "obs_full_dates": obs_dates,
        "valid_mask": valid_mask,
        "china_lats": china_lats,
        "china_lons": china_lons,
        "ec_tp_china": ec_tp_china,
        "ec_atm_l": ec_atm_l,
        "ec_atm_nbrs": ec_atm_nbrs,
        "lp_specs": lp_specs,
        "ec_sst_l": ec_sst_l,
        "ec_sst_prev": ec_sst_prev,
        "ersst_lags": ersst_lags,
        "ersst_lats": ersst_lats,
        "ersst_lons": ersst_lons,
        "ncep_tp_china": ncep_tp_china,
        "ncep_valid": ncep_valid,
        "jma_tp_china": jma_tp_china,
        "jma_valid": jma_valid,
    }


def build_fold_tensors(raw: dict, tr_m: np.ndarray) -> dict:
    """Build strictly in-fold predictors and targets for one expanding OOS fold."""
    dates = raw["dates"]
    months = raw["months"]
    valid_mask = raw["valid_mask"]
    obs_mm = raw["obs_mm"]
    ec_tp_mm = raw["ec_tp_china"]
    T = len(dates)

    obs_v = obs_mm[:, valid_mask]
    ec_v = ec_tp_mm[:, valid_mask]

    tf_o = PrecipitationTransforms(obs_mm, months, valid_mask, tr_m)
    tf_s = PrecipitationTransforms(ec_tp_mm, months, valid_mask, tr_m)

    y_sqstd = tf_o.to_sqrt_std(obs_v, months).astype(np.float32)
    y_sqanom = tf_o.to_sqrt_anom(obs_v, months).astype(np.float32)
    s_sqstd = tf_s.to_sqrt_std(ec_v, months).astype(np.float32)

    # Auxiliary models in-fold sqrt_std transforms
    ncep_sqstd = np.full_like(s_sqstd, np.nan)
    nv = raw["ncep_valid"]
    if (tr_m & nv).sum() >= 36:
        tf_n = PrecipitationTransforms(np.nan_to_num(raw["ncep_tp_china"], nan=0.0), months, valid_mask, tr_m & nv)
        ncep_sqstd[nv] = tf_n.to_sqrt_std(raw["ncep_tp_china"][nv][:, valid_mask], months[nv]).astype(np.float32)

    jma_sqstd = np.full_like(s_sqstd, np.nan)
    jv = raw["jma_valid"]
    if (tr_m & jv).sum() >= 36:
        tf_j = PrecipitationTransforms(np.nan_to_num(raw["jma_tp_china"], nan=0.0), months, valid_mask, tr_m & jv)
        jma_sqstd[jv] = tf_j.to_sqrt_std(raw["jma_tp_china"][jv][:, valid_mask], months[jv]).astype(np.float32)

    # Atmospheric standardized anomalies & causal multi-lead low-pass filter
    anom_l = _std_atm_tensor(raw["ec_atm_l"], months, tr_m)
    anom_lp = np.zeros_like(anom_l)
    for ll, weight in raw["lp_specs"]:
        arr_ll = anom_l if ll == raw["lead"] else _std_atm_tensor(raw["ec_atm_nbrs"][ll], months, tr_m)
        anom_lp += float(weight) * arr_ll

    xw_l_4 = F.avg_pool2d(torch.from_numpy(anom_l[:, CLEAN_WIDE_IDS]), kernel_size=4, stride=4).numpy()
    xw_lp_4 = F.avg_pool2d(torch.from_numpy(anom_lp[:, CLEAN_WIDE_IDS]), kernel_size=4, stride=4).numpy()
    xw_4deg = np.concatenate([xw_l_4, xw_lp_4], axis=1).astype(np.float32)
    del xw_l_4, xw_lp_4

    # Local 120x140 shift-aware China tensor (17 channels)
    wm = valid_mask.astype(np.float64)
    den3 = np.maximum(gaussian_filter(wm, sigma=3.0), 1e-6)
    den7 = np.maximum(gaussian_filter(wm, sigma=7.0), 1e-6)

    tp_g = np.zeros((T, 120, 140), dtype=np.float64)
    tp_g[:, valid_mask] = s_sqstd
    lp_tp_120 = F.interpolate(
        torch.from_numpy(anom_lp[:, 0:1, CHINA_LAT_IDX, CHINA_LON_IDX]),
        size=(120, 140), mode="bilinear", align_corners=False,
    ).numpy()[:, 0]
    lp_tp_g = np.where(valid_mask[None], lp_tp_120, 0.0).astype(np.float64)

    tp_sm3, tp_sm7, tp_dy, tp_dx, lp_sm3 = [np.empty_like(tp_g) for _ in range(5)]
    for t in range(T):
        s3 = gaussian_filter(tp_g[t], sigma=3.0) / den3
        s7 = gaussian_filter(tp_g[t], sigma=7.0) / den7
        tp_sm3[t], tp_sm7[t] = s3, s7
        tp_dy[t], tp_dx[t] = np.gradient(s3)
        lp_sm3[t] = gaussian_filter(lp_tp_g[t], sigma=3.0) / den3

    circ_ids = [2, 3, 6, 7, 9]
    ch_l = F.interpolate(torch.from_numpy(anom_l[:, circ_ids, CHINA_LAT_IDX, CHINA_LON_IDX]), size=(120, 140), mode="bilinear", align_corners=False).numpy()
    ch_lp = F.interpolate(torch.from_numpy(anom_lp[:, circ_ids, CHINA_LAT_IDX, CHINA_LON_IDX]), size=(120, 140), mode="bilinear", align_corners=False).numpy()
    for ci in range(len(circ_ids)):
        for t in range(T):
            ch_l[t, ci] = gaussian_filter(ch_l[t, ci], sigma=3.5)
            ch_lp[t, ci] = gaussian_filter(ch_lp[t, ci], sigma=3.5)

    x_local_120 = np.concatenate([
        np.stack([tp_g, lp_tp_g, tp_sm3, tp_sm7, tp_dy, tp_dx, lp_sm3], axis=1),
        ch_l, ch_lp,
    ], axis=1).astype(np.float32)

    # Wide circulation orthogonal EOFs (30 dims: 5 vars x 6 PCs)
    wide_pcs = []
    for vc in (0, 2, 3, 7, 9):
        Xw = anom_lp[:, vc, ::2, ::2].reshape(T, -1).astype(np.float64)
        Xw = Xw - Xw[tr_m].mean(0, keepdims=True)
        pw = PCA(n_components=6, svd_solver="randomized", random_state=42).fit(Xw[tr_m])
        zw = pw.transform(Xw)
        wide_pcs.append(zw / (zw[tr_m].std(0, keepdims=True) + 1e-6))
    X_wide_lp = np.concatenate(wide_pcs, axis=1).astype(np.float32)

    ocean_idx = build_ocean_features_causal(
        raw["ersst_lags"], raw["ersst_lats"], raw["ersst_lons"],
        raw["ec_sst_l"], raw["ec_sst_prev"], months, tr_m,
    )
    del anom_l, anom_lp
    season = build_season_features(months)

    y_sqstd_grid = np.zeros((T, 1, 120, 140), dtype=np.float32)
    y_sqstd_grid[:, 0, valid_mask] = y_sqstd

    return {
        "tf_o": tf_o, "tf_s": tf_s,
        "y_sqstd": y_sqstd, "y_sqanom": y_sqanom,
        "s_sqstd": s_sqstd, "ncep_sqstd": ncep_sqstd, "jma_sqstd": jma_sqstd,
        "y_sqstd_grid": y_sqstd_grid,
        "xw_4deg": xw_4deg, "X_wide_lp": X_wide_lp,
        "x_local_120": x_local_120, "ocean_idx": ocean_idx, "season": season,
    }
