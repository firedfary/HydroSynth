"""Round 4a: Test strictly-causal SEAS5 time=2 low-pass circulation filter (from same init(M-1) file),
explicit Warm/Cold seasonal specialization, and target transforms (sqrt_std, sqrt_anom, spi, abs_anom)
on the 3-fold 107-month OOS hindcast (2014-2022), keeping 2023-2024.09 strictly blind!
"""

from __future__ import annotations

import calendar
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xarray as xr
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.paths import SubprojectPaths
from metrics_and_targets import (
    PrecipitationTransforms,
    compute_area_weights,
    gridwise_tcc,
    weighted_spatial_acc_series,
)
from features_and_ocean import build_atm_features, build_ocean_features, deseasonalize_field
from lead1_models import CHINA_X0, CHINA_X1, CHINA_Y0, CHINA_Y1
from build_lead1_dataset import ATM_VARS, WIDE_LAT_SLICE, WIDE_LON_SLICE


def ensure_atm_l2_cache(raw_dir: Path, dates: pd.DatetimeIndex) -> np.ndarray:
    """Load or cache strictly causal SEAS5 time=2 (M+1 forecast from the SAME init(M-1) run!)."""
    out_path = raw_dir / "atm_l2.npy"
    if out_path.exists():
        return np.load(out_path)
    seas_dir = Path(os.environ["MODESV21_DATA_PATH"])
    arr = np.empty((len(dates), len(ATM_VARS), 90, 150), dtype=np.float32)
    t0 = time.time()
    for i, dt in enumerate(dates):
        init_dt = dt - pd.DateOffset(months=1)
        m2_dt = dt + pd.DateOffset(months=1)
        fpath = seas_dir / f"MODESv21_ecmwf_seas51_{init_dt:%Y%m}_monthly_em.nc"
        with xr.open_dataset(fpath) as ds:
            a2 = ds[list(ATM_VARS)].sel(latitude=WIDE_LAT_SLICE, longitude=WIDE_LON_SLICE).isel(time=2).to_array().values.astype(np.float32)
            days2 = calendar.monthrange(m2_dt.year, m2_dt.month)[1]
            a2[0] = np.maximum(a2[0] * (days2 * 86400.0 * 1000.0), 0.0)
            arr[i] = a2
    np.save(out_path, arr)
    print(f"Cached strictly causal atm_l2 {arr.shape} in {time.time() - t0:.1f}s", flush=True)
    return arr


def smooth_map_v(vec: np.ndarray, valid_mask: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return vec
    wm = valid_mask.astype(np.float64)
    den = np.maximum(gaussian_filter(wm, sigma=sigma), 1e-6)
    g = np.zeros((120, 140), dtype=np.float64)
    g[valid_mask] = vec
    return (gaussian_filter(g, sigma=sigma) / den)[valid_mask]


def fit_locmos_regime(feat_tr, y_tr, feat_ev, valid_mask, reg_alpha=5.0, sm_sig=3.0):
    """Spatially-smoothed location-specific Ridge MOS on a given sample subset."""
    N_tr, C, N_v = feat_tr.shape
    XtX = np.einsum("tcn,tdn->ncd", feat_tr, feat_tr) + (reg_alpha * N_tr) * np.eye(C)[None, :, :]
    XtY = np.einsum("tcn,tn->nc", feat_tr, y_tr)
    B = np.linalg.solve(XtX, XtY[:, :, None])[:, :, 0]  # (N_v, C)
    if sm_sig > 0:
        for c in range(C):
            B[:, c] = smooth_map_v(B[:, c], valid_mask, sm_sig)
    return np.einsum("tcn,nc->tn", feat_ev, B)


def fit_global_tele_regime(X_tr, y_tr, X_ev, valid_mask, reg_alpha=15.0, sm_sig=3.0):
    """Spatially-smoothed global-to-China teleconnection Ridge on a given sample subset."""
    N_tr, D = X_tr.shape
    x_mu = X_tr.mean(0, keepdims=True)
    y_mu = y_tr.mean(0, keepdims=True)
    Xc = X_tr - x_mu
    Yc = y_tr - y_mu
    B = np.linalg.solve(Xc.T @ Xc + (reg_alpha * N_tr) * np.eye(D), Xc.T @ Yc)  # (D, N_v)
    if sm_sig > 0:
        for d in range(D):
            B[d] = smooth_map_v(B[d], valid_mask, sm_sig)
    return (X_ev - x_mu) @ B + y_mu


def eval_oof_suite(name: str, pmm: np.ndarray, pz: np.ndarray, obs_mm: np.ndarray, obs_z: np.ndarray,
                   m_cat: np.ndarray, tf_ref: PrecipitationTransforms, tf_s_ref: PrecipitationTransforms,
                   w: np.ndarray, is_raw_seas5: bool = False):
    clim_mm = tf_ref.clim_mm[m_cat - 1]
    mse_clim_mm = float(np.mean(np.sum(w[None, :] * (clim_mm - obs_mm) ** 2, axis=1)))
    mse_clim_z = float(np.mean(np.sum(w[None, :] * (obs_z) ** 2, axis=1)))

    d_acc = float(np.mean(weighted_spatial_acc_series(pz, obs_z, w)))
    _, d_tcc, d_sig = gridwise_tcc(pz, obs_z, w)
    mse_z = float(np.mean(np.sum(w[None, :] * (pz - obs_z) ** 2, axis=1)))
    d_msess = 1.0 - mse_z / mse_clim_z

    mse_m = float(np.mean(np.sum(w[None, :] * (pmm - obs_mm) ** 2, axis=1)))
    rmse_m = float(np.sqrt(mse_m))
    mae_m = float(np.mean(np.sum(w[None, :] * np.abs(pmm - obs_mm), axis=1)))
    msess_m = 1.0 - mse_m / mse_clim_mm

    o_abs = tf_ref.to_abs_anom(obs_mm, m_cat)
    p_abs = tf_s_ref.to_abs_anom(pmm, m_cat) if is_raw_seas5 else tf_ref.to_abs_anom(pmm, m_cat)
    acc_abs = float(np.mean(weighted_spatial_acc_series(p_abs, o_abs, w)))
    _, tcc_abs, _ = gridwise_tcc(p_abs, o_abs, w)

    wm = np.isin(m_cat, [5, 6, 7, 8, 9])
    cm = np.isin(m_cat, [11, 12, 1, 2, 3])
    jja = np.isin(m_cat, [6, 7, 8])
    acc_w = float(np.mean(weighted_spatial_acc_series(pz[wm], obs_z[wm], w)))
    acc_jja = float(np.mean(weighted_spatial_acc_series(pz[jja], obs_z[jja], w)))
    acc_c = float(np.mean(weighted_spatial_acc_series(pz[cm], obs_z[cm], w)))

    sc = float(np.mean(np.sum(w[None, :] * ((pz * obs_z) > 0), axis=1)) * 100.0)
    p_sd = np.std(pz, axis=0, keepdims=True) + 1e-8
    o_sd = np.std(obs_z, axis=0, keepdims=True) + 1e-8
    pc = np.where(pz < -0.4307 * p_sd, 0, np.where(pz > 0.4307 * p_sd, 2, 1))
    oc = np.where(obs_z < -0.4307 * o_sd, 0, np.where(obs_z > 0.4307 * o_sd, 2, 1))
    w2 = np.broadcast_to(w[None, :], pc.shape)
    hits = np.sum(w2 * (pc == oc))
    tot = np.sum(w2)
    exp_h = sum(np.sum(w2 * (pc == c)) * np.sum(w2 * (oc == c)) / tot for c in (0, 1, 2))
    hss3c = float((hits - exp_h) / max(tot - exp_h, 1e-12))

    # Equal-amplitude CSI on direct z
    from metrics_and_targets import equal_amplitude_csi
    _, csi_eq = equal_amplitude_csi(pz, obs_z, w, pct=90.0)

    print(
        f"  {name:34s} | ACC_abs={acc_abs:.4f} TCC_abs={tcc_abs:.4f} RMSE={rmse_m:.2f} MAE={mae_m:.2f} MSESS={msess_m:+.4f} | "
        f"dACC={d_acc:.4f} dTCC={d_tcc:.4f} dMSESS={d_msess:+.4f} | MJJAS={acc_w:.4f} JJA={acc_jja:.4f} NDJFM={acc_c:.4f} | "
        f"SC={sc:.1f}% HSS3c={hss3c:.4f} CSI={csi_eq:.4f}",
        flush=True,
    )


def main():
    t0 = time.time()
    paths = SubprojectPaths(__file__).ensure_dirs()
    raw_dir = paths.cache_dir / "lead1_raw_v1"

    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    dates = pd.DatetimeIndex(manifest["dates"])
    months = np.asarray(dates.month)
    obs_mm = np.load(raw_dir / "obs_mm.npy")
    seas5_mm = np.load(raw_dir / "seas5_tp_mm.npy")
    atm_l1 = np.load(raw_dir / "atm_l1.npy")
    atm_l0 = np.load(raw_dir / "atm_l0.npy")
    atm_l2 = ensure_atm_l2_cache(raw_dir, dates)
    fcst_sst_l1 = np.load(raw_dir / "fcst_sst_l1.npy")
    fcst_sst_l0 = np.load(raw_dir / "fcst_sst_l0.npy")
    ersst_lags = np.load(raw_dir / "ersst_lags.npy")
    ersst_lats = np.load(raw_dir / "ersst_lats.npy")
    ersst_lons = np.load(raw_dir / "ersst_lons.npy")
    valid_mask = np.load(raw_dir / "valid_mask.npy")
    china_lats = np.load(raw_dir / "china_lats.npy")

    w = compute_area_weights(china_lats, valid_mask)
    obs_v = obs_mm[:, valid_mask]
    seas5_v = seas5_mm[:, valid_mask]

    folds = [
        ("F1_2014_2016", "2013-12-01", "2014-01-01", "2016-12-01"),
        ("F2_2017_2019", "2016-12-01", "2017-01-01", "2019-12-01"),
        ("F3_2020_2022", "2019-12-01", "2020-01-01", "2022-12-01"),
    ]

    models = [
        "raw_seas5",
        "bc_seas5",
        "S1_ShiftTP_only_L1",
        "S2_ShiftTP_L0L1L2_filter",
        "S3_WarmCold_Expert_sqrt_std",
        "S4_WarmCold_Expert_L0L1L2_sqstd",
        "S5_WarmCold_Expert_L0L1L2_sqanom",
        "S6_WarmCold_Expert_L0L1L2_spi",
        "S7_WarmCold_Expert_L0L1L2_abs",
        "S8_MultiTarget_Blend_WarmCold",
    ]
    oof_mm = {k: [] for k in models}
    oof_z = {k: [] for k in models}
    oof_obs_mm, oof_obs_z, oof_m = [], [], []

    for fname, tr_end, ev_start, ev_end in folds:
        tr_m = np.asarray(dates <= tr_end)
        ev_m = np.asarray((dates >= ev_start) & (dates <= ev_end))

        tf_o = PrecipitationTransforms(obs_mm, months, valid_mask, tr_m)
        tf_s = PrecipitationTransforms(seas5_mm, months, valid_mask, tr_m)
        y_sqstd = tf_o.to_sqrt_std(obs_v, months)
        y_sqanom = tf_o.to_sqrt_anom(obs_v, months)
        y_spi = tf_o.to_spi(obs_v, months)
        y_abs = tf_o.to_abs_anom(obs_v, months)
        s_sqstd = tf_s.to_sqrt_std(seas5_v, months)

        # Build L1, L0, and L2 anomalies strictly on tr_m!
        atm_f = build_atm_features(atm_l1, atm_l0, months, tr_m, detrend=False)
        a2 = atm_l2.astype(np.float32).copy()
        a2[:, 0] = np.sqrt(np.maximum(a2[:, 0], 0.0))
        anom_l2 = np.empty_like(a2)
        for c in range(a2.shape[1]):
            anom_l2[:, c] = deseasonalize_field(a2[:, c], months, tr_m, detrend=False, standardize=True, min_std=1e-2)
        anom_l2 = np.clip(anom_l2, -4.0, 4.0)

        # Strictly causal temporal low-pass filtered dynamical forecast: 0.2*L0 + 0.55*L1 + 0.25*L2!
        anom_lp = 0.20 * atm_f["anom_l0"] + 0.55 * atm_f["anom_l1"] + 0.25 * anom_l2

        ocean_f = build_ocean_features(ersst_lags, ersst_lats, ersst_lons, fcst_sst_l1, fcst_sst_l0, months, tr_m, detrend=True)

        # Build spatial shift & multi-scale features for L1 tp and LP tp on 120x140 China grid
        def make_tp_shift_feats(tp_120_v: np.ndarray):
            grid = np.zeros((len(dates), 120, 140), dtype=np.float64)
            grid[:, valid_mask] = tp_120_v
            wm = valid_mask.astype(np.float64)
            den3 = np.maximum(gaussian_filter(wm, sigma=3.0), 1e-6)
            den7 = np.maximum(gaussian_filter(wm, sigma=7.0), 1e-6)
            sm3 = np.empty_like(grid)
            sm7 = np.empty_like(grid)
            dy = np.empty_like(grid)
            dx = np.empty_like(grid)
            for t in range(len(dates)):
                s3 = gaussian_filter(grid[t], sigma=3.0) / den3
                s7 = gaussian_filter(grid[t], sigma=7.0) / den7
                sm3[t], sm7[t] = s3, s7
                gy, gx = np.gradient(s3)
                dy[t], dx[t] = gy, gx
            return np.stack([tp_120_v, sm3[:, valid_mask], sm7[:, valid_mask], dy[:, valid_mask], dx[:, valid_mask]], axis=1)

        f_tp_l1 = make_tp_shift_feats(s_sqstd)
        # Upsample LP tp on China interior
        lp_tp_120 = F.interpolate(
            torch.from_numpy(anom_lp[:, 0:1, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]),
            size=(120, 140), mode="bilinear", align_corners=False,
        ).numpy()[:, 0, valid_mask]
        f_tp_lp = make_tp_shift_feats(lp_tp_120)
        f_tp_both = np.concatenate([f_tp_l1, f_tp_lp[:, :3]], axis=1)  # L1 shift + LP smooth tp

        # Local smoothed circulation (v850, slp, u850, h500, u200) for L1 and LP
        circ_ids = (2, 3, 6, 7, 9)
        ch_l1 = F.interpolate(torch.from_numpy(atm_f["anom_l1"][:, list(circ_ids), CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]), size=(120, 140), mode="bilinear", align_corners=False).numpy()
        ch_lp = F.interpolate(torch.from_numpy(anom_lp[:, list(circ_ids), CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]), size=(120, 140), mode="bilinear", align_corners=False).numpy()
        f_circ_l1 = np.empty((len(dates), len(circ_ids), int(valid_mask.sum())), dtype=np.float64)
        f_circ_lp = np.empty_like(f_circ_l1)
        for ci in range(len(circ_ids)):
            for t in range(len(dates)):
                f_circ_l1[t, ci] = gaussian_filter(ch_l1[t, ci], sigma=3.5)[valid_mask]
                f_circ_lp[t, ci] = gaussian_filter(ch_lp[t, ci], sigma=3.5)[valid_mask]

        # Wide-domain circulation EOFs (L1 vs LP) over 20S-70N, 30E-180E
        def build_wide_pcs(arr_4d):
            pcs = []
            for vc in (0, 2, 3, 7, 9):
                Xw = arr_4d[:, vc, ::2, ::2].reshape(len(dates), -1).astype(np.float64)
                Xw = Xw - Xw[tr_m].mean(0, keepdims=True)
                pw = PCA(n_components=6, svd_solver="randomized", random_state=42).fit(Xw[tr_m])
                zw = pw.transform(Xw)
                pcs.append(zw / (zw[tr_m].std(0, keepdims=True) + 1e-6))
            return np.concatenate(pcs, axis=1)

        X_wide_l1 = build_wide_pcs(atm_f["anom_l1"])
        X_wide_lp = build_wide_pcs(anom_lp)

        # Canonical physical Ocean + dSST vector (strictly physical, no Val cherry-picking!)
        onames = ocean_f["ocean_index_names"]
        pick_warm = ["ip_grad_fcstL1", "nino34_fcstL1", "nino34_d5m", "iobw_fcstL1", "wnp_scs_fcst_tend", "dmi_d5m"]
        pick_cold = ["nino34_fcstL1", "nino12_fcstL1", "pdo_proxy_obs", "ip_grad_fcstL1", "dmi_d5m", "kuroshio_obs"]
        X_oc_warm = ocean_f["ocean_indices"][:, [onames.index(p) for p in pick_warm]].astype(np.float64)
        X_oc_cold = ocean_f["ocean_indices"][:, [onames.index(p) for p in pick_cold]].astype(np.float64)

        # S1 & S2: Unified shift-TP only (L1 vs L0-L1-L2 filtered)
        s1 = fit_locmos_regime(f_tp_l1[tr_m], y_sqstd[tr_m], f_tp_l1[ev_m], valid_mask, reg_alpha=4.0, sm_sig=3.0)
        s2 = fit_locmos_regime(f_tp_both[tr_m], y_sqstd[tr_m], f_tp_both[ev_m], valid_mask, reg_alpha=6.0, sm_sig=3.0)

        # Helper for Warm (AMJJAS: 4..9) / Cold (ONDJFM: 10..3) specialized physical expert on any target Y!
        def run_warm_cold_expert(y_target: np.ndarray, use_lp: bool = True):
            pred_ev = np.zeros((int(ev_m.sum()), y_target.shape[1]), dtype=np.float64)
            m_tr = months[tr_m]
            m_ev = months[ev_m]
            f_tp_use = f_tp_both if use_lp else f_tp_l1
            f_circ_use = f_circ_lp if use_lp else f_circ_l1
            X_w_use = X_wide_lp if use_lp else X_wide_l1

            # Warm season (Apr-Sep: monsoon onset, Mei-yu, summer monsoon, autumn retreat)
            # Strong wide Indo-Pacific circulation + local circulation + Indo-Pacific SST/dSST!
            w_tr = tr_m & np.isin(months, [4, 5, 6, 7, 8, 9])
            w_ev_local = np.isin(m_ev, [4, 5, 6, 7, 8, 9])
            w_ev_global = ev_m & np.isin(months, [4, 5, 6, 7, 8, 9])
            if w_ev_local.any():
                f_w = np.concatenate([f_tp_use, f_circ_use], axis=1)
                p_loc_w = fit_locmos_regime(f_w[w_tr], y_target[w_tr], f_w[w_ev_global], valid_mask, reg_alpha=12.0, sm_sig=3.5)
                p_wide_w = fit_global_tele_regime(X_w_use[w_tr], y_target[w_tr], X_w_use[w_ev_global], valid_mask, reg_alpha=18.0, sm_sig=3.5)
                p_oc_w = fit_global_tele_regime(X_oc_warm[w_tr], y_target[w_tr], X_oc_warm[w_ev_global], valid_mask, reg_alpha=12.0, sm_sig=4.0)
                pred_ev[w_ev_local] = 0.45 * p_loc_w + 0.35 * p_wide_w + 0.20 * p_oc_w

            # Cold season (Oct-Mar: winter monsoon, frontal rain over South/Yangtze, ENSO/PDO strong!)
            # Keep strong spatial-shift TP anchor + compact cold-season ENSO/PDO teleconnections!
            c_tr = tr_m & np.isin(months, [10, 11, 12, 1, 2, 3])
            c_ev_local = np.isin(m_ev, [10, 11, 12, 1, 2, 3])
            c_ev_global = ev_m & np.isin(months, [10, 11, 12, 1, 2, 3])
            if c_ev_local.any():
                p_loc_c = fit_locmos_regime(f_tp_use[c_tr], y_target[c_tr], f_tp_use[c_ev_global], valid_mask, reg_alpha=6.0, sm_sig=3.5)
                # Also add clean v850/slp/u850 local circulation with strong reg
                f_c_circ = np.concatenate([f_tp_use, f_circ_use[:, [1, 3, 4]]], axis=1)
                p_circ_c = fit_locmos_regime(f_c_circ[c_tr], y_target[c_tr], f_c_circ[c_ev_global], valid_mask, reg_alpha=12.0, sm_sig=3.5)
                p_oc_c = fit_global_tele_regime(X_oc_cold[c_tr], y_target[c_tr], X_oc_cold[c_ev_global], valid_mask, reg_alpha=12.0, sm_sig=4.0)
                pred_ev[c_ev_local] = 0.45 * p_loc_c + 0.35 * p_circ_c + 0.20 * p_oc_c

            return pred_ev

        s3_z = run_warm_cold_expert(y_sqstd, use_lp=False)
        s4_z = run_warm_cold_expert(y_sqstd, use_lp=True)
        s5_sqanom = run_warm_cold_expert(y_sqanom, use_lp=True)
        s6_spi = run_warm_cold_expert(y_spi, use_lp=True)
        s7_abs = run_warm_cold_expert(y_abs, use_lp=True)

        # Convert each back to physical mm AND standardized sqrt_std for unified comparison
        s3_mm = tf_o.from_sqrt_std(s3_z, months[ev_m])
        s4_mm = tf_o.from_sqrt_std(s4_z, months[ev_m])
        s5_mm = tf_o.from_sqrt_anom(s5_sqanom, months[ev_m])
        s6_mm = tf_o.from_spi(s6_spi, months[ev_m])
        s7_mm = tf_o.from_abs_anom(s7_abs, months[ev_m])

        # S8: Multi-target blend (physical mm average of sqrt_std + sqrt_anom + abs_anom experts,
        # and z-space average of sqrt_std + normalized sqrt_anom + spi!)
        s8_mm = 0.40 * s4_mm + 0.35 * s5_mm + 0.25 * s7_mm
        s5_as_z = s5_sqanom / tf_o.std_sqrt[months[ev_m] - 1]
        s8_z = 0.45 * s4_z + 0.35 * s5_as_z + 0.20 * s6_spi

        bc_mm = np.maximum(tf_o.clim_mm[months[ev_m] - 1] + tf_s.to_abs_anom(seas5_v[ev_m], months[ev_m]), 0.0)
        entries = [
            ("raw_seas5", seas5_v[ev_m], s_sqstd[ev_m]),
            ("bc_seas5", bc_mm, tf_o.to_sqrt_std(bc_mm, months[ev_m])),
            ("S1_ShiftTP_only_L1", tf_o.from_sqrt_std(s1, months[ev_m]), s1),
            ("S2_ShiftTP_L0L1L2_filter", tf_o.from_sqrt_std(s2, months[ev_m]), s2),
            ("S3_WarmCold_Expert_sqrt_std", s3_mm, s3_z),
            ("S4_WarmCold_Expert_L0L1L2_sqstd", s4_mm, s4_z),
            ("S5_WarmCold_Expert_L0L1L2_sqanom", s5_mm, s5_as_z),
            ("S6_WarmCold_Expert_L0L1L2_spi", s6_mm, s6_spi),
            ("S7_WarmCold_Expert_L0L1L2_abs", s7_mm, s7_abs / tf_o.std_mm[months[ev_m] - 1]),
            ("S8_MultiTarget_Blend_WarmCold", s8_mm, s8_z),
        ]
        for k, pm, pz in entries:
            oof_mm[k].append(pm)
            oof_z[k].append(pz)

        oof_obs_mm.append(obs_v[ev_m])
        oof_obs_z.append(y_sqstd[ev_m])
        oof_m.append(months[ev_m])

    obs_mm_cat = np.concatenate(oof_obs_mm, axis=0)
    obs_z_cat = np.concatenate(oof_obs_z, axis=0)
    m_cat = np.concatenate(oof_m, axis=0)
    tf_ref = PrecipitationTransforms(obs_mm, months, valid_mask, np.asarray(dates <= "2013-12-01"))
    tf_s_ref = PrecipitationTransforms(seas5_mm, months, valid_mask, np.asarray(dates <= "2013-12-01"))

    print(f"\n=== 3-FOLD EXPANDING OOS HINDCAST (2014-2022, N={len(m_cat)} months, 9 years) ===", flush=True)
    for k in models:
        eval_oof_suite(
            k, np.concatenate(oof_mm[k], axis=0), np.concatenate(oof_z[k], axis=0),
            obs_mm_cat, obs_z_cat, m_cat, tf_ref, tf_s_ref, w, is_raw_seas5=(k == "raw_seas5"),
        )
    print(f"\nDone in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
