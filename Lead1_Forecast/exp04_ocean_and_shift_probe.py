"""Round 3b: Targeted probe of (1) compact physical ocean / dSST indices per season,
(2) spatial-shift gradients & multi-scale local-global MOS, and
(3) 3-fold expanding OOS validation (2014-2022, 107 months) keeping 2023-2024.09 strictly blind!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.paths import SubprojectPaths
from metrics_and_targets import (
    PrecipitationTransforms,
    compute_area_weights,
    evaluate_predictions,
    evaluate_seas5_bias_corrected_anom,
    gridwise_tcc,
    weighted_spatial_acc_series,
)
from features_and_ocean import build_atm_features, build_ocean_features
from lead1_models import CHINA_X0, CHINA_X1, CHINA_Y0, CHINA_Y1


def seasonal_weights(months_tr: np.ndarray, m0: int, kappa: float) -> np.ndarray:
    if kappa <= 0:
        return np.ones(len(months_tr), dtype=np.float64)
    ang = 2.0 * np.pi * (months_tr - m0) / 12.0
    w = np.exp(kappa * (np.cos(ang) - 1.0))
    return w / np.mean(w)


def smooth_map_v(vec: np.ndarray, valid_mask: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return vec
    wm = valid_mask.astype(np.float64)
    den = np.maximum(gaussian_filter(wm, sigma=sigma), 1e-6)
    g = np.zeros((120, 140), dtype=np.float64)
    g[valid_mask] = vec
    return (gaussian_filter(g, sigma=sigma) / den)[valid_mask]


def fit_locmos(feat_tr, y_tr, feat_ev, m_tr, m_ev, valid_mask, kappa=1.0, reg_alpha=6.0, sm_sig=3.0):
    """Spatially-smoothed, seasonal-kernel location-specific Ridge MOS.
    feat_tr: (N_tr, C, N_v), y_tr: (N_tr, N_v), feat_ev: (N_ev, C, N_v)
    """
    C = feat_tr.shape[1]
    N_ev, N_v = feat_ev.shape[0], y_tr.shape[1]
    pred = np.zeros((N_ev, N_v), dtype=np.float64)
    for m in range(1, 13):
        idx = np.where(m_ev == m)[0]
        if len(idx) == 0:
            continue
        sw = seasonal_weights(m_tr, m, kappa)
        n_eff = float(np.sum(sw) ** 2 / np.sum(sw ** 2))
        Fw = feat_tr * sw[:, None, None]
        XtX = np.einsum("tcn,tdn->ncd", Fw, feat_tr) + (reg_alpha * n_eff) * np.eye(C)[None, :, :]
        XtY = np.einsum("tcn,tn->nc", Fw, y_tr)
        B = np.linalg.solve(XtX, XtY[:, :, None])[:, :, 0]  # (N_v, C)
        if sm_sig > 0:
            for c in range(C):
                B[:, c] = smooth_map_v(B[:, c], valid_mask, sm_sig)
        pred[idx] = np.einsum("tcn,nc->tn", feat_ev[idx], B)
    return pred


def fit_global_tele(X_tr, y_tr, X_ev, m_tr, m_ev, valid_mask, kappa=1.0, reg_alpha=15.0, sm_sig=3.0):
    """Heavy-regularized, spatially-smoothed seasonal-kernel teleconnection regression."""
    D = X_tr.shape[1]
    N_ev, N_v = X_ev.shape[0], y_tr.shape[1]
    pred = np.zeros((N_ev, N_v), dtype=np.float64)
    for m in range(1, 13):
        idx = np.where(m_ev == m)[0]
        if len(idx) == 0:
            continue
        sw = seasonal_weights(m_tr, m, kappa)
        sw_n = sw / sw.sum()
        x_mu = np.sum(sw_n[:, None] * X_tr, axis=0, keepdims=True)
        y_mu = np.sum(sw_n[:, None] * y_tr, axis=0, keepdims=True)
        Xc = X_tr - x_mu
        Yc = y_tr - y_mu
        n_eff = float(np.sum(sw) ** 2 / np.sum(sw ** 2))
        Xw = Xc * sw[:, None]
        B = np.linalg.solve(Xw.T @ Xc + (reg_alpha * n_eff) * np.eye(D), Xw.T @ Yc)  # (D, N_v)
        if sm_sig > 0:
            for d in range(D):
                B[d] = smooth_map_v(B[d], valid_mask, sm_sig)
        pred[idx] = (X_ev[idx] - x_mu) @ B + y_mu
    return pred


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

    # 1. Single-index Ocean Skill Diagnostic on Train (1994-2017) -> Val (2018-2022)
    train_mask = np.asarray(dates <= "2017-12-01")
    val_mask = np.asarray((dates >= "2018-01-01") & (dates <= "2022-12-01"))
    obs_tf = PrecipitationTransforms(obs_mm, months, valid_mask, train_mask)
    o_sq = obs_tf.to_sqrt_std(obs_v, months)

    ocean_det = build_ocean_features(ersst_lags, ersst_lats, ersst_lons, fcst_sst_l1, fcst_sst_l0, months, train_mask, detrend=True)
    idx_names = ocean_det["ocean_index_names"]
    idx_mat = ocean_det["ocean_indices"].astype(np.float64)

    print("=== SINGLE OCEAN INDEX LEAD-1 SKILL (Val 2018-2022, kappa=1.5, heavy reg=10) ===", flush=True)
    scored_ocean = []
    for j, name in enumerate(idx_names):
        xj = idx_mat[:, j:j + 1]
        pv = fit_global_tele(xj[train_mask], o_sq[train_mask], xj[val_mask], months[train_mask], months[val_mask], valid_mask, kappa=1.5, reg_alpha=10.0, sm_sig=3.0)
        acc = float(np.mean(weighted_spatial_acc_series(pv, o_sq[val_mask], w)))
        _, tcc, _ = gridwise_tcc(pv, o_sq[val_mask], w)
        # Also check warm (MJJAS) and cold (NDJFM)
        wm = np.isin(months[val_mask], [5, 6, 7, 8, 9])
        cm = np.isin(months[val_mask], [11, 12, 1, 2, 3])
        acc_w = float(np.mean(weighted_spatial_acc_series(pv[wm], o_sq[val_mask][wm], w)))
        acc_c = float(np.mean(weighted_spatial_acc_series(pv[cm], o_sq[val_mask][cm], w)))
        scored_ocean.append((acc, tcc, acc_w, acc_c, name))
    scored_ocean.sort(reverse=True)
    print("  Top 12 Ocean Indices (ranked on Val dACC_sq, for diagnostic insight):", flush=True)
    for acc, tcc, acc_w, acc_c, name in scored_ocean[:12]:
        print(f"    {name:20s} | dACC_sq={acc:+.4f} dTCC_sq={tcc:+.4f} | Warm={acc_w:+.4f} Cold={acc_c:+.4f}", flush=True)

    # 2. Rigorous 3-Fold Expanding OOS Hindcast (2014-2022, 107 months, 2023-2024 strictly blind!)
    # Fold 1: Train <=2013, Eval 2014-2016 (36m)
    # Fold 2: Train <=2016, Eval 2017-2019 (35m)
    # Fold 3: Train <=2019, Eval 2020-2022 (36m)
    folds = [
        ("F1_2014_2016", "2013-12-01", "2014-01-01", "2016-12-01"),
        ("F2_2017_2019", "2016-12-01", "2017-01-01", "2019-12-01"),
        ("F3_2020_2022", "2019-12-01", "2020-01-01", "2022-12-01"),
    ]

    model_names = [
        "raw_seas5",
        "bc_seas5",
        "M1_LocMOS_tp_k0",
        "M2_LocMOS_tp_grad_sm_k0",
        "M3_LocMOS_tp_circ_k0",
        "M4_LocMOS_tp_circ_sm_k1",
        "M5_LocMOS_tp_circ_grad_sm_k1",
        "M6_LocMOS_plus_WideAtm_k1",
        "M7_LocMOS_plus_Ocean5_k1",
        "M8_LocMOS_plus_WideAtm_Ocean5_k1",
    ]
    oof_preds_mm = {k: [] for k in model_names}
    oof_preds_z = {k: [] for k in model_names}
    oof_obs_mm = []
    oof_obs_z = []
    oof_seas5_mm = []
    oof_seas5_z = []
    oof_months = []
    oof_years = []

    print("\n=== RUNNING 3-FOLD EXPANDING OOS HINDCAST (2014-2022, 107 months) ===", flush=True)
    for fname, tr_end, ev_start, ev_end in folds:
        tr_m = np.asarray(dates <= tr_end)
        ev_m = np.asarray((dates >= ev_start) & (dates <= ev_end))

        tf_o = PrecipitationTransforms(obs_mm, months, valid_mask, tr_m)
        tf_s = PrecipitationTransforms(seas5_mm, months, valid_mask, tr_m)
        y_all = tf_o.to_sqrt_std(obs_v, months)
        s_all = tf_s.to_sqrt_std(seas5_v, months)

        # Build features strictly on tr_m!
        atm_f = build_atm_features(atm_l1, atm_l0, months, tr_m, detrend=False)
        ocean_f = build_ocean_features(ersst_lags, ersst_lats, ersst_lons, fcst_sst_l1, fcst_sst_l0, months, tr_m, detrend=True)

        # Upsample China atmospheric vars to 120x140
        ch10 = F.interpolate(
            torch.from_numpy(atm_f["anom_l1"][:, :, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]),
            size=(120, 140), mode="bilinear", align_corners=False,
        ).numpy()  # (T, 10, 120, 140)

        # Build exact bilinear s_all on 120x140 grid to compute spatial gradients (shift Taylor expansion!) and smooth neighborhood
        tp_grid = np.zeros((len(dates), 120, 140), dtype=np.float64)
        tp_grid[:, valid_mask] = s_all
        # Smooth SEAS5 tp at sigma=3 (~1.5 deg) and sigma=7 (~3.5 deg), plus dy/dx gradients!
        tp_sm3 = np.empty_like(tp_grid)
        tp_sm7 = np.empty_like(tp_grid)
        tp_dy = np.empty_like(tp_grid)
        tp_dx = np.empty_like(tp_grid)
        wm_f = valid_mask.astype(np.float64)
        den3 = np.maximum(gaussian_filter(wm_f, sigma=3.0), 1e-6)
        den7 = np.maximum(gaussian_filter(wm_f, sigma=7.0), 1e-6)
        for t in range(len(dates)):
            s3 = gaussian_filter(tp_grid[t], sigma=3.0) / den3
            s7 = gaussian_filter(tp_grid[t], sigma=7.0) / den7
            tp_sm3[t] = s3
            tp_sm7[t] = s7
            gy, gx = np.gradient(s3)
            tp_dy[t] = gy
            tp_dx[t] = gx

        # Smooth key circulation vars (h500[2], slp[3], u850[7], v850[9], u200[6], h200[1]) at sigma=4
        circ_ids = (2, 3, 7, 9, 6, 1)
        circ_sm = np.empty((len(dates), len(circ_ids), 120, 140), dtype=np.float64)
        for ci, orig_c in enumerate(circ_ids):
            for t in range(len(dates)):
                circ_sm[t, ci] = gaussian_filter(ch10[t, orig_c], sigma=4.0)

        # Local feature tensors on valid cells (T, C, N_v)
        f_tp = s_all[:, None, :]
        f_tp_gs = np.stack([s_all, tp_sm3[:, valid_mask], tp_sm7[:, valid_mask], tp_dy[:, valid_mask], tp_dx[:, valid_mask]], axis=1)
        f_circ_raw = ch10[:, list(circ_ids), :][:, :, valid_mask]
        f_circ_sm = circ_sm[:, :, valid_mask]
        f_tp_circ = np.concatenate([f_tp, f_circ_raw], axis=1)
        f_tp_circ_sm = np.concatenate([f_tp, tp_sm3[:, valid_mask][:, None, :], f_circ_raw, f_circ_sm], axis=1)
        f_tp_circ_gs = np.concatenate([f_tp_gs, f_circ_raw, f_circ_sm], axis=1)

        # Wide-domain compact circulation EOFs (top 6 PCs each of wide h500, slp, u850, v850, tp = 30 dims)
        wide_pcs = []
        for vc in (0, 2, 3, 7, 9):
            Xw = atm_f["anom_l1"][:, vc, ::2, ::2].reshape(len(dates), -1).astype(np.float64)
            Xw = Xw - Xw[tr_m].mean(0, keepdims=True)
            pw = PCA(n_components=6, svd_solver="randomized", random_state=42).fit(Xw[tr_m])
            zw = pw.transform(Xw)
            zw = zw / (zw[tr_m].std(0, keepdims=True) + 1e-6)
            wide_pcs.append(zw)
        X_wide30 = np.concatenate(wide_pcs, axis=1)

        # Compact physical 5-basin Ocean + Tendency (strictly physical, NOT cherry-picked from Val!):
        # Nino34_fcstL1, Nino34_d5m, IOBW_fcstL1, DMI_obs, WNP_SCS_fcstL1, IP_grad_fcstL1
        onames = ocean_f["ocean_index_names"]
        pick = ["nino34_fcstL1", "nino34_d5m", "iobw_fcstL1", "dmi_obs", "wnp_scs_fcstL1", "ip_grad_fcstL1"]
        pick_ids = [onames.index(p) for p in pick]
        X_oc6 = ocean_f["ocean_indices"][:, pick_ids].astype(np.float64)

        # Fit models on tr_m -> predict ev_m
        m1 = fit_locmos(f_tp[tr_m], y_all[tr_m], f_tp[ev_m], months[tr_m], months[ev_m], valid_mask, kappa=0.0, reg_alpha=2.0, sm_sig=3.0)
        m2 = fit_locmos(f_tp_gs[tr_m], y_all[tr_m], f_tp_gs[ev_m], months[tr_m], months[ev_m], valid_mask, kappa=0.0, reg_alpha=4.0, sm_sig=3.0)
        m3 = fit_locmos(f_tp_circ[tr_m], y_all[tr_m], f_tp_circ[ev_m], months[tr_m], months[ev_m], valid_mask, kappa=0.0, reg_alpha=6.0, sm_sig=3.0)
        m4 = fit_locmos(f_tp_circ_sm[tr_m], y_all[tr_m], f_tp_circ_sm[ev_m], months[tr_m], months[ev_m], valid_mask, kappa=1.0, reg_alpha=12.0, sm_sig=3.5)
        m5 = fit_locmos(f_tp_circ_gs[tr_m], y_all[tr_m], f_tp_circ_gs[ev_m], months[tr_m], months[ev_m], valid_mask, kappa=1.0, reg_alpha=15.0, sm_sig=3.5)

        # Large-scale wide circulation & ocean teleconnection residuals (heavily regularized!)
        t_wide = fit_global_tele(X_wide30[tr_m], y_all[tr_m], X_wide30[ev_m], months[tr_m], months[ev_m], valid_mask, kappa=0.8, reg_alpha=15.0, sm_sig=3.0)
        t_oc6 = fit_global_tele(X_oc6[tr_m], y_all[tr_m], X_oc6[ev_m], months[tr_m], months[ev_m], valid_mask, kappa=1.5, reg_alpha=15.0, sm_sig=3.5)

        m6 = 0.75 * m5 + 0.25 * t_wide
        m7 = 0.85 * m5 + 0.15 * t_oc6
        m8 = 0.70 * m5 + 0.20 * t_wide + 0.10 * t_oc6

        # Store OOF predictions (both direct z and reconstructed unbiased mm)
        bc_mm = np.maximum(tf_o.clim_mm[months[ev_m] - 1] + tf_s.to_abs_anom(seas5_v[ev_m], months[ev_m]), 0.0)
        oof_preds_mm["raw_seas5"].append(seas5_v[ev_m])
        oof_preds_z["raw_seas5"].append(s_all[ev_m])
        oof_preds_mm["bc_seas5"].append(bc_mm)
        oof_preds_z["bc_seas5"].append(tf_o.to_sqrt_std(bc_mm, months[ev_m]))

        for key, pz in (
            ("M1_LocMOS_tp_k0", m1),
            ("M2_LocMOS_tp_grad_sm_k0", m2),
            ("M3_LocMOS_tp_circ_k0", m3),
            ("M4_LocMOS_tp_circ_sm_k1", m4),
            ("M5_LocMOS_tp_circ_grad_sm_k1", m5),
            ("M6_LocMOS_plus_WideAtm_k1", m6),
            ("M7_LocMOS_plus_Ocean5_k1", m7),
            ("M8_LocMOS_plus_WideAtm_Ocean5_k1", m8),
        ):
            oof_preds_z[key].append(pz)
            oof_preds_mm[key].append(tf_o.from_sqrt_std(pz, months[ev_m]))

        oof_obs_mm.append(obs_v[ev_m])
        oof_obs_z.append(y_all[ev_m])
        oof_seas5_mm.append(seas5_v[ev_m])
        oof_seas5_z.append(s_all[ev_m])
        oof_months.append(months[ev_m])
        oof_years.append(dates[ev_m].year.values)

    obs_mm_cat = np.concatenate(oof_obs_mm, axis=0)
    obs_z_cat = np.concatenate(oof_obs_z, axis=0)
    seas_mm_cat = np.concatenate(oof_seas5_mm, axis=0)
    m_cat = np.concatenate(oof_months, axis=0)
    y_cat = np.concatenate(oof_years, axis=0)

    # Reference transform on 1994-2013 (strictly before OOS 2014-2022) for pooled physical mm metrics
    tf_ref = PrecipitationTransforms(obs_mm, months, valid_mask, np.asarray(dates <= "2013-12-01"))
    tf_s_ref = PrecipitationTransforms(seas5_mm, months, valid_mask, np.asarray(dates <= "2013-12-01"))
    clim_mm_cat = tf_ref.clim_mm[m_cat - 1]
    mse_clim_mm = float(np.mean(np.sum(w[None, :] * (clim_mm_cat - obs_mm_cat) ** 2, axis=1)))
    mse_clim_z = float(np.mean(np.sum(w[None, :] * (obs_z_cat) ** 2, axis=1)))

    print(f"\n=== POOLED 3-FOLD OOS RESULTS (2014-2022, N={len(m_cat)} months, 9 years!) ===", flush=True)
    for k in model_names:
        pmm = np.concatenate(oof_preds_mm[k], axis=0)
        pz = np.concatenate(oof_preds_z[k], axis=0)
        d_acc = float(np.mean(weighted_spatial_acc_series(pz, obs_z_cat, w)))
        _, d_tcc, d_sig = gridwise_tcc(pz, obs_z_cat, w)
        mse_z = float(np.mean(np.sum(w[None, :] * (pz - obs_z_cat) ** 2, axis=1)))
        d_msess = 1.0 - mse_z / mse_clim_z

        # Physical mm metrics
        mse_m = float(np.mean(np.sum(w[None, :] * (pmm - obs_mm_cat) ** 2, axis=1)))
        rmse_m = float(np.sqrt(mse_m))
        mae_m = float(np.mean(np.sum(w[None, :] * np.abs(pmm - obs_mm_cat), axis=1)))
        msess_m = 1.0 - mse_m / mse_clim_mm

        # Abs anomaly ACC
        o_abs = tf_ref.to_abs_anom(obs_mm_cat, m_cat)
        p_abs = tf_s_ref.to_abs_anom(pmm, m_cat) if k == "raw_seas5" else tf_ref.to_abs_anom(pmm, m_cat)
        acc_abs = float(np.mean(weighted_spatial_acc_series(p_abs, o_abs, w)))
        _, tcc_abs, _ = gridwise_tcc(p_abs, o_abs, w)

        # Warm (MJJAS) and Cold (NDJFM) dACC_sq
        wm = np.isin(m_cat, [5, 6, 7, 8, 9])
        cm = np.isin(m_cat, [11, 12, 1, 2, 3])
        acc_w = float(np.mean(weighted_spatial_acc_series(pz[wm], obs_z_cat[wm], w)))
        acc_c = float(np.mean(weighted_spatial_acc_series(pz[cm], obs_z_cat[cm], w)))

        # Sign consistency & rank-calibrated tercile HSS (fair amplitude-free 3-cat skill!)
        sc = float(np.mean(np.sum(w[None, :] * ((pz * obs_z_cat) > 0), axis=1)) * 100.0)
        # Standardized terciles (+/- 0.4307 of each model's own SD)
        p_sd = np.std(pz, axis=0, keepdims=True) + 1e-8
        o_sd = np.std(obs_z_cat, axis=0, keepdims=True) + 1e-8
        pc = np.where(pz < -0.4307 * p_sd, 0, np.where(pz > 0.4307 * p_sd, 2, 1))
        oc = np.where(obs_z_cat < -0.4307 * o_sd, 0, np.where(obs_z_cat > 0.4307 * o_sd, 2, 1))
        w2 = np.broadcast_to(w[None, :], pc.shape)
        hits = np.sum(w2 * (pc == oc))
        tot = np.sum(w2)
        exp_h = sum(np.sum(w2 * (pc == c)) * np.sum(w2 * (oc == c)) / tot for c in (0, 1, 2))
        hss3_cal = float((hits - exp_h) / max(tot - exp_h, 1e-12))

        print(
            f"  {k:32s} | ACC_abs={acc_abs:.4f} TCC_abs={tcc_abs:.4f} RMSE={rmse_m:.2f} MAE={mae_m:.2f} MSESS={msess_m:+.4f} | "
            f"dACC_sq={d_acc:.4f} dTCC_sq={d_tcc:.4f} dMSESS={d_msess:+.4f} | Warm={acc_w:.4f} Cold={acc_c:.4f} | SC={sc:.1f}% HSS3c={hss3_cal:.4f}",
            flush=True,
        )

    print(f"\nDone in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
