"""Round 3 (Diagnostic & Breakthrough Probe): Per-variable Lead-1 signal audit,
spatially-smoothed location-specific MOS, and smooth seasonal-kernel teleconnection models.

All fitting & hyperparameter selection uses ONLY train (1994-2017); evaluated on Val (2018-2022).
Test (2023-2024.09) remains completely untouched.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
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

ATM_NAMES = ("tp", "h200", "h500", "slp", "t2m", "t850", "u200", "u850", "v200", "v850")


def eval_direct_and_mm(pred_z: np.ndarray, obs_v: np.ndarray, seas5_v: np.ndarray,
                       months_eval: np.ndarray, obs_tf: PrecipitationTransforms, w: np.ndarray):
    """Evaluate both direct sqrt_std target space AND unbiased reconstructed physical mm."""
    o_sq = obs_tf.to_sqrt_std(obs_v, months_eval)
    d_acc = float(np.mean(weighted_spatial_acc_series(pred_z, o_sq, w)))
    _, d_tcc, d_sig = gridwise_tcc(pred_z, o_sq, w)
    mse_p = float(np.mean(np.sum(w[None, :] * (pred_z - o_sq) ** 2, axis=1)))
    mse_c = float(np.mean(np.sum(w[None, :] * (o_sq) ** 2, axis=1)))
    d_msess = float(1.0 - mse_p / max(mse_c, 1e-12))

    # Reconstruct unbiased physical mm
    pred_mm = obs_tf.from_sqrt_std(pred_z, months_eval)
    m = evaluate_predictions(pred_mm, obs_v, seas5_v, months_eval, obs_tf, w)
    m["dACC_sq"] = d_acc
    m["dTCC_sq"] = float(d_tcc)
    m["dSig_sq"] = float(d_sig)
    m["dMSESS_sq"] = d_msess
    return m


def seasonal_kernel_weights(months_tr: np.ndarray, target_month: int, kappa: float) -> np.ndarray:
    """Smooth circular von Mises seasonal weights: exp(kappa * cos(2*pi*(m - m0)/12))."""
    if kappa <= 0:
        return np.ones(len(months_tr), dtype=np.float64)
    ang = 2.0 * np.pi * (months_tr - target_month) / 12.0
    w = np.exp(kappa * (np.cos(ang) - 1.0))
    return w / np.mean(w)


def fit_predict_weighted_ridge_grid(
    X_tr: np.ndarray,       # (N_tr, D)
    Y_tr: np.ndarray,       # (N_tr, N_valid)
    X_va: np.ndarray,       # (N_va, D)
    m_tr: np.ndarray,
    m_va: np.ndarray,
    kappa: float,
    alpha: float,
    valid_mask: np.ndarray,
    smooth_sigma: float = 0.0,
) -> np.ndarray:
    """Weighted Ridge per calendar month with optional spatial Gaussian smoothing of weight maps."""
    D = X_tr.shape[1]
    N_va, N_v = X_va.shape[0], Y_tr.shape[1]
    pred_va = np.zeros((N_va, N_v), dtype=np.float64)

    for m in range(1, 13):
        va_idx = np.where(m_va == m)[0]
        if len(va_idx) == 0:
            continue
        sw = seasonal_kernel_weights(m_tr, m, kappa)  # (N_tr,)
        # Weighted centering of X and Y
        sw_norm = sw / sw.sum()
        x_mu = np.sum(sw_norm[:, None] * X_tr, axis=0, keepdims=True)
        y_mu = np.sum(sw_norm[:, None] * Y_tr, axis=0, keepdims=True)
        Xc = X_tr - x_mu
        Yc = Y_tr - y_mu
        # Weighted ridge: (X^T W X + alpha * sum(W) * I) B = X^T W Y
        # Scale alpha by N_eff so regularization is consistent across kappas
        n_eff = float(np.sum(sw) ** 2 / np.sum(sw ** 2))
        Xw = Xc * sw[:, None]
        A = Xw.T @ Xc + (alpha * n_eff) * np.eye(D)
        B = np.linalg.solve(A, Xw.T @ Yc)  # (D, N_valid)

        if smooth_sigma > 0:
            # Spatially smooth each predictor's weight map on the 120x140 China grid!
            w_mask_f = valid_mask.astype(np.float64)
            denom_g = np.maximum(gaussian_filter(w_mask_f, sigma=smooth_sigma), 1e-6)
            B_sm = np.empty_like(B)
            for d in range(D):
                g = np.zeros((120, 140), dtype=np.float64)
                g[valid_mask] = B[d]
                g_sm = gaussian_filter(g, sigma=smooth_sigma) / denom_g
                B_sm[d] = g_sm[valid_mask]
            B = B_sm

        pred_va[va_idx] = (X_va[va_idx] - x_mu) @ B + y_mu
    return pred_va


def main():
    t0 = time.time()
    paths = SubprojectPaths(__file__).ensure_dirs()
    raw_dir = paths.cache_dir / "lead1_raw_v1"
    exp_dir = paths.get_exp_dir("exp03_physics_probe")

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

    train_mask = np.asarray(dates <= "2017-12-01")
    val_mask = np.asarray((dates >= "2018-01-01") & (dates <= "2022-12-01"))

    obs_tf = PrecipitationTransforms(obs_mm, months, valid_mask, train_mask)
    seas5_tf = PrecipitationTransforms(seas5_mm, months, valid_mask, train_mask)

    o_sq_all = obs_tf.to_sqrt_std(obs_v, months)
    s_sq_all = seas5_tf.to_sqrt_std(seas5_v, months)

    # 1. Print raw SEAS5 exact direct sqrt_std and mm baselines on Val
    base = evaluate_seas5_bias_corrected_anom(
        seas5_v[val_mask], obs_v[val_mask], months[val_mask], obs_tf, seas5_tf, w
    )
    print("=== VAL (2018-2022, 60m) SEAS5 LEAD-1 BASELINE ===", flush=True)
    for k in ("raw_seas5", "bc_seas5", "qm_seas5"):
        d = base[k]
        print(
            f"  {k:26s} | ACC_abs={d['acc_abs']:.4f} TCC_abs={d['tcc_abs']:.4f} RMSE={d['rmse_mm']:.2f} "
            f"MSESS={d['msess_mm_vs_clim']:+.4f} | dACC_sq={d['acc_sqrt']:.4f} dTCC_sq={d['tcc_sqrt']:.4f} "
            f"dMSESS={d['msess_sqrt_vs_clim']:+.4f} | HSS3={d['tercile_hss']:.4f}",
            flush=True,
        )

    # 2. Per-variable LOCAL Lead-1 correlation on Train (1994-2017) & Val (2018-2022)
    atm_f = build_atm_features(atm_l1, atm_l0, months, train_mask, detrend=False)
    import torch
    import torch.nn.functional as F
    china_10 = F.interpolate(
        torch.from_numpy(atm_f["anom_l1"][:, :, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]),
        size=(120, 140), mode="bilinear", align_corners=False,
    ).numpy()  # (T, 10, 120, 140)
    china_10_v = china_10[:, :, valid_mask]  # (T, 10, N_valid)

    print("\n=== DIAGNOSTIC 1: Per-Variable Local Gridwise TCC with obs_sqrt_std ===", flush=True)
    for c, vname in enumerate(ATM_NAMES):
        _, r_tr, _ = gridwise_tcc(china_10_v[train_mask, c], o_sq_all[train_mask], w)
        _, r_va, _ = gridwise_tcc(china_10_v[val_mask, c], o_sq_all[val_mask], w)
        tr_warm = train_mask & np.isin(months, [5, 6, 7, 8, 9])
        tr_cold = train_mask & np.isin(months, [11, 12, 1, 2, 3])
        _, r_tr_w, _ = gridwise_tcc(china_10_v[tr_warm, c], o_sq_all[tr_warm], w)
        _, r_tr_c, _ = gridwise_tcc(china_10_v[tr_cold, c], o_sq_all[tr_cold], w)
        print(f"  {vname:6s} | Train TCC={r_tr:+.4f} (Warm={r_tr_w:+.4f}, Cold={r_tr_c:+.4f}) | Val TCC={r_va:+.4f}", flush=True)

    # 3. DIAGNOSTIC 2: Pixelwise Location-Specific Local MOS (per grid point regression onto local atm vars!)
    # With spatial smoothing of regression coefficients & seasonal kernel!
    print("\n=== DIAGNOSTIC 2: Location-Specific Pixelwise Local MOS (Val 2018-2022) ===", flush=True)
    # Build local predictor stack at each valid cell: [s_sq_all (exact bilinear), 10 atm vars, 4 derived]
    china_der = F.interpolate(
        torch.from_numpy(atm_f["derived"][:, :, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]),
        size=(120, 140), mode="bilinear", align_corners=False,
    ).numpy()[:, :, valid_mask]
    # Also add local 5x5 spatial-smoothed neighborhood of key vars (tp, h500, slp, u850, v850)
    china_sm = np.empty((len(dates), 5, 120, 140), dtype=np.float32)
    for ci, orig_c in enumerate((0, 2, 3, 7, 9)):
        for t in range(len(dates)):
            china_sm[t, ci] = gaussian_filter(china_10[t, orig_c], sigma=4.0)
    china_sm_v = china_sm[:, :, valid_mask]

    # Test several local pixelwise MOS configs
    local_configs = {
        "LocMOS_tp_only_k0": (s_sq_all[:, None, :], 0.0, 2.0, 2.0),
        "LocMOS_tp_only_k2": (s_sq_all[:, None, :], 2.0, 2.0, 2.0),
        "LocMOS_atm10_k0": (np.concatenate([s_sq_all[:, None, :], china_10_v[:, 1:]], axis=1), 0.0, 5.0, 2.5),
        "LocMOS_atm10_k2": (np.concatenate([s_sq_all[:, None, :], china_10_v[:, 1:]], axis=1), 2.0, 5.0, 2.5),
        "LocMOS_atm10_k4": (np.concatenate([s_sq_all[:, None, :], china_10_v[:, 1:]], axis=1), 4.0, 8.0, 2.5),
        "LocMOS_atm10_sm5_k2": (np.concatenate([s_sq_all[:, None, :], china_10_v[:, 1:], china_sm_v], axis=1), 2.0, 8.0, 3.0),
        "LocMOS_atm10_der_k2": (np.concatenate([s_sq_all[:, None, :], china_10_v[:, 1:], china_der], axis=1), 2.0, 8.0, 3.0),
    }

    local_preds = {}
    m_tr = months[train_mask]
    m_va = months[val_mask]
    for name, (feat_v, kappa, reg_alpha, sm_sig) in local_configs.items():
        # feat_v: (T, C, N_valid)
        C = feat_v.shape[1]
        F_tr = feat_v[train_mask].astype(np.float64)
        F_va = feat_v[val_mask].astype(np.float64)
        Y_tr = o_sq_all[train_mask].astype(np.float64)
        pred_va = np.zeros((int(val_mask.sum()), obs_v.shape[1]), dtype=np.float64)

        for m in range(1, 13):
            va_idx = np.where(m_va == m)[0]
            if len(va_idx) == 0:
                continue
            sw = seasonal_kernel_weights(m_tr, m, kappa)
            n_eff = float(np.sum(sw) ** 2 / np.sum(sw ** 2))
            # Vectorized per-grid C x C ridge solve!
            # F_tr: (N_tr, C, N_v), Y_tr: (N_tr, N_v)
            Fw = F_tr * sw[:, None, None]
            # XtX: (N_v, C, C), XtY: (N_v, C)
            XtX = np.einsum("tcn,tdn->ncd", Fw, F_tr) + (reg_alpha * n_eff) * np.eye(C)[None, :, :]
            XtY = np.einsum("tcn,tn->nc", Fw, Y_tr)
            B = np.linalg.solve(XtX, XtY[:, :, None])[:, :, 0]  # (N_v, C)

            if sm_sig > 0:
                wm_f = valid_mask.astype(np.float64)
                den_g = np.maximum(gaussian_filter(wm_f, sigma=sm_sig), 1e-6)
                for c in range(C):
                    g = np.zeros((120, 140), dtype=np.float64)
                    g[valid_mask] = B[:, c]
                    B[:, c] = (gaussian_filter(g, sigma=sm_sig) / den_g)[valid_mask]

            pred_va[va_idx] = np.einsum("tcn,nc->tn", F_va[va_idx], B)

        local_preds[name] = pred_va
        res = eval_direct_and_mm(pred_va, obs_v[val_mask], seas5_v[val_mask], m_va, obs_tf, w)
        print(
            f"  {name:26s} | ACC_abs={res['acc_abs']:.4f} TCC_abs={res['tcc_abs']:.4f} RMSE={res['rmse_mm']:.2f} "
            f"MSESS={res['msess_mm_vs_clim']:+.4f} | dACC_sq={res['dACC_sq']:.4f} dTCC_sq={res['dTCC_sq']:.4f} "
            f"dMSESS={res['dMSESS_sq']:+.4f} | HSS3={res['tercile_hss']:.4f}",
            flush=True,
        )

    # 4. DIAGNOSTIC 3: Per-Variable Separate EOFs + Seasonal-Kernel Large-Scale Teleconnection Ridge!
    print("\n=== DIAGNOSTIC 3: Large-Scale Wide-Domain Circulation + Ocean Teleconnections (Seasonal Kernel) ===", flush=True)
    ocean_det = build_ocean_features(ersst_lags, ersst_lats, ersst_lons, fcst_sst_l1, fcst_sst_l0, months, train_mask, detrend=True)
    ocean_raw = build_ocean_features(ersst_lags, ersst_lats, ersst_lons, fcst_sst_l1, fcst_sst_l0, months, train_mask, detrend=False)

    def var_pcs(arr_3d: np.ndarray, k: int) -> np.ndarray:
        X = arr_3d[:, ::2, ::2].reshape(len(dates), -1).astype(np.float64)
        X = np.where(np.isfinite(X), X, 0.0)
        Xc = X - X[train_mask].mean(0, keepdims=True)
        p = PCA(n_components=k, svd_solver="randomized", random_state=42).fit(Xc[train_mask])
        z = p.transform(Xc)
        return (z / (z[train_mask].std(0, keepdims=True) + 1e-6)).astype(np.float64)

    # Separate clean EOFs per key synoptic variable over wide Indo-Pacific-Eurasia!
    pc_tp_w = var_pcs(atm_f["anom_l1"][:, 0], 10)
    pc_h500_w = var_pcs(atm_f["anom_l1"][:, 2], 10)
    pc_h200_w = var_pcs(atm_f["anom_l1"][:, 1], 8)
    pc_slp_w = var_pcs(atm_f["anom_l1"][:, 3], 10)
    pc_u850_w = var_pcs(atm_f["anom_l1"][:, 7], 10)
    pc_v850_w = var_pcs(atm_f["anom_l1"][:, 9], 10)
    pc_u200_w = var_pcs(atm_f["anom_l1"][:, 6], 8)
    pc_t850_w = var_pcs(atm_f["anom_l1"][:, 5], 8)
    pc_wide_sep = np.concatenate([pc_tp_w, pc_h500_w, pc_slp_w, pc_u850_w, pc_v850_w, pc_u200_w, pc_h200_w, pc_t850_w], axis=1)

    # Compact high-SNR ocean feature block: top indices (Nino34, EMI, IOBW, DMI, WNP_SCS, Kuroshio, PDO, TNA, IP_grad) state + d5m + fcstL1
    # Plus top ocean EOF PCs
    o_det_pcs = ocean_det["ocean_pcs"].astype(np.float64)  # 22 dims (8 state + 6 d5m + 8 fcstL1)
    o_raw_pcs = ocean_raw["ocean_pcs"].astype(np.float64)
    o_det_idx = ocean_det["ocean_indices"].astype(np.float64)
    o_raw_idx = ocean_raw["ocean_indices"].astype(np.float64)

    # Test standalone large-scale teleconnection models with seasonal kernels (kappa = 0, 2, 4)
    tele_configs = [
        ("Tele_WideSep_k0", pc_wide_sep, 0.0, 2.0),
        ("Tele_WideSep_k2", pc_wide_sep, 2.0, 3.0),
        ("Tele_WideSep_k4", pc_wide_sep, 4.0, 4.0),
        ("Tele_OceanDetPCs_k0", o_det_pcs, 0.0, 2.0),
        ("Tele_OceanDetPCs_k2", o_det_pcs, 2.0, 3.0),
        ("Tele_OceanDetPCs_k4", o_det_pcs, 4.0, 4.0),
        ("Tele_OceanRawPCs_k2", o_raw_pcs, 2.0, 3.0),
        ("Tele_OceanRawPCs_k4", o_raw_pcs, 4.0, 4.0),
        ("Tele_OceanDetIdx_k2", o_det_idx, 2.0, 5.0),
        ("Tele_OceanRawIdx_k2", o_raw_idx, 2.0, 5.0),
        ("Tele_Wide+OceanDet_k2", np.concatenate([pc_wide_sep, o_det_pcs], axis=1), 2.0, 4.0),
        ("Tele_Wide+OceanRaw_k2", np.concatenate([pc_wide_sep, o_raw_pcs], axis=1), 2.0, 4.0),
        ("Tele_Wide+OceanRaw_k4", np.concatenate([pc_wide_sep, o_raw_pcs], axis=1), 4.0, 5.0),
    ]

    tele_preds = {}
    for name, X_all, kappa, alpha in tele_configs:
        pv = fit_predict_weighted_ridge_grid(
            X_all[train_mask], o_sq_all[train_mask], X_all[val_mask],
            m_tr, m_va, kappa=kappa, alpha=alpha, valid_mask=valid_mask, smooth_sigma=2.0
        )
        tele_preds[name] = pv
        res = eval_direct_and_mm(pv, obs_v[val_mask], seas5_v[val_mask], m_va, obs_tf, w)
        print(
            f"  {name:26s} | ACC_abs={res['acc_abs']:.4f} TCC_abs={res['tcc_abs']:.4f} RMSE={res['rmse_mm']:.2f} "
            f"MSESS={res['msess_mm_vs_clim']:+.4f} | dACC_sq={res['dACC_sq']:.4f} dTCC_sq={res['dTCC_sq']:.4f} "
            f"dMSESS={res['dMSESS_sq']:+.4f} | HSS3={res['tercile_hss']:.4f}",
            flush=True,
        )

    # 5. DIAGNOSTIC 4: TWO-STAGE RESIDUAL FUSION (Local MOS + Large-Scale Wide-Atm & Ocean Teleconnection!)
    print("\n=== DIAGNOSTIC 4: Residual Fusion (Local MOS + Seasonal-Kernel Wide-Atm & Ocean) ===", flush=True)
    # Fit Local MOS on train (using 4-block OOF inside train to get unbiased residuals? Even simpler: combine linearly!)
    best_loc = local_preds["LocMOS_atm10_sm5_k2"]
    for tname in ("Tele_WideSep_k2", "Tele_OceanRawPCs_k2", "Tele_OceanDetPCs_k2", "Tele_Wide+OceanRaw_k2", "Tele_Wide+OceanDet_k2"):
        for w_t in (0.3, 0.5, 0.7):
            p_comb = (1.0 - w_t) * best_loc + w_t * tele_preds[tname]
            res = eval_direct_and_mm(p_comb, obs_v[val_mask], seas5_v[val_mask], m_va, obs_tf, w)
            print(
                f"  LocMOS + {w_t:.1f}*{tname:21s} | ACC_abs={res['acc_abs']:.4f} TCC_abs={res['tcc_abs']:.4f} "
                f"RMSE={res['rmse_mm']:.2f} MSESS={res['msess_mm_vs_clim']:+.4f} | "
                f"dACC_sq={res['dACC_sq']:.4f} dTCC_sq={res['dTCC_sq']:.4f} dMSESS={res['dMSESS_sq']:+.4f} | HSS3={res['tercile_hss']:.4f}",
                flush=True,
            )

    print(f"\nDone in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
