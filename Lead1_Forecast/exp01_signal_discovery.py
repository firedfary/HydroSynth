"""Round 1: Fast deterministic signal discovery for Lead-1 monthly precipitation over China.

Systematically probes:
1. Target transformations (abs_anom, sqrt_std, sqrt_anom, log1p_std, spi, signed_log1p)
2. Spatial domain (Narrow China 0-60N,70-140E vs Wide Indo-Pacific-Eurasia 20S-70N,30-180E)
3. Predictor sets (SEAS5 tp, Narrow Atm, Wide Atm, Wide Atm+Tend+Derived, Causal Ocean+dSST,
   Season-Interacted Ocean, Combined Full Physics, Optional Antecedent Obs Precip M-2)
4. Detrending vs raw SST, and Unified vs Warm/Cold Seasonal Split.
Evaluated on Val (2018-2022, 60m) with internal temporal CV on Train (1994-2017, 285m).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.paths import SubprojectPaths
from metrics_and_targets import (
    PrecipitationTransforms,
    compute_area_weights,
    evaluate_predictions,
    evaluate_seas5_bias_corrected_anom,
)
from features_and_ocean import build_atm_features, build_ocean_features, build_season_features


def extract_pca_feats(arr: np.ndarray, train_mask: np.ndarray, n_components: int) -> np.ndarray:
    """Fit PCA strictly on train_mask and return standardized PCs."""
    T = arr.shape[0]
    X = arr.reshape(T, -1).astype(np.float64)
    X = np.where(np.isfinite(X), X, 0.0)
    mu = X[train_mask].mean(axis=0, keepdims=True)
    Xc = X - mu
    k = min(n_components, int(train_mask.sum()) - 2, Xc.shape[1])
    pca = PCA(n_components=k, svd_solver="randomized", random_state=42)
    pca.fit(Xc[train_mask])
    pcs = pca.transform(Xc)
    sd = pcs[train_mask].std(axis=0, keepdims=True) + 1e-6
    return (pcs / sd).astype(np.float32)


def fit_predict_ridge_cv(
    X: np.ndarray,
    Y_tr_target: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    months: np.ndarray,
    alphas=(10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0),
    n_target_eofs: int | None = 30,
    split_seasons: bool = False,
) -> np.ndarray:
    """Fit regularized Ridge (optionally in target-EOF space and/or warm/cold split) using internal time-block CV."""
    X_tr = X[train_mask].astype(np.float64)
    X_va = X[val_mask].astype(np.float64)
    Y_tr = Y_tr_target[train_mask].astype(np.float64)  # (N_tr, N_valid)

    # Standardize X strictly on train
    x_mu = X_tr.mean(axis=0, keepdims=True)
    x_sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    X_tr = (X_tr - x_mu) / x_sd
    X_va = (X_va - x_mu) / x_sd

    def _fit_one(x_tr, y_tr, x_va):
        y_mu = y_tr.mean(axis=0, keepdims=True)
        y_c = y_tr - y_mu
        if n_target_eofs is not None and n_target_eofs < min(y_c.shape):
            pca_y = PCA(n_components=n_target_eofs, svd_solver="randomized", random_state=42)
            z_tr = pca_y.fit_transform(y_c)
        else:
            pca_y = None
            z_tr = y_c

        # 4-block contiguous temporal CV inside train to pick alpha without touching val!
        N = len(x_tr)
        blocks = np.array_split(np.arange(N), 4)
        best_alpha = alphas[0]
        best_score = -1e9
        for a in alphas:
            oof = np.zeros_like(y_tr)
            for b_idx in blocks:
                tr_b = np.setdiff1d(np.arange(N), b_idx)
                reg = Ridge(alpha=a, fit_intercept=True)
                reg.fit(x_tr[tr_b], z_tr[tr_b])
                z_hat = reg.predict(x_tr[b_idx])
                oof[b_idx] = (pca_y.inverse_transform(z_hat) if pca_y is not None else z_hat) + y_mu
            # Score by combined negative MSE + mean spatial correlation on OOF
            mse = float(np.mean((oof - y_tr) ** 2))
            # Fast mean spatial corr
            oa = oof - oof.mean(axis=1, keepdims=True)
            ya = y_tr - y_tr.mean(axis=1, keepdims=True)
            denom = np.sqrt(np.sum(oa ** 2, axis=1) * np.sum(ya ** 2, axis=1)) + 1e-12
            acc = float(np.mean(np.sum(oa * ya, axis=1) / denom))
            score = acc - 0.15 * mse
            if score > best_score:
                best_score = score
                best_alpha = a

        reg = Ridge(alpha=best_alpha, fit_intercept=True)
        reg.fit(x_tr, z_tr)
        z_va = reg.predict(x_va)
        pred_va = (pca_y.inverse_transform(z_va) if pca_y is not None else z_va) + y_mu
        return pred_va, best_alpha

    if not split_seasons:
        pred_va, best_a = _fit_one(X_tr, Y_tr, X_va)
        return pred_va, {"alpha": best_a}

    # Warm (Apr-Sep: 4..9) vs Cold (Oct-Mar: 10..3) split
    m_tr = months[train_mask]
    m_va = months[val_mask]
    pred_va = np.zeros((len(X_va), Y_tr.shape[1]), dtype=np.float64)
    info = {}
    for sname, s_months in (("warm_AMJJAS", [4, 5, 6, 7, 8, 9]), ("cold_ONDJFM", [10, 11, 12, 1, 2, 3])):
        tr_s = np.isin(m_tr, s_months)
        va_s = np.isin(m_va, s_months)
        if va_s.any():
            p_s, a_s = _fit_one(X_tr[tr_s], Y_tr[tr_s], X_va[va_s])
            pred_va[va_s] = p_s
            info[sname] = a_s
    return pred_va, info


def main():
    t0 = time.time()
    paths = SubprojectPaths(__file__).ensure_dirs()
    raw_dir = paths.cache_dir / "lead1_raw_v1"
    exp_dir = paths.get_exp_dir("exp01_signal_discovery")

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

    # Baseline on val
    base = evaluate_seas5_bias_corrected_anom(
        seas5_v[val_mask], obs_v[val_mask], months[val_mask], obs_tf, seas5_tf, w
    )
    print("=== VAL (2018-2022, 60m) BASELINES ===", flush=True)
    for k in ("raw_seas5", "bc_seas5", "qm_seas5"):
        d = base[k]
        print(
            f"  {k:24s} | ACC_abs={d['acc_abs']:.4f} TCC_abs={d['tcc_abs']:.4f} RMSE={d['rmse_mm']:.2f} "
            f"MSESS={d['msess_mm_vs_clim']:+.4f} | ACC_sq={d['acc_sqrt']:.4f} TCC_sq={d['tcc_sqrt']:.4f} "
            f"MSESS_sq={d['msess_sqrt_vs_clim']:+.4f} | ACC_spi={d['acc_spi']:.4f} HSS3={d['tercile_hss']:.4f}",
            flush=True,
        )

    # Build features strictly fitted on train_mask
    print("\nBuilding wide-domain atmospheric & causal ocean features...", flush=True)
    atm_feats = build_atm_features(atm_l1, atm_l0, months, train_mask, detrend=False)
    ocean_det = build_ocean_features(ersst_lags, ersst_lats, ersst_lons, fcst_sst_l1, fcst_sst_l0, months, train_mask, detrend=True)
    ocean_raw = build_ocean_features(ersst_lags, ersst_lats, ersst_lons, fcst_sst_l1, fcst_sst_l0, months, train_mask, detrend=False)
    seas_cyc = build_season_features(months)  # (T, 4)

    # Extract PCA blocks (strictly train-fitted)
    # Narrow China domain: lat_idx 10:70, lon_idx 40:110
    narrow_tp = atm_feats["anom_l1"][:, 0:1, 10:70, 40:110]
    narrow_10 = atm_feats["anom_l1"][:, :, 10:70, 40:110]
    wide_10 = atm_feats["anom_l1"]
    wide_tend = atm_feats["tend_dyn"]
    wide_der = atm_feats["derived"]
    # Downsample 2x spatially for cleaner large-scale EOFs
    pc_narrow_tp = extract_pca_feats(narrow_tp[:, :, ::2, ::2], train_mask, 20)
    pc_narrow_10 = extract_pca_feats(narrow_10[:, :, ::2, ::2], train_mask, 35)
    pc_wide_10 = extract_pca_feats(wide_10[:, :, ::2, ::2], train_mask, 40)
    pc_wide_circ = extract_pca_feats(wide_10[:, 1:, ::2, ::2], train_mask, 35)  # circulation only (no tp!)
    pc_wide_tend = extract_pca_feats(wide_tend[:, :, ::2, ::2], train_mask, 20)
    pc_wide_der = extract_pca_feats(wide_der[:, :, ::2, ::2], train_mask, 20)
    pc_l0_atm = extract_pca_feats(atm_feats["anom_l0"][:, :, ::2, ::2], train_mask, 25)

    # Causal antecedent observed China precipitation anomaly (M-2 and 3m mean M-4..M-2)
    obs_sq_all = obs_tf.to_sqrt_std(obs_v, months)
    obs_lag2 = np.zeros_like(obs_sq_all)
    obs_lag3m = np.zeros_like(obs_sq_all)
    date_to_idx = {d: i for i, d in enumerate(dates)}
    for i, d in enumerate(dates):
        d2 = d - pd.DateOffset(months=2)
        if d2 in date_to_idx:
            obs_lag2[i] = obs_sq_all[date_to_idx[d2]]
        vals_l = []
        for lg in (2, 3, 4):
            dl = d - pd.DateOffset(months=lg)
            if dl in date_to_idx:
                vals_l.append(obs_sq_all[date_to_idx[dl]])
        if vals_l:
            obs_lag3m[i] = np.mean(vals_l, axis=0)
    pc_obs_land = extract_pca_feats(np.stack([obs_lag2, obs_lag3m], axis=1), train_mask, 15)

    # Build seasonal interaction helper: [feat, feat*sin, feat*cos]
    def with_season_int(feat: np.ndarray) -> np.ndarray:
        s1 = seas_cyc[:, 0:1]
        c1 = seas_cyc[:, 1:2]
        return np.concatenate([feat, feat * s1, feat * c1, seas_cyc], axis=1)

    # Also build old-style 5 global 6m-mean SST PCs for direct comparison
    sst_6m = np.nanmean(ersst_lags, axis=1)
    pc_old_5sst = extract_pca_feats(sst_6m, train_mask, 5)

    feature_sets = {
        "F01_narrow_tp_only": pc_narrow_tp,
        "F02_narrow_atm10": pc_narrow_10,
        "F03_wide_atm10": pc_wide_10,
        "F04_wide_circ_no_tp": pc_wide_circ,
        "F05_wide_atm10_plus_tend_der": np.concatenate([pc_wide_10, pc_wide_tend, pc_wide_der], axis=1),
        "F06_old_5sst_only": pc_old_5sst,
        "F07_ocean_det_idx_pcs": np.concatenate([ocean_det["ocean_indices"], ocean_det["ocean_pcs"]], axis=1),
        "F08_ocean_raw_idx_pcs": np.concatenate([ocean_raw["ocean_indices"], ocean_raw["ocean_pcs"]], axis=1),
        "F09_ocean_det_x_season": with_season_int(np.concatenate([ocean_det["ocean_indices"], ocean_det["ocean_pcs"]], axis=1)),
        "F10_wide_atm_x_season": with_season_int(pc_wide_10),
        "F11_wide_atm_plus_ocean_det": np.concatenate([pc_wide_10, ocean_det["ocean_indices"], ocean_det["ocean_pcs"], seas_cyc], axis=1),
        "F12_full_phys_x_season": with_season_int(np.concatenate([pc_wide_10, pc_wide_tend, pc_wide_der, ocean_det["ocean_indices"], ocean_det["ocean_pcs"]], axis=1)),
        "F13_full_phys_rawSST_x_season": with_season_int(np.concatenate([pc_wide_10, pc_wide_tend, pc_wide_der, ocean_raw["ocean_indices"], ocean_raw["ocean_pcs"]], axis=1)),
        "F14_full_phys_plus_L0_x_season": with_season_int(np.concatenate([pc_wide_10, pc_l0_atm, pc_wide_tend, pc_wide_der, ocean_det["ocean_indices"], ocean_det["ocean_pcs"]], axis=1)),
        "F15_full_phys_plus_landmem": with_season_int(np.concatenate([pc_wide_10, pc_wide_tend, pc_wide_der, ocean_det["ocean_indices"], ocean_det["ocean_pcs"], pc_obs_land], axis=1)),
    }

    results = {"baselines_val": {k: {mk: mv for mk, mv in v.items() if not mk.startswith("_")} for k, v in base.items()}, "experiments": {}}

    # Part A: Predictor Set Ablation using sqrt_std target (and K=25 target EOFs)
    print("\n=== PART A: Predictor Set Sweep (Target = sqrt_std, Unified Model, Val 2018-2022) ===", flush=True)
    y_sqrt_std = obs_tf.to_sqrt_std(obs_v, months)
    for fname, X in feature_sets.items():
        pred_z, info = fit_predict_ridge_cv(X, y_sqrt_std, train_mask, val_mask, months, n_target_eofs=25, split_seasons=False)
        pred_mm = obs_tf.from_sqrt_std(pred_z, months[val_mask])
        m = evaluate_predictions(pred_mm, obs_v[val_mask], seas5_v[val_mask], months[val_mask], obs_tf, w)
        clean = {mk: mv for mk, mv in m.items() if not mk.startswith("_")}
        clean["info"] = info
        results["experiments"][f"A_{fname}"] = clean
        print(
            f"  {fname:32s} (d={X.shape[1]:3d}) | ACC_abs={m['acc_abs']:.4f} TCC_abs={m['tcc_abs']:.4f} "
            f"RMSE={m['rmse_mm']:.2f} MSESS={m['msess_mm_vs_clim']:+.4f} | "
            f"ACC_sq={m['acc_sqrt']:.4f} TCC_sq={m['tcc_sqrt']:.4f} MSESS_sq={m['msess_sqrt_vs_clim']:+.4f} | "
            f"ACC_spi={m['acc_spi']:.4f} HSS3={m['tercile_hss']:.4f}",
            flush=True,
        )

    # Part B: Target Transformation Sweep on best feature set (F12_full_phys_x_season & F11)
    print("\n=== PART B: Target Transformation Sweep (on F11 & F12, Val 2018-2022) ===", flush=True)
    for fkey in ("F11_wide_atm_plus_ocean_det", "F12_full_phys_x_season"):
        X = feature_sets[fkey]
        for tname in ("abs_anom", "sqrt_anom", "sqrt_std", "log1p_std", "spi", "signed_log1p"):
            y_all = obs_tf.forward_by_name(tname, obs_v, months)
            pred_t, info = fit_predict_ridge_cv(X, y_all, train_mask, val_mask, months, n_target_eofs=25, split_seasons=False)
            pred_mm = obs_tf.inverse_by_name(tname, pred_t, months[val_mask])
            m = evaluate_predictions(pred_mm, obs_v[val_mask], seas5_v[val_mask], months[val_mask], obs_tf, w)
            clean = {mk: mv for mk, mv in m.items() if not mk.startswith("_")}
            clean["info"] = info
            results["experiments"][f"B_{fkey}_{tname}"] = clean
            print(
                f"  {fkey[:14]:14s} | {tname:12s} | ACC_abs={m['acc_abs']:.4f} TCC_abs={m['tcc_abs']:.4f} "
                f"RMSE={m['rmse_mm']:.2f} MSESS={m['msess_mm_vs_clim']:+.4f} | "
                f"ACC_sq={m['acc_sqrt']:.4f} TCC_sq={m['tcc_sqrt']:.4f} MSESS_sq={m['msess_sqrt_vs_clim']:+.4f} | "
                f"ACC_spi={m['acc_spi']:.4f} HSS3={m['tercile_hss']:.4f}",
                flush=True,
            )

    # Part C: Warm/Cold Seasonal Split vs Unified (plus Target EOF rank K sweep)
    print("\n=== PART C: Warm/Cold Season Split & Target EOF Rank Sweep (Val 2018-2022) ===", flush=True)
    for fkey in ("F03_wide_atm10", "F07_ocean_det_idx_pcs", "F11_wide_atm_plus_ocean_det", "F12_full_phys_x_season"):
        X = feature_sets[fkey]
        for split_flag in (False, True):
            for k_eof in (10, 20, 35, None):
                pred_z, info = fit_predict_ridge_cv(
                    X, y_sqrt_std, train_mask, val_mask, months, n_target_eofs=k_eof, split_seasons=split_flag
                )
                pred_mm = obs_tf.from_sqrt_std(pred_z, months[val_mask])
                m = evaluate_predictions(pred_mm, obs_v[val_mask], seas5_v[val_mask], months[val_mask], obs_tf, w)
                tag = f"C_{fkey[:12]}_{'split' if split_flag else 'unif'}_K{k_eof}"
                clean = {mk: mv for mk, mv in m.items() if not mk.startswith("_")}
                clean["info"] = info
                results["experiments"][tag] = clean
                print(
                    f"  {tag:34s} | ACC_abs={m['acc_abs']:.4f} TCC_abs={m['tcc_abs']:.4f} "
                    f"RMSE={m['rmse_mm']:.2f} MSESS={m['msess_mm_vs_clim']:+.4f} | "
                    f"ACC_sq={m['acc_sqrt']:.4f} TCC_sq={m['tcc_sqrt']:.4f} MSESS_sq={m['msess_sqrt_vs_clim']:+.4f} | "
                    f"ACC_spi={m['acc_spi']:.4f} HSS3={m['tercile_hss']:.4f}",
                    flush=True,
                )

    (exp_dir / "signal_discovery.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s. Saved to {exp_dir / 'signal_discovery.json'}", flush=True)


if __name__ == "__main__":
    main()
