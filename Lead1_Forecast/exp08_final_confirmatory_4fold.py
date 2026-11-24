"""Round 8 (Final Confirmatory Validation): Locked 4-Fold 128-Month Expanding OOS Hindcast
(2014-01..2024-09, 11 years!) + Blind 2023-2024.09 Test Evaluation + 5-Replicate Disjoint-Seed
Reproducibility Audit + Paired Significance + Regional / Seasonal / ENSO Breakdowns.

ZERO architecture or hyperparameter tuning is performed here; all settings were locked on 2014-2022.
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "U_Net_model"))

from utils.paths import SubprojectPaths
from utils.eval_precip.metrics_categorical import cma_ps_score
from unetlite import UNetLite
from metrics_and_targets import (
    PrecipitationTransforms,
    compute_area_weights,
    equal_amplitude_csi,
    gridwise_tcc,
    paired_significance,
    weighted_spatial_acc_series,
)
from audit_lead1_baseline import define_regions
from exp05a_seasonal_and_temporal_filter import ensure_atm_l2_cache, fit_global_tele_regime, fit_locmos_regime
from exp05b_flagship_deep_cv import build_eof_grid, build_fold_tensors, set_seed
from exp07b_final_arch_verify_3fold import PhysFiLMNetFinal, train_final_gpu


def train_legacy_unet_fold(x_wide_10: np.ndarray, y_frac_grid: np.ndarray, tr_m: np.ndarray, ev_m: np.ndarray,
                           valid_mask: np.ndarray, device: torch.device, seeds=(42, 43, 44), epochs: int = 40):
    """Legacy 3.35M UNetLite32 on narrow China domain + fractional anomaly target (old paper recipe)."""
    from lead1_models import CHINA_X0, CHINA_X1, CHINA_Y0, CHINA_Y1
    xc = F.interpolate(
        torch.from_numpy(x_wide_10[:, :10, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]),
        size=(120, 140), mode="bilinear", align_corners=False,
    )
    x_tr = xc[tr_m].to(device)
    y_tr = torch.from_numpy(y_frac_grid[tr_m]).to(device)
    x_ev = xc[ev_m].to(device)
    vm = torch.from_numpy(valid_mask[None, None, :, :]).to(device)

    preds = []
    N = len(x_tr)
    for seed in seeds:
        set_seed(seed)
        model = UNetLite(n_channels=10, base_filters=32, dropout=0.1).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(N, device=device)
            for s in range(0, N - 8 + 1, 8):
                idx = perm[s:s + 8]
                opt.zero_grad(set_to_none=True)
                p = model(x_tr[idx])
                m = vm.expand_as(p)
                loss = F.mse_loss(p[m], y_tr[idx][m])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            out = []
            for s in range(0, len(x_ev), 16):
                out.append(model(x_ev[s:s + 16])[:, 0].cpu().numpy())
            preds.append(np.concatenate(out, axis=0))
    return np.mean(preds, axis=0)


def compute_full_metric_block(
    pz: np.ndarray,
    pmm: np.ndarray,
    pabs: np.ndarray,
    pspi: np.ndarray,
    pfrac: np.ndarray,
    obs_z: np.ndarray,
    obs_mm: np.ndarray,
    obs_abs: np.ndarray,
    obs_spi: np.ndarray,
    obs_frac: np.ndarray,
    clim_mm: np.ndarray,
    seas_mm: np.ndarray,
    months: np.ndarray,
    years: np.ndarray,
    w: np.ndarray,
    ref_acc_z_s: np.ndarray | None = None,
    ref_acc_abs_s: np.ndarray | None = None,
    ref_mse_mm_s: np.ndarray | None = None,
):
    """Comprehensive multi-metric block including physical mm, sqrt_std, SPI, frac, categorical, and significance."""
    acc_z_s = weighted_spatial_acc_series(pz, obs_z, w)
    acc_abs_s = weighted_spatial_acc_series(pabs, obs_abs, w)
    acc_spi_s = weighted_spatial_acc_series(pspi, obs_spi, w)
    # Signed-log1p on fractional anomaly
    p_l1p = np.sign(pfrac) * np.log1p(np.abs(pfrac))
    o_l1p = np.sign(obs_frac) * np.log1p(np.abs(obs_frac))
    acc_l1p_s = weighted_spatial_acc_series(p_l1p, o_l1p, w)
    acc_frac_s = weighted_spatial_acc_series(pfrac, obs_frac, w)

    _, d_tcc, d_sig = gridwise_tcc(pz, obs_z, w)
    _, tcc_abs, _ = gridwise_tcc(pabs, obs_abs, w)
    _, tcc_spi, _ = gridwise_tcc(pspi, obs_spi, w)

    mse_mm_s = np.sum(w[None, :] * (pmm - obs_mm) ** 2, axis=1)
    mse_clim_mm = float(np.mean(np.sum(w[None, :] * (clim_mm - obs_mm) ** 2, axis=1)))
    mse_seas_mm = float(np.mean(np.sum(w[None, :] * (seas_mm - obs_mm) ** 2, axis=1)))
    mse_clim_z = float(np.mean(np.sum(w[None, :] * (obs_z) ** 2, axis=1)))
    mse_z = float(np.mean(np.sum(w[None, :] * (pz - obs_z) ** 2, axis=1)))
    mse_spi_c = float(np.mean(np.sum(w[None, :] * (obs_spi) ** 2, axis=1)))
    mse_spi_p = float(np.mean(np.sum(w[None, :] * (pspi - obs_spi) ** 2, axis=1)))

    rmse_mm = float(np.sqrt(np.mean(mse_mm_s)))
    mae_mm = float(np.mean(np.sum(w[None, :] * np.abs(pmm - obs_mm), axis=1)))
    msess_mm_clim = float(1.0 - np.mean(mse_mm_s) / max(mse_clim_mm, 1e-12))
    msess_mm_seas = float(1.0 - np.mean(mse_mm_s) / max(mse_seas_mm, 1e-12))
    rmse_red_pct = float(100.0 * (np.sqrt(mse_seas_mm) - rmse_mm) / max(np.sqrt(mse_seas_mm), 1e-12))
    d_msess = float(1.0 - mse_z / max(mse_clim_z, 1e-12))
    spi_msess = float(1.0 - mse_spi_p / max(mse_spi_c, 1e-12))

    # Categorical metrics
    sc_pct = float(np.mean(np.sum(w[None, :] * ((pz * obs_z) > 0), axis=1)) * 100.0)
    p_sd = np.std(pz, axis=0, keepdims=True) + 1e-8
    o_sd = np.std(obs_z, axis=0, keepdims=True) + 1e-8
    pc = np.where(pz < -0.4307 * p_sd, 0, np.where(pz > 0.4307 * p_sd, 2, 1))
    oc = np.where(obs_z < -0.4307 * o_sd, 0, np.where(obs_z > 0.4307 * o_sd, 2, 1))
    w2 = np.broadcast_to(w[None, :], pc.shape)
    hits = np.sum(w2 * (pc == oc))
    tot = np.sum(w2)
    exp_h = sum(np.sum(w2 * (pc == c)) * np.sum(w2 * (oc == c)) / tot for c in (0, 1, 2))
    hss3c = float((hits - exp_h) / max(tot - exp_h, 1e-12))
    amp_ratio, csi_eq = equal_amplitude_csi(pz, obs_z, w, pct=90.0)
    cma_ps = float(cma_ps_score(pfrac, obs_frac, weights=w2)["cma_ps"])

    # Seasonal ACC (sqrt_std)
    seasons = {
        "MJJAS": [5, 6, 7, 8, 9],
        "JJA": [6, 7, 8],
        "NDJFM": [11, 12, 1, 2, 3],
        "DJF": [12, 1, 2],
        "MAM": [3, 4, 5],
        "SON": [9, 10, 11],
    }
    seas_acc = {sn: float(np.mean(acc_z_s[np.isin(months, ml)])) for sn, ml in seasons.items() if np.isin(months, ml).any()}

    out = {
        "n_months": int(len(months)),
        "rmse_mm": rmse_mm,
        "mae_mm": mae_mm,
        "msess_mm_vs_clim": msess_mm_clim,
        "msess_mm_vs_seas5": msess_mm_seas,
        "rmse_reduction_vs_seas5_pct": rmse_red_pct,
        "acc_abs": float(np.mean(acc_abs_s)),
        "tcc_abs": float(tcc_abs),
        "dACC_sq": float(np.mean(acc_z_s)),
        "dTCC_sq": float(d_tcc),
        "dSig_sq_pct": float(d_sig),
        "dMSESS_sq": d_msess,
        "acc_spi": float(np.mean(acc_spi_s)),
        "tcc_spi": float(tcc_spi),
        "msess_spi": spi_msess,
        "acc_log1p": float(np.mean(acc_l1p_s)),
        "acc_frac": float(np.mean(acc_frac_s)),
        "sc_pct": sc_pct,
        "hss3_cal": hss3c,
        "amp_ratio_sq": float(amp_ratio),
        "csi_eq_amp": float(csi_eq),
        "cma_ps": cma_ps,
        "seasonal_dACC": seas_acc,
    }
    if ref_acc_z_s is not None:
        out["sig_dACC_vs_seas5"] = paired_significance(acc_z_s, ref_acc_z_s, years)
    if ref_acc_abs_s is not None:
        out["sig_ACCabs_vs_seas5"] = paired_significance(acc_abs_s, ref_acc_abs_s, years)
    if ref_mse_mm_s is not None:
        # Positive means lower MSE than reference
        out["sig_MSEmm_vs_ref"] = paired_significance(ref_mse_mm_s, mse_mm_s, years)
    return out, acc_z_s, acc_abs_s, mse_mm_s


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== FINAL CONFIRMATORY 4-FOLD (128m) VALIDATION & BLIND 2023-2024 TEST on {device} ===", flush=True)

    paths = SubprojectPaths(__file__).ensure_dirs()
    raw_dir = paths.cache_dir / "lead1_raw_v1"
    exp_dir = paths.get_exp_dir("final_confirmatory_4fold")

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
    china_lons = np.load(raw_dir / "china_lons.npy")

    w = compute_area_weights(china_lats, valid_mask)
    w_flat_t = torch.from_numpy(w.astype(np.float32)).to(device)
    valid_flat_t = torch.from_numpy(valid_mask.reshape(-1)).to(device)
    obs_v = obs_mm[:, valid_mask]
    seas5_v = seas5_mm[:, valid_mask]

    # Full 4-fold expanding OOS hindcast (128 months across 11 years, 2014-2024.09!)
    # Fold 4 is the STRICTLY BLIND 2023-01..2024-09 confirmatory test set!
    folds = [
        ("F1_2014_2016", "2013-12-01", "2014-01-01", "2016-12-01"),
        ("F2_2017_2019", "2016-12-01", "2017-01-01", "2019-12-01"),
        ("F3_2020_2022", "2019-12-01", "2020-01-01", "2022-12-01"),
        ("F4_2023_2024_BLIND", "2022-12-01", "2023-01-01", "2024-09-01"),
    ]

    model_keys = [
        "raw_seas5",
        "bc_seas5",
        "qm_seas5",
        "Legacy_UNet32_frac",
        "PureDL_WideEOF_OceanFiLM",
        "PhysFiLM_NoOcean",
        "PhysFiLM_Full_sqstd",
        "PhysFiLM_DualTarget",
        "Analytical_PhysMOS",
        "Flagship_DeepPhys_Hybrid",
    ]

    oof = {k: {"z": [], "mm": [], "abs": [], "spi": [], "frac": []} for k in model_keys}
    obs_store = {"z": [], "mm": [], "abs": [], "spi": [], "frac": [], "clim_mm": [], "seas_mm": [], "m": [], "y": [], "fold": [], "nino34": []}
    pcounts = {}

    # 5 disjoint seed-set replicates for reproducibility floor audit on Flagship Deep (F5) and Hybrid (F7)!
    rep_seed_sets = [
        (42, 43, 44, 45, 46),
        (101, 102, 103, 104, 105),
        (201, 202, 203, 204, 205),
        (301, 302, 303, 304, 305),
        (401, 402, 403, 404, 405),
    ]
    rep_oof_f5_z = [[] for _ in range(5)]
    rep_oof_f7_z = [[] for _ in range(5)]
    rep_oof_f7_mm = [[] for _ in range(5)]

    warm_loc_ids = [0, 1, 2, 3, 4, 5, 6, 12, 13, 14, 15, 16]
    cold_loc_ids = [0, 1, 2, 3, 4, 5, 6, 13, 15, 16]

    for fi, (fname, tr_end, ev_start, ev_end) in enumerate(folds):
        tf0 = time.time()
        tr_m = np.asarray(dates <= tr_end)
        ev_m = np.asarray((dates >= ev_start) & (dates <= ev_end))
        m_ev = months[ev_m]
        print(f"\n--- Fold {fname}: train={int(tr_m.sum())}m, eval={int(ev_m.sum())}m ---", flush=True)

        pack = build_fold_tensors(
            obs_mm, seas5_mm, atm_l1, atm_l0, atm_l2, fcst_sst_l1, fcst_sst_l0,
            ersst_lags, ersst_lats, ersst_lons, valid_mask, dates, months, tr_m,
        )
        tf_o, tf_s = pack["tf_o"], pack["tf_s"]

        xw_4deg = F.avg_pool2d(torch.from_numpy(pack["x_wide"]), kernel_size=4, stride=4).numpy()
        xe_wide = pack["X_wide_lp"].astype(np.float32)
        xl_full = pack["x_local_120"]
        oc_feat = pack["ocean_idx"]
        seas = pack["season"]

        y_sqstd_g = pack["y_sqstd_grid"]
        sqanom_scale = float(np.std(pack["y_sqanom"][tr_m])) + 1e-6
        y_sqanom_g = np.zeros_like(y_sqstd_g)
        y_sqanom_g[:, 0, valid_mask] = pack["y_sqanom"] / sqanom_scale

        # 1. Dynamical Baselines
        bc_mm = np.maximum(tf_o.clim_mm[m_ev - 1] + tf_s.to_abs_anom(seas5_v[ev_m], m_ev), 0.0)
        qm_mm = tf_o.from_spi(tf_s.to_spi(seas5_v[ev_m], m_ev), m_ev)

        fz = {
            "raw_seas5": pack["s_sqstd"][ev_m].astype(np.float64),
            "bc_seas5": tf_o.to_sqrt_std(bc_mm, m_ev),
            "qm_seas5": tf_o.to_sqrt_std(qm_mm, m_ev),
        }
        fmm = {
            "raw_seas5": seas5_v[ev_m].astype(np.float64),
            "bc_seas5": bc_mm,
            "qm_seas5": qm_mm,
        }
        fabs = {
            "raw_seas5": tf_s.to_abs_anom(seas5_v[ev_m], m_ev),
            "bc_seas5": tf_o.to_abs_anom(bc_mm, m_ev),
            "qm_seas5": tf_o.to_abs_anom(qm_mm, m_ev),
        }
        fspi = {
            "raw_seas5": tf_s.to_spi(seas5_v[ev_m], m_ev),
            "bc_seas5": tf_o.to_spi(bc_mm, m_ev),
            "qm_seas5": tf_o.to_spi(qm_mm, m_ev),
        }
        ffrac = {
            "raw_seas5": tf_s.to_frac_anom(seas5_v[ev_m], m_ev),
            "bc_seas5": tf_o.to_frac_anom(bc_mm, m_ev),
            "qm_seas5": tf_o.to_frac_anom(qm_mm, m_ev),
        }

        # 2. Legacy 3.35M UNetLite32 on narrow domain + fractional anomaly (old paper recipe on Lead-1)
        y_frac_v = np.clip(tf_o.to_frac_anom(obs_v, months), -1.0, 10.0).astype(np.float32)
        y_frac_g = np.zeros((len(dates), 1, 120, 140), dtype=np.float32)
        y_frac_g[:, 0, valid_mask] = y_frac_v
        # Extract 10 raw standardized L1 atm channels for legacy UNet
        from features_and_ocean import build_atm_features
        atm10_std = build_atm_features(atm_l1, atm_l0, months, tr_m, detrend=False)["anom_l1"]
        p_leg_frac = train_legacy_unet_fold(atm10_std, y_frac_g, tr_m, ev_m, valid_mask, device, seeds=(42, 43, 44), epochs=40)
        p_leg_mm = np.maximum(tf_o.clim_mm[m_ev - 1] * (1.0 + p_leg_frac[:, valid_mask]), 0.0)
        fmm["Legacy_UNet32_frac"] = p_leg_mm
        fz["Legacy_UNet32_frac"] = tf_o.to_sqrt_std(p_leg_mm, m_ev)
        pcounts["Legacy_UNet32_frac"] = 3352289

        # 3. Helper for locked PhysFiLMNetFinal Warm/Cold training
        def run_locked_wc(use_mos: bool, use_ocean: bool, is_sqanom: bool = False, seeds=(42, 43, 44, 45, 46)):
            out = np.zeros((int(ev_m.sum()), 120, 140), dtype=np.float32)
            n_p = 0
            target_g = y_sqanom_g if is_sqanom else y_sqstd_g
            target_raw = (pack["y_sqanom"] / sqanom_scale) if is_sqanom else pack["y_sqstd"]
            regime_specs = [
                ([4, 5, 6, 7, 8, 9], warm_loc_ids, 0.8, 1.5, 2.0, 1.2),
                ([10, 11, 12, 1, 2, 3], cold_loc_ids, 1.5, 4.5, 5.0, 2.0),
            ]
            for s_months, l_ids, wd_b, wd_w, wd_o, reg_w in regime_specs:
                s_tr = np.flatnonzero(tr_m & np.isin(months, s_months))
                s_ev_g = np.flatnonzero(ev_m & np.isin(months, s_months))
                s_ev_l = np.isin(m_ev, s_months)
                if len(s_ev_g) == 0:
                    continue
                eof_s = build_eof_grid(target_raw[s_tr], valid_mask, k=16)
                xl_sub = xl_full[:, l_ids]
                ps, n_p = train_final_gpu(
                    lambda: PhysFiLMNetFinal(
                        xw_4deg.shape[1], xe_wide.shape[1], len(l_ids), eof_s,
                        ocean_dim=oc_feat.shape[1], use_wide=True,
                        use_ocean_film=use_ocean, use_mos=use_mos, dropout=0.45, cond_drop=0.25,
                    ),
                    xw_4deg[s_tr], xe_wide[s_tr], xl_sub[s_tr], seas[s_tr], oc_feat[s_tr], target_g[s_tr],
                    xw_4deg[s_ev_g], xe_wide[s_ev_g], xl_sub[s_ev_g], seas[s_ev_g], oc_feat[s_ev_g],
                    w_flat_t, valid_flat_t, device,
                    seeds=seeds, epochs=40, batch_size=24, lr=1.0e-3,
                    wd_base=wd_b, wd_wide=wd_w, wd_ocean=wd_o, noise_std=0.22, mixup_prob=0.35, reg_weight=reg_w,
                )
                out[s_ev_l] = ps
            v = out[:, valid_mask]
            if is_sqanom:
                v_sa = v * sqanom_scale
                return v_sa / tf_o.std_sqrt[m_ev - 1], tf_o.from_sqrt_anom(v_sa, m_ev), n_p
            return v, tf_o.from_sqrt_std(v, m_ev), n_p

        fz["PureDL_WideEOF_OceanFiLM"], fmm["PureDL_WideEOF_OceanFiLM"], pcounts["PureDL_WideEOF_OceanFiLM"] = run_locked_wc(False, True, False)
        fz["PhysFiLM_NoOcean"], fmm["PhysFiLM_NoOcean"], pcounts["PhysFiLM_NoOcean"] = run_locked_wc(True, False, False)

        # Analytical PhysMOS (exact locked recipe from Round 7)
        y_sq = pack["y_sqstd"].astype(np.float64)
        xl_v = xl_full[:, :, valid_mask].astype(np.float64)
        f_tp_both = xl_v[:, [0, 2, 3, 4, 5, 1, 6], :]
        f_circ_lp = xl_v[:, 12:17, :]
        X_w = pack["X_wide_lp"].astype(np.float64)
        X_oc = pack["ocean_idx"].astype(np.float64)
        p_ana = np.zeros((int(ev_m.sum()), y_sq.shape[1]))
        w_tr = tr_m & np.isin(months, [4, 5, 6, 7, 8, 9])
        w_ev_l = np.isin(m_ev, [4, 5, 6, 7, 8, 9])
        w_ev_g = ev_m & np.isin(months, [4, 5, 6, 7, 8, 9])
        if w_ev_l.any():
            fw = np.concatenate([f_tp_both, f_circ_lp], axis=1)
            pl = fit_locmos_regime(fw[w_tr], y_sq[w_tr], fw[w_ev_g], valid_mask, reg_alpha=12.0, sm_sig=3.5)
            pw = fit_global_tele_regime(X_w[w_tr], y_sq[w_tr], X_w[w_ev_g], valid_mask, reg_alpha=18.0, sm_sig=3.5)
            po = fit_global_tele_regime(X_oc[w_tr], y_sq[w_tr], X_oc[w_ev_g], valid_mask, reg_alpha=15.0, sm_sig=4.0)
            p_ana[w_ev_l] = 0.45 * pl + 0.35 * pw + 0.20 * po
        c_tr = tr_m & np.isin(months, [10, 11, 12, 1, 2, 3])
        c_ev_l = np.isin(m_ev, [10, 11, 12, 1, 2, 3])
        c_ev_g = ev_m & np.isin(months, [10, 11, 12, 1, 2, 3])
        if c_ev_l.any():
            fc = np.concatenate([f_tp_both, f_circ_lp[:, [1, 3, 4]]], axis=1)
            pl1 = fit_locmos_regime(f_tp_both[c_tr], y_sq[c_tr], f_tp_both[c_ev_g], valid_mask, reg_alpha=6.0, sm_sig=3.0)
            pl2 = fit_locmos_regime(fc[c_tr], y_sq[c_tr], fc[c_ev_g], valid_mask, reg_alpha=12.0, sm_sig=3.0)
            po = fit_global_tele_regime(X_oc[c_tr], y_sq[c_tr], X_oc[c_ev_g], valid_mask, reg_alpha=20.0, sm_sig=4.0)
            p_ana[c_ev_l] = 0.45 * pl1 + 0.40 * pl2 + 0.15 * po
        fz["Analytical_PhysMOS"] = p_ana
        fmm["Analytical_PhysMOS"] = tf_o.from_sqrt_std(p_ana, m_ev)
        pcounts["Analytical_PhysMOS"] = 0

        # Run 5 completely disjoint seed replicates of Flagship Deep (F3/F4/F5) & Hybrid (F7)!
        for r_idx, r_seeds in enumerate(rep_seed_sets):
            z_std, mm_std, n_p = run_locked_wc(True, True, False, seeds=r_seeds)
            z_sa, mm_sa, _ = run_locked_wc(True, True, True, seeds=r_seeds)
            z_dual = 0.50 * z_std + 0.50 * z_sa
            mm_dual = 0.50 * mm_std + 0.50 * mm_sa
            sd_dl = float(np.std(z_dual)) + 1e-6
            sd_an = float(np.std(p_ana)) + 1e-6
            z_hyb = 0.55 * z_dual + 0.45 * (p_ana * (sd_dl / sd_an))
            mm_hyb = tf_o.from_sqrt_std(z_hyb, m_ev)

            rep_oof_f5_z[r_idx].append(z_dual)
            rep_oof_f7_z[r_idx].append(z_hyb)
            rep_oof_f7_mm[r_idx].append(mm_hyb)

            if r_idx == 0:
                fz["PhysFiLM_Full_sqstd"], fmm["PhysFiLM_Full_sqstd"] = z_std, mm_std
                fz["PhysFiLM_DualTarget"], fmm["PhysFiLM_DualTarget"] = z_dual, mm_dual
                fz["Flagship_DeepPhys_Hybrid"], fmm["Flagship_DeepPhys_Hybrid"] = z_hyb, mm_hyb
                pcounts["PhysFiLM_Full_sqstd"] = n_p
                pcounts["PhysFiLM_DualTarget"] = n_p
                pcounts["Flagship_DeepPhys_Hybrid"] = n_p

        # Compute fold-consistent abs, spi, frac for every model
        for k in model_keys:
            if k not in fabs:
                fabs[k] = tf_o.to_abs_anom(fmm[k], m_ev)
            if k not in fspi:
                fspi[k] = tf_o.to_spi(fmm[k], m_ev)
            if k not in ffrac:
                ffrac[k] = tf_o.to_frac_anom(fmm[k], m_ev)
            oof[k]["z"].append(fz[k])
            oof[k]["mm"].append(fmm[k])
            oof[k]["abs"].append(fabs[k])
            oof[k]["spi"].append(fspi[k])
            oof[k]["frac"].append(ffrac[k])

        obs_store["z"].append(pack["y_sqstd"][ev_m])
        obs_store["mm"].append(obs_v[ev_m])
        obs_store["abs"].append(tf_o.to_abs_anom(obs_v[ev_m], m_ev))
        obs_store["spi"].append(tf_o.to_spi(obs_v[ev_m], m_ev))
        obs_store["frac"].append(tf_o.to_frac_anom(obs_v[ev_m], m_ev))
        obs_store["clim_mm"].append(tf_o.clim_mm[m_ev - 1])
        obs_store["seas_mm"].append(seas5_v[ev_m])
        obs_store["m"].append(m_ev)
        obs_store["y"].append(dates[ev_m].year.values)
        obs_store["fold"].append(np.full(len(m_ev), fi, dtype=np.int32))
        # Causal Nino3.4 index (idx 1 in CANONICAL_OCEAN_10: nino34_fcstL1) for ENSO phase stratification
        obs_store["nino34"].append(oc_feat[ev_m, 1])
        print(f"  Fold {fname} done in {time.time() - tf0:.1f}s", flush=True)

    # Concatenate across all 4 folds (128 months, 2014-01..2024-09)
    obs_cat = {k: np.concatenate(v, axis=0) for k, v in obs_store.items()}
    mod_cat = {m: {k: np.concatenate(v, axis=0) for k, v in d.items()} for m, d in oof.items()}

    # Evaluate on THREE key windows:
    # 1. Full 4-Fold Pooled OOS (2014-2024.09, 128m, 11 years!)
    # 2. Strictly Blind Confirmatory Test Fold 4 (2023-01..2024-09, 21m, NEVER TOUCHED!)
    # 3. Non-El-Nino Triple-Dip La Nina Fold 3 (2020-2022, 36m — Reviewer 2 request!)
    windows = {
        "full_4fold_128m_2014_2024": np.ones(len(obs_cat["m"]), dtype=bool),
        "blind_test_21m_2023_2024": obs_cat["fold"] == 3,
        "lanina_fold3_36m_2020_2022": obs_cat["fold"] == 2,
        "val_period_60m_2018_2022": (obs_cat["y"] >= 2018) & (obs_cat["y"] <= 2022),
    }

    report = {"params": pcounts, "windows": {}, "reproducibility_5rep": {}, "regions_128m": {}, "enso_128m": {}, "annual_acc_z": {}}

    for wname, wmask in windows.items():
        print(f"\n==================== WINDOW: {wname} (N={int(wmask.sum())} months) ====================", flush=True)
        # First get raw_seas5 reference series
        ref_blk, ref_acc_z_s, ref_acc_abs_s, ref_mse_s = compute_full_metric_block(
            mod_cat["raw_seas5"]["z"][wmask], mod_cat["raw_seas5"]["mm"][wmask],
            mod_cat["raw_seas5"]["abs"][wmask], mod_cat["raw_seas5"]["spi"][wmask], mod_cat["raw_seas5"]["frac"][wmask],
            obs_cat["z"][wmask], obs_cat["mm"][wmask], obs_cat["abs"][wmask], obs_cat["spi"][wmask], obs_cat["frac"][wmask],
            obs_cat["clim_mm"][wmask], obs_cat["seas_mm"][wmask], obs_cat["m"][wmask], obs_cat["y"][wmask], w,
        )
        wres = {}
        for k in model_keys:
            blk, azs, _, _ = compute_full_metric_block(
                mod_cat[k]["z"][wmask], mod_cat[k]["mm"][wmask],
                mod_cat[k]["abs"][wmask], mod_cat[k]["spi"][wmask], mod_cat[k]["frac"][wmask],
                obs_cat["z"][wmask], obs_cat["mm"][wmask], obs_cat["abs"][wmask], obs_cat["spi"][wmask], obs_cat["frac"][wmask],
                obs_cat["clim_mm"][wmask], obs_cat["seas_mm"][wmask], obs_cat["m"][wmask], obs_cat["y"][wmask], w,
                ref_acc_z_s=None if k == "raw_seas5" else ref_acc_z_s,
                ref_acc_abs_s=None if k == "raw_seas5" else ref_acc_abs_s,
                ref_mse_mm_s=None if k == "raw_seas5" else ref_mse_s,
            )
            wres[k] = blk
            p_str = f"p={blk['sig_dACC_vs_seas5']['wilcoxon_p']:.4f}" if "sig_dACC_vs_seas5" in blk else "       "
            s_mj = blk["seasonal_dACC"].get("MJJAS", float("nan"))
            s_jja = blk["seasonal_dACC"].get("JJA", float("nan"))
            s_nd = blk["seasonal_dACC"].get("NDJFM", float("nan"))
            print(
                f"  {k:26s} | RMSE={blk['rmse_mm']:5.2f} MSESS={blk['msess_mm_vs_clim']:+.4f} ACC_abs={blk['acc_abs']:.4f} | "
                f"dACC={blk['dACC_sq']:.4f} ({p_str}) dTCC={blk['dTCC_sq']:.4f} dMSESS={blk['dMSESS_sq']:+.4f} | "
                f"SPI={blk['acc_spi']:.4f} MJJAS={s_mj:.4f} JJA={s_jja:.4f} NDJFM={s_nd:.4f} | HSS3={blk['hss3_cal']:.4f} CSI={blk['csi_eq_amp']:.4f}",
                flush=True,
            )
        report["windows"][wname] = wres

    # 5-Replicate Disjoint-Seed Reproducibility Audit (on Full 128m AND Blind 21m!)
    print("\n=== 5-REPLICATE DISJOINT-SEED REPRODUCIBILITY AUDIT (Full 128m OOS) ===", flush=True)
    seas_128_z = weighted_spatial_acc_series(mod_cat["raw_seas5"]["z"], obs_cat["z"], w)
    f5_accs, f7_accs, f7_rmses, f7_gains = [], [], [], []
    for r in range(5):
        z5 = np.concatenate(rep_oof_f5_z[r], axis=0)
        z7 = np.concatenate(rep_oof_f7_z[r], axis=0)
        m7 = np.concatenate(rep_oof_f7_mm[r], axis=0)
        a5 = float(np.mean(weighted_spatial_acc_series(z5, obs_cat["z"], w)))
        a7 = float(np.mean(weighted_spatial_acc_series(z7, obs_cat["z"], w)))
        rm7 = float(np.sqrt(np.mean(np.sum(w[None, :] * (m7 - obs_cat["mm"]) ** 2, axis=1))))
        g7 = a7 - float(np.mean(seas_128_z))
        f5_accs.append(a5)
        f7_accs.append(a7)
        f7_rmses.append(rm7)
        f7_gains.append(g7)
        print(f"  Replicate {r+1} (seeds {rep_seed_sets[r][0]}..{rep_seed_sets[r][-1]}): Deep_F5 dACC={a5:.4f} | Hybrid_F7 dACC={a7:.4f} (gain={g7:+.4f}) RMSE={rm7:.2f}", flush=True)
    report["reproducibility_5rep"] = {
        "deep_f5_dACC_values": f5_accs,
        "deep_f5_mean": float(np.mean(f5_accs)),
        "deep_f5_sd": float(np.std(f5_accs, ddof=1)),
        "deep_f5_spread": float(max(f5_accs) - min(f5_accs)),
        "hybrid_f7_dACC_values": f7_accs,
        "hybrid_f7_mean": float(np.mean(f7_accs)),
        "hybrid_f7_sd": float(np.std(f7_accs, ddof=1)),
        "hybrid_f7_spread": float(max(f7_accs) - min(f7_accs)),
        "hybrid_f7_gain_mean": float(np.mean(f7_gains)),
        "hybrid_f7_rmse_values": f7_rmses,
        "signal_to_spread_ratio": float(np.mean(f7_gains) / max(max(f7_accs) - min(f7_accs), 1e-6)),
    }
    print(
        f"  SUMMARY: Deep_F5 spread={max(f5_accs)-min(f5_accs):.4f} | Hybrid_F7 gain={np.mean(f7_gains):+.4f} vs spread={max(f7_accs)-min(f7_accs):.4f} "
        f"(SNR = {report['reproducibility_5rep']['signal_to_spread_ratio']:.1f}x!)",
        flush=True,
    )

    # Regional Breakdown on Full 128m OOS
    print("\n=== REGIONAL BREAKDOWN (Full 128m OOS, 2014-2024.09) ===", flush=True)
    regions = define_regions(china_lats, china_lons, valid_mask)
    for rname, rmask in regions.items():
        rw = w[rmask] / w[rmask].sum()
        reg_row = {}
        for k in ("raw_seas5", "bc_seas5", "Legacy_UNet32_frac", "PhysFiLM_DualTarget", "Analytical_PhysMOS", "Flagship_DeepPhys_Hybrid"):
            pz_r = mod_cat[k]["z"][:, rmask]
            oz_r = obs_cat["z"][:, rmask]
            pm_r = mod_cat[k]["mm"][:, rmask]
            om_r = obs_cat["mm"][:, rmask]
            r_acc = float(np.mean(weighted_spatial_acc_series(pz_r, oz_r, rw)))
            _, r_tcc, _ = gridwise_tcc(pz_r, oz_r, rw)
            r_rmse = float(np.sqrt(np.mean(np.sum(rw[None, :] * (pm_r - om_r) ** 2, axis=1))))
            reg_row[k] = {"dACC": r_acc, "dTCC": float(r_tcc), "RMSE_mm": r_rmse}
        report["regions_128m"][rname] = reg_row
        print(
            f"  {rname:14s} | SEAS5: dACC={reg_row['raw_seas5']['dACC']:+.4f} TCC={reg_row['raw_seas5']['dTCC']:+.4f} RMSE={reg_row['raw_seas5']['RMSE_mm']:5.1f} | "
            f"Deep_F5: dACC={reg_row['PhysFiLM_DualTarget']['dACC']:+.4f} TCC={reg_row['PhysFiLM_DualTarget']['dTCC']:+.4f} RMSE={reg_row['PhysFiLM_DualTarget']['RMSE_mm']:5.1f} | "
            f"Hybrid_F7: dACC={reg_row['Flagship_DeepPhys_Hybrid']['dACC']:+.4f} TCC={reg_row['Flagship_DeepPhys_Hybrid']['dTCC']:+.4f} RMSE={reg_row['Flagship_DeepPhys_Hybrid']['RMSE_mm']:5.1f}",
            flush=True,
        )

    # ENSO Phase Stratification on Full 128m OOS (strictly out-of-sample!)
    print("\n=== ENSO PHASE STRATIFICATION (Full 128m OOS, strictly out-of-sample) ===", flush=True)
    n34 = obs_cat["nino34"]
    phases = {"El_Nino": n34 >= 0.5, "La_Nina": n34 <= -0.5, "Neutral": (n34 > -0.5) & (n34 < 0.5)}
    for pname, pmask in phases.items():
        erow = {"n_months": int(pmask.sum())}
        for k in ("raw_seas5", "PhysFiLM_DualTarget", "Analytical_PhysMOS", "Flagship_DeepPhys_Hybrid"):
            erow[k] = {
                "dACC": float(np.mean(weighted_spatial_acc_series(mod_cat[k]["z"][pmask], obs_cat["z"][pmask], w))),
                "RMSE_mm": float(np.sqrt(np.mean(np.sum(w[None, :] * (mod_cat[k]["mm"][pmask] - obs_cat["mm"][pmask]) ** 2, axis=1)))),
            }
        report["enso_128m"][pname] = erow
        print(
            f"  {pname:8s} (n={int(pmask.sum()):2d}m) | SEAS5={erow['raw_seas5']['dACC']:.4f} (RMSE {erow['raw_seas5']['RMSE_mm']:.1f}) | "
            f"Deep_F5={erow['PhysFiLM_DualTarget']['dACC']:.4f} (RMSE {erow['PhysFiLM_DualTarget']['RMSE_mm']:.1f}) | "
            f"Hybrid_F7={erow['Flagship_DeepPhys_Hybrid']['dACC']:.4f} (RMSE {erow['Flagship_DeepPhys_Hybrid']['RMSE_mm']:.1f})",
            flush=True,
        )

    # Year-by-year annual mean dACC (2014-2024)
    for yr in sorted(np.unique(obs_cat["y"])):
        ym = obs_cat["y"] == yr
        report["annual_acc_z"][str(int(yr))] = {
            k: float(np.mean(weighted_spatial_acc_series(mod_cat[k]["z"][ym], obs_cat["z"][ym], w)))
            for k in ("raw_seas5", "bc_seas5", "Legacy_UNet32_frac", "PhysFiLM_DualTarget", "Analytical_PhysMOS", "Flagship_DeepPhys_Hybrid")
        }

    (exp_dir / "confirmatory_4fold_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        exp_dir / "confirmatory_4fold_predictions.npz",
        months=obs_cat["m"], years=obs_cat["y"], folds=obs_cat["fold"],
        valid_mask=valid_mask, china_lats=china_lats, china_lons=china_lons,
        obs_mm=obs_cat["mm"].astype(np.float32), obs_z=obs_cat["z"].astype(np.float32),
        **{f"z_{k}": mod_cat[k]["z"].astype(np.float32) for k in model_keys},
        **{f"mm_{k}": mod_cat[k]["mm"].astype(np.float32) for k in model_keys},
    )
    print(f"\nALL CONFIRMATORY EVALUATIONS COMPLETE in {time.time() - t0:.1f}s. Saved to {exp_dir}", flush=True)


if __name__ == "__main__":
    main()
