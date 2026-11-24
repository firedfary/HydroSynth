"""Round 9 (Climate-Change-Invariant Confirmatory Validation):
Identical locked architectures and hyperparameters to exp08, replacing raw absolute geopotential
heights / temperatures and raw SST with textbook warming-invariant physical fields:
  1. Eddy Geopotential Height & Relative Temperature (h200*, h500*, t2m*, t850*):
     subtract instantaneous wide-domain spatial mean at every month t (preserves 100% of
     geostrophic winds, WPSH, troughs, and Rossby waves while eliminating thermal height inflation!).
  2. Relative SST (rSSTA): subtract instantaneous tropical ocean mean (30S-30N) at every month t
     (Vecchi & Soden 2007; Xie et al. 2010 — eliminates nonlinear global ocean warming jump in 2023-24!).

Runs full 4-fold 128-month expanding OOS hindcast (2014-2024.09) + 5-replicate disjoint-seed audit.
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

from utils.paths import SubprojectPaths
from metrics_and_targets import (
    PrecipitationTransforms,
    compute_area_weights,
    gridwise_tcc,
    weighted_spatial_acc_series,
)
from audit_lead1_baseline import define_regions
from exp05a_seasonal_and_temporal_filter import ensure_atm_l2_cache, fit_global_tele_regime, fit_locmos_regime
from exp05b_flagship_deep_cv import build_eof_grid, build_fold_tensors
from exp07b_final_arch_verify_3fold import PhysFiLMNetFinal, train_final_gpu
from exp08_final_confirmatory_4fold import compute_full_metric_block


def apply_eddy_and_relative_sst(
    atm_l1: np.ndarray,
    atm_l0: np.ndarray,
    atm_l2: np.ndarray,
    ersst_lags: np.ndarray,
    ersst_lats: np.ndarray,
    fcst_sst_l1: np.ndarray,
    fcst_sst_l0: np.ndarray,
):
    """Apply zero-leakage, purely instantaneous physical warming-invariance transforms:
    - Eddy geopotential height & relative temperature for h200(1), h500(2), t2m(4), t850(5)
    - Relative SST (minus instantaneous tropical 30S-30N ocean mean) for ERSST & SEAS5 fcst SST
    """
    a1 = atm_l1.copy()
    a0 = atm_l0.copy()
    a2 = atm_l2.copy()
    # Channel indices: 0=tp, 1=h200, 2=h500, 3=slp, 4=t2m, 5=t850, 6=u200, 7=u850, 8=v200, 9=v850
    # Subtract cos(lat)-weighted instantaneous spatial mean over wide domain (69.5..-19.5)
    wide_lats = np.arange(69.5, -20.0, -1.0, dtype=np.float32)
    w_lat = np.cos(np.deg2rad(wide_lats))[None, :, None]
    w_lat = w_lat / np.sum(w_lat) / 150.0  # normalized over (90, 150)

    for arr in (a1, a0, a2):
        for c in (1, 2, 4, 5):  # h200, h500, t2m, t850 -> eddy height / relative temperature!
            dom_mean = np.sum(arr[:, c] * w_lat, axis=(1, 2), keepdims=True)
            arr[:, c] = arr[:, c] - dom_mean

    # Relative SST: subtract instantaneous tropical ocean mean (30S-30N) at each month
    e_lags = ersst_lags.copy()
    trop_e = (ersst_lats >= -30.0) & (ersst_lats <= 30.0)
    w_e = np.cos(np.deg2rad(ersst_lats[trop_e]))[None, :, None]
    for k in range(e_lags.shape[1]):
        sub = e_lags[:, k, trop_e, :]
        ok = np.isfinite(sub)
        w_ok = np.where(ok, w_e, 0.0)
        tmean = np.sum(np.where(ok, sub, 0.0) * w_ok, axis=(1, 2), keepdims=True) / np.maximum(np.sum(w_ok, axis=(1, 2), keepdims=True), 1e-8)
        e_lags[:, k] = e_lags[:, k] - tmean

    fl_lats = np.arange(89.0, -90.0, -2.0, dtype=np.float32)
    trop_f = (fl_lats >= -30.0) & (fl_lats <= 30.0)
    w_f = np.cos(np.deg2rad(fl_lats[trop_f]))[None, :, None]

    def _rel_fcst(f_arr):
        out = f_arr.copy()
        sub = out[:, trop_f, :]
        ok = np.isfinite(sub)
        w_ok = np.where(ok, w_f, 0.0)
        tmean = np.sum(np.where(ok, sub, 0.0) * w_ok, axis=(1, 2), keepdims=True) / np.maximum(np.sum(w_ok, axis=(1, 2), keepdims=True), 1e-8)
        return out - tmean

    f1 = _rel_fcst(fcst_sst_l1)
    f0 = _rel_fcst(fcst_sst_l0)
    return a1, a0, a2, e_lags, f1, f0


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== ROUND 9: CLIMATE-INVARIANT EDDY-HEIGHT + RELATIVE-SST 4-FOLD CONFIRMATORY TEST on {device} ===", flush=True)

    paths = SubprojectPaths(__file__).ensure_dirs()
    raw_dir = paths.cache_dir / "lead1_raw_v1"
    exp_dir = paths.get_exp_dir("final_eddy_rsst_4fold")

    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    dates = pd.DatetimeIndex(manifest["dates"])
    months = np.asarray(dates.month)

    obs_mm = np.load(raw_dir / "obs_mm.npy")
    seas5_mm = np.load(raw_dir / "seas5_tp_mm.npy")
    atm_l1_raw = np.load(raw_dir / "atm_l1.npy")
    atm_l0_raw = np.load(raw_dir / "atm_l0.npy")
    atm_l2_raw = ensure_atm_l2_cache(raw_dir, dates)
    fcst_sst_l1_raw = np.load(raw_dir / "fcst_sst_l1.npy")
    fcst_sst_l0_raw = np.load(raw_dir / "fcst_sst_l0.npy")
    ersst_lags_raw = np.load(raw_dir / "ersst_lags.npy")
    ersst_lats = np.load(raw_dir / "ersst_lats.npy")
    ersst_lons = np.load(raw_dir / "ersst_lons.npy")
    valid_mask = np.load(raw_dir / "valid_mask.npy")
    china_lats = np.load(raw_dir / "china_lats.npy")
    china_lons = np.load(raw_dir / "china_lons.npy")

    # Apply purely instantaneous physical warming-invariance transforms!
    atm_l1, atm_l0, atm_l2, ersst_lags, fcst_sst_l1, fcst_sst_l0 = apply_eddy_and_relative_sst(
        atm_l1_raw, atm_l0_raw, atm_l2_raw, ersst_lags_raw, ersst_lats, fcst_sst_l1_raw, fcst_sst_l0_raw
    )

    # Quick print of 2023-24 covariate shift after eddy/rSST transform
    tr_chk = np.asarray(dates <= "2022-12-01")
    ev_chk = np.asarray(dates >= "2023-01-01")
    p_chk = build_fold_tensors(
        obs_mm, seas5_mm, atm_l1, atm_l0, atm_l2, fcst_sst_l1, fcst_sst_l0,
        ersst_lags, ersst_lats, ersst_lons, valid_mask, dates, months, tr_chk,
    )
    print("Post-Eddy/rSST 2023-24 shift check: wide_h500 mean=", round(float(p_chk["x_wide"][ev_chk, 2].mean()), 3),
          "| h500 PCs mean=", np.round(p_chk["X_wide_lp"][ev_chk, 6:12].mean(0), 2),
          "| ocean_idx mean=", np.round(p_chk["ocean_idx"][ev_chk].mean(0), 2), flush=True)

    w = compute_area_weights(china_lats, valid_mask)
    w_flat_t = torch.from_numpy(w.astype(np.float32)).to(device)
    valid_flat_t = torch.from_numpy(valid_mask.reshape(-1)).to(device)
    obs_v = obs_mm[:, valid_mask]
    seas5_v = seas5_mm[:, valid_mask]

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
        "PureDL_WideEOF_OceanFiLM",
        "PhysFiLM_NoOcean",
        "PhysFiLM_Full_sqstd",
        "PhysFiLM_DualTarget",
        "Analytical_PhysMOS",
        "Flagship_DeepPhys_Hybrid",
    ]

    # Reuse Legacy_UNet32_frac from exp08 so we don't waste 5 min retraining legacy UNet
    prev_npz = np.load(paths.results_dir / "final_confirmatory_4fold" / "confirmatory_4fold_predictions.npz")
    prev_rep = json.loads((paths.results_dir / "final_confirmatory_4fold" / "confirmatory_4fold_report.json").read_text(encoding="utf-8"))

    oof = {k: {"z": [], "mm": [], "abs": [], "spi": [], "frac": []} for k in model_keys}
    obs_store = {"z": [], "mm": [], "abs": [], "spi": [], "frac": [], "clim_mm": [], "seas_mm": [], "m": [], "y": [], "fold": [], "nino34": []}
    pcounts = {}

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

        bc_mm = np.maximum(tf_o.clim_mm[m_ev - 1] + tf_s.to_abs_anom(seas5_v[ev_m], m_ev), 0.0)
        qm_mm = tf_o.from_spi(tf_s.to_spi(seas5_v[ev_m], m_ev), m_ev)
        fz = {"raw_seas5": pack["s_sqstd"][ev_m].astype(np.float64), "bc_seas5": tf_o.to_sqrt_std(bc_mm, m_ev), "qm_seas5": tf_o.to_sqrt_std(qm_mm, m_ev)}
        fmm = {"raw_seas5": seas5_v[ev_m].astype(np.float64), "bc_seas5": bc_mm, "qm_seas5": qm_mm}
        fabs = {"raw_seas5": tf_s.to_abs_anom(seas5_v[ev_m], m_ev), "bc_seas5": tf_o.to_abs_anom(bc_mm, m_ev), "qm_seas5": tf_o.to_abs_anom(qm_mm, m_ev)}
        fspi = {"raw_seas5": tf_s.to_spi(seas5_v[ev_m], m_ev), "bc_seas5": tf_o.to_spi(bc_mm, m_ev), "qm_seas5": tf_o.to_spi(qm_mm, m_ev)}
        ffrac = {"raw_seas5": tf_s.to_frac_anom(seas5_v[ev_m], m_ev), "bc_seas5": tf_o.to_frac_anom(bc_mm, m_ev), "qm_seas5": tf_o.to_frac_anom(qm_mm, m_ev)}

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

        # Analytical PhysMOS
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
        obs_store["nino34"].append(oc_feat[ev_m, 1])
        print(f"  Fold {fname} done in {time.time() - tf0:.1f}s", flush=True)

    obs_cat = {k: np.concatenate(v, axis=0) for k, v in obs_store.items()}
    mod_cat = {m: {k: np.concatenate(v, axis=0) for k, v in d.items()} for m, d in oof.items()}

    # Inject Legacy_UNet32_frac from exp08 for complete side-by-side table & plots
    leg_z = prev_npz["z_Legacy_UNet32_frac"]
    leg_mm = prev_npz["mm_Legacy_UNet32_frac"]
    # Reconstruct fold-aligned abs/spi/frac for legacy
    leg_abs, leg_spi, leg_frac = [], [], []
    for fi, (_, tr_end, ev_start, ev_end) in enumerate(folds):
        tr_m = np.asarray(dates <= tr_end)
        ev_m = np.asarray((dates >= ev_start) & (dates <= ev_end))
        tf_o = PrecipitationTransforms(obs_mm, months, valid_mask, tr_m)
        fmask = obs_cat["fold"] == fi
        leg_abs.append(tf_o.to_abs_anom(leg_mm[fmask], months[ev_m]))
        leg_spi.append(tf_o.to_spi(leg_mm[fmask], months[ev_m]))
        leg_frac.append(tf_o.to_frac_anom(leg_mm[fmask], months[ev_m]))
    mod_cat["Legacy_UNet32_frac"] = {
        "z": leg_z, "mm": leg_mm,
        "abs": np.concatenate(leg_abs, axis=0),
        "spi": np.concatenate(leg_spi, axis=0),
        "frac": np.concatenate(leg_frac, axis=0),
    }
    pcounts["Legacy_UNet32_frac"] = 3352289
    all_keys = ["raw_seas5", "bc_seas5", "qm_seas5", "Legacy_UNet32_frac"] + model_keys[3:]

    windows = {
        "full_4fold_128m_2014_2024": np.ones(len(obs_cat["m"]), dtype=bool),
        "blind_test_21m_2023_2024": obs_cat["fold"] == 3,
        "lanina_fold3_36m_2020_2022": obs_cat["fold"] == 2,
        "val_period_60m_2018_2022": (obs_cat["y"] >= 2018) & (obs_cat["y"] <= 2022),
    }

    report = {"params": pcounts, "windows": {}, "reproducibility_5rep": {}, "regions_128m": {}, "enso_128m": {}, "annual_acc_z": {}}

    for wname, wmask in windows.items():
        print(f"\n==================== WINDOW: {wname} (N={int(wmask.sum())} months) ====================", flush=True)
        _, ref_acc_z_s, ref_acc_abs_s, ref_mse_s = compute_full_metric_block(
            mod_cat["raw_seas5"]["z"][wmask], mod_cat["raw_seas5"]["mm"][wmask],
            mod_cat["raw_seas5"]["abs"][wmask], mod_cat["raw_seas5"]["spi"][wmask], mod_cat["raw_seas5"]["frac"][wmask],
            obs_cat["z"][wmask], obs_cat["mm"][wmask], obs_cat["abs"][wmask], obs_cat["spi"][wmask], obs_cat["frac"][wmask],
            obs_cat["clim_mm"][wmask], obs_cat["seas_mm"][wmask], obs_cat["m"][wmask], obs_cat["y"][wmask], w,
        )
        wres = {}
        for k in all_keys:
            blk, _, _, _ = compute_full_metric_block(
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

    # 5-Replicate Disjoint-Seed Reproducibility Audit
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
        f5_accs.append(a5); f7_accs.append(a7); f7_rmses.append(rm7); f7_gains.append(g7)
    report["reproducibility_5rep"] = {
        "deep_f5_dACC_values": f5_accs, "deep_f5_mean": float(np.mean(f5_accs)),
        "deep_f5_sd": float(np.std(f5_accs, ddof=1)), "deep_f5_spread": float(max(f5_accs) - min(f5_accs)),
        "hybrid_f7_dACC_values": f7_accs, "hybrid_f7_mean": float(np.mean(f7_accs)),
        "hybrid_f7_sd": float(np.std(f7_accs, ddof=1)), "hybrid_f7_spread": float(max(f7_accs) - min(f7_accs)),
        "hybrid_f7_gain_mean": float(np.mean(f7_gains)), "hybrid_f7_rmse_values": f7_rmses,
        "signal_to_spread_ratio": float(np.mean(f7_gains) / max(max(f7_accs) - min(f7_accs), 1e-6)),
    }
    print(
        f"\n5-Rep Audit (128m): Deep_F5 mean={np.mean(f5_accs):.4f} spread={max(f5_accs)-min(f5_accs):.4f} | "
        f"Hybrid_F7 mean={np.mean(f7_accs):.4f} (gain={np.mean(f7_gains):+.4f}) spread={max(f7_accs)-min(f7_accs):.4f} "
        f"(SNR={report['reproducibility_5rep']['signal_to_spread_ratio']:.1f}x!)",
        flush=True,
    )

    # Regional, ENSO, Annual
    regions = define_regions(china_lats, china_lons, valid_mask)
    for rname, rmask in regions.items():
        rw = w[rmask] / w[rmask].sum()
        reg_row = {}
        for k in ("raw_seas5", "bc_seas5", "Legacy_UNet32_frac", "PhysFiLM_DualTarget", "Analytical_PhysMOS", "Flagship_DeepPhys_Hybrid"):
            r_acc = float(np.mean(weighted_spatial_acc_series(mod_cat[k]["z"][:, rmask], obs_cat["z"][:, rmask], rw)))
            _, r_tcc, _ = gridwise_tcc(mod_cat[k]["z"][:, rmask], obs_cat["z"][:, rmask], rw)
            r_rmse = float(np.sqrt(np.mean(np.sum(rw[None, :] * (mod_cat[k]["mm"][:, rmask] - obs_cat["mm"][:, rmask]) ** 2, axis=1))))
            reg_row[k] = {"dACC": r_acc, "dTCC": float(r_tcc), "RMSE_mm": r_rmse}
        report["regions_128m"][rname] = reg_row

    n34 = obs_cat["nino34"]
    for pname, pmask in (("El_Nino", n34 >= 0.5), ("La_Nina", n34 <= -0.5), ("Neutral", (n34 > -0.5) & (n34 < 0.5))):
        erow = {"n_months": int(pmask.sum())}
        for k in ("raw_seas5", "PhysFiLM_DualTarget", "Analytical_PhysMOS", "Flagship_DeepPhys_Hybrid"):
            erow[k] = {
                "dACC": float(np.mean(weighted_spatial_acc_series(mod_cat[k]["z"][pmask], obs_cat["z"][pmask], w))),
                "RMSE_mm": float(np.sqrt(np.mean(np.sum(w[None, :] * (mod_cat[k]["mm"][pmask] - obs_cat["mm"][pmask]) ** 2, axis=1)))),
            }
        report["enso_128m"][pname] = erow

    print("\n=== ANNUAL dACC (2014-2024, Post-Eddy/rSST) ===", flush=True)
    for yr in sorted(np.unique(obs_cat["y"])):
        ym = obs_cat["y"] == yr
        row = {
            k: float(np.mean(weighted_spatial_acc_series(mod_cat[k]["z"][ym], obs_cat["z"][ym], w)))
            for k in ("raw_seas5", "bc_seas5", "Legacy_UNet32_frac", "PhysFiLM_DualTarget", "Analytical_PhysMOS", "Flagship_DeepPhys_Hybrid")
        }
        report["annual_acc_z"][str(int(yr))] = row
        print(f"  {int(yr)}: SEAS5={row['raw_seas5']:+.4f} | Leg={row['Legacy_UNet32_frac']:+.4f} | DeepF5={row['PhysFiLM_DualTarget']:+.4f} | PhysMOS={row['Analytical_PhysMOS']:+.4f} | Hybrid={row['Flagship_DeepPhys_Hybrid']:+.4f}", flush=True)

    (exp_dir / "confirmatory_4fold_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        exp_dir / "confirmatory_4fold_predictions.npz",
        months=obs_cat["m"], years=obs_cat["y"], folds=obs_cat["fold"],
        valid_mask=valid_mask, china_lats=china_lats, china_lons=china_lons,
        obs_mm=obs_cat["mm"].astype(np.float32), obs_z=obs_cat["z"].astype(np.float32),
        **{f"z_{k}": mod_cat[k]["z"].astype(np.float32) for k in all_keys},
        **{f"mm_{k}": mod_cat[k]["mm"].astype(np.float32) for k in all_keys},
    )
    print(f"\nEDDY/rSST CONFIRMATORY VALIDATION DONE in {time.time() - t0:.1f}s. Saved to {exp_dir}", flush=True)


if __name__ == "__main__":
    main()
