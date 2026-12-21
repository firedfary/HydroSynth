"""End-to-end leak-free multi-lead (Lead 0-5) training and 4-fold confirmatory evaluation for ReMAP."""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ReMAP.data_builder import build_raw_cache
from ReMAP.features_multilead import build_fold_tensors, load_lead_aligned_raw
from ReMAP.models import (
    LeakFreeRecencyTransferEngine,
    LeakFreeSeasonalStackingEngine,
    ReMAPConcatNet,
    ReMAPPhysFiLMNet,
    build_eof_grid,
    fit_global_tele_regime,
    fit_locmos_regime,
    select_oof_blend_weights,
    train_phys_gpu,
)
from ReMAP.paths_config import RAW_CACHE_DIR, paths
from ReMAP.targets_and_metrics import (
    compute_area_weights,
    compute_full_metric_block,
    define_region_masks,
    gridwise_tcc,
    weighted_spatial_acc_series,
)

FOLDS = [
    ("F1_2014_2016", "2013-12-01", "2014-01-01", "2016-12-01"),
    ("F2_2017_2019", "2016-12-01", "2017-01-01", "2019-12-01"),
    ("F3_2020_2022", "2019-12-01", "2020-01-01", "2022-12-01"),
    ("F4_2023_2024_BLIND", "2022-12-01", "2023-01-01", "2024-09-01"),
]

MODEL_KEYS = [
    "Raw_SEAS5",
    "BC_SEAS5",
    "QM_SEAS5",
    "ReMAP_MAS_Transfer",
    "ReMAP_Stacking_Fixed",
    "ReMAP_Legacy_Fixed",
    "PhysFiLM_NoOcean",
    "PhysFiLM_Concat",
    "PhysFiLM_DualTarget",
    "Analytical_PhysMOS",
    "ReMAP_v2_Hybrid",
]

WARM_LOC_IDS = [0, 1, 2, 3, 4, 5, 6, 12, 13, 14, 15, 16]
COLD_LOC_IDS = [0, 1, 2, 3, 4, 5, 6, 13, 15, 16]


def _calibrate_pattern_to_z(oof_pat: np.ndarray, oof_tgt: np.ndarray, ev_pat: np.ndarray, w: np.ndarray) -> np.ndarray:
    """In-fold linear amplitude calibration of unit-variance pattern to sqrt_std space."""
    num = float(np.mean(np.sum(w[None, :] * oof_pat * oof_tgt, axis=1)))
    den = float(np.mean(np.sum(w[None, :] * oof_pat * oof_pat, axis=1))) + 1e-8
    slope = float(np.clip(num / den, 0.05, 1.0))
    return ev_pat * slope


def run_lead(lead: int, device: torch.device, exp_dir: Path) -> dict:
    t0 = time.time()
    raw = load_lead_aligned_raw(RAW_CACHE_DIR, lead)
    dates = raw["dates"]
    months = raw["months"]
    valid_mask = raw["valid_mask"]
    china_lats = raw["china_lats"]
    china_lons = raw["china_lons"]

    w = compute_area_weights(china_lats, valid_mask)
    w_flat_t = torch.from_numpy(w.astype(np.float32)).to(device)
    valid_flat_t = torch.from_numpy(valid_mask.reshape(-1)).to(device)
    obs_v = raw["obs_mm"][:, valid_mask]
    ec_v = raw["ec_tp_china"][:, valid_mask]

    oof = {k: {"z": [], "mm": [], "abs": [], "spi": [], "frac": []} for k in MODEL_KEYS}
    obs_store = {"z": [], "mm": [], "abs": [], "spi": [], "frac": [], "clim_mm": [], "seas_mm": [], "m": [], "y": [], "fold": []}
    pcounts = {}
    fold_configs = []

    mas_engine = LeakFreeRecencyTransferEngine(w, n_inner_splits=4, inner_test_size=21)
    stk_engine = LeakFreeSeasonalStackingEngine(w, n_inner_splits=4, inner_test_size=21)

    for fi, (fname, tr_end, ev_start, ev_end) in enumerate(FOLDS):
        tr_m = np.asarray(dates <= tr_end)
        ev_m = np.asarray((dates >= ev_start) & (dates <= ev_end))
        tr_idx = np.flatnonzero(tr_m)
        ev_idx = np.flatnonzero(ev_m)
        m_ev = months[ev_m]

        pack = build_fold_tensors(raw, tr_m)
        tf_o, tf_s = pack["tf_o"], pack["tf_s"]

        xw_4deg = pack["xw_4deg"]
        xe_wide = pack["X_wide_lp"]
        xl_full = pack["x_local_120"]
        oc_feat = pack["ocean_idx"]
        seas = pack["season"]

        y_sqstd_g = pack["y_sqstd_grid"]
        sqanom_scale = float(np.std(pack["y_sqanom"][tr_m])) + 1e-6
        y_sqanom_g = np.zeros_like(y_sqstd_g)
        y_sqanom_g[:, 0, valid_mask] = pack["y_sqanom"] / sqanom_scale

        # 1. Dynamical baselines
        bc_mm = np.maximum(tf_o.clim_mm[m_ev - 1] + tf_s.to_abs_anom(ec_v[ev_m], m_ev), 0.0)
        qm_mm = tf_o.from_spi(tf_s.to_spi(ec_v[ev_m], m_ev), m_ev)
        fz = {"Raw_SEAS5": pack["s_sqstd"][ev_m].astype(np.float64), "BC_SEAS5": tf_o.to_sqrt_std(bc_mm, m_ev), "QM_SEAS5": tf_o.to_sqrt_std(qm_mm, m_ev)}
        fmm = {"Raw_SEAS5": ec_v[ev_m].astype(np.float64), "BC_SEAS5": bc_mm, "QM_SEAS5": qm_mm}
        fabs = {"Raw_SEAS5": tf_s.to_abs_anom(ec_v[ev_m], m_ev), "BC_SEAS5": tf_o.to_abs_anom(bc_mm, m_ev), "QM_SEAS5": tf_o.to_abs_anom(qm_mm, m_ev)}
        fspi = {"Raw_SEAS5": tf_s.to_spi(ec_v[ev_m], m_ev), "BC_SEAS5": tf_o.to_spi(bc_mm, m_ev), "QM_SEAS5": tf_o.to_spi(qm_mm, m_ev)}
        ffrac = {"Raw_SEAS5": tf_s.to_frac_anom(ec_v[ev_m], m_ev), "BC_SEAS5": tf_o.to_frac_anom(bc_mm, m_ev), "QM_SEAS5": tf_o.to_frac_anom(qm_mm, m_ev)}

        # 2. Leak-free MAS Transfer + Seasonal Stacking
        mas_res = mas_engine.fit_predict(tr_idx, ev_idx, pack["s_sqstd"], pack["ncep_sqstd"], pack["jma_sqstd"], pack["y_sqstd"], dates)
        stk_res = stk_engine.fit_predict(tr_idx, ev_idx, lead, pack["s_sqstd"], pack["ncep_sqstd"], pack["y_sqstd"], dates)
        blend_w = select_oof_blend_weights(mas_res["oof_preds"], stk_res["oof_preds"], mas_res["oof_tgts"], w, fold_size=21)

        leg_oof = blend_w * mas_res["oof_preds"] + (1.0 - blend_w) * stk_res["oof_preds"]
        leg_ev = blend_w * mas_res["test_pred"] + (1.0 - blend_w) * stk_res["test_pred"]
        fz["ReMAP_MAS_Transfer"] = _calibrate_pattern_to_z(mas_res["oof_preds"], mas_res["oof_tgts"], mas_res["test_pred"], w)
        fz["ReMAP_Stacking_Fixed"] = _calibrate_pattern_to_z(stk_res["oof_preds"], mas_res["oof_tgts"], stk_res["test_pred"], w)
        fz["ReMAP_Legacy_Fixed"] = _calibrate_pattern_to_z(leg_oof, mas_res["oof_tgts"], leg_ev, w)
        for k in ("ReMAP_MAS_Transfer", "ReMAP_Stacking_Fixed", "ReMAP_Legacy_Fixed"):
            pcounts[k] = 0

        # 3. Neural PhysFiLM / Concat / NoOcean (Warm/Cold regime split, zero-peek 5-seed EMA)
        def run_wc_net(arch: str, use_ocean: bool, is_sqanom: bool = False):
            out = np.zeros((int(ev_m.sum()), 120, 140), dtype=np.float32)
            n_p = 0
            target_g = y_sqanom_g if is_sqanom else y_sqstd_g
            target_raw = (pack["y_sqanom"] / sqanom_scale) if is_sqanom else pack["y_sqstd"]
            regime_specs = [
                ([4, 5, 6, 7, 8, 9], WARM_LOC_IDS, 0.8, 1.5, 2.0, 1.2),
                ([10, 11, 12, 1, 2, 3], COLD_LOC_IDS, 1.5, 4.5, 5.0, 2.0),
            ]
            for s_months, l_ids, wd_b, wd_w, wd_o, reg_w in regime_specs:
                s_tr = np.flatnonzero(tr_m & np.isin(months, s_months))
                s_ev_g = np.flatnonzero(ev_m & np.isin(months, s_months))
                s_ev_l = np.isin(m_ev, s_months)
                if len(s_ev_g) == 0:
                    continue
                eof_s = build_eof_grid(target_raw[s_tr], valid_mask, k=16)
                xl_sub = xl_full[:, l_ids]

                def make_model():
                    if arch == "concat":
                        return ReMAPConcatNet(xw_4deg.shape[1], xe_wide.shape[1], len(l_ids), eof_s, ocean_dim=oc_feat.shape[1], dropout=0.45, cond_drop=0.25)
                    return ReMAPPhysFiLMNet(xw_4deg.shape[1], xe_wide.shape[1], len(l_ids), eof_s, ocean_dim=oc_feat.shape[1], use_ocean_film=use_ocean, dropout=0.45, cond_drop=0.25)

                ps, n_p = train_phys_gpu(
                    make_model,
                    xw_4deg[s_tr], xe_wide[s_tr], xl_sub[s_tr], seas[s_tr], oc_feat[s_tr], target_g[s_tr],
                    xw_4deg[s_ev_g], xe_wide[s_ev_g], xl_sub[s_ev_g], seas[s_ev_g], oc_feat[s_ev_g],
                    w_flat_t, valid_flat_t, device,
                    seeds=(42, 43, 44, 45, 46), epochs=40, batch_size=24, lr=1.0e-3,
                    wd_base=wd_b, wd_wide=wd_w, wd_ocean=wd_o, noise_std=0.22, mixup_prob=0.35, reg_weight=reg_w,
                )
                out[s_ev_l] = ps
            v = out[:, valid_mask]
            if is_sqanom:
                v_sa = v * sqanom_scale
                return v_sa / tf_o.std_sqrt[m_ev - 1], n_p
            return v, n_p

        fz["PhysFiLM_NoOcean"], pcounts["PhysFiLM_NoOcean"] = run_wc_net("film", False, False)
        fz["PhysFiLM_Concat"], pcounts["PhysFiLM_Concat"] = run_wc_net("concat", True, False)
        z_std, n_p = run_wc_net("film", True, False)
        z_sa, _ = run_wc_net("film", True, True)
        fz["PhysFiLM_DualTarget"] = 0.50 * z_std + 0.50 * z_sa
        pcounts["PhysFiLM_DualTarget"] = n_p

        # 4. Analytical Warm/Cold PhysMOS
        y_sq = pack["y_sqstd"].astype(np.float64)
        xl_v = xl_full[:, :, valid_mask].astype(np.float64)
        f_tp_both = xl_v[:, [0, 2, 3, 4, 5, 1, 6], :]
        f_circ_lp = xl_v[:, 12:17, :]
        X_w = xe_wide.astype(np.float64)
        X_oc = oc_feat.astype(np.float64)
        p_ana = np.zeros((int(ev_m.sum()), y_sq.shape[1]), dtype=np.float64)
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
        pcounts["Analytical_PhysMOS"] = 0

        # 5. Amplitude-aligned ReMAP_v2_Hybrid (50% Deep DualTarget + 35% Analytical PhysMOS + 15% MAS Transfer)
        sd_dl = float(np.std(fz["PhysFiLM_DualTarget"])) + 1e-6
        sd_an = float(np.std(p_ana)) + 1e-6
        sd_ms = float(np.std(fz["ReMAP_MAS_Transfer"])) + 1e-6
        fz["ReMAP_v2_Hybrid"] = (
            0.50 * fz["PhysFiLM_DualTarget"]
            + 0.35 * (p_ana * (sd_dl / sd_an))
            + 0.15 * (fz["ReMAP_MAS_Transfer"] * (sd_dl / sd_ms))
        )
        pcounts["ReMAP_v2_Hybrid"] = n_p

        for k in MODEL_KEYS:
            if k not in ("Raw_SEAS5", "BC_SEAS5", "QM_SEAS5"):
                fmm[k] = tf_o.from_sqrt_std(fz[k], m_ev)
                fabs[k] = tf_o.to_abs_anom(fmm[k], m_ev)
                fspi[k] = tf_o.to_spi(fmm[k], m_ev)
                ffrac[k] = tf_o.to_frac_anom(fmm[k], m_ev)
            for sp in ("z", "mm", "abs", "spi", "frac"):
                arr = {"z": fz, "mm": fmm, "abs": fabs, "spi": fspi, "frac": ffrac}[sp][k]
                oof[k][sp].append(arr)

        obs_store["z"].append(pack["y_sqstd"][ev_m])
        obs_store["mm"].append(obs_v[ev_m])
        obs_store["abs"].append(tf_o.to_abs_anom(obs_v[ev_m], m_ev))
        obs_store["spi"].append(tf_o.to_spi(obs_v[ev_m], m_ev))
        obs_store["frac"].append(tf_o.to_frac_anom(obs_v[ev_m], m_ev))
        obs_store["clim_mm"].append(tf_o.clim_mm[m_ev - 1])
        obs_store["seas_mm"].append(ec_v[ev_m])
        obs_store["m"].append(m_ev)
        obs_store["y"].append(dates[ev_m].year.values)
        obs_store["fold"].append(np.full(len(m_ev), fi, dtype=np.int32))
        fold_configs.append({
            "fold": fname,
            "mas_best_spec": list(mas_res["best_spec"]),
            "stacking_penalty": stk_res["best_penalty"],
            "mas_vs_stack_blend": blend_w,
        })
        del pack
        gc.collect()

    obs_cat = {k: np.concatenate(v, axis=0) for k, v in obs_store.items()}
    mod_cat = {m: {k: np.concatenate(v, axis=0) for k, v in d.items()} for m, d in oof.items()}

    windows = {
        "full_4fold_128m_2014_2024": np.ones(len(obs_cat["m"]), dtype=bool),
        "blind_test_21m_2023_2024": obs_cat["fold"] == 3,
    }
    res_lead = {"lead": lead, "params": pcounts, "fold_configs": fold_configs, "windows": {}, "regions_128m": {}}

    for wname, wmask in windows.items():
        _, ref_acc_z_s = compute_full_metric_block(
            mod_cat["Raw_SEAS5"]["z"][wmask], mod_cat["Raw_SEAS5"]["mm"][wmask],
            mod_cat["Raw_SEAS5"]["abs"][wmask], mod_cat["Raw_SEAS5"]["spi"][wmask], mod_cat["Raw_SEAS5"]["frac"][wmask],
            obs_cat["z"][wmask], obs_cat["mm"][wmask], obs_cat["abs"][wmask], obs_cat["spi"][wmask], obs_cat["frac"][wmask],
            obs_cat["clim_mm"][wmask], obs_cat["seas_mm"][wmask], obs_cat["m"][wmask], obs_cat["y"][wmask], w, valid_mask,
        )
        wres = {}
        for k in MODEL_KEYS:
            blk, _ = compute_full_metric_block(
                mod_cat[k]["z"][wmask], mod_cat[k]["mm"][wmask],
                mod_cat[k]["abs"][wmask], mod_cat[k]["spi"][wmask], mod_cat[k]["frac"][wmask],
                obs_cat["z"][wmask], obs_cat["mm"][wmask], obs_cat["abs"][wmask], obs_cat["spi"][wmask], obs_cat["frac"][wmask],
                obs_cat["clim_mm"][wmask], obs_cat["seas_mm"][wmask], obs_cat["m"][wmask], obs_cat["y"][wmask], w, valid_mask,
                ref_acc_z_s=None if k == "Raw_SEAS5" else ref_acc_z_s,
            )
            wres[k] = blk
        res_lead["windows"][wname] = wres

    # Regional breakdown on full 128m OOS
    regions = define_region_masks(china_lats, china_lons, valid_mask)
    for rname, rmask in regions.items():
        rw = w[rmask] / w[rmask].sum()
        reg_row = {}
        for k in ("Raw_SEAS5", "ReMAP_Legacy_Fixed", "PhysFiLM_DualTarget", "ReMAP_v2_Hybrid"):
            pz_r = mod_cat[k]["z"][:, rmask]
            oz_r = obs_cat["z"][:, rmask]
            pm_r = mod_cat[k]["mm"][:, rmask]
            om_r = obs_cat["mm"][:, rmask]
            reg_row[k] = {
                "dACC": float(np.mean(weighted_spatial_acc_series(pz_r, oz_r, rw))),
                "dTCC": float(gridwise_tcc(pz_r, oz_r, rw)[1]),
                "RMSE_mm": float(np.sqrt(np.mean(np.sum(rw[None, :] * (pm_r - om_r) ** 2, axis=1)))),
            }
        res_lead["regions_128m"][rname] = reg_row

    np.savez_compressed(
        exp_dir / f"lead{lead}_predictions.npz",
        months=obs_cat["m"], years=obs_cat["y"], folds=obs_cat["fold"],
        valid_mask=valid_mask, china_lats=china_lats, china_lons=china_lons,
        obs_mm=obs_cat["mm"].astype(np.float32), obs_z=obs_cat["z"].astype(np.float32),
        **{f"z_{k}": mod_cat[k]["z"].astype(np.float32) for k in MODEL_KEYS},
        **{f"mm_{k}": mod_cat[k]["mm"].astype(np.float32) for k in MODEL_KEYS},
    )

    full_w = res_lead["windows"]["full_4fold_128m_2014_2024"]
    blind_w = res_lead["windows"]["blind_test_21m_2023_2024"]
    print(f"\n=== LEAD {lead} SUMMARY ({time.time() - t0:.1f}s) ===", flush=True)
    for k in MODEL_KEYS:
        fb = full_w[k]
        bb = blind_w[k]
        p_s = f"p={fb['sig_dACC_vs_seas5']['wilcoxon_p']:.4f}" if "sig_dACC_vs_seas5" in fb else "        "
        print(
            f"  {k:22s} | 128m dACC={fb['dACC_sq']:+.4f} ({p_s}) RMSE={fb['rmse_mm']:5.2f} MSESS={fb['msess_mm_vs_clim']:+.3f} "
            f"JJA={fb['seasonal_dACC']['JJA']:+.4f} DJF={fb['seasonal_dACC']['DJF']:+.4f} | "
            f"21m dACC={bb['dACC_sq']:+.4f} RMSE={bb['rmse_mm']:5.2f}",
            flush=True,
        )
    (exp_dir / f"lead{lead}_result.json").write_text(json.dumps(res_lead, indent=2), encoding="utf-8")
    return res_lead


def _lead_worker(args: tuple[int, str, bool]) -> tuple[int, dict]:
    lead, exp_dir_str, force = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    exp_dir = Path(exp_dir_str)
    res_json = exp_dir / f"lead{lead}_result.json"
    npz_path = exp_dir / f"lead{lead}_predictions.npz"
    if (not force) and res_json.exists() and npz_path.exists():
        print(f"=== LEAD {lead}: loaded cached {res_json.name} ===", flush=True)
        return lead, json.loads(res_json.read_text(encoding="utf-8"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return lead, run_lead(lead, device, exp_dir)


def main():
    parser = argparse.ArgumentParser(description="Multi-lead ReMAP evaluation")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent lead processes (default: 3)")
    parser.add_argument("--force", action="store_true", help="Re-run leads even if lead*_result.json exists")
    args = parser.parse_args()

    t0 = time.time()
    n_workers = max(1, min(args.workers, 6))
    print(f"=== ReMAP v2 Multi-Lead (L0-L5) Leak-Free Training & Evaluation (workers={n_workers}, cuda={torch.cuda.is_available()}) ===", flush=True)
    build_raw_cache(force=False)
    exp_dir = paths.get_exp_dir("remap_v2_multilead_4fold")

    if n_workers == 1:
        lead_pairs = [_lead_worker((lead, str(exp_dir), args.force)) for lead in range(6)]
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            lead_pairs = list(ex.map(_lead_worker, [(lead, str(exp_dir), args.force) for lead in range(6)]))

    all_leads = {f"lead_{lead}": res for lead, res in sorted(lead_pairs)}

    # Compute macro averages across Leads 0-5 and Leads 1-5
    macro_summary = {}
    for wname in ("full_4fold_128m_2014_2024", "blind_test_21m_2023_2024"):
        macro_summary[wname] = {}
        for k in MODEL_KEYS:
            daccs = [all_leads[f"lead_{l}"]["windows"][wname][k]["dACC_sq"] for l in range(6)]
            rmses = [all_leads[f"lead_{l}"]["windows"][wname][k]["rmse_mm"] for l in range(6)]
            jjas = [all_leads[f"lead_{l}"]["windows"][wname][k]["seasonal_dACC"]["JJA"] for l in range(6)]
            djfs = [all_leads[f"lead_{l}"]["windows"][wname][k]["seasonal_dACC"]["DJF"] for l in range(6)]
            macro_summary[wname][k] = {
                "macro_L0_5_dACC": float(np.mean(daccs)),
                "macro_L1_5_dACC": float(np.mean(daccs[1:])),
                "macro_L0_5_RMSE_mm": float(np.mean(rmses)),
                "macro_L1_5_JJA_dACC": float(np.mean(jjas[1:])),
                "macro_L1_5_DJF_dACC": float(np.mean(djfs[1:])),
            }

    report = {"macro_summary": macro_summary, "leads": all_leads}
    (exp_dir / "remap_v2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== MACRO L0-5 & L1-5 SUMMARY (128m OOS 2014-2024.09) ===", flush=True)
    for k in MODEL_KEYS:
        m = macro_summary["full_4fold_128m_2014_2024"][k]
        print(
            f"  {k:22s} | L0-5 dACC={m['macro_L0_5_dACC']:+.4f} | L1-5 dACC={m['macro_L1_5_dACC']:+.4f} | "
            f"L0-5 RMSE={m['macro_L0_5_RMSE_mm']:5.2f}mm | L1-5 JJA={m['macro_L1_5_JJA_dACC']:+.4f} | L1-5 DJF={m['macro_L1_5_DJF_dACC']:+.4f}",
            flush=True,
        )
    print(f"\nCompleted all 6 leads in {time.time() - t0:.1f}s -> {exp_dir}", flush=True)


if __name__ == "__main__":
    main()
