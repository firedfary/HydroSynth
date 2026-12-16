"""Round 11: Systematic 10-Variable Atmospheric & Oceanic Predictor Importance / LOVO Ablation
across all 4 Expanding OOS Folds (128 months, 2014-2024.09), stratified by Season & China Region.

Precomputes fold-level transforms/features once per fold so all 17 4-fold runs execute cleanly and fast.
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
    gridwise_tcc,
    paired_significance,
    weighted_spatial_acc_series,
)
from audit_lead1_baseline import define_regions
from features_and_ocean import build_atm_features, build_ocean_features, build_season_features, deseasonalize_field
from lead1_flagship_models import CHINA_X0, CHINA_X1, CHINA_Y0, CHINA_Y1
from exp05a_seasonal_and_temporal_filter import ensure_atm_l2_cache
from exp05b_flagship_deep_cv import CANONICAL_OCEAN_10, build_eof_grid
from exp07b_final_arch_verify_3fold import PhysFiLMNetFinal, train_final_gpu

ATM_NAMES = ("tp", "h200", "h500", "slp", "t2m", "t850", "u200", "u850", "v200", "v850")
CLEAN_8_IDS = [0, 1, 2, 3, 5, 6, 7, 9]
ALL_10_IDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def precompute_fold_cache(
    obs_mm, seas5_mm, atm_l1, atm_l0, atm_l2, fcst_sst_l1, fcst_sst_l0,
    ersst_lags, ersst_lats, ersst_lons, valid_mask, dates, months, tr_m, ev_m,
):
    """Precompute all 10 atmospheric channels, wide PCs per variable, local channels, and ocean features once per fold."""
    obs_v = obs_mm[:, valid_mask]
    seas5_v = seas5_mm[:, valid_mask]
    tf_o = PrecipitationTransforms(obs_mm, months, valid_mask, tr_m)
    tf_s = PrecipitationTransforms(seas5_mm, months, valid_mask, tr_m)
    y_sqstd = tf_o.to_sqrt_std(obs_v, months).astype(np.float32)
    s_sqstd = tf_s.to_sqrt_std(seas5_v, months).astype(np.float32)

    atm_f = build_atm_features(atm_l1, atm_l0, months, tr_m, detrend=False)
    a2 = atm_l2.astype(np.float32).copy()
    a2[:, 0] = np.sqrt(np.maximum(a2[:, 0], 0.0))
    anom_l2 = np.empty_like(a2)
    for c in range(a2.shape[1]):
        anom_l2[:, c] = deseasonalize_field(a2[:, c], months, tr_m, detrend=False, standardize=True, min_std=1e-2)
    anom_l2 = np.clip(anom_l2, -4.0, 4.0)
    anom_lp = (0.20 * atm_f["anom_l0"] + 0.55 * atm_f["anom_l1"] + 0.25 * anom_l2).astype(np.float32)

    # 4-deg wide atmospheric arrays (T, 10, 22, 37)
    xw_l1_4 = F.avg_pool2d(torch.from_numpy(atm_f["anom_l1"]), kernel_size=4, stride=4).numpy()
    xw_lp_4 = F.avg_pool2d(torch.from_numpy(anom_lp), kernel_size=4, stride=4).numpy()

    T = len(dates)
    wm = valid_mask.astype(np.float64)
    den3 = np.maximum(gaussian_filter(wm, sigma=3.0), 1e-6)
    den7 = np.maximum(gaussian_filter(wm, sigma=7.0), 1e-6)
    tp_g = np.zeros((T, 120, 140), dtype=np.float64)
    tp_g[:, valid_mask] = s_sqstd
    lp_tp_120 = F.interpolate(
        torch.from_numpy(anom_lp[:, 0:1, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]),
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
    tp_local = np.stack([tp_g, lp_tp_g, tp_sm3, tp_sm7, tp_dy, tp_dx, lp_sm3], axis=1).astype(np.float32)

    # Local smoothed circulation channels per variable id in {2, 3, 6, 7, 9}
    circ_map = {}
    for cid in (2, 3, 6, 7, 9):
        arr = F.interpolate(
            torch.from_numpy(anom_lp[:, cid : cid + 1, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]),
            size=(120, 140), mode="bilinear", align_corners=False,
        ).numpy()[:, 0]
        for t in range(T):
            arr[t] = gaussian_filter(arr[t], sigma=3.5)
        circ_map[cid] = arr[:, None, :, :].astype(np.float32)

    # Wide PCs per variable (6 PCs each for {0, 2, 3, 7, 9})
    wide_pcs_map = {}
    for vc in (0, 2, 3, 7, 9):
        Xw = anom_lp[:, vc, ::2, ::2].reshape(T, -1).astype(np.float64)
        Xw = Xw - Xw[tr_m].mean(0, keepdims=True)
        pw = PCA(n_components=6, svd_solver="randomized", random_state=42).fit(Xw[tr_m])
        zw = pw.transform(Xw)
        wide_pcs_map[vc] = (zw / (zw[tr_m].std(0, keepdims=True) + 1e-6)).astype(np.float32)

    ocean_f = build_ocean_features(ersst_lags, ersst_lats, ersst_lons, fcst_sst_l1, fcst_sst_l0, months, tr_m, detrend=True)
    onames = ocean_f["ocean_index_names"]
    o_idx10 = ocean_f["ocean_indices"][:, [onames.index(p) for p in CANONICAL_OCEAN_10]].astype(np.float32)
    seas_cyc = build_season_features(months)
    y_sqstd_grid = np.zeros((T, 1, 120, 140), dtype=np.float32)
    y_sqstd_grid[:, 0, valid_mask] = y_sqstd

    # Precompute Warm/Cold training EOF bases
    eof_warm = build_eof_grid(y_sqstd[tr_m & np.isin(months, [4, 5, 6, 7, 8, 9])], valid_mask, k=16)
    eof_cold = build_eof_grid(y_sqstd[tr_m & np.isin(months, [10, 11, 12, 1, 2, 3])], valid_mask, k=16)

    return {
        "tr_m": tr_m, "ev_m": ev_m, "m_ev": months[ev_m],
        "tf_o": tf_o, "y_sqstd": y_sqstd, "y_sqstd_grid": y_sqstd_grid,
        "xw_l1_4": xw_l1_4, "xw_lp_4": xw_lp_4,
        "tp_local": tp_local, "circ_map": circ_map, "wide_pcs_map": wide_pcs_map,
        "ocean_idx": o_idx10, "season": seas_cyc,
        "eof_warm": eof_warm, "eof_cold": eof_cold,
    }


def eval_subset_4fold(
    name: str,
    active_atm_ids: list[int],
    use_ocean: bool,
    fold_caches: list[dict],
    months: np.ndarray,
    dates: pd.DatetimeIndex,
    obs_mm: np.ndarray,
    valid_mask: np.ndarray,
    china_lats: np.ndarray,
    china_lons: np.ndarray,
    w: np.ndarray,
    w_flat_t: torch.Tensor,
    valid_flat_t: torch.Tensor,
    device: torch.device,
    seeds=(42, 43, 44, 45, 46),
):
    obs_v = obs_mm[:, valid_mask]
    oof_z, oof_mm, oof_obs_z, oof_obs_mm, oof_clim_mm, oof_m = [], [], [], [], [], []

    for fc in fold_caches:
        tr_m, ev_m, m_ev = fc["tr_m"], fc["ev_m"], fc["m_ev"]
        tf_o = fc["tf_o"]
        xw_4deg = np.concatenate([fc["xw_l1_4"][:, active_atm_ids], fc["xw_lp_4"][:, active_atm_ids]], axis=1)
        pca_vars = [vc for vc in (0, 2, 3, 7, 9) if vc in active_atm_ids]
        if pca_vars:
            xe_wide = np.concatenate([fc["wide_pcs_map"][vc] for vc in pca_vars], axis=1)
        else:
            xe_wide = np.zeros((len(dates), 1), dtype=np.float32)

        def _xl(cids):
            parts = [fc["tp_local"]] if 0 in active_atm_ids else []
            for c in cids:
                if c in active_atm_ids:
                    parts.append(fc["circ_map"][c])
            if not parts:
                return np.zeros((len(dates), 1, 120, 140), dtype=np.float32)
            return np.concatenate(parts, axis=1)

        xl_warm = _xl([2, 3, 6, 7, 9])
        xl_cold = _xl([3, 7, 9])
        oc_feat = fc["ocean_idx"]
        seas = fc["season"]
        y_g = fc["y_sqstd_grid"]

        out = np.zeros((int(ev_m.sum()), 120, 140), dtype=np.float32)
        regime_specs = [
            ([4, 5, 6, 7, 8, 9], xl_warm, fc["eof_warm"], 0.8, 1.5, 2.0, 1.2),
            ([10, 11, 12, 1, 2, 3], xl_cold, fc["eof_cold"], 1.5, 4.5, 5.0, 2.0),
        ]
        for s_months, xl_reg, eof_s, wd_b, wd_w, wd_o, reg_w in regime_specs:
            s_tr = np.flatnonzero(tr_m & np.isin(months, s_months))
            s_ev_g = np.flatnonzero(ev_m & np.isin(months, s_months))
            s_ev_l = np.isin(m_ev, s_months)
            if len(s_ev_g) == 0:
                continue
            ps, _ = train_final_gpu(
                lambda: PhysFiLMNetFinal(
                    xw_4deg.shape[1], xe_wide.shape[1], xl_reg.shape[1], eof_s,
                    ocean_dim=oc_feat.shape[1], use_wide=True,
                    use_ocean_film=use_ocean, use_mos=True, dropout=0.45, cond_drop=0.25,
                ),
                xw_4deg[s_tr], xe_wide[s_tr], xl_reg[s_tr], seas[s_tr], oc_feat[s_tr], y_g[s_tr],
                xw_4deg[s_ev_g], xe_wide[s_ev_g], xl_reg[s_ev_g], seas[s_ev_g], oc_feat[s_ev_g],
                w_flat_t, valid_flat_t, device,
                seeds=seeds, epochs=40, batch_size=24, lr=1.0e-3,
                wd_base=wd_b, wd_wide=wd_w, wd_ocean=wd_o, noise_std=0.22, mixup_prob=0.35, reg_weight=reg_w,
            )
            out[s_ev_l] = ps

        pz = out[:, valid_mask]
        pmm = tf_o.from_sqrt_std(pz, m_ev)
        oof_z.append(pz)
        oof_mm.append(pmm)
        oof_obs_z.append(fc["y_sqstd"][ev_m])
        oof_obs_mm.append(obs_v[ev_m])
        oof_clim_mm.append(tf_o.clim_mm[m_ev - 1])
        oof_m.append(m_ev)

    pz = np.concatenate(oof_z, axis=0)
    pmm = np.concatenate(oof_mm, axis=0)
    oz = np.concatenate(oof_obs_z, axis=0)
    omm = np.concatenate(oof_obs_mm, axis=0)
    cmm = np.concatenate(oof_clim_mm, axis=0)
    mc = np.concatenate(oof_m, axis=0)

    acc_s = weighted_spatial_acc_series(pz, oz, w)
    _, d_tcc, _ = gridwise_tcc(pz, oz, w)
    rmse_v = float(np.sqrt(np.mean(np.sum(w[None, :] * (pmm - omm) ** 2, axis=1))))
    mse_clim = float(np.mean(np.sum(w[None, :] * (cmm - omm) ** 2, axis=1)))
    msess_mm = float(1.0 - (rmse_v ** 2) / max(mse_clim, 1e-12))

    wm = np.isin(mc, [5, 6, 7, 8, 9])
    cm = np.isin(mc, [11, 12, 1, 2, 3])
    regions = define_regions(china_lats, china_lons, valid_mask)
    reg_acc = {}
    for rname, rmask in regions.items():
        rw = w[rmask] / w[rmask].sum()
        reg_acc[rname] = float(np.mean(weighted_spatial_acc_series(pz[:, rmask], oz[:, rmask], rw)))

    return {
        "name": name,
        "atm_vars": [ATM_NAMES[i] for i in active_atm_ids],
        "use_ocean": use_ocean,
        "dACC_sq": float(np.mean(acc_s)),
        "dTCC_sq": float(d_tcc),
        "rmse_mm": rmse_v,
        "msess_mm": msess_mm,
        "mjjas_dACC": float(np.mean(acc_s[wm])),
        "ndjfm_dACC": float(np.mean(acc_s[cm])),
        "regions_dACC": reg_acc,
        "_acc_series": acc_s,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== ROUND 11: 10-VARIABLE FEATURE IMPORTANCE & REGIONAL ATTRIBUTION on {device} ===", flush=True)

    paths = SubprojectPaths(__file__).ensure_dirs()
    raw_dir = paths.cache_dir / "lead1_raw_v1"
    exp_dir = paths.get_exp_dir("exp11_variable_importance")

    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    dates = pd.DatetimeIndex(manifest["dates"])
    months = np.asarray(dates.month)
    valid_mask = np.load(raw_dir / "valid_mask.npy")
    china_lats = np.load(raw_dir / "china_lats.npy")
    china_lons = np.load(raw_dir / "china_lons.npy")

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

    w = compute_area_weights(china_lats, valid_mask)
    w_flat_t = torch.from_numpy(w.astype(np.float32)).to(device)
    valid_flat_t = torch.from_numpy(valid_mask.reshape(-1)).to(device)

    folds = [
        ("F1_2014_2016", "2013-12-01", "2014-01-01", "2016-12-01"),
        ("F2_2017_2019", "2016-12-01", "2017-01-01", "2019-12-01"),
        ("F3_2020_2022", "2019-12-01", "2020-01-01", "2022-12-01"),
        ("F4_2023_2024_BLIND", "2022-12-01", "2023-01-01", "2024-09-01"),
    ]

    print("Precomputing 4-fold caches...", flush=True)
    fold_caches = []
    for fname, tr_end, ev_start, ev_end in folds:
        tr_m = np.asarray(dates <= tr_end)
        ev_m = np.asarray((dates >= ev_start) & (dates <= ev_end))
        fold_caches.append(
            precompute_fold_cache(
                obs_mm, seas5_mm, atm_l1, atm_l0, atm_l2, fcst_sst_l1, fcst_sst_l0,
                ersst_lags, ersst_lats, ersst_lons, valid_mask, dates, months, tr_m, ev_m,
            )
        )
    print(f"Fold caches ready in {time.time() - t0:.1f}s.", flush=True)

    configs = [
        ("Clean8_Full", CLEAN_8_IDS, True),
        ("All10_Full", ALL_10_IDS, True),
        ("Clean8_NoOcean", CLEAN_8_IDS, False),
    ]
    for i, vname in enumerate(ATM_NAMES):
        configs.append((f"All10_drop_{vname}", [j for j in ALL_10_IDS if j != i], True))
    configs.extend([
        ("Clean8_drop_tp", [c for c in CLEAN_8_IDS if c != 0], True),
        ("Clean8_drop_UpperJet_h200_u200", [c for c in CLEAN_8_IDS if c not in (1, 6)], True),
        ("Clean8_drop_MidCirc_h500_slp", [c for c in CLEAN_8_IDS if c not in (2, 3)], True),
        ("Clean8_drop_LowMoist_t850_u850_v850", [c for c in CLEAN_8_IDS if c not in (5, 7, 9)], True),
    ])

    results = {}
    for cname, aids, u_oc in configs:
        tc = time.time()
        res = eval_subset_4fold(
            cname, aids, u_oc, fold_caches, months, dates, obs_mm, valid_mask,
            china_lats, china_lons, w, w_flat_t, valid_flat_t, device, seeds=(42, 43, 44, 45, 46),
        )
        results[cname] = res
        print(
            f"  {cname:36s} | dACC={res['dACC_sq']:.4f} dTCC={res['dTCC_sq']:.4f} RMSE={res['rmse_mm']:.2f} "
            f"MJJAS={res['mjjas_dACC']:.4f} NDJFM={res['ndjfm_dACC']:.4f} ({time.time()-tc:.1f}s)",
            flush=True,
        )

    years_128 = np.concatenate([dates[(dates >= s) & (dates <= e)].year.values for _, _, s, e in folds])
    clean_out = {}
    for cname, res in results.items():
        ref_key = "All10_Full" if cname.startswith("All10_drop_") else "Clean8_Full"
        ref = results[ref_key]
        d_acc = res["dACC_sq"] - ref["dACC_sq"]
        d_mj = res["mjjas_dACC"] - ref["mjjas_dACC"]
        d_nd = res["ndjfm_dACC"] - ref["ndjfm_dACC"]
        d_reg = {r: res["regions_dACC"][r] - ref["regions_dACC"][r] for r in res["regions_dACC"]}
        sig = paired_significance(ref["_acc_series"], res["_acc_series"], years_128) if cname != ref_key else None
        clean_out[cname] = {k: v for k, v in res.items() if k != "_acc_series"}
        clean_out[cname]["delta_vs_ref"] = {
            "ref": ref_key,
            "dACC_drop": -d_acc,
            "dTCC_drop": ref["dTCC_sq"] - res["dTCC_sq"],
            "mjjas_drop": -d_mj,
            "ndjfm_drop": -d_nd,
            "regions_drop": {r: -v for r, v in d_reg.items()},
            "sig": sig,
        }

    (exp_dir / "exp11_variable_importance.json").write_text(json.dumps(clean_out, indent=2), encoding="utf-8")
    print(f"\nEXP11 COMPLETE in {time.time() - t0:.1f}s. Saved to {exp_dir}", flush=True)


if __name__ == "__main__":
    main()
