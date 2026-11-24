"""Round 5: Fast, Ultra-Compact (~10k-18k param) Deep Learning & Strict Ablation Suite
across 3-Fold Expanding OOS Hindcast (2014-2022, 107 months, 9 years, 5 seeds/fold, ZERO-PEEK EMA!).

Tests BOTH `sqrt_std` and `sqrt_anom` targets and isolates every architectural contribution:
  - Raw SEAS5 / BC-SEAS5 / QM-SEAS5 baselines
  - N1_Nano_Wide_Pure          : Pure End-to-End Neural Net (NO MOS, NO Ocean, Wide 4-deg + EOF Head)
  - N2_Nano_OceanFiLM_Pure     : Pure End-to-End Neural Net + Ocean/dSST FiLM (NO MOS!)
  - N3_Nano_PhysFiLM_Unified   : Unified 12-month PhysFiLM (SmoothMOS + Wide + Ocean-FiLM + EOF)
  - N4_Nano_PhysFiLM_WC_Narrow : Warm/Cold Ablation — Narrow China domain only
  - N5_Nano_PhysFiLM_WC_NoOcean: Warm/Cold Ablation — Wide domain, NO Ocean-FiLM
  - N6_Nano_PhysFiLM_WC_Full   : FLAGSHIP Deep Model — Warm/Cold Wide + Ocean/dSST FiLM + SmoothMOS + EOF
  - N7_Nano_PhysFiLM_WC_sqanom : FLAGSHIP Deep Model trained in unstandardized sqrt_anom space!
  - N8_Analytical_PhysMOS_WC   : Analytical Warm/Cold Physical MOS (sqrt_anom + sqrt_std)
  - N9_Flagship_Hybrid_Ens     : Calibrated Ensemble of Deep Flagship (N6+N7) + Analytical PhysMOS (N8)
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.paths import SubprojectPaths
from metrics_and_targets import (
    PrecipitationTransforms,
    compute_area_weights,
    equal_amplitude_csi,
    gridwise_tcc,
    paired_significance,
    weighted_spatial_acc_series,
)
from lead1_nano_models import NanoPhysFiLMNet
from exp05a_seasonal_and_temporal_filter import ensure_atm_l2_cache, fit_global_tele_regime, fit_locmos_regime
from exp05b_flagship_deep_cv import build_eof_grid, build_fold_tensors, set_seed


def train_nano_ema(
    model_fn,
    x_wide_4deg: np.ndarray,
    x_local_120: np.ndarray,
    season: np.ndarray,
    ocean_feat: np.ndarray,
    y_grid: np.ndarray,
    tr_idx: np.ndarray,
    ev_idx: np.ndarray,
    w_flat_t: torch.Tensor,
    valid_flat_t: torch.Tensor,
    device: torch.device,
    seeds=(42, 43, 44, 45, 46),
    epochs: int = 55,
    batch_size: int = 24,
    lr: float = 1.5e-3,
    weight_decay: float = 0.25,
    noise_std: float = 0.18,
    mixup_prob: float = 0.35,
    reg_weight: float = 0.35,
):
    """Pure area-weighted MSE + heavy L2 + spatial smoothness + Cosine+EMA (ZERO val/test peeking!)."""
    ds = TensorDataset(
        torch.from_numpy(x_wide_4deg[tr_idx]),
        torch.from_numpy(x_local_120[tr_idx]),
        torch.from_numpy(season[tr_idx]),
        torch.from_numpy(ocean_feat[tr_idx]),
        torch.from_numpy(y_grid[tr_idx]),
    )
    ev_t = [
        torch.from_numpy(arr[ev_idx]).to(device)
        for arr in (x_wide_4deg, x_local_120, season, ocean_feat)
    ]

    preds = []
    n_params = 0
    bs = min(batch_size, max(8, len(tr_idx) // 4))

    for seed in seeds:
        set_seed(seed)
        model = model_fn().to(device)
        n_params = sum(p.numel() for p in model.parameters())
        ema = copy.deepcopy(model).to(device)
        ema_decay = 0.94

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True)

        for ep in range(epochs):
            model.train()
            for xw, xl, s, of, y in loader:
                xw, xl, s, of, y = [t.to(device) for t in (xw, xl, s, of, y)]
                if noise_std > 0:
                    xw = xw + noise_std * torch.randn_like(xw)
                    xl = xl + (noise_std * 0.6) * torch.randn_like(xl)
                    of = of + noise_std * torch.randn_like(of)
                if mixup_prob > 0 and torch.rand(1).item() < mixup_prob:
                    lam = float(np.random.beta(0.4, 0.4))
                    perm = torch.randperm(xw.shape[0], device=device)
                    xw = lam * xw + (1.0 - lam) * xw[perm]
                    xl = lam * xl + (1.0 - lam) * xl[perm]
                    s = lam * s + (1.0 - lam) * s[perm]
                    of = lam * of + (1.0 - lam) * of[perm]
                    y = lam * y + (1.0 - lam) * y[perm]

                opt.zero_grad(set_to_none=True)
                pred = model(xw, xl, s, of)
                p = pred[:, 0].reshape(pred.shape[0], -1)[:, valid_flat_t]
                yt = y[:, 0].reshape(y.shape[0], -1)[:, valid_flat_t]
                loss = torch.sum(w_flat_t[None, :] * (p - yt).pow(2), dim=1).mean()
                loss = loss + reg_weight * model.regularization_loss()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)
            sched.step()

        ema.eval()
        with torch.no_grad():
            preds.append(ema(*ev_t)[:, 0].cpu().numpy())

    return np.mean(preds, axis=0), n_params


def run_analytical_mos_target(pack: dict, y_target: np.ndarray, tr_m: np.ndarray, ev_m: np.ndarray, months: np.ndarray, valid_mask: np.ndarray):
    xl_v = pack["x_local_120"][:, :, valid_mask].astype(np.float64)
    f_tp_both = xl_v[:, [0, 2, 3, 4, 5, 1, 6], :]
    f_circ_lp = xl_v[:, 12:17, :]
    X_w = pack["X_wide_lp"].astype(np.float64)
    X_oc = pack["ocean_idx"].astype(np.float64)
    y_t = y_target.astype(np.float64)

    pred_ev = np.zeros((int(ev_m.sum()), y_t.shape[1]), dtype=np.float64)
    m_ev = months[ev_m]

    # Warm (Apr-Sep)
    w_tr = tr_m & np.isin(months, [4, 5, 6, 7, 8, 9])
    w_ev_l = np.isin(m_ev, [4, 5, 6, 7, 8, 9])
    w_ev_g = ev_m & np.isin(months, [4, 5, 6, 7, 8, 9])
    if w_ev_l.any():
        fw = np.concatenate([f_tp_both, f_circ_lp], axis=1)
        p_loc = fit_locmos_regime(fw[w_tr], y_t[w_tr], fw[w_ev_g], valid_mask, reg_alpha=12.0, sm_sig=3.5)
        p_wide = fit_global_tele_regime(X_w[w_tr], y_t[w_tr], X_w[w_ev_g], valid_mask, reg_alpha=18.0, sm_sig=3.5)
        p_oc = fit_global_tele_regime(X_oc[w_tr], y_t[w_tr], X_oc[w_ev_g], valid_mask, reg_alpha=15.0, sm_sig=4.0)
        pred_ev[w_ev_l] = 0.45 * p_loc + 0.35 * p_wide + 0.20 * p_oc

    # Cold (Oct-Mar)
    c_tr = tr_m & np.isin(months, [10, 11, 12, 1, 2, 3])
    c_ev_l = np.isin(m_ev, [10, 11, 12, 1, 2, 3])
    c_ev_g = ev_m & np.isin(months, [10, 11, 12, 1, 2, 3])
    if c_ev_l.any():
        p_loc = fit_locmos_regime(f_tp_both[c_tr], y_t[c_tr], f_tp_both[c_ev_g], valid_mask, reg_alpha=6.0, sm_sig=3.0)
        fc = np.concatenate([f_tp_both, f_circ_lp[:, [1, 3, 4]]], axis=1)
        p_circ = fit_locmos_regime(fc[c_tr], y_t[c_tr], fc[c_ev_g], valid_mask, reg_alpha=12.0, sm_sig=3.0)
        p_oc = fit_global_tele_regime(X_oc[c_tr], y_t[c_tr], X_oc[c_ev_g], valid_mask, reg_alpha=15.0, sm_sig=4.0)
        pred_ev[c_ev_l] = 0.45 * p_loc + 0.35 * p_circ + 0.20 * p_oc

    return pred_ev


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Round 5 Ultra-Compact Nano-PhysFiLM 3-Fold Expanding CV (5 seeds/fold) on {device}", flush=True)

    paths = SubprojectPaths(__file__).ensure_dirs()
    raw_dir = paths.cache_dir / "lead1_raw_v1"
    exp_dir = paths.get_exp_dir("exp06_nano_physfilm_cv")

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
    w_flat_t = torch.from_numpy(w.astype(np.float32)).to(device)
    valid_flat_t = torch.from_numpy(valid_mask.reshape(-1)).to(device)
    obs_v = obs_mm[:, valid_mask]
    seas5_v = seas5_mm[:, valid_mask]

    folds = [
        ("F1_2014_2016", "2013-12-01", "2014-01-01", "2016-12-01"),
        ("F2_2017_2019", "2016-12-01", "2017-01-01", "2019-12-01"),
        ("F3_2020_2022", "2019-12-01", "2020-01-01", "2022-12-01"),
    ]

    model_keys = [
        "raw_seas5",
        "bc_seas5",
        "N1_Nano_Wide_Pure",
        "N2_Nano_OceanFiLM_Pure",
        "N3_Nano_PhysFiLM_Unified",
        "N4_Nano_PhysFiLM_WC_Narrow",
        "N5_Nano_PhysFiLM_WC_NoOcean",
        "N6_Nano_PhysFiLM_WC_Full",
        "N7_Nano_PhysFiLM_WC_sqanom",
        "N8_Analytical_PhysMOS_WC",
        "N9_Flagship_Hybrid_Ens",
    ]
    oof_z = {k: [] for k in model_keys}
    oof_mm = {k: [] for k in model_keys}
    oof_abs = {k: [] for k in model_keys}
    oof_obs_mm, oof_obs_z, oof_obs_abs, oof_clim_mm, oof_m, oof_y = [], [], [], [], [], []
    param_counts = {}

    for fname, tr_end, ev_start, ev_end in folds:
        tf0 = time.time()
        tr_m = np.asarray(dates <= tr_end)
        ev_m = np.asarray((dates >= ev_start) & (dates <= ev_end))
        pack = build_fold_tensors(
            obs_mm, seas5_mm, atm_l1, atm_l0, atm_l2, fcst_sst_l1, fcst_sst_l0,
            ersst_lags, ersst_lats, ersst_lons, valid_mask, dates, months, tr_m,
        )
        tf_o, tf_s = pack["tf_o"], pack["tf_s"]
        tr_idx = np.flatnonzero(tr_m)
        ev_idx = np.flatnonzero(ev_m)

        # Downsample wide atmosphere to 4-deg synoptic scale (22x37) via smooth average pooling
        xw_4deg = F.avg_pool2d(torch.from_numpy(pack["x_wide"]), kernel_size=4, stride=4).numpy()  # (T, 16, 22, 37)
        xl_120 = pack["x_local_120"]  # (T, 17, 120, 140)
        # Compact 10 canonical physical ocean/dSST indices
        o_feat = pack["ocean_idx"]    # (T, 10)
        seas = pack["season"]

        y_sqstd_g = pack["y_sqstd_grid"]
        y_sqanom_g = np.zeros_like(y_sqstd_g)
        # Scale sqanom by global training SD (~2.0) for well-conditioned gradients
        sqanom_scale = float(np.std(pack["y_sqanom"][tr_m])) + 1e-6
        y_sqanom_g[:, 0, valid_mask] = pack["y_sqanom"] / sqanom_scale

        wide_ch = xw_4deg.shape[1]
        local_ch = xl_120.shape[1]
        oc_dim = o_feat.shape[1]
        eof_all = build_eof_grid(pack["y_sqstd"][tr_m], valid_mask, k=16)

        bc_mm = np.maximum(tf_o.clim_mm[months[ev_m] - 1] + tf_s.to_abs_anom(seas5_v[ev_m], months[ev_m]), 0.0)
        fz = {"raw_seas5": pack["s_sqstd"][ev_m].astype(np.float64), "bc_seas5": tf_o.to_sqrt_std(bc_mm, months[ev_m])}
        fmm = {"raw_seas5": seas5_v[ev_m].astype(np.float64), "bc_seas5": bc_mm}
        fabs = {"raw_seas5": tf_s.to_abs_anom(seas5_v[ev_m], months[ev_m]), "bc_seas5": tf_o.to_abs_anom(bc_mm, months[ev_m])}

        # N1: Pure Wide Neural (no MOS, no Ocean)
        p1, np1 = train_nano_ema(
            lambda: NanoPhysFiLMNet(wide_ch, local_ch, eof_all, oc_dim, use_wide=True, use_ocean_film=False, use_mos_branch=False),
            xw_4deg, xl_120, seas, o_feat, y_sqstd_g, tr_idx, ev_idx, w_flat_t, valid_flat_t, device,
        )
        param_counts["N1_Nano_Wide_Pure"] = np1
        fz["N1_Nano_Wide_Pure"] = p1[:, valid_mask]

        # N2: Pure Wide + Ocean/dSST FiLM Neural (no MOS!)
        p2, np2 = train_nano_ema(
            lambda: NanoPhysFiLMNet(wide_ch, local_ch, eof_all, oc_dim, use_wide=True, use_ocean_film=True, use_mos_branch=False),
            xw_4deg, xl_120, seas, o_feat, y_sqstd_g, tr_idx, ev_idx, w_flat_t, valid_flat_t, device,
        )
        param_counts["N2_Nano_OceanFiLM_Pure"] = np2
        fz["N2_Nano_OceanFiLM_Pure"] = p2[:, valid_mask]

        # N3: Unified PhysFiLM (SmoothMOS + Wide + OceanFiLM + EOF, all 12 months)
        p3, np3 = train_nano_ema(
            lambda: NanoPhysFiLMNet(wide_ch, local_ch, eof_all, oc_dim, use_wide=True, use_ocean_film=True, use_mos_branch=True, season_mod_mos=True),
            xw_4deg, xl_120, seas, o_feat, y_sqstd_g, tr_idx, ev_idx, w_flat_t, valid_flat_t, device,
        )
        param_counts["N3_Nano_PhysFiLM_Unified"] = np3
        fz["N3_Nano_PhysFiLM_Unified"] = p3[:, valid_mask]

        # Helper for Warm (AMJJAS) / Cold (ONDJFM) Nano-PhysFiLM
        def run_wc_nano(use_wide: bool, use_ocean: bool, target_g: np.ndarray, target_v_raw: np.ndarray, is_sqanom: bool = False):
            out = np.zeros((len(ev_idx), 120, 140), dtype=np.float32)
            n_p = 0
            for s_months in ([4, 5, 6, 7, 8, 9], [10, 11, 12, 1, 2, 3]):
                s_tr = np.flatnonzero(tr_m & np.isin(months, s_months))
                s_ev_g = np.flatnonzero(ev_m & np.isin(months, s_months))
                s_ev_l = np.isin(months[ev_idx], s_months)
                if len(s_ev_g) == 0:
                    continue
                eof_s = build_eof_grid(target_v_raw[s_tr], valid_mask, k=14)
                ps, n_p = train_nano_ema(
                    lambda: NanoPhysFiLMNet(
                        wide_ch, local_ch, eof_s, oc_dim, dropout=0.45,
                        use_wide=use_wide, use_ocean_film=use_ocean, use_mos_branch=True, season_mod_mos=False,
                    ),
                    xw_4deg, xl_120, seas, o_feat, target_g, s_tr, s_ev_g, w_flat_t, valid_flat_t, device,
                    seeds=(42, 43, 44, 45, 46), epochs=55, batch_size=20, lr=1.5e-3, weight_decay=0.30,
                    noise_std=0.20, mixup_prob=0.35, reg_weight=0.45,
                )
                out[s_ev_l] = ps
            v = out[:, valid_mask]
            if is_sqanom:
                v_sqanom = v * sqanom_scale
                pmm = tf_o.from_sqrt_anom(v_sqanom, months[ev_m])
                pz = v_sqanom / tf_o.std_sqrt[months[ev_m] - 1]
                return pz, pmm, n_p
            return v, tf_o.from_sqrt_std(v, months[ev_m]), n_p

        fz["N4_Nano_PhysFiLM_WC_Narrow"], fmm["N4_Nano_PhysFiLM_WC_Narrow"], param_counts["N4_Nano_PhysFiLM_WC_Narrow"] = run_wc_nano(False, True, y_sqstd_g, pack["y_sqstd"])
        fz["N5_Nano_PhysFiLM_WC_NoOcean"], fmm["N5_Nano_PhysFiLM_WC_NoOcean"], param_counts["N5_Nano_PhysFiLM_WC_NoOcean"] = run_wc_nano(True, False, y_sqstd_g, pack["y_sqstd"])
        fz["N6_Nano_PhysFiLM_WC_Full"], fmm["N6_Nano_PhysFiLM_WC_Full"], param_counts["N6_Nano_PhysFiLM_WC_Full"] = run_wc_nano(True, True, y_sqstd_g, pack["y_sqstd"])
        fz["N7_Nano_PhysFiLM_WC_sqanom"], fmm["N7_Nano_PhysFiLM_WC_sqanom"], param_counts["N7_Nano_PhysFiLM_WC_sqanom"] = run_wc_nano(True, True, y_sqanom_g, pack["y_sqanom"] / sqanom_scale, is_sqanom=True)

        # N8: Analytical WarmCold PhysMOS (blend of sqrt_std + sqrt_anom)
        p8_std = run_analytical_mos_target(pack, pack["y_sqstd"], tr_m, ev_m, months, valid_mask)
        p8_anom = run_analytical_mos_target(pack, pack["y_sqanom"], tr_m, ev_m, months, valid_mask)
        fz["N8_Analytical_PhysMOS_WC"] = 0.50 * p8_std + 0.50 * (p8_anom / tf_o.std_sqrt[months[ev_m] - 1])
        fmm["N8_Analytical_PhysMOS_WC"] = 0.50 * tf_o.from_sqrt_std(p8_std, months[ev_m]) + 0.50 * tf_o.from_sqrt_anom(p8_anom, months[ev_m])
        param_counts["N8_Analytical_PhysMOS_WC"] = 0

        # N9: Flagship Hybrid Ensemble (50% Deep Flagship N6+N7 + 50% Analytical PhysMOS N8!)
        fz["N9_Flagship_Hybrid_Ens"] = 0.25 * fz["N6_Nano_PhysFiLM_WC_Full"] + 0.25 * fz["N7_Nano_PhysFiLM_WC_sqanom"] + 0.50 * fz["N8_Analytical_PhysMOS_WC"]
        fmm["N9_Flagship_Hybrid_Ens"] = 0.25 * fmm["N6_Nano_PhysFiLM_WC_Full"] + 0.25 * fmm["N7_Nano_PhysFiLM_WC_sqanom"] + 0.50 * fmm["N8_Analytical_PhysMOS_WC"]
        param_counts["N9_Flagship_Hybrid_Ens"] = param_counts["N6_Nano_PhysFiLM_WC_Full"]

        for k in model_keys:
            if k not in fmm:
                fmm[k] = tf_o.from_sqrt_std(fz[k], months[ev_m])
            if k not in fabs:
                fabs[k] = tf_o.to_abs_anom(fmm[k], months[ev_m])
            oof_z[k].append(fz[k])
            oof_mm[k].append(fmm[k])
            oof_abs[k].append(fabs[k])

        oof_obs_mm.append(obs_v[ev_m])
        oof_obs_z.append(pack["y_sqstd"][ev_m])
        oof_obs_abs.append(tf_o.to_abs_anom(obs_v[ev_m], months[ev_m]))
        oof_clim_mm.append(tf_o.clim_mm[months[ev_m] - 1])
        oof_m.append(months[ev_m])
        oof_y.append(dates[ev_m].year.values)
        print(f"  Fold {fname} done in {time.time() - tf0:.1f}s", flush=True)

    obs_mm_c = np.concatenate(oof_obs_mm, axis=0)
    obs_z_c = np.concatenate(oof_obs_z, axis=0)
    obs_abs_c = np.concatenate(oof_obs_abs, axis=0)
    clim_mm_c = np.concatenate(oof_clim_mm, axis=0)
    m_c = np.concatenate(oof_m, axis=0)
    y_c = np.concatenate(oof_y, axis=0)

    mse_clim_mm = float(np.mean(np.sum(w[None, :] * (clim_mm_c - obs_mm_c) ** 2, axis=1)))
    mse_clim_z = float(np.mean(np.sum(w[None, :] * (obs_z_c) ** 2, axis=1)))
    seas_acc_z_s = weighted_spatial_acc_series(np.concatenate(oof_z["raw_seas5"], axis=0), obs_z_c, w)

    print(f"\n=== ROUND 5 POOLED 3-FOLD OOS RESULTS (2014-2022, N={len(m_c)}m, 5 seeds/fold, ZERO-PEEK EMA) ===", flush=True)
    summary = {}
    for k in model_keys:
        pz = np.concatenate(oof_z[k], axis=0)
        pmm = np.concatenate(oof_mm[k], axis=0)
        pabs = np.concatenate(oof_abs[k], axis=0)

        acc_z_s = weighted_spatial_acc_series(pz, obs_z_c, w)
        acc_abs_s = weighted_spatial_acc_series(pabs, obs_abs_c, w)
        d_acc = float(np.mean(acc_z_s))
        _, d_tcc, d_sig = gridwise_tcc(pz, obs_z_c, w)
        mse_z = float(np.mean(np.sum(w[None, :] * (pz - obs_z_c) ** 2, axis=1)))
        d_msess = 1.0 - mse_z / mse_clim_z

        acc_abs = float(np.mean(acc_abs_s))
        _, tcc_abs, _ = gridwise_tcc(pabs, obs_abs_c, w)
        mse_m = float(np.mean(np.sum(w[None, :] * (pmm - obs_mm_c) ** 2, axis=1)))
        rmse_m = float(np.sqrt(mse_m))
        mae_m = float(np.mean(np.sum(w[None, :] * np.abs(pmm - obs_mm_c), axis=1)))
        msess_m = 1.0 - mse_m / mse_clim_mm

        wm = np.isin(m_c, [5, 6, 7, 8, 9])
        jja = np.isin(m_c, [6, 7, 8])
        cm = np.isin(m_c, [11, 12, 1, 2, 3])
        acc_w, acc_jja, acc_c = float(np.mean(acc_z_s[wm])), float(np.mean(acc_z_s[jja])), float(np.mean(acc_z_s[cm]))

        sc = float(np.mean(np.sum(w[None, :] * ((pz * obs_z_c) > 0), axis=1)) * 100.0)
        p_sd = np.std(pz, axis=0, keepdims=True) + 1e-8
        o_sd = np.std(obs_z_c, axis=0, keepdims=True) + 1e-8
        pc = np.where(pz < -0.4307 * p_sd, 0, np.where(pz > 0.4307 * p_sd, 2, 1))
        oc = np.where(obs_z_c < -0.4307 * o_sd, 0, np.where(obs_z_c > 0.4307 * o_sd, 2, 1))
        w2 = np.broadcast_to(w[None, :], pc.shape)
        hits = np.sum(w2 * (pc == oc))
        tot = np.sum(w2)
        exp_h = sum(np.sum(w2 * (pc == c)) * np.sum(w2 * (oc == c)) / tot for c in (0, 1, 2))
        hss3c = float((hits - exp_h) / max(tot - exp_h, 1e-12))
        _, csi_eq = equal_amplitude_csi(pz, obs_z_c, w, pct=90.0)

        sig = paired_significance(acc_z_s, seas_acc_z_s, y_c) if k != "raw_seas5" else None
        p_str = f"p={sig['wilcoxon_p']:.4f}" if sig else "       "

        summary[k] = {
            "params": param_counts.get(k, 0),
            "acc_abs": acc_abs, "tcc_abs": float(tcc_abs),
            "rmse_mm": rmse_m, "mae_mm": mae_m, "msess_mm": msess_m,
            "dACC_sq": d_acc, "dTCC_sq": float(d_tcc), "dSig_sq": float(d_sig), "dMSESS_sq": d_msess,
            "MJJAS": acc_w, "JJA": acc_jja, "NDJFM": acc_c,
            "SC_pct": sc, "HSS3c": hss3c, "CSI_eq": csi_eq,
            "sig_dACC_vs_seas5": sig,
        }
        print(
            f"  {k:28s} ({param_counts.get(k,0)/1e3:4.1f}k) | ACC_abs={acc_abs:.4f} RMSE={rmse_m:.2f} MSESS={msess_m:+.4f} | "
            f"dACC={d_acc:.4f} ({p_str}) dTCC={d_tcc:.4f} dMSESS={d_msess:+.4f} | "
            f"MJJAS={acc_w:.4f} JJA={acc_jja:.4f} NDJFM={acc_c:.4f} | HSS3c={hss3c:.4f} CSI={csi_eq:.4f}",
            flush=True,
        )

    (exp_dir / "nano_3fold_oof.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(
        exp_dir / "oof_predictions.npz",
        months=m_c, years=y_c, obs_mm=obs_mm_c, obs_z=obs_z_c,
        **{f"z_{k}": np.concatenate(oof_z[k], axis=0).astype(np.float32) for k in model_keys},
        **{f"mm_{k}": np.concatenate(oof_mm[k], axis=0).astype(np.float32) for k in model_keys},
    )
    print(f"\nDone in {time.time() - t0:.1f}s. Saved to {exp_dir}", flush=True)


if __name__ == "__main__":
    main()
