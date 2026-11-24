"""Round 4B: Rigorous 3-Fold Expanding OOS Hindcast (2014-2022, 107 months, 9 years!)
comparing Flagship Deep Learning Architectures (PhysFiLM-TUNet & strict ablations)
against Raw SEAS5, BC-SEAS5, Legacy UNet32, and Analytical WarmCold-PhysMOS.

CRITICAL HYGIENE:
- Zero peeking at test/val epochs: uses fixed-schedule Cosine Annealing + EMA ONLY!
- Every transform, EOF basis, climatology, and scaler is refitted strictly on each fold's past training data.
- 2023-01..2024-09 remains 100% blind and untouched for final confirmatory validation!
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
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "U_Net_model"))

from utils.paths import SubprojectPaths
from metrics_and_targets import (
    PrecipitationTransforms,
    compute_area_weights,
    equal_amplitude_csi,
    gridwise_tcc,
    paired_significance,
    weighted_spatial_acc_series,
)
from features_and_ocean import build_atm_features, build_ocean_features, build_season_features, deseasonalize_field
from lead1_flagship_models import CHINA_X0, CHINA_X1, CHINA_Y0, CHINA_Y1, PhysFiLM_TUNet
from exp05a_seasonal_and_temporal_filter import ensure_atm_l2_cache, fit_global_tele_regime, fit_locmos_regime

CANONICAL_OCEAN_10 = [
    "ip_grad_fcstL1", "nino34_fcstL1", "nino34_d5m", "nino12_fcstL1",
    "iobw_fcstL1", "wnp_scs_fcst_tend", "dmi_d5m", "pdo_proxy_obs",
    "kuroshio_obs", "emi_fcst_tend",
]
# 8 clean wide-domain atmospheric variables: tp(0), h200(1), h500(2), slp(3), t850(5), u200(6), u850(7), v850(9)
CLEAN_WIDE_IDS = [0, 1, 2, 3, 5, 6, 7, 9]


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def area_weighted_loss(pred, target, w_flat, valid_flat, w_acc=0.03, reg_term=0.0, reg_weight=0.05):
    """Clean area-weighted Huber/MSE + gentle spatial ACC alignment + spatial smoothness reg."""
    p = pred[:, 0].reshape(pred.shape[0], -1)[:, valid_flat]
    y = target[:, 0].reshape(target.shape[0], -1)[:, valid_flat]
    w = w_flat[None, :]

    # Area-weighted MSE (preserves calibrated conditional expectation & positive MSESS!)
    loss_mse = torch.sum(w * (p - y).pow(2), dim=1).mean()

    if w_acc > 0:
        pm = torch.sum(w * p, dim=1, keepdim=True)
        ym = torch.sum(w * y, dim=1, keepdim=True)
        pa, ya = p - pm, y - ym
        cov = torch.sum(w * pa * ya, dim=1)
        den = torch.sqrt(torch.sum(w * pa * pa, dim=1) * torch.sum(w * ya * ya, dim=1) + 1e-8)
        loss_acc = 1.0 - (cov / den).mean()
    else:
        loss_acc = 0.0

    return loss_mse + w_acc * loss_acc + reg_weight * reg_term


def build_eof_grid(y_tr_v: np.ndarray, valid_mask: np.ndarray, k: int = 20) -> torch.Tensor:
    yc = y_tr_v - y_tr_v.mean(axis=0, keepdims=True)
    pca = PCA(n_components=min(k, len(yc) - 2), svd_solver="randomized", random_state=42).fit(yc)
    scales = np.sqrt(np.maximum(pca.explained_variance_, 1e-6))[:, None]
    modes = pca.components_ * scales
    grid = np.zeros((modes.shape[0], 120, 140), dtype=np.float32)
    grid[:, valid_mask] = modes.astype(np.float32)
    return torch.from_numpy(grid)


def build_fold_tensors(
    obs_mm, seas5_mm, atm_l1, atm_l0, atm_l2, fcst_sst_l1, fcst_sst_l0,
    ersst_lags, ersst_lats, ersst_lons, valid_mask, dates, months, tr_m,
):
    """Build strictly train-fitted predictors and targets for one fold."""
    obs_v = obs_mm[:, valid_mask]
    seas5_v = seas5_mm[:, valid_mask]

    tf_o = PrecipitationTransforms(obs_mm, months, valid_mask, tr_m)
    tf_s = PrecipitationTransforms(seas5_mm, months, valid_mask, tr_m)

    # Targets: unstandardized sqrt_anom (sweet spot!) AND standardized sqrt_std
    y_sqanom = tf_o.to_sqrt_anom(obs_v, months).astype(np.float32)
    y_sqstd = tf_o.to_sqrt_std(obs_v, months).astype(np.float32)
    s_sqstd = tf_s.to_sqrt_std(seas5_v, months).astype(np.float32)
    s_sqanom = tf_s.to_sqrt_anom(seas5_v, months).astype(np.float32)

    # Wide atmospheric L1 and causal L0-L1-L2 low-pass filtered anomalies
    atm_f = build_atm_features(atm_l1, atm_l0, months, tr_m, detrend=False)
    a2 = atm_l2.astype(np.float32).copy()
    a2[:, 0] = np.sqrt(np.maximum(a2[:, 0], 0.0))
    anom_l2 = np.empty_like(a2)
    for c in range(a2.shape[1]):
        anom_l2[:, c] = deseasonalize_field(a2[:, c], months, tr_m, detrend=False, standardize=True, min_std=1e-2)
    anom_l2 = np.clip(anom_l2, -4.0, 4.0)
    anom_lp = (0.20 * atm_f["anom_l0"] + 0.55 * atm_f["anom_l1"] + 0.25 * anom_l2).astype(np.float32)

    # Clean 16-ch wide atmospheric tensor: 8 L1 + 8 LP on (90, 150)
    x_wide = np.concatenate([atm_f["anom_l1"][:, CLEAN_WIDE_IDS], anom_lp[:, CLEAN_WIDE_IDS]], axis=1).astype(np.float32)

    # Local 120x140 shift-aware China tensor for SmoothSpatialBasisMOS:
    # [s_sqstd, lp_tp, tp_sm3, tp_sm7, dy_tp, dx_tp, lp_sm3, circ_l1(5), circ_lp(5)] -> 17 clean channels!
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

    tp_sm3 = np.empty_like(tp_g)
    tp_sm7 = np.empty_like(tp_g)
    tp_dy = np.empty_like(tp_g)
    tp_dx = np.empty_like(tp_g)
    lp_sm3 = np.empty_like(tp_g)
    for t in range(T):
        s3 = gaussian_filter(tp_g[t], sigma=3.0) / den3
        s7 = gaussian_filter(tp_g[t], sigma=7.0) / den7
        tp_sm3[t], tp_sm7[t] = s3, s7
        gy, gx = np.gradient(s3)
        tp_dy[t], tp_dx[t] = gy, gx
        lp_sm3[t] = gaussian_filter(lp_tp_g[t], sigma=3.0) / den3

    circ_ids = [2, 3, 6, 7, 9]  # h500, slp, u200, u850, v850
    ch_l1 = F.interpolate(torch.from_numpy(atm_f["anom_l1"][:, circ_ids, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]), size=(120, 140), mode="bilinear", align_corners=False).numpy()
    ch_lp = F.interpolate(torch.from_numpy(anom_lp[:, circ_ids, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]), size=(120, 140), mode="bilinear", align_corners=False).numpy()
    for ci in range(len(circ_ids)):
        for t in range(T):
            ch_l1[t, ci] = gaussian_filter(ch_l1[t, ci], sigma=3.5)
            ch_lp[t, ci] = gaussian_filter(ch_lp[t, ci], sigma=3.5)

    x_local_120 = np.concatenate([
        np.stack([tp_g, lp_tp_g, tp_sm3, tp_sm7, tp_dy, tp_dx, lp_sm3], axis=1),
        ch_l1, ch_lp,
    ], axis=1).astype(np.float32)  # (T, 17, 120, 140)

    # Ocean features (2D maps + 10 canonical physical indices)
    ocean_f = build_ocean_features(ersst_lags, ersst_lats, ersst_lons, fcst_sst_l1, fcst_sst_l0, months, tr_m, detrend=True)
    onames = ocean_f["ocean_index_names"]
    o_idx10 = ocean_f["ocean_indices"][:, [onames.index(p) for p in CANONICAL_OCEAN_10]].astype(np.float32)
    o_maps = ocean_f["ocean_maps"].astype(np.float32)

    seas_cyc = build_season_features(months)

    # Static normalized monthly climatology maps (clim_sqrt, std_sqrt)
    clim_maps = np.zeros((T, 2, 120, 140), dtype=np.float32)
    cn = (tf_o.clim_sqrt - tf_o.clim_sqrt.mean()) / (tf_o.clim_sqrt.std() + 1e-6)
    sn = (tf_o.std_sqrt - tf_o.std_sqrt.mean()) / (tf_o.std_sqrt.std() + 1e-6)
    for i, m in enumerate(months):
        clim_maps[i, 0, valid_mask] = cn[m - 1]
        clim_maps[i, 1, valid_mask] = sn[m - 1]

    # Target grids
    y_sqstd_grid = np.zeros((T, 1, 120, 140), dtype=np.float32)
    y_sqstd_grid[:, 0, valid_mask] = y_sqstd

    # Also build analytical PhysMOS arrays for direct comparison & hybrid ensemble
    wide_pcs = []
    for vc in (0, 2, 3, 7, 9):
        Xw = anom_lp[:, vc, ::2, ::2].reshape(T, -1).astype(np.float64)
        Xw = Xw - Xw[tr_m].mean(0, keepdims=True)
        pw = PCA(n_components=6, svd_solver="randomized", random_state=42).fit(Xw[tr_m])
        zw = pw.transform(Xw)
        wide_pcs.append(zw / (zw[tr_m].std(0, keepdims=True) + 1e-6))
    X_wide_lp = np.concatenate(wide_pcs, axis=1)

    return {
        "tf_o": tf_o, "tf_s": tf_s,
        "y_sqstd": y_sqstd, "y_sqanom": y_sqanom, "s_sqstd": s_sqstd, "s_sqanom": s_sqanom,
        "y_sqstd_grid": y_sqstd_grid,
        "x_wide": x_wide, "x_local_120": x_local_120,
        "season": seas_cyc, "ocean_maps": o_maps, "ocean_idx": o_idx10, "clim_maps": clim_maps,
        "X_wide_lp": X_wide_lp,
    }


def train_zero_peek_ema(
    model_fn,
    pack: dict,
    tr_idx: np.ndarray,
    ev_idx: np.ndarray,
    w_flat_t: torch.Tensor,
    valid_flat_t: torch.Tensor,
    device: torch.device,
    seeds=(42, 43, 44),
    epochs: int = 45,
    batch_size: int = 24,
    lr: float = 7e-4,
    weight_decay: float = 5e-2,
    noise_std: float = 0.15,
    mixup_prob: float = 0.35,
    w_acc: float = 0.03,
    reg_weight: float = 0.08,
):
    """Train multi-seed ensemble strictly with Cosine + EMA (ZERO validation/test epoch peeking!)."""
    ds = TensorDataset(
        torch.from_numpy(pack["x_wide"][tr_idx]),
        torch.from_numpy(pack["x_local_120"][tr_idx]),
        torch.from_numpy(pack["season"][tr_idx]),
        torch.from_numpy(pack["ocean_maps"][tr_idx]),
        torch.from_numpy(pack["ocean_idx"][tr_idx]),
        torch.from_numpy(pack["clim_maps"][tr_idx]),
        torch.from_numpy(pack["y_sqstd_grid"][tr_idx]),
    )
    ev_tensors = [
        torch.from_numpy(pack[k][ev_idx]).to(device)
        for k in ("x_wide", "x_local_120", "season", "ocean_maps", "ocean_idx", "clim_maps")
    ]

    preds = []
    n_params = 0
    bs = min(batch_size, max(8, len(tr_idx) // 4))

    for seed in seeds:
        set_seed(seed)
        model = model_fn().to(device)
        n_params = sum(p.numel() for p in model.parameters())
        ema = copy.deepcopy(model).to(device)
        ema_decay = 0.93

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True)

        for ep in range(epochs):
            model.train()
            for xw, xl, s, om, oi, cm, y in loader:
                xw, xl, s, om, oi, cm, y = [t.to(device) for t in (xw, xl, s, om, oi, cm, y)]
                if noise_std > 0:
                    xw = xw + noise_std * torch.randn_like(xw)
                    xl = xl + (noise_std * 0.7) * torch.randn_like(xl)
                    om = om + noise_std * torch.randn_like(om)
                    oi = oi + noise_std * torch.randn_like(oi)
                if mixup_prob > 0 and torch.rand(1).item() < mixup_prob:
                    lam = float(np.random.beta(0.4, 0.4))
                    perm = torch.randperm(xw.shape[0], device=device)
                    xw = lam * xw + (1.0 - lam) * xw[perm]
                    xl = lam * xl + (1.0 - lam) * xl[perm]
                    s = lam * s + (1.0 - lam) * s[perm]
                    om = lam * om + (1.0 - lam) * om[perm]
                    oi = lam * oi + (1.0 - lam) * oi[perm]
                    cm = lam * cm + (1.0 - lam) * cm[perm]
                    y = lam * y + (1.0 - lam) * y[perm]

                opt.zero_grad(set_to_none=True)
                pred = model(xw, xl, s, om, oi, cm)
                loss = area_weighted_loss(
                    pred, y, w_flat_t, valid_flat_t,
                    w_acc=w_acc, reg_term=model.regularization_loss(), reg_weight=reg_weight,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), model.parameters()):
                        pe.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
            sched.step()

        ema.eval()
        with torch.no_grad():
            p_ev = ema(*ev_tensors)[:, 0].cpu().numpy()
        preds.append(p_ev)

    return np.mean(preds, axis=0), n_params


def run_analytical_warmcold_mos(pack: dict, tr_m: np.ndarray, ev_m: np.ndarray, months: np.ndarray, valid_mask: np.ndarray):
    """Our analytical Warm/Cold L0-L1-L2 Physical MOS from Round 4a (evaluated strictly per-fold)."""
    y_sq = pack["y_sqstd"].astype(np.float64)
    xl_v = pack["x_local_120"][:, :, valid_mask].astype(np.float64)  # (T, 17, N_v)
    # Indices in x_local_120: 0..6 are tp/lp/sm/grad; 7..11 circ_l1; 12..16 circ_lp
    f_tp_both = xl_v[:, [0, 2, 3, 4, 5, 1, 6], :]
    f_circ_lp = xl_v[:, 12:17, :]
    X_w = pack["X_wide_lp"].astype(np.float64)
    X_oc = pack["ocean_idx"].astype(np.float64)  # 10 canonical physical indices

    pred_ev = np.zeros((int(ev_m.sum()), y_sq.shape[1]), dtype=np.float64)
    m_ev = months[ev_m]

    # Warm (Apr-Sep)
    w_tr = tr_m & np.isin(months, [4, 5, 6, 7, 8, 9])
    w_ev_l = np.isin(m_ev, [4, 5, 6, 7, 8, 9])
    w_ev_g = ev_m & np.isin(months, [4, 5, 6, 7, 8, 9])
    if w_ev_l.any():
        fw = np.concatenate([f_tp_both, f_circ_lp], axis=1)
        p_loc = fit_locmos_regime(fw[w_tr], y_sq[w_tr], fw[w_ev_g], valid_mask, reg_alpha=12.0, sm_sig=3.5)
        p_wide = fit_global_tele_regime(X_w[w_tr], y_sq[w_tr], X_w[w_ev_g], valid_mask, reg_alpha=18.0, sm_sig=3.5)
        p_oc = fit_global_tele_regime(X_oc[w_tr], y_sq[w_tr], X_oc[w_ev_g], valid_mask, reg_alpha=15.0, sm_sig=4.0)
        pred_ev[w_ev_l] = 0.45 * p_loc + 0.35 * p_wide + 0.20 * p_oc

    # Cold (Oct-Mar)
    c_tr = tr_m & np.isin(months, [10, 11, 12, 1, 2, 3])
    c_ev_l = np.isin(m_ev, [10, 11, 12, 1, 2, 3])
    c_ev_g = ev_m & np.isin(months, [10, 11, 12, 1, 2, 3])
    if c_ev_l.any():
        p_loc = fit_locmos_regime(f_tp_both[c_tr], y_sq[c_tr], f_tp_both[c_ev_g], valid_mask, reg_alpha=6.0, sm_sig=3.0)
        fc = np.concatenate([f_tp_both, f_circ_lp[:, [1, 3, 4]]], axis=1)
        p_circ = fit_locmos_regime(fc[c_tr], y_sq[c_tr], fc[c_ev_g], valid_mask, reg_alpha=12.0, sm_sig=3.0)
        p_oc = fit_global_tele_regime(X_oc[c_tr], y_sq[c_tr], X_oc[c_ev_g], valid_mask, reg_alpha=15.0, sm_sig=4.0)
        pred_ev[c_ev_l] = 0.45 * p_loc + 0.35 * p_circ + 0.20 * p_oc

    return pred_ev


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Round 4B Flagship Deep Learning 3-Fold Expanding CV on {device}", flush=True)

    paths = SubprojectPaths(__file__).ensure_dirs()
    raw_dir = paths.cache_dir / "lead1_raw_v1"
    exp_dir = paths.get_exp_dir("exp05b_flagship_deep_cv")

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
        "DL1_WideTUNet_Pure_v2",
        "DL2_OceanFiLM_WideTUNet_Pure_v2",
        "DL3_PhysFiLM_Unified",
        "DL4_PhysFiLM_WarmCold_Narrow",
        "DL5_PhysFiLM_WarmCold_NoOcean",
        "DL6_PhysFiLM_WarmCold_Full",
        "Stat_WarmCold_PhysMOS",
        "Flagship_Hybrid_PhysFiLM_Ens",
    ]
    oof_z = {k: [] for k in model_keys}
    oof_mm = {k: [] for k in model_keys}
    oof_abs_pred = {k: [] for k in model_keys}
    oof_obs_mm, oof_obs_z, oof_obs_abs, oof_clim_mm, oof_m, oof_y = [], [], [], [], [], []
    param_counts = {}

    for fname, tr_end, ev_start, ev_end in folds:
        tf0 = time.time()
        tr_m = np.asarray(dates <= tr_end)
        ev_m = np.asarray((dates >= ev_start) & (dates <= ev_end))
        print(f"\n--- Fold {fname}: train={int(tr_m.sum())}m, eval={int(ev_m.sum())}m ---", flush=True)

        pack = build_fold_tensors(
            obs_mm, seas5_mm, atm_l1, atm_l0, atm_l2, fcst_sst_l1, fcst_sst_l0,
            ersst_lags, ersst_lats, ersst_lons, valid_mask, dates, months, tr_m,
        )
        tf_o, tf_s = pack["tf_o"], pack["tf_s"]
        tr_idx = np.flatnonzero(tr_m)
        ev_idx = np.flatnonzero(ev_m)
        wide_ch = pack["x_wide"].shape[1]
        local_ch = pack["x_local_120"].shape[1]
        eof_all = build_eof_grid(pack["y_sqstd"][tr_m], valid_mask, k=20)

        # Baselines (evaluated strictly with fold's own train climatology!)
        bc_mm = np.maximum(tf_o.clim_mm[months[ev_m] - 1] + tf_s.to_abs_anom(seas5_v[ev_m], months[ev_m]), 0.0)
        fold_z = {
            "raw_seas5": pack["s_sqstd"][ev_m].astype(np.float64),
            "bc_seas5": tf_o.to_sqrt_std(bc_mm, months[ev_m]),
        }
        fold_mm = {
            "raw_seas5": seas5_v[ev_m].astype(np.float64),
            "bc_seas5": bc_mm,
        }
        fold_abs = {
            "raw_seas5": tf_s.to_abs_anom(seas5_v[ev_m], months[ev_m]),
            "bc_seas5": tf_o.to_abs_anom(bc_mm, months[ev_m]),
        }

        # DL1: Pure WideTUNet v2 (no MOS branch, no Ocean)
        p1, np1 = train_zero_peek_ema(
            lambda: PhysFiLM_TUNet(wide_ch, local_ch, eof_all, base_ch=12, dropout=0.40, use_wide=True, use_ocean_film=False, use_mos_branch=False, use_eof_head=True),
            pack, tr_idx, ev_idx, w_flat_t, valid_flat_t, device, seeds=(42, 43, 44), epochs=45, lr=6e-4, weight_decay=5e-2,
        )
        param_counts["DL1_WideTUNet_Pure_v2"] = np1
        fold_z["DL1_WideTUNet_Pure_v2"] = p1[:, valid_mask]

        # DL2: Pure OceanFiLM-WideTUNet v2 (no MOS branch, WITH Dual-Stream 2D Ocean-FiLM!)
        p2, np2 = train_zero_peek_ema(
            lambda: PhysFiLM_TUNet(wide_ch, local_ch, eof_all, base_ch=12, dropout=0.40, use_wide=True, use_ocean_film=True, use_mos_branch=False, use_eof_head=True),
            pack, tr_idx, ev_idx, w_flat_t, valid_flat_t, device, seeds=(42, 43, 44), epochs=45, lr=6e-4, weight_decay=5e-2,
        )
        param_counts["DL2_OceanFiLM_WideTUNet_Pure_v2"] = np2
        fold_z["DL2_OceanFiLM_WideTUNet_Pure_v2"] = p2[:, valid_mask]

        # DL3: Unified PhysFiLM-TUNet (MOS + Wide + Ocean-FiLM + EOF head, all 12 months together)
        p3, np3 = train_zero_peek_ema(
            lambda: PhysFiLM_TUNet(wide_ch, local_ch, eof_all, base_ch=12, dropout=0.40, use_wide=True, use_ocean_film=True, use_mos_branch=True, use_eof_head=True, season_mod_mos=True),
            pack, tr_idx, ev_idx, w_flat_t, valid_flat_t, device, seeds=(42, 43, 44), epochs=45, lr=7e-4, weight_decay=5e-2,
        )
        param_counts["DL3_PhysFiLM_Unified"] = np3
        fold_z["DL3_PhysFiLM_Unified"] = p3[:, valid_mask]

        # Helper to train Warm (Apr-Sep) and Cold (Oct-Mar) specialized PhysFiLM-TUNet models
        def train_warm_cold_dl(use_wide: bool, use_ocean: bool):
            out = np.zeros((len(ev_idx), 120, 140), dtype=np.float32)
            n_p = 0
            for s_months in ([4, 5, 6, 7, 8, 9], [10, 11, 12, 1, 2, 3]):
                s_tr = np.flatnonzero(tr_m & np.isin(months, s_months))
                s_ev_global = np.flatnonzero(ev_m & np.isin(months, s_months))
                s_ev_local = np.isin(months[ev_idx], s_months)
                if len(s_ev_global) == 0:
                    continue
                eof_s = build_eof_grid(pack["y_sqstd"][s_tr], valid_mask, k=16)
                ps, n_p = train_zero_peek_ema(
                    lambda: PhysFiLM_TUNet(
                        wide_ch, local_ch, eof_s, base_ch=12, dropout=0.42,
                        use_wide=use_wide, use_ocean_film=use_ocean, use_mos_branch=True,
                        use_eof_head=True, season_mod_mos=False,
                    ),
                    pack, s_tr, s_ev_global, w_flat_t, valid_flat_t, device,
                    seeds=(42, 43, 44), epochs=45, batch_size=20, lr=7e-4, weight_decay=6e-2,
                    noise_std=0.18, mixup_prob=0.40, w_acc=0.03, reg_weight=0.10,
                )
                out[s_ev_local] = ps
            return out[:, valid_mask], n_p

        # DL4: Narrow Ablation (Warm/Cold PhysFiLM WITHOUT wide Indo-Pacific domain)
        fold_z["DL4_PhysFiLM_WarmCold_Narrow"], param_counts["DL4_PhysFiLM_WarmCold_Narrow"] = train_warm_cold_dl(use_wide=False, use_ocean=True)
        # DL5: No-Ocean Ablation (Warm/Cold PhysFiLM WITHOUT Ocean-FiLM)
        fold_z["DL5_PhysFiLM_WarmCold_NoOcean"], param_counts["DL5_PhysFiLM_WarmCold_NoOcean"] = train_warm_cold_dl(use_wide=True, use_ocean=False)
        # DL6: Flagship Full Warm/Cold PhysFiLM-TUNet (Wide Indo-Pacific + 2D Ocean/dSST FiLM + Smooth Shift MOS + EOF Head!)
        fold_z["DL6_PhysFiLM_WarmCold_Full"], param_counts["DL6_PhysFiLM_WarmCold_Full"] = train_warm_cold_dl(use_wide=True, use_ocean=True)

        # Analytical WarmCold PhysMOS
        fold_z["Stat_WarmCold_PhysMOS"] = run_analytical_warmcold_mos(pack, tr_m, ev_m, months, valid_mask)
        param_counts["Stat_WarmCold_PhysMOS"] = 0

        # Flagship Hybrid Ensemble (50% Deep WarmCold PhysFiLM-TUNet + 50% Analytical WarmCold PhysMOS!)
        fold_z["Flagship_Hybrid_PhysFiLM_Ens"] = 0.50 * fold_z["DL6_PhysFiLM_WarmCold_Full"] + 0.50 * fold_z["Stat_WarmCold_PhysMOS"]
        param_counts["Flagship_Hybrid_PhysFiLM_Ens"] = param_counts["DL6_PhysFiLM_WarmCold_Full"]

        # Convert all model predictions to fold-consistent physical mm & abs anomaly
        for k in model_keys:
            if k not in ("raw_seas5", "bc_seas5"):
                pmm = tf_o.from_sqrt_std(fold_z[k], months[ev_m])
                fold_mm[k] = pmm
                fold_abs[k] = tf_o.to_abs_anom(pmm, months[ev_m])
            oof_z[k].append(fold_z[k])
            oof_mm[k].append(fold_mm[k])
            oof_abs_pred[k].append(fold_abs[k])

        oof_obs_mm.append(obs_v[ev_m])
        oof_obs_z.append(pack["y_sqstd"][ev_m])
        oof_obs_abs.append(tf_o.to_abs_anom(obs_v[ev_m], months[ev_m]))
        oof_clim_mm.append(tf_o.clim_mm[months[ev_m] - 1])
        oof_m.append(months[ev_m])
        oof_y.append(dates[ev_m].year.values)
        print(f"  Fold {fname} finished in {time.time() - tf0:.1f}s", flush=True)

    obs_mm_c = np.concatenate(oof_obs_mm, axis=0)
    obs_z_c = np.concatenate(oof_obs_z, axis=0)
    obs_abs_c = np.concatenate(oof_obs_abs, axis=0)
    clim_mm_c = np.concatenate(oof_clim_mm, axis=0)
    m_c = np.concatenate(oof_m, axis=0)
    y_c = np.concatenate(oof_y, axis=0)

    mse_clim_mm = float(np.mean(np.sum(w[None, :] * (clim_mm_c - obs_mm_c) ** 2, axis=1)))
    mse_clim_z = float(np.mean(np.sum(w[None, :] * (obs_z_c) ** 2, axis=1)))

    seas_acc_z_series = weighted_spatial_acc_series(np.concatenate(oof_z["raw_seas5"], axis=0), obs_z_c, w)
    seas_acc_abs_series = weighted_spatial_acc_series(np.concatenate(oof_abs_pred["raw_seas5"], axis=0), obs_abs_c, w)

    print(f"\n=== POOLED 3-FOLD OOS RESULTS (2014-2022, N={len(m_c)} months, 9 years, ZERO-PEEK EMA) ===", flush=True)
    summary = {}
    for k in model_keys:
        pz = np.concatenate(oof_z[k], axis=0)
        pmm = np.concatenate(oof_mm[k], axis=0)
        pabs = np.concatenate(oof_abs_pred[k], axis=0)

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
        acc_w = float(np.mean(acc_z_s[wm]))
        acc_jja = float(np.mean(acc_z_s[jja]))
        acc_c = float(np.mean(acc_z_s[cm]))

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

        sig_vs_seas = paired_significance(acc_z_s, seas_acc_z_series, y_c) if k != "raw_seas5" else None
        p_str = f"p={sig_vs_seas['wilcoxon_p']:.4f}" if sig_vs_seas else "       "

        summary[k] = {
            "params": param_counts.get(k, 0),
            "acc_abs": acc_abs, "tcc_abs": float(tcc_abs),
            "rmse_mm": rmse_m, "mae_mm": mae_m, "msess_mm": msess_m,
            "dACC_sq": d_acc, "dTCC_sq": float(d_tcc), "dSig_sq": float(d_sig), "dMSESS_sq": d_msess,
            "MJJAS": acc_w, "JJA": acc_jja, "NDJFM": acc_c,
            "SC_pct": sc, "HSS3c": hss3c, "CSI_eq": csi_eq,
            "sig_dACC_vs_seas5": sig_vs_seas,
        }
        print(
            f"  {k:32s} | ACC_abs={acc_abs:.4f} TCC_abs={tcc_abs:.4f} RMSE={rmse_m:.2f} MSESS={msess_m:+.4f} | "
            f"dACC={d_acc:.4f} ({p_str}) dTCC={d_tcc:.4f} dMSESS={d_msess:+.4f} | "
            f"MJJAS={acc_w:.4f} JJA={acc_jja:.4f} NDJFM={acc_c:.4f} | HSS3c={hss3c:.4f} CSI={csi_eq:.4f}",
            flush=True,
        )

    (exp_dir / "flagship_3fold_oof.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(
        exp_dir / "oof_predictions.npz",
        months=m_c, years=y_c, obs_mm=obs_mm_c, obs_z=obs_z_c,
        **{f"z_{k}": np.concatenate(oof_z[k], axis=0).astype(np.float32) for k in model_keys},
        **{f"mm_{k}": np.concatenate(oof_mm[k], axis=0).astype(np.float32) for k in model_keys},
    )
    print(f"\nDone in {time.time() - t0:.1f}s. Saved to {exp_dir}", flush=True)


if __name__ == "__main__":
    main()
