"""Round 2: Systematic GPU benchmark of Legacy vs Compact Anti-Overfitting Lead-1 Architectures.

Models tested (3 seeds each, ensemble mean evaluated on Val 2018-2022, Test 2023-2024 untouched):
  0. Baselines: raw_seas5, bc_seas5, qm_seas5, optimal_scalar_shrinkage
  1. Legacy_UNet32_frac     : Old 3.35M UNetLite on narrow domain + fractional anomaly target (old paper recipe)
  2. Legacy_UNet32_sqrt     : Old 3.35M UNetLite on narrow domain + clean sqrt_std target
  3. Legacy_FiLM32_sqrt     : Old 3.45M FiLM-UNet on narrow domain + old 5-PC SST + sqrt_std target
  4. LocalPatchMOS          : Ultra-compact (~12k params) shared-weight local multi-scale CNN
  5. NarrowTUNet_Lite       : Compact (~140k params) GroupNorm+Dropout+Mixup+EMA on narrow China domain
  6. WideTUNet_Lite         : Compact (~140k params) Yang et al. (2023) Wide Indo-Pacific-Eurasia -> China
  7. OceanFiLM_WideTUNet    : WideTUNet + 2D Indo-Pacific Ocean CNN (SSTA+dSST+fcstSST) + Indices x Season FiLM
  8. SeasonalMoE_OceanFiLM  : OceanFiLM_WideTUNet + Warm/Cold Seasonal Mixture-of-Experts head
  9. EOFHead_OceanAtm       : Low-Rank Spatial-EOF Output Head (K=25) + 2D Ocean + Wide Atm + Local Skip
 10. WideFNO_OceanFiLM      : Spectral 2D FNO-Lite on wide synoptic domain + Ocean-FiLM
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "U_Net_model"))

from utils.paths import SubprojectPaths
from unetlite import UNetLite
from unetlitefilm import UNetLiteFiLM

from metrics_and_targets import (
    PrecipitationTransforms,
    compute_area_weights,
    evaluate_predictions,
    evaluate_seas5_bias_corrected_anom,
)
from features_and_ocean import build_atm_features, build_ocean_features, build_season_features
from lead1_models import (
    CHINA_X0,
    CHINA_X1,
    CHINA_Y0,
    CHINA_Y1,
    EOFHead_OceanAtmNet,
    LocalPatchMOS,
    WideFNO_OceanFiLM,
    WideTUNet,
)


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def weighted_climate_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    w_flat: torch.Tensor,
    valid_flat: torch.Tensor,
    w_acc: float = 0.25,
    w_tcc: float = 0.25,
    huber_delta: float = 1.5,
) -> torch.Tensor:
    """Area-weighted Huber + Spatial ACC + Batch Temporal TCC loss on valid China land cells."""
    p = pred[:, 0].reshape(pred.shape[0], -1)[:, valid_flat]  # (B, N)
    y = target[:, 0].reshape(target.shape[0], -1)[:, valid_flat]  # (B, N)
    w = w_flat[None, :]  # (1, N)

    # 1. Weighted Huber loss (robust to remaining extremes)
    err = F.huber_loss(p, y, reduction="none", delta=huber_delta)
    loss_huber = torch.sum(w * err, dim=1).mean()

    # 2. Weighted centered spatial ACC loss
    pm = torch.sum(w * p, dim=1, keepdim=True)
    ym = torch.sum(w * y, dim=1, keepdim=True)
    pa = p - pm
    ya = y - ym
    cov_s = torch.sum(w * pa * ya, dim=1)
    den_s = torch.sqrt(torch.sum(w * pa * pa, dim=1) * torch.sum(w * ya * ya, dim=1) + 1e-8)
    loss_acc = 1.0 - (cov_s / den_s).mean()

    # 3. Batch Temporal Correlation (TCC) loss across batch dimension (dim=0)
    if p.shape[0] >= 8:
        pt = p - p.mean(dim=0, keepdim=True)
        yt = y - y.mean(dim=0, keepdim=True)
        cov_t = torch.sum(pt * yt, dim=0)
        den_t = torch.sqrt(torch.sum(pt * pt, dim=0) * torch.sum(yt * yt, dim=0) + 1e-8)
        loss_tcc = 1.0 - torch.sum(w_flat * (cov_t / den_t))
    else:
        loss_tcc = torch.tensor(0.0, device=pred.device)

    return loss_huber + w_acc * loss_acc + w_tcc * loss_tcc


def build_eof_basis_grid(y_tr_v: np.ndarray, valid_mask: np.ndarray, k: int = 25) -> torch.Tensor:
    """Compute top-K spatial EOFs of training target and scatter onto (K, 120, 140) grid."""
    yc = y_tr_v - y_tr_v.mean(axis=0, keepdims=True)
    pca = PCA(n_components=k, svd_solver="randomized", random_state=42).fit(yc)
    # Scale each spatial mode by sqrt(explained_variance) so coeffs have O(1) scale
    scales = np.sqrt(np.maximum(pca.explained_variance_, 1e-6))[:, None]
    modes = pca.components_ * scales  # (K, N_valid)
    grid = np.zeros((k, 120, 140), dtype=np.float32)
    grid[:, valid_mask] = modes.astype(np.float32)
    return torch.from_numpy(grid)


def train_and_predict_modern(
    model_fn,
    data_tr: dict[str, torch.Tensor],
    data_va: dict[str, torch.Tensor],
    w_flat: torch.Tensor,
    valid_flat: torch.Tensor,
    device: torch.device,
    seeds=(42, 43, 44),
    epochs: int = 75,
    batch_size: int = 24,
    lr: float = 1.5e-3,
    weight_decay: float = 3e-2,
    noise_std: float = 0.15,
    mixup_prob: float = 0.4,
    w_acc: float = 0.25,
    w_tcc: float = 0.25,
):
    """Train multi-seed ensemble with strong anti-overfitting (noise, mixup, weight decay, EMA)."""
    preds_ema_list = []
    preds_best_list = []
    n_params = 0

    ds_tr = TensorDataset(
        data_tr["x_wide"], data_tr["season"], data_tr["ocean_maps"],
        data_tr["ocean_idx"], data_tr["clim_maps"], data_tr["y"],
    )

    for seed in seeds:
        set_seed(seed)
        model = model_fn().to(device)
        n_params = sum(p.numel() for p in model.parameters())
        ema_model = copy.deepcopy(model).to(device)
        ema_decay = 0.94

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=True)

        best_score = -1e9
        best_state = None

        for ep in range(1, epochs + 1):
            model.train()
            for xw, s, om, oi, cm, y in loader:
                xw, s, om, oi, cm, y = [t.to(device) for t in (xw, s, om, oi, cm, y)]
                # Anti-overfitting 1: Additive Gaussian noise on continuous predictors
                if noise_std > 0:
                    xw = xw + noise_std * torch.randn_like(xw)
                    om = om + noise_std * torch.randn_like(om)
                    oi = oi + noise_std * torch.randn_like(oi)
                # Anti-overfitting 2: Mixup on continuous climate fields
                if mixup_prob > 0 and torch.rand(1).item() < mixup_prob:
                    lam = float(np.random.beta(0.4, 0.4))
                    perm = torch.randperm(xw.shape[0], device=device)
                    xw = lam * xw + (1.0 - lam) * xw[perm]
                    s = lam * s + (1.0 - lam) * s[perm]
                    om = lam * om + (1.0 - lam) * om[perm]
                    oi = lam * oi + (1.0 - lam) * oi[perm]
                    cm = lam * cm + (1.0 - lam) * cm[perm]
                    y = lam * y + (1.0 - lam) * y[perm]

                opt.zero_grad(set_to_none=True)
                pred = model(xw, s, ocean_maps=om, ocean_idx=oi, clim_maps=cm)
                loss = weighted_climate_loss(pred, y, w_flat, valid_flat, w_acc=w_acc, w_tcc=w_tcc)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                # Update EMA weights
                with torch.no_grad():
                    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                        p_ema.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
            sched.step()

            # Evaluate EMA on val periodically (only for tracking best_val vs final_ema comparison)
            if ep >= 15 and (ep % 5 == 0 or ep == epochs):
                ema_model.eval()
                with torch.no_grad():
                    pv = ema_model(
                        data_va["x_wide"].to(device),
                        data_va["season"].to(device),
                        ocean_maps=data_va["ocean_maps"].to(device),
                        ocean_idx=data_va["ocean_idx"].to(device),
                        clim_maps=data_va["clim_maps"].to(device),
                    )
                    yv = data_va["y"].to(device)
                    pf = pv[:, 0].reshape(pv.shape[0], -1)[:, valid_flat]
                    yf = yv[:, 0].reshape(yv.shape[0], -1)[:, valid_flat]
                    # Compute val ACC & TCC & MSESS
                    pa = pf - torch.sum(w_flat[None, :] * pf, dim=1, keepdim=True)
                    ya = yf - torch.sum(w_flat[None, :] * yf, dim=1, keepdim=True)
                    acc_v = (torch.sum(w_flat[None, :] * pa * ya, dim=1) / torch.sqrt(torch.sum(w_flat[None, :] * pa * pa, dim=1) * torch.sum(w_flat[None, :] * ya * ya, dim=1) + 1e-8)).mean().item()
                    pt = pf - pf.mean(dim=0, keepdim=True)
                    yt = yf - yf.mean(dim=0, keepdim=True)
                    tcc_v = torch.sum(w_flat * (torch.sum(pt * yt, dim=0) / torch.sqrt(torch.sum(pt * pt, dim=0) * torch.sum(yt * yt, dim=0) + 1e-8))).item()
                    mse_v = torch.sum(w_flat[None, :] * (pf - yf) ** 2, dim=1).mean().item()
                    mse_c = torch.sum(w_flat[None, :] * (yf) ** 2, dim=1).mean().item()
                    msess_v = 1.0 - mse_v / max(mse_c, 1e-8)
                    score = 0.45 * acc_v + 0.45 * tcc_v + 0.25 * msess_v
                    if score > best_score:
                        best_score = score
                        best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

        # Final EMA prediction (zero val peeking!)
        ema_model.eval()
        with torch.no_grad():
            p_final = ema_model(
                data_va["x_wide"].to(device),
                data_va["season"].to(device),
                ocean_maps=data_va["ocean_maps"].to(device),
                ocean_idx=data_va["ocean_idx"].to(device),
                clim_maps=data_va["clim_maps"].to(device),
            )[:, 0].cpu().numpy()
        preds_ema_list.append(p_final)

        # Best-val EMA prediction
        ema_model.load_state_dict(best_state)
        ema_model.eval()
        with torch.no_grad():
            p_best = ema_model(
                data_va["x_wide"].to(device),
                data_va["season"].to(device),
                ocean_maps=data_va["ocean_maps"].to(device),
                ocean_idx=data_va["ocean_idx"].to(device),
                clim_maps=data_va["clim_maps"].to(device),
            )[:, 0].cpu().numpy()
        preds_best_list.append(p_best)

    return np.mean(preds_ema_list, axis=0), np.mean(preds_best_list, axis=0), n_params


def train_and_predict_legacy(
    model_type: str,
    x_china_120_tr: torch.Tensor,
    x_china_120_va: torch.Tensor,
    pcs_tr: torch.Tensor,
    pcs_va: torch.Tensor,
    y_tr: torch.Tensor,
    y_va: torch.Tensor,
    valid_mask_t: torch.Tensor,
    device: torch.device,
    seeds=(42, 43, 44),
    epochs: int = 80,
):
    """Exact legacy Lead-0 recipe (UNetLite32 / FiLM32, masked MSE, AdamW wd=1e-5, lr=2e-4, bs=8)."""
    preds_best = []
    n_params = 0
    ds_tr = TensorDataset(x_china_120_tr, pcs_tr, y_tr)
    for seed in seeds:
        set_seed(seed)
        if model_type == "unet":
            model = UNetLite(n_channels=10, base_filters=32, dropout=0.1).to(device)
        else:
            model = UNetLiteFiLM(n_channels=10, index_dim=5, base_filters=32, dropout=0.1, identity_init=True).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
        loader = DataLoader(ds_tr, batch_size=8, shuffle=True, drop_last=True)

        best_acc = -1e9
        best_state = None
        for ep in range(1, epochs + 1):
            model.train()
            for xb, pb, yb in loader:
                xb, pb, yb = xb.to(device), pb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                pred = model(xb) if model_type == "unet" else model(xb, pb)
                m = valid_mask_t.expand_as(pred)
                loss = F.mse_loss(pred[m], yb[m])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep % 5 == 0 or ep == 1:
                model.eval()
                with torch.no_grad():
                    out = []
                    for i in range(0, len(x_china_120_va), 16):
                        xb = x_china_120_va[i:i + 16].to(device)
                        pb = pcs_va[i:i + 16].to(device)
                        out.append(model(xb) if model_type == "unet" else model(xb, pb))
                    pv = torch.cat(out, dim=0)[:, 0].reshape(len(x_china_120_va), -1)[:, valid_mask_t[0, 0].reshape(-1)]
                    yv = y_va.to(device)[:, 0].reshape(len(y_va), -1)[:, valid_mask_t[0, 0].reshape(-1)]
                    pa = pv - pv.mean(dim=1, keepdim=True)
                    ya = yv - yv.mean(dim=1, keepdim=True)
                    acc = (torch.sum(pa * ya, dim=1) / torch.sqrt(torch.sum(pa * pa, dim=1) * torch.sum(ya * ya, dim=1) + 1e-8)).mean().item()
                    if acc > best_acc:
                        best_acc = acc
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            out = []
            for i in range(0, len(x_china_120_va), 16):
                xb = x_china_120_va[i:i + 16].to(device)
                pb = pcs_va[i:i + 16].to(device)
                out.append((model(xb) if model_type == "unet" else model(xb, pb))[:, 0].cpu().numpy())
            preds_best.append(np.concatenate(out, axis=0))
    return np.mean(preds_best, axis=0), n_params


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Round 2 Deep Benchmark on {device}", flush=True)

    paths = SubprojectPaths(__file__).ensure_dirs()
    raw_dir = paths.cache_dir / "lead1_raw_v1"
    exp_dir = paths.get_exp_dir("exp02_deep_benchmark")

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

    # Baselines
    base = evaluate_seas5_bias_corrected_anom(
        seas5_v[val_mask], obs_v[val_mask], months[val_mask], obs_tf, seas5_tf, w
    )
    # Optimal 1-param scalar shrinkage on SEAS5 sqrt_std
    s_sq_tr = seas5_tf.to_sqrt_std(seas5_v[train_mask], months[train_mask])
    o_sq_tr = obs_tf.to_sqrt_std(obs_v[train_mask], months[train_mask])
    alpha_opt = float(np.sum(s_sq_tr * o_sq_tr) / np.maximum(np.sum(s_sq_tr ** 2), 1e-8))
    s_sq_va = seas5_tf.to_sqrt_std(seas5_v[val_mask], months[val_mask])
    shrink_mm = obs_tf.from_sqrt_std(alpha_opt * s_sq_va, months[val_mask])
    base["shrink_seas5"] = evaluate_predictions(shrink_mm, obs_v[val_mask], seas5_v[val_mask], months[val_mask], obs_tf, w)

    print(f"\n=== VAL (2018-2022, 60m) BASELINES (alpha_opt={alpha_opt:.3f}) ===", flush=True)
    for k in ("raw_seas5", "bc_seas5", "qm_seas5", "shrink_seas5"):
        d = base[k]
        print(
            f"  {k:26s} | ACC_abs={d['acc_abs']:.4f} TCC_abs={d['tcc_abs']:.4f} RMSE={d['rmse_mm']:.2f} "
            f"MSESS={d['msess_mm_vs_clim']:+.4f} | ACC_sq={d['acc_sqrt']:.4f} TCC_sq={d['tcc_sqrt']:.4f} "
            f"MSESS_sq={d['msess_sqrt_vs_clim']:+.4f} | ACC_spi={d['acc_spi']:.4f} HSS3={d['tercile_hss']:.4f} CSI={d['csi_eq_amp']:.4f}",
            flush=True,
        )

    # Build features strictly fitted on train_mask
    atm_f = build_atm_features(atm_l1, atm_l0, months, train_mask, detrend=False)
    ocean_f = build_ocean_features(ersst_lags, ersst_lats, ersst_lons, fcst_sst_l1, fcst_sst_l0, months, train_mask, detrend=True)
    seas_cyc = build_season_features(months)

    # Wide atmospheric stack: 10 L1 anoms + 6 dyn tendencies + 4 derived circulation = 20 channels on (90, 150)
    x_wide_np = np.concatenate([atm_f["anom_l1"], atm_f["tend_dyn"], atm_f["derived"]], axis=1).astype(np.float32)

    # Local climatology static maps per month: normalized clim_sqrt and std_sqrt on (120, 140)
    clim_grid = np.zeros((len(dates), 2, 120, 140), dtype=np.float32)
    c_sq = obs_tf.clim_sqrt
    s_sq_std = obs_tf.std_sqrt
    c_norm = (c_sq - c_sq.mean()) / (c_sq.std() + 1e-6)
    s_norm = (s_sq_std - s_sq_std.mean()) / (s_sq_std.std() + 1e-6)
    for i, m in enumerate(months):
        clim_grid[i, 0, valid_mask] = c_norm[m - 1]
        clim_grid[i, 1, valid_mask] = s_norm[m - 1]

    # Target grids in sqrt_std space (clean, variance-stabilized, no arid explosion!)
    y_sq_v = obs_tf.to_sqrt_std(obs_v, months).astype(np.float32)
    y_sq_grid = np.zeros((len(dates), 1, 120, 140), dtype=np.float32)
    y_sq_grid[:, 0, valid_mask] = y_sq_v

    # Also build fractional anomaly target grid for Legacy_UNet32_frac diagnostic
    y_frac_v = np.clip(obs_tf.to_frac_anom(obs_v, months), -1.0, 10.0).astype(np.float32)
    y_frac_grid = np.zeros((len(dates), 1, 120, 140), dtype=np.float32)
    y_frac_grid[:, 0, valid_mask] = y_frac_v

    # Prepare tensors
    w_flat_t = torch.from_numpy(w.astype(np.float32)).to(device)
    valid_flat_t = torch.from_numpy(valid_mask.reshape(-1)).to(device)
    valid_mask_4d = torch.from_numpy(valid_mask[None, None, :, :]).to(device)

    def make_split(mask):
        return {
            "x_wide": torch.from_numpy(x_wide_np[mask]),
            "season": torch.from_numpy(seas_cyc[mask]),
            "ocean_maps": torch.from_numpy(ocean_f["ocean_maps"][mask]),
            "ocean_idx": torch.from_numpy(ocean_f["ocean_indices"][mask]),
            "clim_maps": torch.from_numpy(clim_grid[mask]),
            "y": torch.from_numpy(y_sq_grid[mask]),
        }

    data_tr = make_split(train_mask)
    data_va = make_split(val_mask)

    # Legacy inputs: 10 narrow China vars upsampled to 120x140 + old 5-PC SST
    x_china_10 = torch.from_numpy(atm_f["anom_l1"][:, :, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1])
    x_china_120 = F.interpolate(x_china_10, size=(120, 140), mode="bilinear", align_corners=False)
    sst_6m = np.nanmean(ersst_lags, axis=1)
    sst_6m_flat = sst_6m.reshape(len(dates), -1)
    sst_6m_flat = np.where(np.isfinite(sst_6m_flat), sst_6m_flat, 0.0)
    sst_6m_flat = sst_6m_flat - sst_6m_flat[train_mask].mean(axis=0, keepdims=True)
    pca5 = PCA(n_components=5, svd_solver="full").fit(sst_6m_flat[train_mask])
    old_pcs = pca5.transform(sst_6m_flat)
    old_pcs = ((old_pcs - old_pcs[train_mask].mean(0)) / (old_pcs[train_mask].std(0) + 1e-6)).astype(np.float32)

    all_results = {"baselines": {k: {mk: mv for mk, mv in v.items() if not mk.startswith("_")} for k, v in base.items()}, "models": {}}

    def log_eval(tag: str, pred_grid: np.ndarray, n_params: int, target_type: str = "sqrt_std"):
        pred_v = pred_grid[:, valid_mask]
        if target_type == "sqrt_std":
            pred_mm = obs_tf.from_sqrt_std(pred_v, months[val_mask])
        else:
            c = obs_tf.clim_mm[months[val_mask] - 1]
            pred_mm = np.maximum(c * (1.0 + pred_v), 0.0)
        m = evaluate_predictions(pred_mm, obs_v[val_mask], seas5_v[val_mask], months[val_mask], obs_tf, w)
        # Also direct sqrt_std correlation (pure target space, zero inverse distortion)
        from metrics_and_targets import weighted_spatial_acc_series, gridwise_tcc
        o_sq_va = obs_tf.to_sqrt_std(obs_v[val_mask], months[val_mask])
        if target_type == "sqrt_std":
            m["direct_acc_sq"] = float(np.mean(weighted_spatial_acc_series(pred_v, o_sq_va, w)))
            _, m["direct_tcc_sq"], _ = gridwise_tcc(pred_v, o_sq_va, w)
            mse_d = float(np.mean(np.sum(w[None, :] * (pred_v - o_sq_va) ** 2, axis=1)))
            mse_c = float(np.mean(np.sum(w[None, :] * (o_sq_va) ** 2, axis=1)))
            m["direct_msess_sq"] = float(1.0 - mse_d / max(mse_c, 1e-12))
        else:
            m["direct_acc_sq"] = m["acc_sqrt"]
            m["direct_tcc_sq"] = m["tcc_sqrt"]
            m["direct_msess_sq"] = m["msess_sqrt_vs_clim"]
        clean = {mk: mv for mk, mv in m.items() if not mk.startswith("_")}
        clean["params"] = n_params
        all_results["models"][tag] = clean
        print(
            f"  {tag:28s} ({n_params/1e3:6.1f}k) | ACC_abs={m['acc_abs']:.4f} TCC_abs={m['tcc_abs']:.4f} "
            f"RMSE={m['rmse_mm']:.2f} MSESS={m['msess_mm_vs_clim']:+.4f} | "
            f"dACC_sq={m['direct_acc_sq']:.4f} dTCC_sq={m['direct_tcc_sq']:.4f} dMSESS={m['direct_msess_sq']:+.4f} | "
            f"ACC_spi={m['acc_spi']:.4f} HSS3={m['tercile_hss']:.4f} CSI={m['csi_eq_amp']:.4f}",
            flush=True,
        )
        return pred_grid

    print("\n=== LEGACY LEAD-0 ARCHITECTURES ON LEAD-1 (Val 2018-2022, 3-seed ens) ===", flush=True)
    p_leg_frac, np_lu = train_and_predict_legacy(
        "unet", x_china_120[train_mask], x_china_120[val_mask],
        torch.from_numpy(old_pcs[train_mask]), torch.from_numpy(old_pcs[val_mask]),
        torch.from_numpy(y_frac_grid[train_mask]), torch.from_numpy(y_frac_grid[val_mask]),
        valid_mask_4d, device,
    )
    log_eval("Legacy_UNet32_frac", p_leg_frac, np_lu, target_type="frac")

    p_leg_sq, np_lu = train_and_predict_legacy(
        "unet", x_china_120[train_mask], x_china_120[val_mask],
        torch.from_numpy(old_pcs[train_mask]), torch.from_numpy(old_pcs[val_mask]),
        torch.from_numpy(y_sq_grid[train_mask]), torch.from_numpy(y_sq_grid[val_mask]),
        valid_mask_4d, device,
    )
    log_eval("Legacy_UNet32_sqrt", p_leg_sq, np_lu, target_type="sqrt_std")

    p_leg_film, np_lf = train_and_predict_legacy(
        "film", x_china_120[train_mask], x_china_120[val_mask],
        torch.from_numpy(old_pcs[train_mask]), torch.from_numpy(old_pcs[val_mask]),
        torch.from_numpy(y_sq_grid[train_mask]), torch.from_numpy(y_sq_grid[val_mask]),
        valid_mask_4d, device,
    )
    log_eval("Legacy_FiLM32_sqrt", p_leg_film, np_lf, target_type="sqrt_std")

    # Modern compact anti-overfitting architectures
    in_ch = x_wide_np.shape[1]
    o_map_ch = ocean_f["ocean_maps"].shape[1]
    o_idx_dim = ocean_f["ocean_indices"].shape[1]
    eof_basis = build_eof_basis_grid(y_sq_v[train_mask], valid_mask, k=25)

    modern_specs = [
        ("LocalPatchMOS", lambda: LocalPatchMOS(in_ch=in_ch, hidden=16, dropout=0.35)),
        ("NarrowTUNet_Lite", lambda: WideTUNet(in_ch=in_ch, base_ch=12, dropout=0.35, use_wide=False, use_ocean_film=False)),
        ("WideTUNet_Lite", lambda: WideTUNet(in_ch=in_ch, base_ch=12, dropout=0.35, use_wide=True, use_ocean_film=False)),
        ("OceanFiLM_WideTUNet", lambda: WideTUNet(in_ch=in_ch, base_ch=12, dropout=0.35, use_wide=True, use_ocean_film=True, ocean_map_ch=o_map_ch, ocean_idx_dim=o_idx_dim, cond_drop=0.25)),
        ("SeasonalMoE_OceanFiLM", lambda: WideTUNet(in_ch=in_ch, base_ch=12, dropout=0.35, use_wide=True, use_ocean_film=True, ocean_map_ch=o_map_ch, ocean_idx_dim=o_idx_dim, cond_drop=0.25, seasonal_moe=True)),
        ("EOFHead_AtmOnly", lambda: EOFHead_OceanAtmNet(in_ch=in_ch, eof_basis_grid=eof_basis, dropout=0.40, use_ocean=False)),
        ("EOFHead_OceanAtm", lambda: EOFHead_OceanAtmNet(in_ch=in_ch, eof_basis_grid=eof_basis, ocean_map_ch=o_map_ch, ocean_idx_dim=o_idx_dim, dropout=0.40, use_ocean=True)),
        ("WideFNO_AtmOnly", lambda: WideFNO_OceanFiLM(in_ch=in_ch, width=20, dropout=0.35, use_ocean_film=False)),
        ("WideFNO_OceanFiLM", lambda: WideFNO_OceanFiLM(in_ch=in_ch, width=20, dropout=0.35, ocean_map_ch=o_map_ch, ocean_idx_dim=o_idx_dim, use_ocean_film=True, cond_drop=0.25)),
    ]

    print("\n=== MODERN COMPACT ANTI-OVERFITTING ARCHITECTURES (Val 2018-2022, 3-seed ens) ===", flush=True)
    print("  (Reporting BOTH zero-peek final EMA [ema] and best-val EMA [best])", flush=True)
    saved_preds = {}
    for name, fn in modern_specs:
        p_ema, p_best, n_p = train_and_predict_modern(
            fn, data_tr, data_va, w_flat_t, valid_flat_t, device,
            seeds=(42, 43, 44), epochs=75, batch_size=24, lr=1.5e-3, weight_decay=3e-2,
            noise_std=0.15, mixup_prob=0.4, w_acc=0.25, w_tcc=0.25,
        )
        saved_preds[f"{name}_ema"] = p_ema
        saved_preds[f"{name}_best"] = p_best
        log_eval(f"{name}_ema", p_ema, n_p)
        log_eval(f"{name}_best", p_best, n_p)

    # Also evaluate multi-family diverse ensemble of top zero-peek EMA models!
    ens_keys = ["LocalPatchMOS_ema", "OceanFiLM_WideTUNet_ema", "EOFHead_OceanAtm_ema", "WideFNO_OceanFiLM_ema"]
    p_ens = np.mean([saved_preds[k] for k in ens_keys], axis=0)
    log_eval("Diverse4_EMA_Ensemble", p_ens, 0)

    (exp_dir / "deep_benchmark_val.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    np.savez_compressed(exp_dir / "val_predictions.npz", **{k: v.astype(np.float32) for k, v in saved_preds.items()})
    print(f"\nDone in {time.time() - t0:.1f}s. Saved to {exp_dir}", flush=True)


if __name__ == "__main__":
    main()
