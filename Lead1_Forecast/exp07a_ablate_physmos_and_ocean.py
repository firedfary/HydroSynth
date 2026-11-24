"""Round 6: Exact component ablation of Warm/Cold PhysMOS (Local-Shift vs Wide-Atm vs Ocean/dSST)
+ Ultra-Fast GPU-Resident Strongly Regularized NanoPhysFiLM-v2 (5 seeds x 3 folds, 107m OOS).

Keeps 2023-2024.09 strictly blind!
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


class UltraRegPhysFiLM(nn.Module):
    """Ultra-regularized Physics-Guided Deep Model (~6k-9k params) with:
    - Clean regime-appropriate local channels (7 in Cold, 12 in Warm) on smooth 8x10 coarse grid
    - 4-deg synoptic Wide Indo-Pacific-Eurasian CNN -> K=16 Spatial-EOF head
    - Rank-4 Bottlenecked Nonlinear Ocean/dSST FiLM modulator (tiny ~400 params, models ENSO/IOBW asymmetry!)
    """

    def __init__(
        self,
        wide_ch: int,
        local_ch: int,
        eof_basis_grid: torch.Tensor,
        ocean_dim: int = 10,
        use_wide: bool = True,
        use_ocean_film: bool = True,
        dropout: float = 0.45,
        cond_drop: float = 0.25,
    ):
        super().__init__()
        self.register_buffer("eof_basis", eof_basis_grid)
        K = eof_basis_grid.shape[0]
        self.use_wide = use_wide
        self.use_ocean_film = use_ocean_film
        self.cond_drop = cond_drop

        # Coarse 8x10 smooth spatially-varying local-shift MOS (only 80*local_ch params!)
        self.w_mos = nn.Parameter(torch.zeros(1, local_ch, 8, 10))
        with torch.no_grad():
            self.w_mos[:, 0].fill_(0.05)
        self.b_mos = nn.Parameter(torch.zeros(1, 1, 8, 10))

        # Compact 4-deg synoptic wide CNN -> 16-dim latent
        self.atm_cnn = nn.Sequential(
            nn.Conv2d(wide_ch, 10, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(2, 10),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.AvgPool2d(2),
            nn.Conv2d(10, 14, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(2, 14),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.AdaptiveAvgPool2d((2, 3)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(14 * 6, 16),
            nn.LayerNorm(16),
            nn.GELU(),
        )

        # Ultra-compact Rank-6 Ocean/dSST FiLM + Direct Ocean-EOF shortcut (~550 params!)
        if use_ocean_film:
            self.oc_enc = nn.Sequential(
                nn.Dropout(dropout * 0.5),
                nn.Linear(ocean_dim + 4, 8),
                nn.LayerNorm(8),
                nn.GELU(),
            )
            self.oc_film = nn.Linear(8, 32)  # gamma(16), beta(16)
            self.oc_eof = nn.Linear(8, K)
            nn.init.zeros_(self.oc_film.weight)
            nn.init.zeros_(self.oc_film.bias)
            nn.init.zeros_(self.oc_eof.weight)
            nn.init.zeros_(self.oc_eof.bias)

        self.eof_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(16 + 4, K),
        )
        nn.init.zeros_(self.eof_head[-1].weight)
        nn.init.zeros_(self.eof_head[-1].bias)

    def mos_reg(self) -> torch.Tensor:
        t = self.w_mos
        lap = (t[:, :, 1:, :] - t[:, :, :-1, :]).pow(2).mean() + (t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean()
        return 3.0 * lap + 2.0 * t.pow(2).mean() + 1.0 * self.b_mos.pow(2).mean()

    def forward(self, xw_4deg: torch.Tensor, xl_120: torch.Tensor, season: torch.Tensor, oc: torch.Tensor) -> torch.Tensor:
        Wf = F.interpolate(self.w_mos, size=(120, 140), mode="bilinear", align_corners=False)
        bf = F.interpolate(self.b_mos, size=(120, 140), mode="bilinear", align_corners=False)
        base = torch.sum(xl_120 * Wf, dim=1, keepdim=True) + bf

        xin = xw_4deg if self.use_wide else xw_4deg[:, :, 2:17, 10:27]
        h = self.atm_cnn(xin)
        oc_eof = 0.0
        if self.use_ocean_film:
            oi = oc
            if self.training and self.cond_drop > 0:
                keep = (torch.rand(oi.shape[0], 1, device=oi.device) >= self.cond_drop).float()
                oi = oi * keep
            oh = self.oc_enc(torch.cat([oi, season], dim=1))
            g, b = self.oc_film(oh).chunk(2, dim=1)
            h = h * (1.0 + 0.4 * torch.tanh(g)) + 0.4 * torch.tanh(b)
            oc_eof = self.oc_eof(oh)

        coeffs = self.eof_head(torch.cat([h, season], dim=1)) + oc_eof
        syn = torch.einsum("bk,khw->bhw", coeffs, self.eof_basis)[:, None, :, :]
        return base + syn


def train_fast_gpu(
    model_fn,
    xw_tr, xl_tr, s_tr, oc_tr, y_tr,
    xw_ev, xl_ev, s_ev, oc_ev,
    w_flat_t, valid_flat_t, device,
    seeds=(42, 43, 44, 45, 46),
    epochs=40, batch_size=24, lr=1.2e-3, wd_base=0.8, wd_ocean=2.5,
    noise_std=0.22, mixup_prob=0.35, reg_weight=1.2,
):
    """GPU-resident training loop (10x faster than DataLoader CPU transfers!). Zero val/test peeking!"""
    # Move entire small fold (~140 samples) once to GPU VRAM!
    xw_t = torch.from_numpy(xw_tr).to(device)
    xl_t = torch.from_numpy(xl_tr).to(device)
    s_t = torch.from_numpy(s_tr).to(device)
    oc_t = torch.from_numpy(oc_tr).to(device)
    y_t = torch.from_numpy(y_tr).to(device)

    ev_t = (
        torch.from_numpy(xw_ev).to(device),
        torch.from_numpy(xl_ev).to(device),
        torch.from_numpy(s_ev).to(device),
        torch.from_numpy(oc_ev).to(device),
    )

    N = len(xw_t)
    bs = min(batch_size, max(8, N // 4))
    preds = []
    n_params = 0

    for seed in seeds:
        set_seed(seed)
        model = model_fn().to(device)
        n_params = sum(p.numel() for p in model.parameters())
        ema = copy.deepcopy(model).to(device)
        ema_decay = 0.94

        # Separate stronger weight decay on ocean branch vs rest!
        oc_params, other_params = [], []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "oc_" in pname:
                oc_params.append(p)
            else:
                other_params.append(p)
        param_groups = [{"params": other_params, "weight_decay": wd_base}]
        if oc_params:
            param_groups.append({"params": oc_params, "weight_decay": wd_ocean})

        opt = torch.optim.AdamW(param_groups, lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        for ep in range(epochs):
            model.train()
            perm_all = torch.randperm(N, device=device)
            for start in range(0, N - bs + 1, bs):
                idx = perm_all[start:start + bs]
                xw = xw_t[idx] + noise_std * torch.randn_like(xw_t[idx])
                xl = xl_t[idx] + (noise_std * 0.5) * torch.randn_like(xl_t[idx])
                sb = s_t[idx]
                oc = oc_t[idx] + noise_std * torch.randn_like(oc_t[idx])
                yb = y_t[idx]

                if mixup_prob > 0 and torch.rand(1).item() < mixup_prob:
                    lam = float(np.random.beta(0.4, 0.4))
                    mp = torch.randperm(bs, device=device)
                    xw = lam * xw + (1.0 - lam) * xw[mp]
                    xl = lam * xl + (1.0 - lam) * xl[mp]
                    sb = lam * sb + (1.0 - lam) * sb[mp]
                    oc = lam * oc + (1.0 - lam) * oc[mp]
                    yb = lam * yb + (1.0 - lam) * yb[mp]

                opt.zero_grad(set_to_none=True)
                pred = model(xw, xl, sb, oc)
                pf = pred[:, 0].reshape(bs, -1)[:, valid_flat_t]
                yf = yb[:, 0].reshape(bs, -1)[:, valid_flat_t]
                loss = torch.sum(w_flat_t[None, :] * (pf - yf).pow(2), dim=1).mean()
                loss = loss + reg_weight * model.mos_reg()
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


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Round 6 Component Ablations & Fast GPU UltraReg-PhysFiLM on {device}", flush=True)

    paths = SubprojectPaths(__file__).ensure_dirs()
    raw_dir = paths.cache_dir / "lead1_raw_v1"
    exp_dir = paths.get_exp_dir("exp07_ablation_and_ultrareg")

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

    keys = [
        "raw_seas5",
        "bc_seas5",
        # Strict Analytical Ablations (isolating Local-Shift vs Wide-Atm vs Ocean/dSST!)
        "A1_PhysMOS_LocalOnly",
        "A2_PhysMOS_Local_plus_WideAtm",
        "A3_PhysMOS_Local_plus_Ocean",
        "A4_PhysMOS_OceanOnly",
        "A5_PhysMOS_Full_Wide_Ocean",
        # Fast GPU-Resident UltraReg-PhysFiLM Deep Models & Strict Ablations
        "D1_UltraReg_Narrow_NoOcean",
        "D2_UltraReg_Wide_NoOcean",
        "D3_UltraReg_Wide_OceanFiLM",
        "D4_UltraReg_Wide_OceanFiLM_sqanom",
        # Properly Variance-Calibrated Deep + Physical Hybrids
        "H1_Hybrid_D3_plus_A5_cal",
        "H2_Hybrid_D3_D4_plus_A5_cal",
    ]

    oof_z = {k: [] for k in keys}
    oof_mm = {k: [] for k in keys}
    oof_abs = {k: [] for k in keys}
    oof_obs_mm, oof_obs_z, oof_obs_abs, oof_clim_mm, oof_m, oof_y = [], [], [], [], [], []
    pcounts = {}

    for fname, tr_end, ev_start, ev_end in folds:
        tf0 = time.time()
        tr_m = np.asarray(dates <= tr_end)
        ev_m = np.asarray((dates >= ev_start) & (dates <= ev_end))
        pack = build_fold_tensors(
            obs_mm, seas5_mm, atm_l1, atm_l0, atm_l2, fcst_sst_l1, fcst_sst_l0,
            ersst_lags, ersst_lats, ersst_lons, valid_mask, dates, months, tr_m,
        )
        tf_o, tf_s = pack["tf_o"], pack["tf_s"]
        y_sq = pack["y_sqstd"].astype(np.float64)
        y_sqanom = pack["y_sqanom"].astype(np.float64)
        xl_v = pack["x_local_120"][:, :, valid_mask].astype(np.float64)
        f_tp_both = xl_v[:, [0, 2, 3, 4, 5, 1, 6], :]
        f_circ_lp = xl_v[:, 12:17, :]
        X_w = pack["X_wide_lp"].astype(np.float64)
        X_oc = pack["ocean_idx"].astype(np.float64)

        bc_mm = np.maximum(tf_o.clim_mm[months[ev_m] - 1] + tf_s.to_abs_anom(seas5_v[ev_m], months[ev_m]), 0.0)
        fz = {"raw_seas5": pack["s_sqstd"][ev_m].astype(np.float64), "bc_seas5": tf_o.to_sqrt_std(bc_mm, months[ev_m])}
        fmm = {"raw_seas5": seas5_v[ev_m].astype(np.float64), "bc_seas5": bc_mm}
        fabs = {"raw_seas5": tf_s.to_abs_anom(seas5_v[ev_m], months[ev_m]), "bc_seas5": tf_o.to_abs_anom(bc_mm, months[ev_m])}

        # --- Analytical Strict Ablations (Warm AMJJAS / Cold ONDJFM) ---
        m_ev = months[ev_m]
        p_loc = np.zeros((int(ev_m.sum()), y_sq.shape[1]))
        p_wide = np.zeros_like(p_loc)
        p_oc = np.zeros_like(p_loc)

        # Warm (Apr-Sep)
        w_tr = tr_m & np.isin(months, [4, 5, 6, 7, 8, 9])
        w_ev_l = np.isin(m_ev, [4, 5, 6, 7, 8, 9])
        w_ev_g = ev_m & np.isin(months, [4, 5, 6, 7, 8, 9])
        if w_ev_l.any():
            fw = np.concatenate([f_tp_both, f_circ_lp], axis=1)
            p_loc[w_ev_l] = fit_locmos_regime(fw[w_tr], y_sq[w_tr], fw[w_ev_g], valid_mask, reg_alpha=12.0, sm_sig=3.5)
            p_wide[w_ev_l] = fit_global_tele_regime(X_w[w_tr], y_sq[w_tr], X_w[w_ev_g], valid_mask, reg_alpha=18.0, sm_sig=3.5)
            p_oc[w_ev_l] = fit_global_tele_regime(X_oc[w_tr], y_sq[w_tr], X_oc[w_ev_g], valid_mask, reg_alpha=15.0, sm_sig=4.0)

        # Cold (Oct-Mar)
        c_tr = tr_m & np.isin(months, [10, 11, 12, 1, 2, 3])
        c_ev_l = np.isin(m_ev, [10, 11, 12, 1, 2, 3])
        c_ev_g = ev_m & np.isin(months, [10, 11, 12, 1, 2, 3])
        if c_ev_l.any():
            fc = np.concatenate([f_tp_both, f_circ_lp[:, [1, 3, 4]]], axis=1)
            p_loc_tp = fit_locmos_regime(f_tp_both[c_tr], y_sq[c_tr], f_tp_both[c_ev_g], valid_mask, reg_alpha=6.0, sm_sig=3.0)
            p_loc_c = fit_locmos_regime(fc[c_tr], y_sq[c_tr], fc[c_ev_g], valid_mask, reg_alpha=12.0, sm_sig=3.0)
            p_loc[c_ev_l] = 0.55 * p_loc_tp + 0.45 * p_loc_c
            p_wide[c_ev_l] = fit_global_tele_regime(X_w[c_tr], y_sq[c_tr], X_w[c_ev_g], valid_mask, reg_alpha=35.0, sm_sig=3.5)
            p_oc[c_ev_l] = fit_global_tele_regime(X_oc[c_tr], y_sq[c_tr], X_oc[c_ev_g], valid_mask, reg_alpha=15.0, sm_sig=4.0)

        fz["A1_PhysMOS_LocalOnly"] = p_loc
        fz["A2_PhysMOS_Local_plus_WideAtm"] = np.where(w_ev_l[:, None], 0.55 * p_loc + 0.45 * p_wide, 0.85 * p_loc + 0.15 * p_wide)
        fz["A3_PhysMOS_Local_plus_Ocean"] = 0.75 * p_loc + 0.25 * p_oc
        fz["A4_PhysMOS_OceanOnly"] = p_oc
        fz["A5_PhysMOS_Full_Wide_Ocean"] = np.where(
            w_ev_l[:, None],
            0.45 * p_loc + 0.35 * p_wide + 0.20 * p_oc,
            0.72 * p_loc + 0.08 * p_wide + 0.20 * p_oc,
        )

        # --- Fast GPU-Resident UltraReg-PhysFiLM Models ---
        xw_4deg = F.avg_pool2d(torch.from_numpy(pack["x_wide"]), kernel_size=4, stride=4).numpy()
        xl_full = pack["x_local_120"]
        # Regime-clean local channel subsets (Warm: 12 ch = 7 tp/shift + 5 circ_lp; Cold: 10 ch = 7 tp/shift + 3 clean circ_lp)
        warm_loc_ids = [0, 1, 2, 3, 4, 5, 6, 12, 13, 14, 15, 16]
        cold_loc_ids = [0, 1, 2, 3, 4, 5, 6, 13, 15, 16]

        oc_feat = pack["ocean_idx"]
        seas = pack["season"]
        y_sqstd_g = pack["y_sqstd_grid"]
        sqanom_scale = float(np.std(pack["y_sqanom"][tr_m])) + 1e-6
        y_sqanom_g = np.zeros_like(y_sqstd_g)
        y_sqanom_g[:, 0, valid_mask] = pack["y_sqanom"] / sqanom_scale

        def run_ultrareg_wc(use_wide: bool, use_ocean: bool, is_sqanom: bool = False):
            out = np.zeros((int(ev_m.sum()), 120, 140), dtype=np.float32)
            n_p = 0
            target_g = y_sqanom_g if is_sqanom else y_sqstd_g
            target_raw = (pack["y_sqanom"] / sqanom_scale) if is_sqanom else pack["y_sqstd"]
            for s_months, l_ids, wd_b, reg_w in (
                ([4, 5, 6, 7, 8, 9], warm_loc_ids, 0.8, 1.2),
                ([10, 11, 12, 1, 2, 3], cold_loc_ids, 1.5, 2.0),  # Stronger reg in Cold to preserve clean shift-TP!
            ):
                s_tr = np.flatnonzero(tr_m & np.isin(months, s_months))
                s_ev_g = np.flatnonzero(ev_m & np.isin(months, s_months))
                s_ev_l = np.isin(m_ev, s_months)
                if len(s_ev_g) == 0:
                    continue
                eof_s = build_eof_grid(target_raw[s_tr], valid_mask, k=12)
                xl_sub = xl_full[:, l_ids]
                ps, n_p = train_fast_gpu(
                    lambda: UltraRegPhysFiLM(
                        xw_4deg.shape[1], len(l_ids), eof_s, ocean_dim=oc_feat.shape[1],
                        use_wide=use_wide, use_ocean_film=use_ocean, dropout=0.48, cond_drop=0.25,
                    ),
                    xw_4deg[s_tr], xl_sub[s_tr], seas[s_tr], oc_feat[s_tr], target_g[s_tr],
                    xw_4deg[s_ev_g], xl_sub[s_ev_g], seas[s_ev_g], oc_feat[s_ev_g],
                    w_flat_t, valid_flat_t, device,
                    seeds=(42, 43, 44, 45, 46), epochs=38, batch_size=24, lr=1.0e-3,
                    wd_base=wd_b, wd_ocean=2.5, noise_std=0.22, mixup_prob=0.35, reg_weight=reg_w,
                )
                out[s_ev_l] = ps
            v = out[:, valid_mask]
            if is_sqanom:
                v_sa = v * sqanom_scale
                return v_sa / tf_o.std_sqrt[m_ev - 1], tf_o.from_sqrt_anom(v_sa, m_ev), n_p
            return v, tf_o.from_sqrt_std(v, m_ev), n_p

        fz["D1_UltraReg_Narrow_NoOcean"], fmm["D1_UltraReg_Narrow_NoOcean"], pcounts["D1_UltraReg_Narrow_NoOcean"] = run_ultrareg_wc(False, False, False)
        fz["D2_UltraReg_Wide_NoOcean"], fmm["D2_UltraReg_Wide_NoOcean"], pcounts["D2_UltraReg_Wide_NoOcean"] = run_ultrareg_wc(True, False, False)
        fz["D3_UltraReg_Wide_OceanFiLM"], fmm["D3_UltraReg_Wide_OceanFiLM"], pcounts["D3_UltraReg_Wide_OceanFiLM"] = run_ultrareg_wc(True, True, False)
        fz["D4_UltraReg_Wide_OceanFiLM_sqanom"], fmm["D4_UltraReg_Wide_OceanFiLM_sqanom"], pcounts["D4_UltraReg_Wide_OceanFiLM_sqanom"] = run_ultrareg_wc(True, True, True)

        # Properly variance-calibrated Hybrids (matching SD so neither component drowns the other!)
        # Scale Deep D3/D4 to A5's SD before averaging (or equal-variance 45% Deep + 55% Physical MOS)
        sd_a5 = float(np.std(fz["A5_PhysMOS_Full_Wide_Ocean"])) + 1e-6
        sd_d3 = float(np.std(fz["D3_UltraReg_Wide_OceanFiLM"])) + 1e-6
        sd_d4 = float(np.std(fz["D4_UltraReg_Wide_OceanFiLM_sqanom"])) + 1e-6
        d3_cal = fz["D3_UltraReg_Wide_OceanFiLM"] * (sd_a5 / sd_d3)
        d4_cal = fz["D4_UltraReg_Wide_OceanFiLM_sqanom"] * (sd_a5 / sd_d4)

        fz["H1_Hybrid_D3_plus_A5_cal"] = 0.45 * d3_cal + 0.55 * fz["A5_PhysMOS_Full_Wide_Ocean"]
        fz["H2_Hybrid_D3_D4_plus_A5_cal"] = 0.25 * d3_cal + 0.25 * d4_cal + 0.50 * fz["A5_PhysMOS_Full_Wide_Ocean"]
        pcounts["H1_Hybrid_D3_plus_A5_cal"] = pcounts["D3_UltraReg_Wide_OceanFiLM"]
        pcounts["H2_Hybrid_D3_D4_plus_A5_cal"] = pcounts["D3_UltraReg_Wide_OceanFiLM"]

        for k in keys:
            if k not in fmm:
                fmm[k] = tf_o.from_sqrt_std(fz[k], m_ev)
            if k not in fabs:
                fabs[k] = tf_o.to_abs_anom(fmm[k], m_ev)
            oof_z[k].append(fz[k])
            oof_mm[k].append(fmm[k])
            oof_abs[k].append(fabs[k])

        oof_obs_mm.append(obs_v[ev_m])
        oof_obs_z.append(pack["y_sqstd"][ev_m])
        oof_obs_abs.append(tf_o.to_abs_anom(obs_v[ev_m], m_ev))
        oof_clim_mm.append(tf_o.clim_mm[m_ev - 1])
        oof_m.append(m_ev)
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

    print(f"\n=== ROUND 6 POOLED 3-FOLD OOS RESULTS (2014-2022, N={len(m_c)}m, 5 seeds/fold, ZERO-PEEK) ===", flush=True)
    summary = {}
    for k in keys:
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
            "params": pcounts.get(k, 0),
            "acc_abs": acc_abs, "tcc_abs": float(tcc_abs),
            "rmse_mm": rmse_m, "mae_mm": mae_m, "msess_mm": msess_m,
            "dACC_sq": d_acc, "dTCC_sq": float(d_tcc), "dSig_sq": float(d_sig), "dMSESS_sq": d_msess,
            "MJJAS": acc_w, "JJA": acc_jja, "NDJFM": acc_c,
            "SC_pct": sc, "HSS3c": hss3c, "CSI_eq": csi_eq,
            "sig_dACC_vs_seas5": sig,
        }
        print(
            f"  {k:34s} ({pcounts.get(k,0)/1e3:3.1f}k) | ACC_abs={acc_abs:.4f} RMSE={rmse_m:.2f} MSESS={msess_m:+.4f} | "
            f"dACC={d_acc:.4f} ({p_str}) dTCC={d_tcc:.4f} dMSESS={d_msess:+.4f} | "
            f"MJJAS={acc_w:.4f} JJA={acc_jja:.4f} NDJFM={acc_c:.4f} | HSS3c={hss3c:.4f} CSI={csi_eq:.4f}",
            flush=True,
        )

    (exp_dir / "round6_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s. Saved to {exp_dir}", flush=True)


if __name__ == "__main__":
    main()
