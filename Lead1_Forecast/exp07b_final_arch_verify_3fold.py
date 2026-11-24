"""Round 7: Lock final flagship neural architecture (PhysFiLM_Net_Final) on 3-Fold 107m OOS (2014-2022)
before opening the blind 2023-2024.09 test set in Round 8!

Integrates every verified physical & anti-overfitting discovery into ONE clean PyTorch architecture:
  1. SmoothSpatialBasisMOS (8x10 coarse grid -> 120x140, Laplacian smoothness reg) on L1+LP shift-TP & local circ
  2. Wide Indo-Pacific-Eurasian Synoptic Pathway (orthogonal wide-domain circulation EOFs + 4-deg Wide CNN)
  3. Evolving Ocean / dSST Nonlinear FiLM Modulator (with regime-appropriate L2 regularization)
  4. Low-Rank Spatial-EOF Synoptic Reconstruction (K=16 modes)
  5. Dual-Target Training (sqrt_std + sqrt_anom) + 5-seed Zero-Peek Cosine+EMA!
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
from exp05a_seasonal_and_temporal_filter import ensure_atm_l2_cache, fit_global_tele_regime, fit_locmos_regime
from exp05b_flagship_deep_cv import build_eof_grid, build_fold_tensors, set_seed


class PhysFiLMNetFinal(nn.Module):
    """Flagship End-to-End Physics-Guided Wide-Domain Ocean-FiLM Network (~6k-8k params)."""

    def __init__(
        self,
        wide_ch: int,
        wide_eof_dim: int,
        local_ch: int,
        eof_basis_grid: torch.Tensor,
        ocean_dim: int = 10,
        use_wide: bool = True,
        use_ocean_film: bool = True,
        use_mos: bool = True,
        dropout: float = 0.45,
        cond_drop: float = 0.25,
    ):
        super().__init__()
        self.register_buffer("eof_basis", eof_basis_grid)
        K = eof_basis_grid.shape[0]
        self.use_wide = use_wide
        self.use_ocean_film = use_ocean_film
        self.use_mos = use_mos
        self.cond_drop = cond_drop

        # 1. Differentiable smooth spatial-shift MOS (or 1-ch smooth tp skip for pure-neural ablation)
        if use_mos:
            self.w_mos = nn.Parameter(torch.zeros(1, local_ch, 8, 10))
            with torch.no_grad():
                self.w_mos[:, 0].fill_(0.05)
            self.b_mos = nn.Parameter(torch.zeros(1, 1, 8, 10))
        else:
            self.tp_scale = nn.Parameter(torch.full((1, 1, 8, 10), 0.08))

        # 2. Wide Indo-Pacific-Eurasian Synoptic Encoder (EOF projection + compact 4-deg CNN)
        self.atm_cnn = nn.Sequential(
            nn.Conv2d(wide_ch, 10, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(2, 10),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.AvgPool2d(2),
            nn.Conv2d(10, 12, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(2, 12),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.AdaptiveAvgPool2d((2, 3)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(12 * 6, 16),
            nn.LayerNorm(16),
            nn.GELU(),
        )
        if use_wide:
            # Orthogonal wide-domain circulation EOF encoder (direct high-SNR synoptic pathway!)
            self.wide_eof_proj = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(wide_eof_dim, 16),
                nn.LayerNorm(16),
                nn.GELU(),
            )
            syn_dim = 32
        else:
            syn_dim = 16

        # 3. Compact Nonlinear Ocean / dSST FiLM Modulator
        if use_ocean_film:
            self.oc_enc = nn.Sequential(
                nn.Dropout(dropout * 0.5),
                nn.Linear(ocean_dim + 4, 10),
                nn.LayerNorm(10),
                nn.GELU(),
            )
            self.oc_film = nn.Linear(10, syn_dim * 2)
            self.oc_eof = nn.Linear(10, K)
            nn.init.zeros_(self.oc_film.weight)
            nn.init.zeros_(self.oc_film.bias)
            nn.init.zeros_(self.oc_eof.weight)
            nn.init.zeros_(self.oc_eof.bias)

        # 4. Low-Rank Spatial-EOF Synoptic Reconstruction Head
        self.eof_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(syn_dim + 4, K),
        )
        nn.init.zeros_(self.eof_head[-1].weight)
        nn.init.zeros_(self.eof_head[-1].bias)

    def mos_reg(self) -> torch.Tensor:
        if self.use_mos:
            t = self.w_mos
            lap = (t[:, :, 1:, :] - t[:, :, :-1, :]).pow(2).mean() + (t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean()
            return 3.0 * lap + 2.0 * t.pow(2).mean() + 1.0 * self.b_mos.pow(2).mean()
        t = self.tp_scale
        return (t[:, :, 1:, :] - t[:, :, :-1, :]).pow(2).mean() + (t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean()

    def forward(
        self,
        xw_4deg: torch.Tensor,
        xw_eof: torch.Tensor,
        xl_120: torch.Tensor,
        season: torch.Tensor,
        oc: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_mos:
            Wf = F.interpolate(self.w_mos, size=(120, 140), mode="bilinear", align_corners=False)
            bf = F.interpolate(self.b_mos, size=(120, 140), mode="bilinear", align_corners=False)
            base = torch.sum(xl_120 * Wf, dim=1, keepdim=True) + bf
        else:
            sc = F.interpolate(self.tp_scale, size=(120, 140), mode="bilinear", align_corners=False)
            base = sc * xl_120[:, 0:1]

        xin = xw_4deg if self.use_wide else xw_4deg[:, :, 2:17, 10:27]
        h_cnn = self.atm_cnn(xin)
        h = torch.cat([h_cnn, self.wide_eof_proj(xw_eof)], dim=1) if self.use_wide else h_cnn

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


def train_final_gpu(
    model_fn,
    xw_tr, xe_tr, xl_tr, s_tr, oc_tr, y_tr,
    xw_ev, xe_ev, xl_ev, s_ev, oc_ev,
    w_flat_t, valid_flat_t, device,
    seeds=(42, 43, 44, 45, 46),
    epochs=40, batch_size=24, lr=1.0e-3, wd_base=0.8, wd_wide=1.5, wd_ocean=2.5,
    noise_std=0.22, mixup_prob=0.35, reg_weight=1.2,
):
    xw_t = torch.from_numpy(xw_tr).to(device)
    xe_t = torch.from_numpy(xe_tr).to(device)
    xl_t = torch.from_numpy(xl_tr).to(device)
    s_t = torch.from_numpy(s_tr).to(device)
    oc_t = torch.from_numpy(oc_tr).to(device)
    y_t = torch.from_numpy(y_tr).to(device)
    ev_t = tuple(torch.from_numpy(a).to(device) for a in (xw_ev, xe_ev, xl_ev, s_ev, oc_ev))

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

        g_oc, g_wide, g_base = [], [], []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "oc_" in pname:
                g_oc.append(p)
            elif "wide_eof" in pname or "atm_cnn" in pname or "eof_head" in pname:
                g_wide.append(p)
            else:
                g_base.append(p)
        groups = [{"params": g_base, "weight_decay": wd_base}, {"params": g_wide, "weight_decay": wd_wide}]
        if g_oc:
            groups.append({"params": g_oc, "weight_decay": wd_ocean})

        opt = torch.optim.AdamW(groups, lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        for ep in range(epochs):
            model.train()
            perm_all = torch.randperm(N, device=device)
            for start in range(0, N - bs + 1, bs):
                idx = perm_all[start:start + bs]
                xw = xw_t[idx] + noise_std * torch.randn_like(xw_t[idx])
                xe = xe_t[idx] + noise_std * torch.randn_like(xe_t[idx])
                xl = xl_t[idx] + (noise_std * 0.5) * torch.randn_like(xl_t[idx])
                sb = s_t[idx]
                oc = oc_t[idx] + noise_std * torch.randn_like(oc_t[idx])
                yb = y_t[idx]
                if mixup_prob > 0 and torch.rand(1).item() < mixup_prob:
                    lam = float(np.random.beta(0.4, 0.4))
                    mp = torch.randperm(bs, device=device)
                    xw = lam * xw + (1.0 - lam) * xw[mp]
                    xe = lam * xe + (1.0 - lam) * xe[mp]
                    xl = lam * xl + (1.0 - lam) * xl[mp]
                    sb = lam * sb + (1.0 - lam) * sb[mp]
                    oc = lam * oc + (1.0 - lam) * oc[mp]
                    yb = lam * yb + (1.0 - lam) * yb[mp]

                opt.zero_grad(set_to_none=True)
                pred = model(xw, xe, xl, sb, oc)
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
    paths = SubprojectPaths(__file__).ensure_dirs()
    raw_dir = paths.cache_dir / "lead1_raw_v1"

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
        "F1_PureDL_WideEOF_OceanFiLM",
        "F2_PhysFiLM_Final_NoOcean",
        "F3_PhysFiLM_Final_Full_sqstd",
        "F4_PhysFiLM_Final_Full_sqanom",
        "F5_PhysFiLM_Final_DualTarget",
        "F6_Analytical_PhysMOS_Best",
        "F7_Flagship_DeepPhys_Hybrid",
    ]
    oof_z = {k: [] for k in keys}
    oof_mm = {k: [] for k in keys}
    oof_abs = {k: [] for k in keys}
    oof_obs_mm, oof_obs_z, oof_obs_abs, oof_clim_mm, oof_m, oof_y = [], [], [], [], [], []
    pcounts = {}

    for fname, tr_end, ev_start, ev_end in folds:
        tr_m = np.asarray(dates <= tr_end)
        ev_m = np.asarray((dates >= ev_start) & (dates <= ev_end))
        pack = build_fold_tensors(
            obs_mm, seas5_mm, atm_l1, atm_l0, atm_l2, fcst_sst_l1, fcst_sst_l0,
            ersst_lags, ersst_lats, ersst_lons, valid_mask, dates, months, tr_m,
        )
        tf_o, tf_s = pack["tf_o"], pack["tf_s"]
        m_ev = months[ev_m]

        xw_4deg = F.avg_pool2d(torch.from_numpy(pack["x_wide"]), kernel_size=4, stride=4).numpy()
        xe_wide = pack["X_wide_lp"].astype(np.float32)  # (T, 30)
        xl_full = pack["x_local_120"]
        oc_feat = pack["ocean_idx"]
        seas = pack["season"]

        warm_loc_ids = [0, 1, 2, 3, 4, 5, 6, 12, 13, 14, 15, 16]
        cold_loc_ids = [0, 1, 2, 3, 4, 5, 6, 13, 15, 16]

        y_sqstd_g = pack["y_sqstd_grid"]
        sqanom_scale = float(np.std(pack["y_sqanom"][tr_m])) + 1e-6
        y_sqanom_g = np.zeros_like(y_sqstd_g)
        y_sqanom_g[:, 0, valid_mask] = pack["y_sqanom"] / sqanom_scale

        bc_mm = np.maximum(tf_o.clim_mm[m_ev - 1] + tf_s.to_abs_anom(seas5_v[ev_m], m_ev), 0.0)
        fz = {"raw_seas5": pack["s_sqstd"][ev_m].astype(np.float64), "bc_seas5": tf_o.to_sqrt_std(bc_mm, m_ev)}
        fmm = {"raw_seas5": seas5_v[ev_m].astype(np.float64), "bc_seas5": bc_mm}
        fabs = {"raw_seas5": tf_s.to_abs_anom(seas5_v[ev_m], m_ev), "bc_seas5": tf_o.to_abs_anom(bc_mm, m_ev)}

        def run_final_wc(use_mos: bool, use_ocean: bool, is_sqanom: bool = False):
            out = np.zeros((int(ev_m.sum()), 120, 140), dtype=np.float32)
            n_p = 0
            target_g = y_sqanom_g if is_sqanom else y_sqstd_g
            target_raw = (pack["y_sqanom"] / sqanom_scale) if is_sqanom else pack["y_sqstd"]
            # Regime-adaptive regularization: Warm emphasizes wide circulation + ocean FiLM;
            # Cold applies stronger regularization to wide/ocean to protect crisp shift-TP skill!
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
                    seeds=(42, 43, 44, 45, 46), epochs=40, batch_size=24, lr=1.0e-3,
                    wd_base=wd_b, wd_wide=wd_w, wd_ocean=wd_o, noise_std=0.22, mixup_prob=0.35, reg_weight=reg_w,
                )
                out[s_ev_l] = ps
            v = out[:, valid_mask]
            if is_sqanom:
                v_sa = v * sqanom_scale
                return v_sa / tf_o.std_sqrt[m_ev - 1], tf_o.from_sqrt_anom(v_sa, m_ev), n_p
            return v, tf_o.from_sqrt_std(v, m_ev), n_p

        fz["F1_PureDL_WideEOF_OceanFiLM"], fmm["F1_PureDL_WideEOF_OceanFiLM"], pcounts["F1_PureDL_WideEOF_OceanFiLM"] = run_final_wc(False, True, False)
        fz["F2_PhysFiLM_Final_NoOcean"], fmm["F2_PhysFiLM_Final_NoOcean"], pcounts["F2_PhysFiLM_Final_NoOcean"] = run_final_wc(True, False, False)
        fz["F3_PhysFiLM_Final_Full_sqstd"], fmm["F3_PhysFiLM_Final_Full_sqstd"], pcounts["F3_PhysFiLM_Final_Full_sqstd"] = run_final_wc(True, True, False)
        fz["F4_PhysFiLM_Final_Full_sqanom"], fmm["F4_PhysFiLM_Final_Full_sqanom"], pcounts["F4_PhysFiLM_Final_Full_sqanom"] = run_final_wc(True, True, True)

        # F5: Dual-target pure Deep PhysFiLM ensemble (50% sqrt_std + 50% sqrt_anom)
        fz["F5_PhysFiLM_Final_DualTarget"] = 0.50 * fz["F3_PhysFiLM_Final_Full_sqstd"] + 0.50 * fz["F4_PhysFiLM_Final_Full_sqanom"]
        fmm["F5_PhysFiLM_Final_DualTarget"] = 0.50 * fmm["F3_PhysFiLM_Final_Full_sqstd"] + 0.50 * fmm["F4_PhysFiLM_Final_Full_sqanom"]
        pcounts["F5_PhysFiLM_Final_DualTarget"] = pcounts["F3_PhysFiLM_Final_Full_sqstd"]

        # F6: Analytical PhysMOS (A2/A5 blend across sqrt_std & sqrt_anom)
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
        fz["F6_Analytical_PhysMOS_Best"] = p_ana
        fmm["F6_Analytical_PhysMOS_Best"] = tf_o.from_sqrt_std(p_ana, m_ev)
        pcounts["F6_Analytical_PhysMOS_Best"] = 0

        # F7: Unshrunk Optimal Hybrid (55% Deep Dual-Target PhysFiLM + 45% Analytical PhysMOS scaled to matched optimal amplitude!)
        sd_dl = float(np.std(fz["F5_PhysFiLM_Final_DualTarget"])) + 1e-6
        sd_an = float(np.std(p_ana)) + 1e-6
        p_ana_up = p_ana * (sd_dl / sd_an)
        fz["F7_Flagship_DeepPhys_Hybrid"] = 0.55 * fz["F5_PhysFiLM_Final_DualTarget"] + 0.45 * p_ana_up
        fmm["F7_Flagship_DeepPhys_Hybrid"] = tf_o.from_sqrt_std(fz["F7_Flagship_DeepPhys_Hybrid"], m_ev)
        pcounts["F7_Flagship_DeepPhys_Hybrid"] = pcounts["F3_PhysFiLM_Final_Full_sqstd"]

        for k in keys:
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

    obs_mm_c = np.concatenate(oof_obs_mm, axis=0)
    obs_z_c = np.concatenate(oof_obs_z, axis=0)
    obs_abs_c = np.concatenate(oof_obs_abs, axis=0)
    clim_mm_c = np.concatenate(oof_clim_mm, axis=0)
    m_c = np.concatenate(oof_m, axis=0)
    y_c = np.concatenate(oof_y, axis=0)

    mse_clim_mm = float(np.mean(np.sum(w[None, :] * (clim_mm_c - obs_mm_c) ** 2, axis=1)))
    mse_clim_z = float(np.mean(np.sum(w[None, :] * (obs_z_c) ** 2, axis=1)))
    seas_acc_z_s = weighted_spatial_acc_series(np.concatenate(oof_z["raw_seas5"], axis=0), obs_z_c, w)

    print(f"\n=== ROUND 7 FINAL ARCH 3-FOLD OOS (2014-2022, N={len(m_c)}m, 5 seeds/fold, ZERO-PEEK) ===", flush=True)
    for k in keys:
        pz = np.concatenate(oof_z[k], axis=0)
        pmm = np.concatenate(oof_mm[k], axis=0)
        pabs = np.concatenate(oof_abs[k], axis=0)

        acc_z_s = weighted_spatial_acc_series(pz, obs_z_c, w)
        d_acc = float(np.mean(acc_z_s))
        _, d_tcc, _ = gridwise_tcc(pz, obs_z_c, w)
        d_msess = 1.0 - float(np.mean(np.sum(w[None, :] * (pz - obs_z_c) ** 2, axis=1))) / mse_clim_z

        acc_abs = float(np.mean(weighted_spatial_acc_series(pabs, obs_abs_c, w)))
        _, tcc_abs, _ = gridwise_tcc(pabs, obs_abs_c, w)
        mse_m = float(np.mean(np.sum(w[None, :] * (pmm - obs_mm_c) ** 2, axis=1)))
        rmse_m = float(np.sqrt(mse_m))
        mae_m = float(np.mean(np.sum(w[None, :] * np.abs(pmm - obs_mm_c), axis=1)))
        msess_m = 1.0 - mse_m / mse_clim_mm

        wm = np.isin(m_c, [5, 6, 7, 8, 9])
        jja = np.isin(m_c, [6, 7, 8])
        cm = np.isin(m_c, [11, 12, 1, 2, 3])
        acc_w, acc_jja, acc_c = float(np.mean(acc_z_s[wm])), float(np.mean(acc_z_s[jja])), float(np.mean(acc_z_s[cm]))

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

        print(
            f"  {k:32s} ({pcounts.get(k,0)/1e3:3.1f}k) | ACC_abs={acc_abs:.4f} RMSE={rmse_m:.2f} MAE={mae_m:.2f} MSESS={msess_m:+.4f} | "
            f"dACC={d_acc:.4f} ({p_str}) dTCC={d_tcc:.4f} dMSESS={d_msess:+.4f} | "
            f"MJJAS={acc_w:.4f} JJA={acc_jja:.4f} NDJFM={acc_c:.4f} | HSS3c={hss3c:.4f} CSI={csi_eq:.4f}",
            flush=True,
        )
    print(f"\nDone in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
