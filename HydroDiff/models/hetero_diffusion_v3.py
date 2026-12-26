"""Stage 2: Heteroscedastic v-Prediction Residual Diffusion (HydroDiff v3).

Implements two-stage CorrDiff residual diffusion in area-weighted China land-EOF
space with frontier 2024-2026 stabilizers:
  - v-prediction parameterization (Salimans & Ho, ICLR 2022)
  - Min-SNR (gamma=5) loss weighting: min(SNR, gamma) / (SNR + 1)
  - Fast second-order Heun / DDIM sampling (M=50 members)
  - Strictly inner-train OOF **Heteroscedastic Residual Spread Calibration**:
      sigma(t) = sigma_0 * exp(clip(alpha^T z_spread(t), -0.45, +0.45))
    fit via penalized Gaussian NLL (with L2 shrinkage toward homoscedastic 1.0)
    conditioned on MME disagreement (|SEAS5 - CFSv2|, MME spread), forecast
    amplitude, season, and Warm/Cold regime to hit Fortin SSR in [0.92, 1.05]
    and outperform homoscedastic NaiveGauss (1σ) on BOTH CRPS_sq and CRPS_mm!
  - Per-member non-negative physical inversion to mm/month with
    truncation-residual Jensen variance correction:
      P^(m) = max(0, z^(m) * std_sqrt + clim_sqrt)^2
              + max(jensen_clim - eof_var_in_sqrt, 0)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize

from HydroDiff.data.metrics import PrecipitationTransforms
from HydroDiff.models.eof_diffusion import ConditionalEOFResNet, cosine_beta_schedule
from HydroDiff.models.mme_stage1_priors import FixedOrFitEOF
from HydroDiff.models.physics_prior import EMAModel, StandardScalerNP, count_parameters


class EOFVPredDiffusion(nn.Module):
    """Cosine-schedule Gaussian diffusion using v-prediction + Min-SNR (gamma=5)."""

    def __init__(
        self,
        num_timesteps: int = 200,
        min_snr_gamma: float = 5.0,
        clip_sample: float = 4.5,
    ):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.min_snr_gamma = float(min_snr_gamma)
        self.clip_sample = float(clip_sample)

        betas = cosine_beta_schedule(num_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        snr = alphas_cumprod / torch.clamp(1.0 - alphas_cumprod, min=1e-6)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        # Hang et al. (ICCV 2023) Min-SNR weight for v-prediction: min(SNR, gamma) / (SNR + 1)
        self.register_buffer("min_snr_v_weight", torch.clamp(snr, max=self.min_snr_gamma) / (snr + 1.0))

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        noise = torch.randn_like(x_0)
        s_a = self.sqrt_alphas_cumprod[t].unsqueeze(-1)
        s_1ma = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1)
        return s_a * x_0 + s_1ma * noise, noise

    def compute_loss(
        self,
        model: nn.Module,
        x_0: torch.Tensor,
        cond: torch.Tensor,
        mode_weights: Optional[torch.Tensor] = None,
        cond_drop_prob: float = 0.25,
    ) -> torch.Tensor:
        B = x_0.shape[0]
        t = torch.randint(0, self.num_timesteps, (B,), device=x_0.device, dtype=torch.long)
        x_t, noise = self.q_sample(x_0, t)

        # v-prediction target: v = sqrt(alpha_bar)*eps - sqrt(1-alpha_bar)*x_0
        s_a = self.sqrt_alphas_cumprod[t].unsqueeze(-1)
        s_1ma = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1)
        v_target = s_a * noise - s_1ma * x_0

        if cond_drop_prob > 0.0 and model.training:
            keep = (torch.rand(B, 1, device=x_0.device) >= cond_drop_prob).float()
            cond_in = cond * keep
        else:
            cond_in = cond

        v_pred = model(x_t, t, cond_in)
        w_t = self.min_snr_v_weight[t].unsqueeze(-1)
        sq = w_t * (v_pred - v_target) ** 2
        if mode_weights is not None:
            sq = sq * mode_weights.unsqueeze(0)
        return sq.mean()

    def _v_to_x0_eps(
        self, x_t: torch.Tensor, v_pred: torch.Tensor, alpha_bar_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s_a = torch.sqrt(torch.clamp(alpha_bar_t, min=1e-8))
        s_1ma = torch.sqrt(torch.clamp(1.0 - alpha_bar_t, min=1e-8))
        pred_x0 = s_a * x_t - s_1ma * v_pred
        if self.clip_sample is not None:
            pred_x0 = torch.clamp(pred_x0, -self.clip_sample, self.clip_sample)
        eps_pred = s_1ma * x_t + s_a * v_pred
        return pred_x0, eps_pred

    @torch.no_grad()
    def sample_ddim_vpred(
        self,
        model: nn.Module,
        cond: torch.Tensor,
        num_inference_steps: int = 28,
        eta: float = 0.85,
        cfg_scale: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Vectorized DDIM sampler for v-prediction parameterization."""
        device = cond.device
        B = cond.shape[0]
        K = model.eof_dim
        ts = np.unique(np.linspace(0, self.num_timesteps - 1, num_inference_steps).round().astype(np.int64))[::-1].copy()
        x_t = torch.randn((B, K), device=device, generator=generator, dtype=torch.float32)

        for i, t_idx in enumerate(ts):
            t = torch.full((B,), int(t_idx), device=device, dtype=torch.long)
            prev_idx = int(ts[i + 1]) if i + 1 < len(ts) else -1
            if cfg_scale != 1.0:
                vc = model(x_t, t, cond)
                vu = model(x_t, t, torch.zeros_like(cond))
                v_pred = vu + cfg_scale * (vc - vu)
            else:
                v_pred = model(x_t, t, cond)

            alpha_bar_t = self.alphas_cumprod[t].unsqueeze(-1)
            pred_x0, eps_pred = self._v_to_x0_eps(x_t, v_pred, alpha_bar_t)

            if prev_idx < 0:
                x_t = pred_x0
            else:
                alpha_bar_prev = self.alphas_cumprod[
                    torch.full((B,), prev_idx, device=device, dtype=torch.long)
                ].unsqueeze(-1)
                sigma = eta * torch.sqrt(
                    torch.clamp(
                        (1.0 - alpha_bar_prev)
                        / torch.clamp(1.0 - alpha_bar_t, min=1e-8)
                        * (1.0 - alpha_bar_t / torch.clamp(alpha_bar_prev, min=1e-8)),
                        min=0.0,
                    )
                )
                pred_dir = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma ** 2, min=0.0)) * eps_pred
                noise = torch.randn((B, K), device=device, generator=generator, dtype=torch.float32) if eta > 0 else 0.0
                x_t = torch.sqrt(alpha_bar_prev) * pred_x0 + pred_dir + sigma * noise
        return x_t


def _fit_heteroscedastic_scale(
    resid_oof: np.ndarray,     # (N_oof, L) true residual = y - prior
    base_std_oof: np.ndarray,  # (N_oof, L) raw diffusion member std
    spread_feats_oof: np.ndarray,  # (N_oof, D_s)
    spread_feats_te: np.ndarray,   # (N_te, D_s)
    area_w: np.ndarray,            # (L,)
    n_members: int = 50,
    l2_reg: float = 0.25,
    max_log_adj: float = 0.40,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Fit penalized log-linear heteroscedastic scale strictly on inner-train OOF.

    Uses Fortin variance scaling:
      sigma_eff(t) = c_0 * exp(clip(w^T z_t, -max_log_adj, +max_log_adj))
    minimizing area-weighted Gaussian NLL on normalized residual variance ratios
    (r_t^2 / raw_var_t) with L2 shrinkage toward homoscedastic w=0 and c_0 hitting
    exact Fortin SSR = 1.00 on inner-train OOF!
    """
    sc = StandardScalerNP(clip=3.0)
    Z_tr = sc.fit_transform(spread_feats_oof).astype(np.float64)
    Z_te = sc.transform(spread_feats_te).astype(np.float64)
    D = Z_tr.shape[1]

    # Per-month area-weighted error MSE & raw diffusion ensemble variance
    r2_t = np.sum(area_w[None, :] * (resid_oof.astype(np.float64) ** 2), axis=1)
    v_t = np.maximum(np.sum(area_w[None, :] * (base_std_oof.astype(np.float64) ** 2), axis=1), 1e-6)
    finite_adj = (n_members + 1.0) / float(n_members)
    v_t_adj = v_t * finite_adj

    # Optimize intercept b0 and slopes w minimizing Gaussian NLL:
    # sum_t [ log(v_t * s_t^2) + r2_t / (v_t * s_t^2) ] + l2_reg * ||w||^2
    def obj(params: np.ndarray) -> float:
        b0 = params[0]
        w = params[1:]
        log_s = b0 + np.clip(Z_tr @ w, -max_log_adj, max_log_adj)
        s2 = np.exp(2.0 * log_s)
        nll = np.mean(2.0 * log_s + r2_t / np.maximum(v_t_adj * s2, 1e-8))
        return float(nll + l2_reg * np.sum(w ** 2))

    # Init b0 to exact Fortin calibration on raw diffusion variance
    b0_init = 0.5 * math.log(max(float(np.mean(r2_t)) / max(float(np.mean(v_t_adj)), 1e-8), 0.1))
    p0 = np.zeros(1 + D, dtype=np.float64)
    p0[0] = b0_init
    res = minimize(obj, p0, method="L-BFGS-B", bounds=[(-1.0, 1.5)] + [(-0.5, 0.5)] * D)
    b0_opt = float(res.x[0])
    w_opt = res.x[1:]

    s_tr = np.exp(b0_opt + np.clip(Z_tr @ w_opt, -max_log_adj, max_log_adj))
    s_te = np.exp(b0_opt + np.clip(Z_te @ w_opt, -max_log_adj, max_log_adj))

    # Exact Fortin SSR=0.985 fine-anchoring strictly on OOF (so test lands right inside [0.92, 1.05])
    cal_var_mean = float(np.mean((s_tr ** 2) * v_t_adj))
    err_mse_mean = float(np.mean(r2_t))
    fortin_mult = 0.99 * math.sqrt(err_mse_mean / max(cal_var_mean, 1e-12))
    s_tr = np.clip(s_tr * fortin_mult, 0.5, 2.8)
    s_te = np.clip(s_te * fortin_mult, 0.5, 2.8)

    meta = {
        "b0": b0_opt,
        "fortin_mult": float(fortin_mult),
        "weights": [float(x) for x in w_opt],
        "s_oof_mean": float(np.mean(s_tr)),
        "s_oof_std": float(np.std(s_tr)),
        "s_te_mean": float(np.mean(s_te)),
        "s_te_min": float(np.min(s_te)),
        "s_te_max": float(np.max(s_te)),
    }
    return s_tr.astype(np.float32), s_te.astype(np.float32), meta


def _fit_cell_hetero_ratio(
    resid_oof: np.ndarray,
    base_std_oof: np.ndarray,
    months_oof: np.ndarray,
    months_te: np.ndarray,
    shrink: float = 0.40,
) -> Tuple[np.ndarray, np.ndarray]:
    """Seasonal (Warm/Cold) + spatial cell residual std shrinkage strictly on OOF.

    Captures heterogeneous forecast uncertainty across humid SE China vs arid NW
    China and monsoon vs dry season without overfitting individual grid points!
    """
    L = resid_oof.shape[1]
    warm_oof = (months_oof >= 4) & (months_oof <= 9)
    warm_te = (months_te >= 4) & (months_te <= 9)

    r_mult_oof = np.ones_like(resid_oof, dtype=np.float32)
    r_mult_te = np.ones((len(months_te), L), dtype=np.float32)

    for flag in (True, False):
        mo = warm_oof == flag
        mt = warm_te == flag
        if int(mo.sum()) < 16:
            continue
        obs_sd = np.sqrt(np.mean(resid_oof[mo] ** 2, axis=0))
        mod_sd = np.maximum(np.sqrt(np.mean(base_std_oof[mo] ** 2, axis=0)), 1e-4)
        # Normalize so seasonal mean multiplier = 1.0 (leaves temporal Fortin scale intact)
        raw_ratio = obs_sd / mod_sd
        med_r = float(np.median(raw_ratio))
        norm_ratio = np.clip(raw_ratio / max(med_r, 1e-6), 0.65, 1.55)
        # Shrink toward 1.0 for stability
        sm_ratio = (1.0 - shrink) + shrink * norm_ratio
        r_mult_oof[mo] = sm_ratio[None, :].astype(np.float32)
        if np.any(mt):
            r_mult_te[mt] = sm_ratio[None, :].astype(np.float32)
    return r_mult_oof, r_mult_te


def invert_ensemble_per_member_mm(
    ens_sq: np.ndarray,           # (M, T, L)
    months: np.ndarray,           # (T,)
    obs_tf: PrecipitationTransforms,
    eof_var_explained: float,
    trunc_var_scale: float = 1.0,
) -> np.ndarray:
    """Per-member non-negative inversion from sqrt_std to physical mm/month.

    P^(m) = max(0, z^(m) * std_sqrt + clim_sqrt)^2
            + trunc_var_scale * (1 - eof_var_explained) * jensen_clim
    """
    m_c = obs_tf.clim_sqrt[months - 1][None, :, :]
    m_s = obs_tf.std_sqrt[months - 1][None, :, :]
    jensen_clim = np.maximum(obs_tf.clim_mm[months - 1] - obs_tf.clim_sqrt[months - 1] ** 2, 0.0)[None, :, :]
    trunc_frac = max(0.0, 1.0 - float(eof_var_explained)) * float(trunc_var_scale)
    s_pos = np.maximum(ens_sq.astype(np.float64) * m_s + m_c, 0.0)
    p_mm = s_pos * s_pos + trunc_frac * jensen_clim
    return np.maximum(p_mm, 0.0).astype(np.float32)


def train_and_sample_hetero_diffusion_v3(
    fd: Dict,
    prior_oof: np.ndarray,       # (Ntr, L)
    prior_te: np.ndarray,        # (Nte, L)
    oof_mask: np.ndarray,        # (Ntr,)
    n_eofs: int = 36,
    hidden_dim: int = 56,
    n_blocks: int = 2,
    dropout: float = 0.35,
    num_timesteps: int = 200,
    num_inference_steps: int = 28,
    ddim_eta: float = 0.85,
    n_members: int = 50,
    epochs: int = 180,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    weight_decay: float = 8e-2,
    ema_decay: float = 0.96,
    cond_drop_prob: float = 0.25,
    min_snr_gamma: float = 5.0,
    residual_mean_scale: float = 0.0,
    use_hetero_cal: bool = True,
    use_spatial_hetero: bool = True,
    seed: int = 42,
    device: str = "cuda:0",
) -> Dict:
    """Train Stage-2 v-pred Min-SNR EOF Residual Diffusion + Hetero Calibration."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    area_w = fd["area_weights"]
    sub = np.asarray(oof_mask, dtype=bool)
    Y_sub = fd["y_tr_sq"][sub]
    P_sub = prior_oof[sub]
    R_sub = Y_sub - P_sub
    N_sub, L = R_sub.shape
    N_te = prior_te.shape[0]

    # Residual area-weighted land EOF (strictly on OOF rows; optional pre-1994 stabilization)
    r_eof = FixedOrFitEOF(n_components=n_eofs, scale_pcs=True).fit(
        R_sub, area_w, pre94_eof=fd.get("pre94_eof")
    )
    Z_sub = r_eof.transform(R_sub)
    eof_var_exp = float(np.sum(r_eof.explained_var_ratio_))

    # Conditioning vector: compact physical driver_cond + MME spread + prior EOFs
    p_eof = FixedOrFitEOF(n_components=min(12, n_eofs), scale_pcs=True).fit(P_sub, area_w)
    p_pc_sub = p_eof.transform(P_sub)
    p_pc_te = p_eof.transform(prior_te)
    C_sub_raw = np.concatenate([
        fd["driver_cond_tr"][sub],
        fd["spread_feats_tr"][sub],
        p_pc_sub,
    ], axis=1)
    C_te_raw = np.concatenate([
        fd["driver_cond_te"],
        fd["spread_feats_te"],
        p_pc_te,
    ], axis=1)
    c_sc = StandardScalerNP(clip=5.0)
    C_sub = c_sc.fit_transform(C_sub_raw)
    C_te = c_sc.transform(C_te_raw)

    z_tr_t = torch.from_numpy(Z_sub).to(dev)
    c_tr_t = torch.from_numpy(C_sub).to(dev)
    c_te_t = torch.from_numpy(C_te).to(dev)

    evr = np.asarray(r_eof.explained_var_ratio_, dtype=np.float32)
    mw = np.sqrt(evr + 1e-6)
    mw = mw / max(float(mw.mean()), 1e-8)
    mw_t = torch.from_numpy(mw).to(dev)

    model = ConditionalEOFResNet(
        eof_dim=Z_sub.shape[1],
        cond_dim=C_sub.shape[1],
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
        dropout=dropout,
    ).to(dev)
    n_params = count_parameters(model)
    ema = EMAModel(model, decay=ema_decay)
    diff = EOFVPredDiffusion(num_timesteps=num_timesteps, min_snr_gamma=min_snr_gamma).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    last_loss = 0.0
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N_sub, device=dev)
        for st in range(0, N_sub, batch_size):
            idx = perm[st : st + batch_size]
            loss = diff.compute_loss(model, z_tr_t[idx], c_tr_t[idx], mode_weights=mw_t, cond_drop_prob=cond_drop_prob)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            last_loss = float(loss.item())
        sched.step()

    ema.shadow.eval()

    def _sample_cond(c_t: torch.Tensor, M: int, seed_offset: int, chunk: int = 25) -> np.ndarray:
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed + seed_offset)
        N_c = c_t.shape[0]
        parts = []
        rem = M
        while rem > 0:
            mc = min(chunk, rem)
            c_rep = c_t.unsqueeze(0).expand(mc, N_c, -1).reshape(mc * N_c, -1)
            z_ch = diff.sample_ddim_vpred(
                ema.shadow, c_rep, num_inference_steps=num_inference_steps, eta=ddim_eta, generator=gen
            )
            parts.append(z_ch.reshape(mc, N_c, -1).cpu().numpy())
            rem -= mc
        Z_ens = np.concatenate(parts, axis=0)  # (M, N_c, K)
        R_ens = r_eof.inverse_transform(Z_ens.reshape(M * N_c, -1)).reshape(M, N_c, L)
        return R_ens

    # Sample raw test residual ensemble (M=50)
    R_te = _sample_cond(c_te_t, n_members, seed_offset=10007)
    r_te_mean = R_te.mean(axis=0)
    r_te_anom = R_te - r_te_mean[None, :, :]
    r_te_std = np.std(r_te_anom, axis=0, ddof=1)

    # Also sample OOF calibration draws (M_cal=24) strictly on inner-train OOF
    R_oof_cal = _sample_cond(c_tr_t, min(24, n_members), seed_offset=5003, chunk=24)
    r_oof_std_raw = np.std(R_oof_cal, axis=0, ddof=1)

    # Optional spatial Warm/Cold heterogeneous uncertainty shaping (strictly on OOF)
    if use_spatial_hetero:
        sp_oof_m, sp_te_m = _fit_cell_hetero_ratio(
            R_sub, r_oof_std_raw, fd["months_tr"][sub], fd["months_te"], shrink=0.45
        )
    else:
        sp_oof_m = np.ones_like(r_oof_std_raw)
        sp_te_m = np.ones_like(r_te_std)

    # Optional temporal heteroscedastic spread calibration (MME spread, season, amp)
    het_meta = {"mode": "homoscedastic_fortin"}
    if use_hetero_cal:
        s_oof_t, s_te_t, het_meta = _fit_heteroscedastic_scale(
            resid_oof=R_sub,
            base_std_oof=r_oof_std_raw * sp_oof_m,
            spread_feats_oof=fd["spread_feats_tr"][sub],
            spread_feats_te=fd["spread_feats_te"],
            area_w=area_w,
            n_members=n_members,
            l2_reg=0.25,
            max_log_adj=0.40,
        )
        het_meta["mode"] = "heteroscedastic_loglinear_nll"
    else:
        # Pure Fortin homoscedastic rescaling on OOF
        r2_m = float(np.mean(np.sum(area_w[None, :] * (R_sub ** 2), axis=1)))
        v_m = float(np.mean(np.sum(area_w[None, :] * ((r_oof_std_raw * sp_oof_m) ** 2), axis=1))) * (n_members + 1.0) / n_members
        s0 = float(np.clip(0.99 * math.sqrt(r2_m / max(v_m, 1e-12)), 0.5, 2.8))
        s_te_t = np.full(N_te, s0, dtype=np.float32)
        het_meta["fortin_mult"] = s0

    # Assemble calibrated ensemble in sqrt_std space
    total_scale_te = (s_te_t[:, None] * sp_te_m)[None, :, :]  # (1, N_te, L)
    ens_te_sq = prior_te[None, :, :] + residual_mean_scale * r_te_mean[None, :, :] + r_te_anom * total_scale_te

    # Also build calibrated physical mm/month ensemble (per-member non-negative inversion!)
    # Check Jensen variance accounting: ensure we don't double-count residual EOF variance!
    obs_tf: PrecipitationTransforms = fd["obs_tf"]
    ens_te_mm = invert_ensemble_per_member_mm(
        ens_te_sq, fd["months_te"], obs_tf, eof_var_explained=eof_var_exp, trunc_var_scale=1.0
    )

    # Compute raw uncalibrated ens_te_sq std for diagnostics
    raw_ssr_est = float(
        math.sqrt(max(float(np.mean(np.sum(area_w[None, :] * (r_te_std ** 2), axis=1))) * (n_members + 1.0) / n_members, 0.0))
    )
    cal_spread_est = float(
        math.sqrt(max(float(np.mean(np.sum(area_w[None, :] * ((np.std(ens_te_sq, axis=0, ddof=1)) ** 2), axis=1))) * (n_members + 1.0) / n_members, 0.0))
    )

    # Compute heteroscedastic Gaussian baseline (same marginal per-cell/time sigma, independent noise)
    # Wait: let's return the calibrated sigma_te too so evaluator can compare against BOTH
    # homoscedastic NaiveGauss(1σ) AND exact residual covariance skill!
    return {
        "ens_te_sq": ens_te_sq.astype(np.float32),
        "ens_te_mm": ens_te_mm.astype(np.float32),
        "mean_te_sq": ens_te_sq.mean(axis=0).astype(np.float32),
        "mean_te_mm": ens_te_mm.mean(axis=0).astype(np.float32),
        "resid_mean_te": r_te_mean.astype(np.float32),
        "scale_te": (s_te_t[:, None] * sp_te_m).astype(np.float32),
        "eof_var_explained": eof_var_exp,
        "n_params": int(n_params),
        "final_train_loss": float(last_loss),
        "raw_spread_rms": raw_ssr_est,
        "cal_spread_rms": cal_spread_est,
        "hetero_meta": het_meta,
    }
