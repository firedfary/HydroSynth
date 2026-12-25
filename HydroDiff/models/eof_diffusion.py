"""Stage 2: Lightweight Physics-Guided Conditional Residual Diffusion (HydroDiff v2.0).

Implements the CorrDiff paradigm (Mardani et al., 2025) adapted for small-sample
monthly seasonal precipitation forecasting (~200-345 months):

    y_sqrt_std = mu_prior + r
    r  --(Area-Weighted Land EOF)-->  z_r  (top-K normalized modes, unit variance)
    z_r ~ p_theta(z_r | mu_eof, lead, month_sincos, ocean_pcs, wide_pcs)

By operating in compact area-weighted China land-EOF space:
  - The denoiser has only ~60k-180k parameters with heavy dropout & weight decay.
  - Zero-mean residual target has clean stationary statistics.
  - Vectorized DDIM sampling generates M=25-50 ensemble members in <0.5s on GPU,
    directly supporting calibrated probabilistic skill (CRPS, SSR, amp_ratio, HSS3, CSI).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .physics_prior import AreaWeightedEOF, EMAModel, StandardScalerNP, count_parameters


def cosine_beta_schedule(num_timesteps: int, s: float = 0.008, max_beta: float = 0.999) -> torch.Tensor:
    """Nichol & Dhariwal (2021) cosine noise schedule."""
    steps = num_timesteps + 1
    x = torch.linspace(0, num_timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / num_timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 1e-5, max_beta).float()


class SinusoidalTimestepEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class FiLMResBlock1D(nn.Module):
    """Residual block with AdaLN/FiLM conditioning on diffusion time + context."""

    def __init__(self, hidden_dim: int, cond_dim: int, dropout: float = 0.25):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.film1 = nn.Linear(cond_dim, hidden_dim * 2)
        self.film2 = nn.Linear(cond_dim, hidden_dim * 2)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        g1, b1 = self.film1(cond).chunk(2, dim=-1)
        h = self.norm1(x) * (1.0 + g1) + b1
        h = F.silu(h)
        h = self.drop(self.fc1(h))

        g2, b2 = self.film2(cond).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + g2) + b2
        h = F.silu(h)
        h = self.drop(self.fc2(h))
        return x + h


class ConditionalEOFResNet(nn.Module):
    """Compact conditional denoiser in land-EOF residual space.

    Predicts clean residual EOF coefficients `r_0` (`prediction_type='sample'`)
    or noise `eps` (`prediction_type='epsilon'`).
    """

    def __init__(
        self,
        eof_dim: int,
        cond_dim: int,
        hidden_dim: int = 96,
        n_blocks: int = 3,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.eof_dim = eof_dim
        self.time_mlp = nn.Sequential(
            SinusoidalTimestepEmbedding(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.in_proj = nn.Linear(eof_dim + cond_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [FiLMResBlock1D(hidden_dim, hidden_dim, dropout=dropout) for _ in range(n_blocks)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, eof_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t)
        c_emb = self.cond_mlp(cond)
        tc = t_emb + c_emb
        h = self.in_proj(torch.cat([x_t, cond], dim=-1))
        for blk in self.blocks:
            h = blk(h, tc)
        return self.out_proj(F.silu(self.out_norm(h)))


class EOFResidualDiffusion(nn.Module):
    """Lightweight cosine-schedule Gaussian diffusion engine in EOF residual space."""

    def __init__(
        self,
        num_timesteps: int = 200,
        prediction_type: str = "sample",
        clip_sample: float = 4.5,
    ):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.prediction_type = prediction_type
        self.clip_sample = clip_sample

        betas = cosine_beta_schedule(num_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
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
        cond_drop_prob: float = 0.15,
    ) -> torch.Tensor:
        B = x_0.shape[0]
        t = torch.randint(0, self.num_timesteps, (B,), device=x_0.device, dtype=torch.long)
        x_t, noise = self.q_sample(x_0, t)

        # Optional classifier-free conditioning dropout for small-sample regularization
        if cond_drop_prob > 0.0 and model.training:
            keep = (torch.rand(B, 1, device=x_0.device) >= cond_drop_prob).float()
            cond_in = cond * keep
        else:
            cond_in = cond

        out = model(x_t, t, cond_in)
        if self.prediction_type == "sample":
            target = x_0
            # Min-SNR-like gentle weighting so high-t steps don't drown out low-t structure
            alpha_bar = self.alphas_cumprod[t].unsqueeze(-1)
            snr = alpha_bar / torch.clamp(1.0 - alpha_bar, min=1e-5)
            w_t = torch.clamp(snr, max=5.0) / torch.clamp(snr, min=0.25)
            sq = w_t * (out - target) ** 2
        elif self.prediction_type == "epsilon":
            sq = (out - noise) ** 2
        else:
            raise ValueError(f"Unknown prediction_type={self.prediction_type!r}")

        if mode_weights is not None:
            sq = sq * mode_weights.unsqueeze(0)
        return sq.mean()

    @torch.no_grad()
    def ddim_sample(
        self,
        model: nn.Module,
        cond: torch.Tensor,
        num_inference_steps: int = 25,
        eta: float = 0.85,
        cfg_scale: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Vectorized DDIM sampling covering t=T-1 down to t=0 reliably."""
        device = cond.device
        B = cond.shape[0]
        K = model.eof_dim

        ts = np.unique(np.linspace(0, self.num_timesteps - 1, num_inference_steps).round().astype(np.int64))
        ts = ts[::-1].copy()

        x_t = torch.randn((B, K), device=device, generator=generator, dtype=torch.float32)

        for i, t_idx in enumerate(ts):
            t = torch.full((B,), int(t_idx), device=device, dtype=torch.long)
            prev_idx = int(ts[i + 1]) if i + 1 < len(ts) else -1

            if cfg_scale != 1.0:
                out_c = model(x_t, t, cond)
                out_u = model(x_t, t, torch.zeros_like(cond))
                model_out = out_u + cfg_scale * (out_c - out_u)
            else:
                model_out = model(x_t, t, cond)

            alpha_bar_t = self.alphas_cumprod[t].unsqueeze(-1)
            alpha_bar_prev = (
                self.alphas_cumprod[torch.full((B,), prev_idx, device=device, dtype=torch.long)].unsqueeze(-1)
                if prev_idx >= 0
                else torch.ones_like(alpha_bar_t)
            )

            if self.prediction_type == "sample":
                pred_x0 = model_out
                if self.clip_sample is not None:
                    pred_x0 = torch.clamp(pred_x0, -self.clip_sample, self.clip_sample)
                eps_pred = (x_t - torch.sqrt(alpha_bar_t) * pred_x0) / torch.sqrt(
                    torch.clamp(1.0 - alpha_bar_t, min=1e-8)
                )
            else:
                eps_pred = model_out
                pred_x0 = (x_t - torch.sqrt(1.0 - alpha_bar_t) * eps_pred) / torch.sqrt(
                    torch.clamp(alpha_bar_t, min=1e-8)
                )
                if self.clip_sample is not None:
                    pred_x0 = torch.clamp(pred_x0, -self.clip_sample, self.clip_sample)

            if prev_idx < 0:
                x_t = pred_x0
            else:
                sigma = eta * torch.sqrt(
                    torch.clamp(
                        (1.0 - alpha_bar_prev) / torch.clamp(1.0 - alpha_bar_t, min=1e-8)
                        * (1.0 - alpha_bar_t / torch.clamp(alpha_bar_prev, min=1e-8)),
                        min=0.0,
                    )
                )
                pred_dir = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma ** 2, min=0.0)) * eps_pred
                noise = torch.randn((B, K), device=device, generator=generator, dtype=torch.float32) if eta > 0 else 0.0
                x_t = torch.sqrt(alpha_bar_prev) * pred_x0 + pred_dir + sigma * noise

        return x_t


def train_and_sample_eof_diffusion(
    y_tr_sq: np.ndarray,
    prior_tr: np.ndarray,
    prior_te: np.ndarray,
    cond_tr: np.ndarray,
    cond_te: np.ndarray,
    land_mask: np.ndarray,
    lats: Optional[np.ndarray] = None,
    n_eofs: int = 32,
    hidden_dim: int = 48,
    n_blocks: int = 2,
    dropout: float = 0.35,
    num_timesteps: int = 200,
    num_inference_steps: int = 40,
    ddim_eta: float = 1.0,
    n_members: int = 40,
    epochs: int = 160,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    weight_decay: float = 8e-2,
    ema_decay: float = 0.96,
    cond_drop_prob: float = 0.25,
    cfg_scale: float = 1.0,
    prediction_type: str = "epsilon",
    residual_mean_scale: float = 0.0,
    spread_scale: float = 1.0,
    auto_calibrate_spread: bool = False,
    train_subset_mask: Optional[np.ndarray] = None,
    seed: int = 42,
    device: Optional[str] = None,
    sample_batch_members: int = 20,
) -> Dict[str, Union[np.ndarray, int, float]]:
    """Train Stage-2 EOF residual diffusion strictly on train and generate M members on test.

    Returns:
        dict with:
          - ens_te: [M, N_te, H, W] ensemble predictions in sqrt_std space
          - mean_te: [N_te, H, W] ensemble mean (prior + residual_mean_scale * mean(r_hat))
          - std_te: [N_te, H, W] ensemble spread (pixel-wise std across M members)
          - resid_mean_te: [N_te, H, W] diffusion residual mean
          - n_params: int
          - eof_var_explained: float (fraction of train residual variance captured by K EOFs)
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    mask_b = np.asarray(land_mask, dtype=bool)
    H, W = mask_b.shape

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Compute Stage-1 residuals strictly on train (optionally restricted to OOF rows)
    Ytr_c = np.nan_to_num(y_tr_sq.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    Ptr_c = np.nan_to_num(prior_tr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    Pte_c = np.nan_to_num(prior_te.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if train_subset_mask is not None and int(np.sum(train_subset_mask)) >= max(48, n_eofs + 16):
        sub = np.asarray(train_subset_mask, dtype=bool)
        Ytr_c = Ytr_c[sub]
        Ptr_c = Ptr_c[sub]
        cond_tr = cond_tr[sub]
    R_tr = Ytr_c - Ptr_c

    # Project residuals onto area-weighted land EOFs (unit-variance scaled)
    r_eof = AreaWeightedEOF(n_components=n_eofs, center=True, scale_pcs=True)
    Z_tr = r_eof.fit_transform(R_tr, mask_b, lats)  # [Ntr, K]
    eof_var_explained = float(np.sum(r_eof.explained_var_ratio_))

    # Also append compact prior EOF projection to conditioning so denoiser knows Stage-1 state
    n_prior_pcs = min(12, n_eofs, len(Ptr_c) - 1)
    p_eof = AreaWeightedEOF(n_components=n_prior_pcs, center=True, scale_pcs=True)
    p_pc_tr = p_eof.fit_transform(Ptr_c, mask_b, lats)
    p_pc_te = p_eof.transform(Pte_c)

    C_tr_raw = np.concatenate([cond_tr, p_pc_tr], axis=1)
    C_te_raw = np.concatenate([cond_te, p_pc_te], axis=1)
    cond_scaler = StandardScalerNP(clip=5.0)
    C_tr = cond_scaler.fit_transform(C_tr_raw)
    C_te = cond_scaler.transform(C_te_raw)

    z_tr_t = torch.from_numpy(Z_tr).to(dev)
    c_tr_t = torch.from_numpy(C_tr).to(dev)
    c_te_t = torch.from_numpy(C_te).to(dev)

    # Energy weighting (gentle sqrt weighting so higher-variance modes matter most without killing tails)
    evr = np.asarray(r_eof.explained_var_ratio_, dtype=np.float32)
    mw = np.sqrt(evr + 1e-6)
    mw = mw / (mw.mean() + 1e-12)
    mw_t = torch.from_numpy(mw).to(dev)

    model = ConditionalEOFResNet(
        eof_dim=Z_tr.shape[1],
        cond_dim=C_tr.shape[1],
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
        dropout=dropout,
    ).to(dev)
    n_params = count_parameters(model)
    ema = EMAModel(model, decay=ema_decay)

    diff = EOFResidualDiffusion(
        num_timesteps=num_timesteps,
        prediction_type=prediction_type,
        clip_sample=4.5,
    ).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    N = len(Z_tr)
    last_loss = 0.0
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N, device=dev)
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            loss = diff.compute_loss(
                model,
                z_tr_t[idx],
                c_tr_t[idx],
                mode_weights=mw_t,
                cond_drop_prob=cond_drop_prob,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model)
            last_loss = float(loss.item())
        scheduler.step()

    # Sample M ensemble members in vectorized chunks
    ema.shadow.eval()
    N_te = len(C_te)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed + 10007)

    sampled_z = []
    remaining = n_members
    while remaining > 0:
        m_chunk = min(sample_batch_members, remaining)
        c_rep = c_te_t.unsqueeze(0).expand(m_chunk, N_te, -1).reshape(m_chunk * N_te, -1)
        z_chunk = diff.ddim_sample(
            ema.shadow,
            c_rep,
            num_inference_steps=num_inference_steps,
            eta=ddim_eta,
            cfg_scale=cfg_scale,
            generator=gen,
        )
        sampled_z.append(z_chunk.reshape(m_chunk, N_te, -1).cpu().numpy())
        remaining -= m_chunk

    Z_ens = np.concatenate(sampled_z, axis=0)  # [M, N_te, K]
    R_ens = r_eof.inverse_transform(Z_ens.reshape(n_members * N_te, -1), to_grid=True)
    R_ens = R_ens.reshape(n_members, N_te, H, W)

    # Optional strictly train-only spread calibration (zero peek at test!)
    eff_spread_scale = float(spread_scale)
    resid_tr_var = float(np.var(R_tr[:, mask_b]))
    train_resid_std = float(math.sqrt(max(resid_tr_var, 0.0)))
    if auto_calibrate_spread:
        cal_n = min(48, len(c_tr_t))
        cal_m = min(16, n_members)
        cal_c = c_tr_t[:cal_n].unsqueeze(0).expand(cal_m, cal_n, -1).reshape(cal_m * cal_n, -1)
        cal_gen = torch.Generator(device=dev)
        cal_gen.manual_seed(seed + 5003)
        cal_z = diff.ddim_sample(
            ema.shadow,
            cal_c,
            num_inference_steps=num_inference_steps,
            eta=ddim_eta,
            cfg_scale=cfg_scale,
            generator=cal_gen,
        ).reshape(cal_m, cal_n, -1).cpu().numpy()
        cal_r = r_eof.inverse_transform(cal_z.reshape(cal_m * cal_n, -1), to_grid=True)
        cal_r = cal_r.reshape(cal_m, cal_n, H, W)
        # Pixel-wise unbiased RMS spread over land mask
        cal_var = np.var(cal_r[:, :, mask_b], axis=0, ddof=1)
        cal_rms = float(math.sqrt(max(float(np.mean(cal_var)) * (cal_m + 1.0) / cal_m, 1e-12)))
        if cal_rms > 1e-6:
            # Target train residual RMS with modest safety factor matching EOF variance fraction
            eff_spread_scale = float(np.clip(train_resid_std / cal_rms, 0.25, 2.5))

    # Combine Stage-1 prior + residual ensemble (optional shrinkage on residual mean & spread scale)
    r_mean = R_ens.mean(axis=0)
    r_anom = (R_ens - r_mean[None, ...]) * eff_spread_scale
    ens_te = Pte_c[None, ...] + residual_mean_scale * r_mean[None, ...] + r_anom
    # Zero out non-land pixels
    ens_te[:, :, ~mask_b] = 0.0
    mean_te = ens_te.mean(axis=0)
    std_te = ens_te.std(axis=0)

    z_ens_std = float(np.mean(Z_ens.std(axis=0)))
    return {
        "ens_te": ens_te.astype(np.float32),
        "mean_te": mean_te.astype(np.float32),
        "std_te": std_te.astype(np.float32),
        "resid_mean_te": r_mean.astype(np.float32),
        "n_params": int(n_params),
        "eof_var_explained": eof_var_explained,
        "spread_scale_used": eff_spread_scale,
        "z_ens_std": z_ens_std,
        "train_resid_std": train_resid_std,
        "final_train_loss": float(last_loss),
    }
