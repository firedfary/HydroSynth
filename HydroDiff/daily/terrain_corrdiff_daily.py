"""Translation-Equivariant Neural Architectures for HydroDiff v3 Daily & 0.1° CorrDiff.

Includes:
1. Deliverable A (Lead-0 Direct Daily S2S, 0.5° cropped 80x136 grid):
   - ``HurdleUNetFiLM``: Stage-1 zero-inflated hurdle model (4 threshold wet-day logits,
     unconditional sqrt mean, conditional wet sqrt mean, heteroscedastic residual scale).
   - ``DailyResDiffVPred``: Stage-2 v-prediction + Min-SNR (gamma=5) residual diffusion
     with fast DDIM + AR(1) temporally correlated noise sampling across Days 1..30.
2. Deliverable B (0.5° -> 0.1° Terrain-Guided CorrDiff, translation-equivariant):
   - ``TerrainUNetMean0p1``: Stage-1 residual U-Net with reflect padding & zero absolute
     positional embeddings (trains on 128x128 patches, infers cleanly on 360x640 China!).
   - ``TerrainResDiff0p1VPred``: Stage-2 v-prediction + Min-SNR (gamma=5) conditional
     residual diffusion conditioned on Stage-1 mean/sigma + 11ch DEM/ERA5/Edge-Laplacian.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Shared Diffusion Schedule (Cosine + v-prediction + Min-SNR gamma=5)
# ---------------------------------------------------------------------------

def cosine_alpha_bar(num_steps: int = 1000, s: float = 0.008) -> torch.Tensor:
    steps = num_steps + 1
    t = torch.linspace(0, num_steps, steps, dtype=torch.float64) / num_steps
    f = torch.cos(((t + s) / (1.0 + s)) * math.pi * 0.5) ** 2
    alpha_bar = f / f[0]
    alpha_bar = torch.clamp(alpha_bar[1:], min=1e-4, max=0.9999)
    return alpha_bar.float()


class CosineVPredSchedule:
    """Cosine-schedule v-prediction diffusion utilities with Min-SNR weighting."""

    def __init__(self, num_steps: int = 1000, min_snr_gamma: float = 5.0, device: str | torch.device = "cpu"):
        self.num_steps = int(num_steps)
        self.gamma = float(min_snr_gamma)
        ab = cosine_alpha_bar(num_steps).to(device)
        self.alpha_bar = ab
        self.sqrt_ab = torch.sqrt(ab)
        self.sqrt_1m_ab = torch.sqrt(1.0 - ab)
        self.snr = ab / torch.clamp(1.0 - ab, min=1e-6)
        # Min-SNR weighting adapted for v-prediction: min(snr, gamma) / (snr + 1)
        # Ref: Hang et al. (2023) ICCV, Eq. (8) for v-prediction
        self.v_weight = torch.minimum(self.snr, torch.full_like(self.snr, self.gamma)) / (self.snr + 1.0)

    def to(self, device: str | torch.device) -> "CosineVPredSchedule":
        self.alpha_bar = self.alpha_bar.to(device)
        self.sqrt_ab = self.sqrt_ab.to(device)
        self.sqrt_1m_ab = self.sqrt_1m_ab.to(device)
        self.snr = self.snr.to(device)
        self.v_weight = self.v_weight.to(device)
        return self

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward noising returning ``(x_t, v_target)``."""
        s_ab = self.sqrt_ab[t][:, None, None, None]
        s_1m = self.sqrt_1m_ab[t][:, None, None, None]
        xt = s_ab * x0 + s_1m * eps
        v = s_ab * eps - s_1m * x0
        return xt, v

    def v_to_x0_eps(self, xt: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s_ab = self.sqrt_ab[t][:, None, None, None]
        s_1m = self.sqrt_1m_ab[t][:, None, None, None]
        x0 = s_ab * xt - s_1m * v
        eps = s_ab * v + s_1m * xt
        return x0, eps

    def loss_weight(self, t: torch.Tensor) -> torch.Tensor:
        return self.v_weight[t][:, None, None, None]

    def make_ddim_timesteps(self, steps: int) -> np.ndarray:
        idx = np.linspace(self.num_steps - 1, 0, int(steps)).round().astype(np.int64)
        return np.unique(idx)[::-1].copy()


# ---------------------------------------------------------------------------
# Shared Building Blocks (GroupNorm + SiLU + Reflect Conv + FiLM / Time Emb)
# ---------------------------------------------------------------------------

def _gn(ch: int) -> nn.GroupNorm:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


class SinusoidalEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlockFiLM(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        cond_dim: int = 0,
        dropout: float = 0.0,
        pad_mode: str = "reflect",
    ):
        super().__init__()
        self.norm1 = _gn(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, padding_mode=pad_mode)
        self.norm2 = _gn(out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, padding_mode=pad_mode)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.cond_proj = nn.Linear(cond_dim, out_ch * 2) if cond_dim > 0 else None
        if self.cond_proj is not None:
            nn.init.zeros_(self.cond_proj.weight)
            nn.init.zeros_(self.cond_proj.bias)

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.norm2(h)
        if self.cond_proj is not None and cond is not None:
            gb = self.cond_proj(cond)
            gamma, beta = gb.chunk(2, dim=-1)
            h = h * (1.0 + 0.5 * torch.tanh(gamma)[:, :, None, None]) + 0.5 * torch.tanh(beta)[:, :, None, None]
        h = self.conv2(self.drop(F.silu(h)))
        return h + self.skip(x)


class CompactUNet(nn.Module):
    """Translation-equivariant 3-scale Residual U-Net with optional FiLM conditioning."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        base_ch: int = 32,
        cond_dim: int = 0,
        dropout: float = 0.05,
        pad_mode: str = "reflect",
    ):
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 3
        self.stem = nn.Conv2d(in_ch, c1, 3, padding=1, padding_mode=pad_mode)

        self.enc1 = ResBlockFiLM(c1, c1, cond_dim, dropout, pad_mode)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, padding_mode=pad_mode)

        self.enc2 = ResBlockFiLM(c2, c2, cond_dim, dropout, pad_mode)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1, padding_mode=pad_mode)

        self.mid1 = ResBlockFiLM(c3, c3, cond_dim, dropout, pad_mode)
        self.mid2 = ResBlockFiLM(c3, c3, cond_dim, dropout, pad_mode)

        self.dec2 = ResBlockFiLM(c3 + c2, c2, cond_dim, dropout, pad_mode)
        self.dec1 = ResBlockFiLM(c2 + c1, c1, cond_dim, dropout, pad_mode)

        self.head = nn.Sequential(
            _gn(c1),
            nn.SiLU(),
            nn.Conv2d(c1, out_ch, 3, padding=1, padding_mode=pad_mode),
        )

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        h0 = self.stem(x)
        h1 = self.enc1(h0, cond)
        h2 = self.enc2(self.down1(h1), cond)
        m = self.mid2(self.mid1(self.down2(h2), cond), cond)
        u2 = F.interpolate(m, size=h2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, h2], dim=1), cond)
        u1 = F.interpolate(d2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, h1], dim=1), cond)
        return self.head(d1)


# ---------------------------------------------------------------------------
# Deliverable A: HydroDiff-Daily-Direct (ZIDF Hurdle + AR(1) Residual Diff)
# ---------------------------------------------------------------------------

class HurdleUNetFiLM(nn.Module):
    """Stage-1 ZIDF Hurdle Model anchored on train-fitted daily DOY climatology.

    Outputs:
      - ``logits_wet``: (B, 4, H, W) residual logits over clim logits for [>=0.1, >=1, >=10, >=25 mm/d]
      - ``mu_sq``: (B, H, W) unconditional expected sqrt(mm/day)
      - ``mu_wet_sq``: (B, H, W) conditional expected sqrt(mm/day | P >= 0.1)
      - ``sigma_sq``: (B, H, W) predicted heteroscedastic residual std in sqrt(mm/day)
    """

    def __init__(self, in_ch: int = 28, c_dim: int = 13, base_ch: int = 32, dropout: float = 0.08):
        super().__init__()
        self.cond_mlp = nn.Sequential(
            nn.Linear(c_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        # Out channels: 4 threshold logits + 1 delta_mu_sq + 1 delta_wet_sq + 1 log_sigma = 7
        self.unet = CompactUNet(in_ch=in_ch, out_ch=7, base_ch=base_ch, cond_dim=64, dropout=dropout)
        # Initialize final conv small so predictions start cleanly at DOY climatology
        nn.init.zeros_(self.unet.head[-1].weight)
        nn.init.zeros_(self.unet.head[-1].bias)

    def forward(
        self,
        x_sp: torch.Tensor,
        c_vec: torch.Tensor,
        clim_sq: torch.Tensor,
        clim_logits: torch.Tensor,
        clim_std_sq: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        ce = self.cond_mlp(c_vec)
        out = self.unet(x_sp, ce)
        d_logits = out[:, 0:4]
        d_mu = out[:, 4]
        d_wet = out[:, 5]
        d_lsig = out[:, 6]

        logits_wet = clim_logits + 3.0 * torch.tanh(d_logits / 3.0)
        mu_sq = F.softplus(clim_sq + d_mu, beta=2.5)
        mu_wet_sq = F.softplus(clim_sq * 1.35 + 0.35 + d_wet, beta=2.0)
        # Scale sigma around DOY climatological std, bounded reasonably to avoid collapse/explosion
        base_sig = torch.clamp(clim_std_sq, min=0.25)
        sigma_sq = torch.clamp(base_sig * torch.exp(0.75 * torch.tanh(d_lsig)), min=0.18, max=5.0)
        return {
            "logits_wet": logits_wet,
            "mu_sq": mu_sq,
            "mu_wet_sq": mu_wet_sq,
            "sigma_sq": sigma_sq,
        }


class DailyResDiffVPred(nn.Module):
    """Stage-2 v-prediction Residual Diffusion for normalized daily sqrt residuals."""

    def __init__(self, cond_ch: int = 28 + 3, c_dim: int = 13, base_ch: int = 32, dropout: float = 0.05):
        super().__init__()
        self.time_emb = SinusoidalEmb(64)
        self.cond_mlp = nn.Sequential(
            nn.Linear(64 + c_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        # Input: noisy residual r_t (1 ch) + conditioning (x_sp + [mu_sq, p_wet01, sigma_sq])
        self.unet = CompactUNet(in_ch=1 + cond_ch, out_ch=1, base_ch=base_ch, cond_dim=64, dropout=dropout)

    def forward(
        self,
        r_t: torch.Tensor,
        t: torch.Tensor,
        cond_sp: torch.Tensor,
        c_vec: torch.Tensor,
    ) -> torch.Tensor:
        te = self.time_emb(t)
        ce = self.cond_mlp(torch.cat([te, c_vec], dim=-1))
        return self.unet(torch.cat([r_t, cond_sp], dim=1), ce)


@torch.no_grad()
def sample_daily_ar1_ddim(
    diff_model: DailyResDiffVPred,
    sched: CosineVPredSchedule,
    cond_sp_days: torch.Tensor,     # (L, C, H, W) for L=30 days of one forecast
    c_vec_days: torch.Tensor,       # (L, c_dim)
    n_members: int = 20,
    ddim_steps: int = 12,
    ar1_rho: float = 0.55,
    seed: int = 123,
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    """Sample ``(n_members, L, H, W)`` normalized daily residuals with AR(1) temporal noise.

    Because the same AR(1) correlated Gaussian fields drive every member across lead days
    ``1..L``, wet/dry spell persistence and weekly/monthly aggregated variance remain realistic.
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    L, C, H, W = cond_sp_days.shape
    M = int(n_members)
    ts = sched.make_ddim_timesteps(ddim_steps)

    def _ar1_noise() -> torch.Tensor:
        z = torch.randn((M, L, 1, H, W), generator=gen, device=device, dtype=torch.float32)
        if ar1_rho > 0 and L > 1:
            s = math.sqrt(max(1.0 - ar1_rho ** 2, 1e-6))
            out = torch.empty_like(z)
            out[:, 0] = z[:, 0]
            for k in range(1, L):
                out[:, k] = ar1_rho * out[:, k - 1] + s * z[:, k]
            return out
        return z

    r = _ar1_noise()  # (M, L, 1, H, W)
    # Process all M * L fields in chunks to stay crisp & well under 17 GB VRAM
    cond_exp = cond_sp_days.unsqueeze(0).expand(M, L, C, H, W).reshape(M * L, C, H, W)
    cv_exp = c_vec_days.unsqueeze(0).expand(M, L, c_vec_days.shape[-1]).reshape(M * L, -1)
    chunk = 240  # ~240 x 32 x 80 x 136 fits effortlessly in ~1.5 GB VRAM

    for i, t_int in enumerate(ts):
        r_flat = r.reshape(M * L, 1, H, W)
        x0_all = torch.empty_like(r_flat)
        eps_all = torch.empty_like(r_flat)
        for s0 in range(0, M * L, chunk):
            s1 = min(s0 + chunk, M * L)
            t_b = torch.full((s1 - s0,), int(t_int), device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(str(device).startswith("cuda"))):
                v_pred = diff_model(r_flat[s0:s1], t_b, cond_exp[s0:s1], cv_exp[s0:s1]).float()
            x0_p, eps_p = sched.v_to_x0_eps(r_flat[s0:s1], v_pred, t_b)
            x0_p = torch.clamp(x0_p, -4.0, 5.5)
            x0_all[s0:s1] = x0_p
            eps_all[s0:s1] = eps_p

        if i < len(ts) - 1:
            t_next = int(ts[i + 1])
            s_ab_n = sched.sqrt_ab[t_next]
            s_1m_n = sched.sqrt_1m_ab[t_next]
            # DDIM eta=0 (deterministic mapping from correlated initial AR(1) noise preserves
            # exact temporal correlation smoothly without adding white-noise jitter!)
            r = (s_ab_n * x0_all + s_1m_n * eps_all).reshape(M, L, 1, H, W)
        else:
            r = x0_all.reshape(M, L, 1, H, W)

    return r.squeeze(2)  # (M, L, H, W)


# ---------------------------------------------------------------------------
# Deliverable B: Terrain-Guided 0.5° -> 0.1° CorrDiff (Translation-Equivariant)
# ---------------------------------------------------------------------------

class TerrainUNetMean0p1(nn.Module):
    """Stage-1 translation-equivariant terrain-guided mean/wet/sigma downscaler (0.5° -> 0.1°).

    Input ``x_in`` (15 ch): ``[coarse_sq, coarse_log1p, terrain_10ch, dem_edge_lap, sin_doy, cos_doy]``
    Outputs:
      - ``mu_sq``: expected 0.1° sqrt(mm/day) = softplus(coarse_sq + delta)
      - ``logit_wet1``: wet-day probability logit (P_0.1 >= 1.0 mm/day)
      - ``sigma_sq``: local sub-grid heteroscedastic residual std in sqrt(mm/day)
    """

    def __init__(self, in_ch: int = 15, base_ch: int = 32, dropout: float = 0.04):
        super().__init__()
        self.unet = CompactUNet(in_ch=in_ch, out_ch=3, base_ch=base_ch, cond_dim=0, dropout=dropout, pad_mode="reflect")
        nn.init.zeros_(self.unet.head[-1].weight)
        nn.init.zeros_(self.unet.head[-1].bias)

    def forward(self, x_in: torch.Tensor, coarse_sq: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.unet(x_in)
        d_mu = out[:, 0]
        logit_wet1 = out[:, 1]
        d_lsig = out[:, 2]
        mu_sq = F.softplus(coarse_sq + d_mu, beta=3.0)
        # Local sub-grid variance scales naturally with coarse sqrt intensity + bounded learned factor
        base_sig = 0.18 + 0.30 * torch.clamp(coarse_sq, min=0.0, max=12.0)
        sigma_sq = torch.clamp(base_sig * torch.exp(0.8 * torch.tanh(d_lsig)), min=0.10, max=4.5)
        return {
            "mu_sq": mu_sq,
            "logit_wet1": logit_wet1,
            "sigma_sq": sigma_sq,
        }


class TerrainResDiff0p1VPred(nn.Module):
    """Stage-2 translation-equivariant v-prediction residual diffusion (0.5° -> 0.1°)."""

    def __init__(self, cond_ch: int = 15 + 3, base_ch: int = 28, dropout: float = 0.04):
        super().__init__()
        self.time_emb = SinusoidalEmb(64)
        self.time_mlp = nn.Sequential(
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        # Input: noisy sub-grid residual r_t (1 ch) + cond_ch (x_in + [mu_sq, p_wet1, sigma_sq])
        self.unet = CompactUNet(
            in_ch=1 + cond_ch,
            out_ch=1,
            base_ch=base_ch,
            cond_dim=64,
            dropout=dropout,
            pad_mode="reflect",
        )

    def forward(self, r_t: torch.Tensor, t: torch.Tensor, cond_sp: torch.Tensor) -> torch.Tensor:
        te = self.time_mlp(self.time_emb(t))
        return self.unet(torch.cat([r_t, cond_sp], dim=1), te)


def _pad_to_mult(x: torch.Tensor, mult: int = 16) -> Tuple[torch.Tensor, Tuple[int, int]]:
    h, w = x.shape[-2:]
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return x, (0, 0)
    return F.pad(x, (0, pw, 0, ph), mode="reflect"), (ph, pw)


@torch.no_grad()
def infer_corrdiff_0p1_batch(
    stage1: TerrainUNetMean0p1,
    stage2: Optional[TerrainResDiff0p1VPred],
    sched: CosineVPredSchedule,
    x_in: torch.Tensor,           # (B, 15, H, W) e.g. H=360, W=640
    coarse_sq: torch.Tensor,      # (B, H, W)
    n_members: int = 8,
    ddim_steps: int = 10,
    seed: int = 42,
    device: str | torch.device = "cuda",
    residual_scale: float = 0.85,
) -> Dict[str, torch.Tensor]:
    """Run full-domain (360x640) translation-equivariant Stage-1 + optional Stage-2 sampling.

    Returns dict with ``mu_sq (B,H,W)``, ``p_wet1 (B,H,W)``, ``sigma_sq (B,H,W)``,
    and when ``stage2 is not None``, ``ens_sq (M, B, H, W)`` in sqrt(mm/day).
    """
    x_p, (ph, pw) = _pad_to_mult(x_in, 16)
    c_p, _ = _pad_to_mult(coarse_sq.unsqueeze(1), 16)
    c_p = c_p.squeeze(1)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(str(device).startswith("cuda"))):
        s1 = stage1(x_p, c_p)
    mu_sq_p = s1["mu_sq"].float()
    p_wet1_p = torch.sigmoid(s1["logit_wet1"].float())
    sigma_sq_p = s1["sigma_sq"].float()

    h_end = None if ph == 0 else -ph
    w_end = None if pw == 0 else -pw
    out = {
        "mu_sq": mu_sq_p[:, :h_end, :w_end],
        "p_wet1": p_wet1_p[:, :h_end, :w_end],
        "sigma_sq": sigma_sq_p[:, :h_end, :w_end],
    }

    if stage2 is None or n_members <= 0:
        return out

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    B, _, Hp, Wp = x_p.shape
    cond_sp = torch.cat(
        [x_p, mu_sq_p.unsqueeze(1) / 3.0, p_wet1_p.unsqueeze(1), sigma_sq_p.unsqueeze(1) / 2.0],
        dim=1,
    )
    ts = sched.make_ddim_timesteps(ddim_steps)

    ens_members = []
    # Process 1 member batch at a time (or chunk of B) to stay ultra-light on 17 GB VRAM
    for m in range(int(n_members)):
        r = torch.randn((B, 1, Hp, Wp), generator=gen, device=device, dtype=torch.float32)
        for i, t_int in enumerate(ts):
            t_b = torch.full((B,), int(t_int), device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(str(device).startswith("cuda"))):
                v_p = stage2(r, t_b, cond_sp).float()
            x0_p, eps_p = sched.v_to_x0_eps(r, v_p, t_b)
            x0_p = torch.clamp(x0_p, -3.5, 4.5)
            if i < len(ts) - 1:
                tn = int(ts[i + 1])
                r = sched.sqrt_ab[tn] * x0_p + sched.sqrt_1m_ab[tn] * eps_p
            else:
                r = x0_p
        r_crop = r.squeeze(1)[:, :h_end, :w_end]
        mem_sq = torch.clamp(out["mu_sq"] + residual_scale * out["sigma_sq"] * r_crop, min=0.0)
        ens_members.append(mem_sq)

    out["ens_sq"] = torch.stack(ens_members, dim=0)  # (M, B, H, W)
    return out
