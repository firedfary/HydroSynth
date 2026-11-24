"""Ultra-compact (~8k-18k params) Anti-Overfitting Deep Architectures for Small-N Climate Prediction.

Designed specifically for N=120..300 monthly climate samples:
- WideSynopticEncoder: Operates on 4-deg synoptic wide Indo-Pacific-Eurasian grid (22x37),
  capturing WPSH, Indian Ocean, Maritime Continent, and Rossby wave trains with only ~4k params!
- OceanFiLMNano: Compact ~1.5k-param nonlinear FiLM modulator on 10 canonical physical ocean/dSST
  indices + 6 Indo-Pacific SST EOF PCs (models asymmetric El Nino/La Nina & ENSO x IOBW interactions!).
- LowRankEOFDecoder: Maps the Ocean-FiLM-modulated synoptic latent vector onto the leading K=16..20
  China precipitation spatial EOF modes (only ~500 params — completely eliminates pixel-decoder overfitting!).
- SmoothSpatialBasisMOS: Differentiable coarse-grid (10x12 -> 120x140) spatially-varying local-shift MOS
  with explicit Laplacian spatial smoothness regularization.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(ch: int) -> nn.GroupNorm:
    for g in (4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


class SmoothSpatialBasisMOS(nn.Module):
    """Differentiable smooth spatially-varying local-shift & circulation MOS (~2.5k params)."""

    def __init__(self, local_ch: int, grid_hw: tuple[int, int] = (10, 12), season_mod: bool = False):
        super().__init__()
        self.season_mod = season_mod
        Hg, Wg = grid_hw
        self.w0 = nn.Parameter(torch.zeros(1, local_ch, Hg, Wg))
        with torch.no_grad():
            self.w0[:, 0].fill_(0.06)
        if season_mod:
            self.ws = nn.Parameter(torch.zeros(1, local_ch, Hg, Wg))
            self.wc = nn.Parameter(torch.zeros(1, local_ch, Hg, Wg))
        self.bias = nn.Parameter(torch.zeros(1, 1, Hg, Wg))

    def forward(self, x_local_120: torch.Tensor, season: torch.Tensor) -> torch.Tensor:
        Wc = self.w0.expand(x_local_120.shape[0], -1, -1, -1)
        if self.season_mod:
            Wc = Wc + season[:, 0:1, None, None] * self.ws + season[:, 1:2, None, None] * self.wc
        Wf = F.interpolate(Wc, size=(120, 140), mode="bilinear", align_corners=False)
        bf = F.interpolate(self.bias, size=(120, 140), mode="bilinear", align_corners=False)
        return torch.sum(x_local_120 * Wf, dim=1, keepdim=True) + bf

    def smoothness_penalty(self) -> torch.Tensor:
        def _reg(t):
            lap_y = (t[:, :, 1:, :] - t[:, :, :-1, :]).pow(2).mean()
            lap_x = (t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean()
            return 2.0 * (lap_y + lap_x) + 1.0 * t.pow(2).mean()

        p = _reg(self.w0) + 0.5 * self.bias.pow(2).mean()
        if self.season_mod:
            p = p + _reg(self.ws) + _reg(self.wc)
        return p


class NanoPhysFiLMNet(nn.Module):
    """Ultra-compact (~10k-18k params) Wide-Domain + Ocean-FiLM + Spatial-EOF + SmoothMOS Network."""

    def __init__(
        self,
        wide_ch: int,
        local_ch: int,
        eof_basis_grid: torch.Tensor,  # (K, 120, 140)
        ocean_feat_dim: int = 16,      # 10 canonical indices + 6 Indo-Pacific SST EOFs
        latent_dim: int = 20,
        dropout: float = 0.45,
        use_wide: bool = True,
        use_ocean_film: bool = True,
        use_mos_branch: bool = True,
        season_mod_mos: bool = False,
        cond_drop: float = 0.25,
    ):
        super().__init__()
        self.register_buffer("eof_basis", eof_basis_grid)
        K = eof_basis_grid.shape[0]
        self.use_wide = use_wide
        self.use_ocean_film = use_ocean_film
        self.use_mos_branch = use_mos_branch
        self.cond_drop = cond_drop

        if use_mos_branch:
            self.mos = SmoothSpatialBasisMOS(local_ch=local_ch, grid_hw=(10, 12), season_mod=season_mod_mos)
        else:
            # Pure neural mode: smooth spatial tp skip (only 120 params)
            self.tp_scale = nn.Parameter(torch.full((1, 1, 10, 12), 0.08))

        # Ultra-compact synoptic CNN operating on 4x downsampled wide grid (22x37) or narrow (15x17)
        self.atm_cnn = nn.Sequential(
            nn.Conv2d(wide_ch, 12, kernel_size=3, padding=1, bias=False),
            _gn(12),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.AvgPool2d(2),
            nn.Conv2d(12, 16, kernel_size=3, padding=1, bias=False),
            _gn(16),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.AdaptiveAvgPool2d((2, 3)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(16 * 6, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )

        # Compact Ocean/dSST FiLM Modulator (~1.5k params)
        # Learns asymmetric El Nino / La Nina & ENSO x IOBW interactions via GELU MLP!
        if use_ocean_film:
            self.ocean_mlp = nn.Sequential(
                nn.Dropout(dropout * 0.5),
                nn.Linear(ocean_feat_dim + 4, 20),
                nn.LayerNorm(20),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
            )
            self.film_gb = nn.Linear(20, latent_dim * 2)
            # Direct low-rank ocean-to-EOF projection (captures pure SST teleconnection even when atm is noisy!)
            self.ocean_eof = nn.Linear(20, K)
            nn.init.zeros_(self.film_gb.weight)
            nn.init.zeros_(self.film_gb.bias)
            nn.init.zeros_(self.ocean_eof.weight)
            nn.init.zeros_(self.ocean_eof.bias)

        # Low-rank synoptic EOF head from FiLM-modulated atmospheric latent
        self.eof_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(latent_dim + 4, K),
        )
        nn.init.zeros_(self.eof_head[-1].weight)
        nn.init.zeros_(self.eof_head[-1].bias)

    def regularization_loss(self) -> torch.Tensor:
        if self.use_mos_branch:
            return self.mos.smoothness_penalty()
        t = self.tp_scale
        return ((t[:, :, 1:, :] - t[:, :, :-1, :]).pow(2).mean() + (t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean())

    def forward(
        self,
        x_wide_4deg: torch.Tensor,   # (B, C_w, 22, 37) wide or cropped narrow
        x_local_120: torch.Tensor,   # (B, C_loc, 120, 140)
        season: torch.Tensor,        # (B, 4)
        ocean_feat: torch.Tensor,    # (B, 16)
    ) -> torch.Tensor:
        if self.use_mos_branch:
            base_120 = self.mos(x_local_120, season)
        else:
            sc = F.interpolate(self.tp_scale, size=(120, 140), mode="bilinear", align_corners=False)
            base_120 = sc * x_local_120[:, 0:1]

        x_in = x_wide_4deg if self.use_wide else x_wide_4deg[:, :, 2:17, 10:27]
        h_atm = self.atm_cnn(x_in)  # (B, latent_dim)

        ocean_eof_c = 0.0
        if self.use_ocean_film:
            o_in = ocean_feat
            if self.training and self.cond_drop > 0:
                keep = (torch.rand(o_in.shape[0], 1, device=o_in.device) >= self.cond_drop).float()
                o_in = o_in * keep
            o_h = self.ocean_mlp(torch.cat([o_in, season], dim=1))
            g, b = self.film_gb(o_h).chunk(2, dim=1)
            h_atm = h_atm * (1.0 + 0.5 * torch.tanh(g)) + 0.5 * torch.tanh(b)
            ocean_eof_c = self.ocean_eof(o_h)

        coeffs = self.eof_head(torch.cat([h_atm, season], dim=1)) + ocean_eof_c  # (B, K)
        synoptic_120 = torch.einsum("bk,khw->bhw", coeffs, self.eof_basis)[:, None, :, :]
        return base_120 + synoptic_120
