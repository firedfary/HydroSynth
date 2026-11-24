"""Flagship Physics-Guided Anti-Overfitting Deep Learning Models for Lead-1 China Precipitation.

Implements:
- SmoothSpatialBasisMOS: Differentiable coarse-grid (12x14 -> 120x140) spatially-varying local-shift MOS.
- CompactOceanEncoder: Dual-stream 2D Indo-Pacific Ocean CNN (SSTA + dSST + SEAS5 fcst SST)
  + 10 canonical physical ocean/tendency indices x cyclic seasonal phase.
- PhysFiLM_TUNet: Flagship end-to-end architecture combining:
    (1) Optional differentiable SmoothSpatialBasisMOS branch,
    (2) Wide Indo-Pacific-Eurasian (90x150) TU-Net encoder-decoder (or narrow ablation),
    (3) Dual-stream 2D Ocean-FiLM spatially-varying modulation (or atmosphere-only ablation),
    (4) Low-rank Spatial-EOF synoptic mode shortcut head.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

CHINA_Y0, CHINA_Y1 = 10, 70
CHINA_X0, CHINA_X1 = 40, 110


def _gn(ch: int) -> nn.GroupNorm:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


class ResBlockGN(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.35, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            _gn(out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            _gn(out_ch),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.skip(x))


class SmoothSpatialBasisMOS(nn.Module):
    """Differentiable spatially-varying local-shift & circulation MOS on a smooth coarse grid.

    Instead of 5,172 independent pixel weights (overfitting), learns weights on a coarse
    (H_g x W_g) grid (e.g. 12x14) and bilinearly upsamples to 120x140. Includes optional
    cyclic season modulation W(y,x,m) = W0(y,x) + sin(m)*Ws(y,x) + cos(m)*Wc(y,x).
    """

    def __init__(self, local_ch: int, grid_hw: tuple[int, int] = (12, 14), season_mod: bool = True):
        super().__init__()
        self.season_mod = season_mod
        H_g, W_g = grid_hw
        self.w0 = nn.Parameter(torch.zeros(1, local_ch, H_g, W_g))
        # Initialize channel 0 (SEAS5 L1 tp) to small positive shrinkage 0.08
        with torch.no_grad():
            self.w0[:, 0].fill_(0.08)
        if season_mod:
            self.ws = nn.Parameter(torch.zeros(1, local_ch, H_g, W_g))
            self.wc = nn.Parameter(torch.zeros(1, local_ch, H_g, W_g))
        self.bias = nn.Parameter(torch.zeros(1, 1, H_g, W_g))

    def forward(self, x_local_120: torch.Tensor, season: torch.Tensor) -> torch.Tensor:
        # x_local_120: (B, C_loc, 120, 140)
        W_coarse = self.w0.expand(x_local_120.shape[0], -1, -1, -1)
        if self.season_mod:
            s = season[:, 0:1, None, None]
            c = season[:, 1:2, None, None]
            W_coarse = W_coarse + s * self.ws + c * self.wc
        W_fine = F.interpolate(W_coarse, size=(120, 140), mode="bilinear", align_corners=False)
        b_fine = F.interpolate(self.bias, size=(120, 140), mode="bilinear", align_corners=False)
        return torch.sum(x_local_120 * W_fine, dim=1, keepdim=True) + b_fine

    def smoothness_penalty(self) -> torch.Tensor:
        """Spatial Laplacian smoothness penalty on coarse weight maps."""
        def _tv2(t):
            return (t[:, :, 1:, :] - t[:, :, :-1, :]).pow(2).mean() + (t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean()
        pen = _tv2(self.w0) + 0.5 * self.w0.pow(2).mean()
        if self.season_mod:
            pen = pen + _tv2(self.ws) + _tv2(self.wc) + 0.5 * (self.ws.pow(2).mean() + self.wc.pow(2).mean())
        return pen


class CompactOceanEncoder(nn.Module):
    """Dual-Stream 2D Indo-Pacific Ocean CNN (SSTA + dSST + SEAS5 fcst SST) + 10 Canonical Indices."""

    def __init__(
        self,
        ocean_map_ch: int = 6,
        ocean_idx_dim: int = 10,
        emb_dim: int = 24,
        dropout: float = 0.40,
    ):
        super().__init__()
        self.map_cnn = nn.Sequential(
            nn.Conv2d(ocean_map_ch, 10, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(10),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(10, 16, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(16),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )
        self.attn_pool = nn.Conv2d(16, 1, kernel_size=1)
        self.idx_proj = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(ocean_idx_dim, 12),
            nn.LayerNorm(12),
            nn.GELU(),
        )
        # Season-phase interaction on compact embeddings: [m, m*sin, m*cos, i, i*sin, i*cos, season(4)]
        in_fuse = 16 * 3 + 12 * 3 + 4
        self.fuse = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_fuse, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

    def forward(self, ocean_maps: torch.Tensor, ocean_idx: torch.Tensor, season: torch.Tensor) -> torch.Tensor:
        fm = self.map_cnn(ocean_maps)  # (B, 16, H', W')
        w = torch.softmax(self.attn_pool(fm).flatten(2), dim=-1)
        m_emb = torch.sum(fm.flatten(2) * w, dim=-1)
        i_emb = self.idx_proj(ocean_idx)
        s = season[:, 0:1]
        c = season[:, 1:2]
        return self.fuse(torch.cat([m_emb, m_emb * s, m_emb * c, i_emb, i_emb * s, i_emb * c, season], dim=1))


class SpatialFiLMGate(nn.Module):
    """Zero-initialized spatially-varying FiLM with conditioning dropout."""

    def __init__(self, emb_dim: int, channels: int, cond_drop: float = 0.25):
        super().__init__()
        self.cond_drop = cond_drop
        self.to_gb = nn.Linear(emb_dim, channels * 2)
        self.to_sp = nn.Linear(emb_dim, 4)
        nn.init.zeros_(self.to_gb.weight)
        nn.init.zeros_(self.to_gb.bias)
        nn.init.zeros_(self.to_sp.weight)
        nn.init.zeros_(self.to_sp.bias)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if self.training and self.cond_drop > 0:
            keep = (torch.rand(emb.shape[0], 1, device=emb.device) >= self.cond_drop).float()
            emb = emb * keep
        g, b = self.to_gb(emb).chunk(2, dim=1)
        g = 0.4 * torch.tanh(g)[:, :, None, None]
        b = 0.4 * torch.tanh(b)[:, :, None, None]
        sc = 0.4 * torch.tanh(self.to_sp(emb))
        H, W = x.shape[2], x.shape[3]
        yy = torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype)[None, None, :, None]
        xx = torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype)[None, None, None, :]
        sp = 1.0 + sc[:, 0:1, None, None] + sc[:, 1:2, None, None] * yy + sc[:, 2:3, None, None] * xx + sc[:, 3:4, None, None] * (yy * xx)
        return x * (1.0 + g * sp) + b * sp


class PhysFiLM_TUNet(nn.Module):
    """Flagship Physics-Guided Wide-Domain Ocean-FiLM TU-Net with Smooth Spatial-Shift MOS & EOF Head.

    Supports strict architectural ablations via boolean flags:
      - use_wide: True = Indo-Pacific-Eurasian (90x150), False = Narrow China (60x70)
      - use_ocean_film: True = Dual-stream 2D Ocean CNN + 10 physical indices/dSST FiLM, False = Atm-only
      - use_mos_branch: True = Differentiable SmoothSpatialBasisMOS branch, False = Pure TU-Net
      - use_eof_head: True = Low-rank spatial-EOF synoptic head fused with decoder
    """

    def __init__(
        self,
        wide_ch: int,
        local_ch: int,
        eof_basis_grid: Optional[torch.Tensor] = None,  # (K, 120, 140)
        ocean_map_ch: int = 6,
        ocean_idx_dim: int = 10,
        base_ch: int = 12,
        dropout: float = 0.40,
        use_wide: bool = True,
        use_ocean_film: bool = True,
        use_mos_branch: bool = True,
        use_eof_head: bool = True,
        season_mod_mos: bool = True,
        cond_drop: float = 0.25,
    ):
        super().__init__()
        self.use_wide = use_wide
        self.use_ocean_film = use_ocean_film
        self.use_mos_branch = use_mos_branch
        self.use_eof_head = use_eof_head and (eof_basis_grid is not None)

        if self.use_eof_head:
            self.register_buffer("eof_basis", eof_basis_grid)
            K_eof = eof_basis_grid.shape[0]
        else:
            K_eof = 0

        if use_mos_branch:
            self.mos = SmoothSpatialBasisMOS(local_ch=local_ch, grid_hw=(12, 14), season_mod=season_mod_mos)
        else:
            # Even in pure TU-Net, provide a smooth spatial scale on SEAS5 tp skip (1 channel)
            self.tp_scale_coarse = nn.Parameter(torch.full((1, 1, 10, 12), 0.08))

        c_in = wide_ch + 6  # +4 cyclic season + 2 normalized coords
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4

        self.enc1 = ResBlockGN(c_in, c1, dropout=dropout * 0.5)
        self.down1 = nn.Sequential(nn.AvgPool2d(2), ResBlockGN(c1, c2, dropout=dropout))
        self.down2 = nn.Sequential(nn.AvgPool2d(2), ResBlockGN(c2, c3, dropout=dropout))
        self.down3 = nn.Sequential(nn.AvgPool2d(2), ResBlockGN(c3, c4, dropout=dropout))
        self.bot = ResBlockGN(c4, c4, dropout=dropout, dilation=2)

        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((3, 5)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c4 * 15, c3),
            nn.LayerNorm(c3),
            nn.GELU(),
        )

        if use_ocean_film:
            self.ocean_enc = CompactOceanEncoder(
                ocean_map_ch=ocean_map_ch,
                ocean_idx_dim=ocean_idx_dim,
                emb_dim=24,
                dropout=dropout,
            )
            self.film2 = SpatialFiLMGate(24, c2, cond_drop=cond_drop)
            self.film3 = SpatialFiLMGate(24, c3, cond_drop=cond_drop)
            self.film_bot = SpatialFiLMGate(24, c4, cond_drop=cond_drop)
            self.film_dec = SpatialFiLMGate(24, c2, cond_drop=cond_drop)

        if self.use_eof_head:
            eof_in = c3 + (24 if use_ocean_film else 0) + 4
            self.eof_head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(eof_in, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Linear(32, K_eof),
            )
            nn.init.zeros_(self.eof_head[-1].weight)
            nn.init.zeros_(self.eof_head[-1].bias)

        # Compact China interior decoder (15x18 -> 30x35 -> 60x70 -> 120x140)
        self.dec3 = ResBlockGN(c4 + c3 + c3, c3, dropout=dropout)
        self.dec2 = ResBlockGN(c3 + c2, c2, dropout=dropout)
        self.dec1 = ResBlockGN(c2 + c1 + 2, c1, dropout=dropout * 0.5)
        self.head = nn.Conv2d(c1, 1, kernel_size=1)
        # Zero-init nonlinear decoder head so training starts cleanly from MOS / tp anchor!
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _crop_china(self, feat: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        if not self.use_wide:
            return F.interpolate(feat, size=target_hw, mode="bilinear", align_corners=False)
        H, W = feat.shape[2], feat.shape[3]
        y0 = int(round(H * CHINA_Y0 / 90.0))
        y1 = max(y0 + 1, int(round(H * CHINA_Y1 / 90.0)))
        x0 = int(round(W * CHINA_X0 / 150.0))
        x1 = max(x0 + 1, int(round(W * CHINA_X1 / 150.0)))
        return F.interpolate(feat[:, :, y0:y1, x0:x1], size=target_hw, mode="bilinear", align_corners=False)

    def regularization_loss(self) -> torch.Tensor:
        if self.use_mos_branch:
            return self.mos.smoothness_penalty()
        return torch.tensor(0.0, device=self.head.weight.device)

    def forward(
        self,
        x_wide: torch.Tensor,
        x_local_120: torch.Tensor,
        season: torch.Tensor,
        ocean_maps: torch.Tensor,
        ocean_idx: torch.Tensor,
        clim_maps: torch.Tensor,
    ) -> torch.Tensor:
        # 1. Base anchor: either Differentiable SmoothSpatialBasisMOS or smooth SEAS5 tp skip
        if self.use_mos_branch:
            base_120 = self.mos(x_local_120, season)
        else:
            sc = F.interpolate(self.tp_scale_coarse, size=(120, 140), mode="bilinear", align_corners=False)
            base_120 = sc * x_local_120[:, 0:1]

        # 2. Wide (or narrow ablation) Atmospheric TU-Net Encoder + Ocean-FiLM
        x = x_wide if self.use_wide else x_wide[:, :, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]
        B, _, H, W = x.shape
        yy = torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype)[None, None, :, None].expand(B, 1, H, W)
        xx = torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype)[None, None, None, :].expand(B, 1, H, W)
        s_map = season[:, :, None, None].expand(B, 4, H, W)
        x_in = torch.cat([x, s_map, yy, xx], dim=1)

        o_emb = self.ocean_enc(ocean_maps, ocean_idx, season) if self.use_ocean_film else None

        e1 = self.enc1(x_in)
        e2 = self.down1(e1)
        if self.use_ocean_film:
            e2 = self.film2(e2, o_emb)
        e3 = self.down2(e2)
        if self.use_ocean_film:
            e3 = self.film3(e3, o_emb)
        b = self.bot(self.down3(e3))
        if self.use_ocean_film:
            b = self.film_bot(b, o_emb)

        g_vec = self.global_pool(b)  # (B, c3)

        # 3. Low-rank Spatial-EOF synoptic mode head
        eof_120 = 0.0
        if self.use_eof_head:
            eof_in = torch.cat([g_vec, o_emb, season], dim=1) if self.use_ocean_film else torch.cat([g_vec, season], dim=1)
            coeffs = self.eof_head(eof_in)
            eof_120 = torch.einsum("bk,khw->bhw", coeffs, self.eof_basis)[:, None, :, :]

        # 4. China-interior multi-scale decoder residual
        g_ctx = g_vec[:, :, None, None].expand(-1, -1, 15, 18)
        d3 = self.dec3(torch.cat([self._crop_china(b, (15, 18)), self._crop_china(e3, (15, 18)), g_ctx], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=(30, 35), mode="bilinear", align_corners=False), self._crop_china(e2, (30, 35))], dim=1))
        if self.use_ocean_film:
            d2 = self.film_dec(d2, o_emb)
        cm60 = F.interpolate(clim_maps, size=(60, 70), mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=(60, 70), mode="bilinear", align_corners=False), self._crop_china(e1, (60, 70)), cm60], dim=1))
        dec_120 = F.interpolate(self.head(d1), size=(120, 140), mode="bilinear", align_corners=False)

        return base_120 + eof_120 + dec_120
