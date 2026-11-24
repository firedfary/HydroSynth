"""Compact, anti-overfitting deep & hybrid architectures for Lead-1 monthly precipitation over China.

Architectures:
1. LegacyUNet32 / LegacyFiLM32: Exact Lead-0 baseline models (3.35M-3.45M params, narrow domain) for fair comparison.
2. LocalLinearMOS / LocalPatchConv: Translation-equivariant ultra-low-variance baselines (1x1 and multi-scale local conv).
3. WideTUNet: Yang et al. (2023)-inspired wide Indo-Pacific-Eurasian (90x150) encoder -> China (60x70 -> 120x140)
   decoder with GroupNorm, compact channels (base=12..16), heavy Spatial Dropout, and residual SEAS5 skip.
4. OceanFiLM_WideTUNet: Dual-stream 2D Indo-Pacific Ocean CNN (SSTA + dSST3m + dSST5m + SEAS5 fcst SST)
   + Physical Ocean Indices x Seasonal Phase [sin m, cos m] -> Season-Aware Spatially-Varying FiLM & Cross-Modulation
   into WideTUNet, with strong conditioning dropout and zero-init residual gate.
5. EOFHead_OceanAtmNet: Predicts leading K spatial EOF modes of China precipitation from Wide-Domain Atm CNN
   + 2D Ocean CNN + Season-Gated Fusion, plus a tiny local SEAS5 residual skip (extreme anti-overfitting!).
6. SeasonalExpert_OceanFiLM: Explicit Warm (AMJJAS) / Cold (ONDJFM) dual-branch gated FiLM-WideTUNet.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# Exact China interior inside 90x150 wide domain (20S-70N, 30E-180E -> 0-60N, 70-140E)
CHINA_Y0, CHINA_Y1 = 10, 70
CHINA_X0, CHINA_X1 = 40, 110


def _gn(ch: int) -> nn.GroupNorm:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, d: int = 1, dropout: float = 0.25):
        super().__init__()
        pad = (k // 2) * d
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=pad, dilation=d, bias=False),
            _gn(out_ch),
            nn.GELU(),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResBlockGN(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.3, dilation: int = 1):
        super().__init__()
        self.conv1 = ConvGNAct(in_ch, out_ch, k=3, d=dilation, dropout=dropout)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            _gn(out_ch),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class LocalPatchMOS(nn.Module):
    """Translation-equivariant local multi-scale CNN on China 1-deg grid (60x70 -> 120x140).

    Ultra-low parameter count (~2k-15k params) exploits spatial weight sharing across 5,172 land grids.
    """

    def __init__(self, in_ch: int, hidden: int = 16, dropout: float = 0.3, use_season: bool = True):
        super().__init__()
        self.use_season = use_season
        c_in = in_ch + (4 if use_season else 0)
        self.branch1 = nn.Conv2d(c_in, hidden, kernel_size=1, bias=False)
        self.branch3 = nn.Conv2d(c_in, hidden, kernel_size=3, padding=1, bias=False)
        self.branch5 = nn.Conv2d(c_in, hidden, kernel_size=3, padding=2, dilation=2, bias=False)
        self.norm1 = _gn(hidden * 3)
        self.drop = nn.Dropout2d(dropout)
        self.head = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(hidden * 3, hidden, kernel_size=3, padding=1, bias=False),
            _gn(hidden),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )
        # Learnable scalar residual anchor on channel 0 (SEAS5 sqrt_tp anomaly)
        self.tp_skip = nn.Parameter(torch.tensor(0.15))

    def forward(self, x_wide: torch.Tensor, season: torch.Tensor, **kwargs) -> torch.Tensor:
        # Crop China interior (60x70)
        xc = x_wide[:, :, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]
        tp_base = xc[:, 0:1]
        if self.use_season:
            s_map = season[:, :, None, None].expand(-1, -1, xc.shape[2], xc.shape[3])
            xc = torch.cat([xc, s_map], dim=1)
        h = torch.cat([self.branch1(xc), self.branch3(xc), self.branch5(xc)], dim=1)
        h = self.drop(self.norm1(h))
        out60 = self.head(h) + self.tp_skip * tp_base
        return F.interpolate(out60, size=(120, 140), mode="bilinear", align_corners=False)


class OceanDualEncoder(nn.Module):
    """Encodes 2D Indo-Pacific Ocean maps (SSTA + dSST + SEAS5 fcst SST) + physical indices x season."""

    def __init__(
        self,
        ocean_map_ch: int = 6,
        ocean_idx_dim: int = 55,
        season_dim: int = 4,
        emb_dim: int = 32,
        dropout: float = 0.35,
    ):
        super().__init__()
        # Compact 2D CNN on (B, 6, 23, 65) Indo-Pacific ocean maps
        self.map_cnn = nn.Sequential(
            nn.Conv2d(ocean_map_ch, 12, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(12),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(12, 24, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(24),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(24, 24, kernel_size=3, padding=1, bias=False),
            _gn(24),
            nn.GELU(),
        )
        # Spatial attention pooling over ocean basins (learns which basins matter!)
        self.attn_pool = nn.Conv2d(24, 1, kernel_size=1)

        # Physical ocean indices + seasonal phase interaction: [idx, idx*sin, idx*cos]
        # Compress indices first to avoid overfitting (55 -> 16)
        self.idx_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(ocean_idx_dim, 16),
            nn.LayerNorm(16),
            nn.GELU(),
        )
        # Fuse: map_emb (24) + idx_emb (16) + idx_emb*sin (16) + idx_emb*cos (16) + map_emb*sin (24) + map_emb*cos (24) + season (4)
        total_dim = 24 * 3 + 16 * 3 + season_dim
        self.fuse = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(total_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

    def forward(self, ocean_maps: torch.Tensor, ocean_idx: torch.Tensor, season: torch.Tensor) -> torch.Tensor:
        fm = self.map_cnn(ocean_maps)  # (B, 24, H', W')
        w = torch.softmax(self.attn_pool(fm).flatten(2), dim=-1)  # (B, 1, H'*W')
        m_emb = torch.sum(fm.flatten(2) * w, dim=-1)  # (B, 24)
        i_emb = self.idx_proj(ocean_idx)  # (B, 16)

        sin_m = season[:, 0:1]
        cos_m = season[:, 1:2]
        cat = torch.cat(
            [m_emb, m_emb * sin_m, m_emb * cos_m, i_emb, i_emb * sin_m, i_emb * cos_m, season],
            dim=1,
        )
        return self.fuse(cat)


class SpatialFiLMModulator(nn.Module):
    """Spatially-varying + channel-wise zero-initialized FiLM modulation with conditioning dropout."""

    def __init__(self, emb_dim: int, channels: int, cond_drop: float = 0.25):
        super().__init__()
        self.cond_drop = cond_drop
        # Generate channel gamma/beta AND low-order spatial basis (1, lat, lon, lat*lon)
        self.to_gb = nn.Linear(emb_dim, channels * 2)
        self.to_spatial = nn.Linear(emb_dim, 4)
        nn.init.zeros_(self.to_gb.weight)
        nn.init.zeros_(self.to_gb.bias)
        nn.init.zeros_(self.to_spatial.weight)
        nn.init.zeros_(self.to_spatial.bias)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if self.training and self.cond_drop > 0:
            keep = (torch.rand(emb.shape[0], 1, device=emb.device) >= self.cond_drop).float()
            emb = emb * keep
        gb = self.to_gb(emb)
        gamma, beta = gb.chunk(2, dim=1)
        gamma = 0.5 * torch.tanh(gamma)[:, :, None, None]
        beta = 0.5 * torch.tanh(beta)[:, :, None, None]

        # Spatially varying envelope over (lat, lon)
        sc = 0.5 * torch.tanh(self.to_spatial(emb))  # (B, 4)
        H, W = x.shape[2], x.shape[3]
        yy = torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype)[None, None, :, None]
        xx = torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype)[None, None, None, :]
        sp = 1.0 + sc[:, 0:1, None, None] + sc[:, 1:2, None, None] * yy + sc[:, 2:3, None, None] * xx + sc[:, 3:4, None, None] * (yy * xx)
        return x * (1.0 + gamma * sp) + beta * sp


class WideTUNet(nn.Module):
    """Compact Domain-Aware TU-Net (Yang et al., 2023 inspired) with optional Ocean-FiLM & Seasonal Gate.

    Encodes the wide Indo-Pacific-Eurasian domain (90x150) across 4 scales so the bottleneck sees
    full basin teleconnections (WPSH, Indian Ocean, Siberian High, Rossby waves), then crops/aligns
    multi-scale skip features onto the China interior (60x70) and decodes to 0.5-deg China (120x140).
    """

    def __init__(
        self,
        in_ch: int,
        base_ch: int = 16,
        dropout: float = 0.35,
        use_wide: bool = True,
        use_ocean_film: bool = False,
        ocean_map_ch: int = 6,
        ocean_idx_dim: int = 55,
        cond_drop: float = 0.25,
        seasonal_moe: bool = False,
        use_clim_static: bool = True,
    ):
        super().__init__()
        self.use_wide = use_wide
        self.use_ocean_film = use_ocean_film
        self.seasonal_moe = seasonal_moe
        self.use_clim_static = use_clim_static

        # Add cyclic season (4) + normalized lat/lon coords (2) to atmospheric input
        c_in = in_ch + 6
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4

        self.enc1 = ResBlockGN(c_in, c1, dropout=dropout * 0.5)
        self.down1 = nn.Sequential(nn.AvgPool2d(2), ResBlockGN(c1, c2, dropout=dropout))
        self.down2 = nn.Sequential(nn.AvgPool2d(2), ResBlockGN(c2, c3, dropout=dropout))
        self.down3 = nn.Sequential(nn.AvgPool2d(2), ResBlockGN(c3, c4, dropout=dropout))
        # Wide-context dilated bottleneck (global Indo-Pacific receptive field!)
        self.bot = ResBlockGN(c4, c4, dropout=dropout, dilation=2)

        # Global context pooling vector from wide bottleneck injected into China decoder
        self.global_ctx = nn.Sequential(
            nn.AdaptiveAvgPool2d((3, 5)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c4 * 15, c3),
            nn.LayerNorm(c3),
            nn.GELU(),
        )

        # Ocean Dual-Stream Encoder + Season-Aware Spatial FiLM
        if use_ocean_film:
            self.ocean_enc = OceanDualEncoder(
                ocean_map_ch=ocean_map_ch,
                ocean_idx_dim=ocean_idx_dim,
                season_dim=4,
                emb_dim=32,
                dropout=dropout,
            )
            self.film_enc2 = SpatialFiLMModulator(32, c2, cond_drop=cond_drop)
            self.film_enc3 = SpatialFiLMModulator(32, c3, cond_drop=cond_drop)
            self.film_bot = SpatialFiLMModulator(32, c4, cond_drop=cond_drop)
            self.film_dec = SpatialFiLMModulator(32, c2, cond_drop=cond_drop)
        else:
            # Even without ocean, season-aware FiLM on bottleneck helps distinguish summer vs winter
            self.season_mlp = nn.Sequential(
                nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 16), nn.GELU()
            )
            self.film_bot_s = SpatialFiLMModulator(16, c4, cond_drop=0.0)

        # Decoder operates strictly on China interior geometry (aligned via bilinear resize from wide scales)
        # Level 3 -> China 15x18; Level 2 -> China 30x35; Level 1 -> China 60x70
        self.dec3 = ResBlockGN(c4 + c3 + c3, c3, dropout=dropout)
        self.dec2 = ResBlockGN(c3 + c2, c2, dropout=dropout)
        clim_ch = 2 if use_clim_static else 0
        self.dec1 = ResBlockGN(c2 + c1 + clim_ch, c1, dropout=dropout * 0.5)

        if seasonal_moe:
            # Two specialized heads (Warm Monsoon vs Cold Season) + soft learned season gate
            self.head_warm = nn.Conv2d(c1, 1, kernel_size=1)
            self.head_cold = nn.Conv2d(c1, 1, kernel_size=1)
            self.season_gate = nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 1))
        else:
            self.head = nn.Conv2d(c1, 1, kernel_size=1)

        # Residual anchor on SEAS5 China tp anomaly (starts near optimal shrinkage!)
        self.tp_skip = nn.Parameter(torch.tensor(0.15))

    def _crop_china_level(self, feat: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        if not self.use_wide:
            return F.interpolate(feat, size=target_hw, mode="bilinear", align_corners=False)
        # Exact fractional coordinates of China [10:70, 40:110] inside [90, 150]
        H, W = feat.shape[2], feat.shape[3]
        y0 = int(round(H * CHINA_Y0 / 90.0))
        y1 = max(y0 + 1, int(round(H * CHINA_Y1 / 90.0)))
        x0 = int(round(W * CHINA_X0 / 150.0))
        x1 = max(x0 + 1, int(round(W * CHINA_X1 / 150.0)))
        sub = feat[:, :, y0:y1, x0:x1]
        return F.interpolate(sub, size=target_hw, mode="bilinear", align_corners=False)

    def forward(
        self,
        x_wide: torch.Tensor,
        season: torch.Tensor,
        ocean_maps: Optional[torch.Tensor] = None,
        ocean_idx: Optional[torch.Tensor] = None,
        clim_maps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tp_china = x_wide[:, 0:1, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]
        x = x_wide if self.use_wide else x_wide[:, :, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]
        B, _, H, W = x.shape

        # Append cyclic season & normalized spatial coords
        yy = torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype)[None, None, :, None].expand(B, 1, H, W)
        xx = torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype)[None, None, None, :].expand(B, 1, H, W)
        s_map = season[:, :, None, None].expand(B, 4, H, W)
        x_in = torch.cat([x, s_map, yy, xx], dim=1)

        o_emb = self.ocean_enc(ocean_maps, ocean_idx, season) if self.use_ocean_film else None

        e1 = self.enc1(x_in)
        e2 = self.down1(e1)
        if self.use_ocean_film:
            e2 = self.film_enc2(e2, o_emb)
        e3 = self.down2(e2)
        if self.use_ocean_film:
            e3 = self.film_enc3(e3, o_emb)
        e4 = self.down3(e3)
        b = self.bot(e4)
        if self.use_ocean_film:
            b = self.film_bot(b, o_emb)
        else:
            b = self.film_bot_s(b, self.season_mlp(season))

        # Global wide-domain circulation summary broadcast onto China level-3
        g_ctx = self.global_ctx(b)[:, :, None, None].expand(-1, -1, 15, 18)

        # Decode on China interior geometry (15x18 -> 30x35 -> 60x70 -> 120x140)
        b_c = self._crop_china_level(b, (15, 18))
        e3_c = self._crop_china_level(e3, (15, 18))
        d3 = self.dec3(torch.cat([b_c, e3_c, g_ctx], dim=1))

        d3_up = F.interpolate(d3, size=(30, 35), mode="bilinear", align_corners=False)
        e2_c = self._crop_china_level(e2, (30, 35))
        d2 = self.dec2(torch.cat([d3_up, e2_c], dim=1))
        if self.use_ocean_film:
            d2 = self.film_dec(d2, o_emb)

        d2_up = F.interpolate(d2, size=(60, 70), mode="bilinear", align_corners=False)
        e1_c = self._crop_china_level(e1, (60, 70))
        if self.use_clim_static and clim_maps is not None:
            cm = F.interpolate(clim_maps, size=(60, 70), mode="bilinear", align_corners=False)
            d1_in = torch.cat([d2_up, e1_c, cm], dim=1)
        else:
            d1_in = torch.cat([d2_up, e1_c], dim=1)
        d1 = self.dec1(d1_in)

        if self.seasonal_moe:
            g = torch.sigmoid(self.season_gate(season))[:, :, None, None]
            out60 = g * self.head_warm(d1) + (1.0 - g) * self.head_cold(d1)
        else:
            out60 = self.head(d1)

        out60 = out60 + self.tp_skip * tp_china
        return F.interpolate(out60, size=(120, 140), mode="bilinear", align_corners=False)


class EOFHead_OceanAtmNet(nn.Module):
    """Low-Rank Spatial-EOF Output Neural Network + Local SEAS5 Residual.

    Predicts the leading K spatial EOF modes of China precipitation (basis buffer of shape [K, N_valid]
    mapped onto 120x140) from a compact Wide-Domain Atm CNN + 2D Ocean CNN + Season Interactions,
    fused with a tiny 1x1/3x3 local SEAS5 circulation skip. Dramatically suppresses pixel-level overfitting!
    """

    def __init__(
        self,
        in_ch: int,
        eof_basis_grid: torch.Tensor,  # (K, 120, 140)
        ocean_map_ch: int = 6,
        ocean_idx_dim: int = 55,
        dropout: float = 0.4,
        use_ocean: bool = True,
    ):
        super().__init__()
        self.register_buffer("eof_basis", eof_basis_grid)  # (K, 120, 140)
        K = eof_basis_grid.shape[0]
        self.use_ocean = use_ocean

        # Wide atmospheric encoder -> compact global embedding (64-dim)
        self.atm_enc = nn.Sequential(
            nn.Conv2d(in_ch + 4, 16, kernel_size=5, stride=2, padding=2, bias=False),
            _gn(16),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(32),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(32),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((3, 5)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(32 * 15, 48),
            nn.LayerNorm(48),
            nn.GELU(),
        )

        if use_ocean:
            self.ocean_enc = OceanDualEncoder(
                ocean_map_ch=ocean_map_ch,
                ocean_idx_dim=ocean_idx_dim,
                season_dim=4,
                emb_dim=32,
                dropout=dropout,
            )
            fuse_in = 48 + 32 + 4
        else:
            fuse_in = 48 + 4

        # Season-gated MLP predicting K EOF amplitudes
        self.eof_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fuse_in, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(48, K),
        )
        nn.init.zeros_(self.eof_head[-1].weight)
        nn.init.zeros_(self.eof_head[-1].bias)

        # Tiny translation-equivariant local China branch (captures sharp local SEAS5 circulation)
        self.local_branch = nn.Sequential(
            nn.Conv2d(in_ch + 4, 12, kernel_size=3, padding=1, bias=False),
            _gn(12),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(12, 1, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.local_branch[-1].weight)
        nn.init.zeros_(self.local_branch[-1].bias)
        self.tp_skip = nn.Parameter(torch.tensor(0.15))

    def forward(
        self,
        x_wide: torch.Tensor,
        season: torch.Tensor,
        ocean_maps: Optional[torch.Tensor] = None,
        ocean_idx: Optional[torch.Tensor] = None,
        clim_maps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, _, H, W = x_wide.shape
        s_wide = season[:, :, None, None].expand(B, 4, H, W)
        a_emb = self.atm_enc(torch.cat([x_wide, s_wide], dim=1))
        if self.use_ocean:
            o_emb = self.ocean_enc(ocean_maps, ocean_idx, season)
            h = torch.cat([a_emb, o_emb, season], dim=1)
        else:
            h = torch.cat([a_emb, season], dim=1)
        coeffs = self.eof_head(h)  # (B, K)
        eof_field = torch.einsum("bk,khw->bhw", coeffs, self.eof_basis)[:, None, :, :]

        # Local China branch
        xc = x_wide[:, :, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]
        sc = season[:, :, None, None].expand(B, 4, xc.shape[2], xc.shape[3])
        loc60 = self.local_branch(torch.cat([xc, sc], dim=1)) + self.tp_skip * xc[:, 0:1]
        loc120 = F.interpolate(loc60, size=(120, 140), mode="bilinear", align_corners=False)
        return eof_field + loc120


class SpectralConv2dLite(nn.Module):
    """Lightweight 2D Fourier layer (low-frequency modes only) for synoptic wave-pattern learning."""

    def __init__(self, in_ch: int, out_ch: int, modes1: int = 8, modes2: int = 12):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_ch * out_ch)
        self.w1 = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2, 2))
        self.w2 = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2, 2))

    def _compl_mul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        bc = torch.view_as_complex(b)
        return torch.einsum("bixy,ioxy->boxy", a, bc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(B, self.out_ch, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1 = min(self.modes1, H // 2)
        m2 = min(self.modes2, W // 2 + 1)
        out_ft[:, :, :m1, :m2] = self._compl_mul(x_ft[:, :, :m1, :m2], self.w1[:, :, :m1, :m2])
        out_ft[:, :, -m1:, :m2] = self._compl_mul(x_ft[:, :, -m1:, :m2], self.w2[:, :, :m1, :m2])
        return torch.fft.irfft2(out_ft, s=(H, W))


class WideFNO_OceanFiLM(nn.Module):
    """Compact Wide-Domain Spectral FNO-Lite + Ocean-FiLM model (synoptic Rossby wave filter!)."""

    def __init__(
        self,
        in_ch: int,
        width: int = 20,
        dropout: float = 0.35,
        ocean_map_ch: int = 6,
        ocean_idx_dim: int = 55,
        use_ocean_film: bool = True,
        cond_drop: float = 0.25,
    ):
        super().__init__()
        self.use_ocean_film = use_ocean_film
        # Operate on 2x downsampled wide domain (45x75) for ultra-clean synoptic scale
        self.lift = nn.Sequential(
            nn.Conv2d(in_ch + 6, width, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(width),
            nn.GELU(),
        )
        self.spec1 = SpectralConv2dLite(width, width, modes1=8, modes2=12)
        self.pw1 = nn.Conv2d(width, width, kernel_size=1)
        self.norm1 = _gn(width)
        self.drop1 = nn.Dropout2d(dropout)

        self.spec2 = SpectralConv2dLite(width, width, modes1=8, modes2=12)
        self.pw2 = nn.Conv2d(width, width, kernel_size=1)
        self.norm2 = _gn(width)
        self.drop2 = nn.Dropout2d(dropout)

        if use_ocean_film:
            self.ocean_enc = OceanDualEncoder(
                ocean_map_ch=ocean_map_ch,
                ocean_idx_dim=ocean_idx_dim,
                season_dim=4,
                emb_dim=32,
                dropout=dropout,
            )
            self.film1 = SpatialFiLMModulator(32, width, cond_drop=cond_drop)
            self.film2 = SpatialFiLMModulator(32, width, cond_drop=cond_drop)

        self.head = nn.Sequential(
            nn.Conv2d(width + 2, width, kernel_size=3, padding=1, bias=False),
            _gn(width),
            nn.GELU(),
            nn.Dropout2d(dropout * 0.5),
            nn.Conv2d(width, 1, kernel_size=1),
        )
        self.tp_skip = nn.Parameter(torch.tensor(0.15))

    def forward(
        self,
        x_wide: torch.Tensor,
        season: torch.Tensor,
        ocean_maps: Optional[torch.Tensor] = None,
        ocean_idx: Optional[torch.Tensor] = None,
        clim_maps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, _, H, W = x_wide.shape
        tp_china = x_wide[:, 0:1, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]
        yy = torch.linspace(-1.0, 1.0, H, device=x_wide.device, dtype=x_wide.dtype)[None, None, :, None].expand(B, 1, H, W)
        xx = torch.linspace(-1.0, 1.0, W, device=x_wide.device, dtype=x_wide.dtype)[None, None, None, :].expand(B, 1, H, W)
        s_map = season[:, :, None, None].expand(B, 4, H, W)
        h = self.lift(torch.cat([x_wide, s_map, yy, xx], dim=1))  # (B, width, 45, 75)

        o_emb = self.ocean_enc(ocean_maps, ocean_idx, season) if self.use_ocean_film else None

        h = h + self.drop1(F.gelu(self.norm1(self.spec1(h) + self.pw1(h))))
        if self.use_ocean_film:
            h = self.film1(h, o_emb)
        h = h + self.drop2(F.gelu(self.norm2(self.spec2(h) + self.pw2(h))))
        if self.use_ocean_film:
            h = self.film2(h, o_emb)

        # Crop China interior inside 45x75 (lat 5:35, lon 20:55)
        hc = h[:, :, 5:35, 20:55]
        hc60 = F.interpolate(hc, size=(60, 70), mode="bilinear", align_corners=False)
        if clim_maps is not None:
            cm = F.interpolate(clim_maps, size=(60, 70), mode="bilinear", align_corners=False)
            hc60 = torch.cat([hc60, cm], dim=1)
        else:
            hc60 = torch.cat([hc60, torch.zeros(B, 2, 60, 70, device=hc60.device, dtype=hc60.dtype)], dim=1)
        out60 = self.head(hc60) + self.tp_skip * tp_china
        return F.interpolate(out60, size=(120, 140), mode="bilinear", align_corners=False)
