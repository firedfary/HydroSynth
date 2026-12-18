"""Generate publication-grade revised Lead-1 manuscript figures (Figs 1-6 + Fig S1)
and compute ENSO-stratified 107m/128m summaries.

All outputs are written to `<HYDRO_WORKSPACE>/results/Lead1_Forecast/revised_manuscript_figures/`
and copied to `08_Lead1投稿包/figures/`.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
import shapefile
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from cartopy.util import add_cyclic_point

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.paths import SubprojectPaths
from utils import maskout
from metrics_and_targets import compute_area_weights, gridwise_tcc, weighted_spatial_acc_series
from features_and_ocean import _box_mean, deseasonalize_field

CHINA_SHP_PATH = str(REPO_ROOT / "utils" / "china0.shp")
CN_BORDER_PATH = REPO_ROOT / "utils" / "CN-border-La.gmt"
_CHINA_GEO_CACHE = None


def _get_china_geo(lats: np.ndarray, lons: np.ndarray):
    """Load and cache China border line segments and interior polygon mask."""
    global _CHINA_GEO_CACHE
    if _CHINA_GEO_CACHE is None:
        text = CN_BORDER_PATH.read_text(encoding="utf-8", errors="ignore")
        segs = []
        for blk in text.split(">"):
            s = blk.strip()
            if not s:
                continue
            arr = np.fromstring(s, dtype=float, sep=" ")
            if len(arr) >= 4 and len(arr) % 2 == 0:
                segs.append(arr.reshape(-1, 2))
        sf = shapefile.Reader(CHINA_SHP_PATH)
        sr = sf.shapeRecords()[0]
        pts = np.asarray(sr.shape.points, dtype=float)
        prt = list(sr.shape.parts) + [len(pts)]
        lon2d, lat2d = np.meshgrid(lons, lats)
        flat_xy = np.column_stack([lon2d.ravel(), lat2d.ravel()])
        in_china = np.zeros(flat_xy.shape[0], dtype=bool)
        for i in range(len(prt) - 1):
            poly = MplPath(pts[prt[i]:prt[i + 1]])
            in_china |= poly.contains_points(flat_xy)
        _CHINA_GEO_CACHE = (segs, in_china.reshape(len(lats), len(lons)))
    return _CHINA_GEO_CACHE


_NATIONAL_OUTLINE = None


def _get_national_outline():
    """National boundary polygons from china0.shp, drawn darker than the province lines."""
    global _NATIONAL_OUTLINE
    if _NATIONAL_OUTLINE is None:
        sr = shapefile.Reader(CHINA_SHP_PATH).shapeRecords()[0]
        pts = np.asarray(sr.shape.points, dtype=float)
        prt = list(sr.shape.parts) + [len(pts)]
        _NATIONAL_OUTLINE = [pts[prt[i]:prt[i + 1]] for i in range(len(prt) - 1)]
    return _NATIONAL_OUTLINE


MAP_LAND = "#F1F2F4"      # land outside China
MAP_OCEAN = "#FFFFFF"
PROV_LINE = "#8A919C"     # province / nine-dash-line segments
NATION_LINE = "#2B2F3A"   # national outline


def _add_scs_inset(fig, parent_ax, segs, lw: float = 0.35):
    """Add South China Sea nine-dash-line inset in the bottom-right corner of a China map."""
    pos = parent_ax.get_position()
    sub_ax = fig.add_axes(
        [
            pos.x0 + 0.815 * pos.width,
            pos.y0 + 0.010 * pos.height,
            0.180 * pos.width,
            0.270 * pos.height,
        ],
        projection=ccrs.PlateCarree(),
    )
    sub_ax.set_extent([105.0, 125.0, 2.0, 25.0], crs=ccrs.PlateCarree())
    sub_ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor=MAP_LAND, edgecolor="none", zorder=0)
    sub_ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor=MAP_OCEAN, edgecolor="none", zorder=0)
    sub_ax.add_collection(LineCollection(segs, linewidths=lw * 1.6, colors=NATION_LINE, transform=ccrs.PlateCarree(), zorder=2))
    sub_ax.set_xticks([])
    sub_ax.set_yticks([])
    sub_ax.spines["geo"].set_linewidth(0.6)
    sub_ax.spines["geo"].set_edgecolor("#6B7280")
    return sub_ax


def _draw_china_map_panel(
    ax,
    lons: np.ndarray,
    lats: np.ndarray,
    full_grid: np.ndarray,
    levels: np.ndarray,
    cmap: str,
    segs,
    extent=(72.0, 136.0, 15.0, 55.0),
    show_xticks: bool = True,
    show_yticks: bool = True,
    tick_fs: float = 10.2,
    border_lw: float = 0.55,
    stipple_xy=None,
    stipple_s: float = 5.5,
):
    """Draw a China-clipped filled contour map with borders, land/ocean context, and geo ticks."""
    ax.set_extent(list(extent), crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor=MAP_LAND, edgecolor="none", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor=MAP_OCEAN, edgecolor="none", zorder=0)

    cf = ax.contourf(
        lons,
        lats,
        full_grid,
        levels=levels,
        cmap=cmap,
        extend="both",
        transform=ccrs.PlateCarree(),
        zorder=1,
    )
    maskout.shp2clip(cf, ax, CHINA_SHP_PATH)

    if stipple_xy is not None and len(stipple_xy[0]) > 0:
        ax.scatter(
            stipple_xy[0],
            stipple_xy[1],
            s=stipple_s,
            c="#1A1D24",
            alpha=0.75,
            linewidths=0,
            transform=ccrs.PlateCarree(),
            zorder=2,
        )

    ax.add_collection(LineCollection(segs, linewidths=border_lw * 0.7, colors=PROV_LINE, transform=ccrs.PlateCarree(), zorder=3))
    ax.add_collection(LineCollection(_get_national_outline(), linewidths=border_lw * 2.0, colors=NATION_LINE,
                                     transform=ccrs.PlateCarree(), zorder=4))
    ax.spines["geo"].set_linewidth(0.6)
    ax.spines["geo"].set_edgecolor("#6B7280")

    if show_xticks:
        ax.set_xticks([80, 100, 120], crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=False))
    else:
        ax.set_xticks([])
    if show_yticks:
        ax.set_yticks([20, 30, 40, 50], crs=ccrs.PlateCarree())
        ax.yaxis.set_major_formatter(LatitudeFormatter())
    else:
        ax.set_yticks([])
    ax.tick_params(axis="both", labelsize=tick_fs)
    return cf

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 11.0,
    "axes.titlesize": 12.5,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.2,
    "ytick.labelsize": 10.2,
    "legend.fontsize": 10.2,
    "axes.linewidth": 0.85,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 330,
    "savefig.bbox": "tight",
    "svg.fonttype": "none",
})

plt.rcParams.update({"hatch.linewidth": 0.7, "legend.handlelength": 1.6})

# "Ice-blue / rose-glow" palette, deepened for print contrast.
# Baselines are greys; comparison models use the blue-purple family; the final hybrid
# model uses the strongest rose so it stands out in every panel.
PAL = {
    "raw_seas5": "#7C8798",
    "bc_seas5": "#B3BDCC",
    "Legacy_UNet32_frac": "#C9B6E4",
    "Legacy_EOFcat32_frac": "#E3C7EE",
    "PureDL_WideEOF_OceanFiLM": "#8CC7E6",
    "PhysFiLM_NoOcean": "#4FA3C8",
    "Phys_OceanConcat_DualTarget": "#8A78C8",
    "Phys_OceanConcat_sqstd": "#A897D8",
    "PhysFiLM_DualTarget": "#3F63C9",
    "PhysFiLM_Full_sqstd": "#6F8FE0",
    "Analytical_PhysMOS": "#E58BB0",
    "Flagship_DeepPhys_Hybrid": "#C8467E",
}
EDGE = "#2B2F3A"
ACCENT_SIG = "#C8467E"   # significant / positive emphasis
ACCENT_POS = "#3F63C9"   # positive but not significant
NEUTRAL = "#A9B1BE"


def tint(hex_color: str, frac: float = 0.55) -> str:
    """Mix a hex colour with white (frac = share of white)."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    r, g, b = (round(c + (255 - c) * frac) for c in (r, g, b))
    return f"#{r:02X}{g:02X}{b:02X}"


def shade(hex_color: str, frac: float = 0.35) -> str:
    """Mix a hex colour with black (frac = share of black)."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    r, g, b = (round(c * (1 - frac)) for c in (r, g, b))
    return f"#{r:02X}{g:02X}{b:02X}"


def hatched_bars(ax, x, vals, width, colors, hatch, label):
    """Second-metric bars: light tint fill with dark, readable hatch lines."""
    bars = ax.bar(x, vals, width=width, color=[tint(c) for c in colors], edgecolor=EDGE, linewidth=0.5, label=label)
    for bar, c in zip(bars, colors):
        bar.set_hatch(hatch)
        bar.set_edgecolor(shade(c))
    return bars


from matplotlib.colors import LinearSegmentedColormap
# Diverging map for skill / correlation / difference fields (blue = negative, rose = positive).
CMAP_DIV = LinearSegmentedColormap.from_list(
    "iceblue_rose", ["#1F3F9E", "#4F74D4", "#A8D8F0", "#FFFFFF", "#F2A9C3", "#D9578E", "#8E1F55"], N=256)
# Sequential map for non-negative attribution fields.
CMAP_SEQ = LinearSegmentedColormap.from_list(
    "rose_seq", ["#FFFFFF", "#F8D4E5", "#F2A9C3", "#D9578E", "#8E1F55"], N=256)
# Precipitation anomalies keep standard BrBG per AGENTS.md and original submission figures.
CMAP_PRECIP = "BrBG"

SHORT_LABELS = {
    "raw_seas5": "Raw SEAS5",
    "bc_seas5": "BC-SEAS5",
    "Legacy_UNet32_frac": "Legacy UNet32",
    "Legacy_EOFcat32_frac": "Legacy EOF-Cat32",
    "PureDL_WideEOF_OceanFiLM": "Pure DL (No MOS)",
    "PhysFiLM_NoOcean": "PhysFiLM (NoOcean)",
    "Phys_OceanConcat_DualTarget": "Phys-Concat (DualTarget)",
    "PhysFiLM_DualTarget": "PhysFiLM (DualTarget)",
    "Analytical_PhysMOS": "Analytical PhysMOS",
    "Flagship_DeepPhys_Hybrid": "Deep–Phys Hybrid",
}

PKG_FIG_DIR = Path(
    os.environ.get(
        "LEAD1_FIG_DIR",
        r"C:\Users\fired\OneDrive\Desktop\文献与汇报\02_自研课题与论文\FiLM调制UNet降水预测\修改1\08_Lead1投稿包\figures_冰蓝修订4",
    )
)


def save_both(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    PKG_FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_p = out_dir / f"{stem}.png"
    svg_p = out_dir / f"{stem}.svg"
    fig.savefig(png_p, dpi=330)
    fig.savefig(svg_p)
    plt.close(fig)
    shutil.copy2(png_p, PKG_FIG_DIR / f"{stem}.png")
    shutil.copy2(svg_p, PKG_FIG_DIR / f"{stem}.svg")


def plot_fig1_architecture(out_dir: Path):
    """Draw vector architectural schematic of causal Lead-1 PhysFiLM & Hybrid vs Phys-Concat."""
    fig, ax = plt.subplots(figsize=(15.5, 7.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F7F9FC", ec="#2B4C7E", title_c="#1A3358", fs=8.5, lw=1.4):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top",
                fontsize=fs + 0.5, fontweight="bold", color=title_c)
        if body:
            ax.text(x + w / 2, y + (h - 2.6) / 2 + 0.2, body, ha="center", va="center",
                    fontsize=fs - 0.3, color="#222222", linespacing=1.28)

    def arrow(x1, y1, x2, y2, color="#333333", ls="-", lw=1.4, rad=0.0):
        arr = FancyArrowPatch((x1, y1), (x2, y2),
                              connectionstyle=f"arc3,rad={rad}",
                              arrowstyle="-|>,head_length=5,head_width=3",
                              color=color, linestyle=ls, linewidth=lw)
        ax.add_patch(arr)

    ax.text(50, 54.5, "Causal Lead-1 Multimodal EOF–FiLM & Physics-Guided Hybrid Architecture (6.8k–7.0k / Sub-Net)",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#111111")
    ax.text(50, 52.0, "Strict Causality: Target Month M predicted solely from SEAS5 init(M-1) [L0, L1, L2] and observed ERSST v5 up to M-2",
            ha="center", va="center", fontsize=9.2, style="italic", color="#444444")

    # Column headers
    for cx, lbl in [(13, "1. Causal Multi-Stream Inputs"), (42, "2. Multi-Scale Physical & Neural Processing"), (74, "3. Conditional Modulation & Reconstruction"), (92, "4. Output")]:
        ax.text(cx, 50.0, lbl, ha="center", va="center", fontsize=9.8, fontweight="bold", color="#2B4C7E")

    # Inputs
    box(1.5, 34.5, 23, 12.5, "Local China Shift-Aware Stream",
        "120×140 grid (0.5°, valid=5,172 pts)\n"
        "• SEAS5 L1 & LP precip (√P std)\n"
        "• Smoothed fields (σ=3, 7) & ∂x, ∂y\n"
        "• Smoothed circ: h500, slp, u200, u850, v850\n"
        "(12 Warm / 10 Cold local channels)", fc="#EEF6F2", ec="#009E73", title_c="#00664B")

    box(1.5, 18.0, 23, 14.0, "Wide Indo-Pacific–Eurasian Stream",
        "20°S–70°N, 30°E–180°E (90×150, 1°)\n"
        "• 8 clean atm vars: tp, h200, h500,\n"
        "  slp, t850, u200, u850, v850\n"
        "• Causal LP filter: 0.20·L0+0.55·L1+0.25·L2\n"
        "• 4° pooled field (16 ch) + 30 Wide EOF PCs", fc="#EEF4FA", ec="#0072B2", title_c="#004C78")

    box(1.5, 2.5, 23, 13.0, "Ocean / ΔSST & Season Stream",
        "Strictly train-fitted (ERSST M-7..M-2 + fcst SST)\n"
        "• 10 indices: IP_grad, Niño3.4, ΔNiño3.4,\n"
        "  Niño1+2, IOBW, WNP-SCS tend,\n"
        "  ΔDMI, PDO, Kuroshio, ΔEMI\n"
        "• Cyclic month phase [sin, cos, sin2, cos2]", fc="#FDF3F7", ec="#CC79A7", title_c="#882255", fs=8.2)

    # Processing blocks
    box(30, 36.0, 24, 10.5, "SmoothSpatialBasisMOS",
        "Coarse 8×10 weights W_mos + b_mos\n"
        "Bilinear upsample → 120×140\n"
        "Laplacian + L2 reg (corrects local shift)", fc="#EEF6F2", ec="#009E73", title_c="#00664B")

    box(30, 22.0, 24, 11.5, "Wide Synoptic Encoder",
        "• 2-layer 4° Conv2d+GroupNorm+GELU → 16-d\n"
        "• Wide Circulation EOF MLP (30→16-d)\n"
        "Concat → Synoptic Latent h ∈ ℝ³²", fc="#EEF4FA", ec="#0072B2", title_c="#004C78")

    box(30, 4.0, 24, 11.5, "Ocean Index Encoder (oc_enc)",
        "Cond-Dropout (p=0.25) + Linear(14→10)\n"
        "+ LayerNorm + GELU → o_h ∈ ℝ¹⁰\n"
        "Generates FiLM (γ, β) & oc_eof", fc="#FDF3F7", ec="#CC79A7", title_c="#882255")

    # Modulation & Reconstruction
    box(60, 22.5, 24, 12.5, "FiLM Conditional Modulation",
        "γ = 0.4·tanh(W_γ o_h),  β = 0.4·tanh(W_β o_h)\n"
        "h_mod = h ⊙ (1 + γ) + β\n"
        "Modes c_k = Linear([h_mod, s]) + oc_eof(o_h)\n"
        "Low-rank China Spatial EOF (K=16)", fc="#FFF8EE", ec="#D55E00", title_c="#993D00")

    box(60, 3.0, 24, 11.0, "Matched Concat Baseline (Control)",
        "Phys-Concat (6.1k–6.3k / sub-net):\n"
        "Replaces FiLM + oc_eof with\n"
        "c_k = Linear([h, o_h, s]) → K=16 EOFs", fc="#FFFDF0", ec="#B8A000", title_c="#6E5F00")

    # Add dashed border manually for control box
    p_ctrl = FancyBboxPatch((60, 3.0), 24, 11.0, boxstyle="round,pad=0.3,rounding_size=1.0",
                            facecolor="none", edgecolor="#998200", linewidth=1.3, linestyle="--")
    ax.add_patch(p_ctrl)

    box(60, 37.5, 24, 9.0, "Analytical PhysMOS Branch",
        "Ridge-regularized Warm/Cold MOS\n"
        "(Local Shift + Wide EOF + Ocean Ridge)\n"
        "Variance-matched blend (45%)", fc="#F8F0F4", ec="#882255", title_c="#66113B")

    # Output
    box(88, 17.0, 10.5, 23.0, "Flagship\nHybrid",
        "Dual-Target\n(√P_std +\n√P_anom)\n\n"
        "55% Deep +\n45% PhysMOS\n\n"
        "Exact Jensen\nBias-Corr.\nP̂ (mm)", fc="#F4EFFA", ec="#5E3C99", title_c="#3B1D6E", fs=8.3)

    # Arrows
    arrow(24.8, 41.0, 29.7, 41.0, "#009E73")
    arrow(24.8, 25.5, 29.7, 27.5, "#0072B2")
    arrow(24.8, 9.0, 29.7, 9.5, "#CC79A7")
    arrow(24.5, 46.2, 59.8, 45.8, "#882255", ls=":", rad=-0.09)
    arrow(54.3, 27.5, 59.7, 29.0, "#0072B2")
    arrow(54.3, 10.5, 59.7, 25.0, "#CC79A7")
    arrow(54.3, 8.5, 59.7, 8.5, "#998200", ls="--")
    arrow(54.3, 25.0, 59.7, 11.0, "#998200", ls="--")
    arrow(54.3, 41.0, 87.7, 34.5, "#009E73")
    arrow(84.3, 29.0, 87.7, 28.5, "#D55E00")
    arrow(84.3, 41.5, 87.7, 36.5, "#882255")

    save_both(fig, out_dir, "Fig1_architecture_schematic")


def plot_fig2_multimetric(rep10: dict, rep8: dict, out_dir: Path):
    """Multi-metric benchmark across 128-month 4-fold expanding OOS (2014-2024.09)."""
    w8 = rep8["windows"]["full_4fold_128m_2014_2024"]
    w10 = rep10["new_model_windows"]["full_4fold_128m_2014_2024"]
    merged = {**w8, **w10}
    sigs = rep10["pairwise_significance_128m"]

    order = [
        "raw_seas5", "bc_seas5", "Legacy_UNet32_frac", "Legacy_EOFcat32_frac",
        "PureDL_WideEOF_OceanFiLM", "PhysFiLM_NoOcean", "Phys_OceanConcat_DualTarget",
        "PhysFiLM_DualTarget", "Analytical_PhysMOS", "Flagship_DeepPhys_Hybrid",
    ]
    x = np.arange(len(order))
    colors = [PAL[k] for k in order]
    xlabels = [SHORT_LABELS[k] for k in order]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6))

    # (a) dACC_sq and ACC_abs
    ax = axes[0, 0]
    bw = 0.38
    dacc = [merged[k]["dACC_sq"] for k in order]
    aabs = [merged[k]["acc_abs"] for k in order]
    b1 = ax.bar(x - bw / 2, dacc, width=bw, color=colors, edgecolor=EDGE, linewidth=0.6, label=r"$\sqrt{P}$-Anom Spatial ACC ($d\mathrm{ACC}$)")
    b2 = hatched_bars(ax, x + bw / 2, aabs, bw, colors, "///", r"Abs-mm Spatial ACC ($\mathrm{ACC_{abs}}$)")
    ax.axhline(merged["raw_seas5"]["dACC_sq"], color="#555", linestyle="--", linewidth=1.0)
    for idx, (bar, v) in enumerate(zip(b1, dacc)):
        k = order[idx]
        star = ""
        if "sig_dACC_vs_seas5" in merged[k]:
            pv = merged[k]["sig_dACC_vs_seas5"]["wilcoxon_p"]
            if pv < 0.01:
                star = "**"
            elif pv < 0.05:
                star = "*"
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.4f}{star}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=9.0, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Mean Spatial ACC", fontsize=11.5)
    ax.set_title("(a) Lead-1 Spatial ACC (128m OOS; * p<0.05, ** p<0.01 vs Raw SEAS5)", fontsize=11.6, fontweight="bold")
    ax.set_ylim(0, max(max(aabs), max(dacc)) * 1.32)
    ax.tick_params(axis="y", labelsize=10.2)
    ax.legend(frameon=False, fontsize=9.8, loc="upper left")

    # (b) Physical RMSE & MSESS vs Climatology
    ax = axes[0, 1]
    rmses = [merged[k]["rmse_mm"] for k in order]
    msess = [merged[k]["msess_mm_vs_clim"] * 100.0 for k in order]
    bars = ax.bar(x, rmses, color=colors, edgecolor=EDGE, linewidth=0.6)
    ax.axhline(merged["bc_seas5"]["rmse_mm"], color="#333", linestyle=":", linewidth=1.2, label="BC-SEAS5 (44.42 mm)")
    for bar, r, ms in zip(bars, rmses, msess):
        ax.text(bar.get_x() + bar.get_width() / 2, r + 0.6, f"{r:.2f}\n{ms:+.1f}%", ha="center", va="bottom", fontsize=7.6,
                bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.78))
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=9.0, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylabel(r"Pooled RMSE ($\mathrm{mm\ month}^{-1}$)", fontsize=11.5)
    ax.set_title("(b) Physical Precipitation RMSE & MSESS vs Climatology (%)", fontsize=11.6, fontweight="bold")
    ax.set_ylim(38, max(rmses) * 1.18)
    ax.tick_params(axis="y", labelsize=10.2)
    ax.legend(frameon=False, fontsize=9.8, loc="upper right")

    # (c) dTCC & Calibrated Tercile HSS
    ax = axes[1, 0]
    dtcc = [merged[k]["dTCC_sq"] for k in order]
    hss = [merged[k]["hss3_cal"] for k in order]
    b1 = ax.bar(x - bw / 2, dtcc, width=bw, color=colors, edgecolor=EDGE, linewidth=0.6, label=r"Gridwise Mean TCC ($\sqrt{P}$)")
    b2 = hatched_bars(ax, x + bw / 2, hss, bw, colors, "....", "Calibrated Tercile HSS")
    for bar, v in zip(b1, dtcc):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=8.0, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=9.0, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Skill Score", fontsize=11.5)
    ax.set_title("(c) Gridwise Temporal Correlation (dTCC) & Tercile HSS3", fontsize=11.8, fontweight="bold")
    ax.set_ylim(0, max(dtcc) * 1.38)
    ax.tick_params(axis="y", labelsize=10.2)
    ax.legend(frameon=False, fontsize=10.0, loc="upper left")

    # (d) 5-Replicate Disjoint-Seed Reproducibility
    ax = axes[1, 1]
    r5 = rep8["reproducibility_5rep"]
    reps = np.arange(1, 6)
    seas_acc = merged["raw_seas5"]["dACC_sq"]
    ax.axhline(seas_acc, color=PAL["raw_seas5"], linestyle="--", linewidth=1.5, label=f"Raw SEAS5 ({seas_acc:.4f})")
    ax.axhline(merged["Phys_OceanConcat_DualTarget"]["dACC_sq"], color=PAL["Phys_OceanConcat_DualTarget"], linestyle="-.", linewidth=1.5,
               label=f"Phys-Concat (DualTarget) ({merged['Phys_OceanConcat_DualTarget']['dACC_sq']:.4f})")
    ax.plot(reps, r5["deep_f5_dACC_values"], "o-", color=PAL["PhysFiLM_DualTarget"], linewidth=2.1, markersize=7,
            label=f"PhysFiLM (DualTarget) (mean={r5['deep_f5_mean']:.4f}, spread={r5['deep_f5_spread']:.4f})")
    ax.plot(reps, r5["hybrid_f7_dACC_values"], "s-", color=PAL["Flagship_DeepPhys_Hybrid"], linewidth=2.3, markersize=7,
            label=f"Deep–Phys Hybrid (mean={r5['hybrid_f7_mean']:.4f}, spread={r5['hybrid_f7_spread']:.4f})")
    ax.fill_between(reps, min(r5["hybrid_f7_dACC_values"]), max(r5["hybrid_f7_dACC_values"]),
                    color=PAL["Flagship_DeepPhys_Hybrid"], alpha=0.15)
    ax.set_xticks(reps)
    ax.set_xticklabels([f"Seed Set {i}" for i in reps], fontsize=10.2)
    ax.set_ylabel(r"128m OOS $\sqrt{P}$-Anom Spatial ACC", fontsize=11.5)
    ax.set_title(f"(d) 5-Replicate Reproducibility (Gain/Spread = {r5['signal_to_spread_ratio']:.2f}×)", fontsize=11.8, fontweight="bold")
    ax.set_ylim(0.03, max(r5["hybrid_f7_dACC_values"]) + 0.025)
    ax.tick_params(axis="y", labelsize=10.2)
    ax.legend(frameon=False, fontsize=9.6, loc="lower right")

    fig.tight_layout()
    save_both(fig, out_dir, "Fig2_multimetric_benchmark")


def plot_fig3_seasonal_enso_annual(rep10: dict, rep8: dict, enso_stats: dict, out_dir: Path):
    """Monthly, Annual, FiLM-vs-Concat/NoOcean differences, and ENSO-phase stratification."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8))

    # (a) Calendar-month ACC (128m OOS) including NoOcean and Phys-Concat
    ax = axes[0, 0]
    m_acc = rep10["monthly_acc_128m"]
    mos = np.arange(1, 13)
    m_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    plot_specs = [
        ("raw_seas5", "Raw SEAS5", "o--", 1.6),
        ("PhysFiLM_NoOcean", "PhysFiLM (NoOcean)", "^:", 1.7),
        ("Phys_OceanConcat_DualTarget", "Phys-Concat (DualTarget)", "d-.", 1.7),
        ("PhysFiLM_DualTarget", "PhysFiLM (DualTarget)", "v-", 2.0),
        ("Flagship_DeepPhys_Hybrid", "Deep–Phys Hybrid", "s-", 2.4),
    ]
    for mk, lbl, fmt, lw in plot_specs:
        c = PAL[mk]
        ax.plot(mos, [m_acc[str(m)][mk] for m in mos], fmt, color=c, linewidth=lw, markersize=5.5, label=lbl)
    ax.axhline(0, color="#333", linewidth=0.8)
    ax.set_xticks(mos)
    ax.set_xticklabels(m_names, fontsize=10.0)
    ax.tick_params(axis="y", labelsize=10.2)
    ax.set_ylabel(r"Mean $\sqrt{P}$-Anom Spatial ACC", fontsize=11.5)
    ax.set_title("(a) Calendar-Month Lead-1 Skill (128m OOS, 2014–2024)", fontsize=11.8, fontweight="bold")
    ax.legend(frameon=False, fontsize=9.2, loc="upper right", ncol=2)

    # (b) Annual OOS ACC (2014-2024)
    ax = axes[0, 1]
    ann = rep10["annual_acc_128m"]
    yrs = sorted(int(y) for y in ann.keys())
    for mk, lbl, fmt, lw in plot_specs:
        c = PAL[mk]
        ax.plot(yrs, [ann[str(y)][mk] for y in yrs], fmt, color=c, linewidth=lw, markersize=5.5, label=lbl)
    ax.axvspan(2019.5, 2022.5, color="#A8D8F0", alpha=0.30, label="Fold 3: La Niña (2020–22)")
    ax.axvspan(2022.5, 2024.5, color="#F8D4E5", alpha=0.45, label="Fold 4: Held-Out (2023–24)")
    ax.axhline(0, color="#333", linewidth=0.8)
    ax.set_xticks(yrs)
    ax.set_xticklabels([str(y) for y in yrs], fontsize=9.8, rotation=25)
    ax.tick_params(axis="y", labelsize=10.2)
    ax.set_ylabel(r"Annual Mean $\sqrt{P}$-Anom ACC", fontsize=11.5)
    ax.set_title("(b) Annual OOS Trajectory (11 Years: 2014–2024)", fontsize=11.8, fontweight="bold")
    ax.set_ylim(-0.055, 0.255)
    ax.legend(frameon=False, fontsize=8.8, loc="upper left", ncol=2)

    # (c) Seasonal Incremental Skill: FiLM vs Concat and FiLM vs NoOcean
    ax = axes[1, 0]
    w8 = rep8["windows"]["full_4fold_128m_2014_2024"]
    w10 = rep10["new_model_windows"]["full_4fold_128m_2014_2024"]
    s_keys = ["MJJAS", "JJA", "NDJFM", "DJF", "MAM", "SON"]
    x = np.arange(len(s_keys))
    bw = 0.25
    d_film_nooc_sq = [w8["PhysFiLM_Full_sqstd"]["seasonal_dACC"][s] - w8["PhysFiLM_NoOcean"]["seasonal_dACC"][s] for s in s_keys]
    d_film_cat_sq = [w8["PhysFiLM_Full_sqstd"]["seasonal_dACC"][s] - w10["Phys_OceanConcat_sqstd"]["seasonal_dACC"][s] for s in s_keys]
    d_hyb_cat_du = [w8["Flagship_DeepPhys_Hybrid"]["seasonal_dACC"][s] - w10["Phys_OceanConcat_DualTarget"]["seasonal_dACC"][s] for s in s_keys]
    ax.bar(x - bw, d_film_nooc_sq, width=bw, color=PAL["PhysFiLM_DualTarget"], edgecolor=EDGE, linewidth=0.5, label="PhysFiLM (sqstd) − PhysFiLM (NoOcean)")
    ax.bar(x, d_film_cat_sq, width=bw, color=PAL["PureDL_WideEOF_OceanFiLM"], edgecolor=EDGE, linewidth=0.5, label="PhysFiLM (sqstd) − Phys-Concat (sqstd)")
    ax.bar(x + bw, d_hyb_cat_du, width=bw, color=PAL["Flagship_DeepPhys_Hybrid"], edgecolor=EDGE, linewidth=0.5, label="Deep–Phys Hybrid − Phys-Concat (DualTarget)")
    ax.axhline(0, color="#333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(s_keys, fontsize=10.5)
    ax.tick_params(axis="y", labelsize=10.2)
    ax.set_ylabel(r"$\Delta d\mathrm{ACC}$", fontsize=11.5)
    ax.set_title("(c) Seasonal Ocean-FiLM Gain vs NoOcean & Phys-Concat", fontsize=11.8, fontweight="bold")
    ax.set_ylim(-0.0032, 0.0178)
    ax.legend(frameon=False, fontsize=9.2, loc="upper left")

    # (d) ENSO-Phase Stratification (107m Hindcast 2014-2022, ERSST +-0.5C)
    ax = axes[1, 1]
    e107 = enso_stats["Hindcast_107m_2014_2022"]
    phases = ["El_Nino", "La_Nina", "Neutral"]
    plbls = [f"{p.replace('_', ' ')}\n(n={e107[p]['n_months']}m)" for p in phases]
    m_list = ["raw_seas5", "NoOcean", "Concat", "FiLM_Dual", "Hybrid"]
    m_names_e = ["Raw SEAS5", "PhysFiLM (NoOcean)", "Phys-Concat (DualTarget)", "PhysFiLM (DualTarget)", "Deep–Phys Hybrid"]
    m_cols = [PAL["raw_seas5"], PAL["PhysFiLM_NoOcean"], PAL["Phys_OceanConcat_DualTarget"], PAL["PhysFiLM_DualTarget"], PAL["Flagship_DeepPhys_Hybrid"]]
    x = np.arange(len(phases))
    bw = 0.16
    for i, (mk, mn, mc) in enumerate(zip(m_list, m_names_e, m_cols)):
        vals = [e107[p][mk]["dACC"] for p in phases]
        ax.bar(x + (i - 2) * bw, vals, width=bw, color=mc, edgecolor=EDGE, linewidth=0.5, label=mn)
    ax.axhline(0, color="#333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(plbls, fontsize=10.5)
    ax.tick_params(axis="y", labelsize=10.2)
    ax.set_ylabel(r"$\sqrt{P}$-Anom Spatial ACC", fontsize=11.5)
    ax.set_title("(d) Out-of-Sample ENSO-Phase Stratification (2014–2022, 107m)", fontsize=11.8, fontweight="bold")
    ax.set_ylim(0, 0.145)
    ax.legend(frameon=False, fontsize=9.0, loc="upper right", ncol=2)

    fig.tight_layout()
    save_both(fig, out_dir, "Fig3_seasonal_enso_annual")


def plot_spatial_cases(c_npz, e10_npz, year: int, stem: str, title_str: str, out_dir: Path):
    """4x5 Spatial Case Studies (Jan/Apr/Jul/Oct) clipped to China boundaries with SCS inset."""
    vm = c_npz["valid_mask"]
    lats = c_npz["china_lats"]
    lons = c_npz["china_lons"]
    w = compute_area_weights(lats, vm)
    yrs, mos = c_npz["years"], c_npz["months"]
    obs_z = c_npz["obs_z"]
    segs, _ = _get_china_geo(lats, lons)

    cols = [
        ("Observation", obs_z),
        ("Raw SEAS5", c_npz["z_raw_seas5"]),
        ("PhysFiLM (NoOcean)", c_npz["z_PhysFiLM_NoOcean"]),
        ("Phys-Concat (DualTarget)", e10_npz["z_Phys_OceanConcat_DualTarget"]),
        ("Deep–Phys Hybrid", c_npz["z_Flagship_DeepPhys_Hybrid"]),
    ]
    sel_months = [(1, "Jan"), (4, "Apr"), (7, "Jul"), (10, "Oct")]
    # Unnormalized shared physical scale [-1, 1] sigma (BrBG), preserving real amplitude contrast.
    levels = np.linspace(-1.0, 1.0, 21)

    def to_full_grid(v):
        g = np.full((120, 140), np.nan, dtype=np.float32)
        g[vm] = v
        return g

    extent = (73.0, 136.0, 16.0, 54.5)
    fig, axes = plt.subplots(
        4, 5, figsize=(12.6, 6.9),
        subplot_kw={"projection": ccrs.PlateCarree()},
    )
    cf_ref = None
    for r_i, (m_num, m_lbl) in enumerate(sel_months):
        idx = int(np.where((yrs == year) & (mos == m_num))[0][0])
        for c_i, (c_lbl, arr) in enumerate(cols):
            ax = axes[r_i, c_i]
            grid = to_full_grid(arr[idx])
            cf = _draw_china_map_panel(
                ax, lons, lats, grid, levels=levels, cmap=CMAP_PRECIP, segs=segs, extent=extent,
                show_xticks=(r_i == 3), show_yticks=(c_i == 0),
                tick_fs=9.6, border_lw=0.45,
            )
            cf_ref = cf
            if r_i == 0:
                is_final = c_i == len(cols) - 1
                ax.set_title(c_lbl, fontsize=11.5, fontweight="bold", pad=6,
                             color=PAL["Flagship_DeepPhys_Hybrid"] if is_final else "#1A1D24")
            if c_i == 0:
                ax.text(-0.24, 0.5, f"{m_lbl} {year}", transform=ax.transAxes, rotation=90,
                        ha="center", va="center", fontsize=11.5, fontweight="bold")
            else:
                acc_v = float(weighted_spatial_acc_series(arr[idx:idx + 1], obs_z[idx:idx + 1], w)[0])
                ax.text(
                    0.025, 0.045, f"ACC {acc_v:+.2f}", transform=ax.transAxes, fontsize=9.2,
                    bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#C5CBD3", lw=0.6, alpha=0.92),
                    zorder=6,
                )

    fig.subplots_adjust(left=0.055, right=0.895, top=0.950, bottom=0.050, wspace=0.045, hspace=0.06)
    fig.canvas.draw()
    for r_i in range(4):
        for c_i in range(5):
            _add_scs_inset(fig, axes[r_i, c_i], segs, lw=0.32)

    cbar_ax = fig.add_axes([0.914, 0.15, 0.014, 0.70])
    cb = fig.colorbar(cf_ref, cax=cbar_ax, ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=10.5)
    cb.set_label(r"Standardized $\sqrt{P}$ Anomaly ($\sigma$)", fontsize=11.5)
    cb.outline.set_linewidth(0.6)
    save_both(fig, out_dir, stem)


def plot_fig5_tcc_and_regions(rep10: dict, c_npz, e10_npz, out_dir: Path):
    """Spatial TCC maps over China (with effective-DOF p<0.05 stippling & SCS inset) + Regional breakdown."""
    vm = c_npz["valid_mask"]
    lats = c_npz["china_lats"]
    lons = c_npz["china_lons"]
    lon2d, lat2d = np.meshgrid(lons, lats)
    segs, in_china = _get_china_geo(lats, lons)

    def to_full_grid(v):
        g = np.full((120, 140), np.nan, dtype=np.float32)
        g[vm] = v
        return g

    def to_china_mask(m):
        g = np.zeros((120, 140), dtype=bool)
        g[vm] = m
        return g & in_china

    tcc_sig_info = rep10["tcc_sig_pct_neff"]
    fig = plt.figure(figsize=(12.8, 6.9))
    gs = fig.add_gridspec(2, 3, left=0.055, right=0.925, top=0.945, bottom=0.125, wspace=0.22, hspace=0.19)
    extent = (73.0, 136.0, 16.0, 54.5)

    def stat_box(ax, txt):
        ax.text(0.025, 0.955, txt, transform=ax.transAxes, fontsize=9.8, va="top",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C5CBD3", lw=0.6, alpha=0.92), zorder=6)

    panels = [
        ((0, 0), "raw_seas5", "(a) Raw SEAS5"),
        ((0, 1), "PhysFiLM_NoOcean", "(b) PhysFiLM (NoOcean)"),
        ((0, 2), "Phys_OceanConcat_DualTarget", "(c) Phys-Concat (DualTarget)"),
        ((1, 0), "Flagship_DeepPhys_Hybrid", "(d) Deep–Phys Hybrid"),
    ]
    tcc_levels = np.linspace(-0.35, 0.35, 15)
    map_axes = []
    cf_tcc = None
    for pos_idx, mk, title in panels:
        ax = fig.add_subplot(gs[pos_idx], projection=ccrs.PlateCarree())
        r_g = to_full_grid(e10_npz[f"tcc_{mk}"])
        sig_g = to_china_mask(e10_npz[f"tcc_sig_{mk}"])
        sy, sx = np.where(sig_g[::3, ::3])
        st_xy = (lon2d[::3, ::3][sy, sx], lat2d[::3, ::3][sy, sx]) if len(sy) else None
        cf_tcc = _draw_china_map_panel(
            ax, lons, lats, r_g, levels=tcc_levels, cmap=CMAP_DIV, segs=segs, extent=extent,
            show_xticks=(pos_idx[0] == 1), show_yticks=(pos_idx[1] == 0), tick_fs=9.8, border_lw=0.50,
            stipple_xy=st_xy, stipple_s=6.0,
        )
        mr = tcc_sig_info[mk]["mean_tcc"]
        sp = tcc_sig_info[mk]["sig_pos_area_pct"]
        is_final = mk == "Flagship_DeepPhys_Hybrid"
        ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left",
                     color=PAL[mk] if is_final else "#1A1D24")
        stat_box(ax, f"mean TCC {mr:.4f}\nsig.+ area {sp:.2f}%")
        map_axes.append(ax)
    # one shared colour bar for panels (a)-(d), placed beside panel (c)
    cax = fig.add_axes([0.938, 0.56, 0.012, 0.36])
    cb = fig.colorbar(cf_tcc, cax=cax, ticks=[-0.35, -0.175, 0.0, 0.175, 0.35])
    cb.ax.tick_params(labelsize=9.8)
    cb.set_label("Gridwise TCC, panels (a)–(d)", fontsize=10.8)
    cb.outline.set_linewidth(0.6)

    # (e) Hybrid - SEAS5 TCC difference
    w = compute_area_weights(lats, vm)
    ax_e = fig.add_subplot(gs[1, 1], projection=ccrs.PlateCarree())
    tcc_diff = e10_npz["tcc_Flagship_DeepPhys_Hybrid"] - e10_npz["tcc_raw_seas5"]
    pos_pct = float(np.sum(w * (tcc_diff > 0)) * 100.0)
    diff_levels = np.linspace(-0.25, 0.25, 11)
    cf_d = _draw_china_map_panel(
        ax_e, lons, lats, to_full_grid(tcc_diff), levels=diff_levels, cmap=CMAP_DIV, segs=segs, extent=extent,
        show_xticks=True, show_yticks=False, tick_fs=9.8, border_lw=0.50,
    )
    ax_e.set_title("(e) TCC diff.: Deep–Phys Hybrid − Raw SEAS5", fontsize=11.2, fontweight="bold", loc="left")
    stat_box(ax_e, f"{pos_pct:.2f}% of land area > 0")
    cb_e = fig.colorbar(cf_d, cax=ax_e.inset_axes([0.10, -0.25, 0.80, 0.055]), orientation="horizontal",
                        ticks=[-0.25, -0.125, 0.0, 0.125, 0.25])
    cb_e.ax.tick_params(labelsize=9.5)
    cb_e.set_label(r"$\Delta\mathrm{TCC}$", fontsize=10.8)
    cb_e.outline.set_linewidth(0.6)
    map_axes.append(ax_e)

    # (f) Regional dACC breakdown including NoOcean & Phys-Concat
    ax = fig.add_subplot(gs[1, 2])
    regs = rep10["regional_128m_all"]
    r_keys = ["East_Monsoon", "North_China", "Yangtze_Huai", "South_China", "Southwest", "Northwest"]
    r_lbls = ["East\nMonsoon", "North\nChina", "Yangtze-\nHuaihe", "South\nChina", "South-\nwest", "North-\nwest"]
    m_keys = ["raw_seas5", "PhysFiLM_NoOcean", "Phys_OceanConcat_DualTarget", "PhysFiLM_DualTarget", "Flagship_DeepPhys_Hybrid"]
    m_lbls = ["Raw SEAS5", "PhysFiLM (NoOcean)", "Phys-Concat (DualTarget)", "PhysFiLM (DualTarget)", "Deep–Phys Hybrid"]
    x = np.arange(len(r_keys))
    bw = 0.16
    for i, (mk, ml) in enumerate(zip(m_keys, m_lbls)):
        c = PAL[mk]
        vals = [regs[rk][mk]["dACC"] for rk in r_keys]
        ax.bar(x + (i - 2) * bw, vals, width=bw, color=c, edgecolor=EDGE, linewidth=0.5, label=ml)
    ax.axhline(0, color="#333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(r_lbls, fontsize=9.6)
    ax.tick_params(axis="y", labelsize=9.8)
    ax.set_ylabel(r"Regional $d\mathrm{ACC}$", fontsize=11.0)
    ax.set_title("(f) Regional Lead-1 ACC (128m OOS)", fontsize=11.5, fontweight="bold", loc="left")
    ax.set_ylim(-0.045, 0.165)
    ax.legend(frameon=False, fontsize=8.4, loc="upper left", ncol=2)

    fig.canvas.draw()
    for m_ax in map_axes:
        _add_scs_inset(fig, m_ax, segs, lw=0.38)
    save_both(fig, out_dir, "Fig6_spatial_tcc_and_regions")


def plot_fig6_variable_importance(rep11: dict, out_dir: Path):
    """Systematic 10-variable LOVO + Physical-Group Ablation & Regional Heatmap (exp11)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # (a) LOVO dACC drop (All10_drop_X vs All10_Full) + Group drops vs Clean8_Full
    ax = axes[0]
    items = [
        ("All10_drop_tp", "Drop Precipitation"),
        ("All10_drop_v200", "Drop V200 (200 hPa V)"),
        ("All10_drop_t850", "Drop T850 (850 hPa T)"),
        ("All10_drop_h200", "Drop H200 (200 hPa Z)"),
        ("All10_drop_v850", "Drop V850 (850 hPa V)"),
        ("All10_drop_t2m", "Drop T2m (2m Temp)"),
        ("All10_drop_u200", "Drop U200 (200 hPa U)"),
        ("All10_drop_u850", "Drop U850 (850 hPa U)"),
        ("All10_drop_h500", "Drop H500 (500 hPa Z)"),
        ("All10_drop_slp", "Drop SLP (Sea-Level P)"),
        ("Clean8_drop_UpperJet_h200_u200", "Group: Upper Jet (H200+U200)"),
        ("Clean8_drop_LowMoist_t850_u850_v850", "Group: Low-Level (T/U/V850)"),
        ("Clean8_drop_MidCirc_h500_slp", "Group: Mid-Circ (H500+SLP)"),
        ("Clean8_NoOcean", "Drop Ocean-FiLM (Clean8)"),
    ]
    y_pos = np.arange(len(items))[::-1]
    drops_all, drops_mjjas, err_lo, err_hi, p_vals = [], [], [], [], []
    for key, _ in items:
        dv = rep11[key]["delta_vs_ref"]
        d_all = dv["dACC_drop"]
        drops_all.append(d_all)
        drops_mjjas.append(dv["mjjas_drop"])
        ci_lo = dv["sig"]["boot_ci_lo"]
        ci_hi = dv["sig"]["boot_ci_hi"]
        err_lo.append(max(d_all - ci_lo, 0.0))
        err_hi.append(max(ci_hi - d_all, 0.0))
        p_vals.append(dv["sig"]["wilcoxon_p"])

    cols = []
    for d, pv in zip(drops_all, p_vals):
        if pv < 0.05:
            cols.append(ACCENT_SIG)
        elif d > 0.002:
            cols.append(ACCENT_POS)
        else:
            cols.append(NEUTRAL)
    ax.barh(y_pos, drops_all, height=0.62, color=cols, edgecolor=EDGE, linewidth=0.5)
    ax.errorbar(drops_all, y_pos, xerr=[err_lo, err_hi], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=2.8, label="95% Block-Boot CI")
    ax.scatter(drops_mjjas, y_pos, marker="D", s=34, color="#FFFFFF", edgecolor="#1A1D24", linewidth=1.1, zorder=5, label="Warm Monsoon (MJJAS) Drop")
    # Explicit color legend handles for bars
    from matplotlib.patches import Patch
    handles, labels = ax.get_legend_handles_labels()
    bar_handles = [
        Patch(facecolor=ACCENT_SIG, edgecolor=EDGE, label="128m Drop (p < 0.05)"),
        Patch(facecolor=ACCENT_POS, edgecolor=EDGE, label="128m Drop (positive, n.s.)"),
        Patch(facecolor=NEUTRAL, edgecolor=EDGE, label="128m Drop (neutral/neg.)"),
    ]
    ax.axvline(0, color="#333", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in items], fontsize=9.8)
    ax.tick_params(axis="x", labelsize=10.0)
    ax.set_xlabel(r"Skill Loss upon Removal ($\Delta d\mathrm{ACC}$, positive = helpful)", fontsize=11.0)
    ax.set_title("(a) 10-Predictor Leave-One-Out & Group Importance", fontsize=11.8, fontweight="bold")
    ax.legend(handles=bar_handles + handles, frameon=False, fontsize=9.0, loc="lower right")

    # (b) Regional drop heatmap across 6 China sub-regions
    ax = axes[1]
    reg_keys = ["East_Monsoon", "North_China", "Yangtze_Huai", "South_China", "Southwest", "Northwest"]
    reg_lbls = ["East\nMonsoon", "North\nChina", "Yangtze-\nHuaihe", "South\nChina", "South-\nwest", "North-\nwest"]
    hm_items = items[:-1]
    mat = np.zeros((len(hm_items), len(reg_keys)))
    for i, (k, _) in enumerate(hm_items):
        rd = rep11[k]["delta_vs_ref"]["regions_drop"]
        for j, rk in enumerate(reg_keys):
            mat[i, j] = rd[rk]
    norm = TwoSlopeNorm(vmin=-0.015, vcenter=0.0, vmax=0.043)
    im = ax.imshow(mat, cmap=CMAP_DIV, norm=norm, aspect="auto")
    ax.set_xticks(np.arange(len(reg_keys)))
    ax.set_xticklabels(reg_lbls, fontsize=9.5)
    ax.set_yticks(np.arange(len(hm_items)))
    ax.set_yticklabels([lbl for _, lbl in hm_items], fontsize=9.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            tc = "white" if abs(v) > 0.022 else "#111111"
            ax.text(j, i, f"{v:+.4f}", ha="center", va="center", fontsize=8.2, color=tc)
    ax.set_title(r"(b) Regional Skill Drop ($\Delta d\mathrm{ACC}$) by Sub-Region", fontsize=11.8, fontweight="bold")
    cb6 = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb6.ax.tick_params(labelsize=9.8)
    cb6.set_label(r"$\Delta d\mathrm{ACC}$", fontsize=11.0)

    fig.tight_layout()
    save_both(fig, out_dir, "Fig7_variable_importance")


def compute_enso_stratified_json(c_npz, e10_npz, out_dir: Path) -> dict:
    raw_dir = Path(r"D:\Hydro_Workspace\cache\Lead1_Forecast\lead1_raw_v1")
    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    dates = pd.DatetimeIndex(manifest["dates"])
    months = np.asarray(dates.month)
    ersst_lags = np.load(raw_dir / "ersst_lags.npy")
    ersst_lats = np.load(raw_dir / "ersst_lats.npy")
    ersst_lons = np.load(raw_dir / "ersst_lons.npy")
    tr_m = np.asarray(dates <= "2022-12-01")
    s_m2 = deseasonalize_field(ersst_lags[:, 5], months, tr_m, detrend=False, standardize=False)
    n34_deg = _box_mean(s_m2, ersst_lats, ersst_lons, -5, 5, 190, 240)
    n34_oos = n34_deg[np.asarray(dates >= "2014-01-01")]

    w = compute_area_weights(c_npz["china_lats"], c_npz["valid_mask"])
    obs_z, obs_mm = c_npz["obs_z"], c_npz["obs_mm"]
    folds = c_npz["folds"]
    mods = {
        "raw_seas5": (c_npz["z_raw_seas5"], c_npz["mm_raw_seas5"]),
        "bc_seas5": (c_npz["z_bc_seas5"], c_npz["mm_bc_seas5"]),
        "NoOcean": (c_npz["z_PhysFiLM_NoOcean"], c_npz["mm_PhysFiLM_NoOcean"]),
        "Concat": (e10_npz["z_Phys_OceanConcat_DualTarget"], e10_npz["mm_Phys_OceanConcat_DualTarget"]),
        "FiLM_Dual": (c_npz["z_PhysFiLM_DualTarget"], c_npz["mm_PhysFiLM_DualTarget"]),
        "PhysMOS": (c_npz["z_Analytical_PhysMOS"], c_npz["mm_Analytical_PhysMOS"]),
        "Hybrid": (c_npz["z_Flagship_DeepPhys_Hybrid"], c_npz["mm_Flagship_DeepPhys_Hybrid"]),
    }
    res = {}
    for label, submask in [("Hindcast_107m_2014_2022", folds <= 2), ("Full_128m_2014_2024", np.ones(len(folds), dtype=bool))]:
        res[label] = {}
        for pname, pm in [
            ("El_Nino", submask & (n34_oos >= 0.5)),
            ("La_Nina", submask & (n34_oos <= -0.5)),
            ("Neutral", submask & (n34_oos > -0.5) & (n34_oos < 0.5)),
        ]:
            row = {"n_months": int(pm.sum())}
            for mk, (pz, pmm) in mods.items():
                dacc = float(np.mean(weighted_spatial_acc_series(pz[pm], obs_z[pm], w)))
                _, dtcc, _ = gridwise_tcc(pz[pm], obs_z[pm], w)
                rmse = float(np.sqrt(np.mean(np.sum(w[None, :] * (pmm[pm] - obs_mm[pm]) ** 2, axis=1))))
                row[mk] = {"dACC": dacc, "dTCC": float(dtcc), "RMSE_mm": rmse}
            res[label][pname] = row
    (out_dir / "enso_stratified_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def plot_fig7_symmetric_ablation(rep12: dict, e12_npz, out_dir: Path):
    """Symmetric ablation (Zero Ocean vs Zero Atm) + Shuffled Controls + Spatial Attribution Maps."""
    sym = rep12["symmetric_ablation"]
    interp = rep12["interpretability"]

    fig = plt.figure(figsize=(12.6, 9.6))
    gs = fig.add_gridspec(
        3, 3, height_ratios=[1.08, 1.0, 1.0],
        left=0.060, right=0.955, top=0.935, bottom=0.055, hspace=0.44, wspace=0.30,
    )

    # (a) Symmetric Ablation Quantitative Bar Chart (spanning cols 0..1)
    ax_bar = fig.add_subplot(gs[0, :2])
    order = [
        "NoOcean_Baseline", "Concat_ZeroOcean", "Concat_ZeroAtm", "Concat_Full",
        "FiLM_ZeroOcean", "FiLM_ZeroAtm", "FiLM_Full", "FiLM_ShuffledTrain", "FiLM_ShuffledEval",
    ]
    lbls = [
        "PhysFiLM\n(NoOcean)", "Concat\nZeroOc", "Concat\nZeroAtm", "Concat\nFull",
        "FiLM\nZeroOc", "FiLM\nZeroAtm", "FiLM\nFull", "FiLM\nShufTrain", "FiLM\nShufEval",
    ]
    cols = [PAL["PhysFiLM_NoOcean"], "#A897D8", "#C9B6E4", PAL["Phys_OceanConcat_DualTarget"],
            "#6F8FE0", "#A8C0EE", PAL["PhysFiLM_DualTarget"], "#E58BB0", "#F2A9C3"]
    x = np.arange(len(order))
    bw = 0.36
    v128 = [sym[k]["dACC_sq_128m"] for k in order]
    vmj = [sym[k]["dACC_sq_MJJAS"] for k in order]
    b1 = ax_bar.bar(x - bw / 2, v128, width=bw, color=cols, edgecolor=EDGE, linewidth=0.5, label="128m All-Month dACC")
    b2 = hatched_bars(ax_bar, x + bw / 2, vmj, bw, cols, "///", "Warm Monsoon (MJJAS) dACC")
    for bar, v in zip(b1, v128):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, max(v, 0) + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", rotation=90)
    for bar, v in zip(b2, vmj):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, max(v, 0) + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=7.6, rotation=90)
    ax_bar.axhline(0, color="#333", linewidth=0.8)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(lbls, fontsize=9.2)
    ax_bar.tick_params(axis="y", labelsize=9.8)
    ax_bar.set_ylabel(r"$\sqrt{P}$-Anom Spatial ACC", fontsize=11.0)
    ax_bar.set_title("(a) Symmetric ablation and shuffled-ocean controls (128m vs MJJAS)", fontsize=11.5, fontweight="bold", loc="left")
    ax_bar.set_ylim(-0.005, max(max(v128), max(vmj)) * 1.54)
    ax_bar.legend(frameon=False, fontsize=9.5, loc="upper right")

    # (b) Real vs Shuffled-Train Modulation RMS Amplitude (col 2)
    ax_rms = fig.add_subplot(gs[0, 2])
    cats = ["Warm γ", "Warm β", "Warm oc_eof", "Cold γ", "Cold β", "Cold oc_eof"]
    real_v = [
        interp["warm"]["amp_real"]["gamma_rms"], interp["warm"]["amp_real"]["beta_rms"], interp["warm"]["amp_real"]["oceof_rms"],
        interp["cold"]["amp_real"]["gamma_rms"], interp["cold"]["amp_real"]["beta_rms"], interp["cold"]["amp_real"]["oceof_rms"],
    ]
    shuf_v = [
        interp["warm"]["amp_shuffled_train"]["gamma_rms"], interp["warm"]["amp_shuffled_train"]["beta_rms"], interp["warm"]["amp_shuffled_train"]["oceof_rms"],
        interp["cold"]["amp_shuffled_train"]["gamma_rms"], interp["cold"]["amp_shuffled_train"]["beta_rms"], interp["cold"]["amp_shuffled_train"]["oceof_rms"],
    ]
    xr = np.arange(len(cats))
    ax_rms.bar(xr - 0.18, real_v, width=0.36, color=PAL["PhysFiLM_DualTarget"], edgecolor=EDGE, linewidth=0.5, label="Real ocean signal")
    ax_rms.bar(xr + 0.18, shuf_v, width=0.36, color=NEUTRAL, edgecolor=EDGE, linewidth=0.5, label="Shuffled-ocean control")
    for i, (rv, sv) in enumerate(zip(real_v, shuf_v)):
        ratio = rv / max(sv, 1e-6)
        ax_rms.text(xr[i], max(rv, sv) + 0.003, f"{ratio:.2f}×", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax_rms.set_xticks(xr)
    ax_rms.set_xticklabels(cats, fontsize=9.2, rotation=22)
    ax_rms.tick_params(axis="y", labelsize=9.8)
    ax_rms.set_ylabel("RMS Modulation Amplitude", fontsize=11.0)
    ax_rms.set_title("(b) Modulation Amplitude: Real vs Shuffled", fontsize=11.5, fontweight="bold")
    ax_rms.set_ylim(0, max(real_v) * 1.44)
    ax_rms.legend(frameon=False, fontsize=9.2, loc="upper right")

    # (c)-(h) 6 Spatial Input-Gradient Attribution Maps over China
    vm = e12_npz["valid_mask"]
    lats = e12_npz["china_lats"]
    lons = e12_npz["china_lons"]
    segs, _ = _get_china_geo(lats, lons)

    sal_specs = [
        (1, 0, "sal_NoOcean_Baseline", "(c) Attribution: PhysFiLM (NoOcean)"),
        (1, 1, "sal_Concat_ZeroOcean", "(d) Attribution: Concat (Zero Ocean)"),
        (1, 2, "sal_Concat_ZeroAtm", "(e) Attribution: Concat (Zero Atm)"),
        (2, 0, "sal_FiLM_ZeroOcean", "(f) Attribution: FiLM (Zero Ocean)"),
        (2, 1, "sal_FiLM_ZeroAtm", "(g) Attribution: FiLM (Zero Atm)"),
        (2, 2, "sal_FiLM_Full", "(h) Attribution: FiLM (Full)"),
    ]
    # Shared color scale based on 99th percentile of full models so zeroed-atm collapse is visually obvious!
    full_max = float(np.nanpercentile(np.where(vm, e12_npz["sal_FiLM_Full"], np.nan), 99.0))
    vmax_sal = max(full_max, 1e-6)
    sal_levels = np.linspace(0.0, 1.0, 21)

    sal_axes = []
    for r_i, c_i, skey, stitle in sal_specs:
        ax = fig.add_subplot(gs[r_i, c_i], projection=ccrs.PlateCarree())
        arr = np.where(vm, e12_npz[skey], np.nan)
        cf = _draw_china_map_panel(
            ax, lons, lats, arr / vmax_sal, levels=sal_levels, cmap=CMAP_SEQ, segs=segs,
            show_xticks=True, show_yticks=True, tick_fs=9.4, border_lw=0.50,
        )
        m_val = float(np.nanmean(arr))
        if m_val < 1e-12:
            ax.set_title(f"{stitle}\n" + r"mean $|\nabla x \cdot x|$ = 0.00", fontsize=10.6, fontweight="bold")
        else:
            ax.set_title(
                f"{stitle}\n" + r"mean $|\nabla x \cdot x|$ = " + f"{m_val*1e5:.2f}" + r"$\times 10^{-5}$",
                fontsize=10.6, fontweight="bold",
            )
        if m_val < 1e-12:
            ax.text(0.5, 0.55, "Atmospheric input zeroed:\nattribution is identically 0", transform=ax.transAxes,
                    ha="center", va="center", fontsize=10.0, color="#4B5563",
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#C5CBD3", lw=0.6), zorder=6)
        cb7 = plt.colorbar(cf, ax=ax, fraction=0.042, pad=0.03, ticks=[0.0, 0.25, 0.5, 0.75, 1.0])
        cb7.ax.tick_params(labelsize=9.4)
        cb7.set_label("Norm. Attribution", fontsize=10.2)
        sal_axes.append(ax)

    fig.canvas.draw()
    for s_ax in sal_axes:
        _add_scs_inset(fig, s_ax, segs, lw=0.38)
    save_both(fig, out_dir, "Fig8_symmetric_ablation")


def plot_fig8_film_pca_corr(rep12: dict, e12_npz, out_dir: Path):
    """FiLM gamma/beta PCA manifolds + Channel-wise Ocean Correlations + 1000-trial Null."""
    interp = rep12["interpretability"]["warm"]
    oc_names = interp["ocean_names"]
    short_oc = ["IP_grad", "Niño3.4", "ΔNiño3.4", "Niño1+2", "IOBW", "ΔWNP-SCS", "ΔDMI", "PDO", "Kuroshio", "ΔEMI"]

    pg = e12_npz["warm_pg"]
    pb = e12_npz["warm_pb"]
    oc = e12_npz["warm_oc"]
    cg = e12_npz["warm_cg"]  # (32, 10)
    nino34 = oc[:, 1]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))

    # (a) PCA of gamma
    ax = axes[0, 0]
    sc0 = ax.scatter(pg[:, 0], pg[:, 1], c=nino34, cmap=CMAP_DIV, vmin=-2.2, vmax=2.2, s=42, edgecolor="#222", linewidth=0.45)
    vr_g = interp["pca_gamma_var_ratio"]
    ax.set_xlabel(f"FiLM γ PC1 ({vr_g[0]*100:.2f}% var)", fontsize=11.0)
    ax.set_ylabel(f"FiLM γ PC2 ({vr_g[1]*100:.2f}% var)", fontsize=11.0)
    ax.tick_params(axis="both", labelsize=10.0)
    ax.set_title(f"(a) Warm-Season FiLM γ PCA Manifold\nPC1 r(Niño3.4)={interp['pc1_corr_nino34']['gamma']:+.2f}, r(IP_grad)={interp['pc1_corr_ip_grad']['gamma']:+.2f}", fontsize=11.4, fontweight="bold")
    cb0 = plt.colorbar(sc0, ax=ax, fraction=0.045, pad=0.03)
    cb0.ax.tick_params(labelsize=9.8)
    cb0.set_label("Niño3.4 (σ)", fontsize=10.8)

    # (b) PCA of beta
    ax = axes[0, 1]
    sc1 = ax.scatter(pb[:, 0], pb[:, 1], c=nino34, cmap=CMAP_DIV, vmin=-2.2, vmax=2.2, s=42, edgecolor="#222", linewidth=0.45)
    vr_b = interp["pca_beta_var_ratio"]
    ax.set_xlabel(f"FiLM β PC1 ({vr_b[0]*100:.2f}% var)", fontsize=11.0)
    ax.set_ylabel(f"FiLM β PC2 ({vr_b[1]*100:.2f}% var)", fontsize=11.0)
    ax.tick_params(axis="both", labelsize=10.0)
    ax.set_title(f"(b) Warm-Season FiLM β PCA Manifold\nPC1 r(Niño3.4)={interp['pc1_corr_nino34']['beta']:+.2f}, r(IP_grad)={interp['pc1_corr_ip_grad']['beta']:+.2f}", fontsize=11.4, fontweight="bold")
    cb1 = plt.colorbar(sc1, ax=ax, fraction=0.045, pad=0.03)
    cb1.ax.tick_params(labelsize=9.8)
    cb1.set_label("Niño3.4 (σ)", fontsize=10.8)

    # (c) Channel-wise correlation heatmap (32 channels x 10 ocean predictors)
    ax = axes[1, 0]
    im = ax.imshow(cg, cmap=CMAP_DIV, vmin=-0.85, vmax=0.85, aspect="auto")
    ax.set_xticks(np.arange(len(short_oc)))
    ax.set_xticklabels(short_oc, fontsize=9.8, rotation=30, ha="right")
    ax.tick_params(axis="y", labelsize=10.0)
    ax.set_ylabel("Latent Channel Index (0–31)", fontsize=11.0)
    ax.set_title("(c) Channel-Wise Pearson r(γ_ch, Ocean Predictor)", fontsize=11.4, fontweight="bold")
    cb2 = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb2.ax.tick_params(labelsize=9.8)
    cb2.set_label("Correlation r", fontsize=10.8)

    # (d) Mean |r| vs 1,000-Trial Permutation Null (95% & 99%)
    ax = axes[1, 1]
    x = np.arange(len(short_oc))
    bw = 0.35
    mg = interp["gamma_mean_abs_corr"]
    mb = interp["beta_mean_abs_corr"]
    n95 = interp["null95_gamma_mean_abs_corr"]
    n99 = interp["null99_gamma_mean_abs_corr"]
    ax.bar(x - bw / 2, mg, width=bw, color=PAL["PhysFiLM_DualTarget"], edgecolor=EDGE, linewidth=0.5, label="FiLM γ Mean |r|")
    ax.bar(x + bw / 2, mb, width=bw, color=PAL["Flagship_DeepPhys_Hybrid"], edgecolor=EDGE, linewidth=0.5, label="FiLM β Mean |r|")
    ax.plot(x, n95, "--", color="#1A1D24", linewidth=1.4, label="1,000-Trial 95% Null")
    ax.plot(x, n99, ":", color="#8E1F55", linewidth=1.7, label="1,000-Trial 99% Null")
    ax.set_xticks(x)
    ax.set_xticklabels(short_oc, fontsize=9.8, rotation=30, ha="right")
    ax.tick_params(axis="y", labelsize=10.0)
    ax.set_ylabel("Mean |Correlation| across 32 Channels", fontsize=11.0)
    ax.set_title("(d) Mean |r| vs 1,000-Trial Permutation Null", fontsize=11.4, fontweight="bold")
    ax.set_ylim(0, max(max(mg), max(mb), max(n99)) * 1.42)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2)

    fig.tight_layout()
    save_both(fig, out_dir, "Fig9_film_pca_and_ocean_corr")


def plot_fig9_teleconnection_maps(rep12: dict, e12_npz, out_dir: Path):
    """Global/Indo-Pacific SST & Z500 Teleconnection Sensitivity Maps + Shuffled Control."""
    elats = e12_npz["ersst_lats"]
    elons = e12_npz["ersst_lons"]
    clats = e12_npz["china_lats"]
    clons = e12_npz["china_lons"]
    segs, _ = _get_china_geo(clats, clons)

    wide_lats = np.linspace(69.5, -19.5, 90)
    wide_lons = np.linspace(30.5, 179.5, 150)

    fig = plt.figure(figsize=(12.8, 7.6))
    gs = fig.add_gridspec(2, 2, left=0.055, right=0.955, top=0.92, bottom=0.07, wspace=0.22, hspace=0.36)

    sst_specs = [
        ((0, 0), e12_npz["warm_sst_map_g1"], "(a) Warm (AMJJAS) SST Sensitivity: r(SST_M-2, γ PC1)"),
        ((0, 1), e12_npz["cold_sst_map_g1"], "(b) Cold (ONDJFM) SST Sensitivity: r(SST_M-2, γ PC1)"),
        ((1, 1), e12_npz["warm_sst_map_shuf"], "(d) Shuffled-Ocean Control: r(SST_M-2, γ_shuf PC1)\n(reflects test-manifold ENSO/PDO covariance)"),
    ]
    sst_levels = np.linspace(-0.75, 0.75, 16)
    for pos_idx, arr, title in sst_specs:
        ax = fig.add_subplot(gs[pos_idx], projection=ccrs.PlateCarree(central_longitude=180.0))
        arr_c, lons_c = add_cyclic_point(arr, coord=elons)
        ax.set_global()
        cf = ax.contourf(lons_c, elats, arr_c, levels=sst_levels, cmap=CMAP_DIV, extend="both", transform=ccrs.PlateCarree(), zorder=1)
        ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor=MAP_LAND, edgecolor="none", zorder=2)
        ax.add_feature(cfeature.COASTLINE.with_scale("110m"), linewidth=0.50, edgecolor="#4B5563", zorder=3)
        ax.add_collection(LineCollection(segs, linewidths=0.32, colors=PROV_LINE, transform=ccrs.PlateCarree(), zorder=4))
        ax.set_xticks([0, 60, 120, 180, -120, -60], crs=ccrs.PlateCarree())
        ax.set_yticks([-60, -30, 0, 30, 60], crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=False))
        ax.yaxis.set_major_formatter(LatitudeFormatter())
        ax.tick_params(axis="both", labelsize=9.6)
        ax.spines["geo"].set_linewidth(0.65)
        ax.spines["geo"].set_edgecolor("#6B7280")
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        cb_s = plt.colorbar(cf, ax=ax, fraction=0.032, pad=0.03, ticks=np.arange(-0.75, 0.76, 0.30))
        cb_s.ax.tick_params(labelsize=9.4)
        cb_s.set_label("Correlation r", fontsize=10.2)
        cb_s.outline.set_linewidth(0.6)

    # (c) Wide Indo-Pacific–Eurasian 500 hPa Height
    ax_c = fig.add_subplot(gs[1, 0], projection=ccrs.PlateCarree())
    ax_c.set_extent([30.5, 179.5, -19.5, 69.5], crs=ccrs.PlateCarree())
    h5_levels = np.linspace(-0.65, 0.65, 14)
    cf_c = ax_c.contourf(wide_lons, wide_lats, e12_npz["warm_h5_map_g1"], levels=h5_levels, cmap=CMAP_DIV, extend="both", transform=ccrs.PlateCarree(), zorder=1)
    ax_c.add_feature(cfeature.LAND.with_scale("110m"), facecolor=MAP_LAND, edgecolor="none", zorder=0)
    ax_c.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor=MAP_OCEAN, edgecolor="none", zorder=0)
    ax_c.add_feature(cfeature.COASTLINE.with_scale("110m"), linewidth=0.50, edgecolor="#4B5563", zorder=2)
    ax_c.add_collection(LineCollection(segs, linewidths=0.35, colors=PROV_LINE, transform=ccrs.PlateCarree(), zorder=3))
    ax_c.set_xticks([40, 80, 120, 160], crs=ccrs.PlateCarree())
    ax_c.set_yticks([-10, 10, 30, 50], crs=ccrs.PlateCarree())
    ax_c.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=False))
    ax_c.yaxis.set_major_formatter(LatitudeFormatter())
    ax_c.tick_params(axis="both", labelsize=9.6)
    ax_c.spines["geo"].set_linewidth(0.65)
    ax_c.spines["geo"].set_edgecolor("#6B7280")
    ax_c.set_title("(c) Warm (AMJJAS) 500 hPa Height: r(Z500_L1, γ PC1)", fontsize=10.8, fontweight="bold")
    cb_c = plt.colorbar(cf_c, ax=ax_c, fraction=0.036, pad=0.03,
                        ticks=np.arange(-0.6, 0.61, 0.3))
    cb_c.ax.tick_params(labelsize=9.4)
    cb_c.set_label("Correlation r", fontsize=10.2)
    cb_c.outline.set_linewidth(0.6)

    save_both(fig, out_dir, "Fig10_teleconnection_sensitivity")


def main():
    paths = SubprojectPaths(__file__).ensure_dirs()
    exp_dir = paths.get_exp_dir(os.environ.get("LEAD1_EXP", "revised_manuscript_figures_v5"))
    fig_dir = exp_dir / "figures"

    # Restrict the run to the figures named on the command line (e.g. "fig4 fig10"),
    # so a styling change does not silently re-render unrelated panels.
    wanted = {arg.lower() for arg in sys.argv[1:] if not arg.startswith("-")}

    def want(tag: str) -> bool:
        return not wanted or tag in wanted

    rep8 = json.loads((paths.results_dir / "final_confirmatory_4fold" / "confirmatory_4fold_report.json").read_text(encoding="utf-8"))
    rep10 = json.loads((paths.results_dir / "exp10_concat_and_significance" / "exp10_report.json").read_text(encoding="utf-8"))
    rep11 = json.loads((paths.results_dir / "exp11_variable_importance" / "exp11_variable_importance.json").read_text(encoding="utf-8"))

    c_npz = np.load(paths.results_dir / "final_confirmatory_4fold" / "confirmatory_4fold_predictions.npz")
    e10_npz = np.load(paths.results_dir / "exp10_concat_and_significance" / "exp10_predictions.npz")

    enso_stats = compute_enso_stratified_json(c_npz, e10_npz, exp_dir)
    # Fig1 (architecture) is maintained separately as Fig1_arch_new.jpg and is not regenerated here.
    if want("fig2"):
        plot_fig2_multimetric(rep10, rep8, fig_dir)
    if want("fig3"):
        plot_fig3_seasonal_enso_annual(rep10, rep8, enso_stats, fig_dir)
    if want("fig4"):
        plot_spatial_cases(c_npz, e10_npz, 2023, "Fig4_spatial_cases_2023",
                           "Blind Independent Spatial Forecast Comparison (Jan, Apr, Jul, Oct 2023)", fig_dir)
    if want("fig5"):
        plot_spatial_cases(c_npz, e10_npz, 2021, "Fig5_spatial_cases_2021_lanina",
                           "Non-El-Niño (Triple-Dip La Niña Fold 3) Spatial Forecast Comparison (Jan, Apr, Jul, Oct 2021)", fig_dir)
    if want("fig6"):
        plot_fig5_tcc_and_regions(rep10, c_npz, e10_npz, fig_dir)
    if want("fig7"):
        plot_fig6_variable_importance(rep11, fig_dir)

    e12_json_p = paths.results_dir / "exp12_interpretability_suite" / "exp12_interpretability.json"
    e12_npz_p = paths.results_dir / "exp12_interpretability_suite" / "exp12_interpretability_arrays.npz"
    if e12_json_p.exists() and e12_npz_p.exists():
        rep12 = json.loads(e12_json_p.read_text(encoding="utf-8"))
        e12_npz = np.load(e12_npz_p)
        if want("fig8"):
            plot_fig7_symmetric_ablation(rep12, e12_npz, fig_dir)
        if want("fig9"):
            plot_fig8_film_pca_corr(rep12, e12_npz, fig_dir)
        if want("fig10"):
            plot_fig9_teleconnection_maps(rep12, e12_npz, fig_dir)
        print(f"Generated Figs 2-10 in {fig_dir} and synced to {PKG_FIG_DIR}", flush=True)
    else:
        print(f"Generated Figs 2-7 in {fig_dir} (waiting for exp12 for Figs 8-10)", flush=True)


if __name__ == "__main__":
    main()
