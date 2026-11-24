"""Generate publication-grade (>=300 DPI PNG + SVG) Lead-1 evaluation figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.paths import SubprojectPaths
from metrics_and_targets import compute_area_weights, gridwise_tcc

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 330,
    "savefig.bbox": "tight",
})

# Colorblind-safe Okabe-Ito inspired palette
PAL = {
    "raw_seas5": "#7F7F7F",
    "bc_seas5": "#A6A6A6",
    "Legacy_UNet32_frac": "#D55E00",
    "PureDL_WideEOF_OceanFiLM": "#56B4E9",
    "PhysFiLM_NoOcean": "#009E73",
    "PhysFiLM_DualTarget": "#0072B2",
    "Analytical_PhysMOS": "#E69F00",
    "Flagship_DeepPhys_Hybrid": "#CC79A7",
}

LABELS = {
    "raw_seas5": "SEAS5\nRaw",
    "bc_seas5": "SEAS5\nBC",
    "Legacy_UNet32_frac": "Legacy\nUNet32",
    "PureDL_WideEOF_OceanFiLM": "Pure DL\n(6.0k)",
    "PhysFiLM_NoOcean": "PhysFiLM\nNoOcean",
    "PhysFiLM_DualTarget": "PhysFiLM\nDeep",
    "Analytical_PhysMOS": "PhysMOS\nAnalyt.",
    "Flagship_DeepPhys_Hybrid": "Flagship\nHybrid",
}


def save_fig(fig, out_dir: Path, stem: str):
    fig.savefig(out_dir / f"{stem}.png", dpi=330)
    fig.savefig(out_dir / f"{stem}.svg")
    plt.close(fig)


def plot_fig1_multimetric(rep: dict, fig_dir: Path):
    w128 = rep["windows"]["full_4fold_128m_2014_2024"]
    order = [
        "raw_seas5", "bc_seas5", "Legacy_UNet32_frac", "PureDL_WideEOF_OceanFiLM",
        "PhysFiLM_NoOcean", "PhysFiLM_DualTarget", "Analytical_PhysMOS", "Flagship_DeepPhys_Hybrid",
    ]
    x = np.arange(len(order))
    colors = [PAL[k] for k in order]
    xlabels = [LABELS[k] for k in order]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2))

    # (a) dACC_sq and ACC_abs
    ax = axes[0, 0]
    w_bar = 0.38
    dacc = [w128[k]["dACC_sq"] for k in order]
    aabs = [w128[k]["acc_abs"] for k in order]
    b1 = ax.bar(x - w_bar / 2, dacc, width=w_bar, color=colors, edgecolor="#222", linewidth=0.6, label=r"$\sqrt{P}$-Anom Spatial ACC")
    b2 = ax.bar(x + w_bar / 2, aabs, width=w_bar, color=colors, alpha=0.45, hatch="//", edgecolor="#222", linewidth=0.6, label="Abs-mm Spatial ACC")
    ax.axhline(w128["raw_seas5"]["dACC_sq"], color="#555", linestyle="--", linewidth=0.9)
    for bar, v in zip(b1, dacc):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.set_ylabel("Mean Spatial ACC")
    ax.set_title("(a) Lead-1 Spatial ACC (128-Month 4-Fold OOS, 2014–2024)")
    ax.set_ylim(0, max(max(aabs), max(dacc)) * 1.22)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # (b) Physical RMSE & MSESS vs Climatology
    ax = axes[0, 1]
    rmses = [w128[k]["rmse_mm"] for k in order]
    msess = [w128[k]["msess_mm_vs_clim"] * 100.0 for k in order]
    bars = ax.bar(x, rmses, color=colors, edgecolor="#222", linewidth=0.6)
    ax.axhline(w128["bc_seas5"]["rmse_mm"], color="#333", linestyle=":", linewidth=1.0, label="BC-SEAS5 / Clim (~44.0 mm)")
    for bar, r, ms in zip(bars, rmses, msess):
        ax.text(bar.get_x() + bar.get_width() / 2, r + 0.6, f"{r:.1f}\n({ms:+.1f}%)", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.set_ylabel("Pooled RMSE (mm/month)")
    ax.set_title("(b) Physical Precipitation RMSE & MSESS vs Climatology (%)")
    ax.set_ylim(38, max(rmses) * 1.15)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    # (c) Temporal Correlation (dTCC) & Calibrated Tercile HSS
    ax = axes[1, 0]
    dtcc = [w128[k]["dTCC_sq"] for k in order]
    hss = [w128[k]["hss3_cal"] for k in order]
    b1 = ax.bar(x - w_bar / 2, dtcc, width=w_bar, color=colors, edgecolor="#222", linewidth=0.6, label=r"Gridwise Mean TCC ($\sqrt{P}$)")
    b2 = ax.bar(x + w_bar / 2, hss, width=w_bar, color=colors, alpha=0.5, hatch="..", edgecolor="#222", linewidth=0.6, label="Calibrated Tercile HSS")
    for bar, v in zip(b1, dtcc):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.set_ylabel("Skill Score")
    ax.set_title("(c) Temporal Correlation (TCC) & 3-Category Tercile HSS")
    ax.set_ylim(0, max(dtcc) * 1.25)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # (d) 5-Replicate Disjoint-Seed Reproducibility vs Skill Gain
    ax = axes[1, 1]
    r5 = rep["reproducibility_5rep"]
    reps = np.arange(1, 6)
    seas_acc = w128["raw_seas5"]["dACC_sq"]
    ax.axhline(seas_acc, color=PAL["raw_seas5"], linestyle="--", linewidth=1.4, label=f"Raw SEAS5 Lead-1 ({seas_acc:.4f})")
    ax.plot(reps, r5["deep_f5_dACC_values"], "o-", color=PAL["PhysFiLM_DualTarget"], linewidth=2.0, markersize=7,
            label=f"PhysFiLM Deep (mean={r5['deep_f5_mean']:.4f}, spread={r5['deep_f5_spread']:.4f})")
    ax.plot(reps, r5["hybrid_f7_dACC_values"], "s-", color=PAL["Flagship_DeepPhys_Hybrid"], linewidth=2.2, markersize=7,
            label=f"Flagship Hybrid (mean={r5['hybrid_f7_mean']:.4f}, spread={r5['hybrid_f7_spread']:.4f})")
    ax.fill_between(reps, min(r5["hybrid_f7_dACC_values"]), max(r5["hybrid_f7_dACC_values"]), color=PAL["Flagship_DeepPhys_Hybrid"], alpha=0.15)
    ax.set_xticks(reps)
    ax.set_xticklabels([f"Seed Set {i}" for i in reps], fontsize=8.5)
    ax.set_ylabel(r"128-Month OOS $\sqrt{P}$-Anom Spatial ACC")
    ax.set_title(f"(d) 5-Replicate Disjoint-Seed Reproducibility (Gain/Spread = {r5['signal_to_spread_ratio']:.1f}×)")
    ax.set_ylim(0.03, max(r5["hybrid_f7_dACC_values"]) + 0.025)
    ax.legend(frameon=False, fontsize=8.2, loc="lower right")

    fig.suptitle("Lead-1 Monthly Precipitation Prediction over China: Multi-Metric Confirmatory Benchmark (2014–2024)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig1_lead1_multimetric_comparison")


def plot_fig2_seasonal_enso_annual(rep: dict, fig_dir: Path):
    w128 = rep["windows"]["full_4fold_128m_2014_2024"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # (a) Seasonal breakdown
    ax = axes[0]
    s_keys = ["MJJAS", "JJA", "NDJFM", "DJF", "MAM", "SON"]
    m_keys = ["raw_seas5", "PhysFiLM_DualTarget", "Analytical_PhysMOS", "Flagship_DeepPhys_Hybrid"]
    x = np.arange(len(s_keys))
    bw = 0.20
    for i, mk in enumerate(m_keys):
        vals = [w128[mk]["seasonal_dACC"][sk] for sk in s_keys]
        ax.bar(x + (i - 1.5) * bw, vals, width=bw, color=PAL[mk], edgecolor="#222", linewidth=0.5, label=LABELS[mk].replace("\n", " "))
    ax.axhline(0, color="#333", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(s_keys, fontsize=9)
    ax.set_ylabel(r"$\sqrt{P}$-Anom Spatial ACC")
    ax.set_title("(a) Seasonal Lead-1 Skill (128m OOS)")
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")

    # (b) Out-of-sample ENSO phase stratification
    ax = axes[1]
    enso = rep["enso_128m"]
    p_keys = ["El_Nino", "La_Nina", "Neutral"]
    p_lbls = [f"{p.replace('_', ' ')}\n(n={enso[p]['n_months']}m)" for p in p_keys]
    x = np.arange(len(p_keys))
    for i, mk in enumerate(m_keys):
        vals = [enso[pk][mk]["dACC"] for pk in p_keys]
        ax.bar(x + (i - 1.5) * bw, vals, width=bw, color=PAL[mk], edgecolor="#222", linewidth=0.5, label=LABELS[mk].replace("\n", " "))
    ax.axhline(0, color="#333", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(p_lbls, fontsize=9)
    ax.set_ylabel(r"$\sqrt{P}$-Anom Spatial ACC")
    ax.set_title("(b) Out-of-Sample ENSO Stratification")

    # (c) Annual time series 2014-2024 (11 years!)
    ax = axes[2]
    ann = rep["annual_acc_z"]
    yrs = [int(y) for y in sorted(ann.keys())]
    ax.plot(yrs, [ann[str(y)]["raw_seas5"] for y in yrs], "o--", color=PAL["raw_seas5"], linewidth=1.6, label="SEAS5 (Raw)")
    ax.plot(yrs, [ann[str(y)]["Legacy_UNet32_frac"] for y in yrs], "x:", color=PAL["Legacy_UNet32_frac"], linewidth=1.3, label="Legacy UNet32")
    ax.plot(yrs, [ann[str(y)]["PhysFiLM_DualTarget"] for y in yrs], "^-", color=PAL["PhysFiLM_DualTarget"], linewidth=1.8, label="PhysFiLM Deep (6.8k)")
    ax.plot(yrs, [ann[str(y)]["Flagship_DeepPhys_Hybrid"] for y in yrs], "s-", color=PAL["Flagship_DeepPhys_Hybrid"], linewidth=2.2, label="Flagship Hybrid")
    ax.axvspan(2022.5, 2024.5, color="#F0E442", alpha=0.18, label="Blind Test (2023–24)")
    ax.axhline(0, color="#333", linewidth=0.7)
    ax.set_xticks(yrs)
    ax.set_xticklabels([str(y)[2:] for y in yrs], fontsize=8.5)
    ax.set_xlabel("Year (20xx)")
    ax.set_ylabel(r"Annual Mean $\sqrt{P}$-Anom ACC")
    ax.set_title("(c) Annual OOS Stability (2014–2024)")
    ax.set_ylim(-0.06, 0.245)
    ax.legend(frameon=False, fontsize=7.6, loc="upper left", ncol=1)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig2_seasonal_enso_annual")


def plot_fig3_spatial_and_regions(rep: dict, npz_path: Path, fig_dir: Path):
    data = np.load(npz_path)
    vm = data["valid_mask"]
    lats = data["china_lats"]
    lons = data["china_lons"]
    obs_z = data["obs_z"]
    w = compute_area_weights(lats, vm)

    tcc_seas, m_seas, _ = gridwise_tcc(data["z_raw_seas5"], obs_z, w)
    tcc_hyb, m_hyb, _ = gridwise_tcc(data["z_Flagship_DeepPhys_Hybrid"], obs_z, w)
    tcc_diff = tcc_hyb - tcc_seas

    def to_grid(v):
        g = np.full((120, 140), np.nan, dtype=np.float32)
        g[vm] = v
        return g

    # Trim to China bounding box: lat 18N..54N, lon 73E..136E
    lat_ok = (lats >= 17.5) & (lats <= 54.5)
    lon_ok = (lons >= 72.5) & (lons <= 136.5)
    extent = [float(lons[lon_ok].min()), float(lons[lon_ok].max()), float(lats[lat_ok].min()), float(lats[lat_ok].max())]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    im0 = axes[0, 0].imshow(to_grid(tcc_seas)[np.ix_(lat_ok, lon_ok)], extent=extent, cmap="RdBu_r", vmin=-0.35, vmax=0.35, aspect="auto")
    axes[0, 0].set_title(f"(a) Raw SEAS5 Lead-1 TCC (mean = {m_seas:.3f})")
    axes[0, 0].set_xlabel("Longitude (°E)")
    axes[0, 0].set_ylabel("Latitude (°N)")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.042, pad=0.03, label="Gridwise TCC")

    im1 = axes[0, 1].imshow(to_grid(tcc_hyb)[np.ix_(lat_ok, lon_ok)], extent=extent, cmap="RdBu_r", vmin=-0.35, vmax=0.35, aspect="auto")
    axes[0, 1].set_title(f"(b) Flagship Hybrid Lead-1 TCC (mean = {m_hyb:.3f})")
    axes[0, 1].set_xlabel("Longitude (°E)")
    axes[0, 1].set_ylabel("Latitude (°N)")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.042, pad=0.03, label="Gridwise TCC")

    pos_pct = float(np.sum(w * (tcc_diff > 0)) * 100.0)
    im2 = axes[1, 0].imshow(to_grid(tcc_diff)[np.ix_(lat_ok, lon_ok)], extent=extent, cmap="PuOr_r", vmin=-0.25, vmax=0.25, aspect="auto")
    axes[1, 0].set_title(f"(c) TCC Gain: Flagship − SEAS5 ({pos_pct:.1f}% China area improved)")
    axes[1, 0].set_xlabel("Longitude (°E)")
    axes[1, 0].set_ylabel("Latitude (°N)")
    plt.colorbar(im2, ax=axes[1, 0], fraction=0.042, pad=0.03, label=r"$\Delta$TCC")

    # (d) Regional dACC comparison
    ax = axes[1, 1]
    regs = rep["regions_128m"]
    r_keys = ["East_Monsoon", "North_China", "Yangtze_Huai", "South_China", "Southwest", "Northwest"]
    r_lbls = ["East\nMonsoon", "North\nChina", "Yangtze-\nHuaihe", "South\nChina", "Southwest", "Northwest"]
    m_keys = ["raw_seas5", "Legacy_UNet32_frac", "PhysFiLM_DualTarget", "Flagship_DeepPhys_Hybrid"]
    x = np.arange(len(r_keys))
    bw = 0.20
    for i, mk in enumerate(m_keys):
        vals = [regs[rk][mk]["dACC"] for rk in r_keys]
        ax.bar(x + (i - 1.5) * bw, vals, width=bw, color=PAL[mk], edgecolor="#222", linewidth=0.5, label=LABELS[mk].replace("\n", " "))
    ax.axhline(0, color="#333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(r_lbls, fontsize=8.8)
    ax.set_ylabel(r"Regional $\sqrt{P}$-Anom Spatial ACC")
    ax.set_title("(d) Regional Lead-1 ACC Breakdown (128m OOS)")
    ax.set_ylim(-0.045, 0.148)
    ax.legend(frameon=False, fontsize=8.0, loc="upper left", ncol=2)

    fig.suptitle("Spatial & Regional Lead-1 Skill Structure across China (128-Month 4-Fold OOS, 2014–2024)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig3_spatial_tcc_and_regions")


def main():
    paths = SubprojectPaths(__file__).ensure_dirs()
    exp_dir = paths.get_exp_dir("final_confirmatory_4fold")
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rep = json.loads((exp_dir / "confirmatory_4fold_report.json").read_text(encoding="utf-8"))
    plot_fig1_multimetric(rep, fig_dir)
    plot_fig2_seasonal_enso_annual(rep, fig_dir)
    plot_fig3_spatial_and_regions(rep, exp_dir / "confirmatory_4fold_predictions.npz", fig_dir)
    print(f"Generated publication figures in {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
