"""Evaluate Multi-Lead HydroDiff v2.0/v2.1 with Strict Per-Fold Transforms.

Fixes the fixed-1994..2013 reference-transform bug caught in Phase-2 audit:
  - Every fold (F1..F4) is evaluated STRICTLY using its own `train_mask`-fitted
    `obs_tf` and `seas5_tf` so that `clim_zero` has exact `dACC_sq == 0.0000`.
  - Adds the honest homoscedastic probabilistic baseline `naive_gauss`
    (`phys_ridge + N(0, sigma_tr^2)`, M=40) to separate true conditional
    diffusion skill from the theoretical Gaussian CRPS/MAE reduction.
  - Reports both full 4-fold OOS (128m: 2014-01..2024-09) and Blind Fold 4
    (21m: 2023-01..2024-09), paired Wilcoxon + year-block bootstrap tests,
    and publication-quality comparison figures under <exp_dir>/figures/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from HydroDiff.data.dataset import get_4fold_splits
from HydroDiff.data.metrics import (
    PrecipitationTransforms,
    compute_area_weights,
    compute_crps_ensemble,
    compute_ssr,
    equal_amplitude_csi,
    gridwise_tcc,
    paired_significance,
    tercile_hss,
    weighted_spatial_acc_series,
)
from HydroDiff.data.prepare_lr_data import get_multilead_cache_path
from HydroDiff.project_paths import experiment_dir


PALETTE = {
    "raw_seas5": "#7F8C8D",
    "bc_seas5": "#4A6572",
    "naive_gauss": "#9B9B9B",
    "phys_mos": "#7A9E9F",
    "phys_ridge_eof": "#6C7FD8",
    "phys_ridge": "#4E5BB5",
    "phys_film": "#2E8B8A",
    "phys_blend": "#8E6BBF",
    "hydrodiff_v2": "#C8467E",
    "hydrodiff_blend": "#A32A5E",
}

DISPLAY_NAMES = {
    "clim_zero": "Climatology",
    "raw_seas5": "Raw SEAS5",
    "bc_seas5": "BC-SEAS5",
    "qm_seas5": "QM-SEAS5",
    "phys_mos": "PhysLocalMOS",
    "phys_ridge_eof": "PhysRidge (EOF)",
    "phys_ridge": "PhysRidgePrior",
    "phys_film": "PhysFiLMNet",
    "phys_blend": "PhysBlend",
    "naive_gauss": "NaiveGauss (1σ)",
    "hydrodiff_v2": "HydroDiff-v2.1",
    "hydrodiff_blend": "HydroDiff-Blend",
}


def _load_fold_transforms(lead: int) -> Tuple[List[PrecipitationTransforms], List[PrecipitationTransforms], List[float]]:
    """Build exact per-fold (F1..F4) obs_tf, seas5_tf, and train obs_sq std strictly on train_mask."""
    c_path = get_multilead_cache_path(lead)
    with np.load(c_path) as d:
        hr_mm = np.asarray(d["hr_mm"], dtype=np.float32)
        lr_tp = np.asarray(d["lr_local"][:, 0], dtype=np.float32)
        land_mask = np.asarray(d["valid_mask"], dtype=bool)
        months_all = np.asarray(d["months"], dtype=np.int32)
        dates_all = pd.to_datetime(d["dates"])
    folds = get_4fold_splits(dates_all)
    obs_v = np.maximum(hr_mm[:, land_mask].astype(np.float64), 0.0)
    s5_v = np.maximum(lr_tp[:, land_mask].astype(np.float64), 0.0)

    obs_tfs, s5_tfs, tr_stds = [], [], []
    for f in folds:
        tr_m = f["train_mask"]
        otf = PrecipitationTransforms(obs_v, months_all, land_mask, tr_m)
        stf = PrecipitationTransforms(s5_v, months_all, land_mask, tr_m)
        y_tr_sq = otf.to_sqrt_std(obs_v[tr_m], months_all[tr_m])
        obs_tfs.append(otf)
        s5_tfs.append(stf)
        tr_stds.append(float(np.std(y_tr_sq)))
    return obs_tfs, s5_tfs, tr_stds


def _eval_array_perfold(
    p_mm: np.ndarray,
    p_sq: np.ndarray,
    o_mm: np.ndarray,
    o_sq: np.ndarray,
    seas5_mm: np.ndarray,
    months: np.ndarray,
    fold_id: np.ndarray,
    obs_tfs: List[PrecipitationTransforms],
    w: np.ndarray,
    ens_sq: np.ndarray | None = None,
    use_qm_tercile_mm: np.ndarray | None = None,
) -> Dict:
    """Compute exact area-weighted metrics using per-fold transforms."""
    p_mm = np.maximum(np.asarray(p_mm, dtype=np.float64), 0.0)
    o_mm = np.maximum(np.asarray(o_mm, dtype=np.float64), 0.0)
    seas5_mm = np.maximum(np.asarray(seas5_mm, dtype=np.float64), 0.0)
    p_sq = np.asarray(p_sq, dtype=np.float64)
    o_sq = np.asarray(o_sq, dtype=np.float64)

    # Physical mm errors
    mse_pred_mm = float(np.mean(np.sum(w[None, :] * (p_mm - o_mm) ** 2, axis=1)))
    rmse_mm = float(np.sqrt(mse_pred_mm))
    mae_mm = float(np.mean(np.sum(w[None, :] * np.abs(p_mm - o_mm), axis=1)))

    # Per-fold clim_mm for MSESS_mm_vs_clim
    clim_mm = np.empty_like(o_mm)
    for fi in range(1, 5):
        sel = fold_id == fi
        if np.any(sel):
            clim_mm[sel] = obs_tfs[fi - 1].clim_mm[months[sel] - 1]
    mse_clim_mm = float(np.mean(np.sum(w[None, :] * (clim_mm - o_mm) ** 2, axis=1)))
    mse_seas_mm = float(np.mean(np.sum(w[None, :] * (seas5_mm - o_mm) ** 2, axis=1)))
    msess_mm_vs_clim = float(1.0 - mse_pred_mm / max(mse_clim_mm, 1e-12))
    msess_mm_vs_seas5 = float(1.0 - mse_pred_mm / max(mse_seas_mm, 1e-12))

    # Standardized sqrt_std metrics (exact per-fold zero-anomaly reference!)
    acc_sq_s = weighted_spatial_acc_series(p_sq, o_sq, w)
    dacc_sq = float(np.mean(acc_sq_s))
    _, dtcc_sq, sig_sq = gridwise_tcc(p_sq, o_sq, w)
    mse_sq_pred = float(np.mean(np.sum(w[None, :] * (p_sq - o_sq) ** 2, axis=1)))
    mse_sq_clim = float(np.mean(np.sum(w[None, :] * (o_sq ** 2), axis=1)))
    dmsess_sq = float(1.0 - mse_sq_pred / max(mse_sq_clim, 1e-12))
    rmse_sq = float(np.sqrt(mse_sq_pred))

    # Amplitude & equal-amp extreme wet CSI
    amp_ratio, csi_eq = equal_amplitude_csi(p_sq, o_sq, w, pct=90.0)

    # Per-fold tercile HSS
    hss_vals, hss_ws = [], []
    p_hss_mm = np.maximum(use_qm_tercile_mm, 0.0) if use_qm_tercile_mm is not None else p_mm
    for fi in range(1, 5):
        sel = fold_id == fi
        if np.any(sel):
            otf = obs_tfs[fi - 1]
            h = tercile_hss(p_hss_mm[sel], o_mm[sel], otf.q33_mm, otf.q67_mm, months[sel], w)
            hss_vals.append(h)
            hss_ws.append(int(sel.sum()))
    hss3_cal = float(np.average(hss_vals, weights=hss_ws)) if hss_vals else 0.0

    # Probabilistic metrics
    if ens_sq is not None:
        crps_sq = compute_crps_ensemble(ens_sq, o_sq, w=w, fair=True)
        ssr_sq = compute_ssr(ens_sq, o_sq, w=w)
    else:
        crps_sq = float(np.mean(np.sum(w[None, :] * np.abs(p_sq - o_sq), axis=1)))
        ssr_sq = 0.0

    return {
        "dACC_sq": dacc_sq,
        "dTCC_sq": float(dtcc_sq),
        "sig_sqrt_pct": float(sig_sq),
        "dMSESS_sq": dmsess_sq,
        "rmse_sq": rmse_sq,
        "rmse_mm": rmse_mm,
        "mae_mm": mae_mm,
        "msess_mm_vs_clim": msess_mm_vs_clim,
        "msess_mm_vs_seas5": msess_mm_vs_seas5,
        "hss3_cal": hss3_cal,
        "amp_ratio_sq": amp_ratio,
        "csi_eq_amp": csi_eq,
        "crps_sq": crps_sq,
        "ssr_sq": ssr_sq,
        "_acc_sqrt_series": acc_sq_s,
    }


def _strip_private(d: Dict) -> Dict:
    return {k: float(v) for k, v in d.items() if not k.startswith("_") and isinstance(v, (int, float, np.floating, np.integer))}


def evaluate_lead_npz(npz_path: Path, lead: int) -> Dict:
    d = np.load(npz_path, allow_pickle=False)
    obs_mm = d["obs_mm"]
    obs_sq = d["obs_sq"]            # Already exact per-fold train-fitted sqrt_std!
    seas5_mm = d["seas5_mm"]
    seas5_bc_mm = d["seas5_bc_mm"]
    seas5_qm_mm = d["seas5_qm_mm"]
    seas5_sq = d["seas5_sq"]        # Already exact per-fold SEAS5 own-clim sqrt_std!
    clim_mm = d["clim_mm"]
    months = d["months"]
    years = d["years"]
    fold_id = d["fold_id"]
    land_mask = d["land_mask"]
    lats = d["lats"]
    lons = d["lons"]
    w = compute_area_weights(lats, land_mask)

    obs_tfs, s5_tfs, tr_stds = _load_fold_transforms(lead)

    # Compute exact per-fold bc_seas5_sq (in obs_tf sqrt_std space) & qm_seas5_sq
    bc_sq = np.empty_like(obs_sq, dtype=np.float64)
    qm_sq = np.empty_like(obs_sq, dtype=np.float64)
    for fi in range(1, 5):
        sel = fold_id == fi
        if np.any(sel):
            bc_sq[sel] = obs_tfs[fi - 1].to_sqrt_std(seas5_bc_mm[sel], months[sel])
            qm_sq[sel] = obs_tfs[fi - 1].to_sqrt_std(seas5_qm_mm[sel], months[sel])

    # Honest homoscedastic baseline: phys_ridge + N(0, sigma_tr^2), M=40
    m_size = int(d["ens_sq__hydrodiff_v2"].shape[0]) if "ens_sq__hydrodiff_v2" in d else 40
    rng = np.random.default_rng(2026 + lead * 101)
    naive_ens_sq = np.empty((m_size, len(months), obs_sq.shape[1]), dtype=np.float32)
    base_sq = d["pred_sq__phys_ridge"]
    for fi in range(1, 5):
        sel = fold_id == fi
        if np.any(sel):
            sigma = tr_stds[fi - 1]
            naive_ens_sq[:, sel, :] = (
                base_sq[sel][None, :, :]
                + rng.normal(0.0, sigma, size=(m_size, int(sel.sum()), obs_sq.shape[1])).astype(np.float32)
            )

    model_keys = [
        "phys_mos",
        "phys_ridge_eof",
        "phys_ridge",
        "phys_film",
        "phys_blend",
        "hydrodiff_v2",
        "hydrodiff_blend",
    ]
    model_keys = [k for k in model_keys if f"pred_mm__{k}" in d]

    def _eval_subset(sel: np.ndarray, label: str) -> Dict:
        m_sub = months[sel]
        f_sub = fold_id[sel]
        o_mm_sub, o_sq_sub = obs_mm[sel], obs_sq[sel]
        s5_mm_sub = seas5_mm[sel]

        clim_ev = _eval_array_perfold(
            clim_mm[sel], np.zeros_like(o_sq_sub), o_mm_sub, o_sq_sub, s5_mm_sub, m_sub, f_sub, obs_tfs, w
        )
        raw_ev = _eval_array_perfold(
            s5_mm_sub, seas5_sq[sel], o_mm_sub, o_sq_sub, s5_mm_sub, m_sub, f_sub, obs_tfs, w,
            use_qm_tercile_mm=seas5_qm_mm[sel],
        )
        bc_ev = _eval_array_perfold(
            seas5_bc_mm[sel], bc_sq[sel], o_mm_sub, o_sq_sub, s5_mm_sub, m_sub, f_sub, obs_tfs, w
        )
        qm_ev = _eval_array_perfold(
            seas5_qm_mm[sel], qm_sq[sel], o_mm_sub, o_sq_sub, s5_mm_sub, m_sub, f_sub, obs_tfs, w
        )
        naive_ev = _eval_array_perfold(
            d["pred_mm__phys_ridge"][sel], base_sq[sel], o_mm_sub, o_sq_sub, s5_mm_sub, m_sub, f_sub, obs_tfs, w,
            ens_sq=naive_ens_sq[:, sel, :],
        )

        # Sanity assert: exact zero-anomaly climatology must have dACC_sq == 0.0
        assert abs(clim_ev["dACC_sq"]) < 1e-10, f"clim_zero dACC leak: {clim_ev['dACC_sq']}"

        out = {
            "label": label,
            "n_months": int(sel.sum()),
            "metrics": {
                "clim_zero": _strip_private(clim_ev),
                "raw_seas5": _strip_private(raw_ev),
                "bc_seas5": _strip_private(bc_ev),
                "qm_seas5": _strip_private(qm_ev),
                "naive_gauss": _strip_private(naive_ev),
            },
            "significance": {},
            "_acc_series": {
                "raw_seas5": raw_ev["_acc_sqrt_series"],
                "bc_seas5": bc_ev["_acc_sqrt_series"],
            },
        }
        for k in model_keys:
            p_mm = d[f"pred_mm__{k}"][sel]
            p_sq = d[f"pred_sq__{k}"][sel]
            ens = d[f"ens_sq__{k}"][:, sel, :] if f"ens_sq__{k}" in d else None
            ev = _eval_array_perfold(p_mm, p_sq, o_mm_sub, o_sq_sub, s5_mm_sub, m_sub, f_sub, obs_tfs, w, ens_sq=ens)
            out["metrics"][k] = _strip_private(ev)
            out["_acc_series"][k] = ev["_acc_sqrt_series"]

        yrs_sel = years[sel]
        for k in ["phys_mos", "phys_ridge", "phys_film", "phys_blend", "hydrodiff_v2", "hydrodiff_blend"]:
            if k not in out["_acc_series"]:
                continue
            out["significance"][k] = {
                "vs_raw_seas5": paired_significance(out["_acc_series"][k], out["_acc_series"]["raw_seas5"], yrs_sel),
                "vs_bc_seas5": paired_significance(out["_acc_series"][k], out["_acc_series"]["bc_seas5"], yrs_sel),
            }
        return out

    all_sel = np.ones(len(months), dtype=bool)
    f4_sel = fold_id == 4
    res_all = _eval_subset(all_sel, "4fold_OOS")
    res_f4 = _eval_subset(f4_sel, "Blind_F4")

    # Per-fold breakdown for transparency
    per_fold = {}
    for fi in range(1, 5):
        sel = fold_id == fi
        pf = _eval_subset(sel, f"F{fi}")
        per_fold[f"F{fi}"] = {
            k: {
                "dACC_sq": pf["metrics"][k]["dACC_sq"],
                "rmse_mm": pf["metrics"][k]["rmse_mm"],
                "crps_sq": pf["metrics"][k]["crps_sq"],
                "ssr_sq": pf["metrics"][k]["ssr_sq"],
            }
            for k in ["raw_seas5", "bc_seas5", "phys_ridge", "naive_gauss", "hydrodiff_v2"]
            if k in pf["metrics"]
        }

    # Exact per-fold sqrt_std TCC maps for plotting
    tcc_maps = {"raw_seas5": gridwise_tcc(seas5_sq, obs_sq, w)[0]}
    for k in ["phys_ridge", "hydrodiff_v2"]:
        if f"pred_sq__{k}" in d:
            tcc_maps[k] = gridwise_tcc(d[f"pred_sq__{k}"], obs_sq, w)[0]

    res_all.pop("_acc_series", None)
    res_f4.pop("_acc_series", None)

    return {
        "lead": lead,
        "all_4fold": res_all,
        "blind_f4": res_f4,
        "per_fold": per_fold,
        "_tcc_maps": tcc_maps,
        "_land_mask": land_mask,
        "_lats": lats,
        "_lons": lons,
    }


def make_lead_skill_curves(lead_reports: List[Dict], fig_path: Path) -> None:
    leads = [r["lead"] for r in lead_reports]
    models_plot = ["raw_seas5", "bc_seas5", "phys_ridge", "naive_gauss", "hydrodiff_v2"]
    panels = [
        ("dACC_sq", "Spatial dACC (sqrt_std, per-fold)", True),
        ("dMSESS_sq", "dMSESS vs Climatology (per-fold)", True),
        ("rmse_mm", "RMSE (mm month⁻¹)", False),
        ("crps_sq", "Fair CRPS (sqrt_std, per-fold)", False),
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.linewidth": 0.8})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), dpi=300)
    for ax, (metric, ylabel, higher_better) in zip(axes.flat, panels):
        for m in models_plot:
            if m not in lead_reports[0]["all_4fold"]["metrics"]:
                continue
            vals = [r["all_4fold"]["metrics"][m][metric] for r in lead_reports]
            lw = 2.4 if m == "hydrodiff_v2" else (1.8 if m == "phys_ridge" else 1.4)
            ls = "--" if m in ("raw_seas5", "bc_seas5") else (":" if m == "naive_gauss" else "-")
            mk = "o" if m == "hydrodiff_v2" else "s"
            ax.plot(
                leads, vals, label=DISPLAY_NAMES[m],
                color=PALETTE.get(m, "#333333"), linewidth=lw, linestyle=ls, marker=mk, markersize=5.5,
            )
        ax.set_xticks(leads)
        ax.set_xticklabels([f"Lead-{l}" for l in leads])
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        tag = "higher is better" if higher_better else "lower is better"
        ax.text(0.02, 0.96, tag, transform=ax.transAxes, va="top", fontsize=7.5, color="#555555", style="italic")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_blind_f4_bars(lead_reports: List[Dict], fig_path: Path) -> None:
    leads = [r["lead"] for r in lead_reports]
    models_plot = ["raw_seas5", "bc_seas5", "phys_ridge", "phys_film", "hydrodiff_v2"]
    x = np.arange(len(leads))
    width = 0.16

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=300)
    for ax, metric, ylabel in [
        (axes[0], "dACC_sq", "Blind F4 Spatial dACC (per-fold)"),
        (axes[1], "rmse_mm", "Blind F4 RMSE (mm month⁻¹)"),
    ]:
        for i, m in enumerate(models_plot):
            vals = [r["blind_f4"]["metrics"][m][metric] for r in lead_reports]
            offset = (i - (len(models_plot) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width * 0.92, label=DISPLAY_NAMES[m], color=PALETTE[m], edgecolor="none")
        ax.set_xticks(x)
        ax.set_xticklabels([f"Lead-{l}" for l in leads])
        ax.set_ylabel(ylabel)
        ax.axhline(0.0, color="#333333", linewidth=0.7)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_spatial_tcc_maps(rep: Dict, fig_path: Path) -> None:
    tcc = rep["_tcc_maps"]
    mask = rep["_land_mask"]
    lats = rep["_lats"]
    lons = rep["_lons"]
    extent = [float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max())]

    panels = [
        ("Raw SEAS5", tcc["raw_seas5"]),
        ("PhysRidgePrior", tcc["phys_ridge"]),
        ("HydroDiff-v2.1", tcc["hydrodiff_v2"]),
        ("HydroDiff-v2.1 − Raw SEAS5", tcc["hydrodiff_v2"] - tcc["raw_seas5"]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.2), dpi=300)
    for ax, (title, flat) in zip(axes, panels):
        grid = np.full(mask.shape, np.nan, dtype=np.float32)
        grid[mask] = flat
        vmax = 0.50 if "−" not in title else 0.35
        im = ax.imshow(grid, origin="lower" if lats[0] < lats[-1] else "upper", extent=extent,
                       cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=9.5, pad=4)
        ax.set_xticks([80, 100, 120])
        ax.set_yticks([20, 35, 50])
        ax.tick_params(labelsize=8)
        cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
        cbar.ax.tick_params(labelsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def print_table(rep: Dict, split_key: str) -> None:
    sub = rep[split_key]
    lead = rep["lead"]
    print(f"\n--- Lead-{lead} | {sub['label']} ({sub['n_months']}m, STRICT PER-FOLD) ---")
    header = (
        f"{'Model':17s} | {'dACC':>7s} | {'dTCC':>7s} | {'dMSESS':>7s} | "
        f"{'RMSE':>6s} | {'MAE':>6s} | {'HSS3':>6s} | {'amp':>5s} | {'CSI':>5s} | {'CRPS':>6s} | {'SSR':>5s}"
    )
    print(header)
    print("-" * len(header))
    for k, m in sub["metrics"].items():
        print(
            f"{DISPLAY_NAMES.get(k, k):17s} | {m['dACC_sq']:+7.4f} | {m['dTCC_sq']:+7.4f} | "
            f"{m['dMSESS_sq']:+7.4f} | {m['rmse_mm']:6.2f} | {m['mae_mm']:6.2f} | "
            f"{m['hss3_cal']:+6.4f} | {m['amp_ratio_sq']:5.3f} | {m['csi_eq_amp']:5.3f} | "
            f"{m['crps_sq']:6.4f} | {m['ssr_sq']:5.2f}"
        )
    if "hydrodiff_v2" in sub["significance"]:
        sig_r = sub["significance"]["hydrodiff_v2"]["vs_raw_seas5"]
        sig_b = sub["significance"]["hydrodiff_v2"]["vs_bc_seas5"]
        print(
            f"  Sig HydroDiff-v2.1 vs Raw SEAS5: ΔdACC={sig_r['mean_diff']:+.4f} "
            f"(p={sig_r['wilcoxon_p']:.4g}, win={sig_r['win_rate_pct']:.1f}%, CI=[{sig_r['boot_ci_lo']:+.4f}, {sig_r['boot_ci_hi']:+.4f}])"
        )
        print(
            f"  Sig HydroDiff-v2.1 vs BC-SEAS5 : ΔdACC={sig_b['mean_diff']:+.4f} "
            f"(p={sig_b['wilcoxon_p']:.4g}, win={sig_b['win_rate_pct']:.1f}%, CI=[{sig_b['boot_ci_lo']:+.4f}, {sig_b['boot_ci_hi']:+.4f}])"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate multi-lead HydroDiff v2.x predictions (strict per-fold).")
    parser.add_argument("--exp-name", type=str, default="multilead_v21")
    parser.add_argument("--leads", type=int, nargs="+", default=[0, 1, 2, 3])
    args = parser.parse_args()

    out_dir = experiment_dir(args.exp_name)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    lead_reports = []
    json_reports = []
    for lead in args.leads:
        npz_path = out_dir / f"lead{lead}_oos_preds.npz"
        if not npz_path.exists():
            print(f"[skip] Missing {npz_path}")
            continue
        rep = evaluate_lead_npz(npz_path, lead)
        print_table(rep, "all_4fold")
        print_table(rep, "blind_f4")
        lead_reports.append(rep)
        json_reports.append({k: v for k, v in rep.items() if not k.startswith("_")})

    if not lead_reports:
        raise RuntimeError("No lead npz files found to evaluate.")

    report_path = out_dir / "multilead_eval_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"exp_name": args.exp_name, "transform_mode": "strict_per_fold", "leads": json_reports}, f, indent=2)
    print(f"\nSaved STRICT PER-FOLD evaluation JSON: {report_path}")

    if len(lead_reports) >= 2:
        make_lead_skill_curves(lead_reports, fig_dir / "lead_skill_curves.png")
        make_blind_f4_bars(lead_reports, fig_dir / "blind_f4_comparison.png")
        print(f"Saved lead curves & blind F4 bars under {fig_dir}")

    l1_reps = [r for r in lead_reports if r["lead"] == 1]
    if l1_reps:
        make_spatial_tcc_maps(l1_reps[0], fig_dir / "spatial_tcc_maps_l1.png")
        print(f"Saved Lead-1 spatial TCC maps under {fig_dir}")


if __name__ == "__main__":
    main()
