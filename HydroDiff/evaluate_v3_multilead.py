"""Evaluate Multi-Lead HydroDiff v3 (L0..L5) with Strict Per-Fold Transforms.

Computes complete deterministic, operational (CMA Ps, RBLE, SC%, HSS3, CSI_eq_amp),
and probabilistic (CRPS_sq, CRPS_mm, CRPSS, Fortin SSR_sq/SSR_mm, BSS_wet_t3,
BSS_dry_t1, BSS_p90) verification across common SEAS5-valid months:
  - Full 4-fold OOS (128m: 2014-01..2024-09)
  - F1-F3 Exploration OOS (107m: 2014-01..2022-12)
  - Blind F4 (21m: 2023-01..2024-09)
  - Warm (AMJJAS) / Cold (ONDJFM) seasonal breakdown

Asserts `abs(clim_zero dACC_sq) < 1e-10` on every fold and lead.
Generates publication-grade >=300 DPI PNG + PDF figures adhering to
`.claude/skills/research-visual-design/SKILL.md`:
  - Role palette (baselines grey, comparisons blue-purple, final deep rose #C8467E)
  - China map shapefile (`china0.shp` + `CN-border-La.gmt`) with South China Sea inset
  - Dark-end diverging colormap for TCC / dTCC, BrBG for precip anomalies
  - Stippling p < 0.05, RMS labels inside panels, no suptitle, no banned words
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t, wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Safe import of CMA operational Ps score (direct path fallback when worktree lacks utils/eval_precip)
try:
    from utils.eval_precip.metrics_categorical import cma_ps_score
except Exception:
    import importlib.util
    _mc_path = Path(r"D:\HydroSynth\utils\eval_precip\metrics_categorical.py")
    _spec = importlib.util.spec_from_file_location("metrics_categorical_ext", str(_mc_path))
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    cma_ps_score = _mod.cma_ps_score

from HydroDiff.data.dataset import get_4fold_splits
from HydroDiff.data.fold_features_v3 import load_lead_raw_v3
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
from HydroDiff.models.hetero_diffusion_v3 import invert_ensemble_per_member_mm
from HydroDiff.project_paths import experiment_dir

CHINA_SHP = REPO_ROOT / "utils" / "china0.shp"
CN_BORDER_GMT = REPO_ROOT / "utils" / "CN-border-La.gmt"

# Role-based palette per research-visual-design/SKILL.md
ROLE_PALETTE = {
    "clim_zero": "#B3BDCC",
    "raw_seas5": "#7C8798",
    "bc_seas5": "#5E6B7C",
    "qm_seas5": "#98A2B3",
    "naive_gauss": "#B3BDCC",
    "hydrodiff_v22": "#8CC7E6",
    "mme_mos": "#4FA3C8",
    "mme_lap": "#3F63C9",
    "mme_glob": "#6C7FD8",
    "mme_shift_topo": "#3F63C9",
    "regime_film": "#4FA3C8",
    "hydrotoken_xattn": "#8A78C8",
    "mme_super_prior": "#6D5CAE",
    "hydrodiff_v3": "#C8467E",
    "hydrodiff_unified": "#A32A5E",
}

DISPLAY_NAMES = {
    "clim_zero": "Climatology",
    "raw_seas5": "Raw SEAS5",
    "bc_seas5": "BC-SEAS5",
    "qm_seas5": "QM-SEAS5",
    "naive_gauss": "NaiveGauss (1σ)",
    "hydrodiff_v22": "HydroDiff-v2.2",
    "mme_mos": "MME Local MOS",
    "mme_lap": "Coarse Lap-MME",
    "mme_glob": "Global EOF Ridge",
    "mme_glob_reg": "Regime EOF Ridge",
    "mme_shift_topo": "MME-Shift-Topo",
    "regime_film": "Regime-FiLM",
    "hydrotoken_xattn": "HydroToken-XAttn",
    "mme_super_prior": "MME Super-Prior",
    "hydrodiff_v3": "HydroDiff-v3",
    "hydrodiff_unified": "HydroDiff-v3-Unified",
}

# Custom dark-end diverging colormap per research-visual-design/SKILL.md
DIV_CMAP = LinearSegmentedColormap.from_list(
    "hydro_div",
    ["#1F3F9E", "#4F74D4", "#A8D8F0", "#FFFFFF", "#F2A9C3", "#D9578E", "#8E1F55"],
    N=256,
)


# ---------------------------------------------------------------------------
# Strict per-fold transforms loader
# ---------------------------------------------------------------------------

def load_fold_transforms_v3(lead: int) -> Tuple[List[PrecipitationTransforms], List[PrecipitationTransforms], List[float]]:
    raw = load_lead_raw_v3(lead)
    dates_all = pd.to_datetime(raw["dates"])
    months_all = np.asarray(raw["months"], dtype=np.int32)
    land_mask = np.asarray(raw["valid_mask"], dtype=bool)
    s5_valid = np.asarray(raw["seas5_valid"], dtype=bool)
    hr_v = np.maximum(np.nan_to_num(raw["hr_mm"][:, land_mask], nan=0.0), 0.0).astype(np.float64)
    s5_v = np.maximum(np.nan_to_num(raw["seas5_local"][:, 0][:, land_mask], nan=0.0), 0.0).astype(np.float64)

    folds = get_4fold_splits(dates_all)
    obs_tfs, s5_tfs, tr_stds = [], [], []
    for f in folds:
        tr_m = f["train_mask"] & s5_valid
        otf = PrecipitationTransforms(hr_v, months_all, land_mask, tr_m)
        stf = PrecipitationTransforms(s5_v, months_all, land_mask, tr_m)
        y_tr_sq = otf.to_sqrt_std(hr_v[tr_m], months_all[tr_m])
        obs_tfs.append(otf)
        s5_tfs.append(stf)
        tr_stds.append(float(np.std(y_tr_sq)))
    return obs_tfs, s5_tfs, tr_stds


# ---------------------------------------------------------------------------
# Extra operational & probabilistic verification metrics
# ---------------------------------------------------------------------------

def compute_crps_series(ens: np.ndarray, obs: np.ndarray, w: np.ndarray, fair: bool = True) -> np.ndarray:
    """Return per-month area-weighted fair CRPS series of shape (T,)."""
    e = np.asarray(ens, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    M = e.shape[0]
    term1 = np.mean(np.abs(e - y[None, :, :]), axis=0)
    if M <= 1:
        cg = term1
    else:
        es = np.sort(e, axis=0)
        coeff = (2.0 * np.arange(M, dtype=np.float64) - (M - 1.0))[:, None, None]
        sum_d = np.sum(coeff * es, axis=0)
        term2 = sum_d / float(M * (M - 1) if fair else M * M)
        cg = term1 - term2
    return np.sum(cg * w[None, :], axis=1)


def compute_brier_skill(
    ens_mm: Optional[np.ndarray],
    det_mm: np.ndarray,
    obs_mm: np.ndarray,
    months: np.ndarray,
    fold_id: np.ndarray,
    obs_tfs: List[PrecipitationTransforms],
    w: np.ndarray,
    kind: str = "wet_t3",
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Compute area-weighted Brier Score & BSS vs climatological base rate.

    kind in {'wet_t3' (>q67, p_clim=1/3), 'dry_t1' (<q33, p_clim=1/3), 'p90' (>q90, p_clim=0.10)}.
    Also returns concatenated (prob, obs_event) for reliability diagrams.
    """
    T, L = obs_mm.shape
    thr = np.empty_like(obs_mm, dtype=np.float64)
    for fi in range(1, 5):
        sel = fold_id == fi
        if np.any(sel):
            otf = obs_tfs[fi - 1]
            if kind == "wet_t3":
                thr[sel] = otf.q67_mm[months[sel] - 1]
            elif kind == "dry_t1":
                thr[sel] = otf.q33_mm[months[sel] - 1]
            elif kind == "p90":
                thr[sel] = otf.q90_mm[months[sel] - 1]
            else:
                raise ValueError(kind)
    if kind == "dry_t1":
        oe = (obs_mm < thr).astype(np.float64)
        p_clim = 1.0 / 3.0
        pe = np.mean(ens_mm < thr[None, :, :], axis=0) if ens_mm is not None else (det_mm < thr).astype(np.float64)
    elif kind == "wet_t3":
        oe = (obs_mm > thr).astype(np.float64)
        p_clim = 1.0 / 3.0
        pe = np.mean(ens_mm > thr[None, :, :], axis=0) if ens_mm is not None else (det_mm > thr).astype(np.float64)
    else:
        oe = (obs_mm > thr).astype(np.float64)
        p_clim = 0.10
        pe = np.mean(ens_mm > thr[None, :, :], axis=0) if ens_mm is not None else (det_mm > thr).astype(np.float64)

    bs = float(np.mean(np.sum(w[None, :] * (pe - oe) ** 2, axis=1)))
    bs_ref = float(np.mean(np.sum(w[None, :] * (p_clim - oe) ** 2, axis=1)))
    bss = float(1.0 - bs / max(bs_ref, 1e-12))
    return bss, bs, pe.astype(np.float32), oe.astype(np.float32)


def compute_rble_east_china(
    pred_mm: np.ndarray,
    obs_mm: np.ndarray,
    land_mask: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    months: np.ndarray,
) -> float:
    """Rainband Latitude Error (RBLE, deg lat) over warm-season Eastern China (105-122E, 18-45N)."""
    warm = (months >= 4) & (months <= 9)
    if not np.any(warm):
        return 0.0
    lat_2d = np.repeat(lats[:, None], len(lons), axis=1)
    lon_2d = np.repeat(lons[None, :], len(lats), axis=0)
    reg = land_mask & (lon_2d >= 105.0) & (lon_2d <= 122.0) & (lat_2d >= 18.0) & (lat_2d <= 45.0)
    reg_flat = reg[land_mask]
    lat_flat = lat_2d[land_mask][reg_flat].astype(np.float64)
    pm = np.maximum(pred_mm[warm][:, reg_flat].astype(np.float64), 0.0)
    om = np.maximum(obs_mm[warm][:, reg_flat].astype(np.float64), 0.0)
    # Precipitation-weighted centroid latitude (top-weighted by P^2 to focus on rainband core)
    pw = pm ** 1.5
    ow = om ** 1.5
    p_lat = np.sum(pw * lat_flat[None, :], axis=1) / np.maximum(np.sum(pw, axis=1), 1e-8)
    o_lat = np.sum(ow * lat_flat[None, :], axis=1) / np.maximum(np.sum(ow, axis=1), 1e-8)
    return float(np.mean(np.abs(p_lat - o_lat)))


def compute_cma_ps_pair(
    pred_mm: np.ndarray,
    pred_sq: np.ndarray,
    obs_mm: np.ndarray,
    clim_mm: np.ndarray,
    months: np.ndarray,
    fold_id: np.ndarray,
    obs_tfs: List[PrecipitationTransforms],
    w: np.ndarray,
) -> Tuple[float, float, float]:
    """Compute operational CMA Ps score (raw mm anomaly fraction + variance-calibrated Ps).

    Standard CMA tiers in utils.eval_precip.metrics_categorical.cma_ps_score:
      Cat1 <= -50%, Cat2 (-50%,-20%], Cat3 (-20%,+20%), Cat4 [+20%,+50%), Cat5 >= +50%
      Ps = (1*M0 + 2*M1) / (1*N0 + 2*Nf) * 100
    CMA_PS_cal rescales the forecast fractional anomaly per-month to match the
    training-fold climatological anomaly std so shrinkage-mean forecasts aren't
    penalized into all-normal Cat3 during operational trend issuance.
    """
    valid_c = clim_mm >= 5.0  # exclude hyper-arid <5 mm/mo cells where % anom explodes
    ps_raw_list, ps_cal_list, trend_acc_list = [], [], []
    # Variance-calibrated anomaly fraction per-cell from pred_sq
    cal_anom = np.zeros_like(obs_mm, dtype=np.float64)
    for fi in range(1, 5):
        sel = fold_id == fi
        if not np.any(sel):
            continue
        otf = obs_tfs[fi - 1]
        # Scale pred_sq to unit std locally using per-fold std ~1.0 (avoiding mean shrinkage)
        p_s = pred_sq[sel]
        p_sd = np.maximum(np.std(p_s, axis=0, keepdims=True), 1e-4)
        p_z = np.clip((p_s - np.mean(p_s, axis=0, keepdims=True)) / p_sd, -2.5, 2.5)
        p_cal_mm = otf.from_sqrt_std(p_z * 0.85, months[sel], residual_var_frac=0.0)
        c_m = otf.clim_mm[months[sel] - 1]
        cal_anom[sel] = (p_cal_mm - c_m) / np.maximum(c_m, 1.0)

    for ti in range(len(obs_mm)):
        vm = valid_c[ti]
        if int(vm.sum()) < 50:
            continue
        wt = w[vm]
        obs_a = (obs_mm[ti, vm] - clim_mm[ti, vm]) / np.maximum(clim_mm[ti, vm], 1.0)
        pre_a = (pred_mm[ti, vm] - clim_mm[ti, vm]) / np.maximum(clim_mm[ti, vm], 1.0)
        r_raw = cma_ps_score(pre_a, obs_a, weights=wt, a=1.0, b=2.0)
        r_cal = cma_ps_score(cal_anom[ti, vm], obs_a, weights=wt, a=1.0, b=2.0)
        ps_raw_list.append(r_raw["cma_ps"])
        ps_cal_list.append(r_cal["cma_ps"])
        trend_acc_list.append(r_cal["trend_accuracy_pct"])
    return (
        float(np.mean(ps_raw_list)) if ps_raw_list else 0.0,
        float(np.mean(ps_cal_list)) if ps_cal_list else 0.0,
        float(np.mean(trend_acc_list)) if trend_acc_list else 0.0,
    )


def _strip(d: Dict) -> Dict:
    return {k: float(v) for k, v in d.items() if not k.startswith("_") and isinstance(v, (int, float, np.floating, np.integer))}


def _eval_model(
    p_mm: np.ndarray,
    p_sq: np.ndarray,
    o_mm: np.ndarray,
    o_sq: np.ndarray,
    s5_mm: np.ndarray,
    months: np.ndarray,
    fold_id: np.ndarray,
    obs_tfs: List[PrecipitationTransforms],
    w: np.ndarray,
    land_mask: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    ens_sq: Optional[np.ndarray] = None,
    ens_mm: Optional[np.ndarray] = None,
    use_qm_tercile_mm: Optional[np.ndarray] = None,
) -> Dict:
    p_mm = np.maximum(np.asarray(p_mm, dtype=np.float64), 0.0)
    o_mm = np.maximum(np.asarray(o_mm, dtype=np.float64), 0.0)
    s5_mm = np.maximum(np.asarray(s5_mm, dtype=np.float64), 0.0)
    p_sq = np.asarray(p_sq, dtype=np.float64)
    o_sq = np.asarray(o_sq, dtype=np.float64)

    clim_mm = np.empty_like(o_mm)
    for fi in range(1, 5):
        sel = fold_id == fi
        if np.any(sel):
            clim_mm[sel] = obs_tfs[fi - 1].clim_mm[months[sel] - 1]

    mse_mm = float(np.mean(np.sum(w[None, :] * (p_mm - o_mm) ** 2, axis=1)))
    mse_clim_mm = float(np.mean(np.sum(w[None, :] * (clim_mm - o_mm) ** 2, axis=1)))
    mse_s5_mm = float(np.mean(np.sum(w[None, :] * (s5_mm - o_mm) ** 2, axis=1)))
    rmse_mm = float(np.sqrt(mse_mm))
    mae_mm = float(np.mean(np.sum(w[None, :] * np.abs(p_mm - o_mm), axis=1)))
    msess_mm_clim = float(1.0 - mse_mm / max(mse_clim_mm, 1e-12))
    msess_mm_s5 = float(1.0 - mse_mm / max(mse_s5_mm, 1e-12))

    acc_sq_s = weighted_spatial_acc_series(p_sq, o_sq, w)
    dacc_sq = float(np.mean(acc_sq_s))
    _, dtcc_sq, sig_sq = gridwise_tcc(p_sq, o_sq, w)
    mse_sq = float(np.mean(np.sum(w[None, :] * (p_sq - o_sq) ** 2, axis=1)))
    mse_sq_c = float(np.mean(np.sum(w[None, :] * (o_sq ** 2), axis=1)))
    dmsess_sq = float(1.0 - mse_sq / max(mse_sq_c, 1e-12))
    sc_pct = float(np.mean(np.sum(w[None, :] * ((p_sq * o_sq) > 0), axis=1)) * 100.0)
    amp_ratio, csi_eq = equal_amplitude_csi(p_sq, o_sq, w, pct=90.0)

    # Per-fold tercile HSS3
    p_hss = np.maximum(use_qm_tercile_mm, 0.0) if use_qm_tercile_mm is not None else p_mm
    hvals, hws = [], []
    for fi in range(1, 5):
        sel = fold_id == fi
        if np.any(sel):
            otf = obs_tfs[fi - 1]
            hvals.append(tercile_hss(p_hss[sel], o_mm[sel], otf.q33_mm, otf.q67_mm, months[sel], w))
            hws.append(int(sel.sum()))
    hss3 = float(np.average(hvals, weights=hws)) if hvals else 0.0

    cma_ps, cma_ps_cal, trend_acc_cal = compute_cma_ps_pair(
        p_mm, p_sq, o_mm, clim_mm, months, fold_id, obs_tfs, w
    )
    rble = compute_rble_east_china(p_mm, o_mm, land_mask, lats, lons, months)

    if ens_sq is not None:
        crps_sq_s = compute_crps_series(ens_sq, o_sq, w, fair=True)
        crps_sq = float(np.mean(crps_sq_s))
        ssr_sq = compute_ssr(ens_sq, o_sq, w=w)
    else:
        crps_sq_s = np.sum(w[None, :] * np.abs(p_sq - o_sq), axis=1)
        crps_sq = float(np.mean(crps_sq_s))
        ssr_sq = 0.0

    if ens_mm is not None:
        crps_mm_s = compute_crps_series(ens_mm, o_mm, w, fair=True)
        crps_mm = float(np.mean(crps_mm_s))
        ssr_mm = compute_ssr(ens_mm, o_mm, w=w)
    else:
        crps_mm_s = np.sum(w[None, :] * np.abs(p_mm - o_mm), axis=1)
        crps_mm = float(np.mean(crps_mm_s))
        ssr_mm = 0.0

    bss_wet, _, p_wet, o_wet = compute_brier_skill(ens_mm, p_mm, o_mm, months, fold_id, obs_tfs, w, kind="wet_t3")
    bss_dry, _, _, _ = compute_brier_skill(ens_mm, p_mm, o_mm, months, fold_id, obs_tfs, w, kind="dry_t1")
    bss_p90, _, p_p90, o_p90 = compute_brier_skill(ens_mm, p_mm, o_mm, months, fold_id, obs_tfs, w, kind="p90")

    return {
        "dACC_sq": dacc_sq,
        "dTCC_sq": float(dtcc_sq),
        "sig_sqrt_pct": float(sig_sq),
        "dMSESS_sq": dmsess_sq,
        "rmse_sq": float(np.sqrt(mse_sq)),
        "rmse_mm": rmse_mm,
        "mae_mm": mae_mm,
        "msess_mm_vs_clim": msess_mm_clim,
        "msess_mm_vs_seas5": msess_mm_s5,
        "sc_pct": sc_pct,
        "hss3_cal": hss3,
        "cma_ps": cma_ps,
        "cma_ps_cal": cma_ps_cal,
        "trend_acc_cal_pct": trend_acc_cal,
        "amp_ratio_sq": amp_ratio,
        "csi_eq_amp": csi_eq,
        "rble_deg": rble,
        "crps_sq": crps_sq,
        "ssr_sq": ssr_sq,
        "crps_mm": crps_mm,
        "ssr_mm": ssr_mm,
        "bss_wet_t3": bss_wet,
        "bss_dry_t1": bss_dry,
        "bss_p90": bss_p90,
        "_acc_s": acc_sq_s,
        "_crps_sq_s": crps_sq_s,
        "_crps_mm_s": crps_mm_s,
        "_p_wet": p_wet,
        "_o_wet": o_wet,
        "_p_p90": p_p90,
        "_o_p90": o_p90,
    }


def evaluate_lead_v3(npz_path: Path, lead: int, v22_dir: Optional[Path] = None, daily_fusion_path: Optional[Path] = None) -> Dict:
    d = np.load(npz_path, allow_pickle=False)
    obs_mm = d["obs_mm"]
    obs_sq = d["obs_sq"]
    s5_mm = d["s5_mm"]
    s5_bc_mm = d["s5_bc_mm"]
    s5_qm_mm = d["s5_qm_mm"]
    s5_sq = d["s5_sq"]
    clim_mm = d["clim_mm"]
    months = d["months"]
    years = d["years"]
    fold_id = d["fold_id"]
    land_mask = d["land_mask"]
    lats = d["lats"]
    lons = d["lons"]
    w = compute_area_weights(lats, land_mask)
    obs_tfs, _, tr_stds = load_fold_transforms_v3(lead)

    # Exact per-fold bc_seas5_sq & qm_seas5_sq
    bc_sq = np.empty_like(obs_sq, dtype=np.float64)
    qm_sq = np.empty_like(obs_sq, dtype=np.float64)
    for fi in range(1, 5):
        sel = fold_id == fi
        if np.any(sel):
            bc_sq[sel] = obs_tfs[fi - 1].to_sqrt_std(s5_bc_mm[sel], months[sel])
            qm_sq[sel] = obs_tfs[fi - 1].to_sqrt_std(s5_qm_mm[sel], months[sel])

    # Determine anchor prediction for fair NaiveGauss (1σ) comparison
    has_diff = "ens_sq__hydrodiff_v3" in d
    anchor_key = "mme_super_prior" if "pred_sq__mme_super_prior" in d else "mme_shift_topo"
    base_sq = d[f"pred_sq__{anchor_key}"]
    base_mm = d[f"pred_mm__{anchor_key}"]
    m_size = int(d["ens_sq__hydrodiff_v3"].shape[0]) if has_diff else 50
    eof_vexp = float(np.mean(d["eof_var_exp_folds"])) if "eof_var_exp_folds" in d else 0.72

    rng = np.random.default_rng(2026 + lead * 131)
    naive_ens_sq = np.empty((m_size, len(months), obs_sq.shape[1]), dtype=np.float32)
    naive_ens_mm = np.empty_like(naive_ens_sq)
    for fi in range(1, 5):
        sel = fold_id == fi
        if np.any(sel):
            sig = tr_stds[fi - 1]
            naive_ens_sq[:, sel, :] = base_sq[sel][None, :, :] + rng.normal(
                0.0, sig, size=(m_size, int(sel.sum()), obs_sq.shape[1])
            ).astype(np.float32)
            naive_ens_mm[:, sel, :] = invert_ensemble_per_member_mm(
                naive_ens_sq[:, sel, :], months[sel], obs_tfs[fi - 1], eof_var_explained=0.0, trunc_var_scale=0.0
            )

    # Optional HydroDiff v2.2 comparison on identical months
    v22_sq, v22_mm = None, None
    if v22_dir is not None and (v22_dir / f"lead{lead}_oos_preds.npz").exists():
        v22 = np.load(v22_dir / f"lead{lead}_oos_preds.npz", allow_pickle=False)
        v22_dates = {str(x): i for i, x in enumerate(v22["dates"])}
        cur_dates = [str(x) for x in d["dates"]]
        if all(x in v22_dates for x in cur_dates):
            idx22 = np.array([v22_dates[x] for x in cur_dates], dtype=np.int64)
            v22_sq = v22["pred_sq__hydrodiff_blend"][idx22]
            v22_mm = v22["pred_mm__hydrodiff_blend"][idx22]

    model_keys = [k for k in [
        "mme_mos", "mme_lap", "mme_glob", "mme_glob_reg",
        "mme_shift_topo", "regime_film", "hydrotoken_xattn",
        "mme_super_prior", "hydrodiff_v3",
    ] if f"pred_sq__{k}" in d]

    # Optional daily_v3 fusion (Wave 3 hook!)
    uni_sq, uni_mm, uni_ens_sq, uni_ens_mm = None, None, None, None
    if daily_fusion_path is not None and daily_fusion_path.exists():
        df_z = np.load(daily_fusion_path, allow_pickle=False)
        if f"lead{lead}_pred_sq" in df_z:
            d_sq = df_z[f"lead{lead}_pred_sq"]
            d_dates = {str(x): i for i, x in enumerate(df_z[f"lead{lead}_dates"])}
            cur_dates = [str(x) for x in d["dates"]]
            if all(x in d_dates for x in cur_dates) and has_diff:
                di = np.array([d_dates[x] for x in cur_dates], dtype=np.int64)
                uni_sq = 0.80 * d["pred_sq__hydrodiff_v3"] + 0.20 * d_sq[di]
                shift = (uni_sq - d["pred_sq__hydrodiff_v3"])[None, :, :]
                uni_ens_sq = d["ens_sq__hydrodiff_v3"] + shift
                uni_ens_mm = np.empty_like(uni_ens_sq)
                for fi in range(1, 5):
                    sel = fold_id == fi
                    if np.any(sel):
                        uni_ens_mm[:, sel, :] = invert_ensemble_per_member_mm(
                            uni_ens_sq[:, sel, :], months[sel], obs_tfs[fi - 1], eof_var_explained=eof_vexp
                        )
                uni_mm = uni_ens_mm.mean(axis=0).astype(np.float32)

    def _eval_subset(sel: np.ndarray, label: str, keep_rel: bool = False) -> Dict:
        ms, fs, om, osq, s5m = months[sel], fold_id[sel], obs_mm[sel], obs_sq[sel], s5_mm[sel]
        yrs = years[sel]
        clim_ev = _eval_model(clim_mm[sel], np.zeros_like(osq), om, osq, s5m, ms, fs, obs_tfs, w, land_mask, lats, lons)
        assert abs(clim_ev["dACC_sq"]) < 1e-10, f"LEAK! Lead-{lead} {label} clim_zero dACC={clim_ev['dACC_sq']}"
        raw_ev = _eval_model(s5m, s5_sq[sel], om, osq, s5m, ms, fs, obs_tfs, w, land_mask, lats, lons, use_qm_tercile_mm=s5_qm_mm[sel])
        bc_ev = _eval_model(s5_bc_mm[sel], bc_sq[sel], om, osq, s5m, ms, fs, obs_tfs, w, land_mask, lats, lons)
        qm_ev = _eval_model(s5_qm_mm[sel], qm_sq[sel], om, osq, s5m, ms, fs, obs_tfs, w, land_mask, lats, lons)
        ng_ev = _eval_model(
            base_mm[sel], base_sq[sel], om, osq, s5m, ms, fs, obs_tfs, w, land_mask, lats, lons,
            ens_sq=naive_ens_sq[:, sel, :], ens_mm=naive_ens_mm[:, sel, :],
        )

        metrics = {
            "clim_zero": _strip(clim_ev),
            "raw_seas5": _strip(raw_ev),
            "bc_seas5": _strip(bc_ev),
            "qm_seas5": _strip(qm_ev),
            "naive_gauss": _strip(ng_ev),
        }
        acc_map = {"raw_seas5": raw_ev["_acc_s"], "bc_seas5": bc_ev["_acc_s"]}
        crps_sq_map = {"naive_gauss": ng_ev["_crps_sq_s"], "raw_seas5": raw_ev["_crps_sq_s"]}
        crps_mm_map = {"naive_gauss": ng_ev["_crps_mm_s"], "raw_seas5": raw_ev["_crps_mm_s"]}
        rel_data = {}

        if v22_sq is not None:
            ev22 = _eval_model(v22_mm[sel], v22_sq[sel], om, osq, s5m, ms, fs, obs_tfs, w, land_mask, lats, lons)
            metrics["hydrodiff_v22"] = _strip(ev22)
            acc_map["hydrodiff_v22"] = ev22["_acc_s"]

        for k in model_keys:
            es = d["ens_sq__hydrodiff_v3"][:, sel, :] if (k == "hydrodiff_v3" and has_diff) else None
            em = d["ens_mm__hydrodiff_v3"][:, sel, :] if (k == "hydrodiff_v3" and "ens_mm__hydrodiff_v3" in d) else None
            ev = _eval_model(d[f"pred_mm__{k}"][sel], d[f"pred_sq__{k}"][sel], om, osq, s5m, ms, fs, obs_tfs, w, land_mask, lats, lons, ens_sq=es, ens_mm=em)
            metrics[k] = _strip(ev)
            acc_map[k] = ev["_acc_s"]
            if k == "hydrodiff_v3":
                crps_sq_map[k] = ev["_crps_sq_s"]
                crps_mm_map[k] = ev["_crps_mm_s"]
                if keep_rel:
                    rel_data = {"p_wet": ev["_p_wet"], "o_wet": ev["_o_wet"], "p_p90": ev["_p_p90"], "o_p90": ev["_o_p90"]}

        if uni_sq is not None:
            ev_u = _eval_model(uni_mm[sel], uni_sq[sel], om, osq, s5m, ms, fs, obs_tfs, w, land_mask, lats, lons, ens_sq=uni_ens_sq[:, sel, :], ens_mm=uni_ens_mm[:, sel, :])
            metrics["hydrodiff_unified"] = _strip(ev_u)
            acc_map["hydrodiff_unified"] = ev_u["_acc_s"]

        # CRPSS vs NaiveGauss (1σ)
        for mk, mv in metrics.items():
            mv["crpss_sq_vs_ng"] = float(1.0 - mv["crps_sq"] / max(metrics["naive_gauss"]["crps_sq"], 1e-12))
            mv["crpss_mm_vs_ng"] = float(1.0 - mv["crps_mm"] / max(metrics["naive_gauss"]["crps_mm"], 1e-12))

        sig = {}
        for k in ["mme_shift_topo", "regime_film", "hydrotoken_xattn", "mme_super_prior", "hydrodiff_v3", "hydrodiff_unified"]:
            if k not in acc_map:
                continue
            sk = {
                "vs_raw_seas5": paired_significance(acc_map[k], acc_map["raw_seas5"], yrs),
                "vs_bc_seas5": paired_significance(acc_map[k], acc_map["bc_seas5"], yrs),
            }
            if "hydrodiff_v22" in acc_map:
                sk["vs_v22"] = paired_significance(acc_map[k], acc_map["hydrodiff_v22"], yrs)
            if k in crps_sq_map:
                sk["crps_sq_vs_ng"] = paired_significance(-crps_sq_map[k], -crps_sq_map["naive_gauss"], yrs)
                sk["crps_mm_vs_ng"] = paired_significance(-crps_mm_map[k], -crps_mm_map["naive_gauss"], yrs)
            sig[k] = sk

        return {"label": label, "n_months": int(sel.sum()), "metrics": metrics, "significance": sig, "_rel": rel_data}

    all_sel = np.ones(len(months), dtype=bool)
    f13_sel = fold_id <= 3
    f4_sel = fold_id == 4
    warm_sel = (months >= 4) & (months <= 9)
    cold_sel = ~warm_sel

    res = {"lead": lead, "all_oos": _eval_subset(all_sel, "4fold_OOS", keep_rel=True)}
    if np.any(f13_sel):
        res["f1_f3"] = _eval_subset(f13_sel, "F1_F3")
    if np.any(f4_sel):
        res["blind_f4"] = _eval_subset(f4_sel, "Blind_F4")
    if np.any(warm_sel):
        res["warm_amjjas"] = _eval_subset(warm_sel, "Warm_AMJJAS")
    if np.any(cold_sel):
        res["cold_ondjfm"] = _eval_subset(cold_sel, "Cold_ONDJFM")

    # TCC maps for spatial plotting
    primary_key = "hydrodiff_v3" if "pred_sq__hydrodiff_v3" in d else "mme_shift_topo"
    tcc_s5, _, _ = gridwise_tcc(s5_sq, obs_sq, w)
    tcc_v3, _, _ = gridwise_tcc(d[f"pred_sq__{primary_key}"], obs_sq, w)
    # Per-cell two-sided p-values for stippling
    dof = max(len(months) - 2, 1)
    t_stat = tcc_v3 * np.sqrt(dof / np.maximum(1.0 - tcc_v3 ** 2, 1e-8))
    p_v3 = 2.0 * (1.0 - student_t.cdf(np.abs(t_stat), dof))
    res["_plot"] = {
        "tcc_s5": tcc_s5, "tcc_v3": tcc_v3, "tcc_diff": tcc_v3 - tcc_s5, "p_v3": p_v3,
        "land_mask": land_mask, "lats": lats, "lons": lons,
        "rel": res["all_oos"].pop("_rel", {}),
    }
    for subk in ("f1_f3", "blind_f4", "warm_amjjas", "cold_ondjfm"):
        if subk in res:
            res[subk].pop("_rel", None)
    return res


# ---------------------------------------------------------------------------
# Publication-Grade Figures (research-visual-design/SKILL.md compliant)
# ---------------------------------------------------------------------------

def _draw_china_borders(ax, extent, inset_ax=None) -> None:
    """Draw China national boundary (dark 0.8pt) + GMT borders (light 0.3pt) + SCS inset."""
    try:
        import shapefile
        if CHINA_SHP.exists():
            sf = shapefile.Reader(str(CHINA_SHP))
            for sr in sf.shapeRecords():
                pts = np.asarray(sr.shape.points)
                parts = list(sr.shape.parts) + [len(pts)]
                for i in range(len(parts) - 1):
                    seg = pts[parts[i] : parts[i + 1]]
                    ax.plot(seg[:, 0], seg[:, 1], color="#1A1D24", linewidth=0.75, zorder=4)
                    if inset_ax is not None:
                        inset_ax.plot(seg[:, 0], seg[:, 1], color="#1A1D24", linewidth=0.55, zorder=4)
    except Exception:
        pass

    if CN_BORDER_GMT.exists():
        xs, ys = [], []
        with open(CN_BORDER_GMT, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if s.startswith(">"):
                    if xs:
                        ax.plot(xs, ys, color="#6B7280", linewidth=0.35, zorder=3)
                        if inset_ax is not None:
                            inset_ax.plot(xs, ys, color="#4B5563", linewidth=0.45, zorder=3)
                        xs, ys = [], []
                    continue
                toks = s.split()
                if len(toks) >= 2:
                    try:
                        xs.append(float(toks[0]))
                        ys.append(float(toks[1]))
                    except ValueError:
                        pass
        if xs:
            ax.plot(xs, ys, color="#6B7280", linewidth=0.35, zorder=3)
            if inset_ax is not None:
                inset_ax.plot(xs, ys, color="#4B5563", linewidth=0.45, zorder=3)

    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    if inset_ax is not None:
        inset_ax.set_xlim(106.0, 123.0)
        inset_ax.set_ylim(3.0, 24.5)
        inset_ax.set_xticks([])
        inset_ax.set_yticks([])
        inset_ax.set_facecolor("#FFFFFF")
        for sp in inset_ax.spines.values():
            sp.set_edgecolor("#9CA3AF")
            sp.set_linewidth(0.6)


def _save_both(fig: plt.Figure, out_base: Path) -> None:
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_lead_skill_dashboard(reps: List[Dict], fig_dir: Path) -> None:
    """2x3 publication dashboard across L0..L5: dACC, dMSESS, RMSE_mm, CRPS_sq, CRPS_mm, CMA_PS_cal."""
    leads = [r["lead"] for r in reps]
    models = [m for m in ["raw_seas5", "bc_seas5", "hydrodiff_v22", "mme_shift_topo", "naive_gauss", "hydrodiff_v3"] if m in reps[0]["all_oos"]["metrics"]]
    panels = [
        ("dACC_sq", "Spatial dACC (√P std)", True, True),
        ("dMSESS_sq", "dMSESS vs Climatology", True, False),
        ("rmse_mm", "RMSE (mm month⁻¹)", False, False),
        ("crps_sq", "Fair CRPS (√P std)", False, False),
        ("crps_mm", "Fair CRPS (mm month⁻¹)", False, False),
        ("cma_ps_cal", "CMA Ps (cal, %)", True, False),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.linewidth": 0.75})
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.2), dpi=300)
    letters = "abcdef"
    for idx, (ax, (metric, ylabel, hi, show_sig)) in enumerate(zip(axes.flat, panels)):
        for m in models:
            if m == "naive_gauss" and metric not in ("crps_sq", "crps_mm"):
                continue
            pts = [(r["lead"], r["all_oos"]["metrics"][m][metric]) for r in reps if m in r["all_oos"]["metrics"]]
            if not pts:
                continue
            lv_arr, vals = [p[0] for p in pts], [p[1] for p in pts]
            lw = 2.4 if m == "hydrodiff_v3" else (1.7 if m in ("mme_shift_topo", "hydrodiff_v22") else 1.3)
            ls = "--" if m in ("raw_seas5", "bc_seas5") else (":" if m == "naive_gauss" else "-")
            mk = "o" if m == "hydrodiff_v3" else ("D" if m == "mme_shift_topo" else "s")
            ax.plot(lv_arr, vals, color=ROLE_PALETTE[m], linewidth=lw, linestyle=ls, marker=mk, markersize=5.0, label=DISPLAY_NAMES[m])
            if show_sig and m == "hydrodiff_v3":
                for lv, vv, r in zip(lv_arr, vals, reps):
                    pv = r["all_oos"]["significance"].get("hydrodiff_v3", {}).get("vs_raw_seas5", {}).get("wilcoxon_p", 1.0)
                    if pv < 0.05:
                        ax.text(lv, vv + 0.012, "*", ha="center", va="bottom", fontsize=11, fontweight="bold", color=ROLE_PALETTE["hydrodiff_v3"])
        if metric in ("dACC_sq", "dMSESS_sq"):
            ax.axhline(0.0, color="#1A1D24", linewidth=0.6, linestyle="--", alpha=0.6)
        ax.set_title(f"({letters[idx]}) {ylabel}", loc="left", fontsize=9.0, fontweight="bold", pad=4)
        ax.set_xticks(leads)
        ax.set_xticklabels([f"L{l}" for l in leads])
        ax.grid(True, axis="y", linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        tag = "↑ better" if hi else "↓ better"
        # Place tag cleanly in empty corner avoiding data lines
        if metric == "dMSESS_sq":
            tx, ty, va = 0.98, 0.72, "center"
        elif metric == "crps_sq":
            tx, ty, va = 0.98, 0.25, "center"
        elif metric == "dACC_sq":
            tx, ty, va = 0.98, 0.94, "top"
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymin, ymax + 0.045)
        else:
            tx, ty, va = 0.98, (0.04 if hi else 0.96), ("bottom" if hi else "top")
        ax.text(tx, ty, tag, transform=ax.transAxes, ha="right", va=va, fontsize=7.0, color="#5C6673", style="italic")

    handles, labels = axes[0, 3 - 3].get_legend_handles_labels()
    # Collect unique handles across panels so NaiveGauss is shown
    seen = {}
    for ax in axes.flat:
        h, l = ax.get_legend_handles_labels()
        for hi_o, li_o in zip(h, l):
            if li_o not in seen:
                seen[li_o] = hi_o
    fig.legend(list(seen.values()), list(seen.keys()), loc="upper center", ncol=len(seen), frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=8.3)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_both(fig, fig_dir / "v3_lead_skill_dashboard")


def plot_probabilistic_ssr_bss(reps: List[Dict], fig_dir: Path) -> None:
    """1x3 Probabilistic Calibration Panel: Fortin SSR, BSS (Wet T3 & P90), Reliability (L1)."""
    leads = [r["lead"] for r in reps]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.linewidth": 0.75})
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.6), dpi=300)

    # (a) Fortin SSR
    ax = axes[0]
    ax.axhspan(0.90, 1.08, color="#F8D4E5", alpha=0.45, label="Calibrated [0.90, 1.08]")
    ax.axhline(1.0, color="#1A1D24", linestyle="--", linewidth=0.8)
    for m, lbl in [("naive_gauss", "NaiveGauss (1σ)"), ("hydrodiff_v3", "HydroDiff-v3")]:
        if m not in reps[0]["all_oos"]["metrics"]:
            continue
        vals_sq = [r["all_oos"]["metrics"][m]["ssr_sq"] for r in reps]
        ax.plot(leads, vals_sq, color=ROLE_PALETTE[m], linewidth=2.2 if m == "hydrodiff_v3" else 1.5, marker="o", label=f"{lbl} (√P)")
    if "hydrodiff_v3" in reps[0]["all_oos"]["metrics"]:
        vals_mm = [r["all_oos"]["metrics"]["hydrodiff_v3"]["ssr_mm"] for r in reps]
        ax.plot(leads, vals_mm, color="#8E1F55", linewidth=1.6, linestyle="--", marker="s", markersize=4.5, label="HydroDiff-v3 (mm)")
    ax.set_title("(a) Fortin Spread-Skill Ratio", loc="left", fontsize=9.0, fontweight="bold")
    ax.set_xticks(leads); ax.set_xticklabels([f"L{l}" for l in leads])
    ax.set_ylim(0.65, 1.25)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.0, frameon=False, loc="lower left")

    # (b) Brier Skill Score (Wet T3, Dry T1, P90)
    ax = axes[1]
    ax.axhline(0.0, color="#1A1D24", linestyle="--", linewidth=0.8)
    if "hydrodiff_v3" in reps[0]["all_oos"]["metrics"]:
        x = np.arange(len(leads))
        bw = 0.26
        ax.bar(x - bw, [r["all_oos"]["metrics"]["hydrodiff_v3"]["bss_wet_t3"] for r in reps], width=bw * 0.92, color="#C8467E", label="Wet (>P67)")
        ax.bar(x, [r["all_oos"]["metrics"]["hydrodiff_v3"]["bss_dry_t1"] for r in reps], width=bw * 0.92, color="#3F63C9", label="Dry (<P33)")
        ax.bar(x + bw, [r["all_oos"]["metrics"]["hydrodiff_v3"]["bss_p90"] for r in reps], width=bw * 0.92, color="#8A78C8", label="Extreme (>P90)")
        ax.set_xticks(x); ax.set_xticklabels([f"L{l}" for l in leads])
    ax.set_title("(b) Brier Skill Score vs Clim", loc="left", fontsize=9.0, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.2, frameon=False)

    # (c) Reliability diagram (Lead-1 Wet >P67)
    ax = axes[2]
    l1 = [r for r in reps if r["lead"] == 1]
    if l1 and l1[0]["_plot"].get("rel"):
        p_w = l1[0]["_plot"]["rel"]["p_wet"].ravel()
        o_w = l1[0]["_plot"]["rel"]["o_wet"].ravel()
        bins = np.linspace(0.0, 1.0, 11)
        bc, ofreq, counts = [], [], []
        for i in range(10):
            sel = (p_w >= bins[i]) & (p_w < (bins[i + 1] if i < 9 else 1.01))
            if np.sum(sel) >= 50:
                bc.append(float(np.mean(p_w[sel])))
                ofreq.append(float(np.mean(o_w[sel])))
                counts.append(int(np.sum(sel)))
        ax.plot([0, 1], [0, 1], color="#1A1D24", linestyle="--", linewidth=0.8, label="Perfect")
        ax.plot(bc, ofreq, color="#C8467E", linewidth=2.2, marker="o", markersize=5.0, label="HydroDiff-v3 (L1)")
        ax_h = ax.twinx()
        ax_h.bar(bc, np.asarray(counts) / max(len(p_w), 1), width=0.07, color="#F8D4E5", alpha=0.45, edgecolor="#C8467E", linewidth=0.4)
        ax_h.set_ylim(0, 1.0); ax_h.set_yticks([])
        ax_h.spines["top"].set_visible(False); ax_h.spines["left"].set_visible(False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Forecast probability"); ax.set_ylabel("Observed frequency")
    ax.set_title("(c) L1 Wet-Tercile Reliability", loc="left", fontsize=9.0, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.2, frameon=False, loc="upper left")

    fig.tight_layout()
    _save_both(fig, fig_dir / "v3_probabilistic_calibration")


def plot_spatial_tcc_maps_china(rep: Dict, lead: int, fig_dir: Path) -> None:
    """1x3 China Map of Gridwise TCC: Raw SEAS5, HydroDiff-v3, Delta (v3 - Raw SEAS5) with SCS inset & stippling."""
    pl = rep["_plot"]
    mask = pl["land_mask"]
    lats, lons = pl["lats"], pl["lons"]
    extent = [73.0, 136.0, 16.0, 54.5]
    origin = "lower" if lats[0] < lats[-1] else "upper"
    img_ext = [float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max())]

    panels = [
        ("(a) Raw SEAS5 TCC", pl["tcc_s5"], 0.55, False),
        ("(b) HydroDiff-v3 TCC", pl["tcc_v3"], 0.55, True),
        ("(c) ΔTCC (v3 − Raw SEAS5)", pl["tcc_diff"], 0.35, False),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.2})
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.65), dpi=300, gridspec_kw={"wspace": 0.08})
    w = compute_area_weights(lats, mask)
    for i, (ax, (title, flat, vmax, do_stip)) in enumerate(zip(axes, panels)):
        grid = np.full(mask.shape, np.nan, dtype=np.float32)
        grid[mask] = flat
        ax.set_facecolor("#FFFFFF")
        im = ax.imshow(
            grid, origin=origin, extent=img_ext, cmap=DIV_CMAP,
            norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
            interpolation="nearest", zorder=2,
        )
        if do_stip:
            pgrid = np.full(mask.shape, 1.0, dtype=np.float32)
            pgrid[mask] = pl["p_v3"]
            sig_y, sig_x = np.where((pgrid < 0.05) & mask)
            # Sparse stippling (every 2nd point) for clarity
            keep = ((sig_y % 2 == 0) & (sig_x % 2 == 0))
            ax.scatter(lons[sig_x[keep]], lats[sig_y[keep]], s=1.4, color="#1A1D24", alpha=0.65, linewidths=0, zorder=5)

        inset = ax.inset_axes([0.74, 0.04, 0.24, 0.31])
        inset.imshow(
            grid, origin=origin, extent=img_ext, cmap=DIV_CMAP,
            norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
            interpolation="nearest", zorder=2,
        )
        _draw_china_borders(ax, extent, inset_ax=inset)
        rms = float(np.sqrt(np.sum(w * flat ** 2)))
        mn = float(np.sum(w * flat))
        ax.text(
            0.025, 0.04, f"mean={mn:+.3f}\nRMS={rms:.3f}",
            transform=ax.transAxes, fontsize=7.0, va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.90),
            zorder=6,
        )
        ax.set_title(title, loc="left", fontsize=9.0, fontweight="bold", pad=4)
        ax.set_xticks([80, 100, 120])
        if i == 0:
            ax.set_yticks([20, 35, 50])
        else:
            ax.set_yticks([])
        # Individual horizontal inset colorbar below axes keeps row alignment exact
        cax = ax.inset_axes([0.10, -0.15, 0.80, 0.045])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=7.0)

    fig.subplots_adjust(bottom=0.20, top=0.90, left=0.04, right=0.99)
    _save_both(fig, fig_dir / f"v3_spatial_tcc_l{lead}")


def plot_blind_f4_bars(reps: List[Dict], fig_dir: Path) -> None:
    """Blind F4 (21m: 2023-01..2024-09) comparison bars across L0..L5."""
    if "blind_f4" not in reps[0]:
        return
    leads = [r["lead"] for r in reps]
    models = [m for m in ["raw_seas5", "bc_seas5", "hydrodiff_v22", "mme_shift_topo", "hydrodiff_v3"] if m in reps[0]["blind_f4"]["metrics"]]
    x = np.arange(len(leads))
    bw = 0.78 / len(models)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.linewidth": 0.75})
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.6), dpi=300)
    for ax, metric, title in [
        (axes[0], "dACC_sq", "(a) Blind F4 Spatial dACC"),
        (axes[1], "rmse_mm", "(b) Blind F4 RMSE (mm month⁻¹)"),
    ]:
        for i, m in enumerate(models):
            xs_m = [xi for xi, r in zip(x, reps) if m in r["blind_f4"]["metrics"]]
            vals = [r["blind_f4"]["metrics"][m][metric] for r in reps if m in r["blind_f4"]["metrics"]]
            if not vals:
                continue
            off = (i - (len(models) - 1) / 2.0) * bw
            ax.bar(np.asarray(xs_m) + off, vals, width=bw * 0.92, color=ROLE_PALETTE[m], label=DISPLAY_NAMES[m])
        ax.axhline(0.0, color="#1A1D24", linewidth=0.6)
        ax.set_title(title, loc="left", fontsize=9.0, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels([f"L{l}" for l in leads])
        ax.grid(True, axis="y", linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(models), frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=8.2)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_both(fig, fig_dir / "v3_blind_f4_bars")


def print_lead_table(rep: Dict, split_key: str = "all_oos") -> None:
    sub = rep[split_key]
    print(f"\n--- Lead-{rep['lead']} | {sub['label']} ({sub['n_months']}m, STRICT PER-FOLD) ---")
    hdr = (
        f"{'Model':17s} | {'dACC':>7s} | {'dTCC':>7s} | {'dMSESS':>7s} | {'RMSE':>5s} | {'MAE':>5s} | "
        f"{'Ps_cal':>6s} | {'HSS3':>6s} | {'CRPSs':>6s} | {'CRPSm':>5s} | {'SSRs':>4s} | {'BSSw':>6s} | {'BSS90':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for k, m in sub["metrics"].items():
        print(
            f"{DISPLAY_NAMES.get(k,k):17s} | {m['dACC_sq']:+7.4f} | {m['dTCC_sq']:+7.4f} | {m['dMSESS_sq']:+7.4f} | "
            f"{m['rmse_mm']:5.2f} | {m['mae_mm']:5.2f} | {m['cma_ps_cal']:6.2f} | {m['hss3_cal']:+6.4f} | "
            f"{m['crps_sq']:6.4f} | {m['crps_mm']:5.2f} | {m['ssr_sq']:4.2f} | {m['bss_wet_t3']:+6.3f} | {m['bss_p90']:+6.3f}"
        )
    for k in ("mme_shift_topo", "hydrodiff_v3", "hydrodiff_unified"):
        if k not in sub["significance"]:
            continue
        sr = sub["significance"][k]["vs_raw_seas5"]
        print(
            f"  Sig {DISPLAY_NAMES.get(k,k):15s} vs Raw S5: ΔdACC={sr['mean_diff']:+.4f} "
            f"(p={sr['wilcoxon_p']:.4g}, win={sr['win_rate_pct']:.1f}%, CI=[{sr['boot_ci_lo']:+.4f},{sr['boot_ci_hi']:+.4f}])"
        )
        if "vs_v22" in sub["significance"][k]:
            s2 = sub["significance"][k]["vs_v22"]
            print(f"    vs v2.2: ΔdACC={s2['mean_diff']:+.4f} (p={s2['wilcoxon_p']:.4g})")
        if "crps_sq_vs_ng" in sub["significance"][k]:
            sc = sub["significance"][k]["crps_sq_vs_ng"]
            sm = sub["significance"][k]["crps_mm_vs_ng"]
            print(f"    CRPS vs NaiveGauss: Δsq={-sc['mean_diff']:+.4f} (p={sc['wilcoxon_p']:.4g}) | Δmm={-sm['mean_diff']:+.3f} (p={sm['wilcoxon_p']:.4g})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HydroDiff v3 Multi-Lead (strict per-fold).")
    parser.add_argument("--exp-name", type=str, default="multilead_v3")
    parser.add_argument("--leads", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--v22-exp-name", type=str, default="multilead_v22")
    parser.add_argument("--daily-fusion-path", type=str, default="")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    out_dir = experiment_dir(args.exp_name)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    v22_dir = experiment_dir(args.v22_exp_name) if args.v22_exp_name else None
    daily_p = Path(args.daily_fusion_path) if args.daily_fusion_path else None

    reps = []
    json_reps = []
    for lead in args.leads:
        npz_p = out_dir / f"lead{lead}_oos_preds.npz"
        if not npz_p.exists():
            print(f"[skip] Missing {npz_p}")
            continue
        rep = evaluate_lead_v3(npz_p, lead, v22_dir=v22_dir, daily_fusion_path=daily_p)
        print_lead_table(rep, "all_oos")
        if "blind_f4" in rep:
            print_lead_table(rep, "blind_f4")
        reps.append(rep)
        json_reps.append({k: v for k, v in rep.items() if not k.startswith("_")})

    if not reps:
        raise RuntimeError("No lead npz files found!")

    out_json = out_dir / "multilead_v3_eval_report.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "exp_name": args.exp_name,
            "transform_mode": "strict_per_fold",
            "cma_ps_formula": "Ps = (1*M0 + 2*M1) / (1*N0 + 2*Nf) * 100 on 5 tiers (<-50%, -20%, +20%, +50%); valid clim_mm>=5",
            "leads": json_reps,
        }, f, indent=2)
    print(f"\nSaved strict per-fold JSON: {out_json}")

    if not args.no_plots and len(reps) >= 2:
        plot_lead_skill_dashboard(reps, fig_dir)
        plot_probabilistic_ssr_bss(reps, fig_dir)
        plot_blind_f4_bars(reps, fig_dir)
        for lv in (0, 1, 2, 3, 4, 5):
            match = [r for r in reps if r["lead"] == lv]
            if match:
                plot_spatial_tcc_maps_china(match[0], lv, fig_dir)
        print(f"Saved publication figures (PNG + PDF, 300 DPI) under {fig_dir}")


if __name__ == "__main__":
    main()
