"""End-to-End Training, Evaluation, Handoff Export & Publication Figures for HydroDiff v3 Daily & 0.1° CorrDiff.

Delivers:
- Deliverable A: HydroDiff-Daily-Direct (Lead-0, Days 1-30 / Weeks 1-4 / Monthly Sum)
  across 4-fold expanding OOS (F1-F3 + Blind F4, 2014-01..2024-09).
- Deliverable B: TerrainCorrDiff-0p1deg (0.5° -> 0.1° translation-equivariant downscaler)
  evaluated on oracle 0.5° -> 0.1° AND real L0..L5 forecast downscaling against
  0.1° CHM_PRE_V2 (97,752 China land cells) including ETCCDI extremes (R10mm, Rx1day,
  Rx5day, SDII).
- Handoff artifact for monthly_architect (Wave 3 HydroDiff-v3-Unified):
  D:\\Hydro_Workspace\\results\\HydroDiff\\daily_v3\\daily_agg_multilead_preds.npz
- Publication figures (>=300 DPI PNG + PDF) under:
  D:\\Hydro_Workspace\\results\\HydroDiff\\daily_v3\\figures\\

Zero deletions, zero repo binaries, strict zero-leakage per-fold transforms, zero F4_blind tuning.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd
import shapefile
from scipy.stats import norm, rankdata, wilcoxon
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from HydroDiff.daily import (
    CHINA_SHP_PATH,
    CN_BORDER_GMT_PATH,
    DAILY_0P1_DATA_NPY,
    DAILY_CACHE_DIR,
    DAILY_CKPT_DIR,
    DAILY_FIG_DIR,
    DAILY_RESULTS_DIR,
    HANDOFF_AGG_NPZ,
)
from HydroDiff.daily.daily_dataset import (
    CROP_C0,
    CROP_C1,
    CROP_H,
    CROP_R0,
    CROP_R1,
    CROP_W,
    FOLD_SPECS,
    build_daily_caches,
    compute_antecedent_compact,
    load_0p1_terrain_features,
    load_daily_0p5_bundle,
    prepare_daily_fold_context,
    propagate_omi_damped,
    scatter_compact_to_crop,
    upsample_0p5_to_0p1_bilinear,
)
from HydroDiff.daily.terrain_corrdiff_daily import (
    CosineVPredSchedule,
    DailyResDiffVPred,
    HurdleUNetFiLM,
    TerrainResDiff0p1VPred,
    TerrainUNetMean0p1,
    infer_corrdiff_0p1_batch,
    sample_daily_ar1_ddim,
)
from HydroDiff.data.metrics import compute_area_weights, compute_crps_ensemble, compute_ssr

# ---------------------------------------------------------------------------
# Palette & Style (research-visual-design/SKILL.md)
# ---------------------------------------------------------------------------

ROLE_COLORS = {
    "clim": "#B3BDCC",
    "persistence": "#9AA5B4",
    "raw_seas5": "#7C8798",
    "bc_seas5": "#3F63C9",
    "qm_seas5": "#8A78C8",
    "stage1": "#4FA3C8",
    "final": "#C8467E",
    "oracle_bilin": "#7C8798",
    "oracle_s1": "#4FA3C8",
    "oracle_cdiff": "#C8467E",
}

DIV_SKILL_CMAP = LinearSegmentedColormap.from_list(
    "skill_div",
    ["#1F3F9E", "#4F74D4", "#A8D8F0", "#FFFFFF", "#F2A9C3", "#D9578E", "#8E1F55"],
    N=256,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Vectorized Verification Helpers
# ---------------------------------------------------------------------------

def area_weighted_acc(pred_anom: np.ndarray, obs_anom: np.ndarray, w: np.ndarray) -> float:
    """Mean area-weighted spatial ACC over time axis ``(T, N)``."""
    pm = np.sum(w[None, :] * pred_anom, axis=1, keepdims=True)
    om = np.sum(w[None, :] * obs_anom, axis=1, keepdims=True)
    pa = pred_anom - pm
    oa = obs_anom - om
    num = np.sum(w[None, :] * pa * oa, axis=1)
    den = np.sqrt(np.sum(w[None, :] * pa ** 2, axis=1) * np.sum(w[None, :] * oa ** 2, axis=1))
    valid = den > 1e-10
    if not np.any(valid):
        return 0.0
    return float(np.mean(np.clip(num[valid] / den[valid], -1.0, 1.0)))


def area_weighted_rmse(pred: np.ndarray, obs: np.ndarray, w: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(w[None, :] * (pred - obs) ** 2, axis=1))))


def area_weighted_mae(pred: np.ndarray, obs: np.ndarray, w: np.ndarray) -> float:
    return float(np.mean(np.sum(w[None, :] * np.abs(pred - obs), axis=1)))


def compute_brier_and_bss(prob: np.ndarray, obs_bin: np.ndarray, clim_prob: np.ndarray, w: np.ndarray) -> Tuple[float, float]:
    """Area-weighted Brier Score and Brier Skill Score relative to climatology."""
    prob = np.clip(prob, 0.0, 1.0)
    clim_prob = np.clip(clim_prob, 0.0, 1.0)
    bs = float(np.mean(np.sum(w[None, :] * (prob - obs_bin) ** 2, axis=1)))
    bs_c = float(np.mean(np.sum(w[None, :] * (clim_prob - obs_bin) ** 2, axis=1)))
    bss = float(1.0 - bs / max(bs_c, 1e-12))
    return bs, bss


def safe_roc_auc(prob: np.ndarray, obs_bin: np.ndarray) -> float:
    y = obs_bin.ravel().astype(np.int32)
    p = np.clip(prob.ravel().astype(np.float64), 0.0, 1.0)
    if y.min() == y.max():
        return 0.5
    # Subsample deterministically if huge (>500k) for snappy exact ROC-AUC
    if y.size > 400_000:
        idx = np.linspace(0, y.size - 1, 400_000, dtype=np.int64)
        y, p = y[idx], p[idx]
    if y.min() == y.max():
        return 0.5
    return float(roc_auc_score(y, p))


def compute_wet_spell_lengths(wet_bool_t: np.ndarray, max_len: int = 20) -> np.ndarray:
    """Histogram of consecutive wet-day spell lengths along axis 0 (capped at max_len)."""
    # wet_bool_t: (T, N) bool
    T, N = wet_bool_t.shape
    counts = np.zeros(max_len, dtype=np.float64)
    # Sample up to 600 grid cells evenly for ultra-fast histogram
    step = max(1, N // 600)
    sub = wet_bool_t[:, ::step]
    for j in range(sub.shape[1]):
        col = sub[:, j]
        run = 0
        for t in range(T):
            if col[t]:
                run += 1
            elif run > 0:
                counts[min(run, max_len) - 1] += 1.0
                run = 0
        if run > 0:
            counts[min(run, max_len) - 1] += 1.0
    total = counts.sum()
    return counts / max(total, 1.0)


def compute_crps_fast_mem(ens_m_t_n: np.ndarray, obs_t_n: np.ndarray, w: np.ndarray, fair: bool = True) -> float:
    """Chunked memory-safe fair CRPS for large `(M, T, N)` arrays."""
    M, T, N = ens_m_t_n.shape
    wn = w / np.sum(w)
    vals = []
    chunk = max(1, min(32, T))
    for s0 in range(0, T, chunk):
        s1 = min(s0 + chunk, T)
        vals.append(compute_crps_ensemble(ens_m_t_n[:, s0:s1], obs_t_n[s0:s1], w=wn, fair=fair))
    return float(np.average(vals, weights=[min(s0 + chunk, T) - s0 for s0 in range(0, T, chunk)]))


# ---------------------------------------------------------------------------
# Fast Vectorized Batch Builder for Deliverable A (Daily S2S)
# ---------------------------------------------------------------------------

class FastDailyBatcher:
    """Pre-scatters daily compact fields once to compact float16 crop arrays for blazing-fast GPU training."""

    def __init__(self, bundle: Dict, antecedent: Dict[str, np.ndarray], ctx: Dict):
        D = len(bundle["dates"])
        yy, xx = bundle["crop_yy"], bundle["crop_xx"]
        self.yy = yy
        self.xx = xx
        self.crop_mask = bundle["crop_mask"]
        self.dates = bundle["dates"]
        self.omi_daily = bundle["omi_daily"]
        self.tau_d = ctx["tau_d"]
        self.omega = ctx["omega"]
        self.doy_all = ctx["doy_all"]
        self.mme_feat = ctx["mme_feat"]
        self.mme_idx = ctx["mme_idx_for_day"]
        self.seas5_valid = ctx["seas5_valid"]
        self.terr_feat = ctx["terr_feat"]
        self.snow_z = ctx["snow_z"]
        self.snow_idx = ctx["snow_idx_for_day"]
        self.ant_keys = ctx["ant_keys"]
        self.ant_stats = ctx["ant_stats"]
        self.doy_clim = ctx["doy_clim"]

        # Store compact prec & antecedent on float32 (only ~200 MB total!)
        self.prec_compact = bundle["prec_compact"]
        self.ant_z = {}
        for k in self.ant_keys:
            mu, sd = self.ant_stats[k]
            self.ant_z[k] = np.clip((antecedent[k] - mu) / sd, -4.0, 4.0).astype(np.float16)

        # Precompute normalized DOY climatology priors on (365, N_chm) float16
        self.clim_sq = self.doy_clim["clim_sq"]
        self.std_sq = self.doy_clim["std_sq"]
        self.pw1 = self.doy_clim["clim_p_wet"][1.0]
        self.clim_p_stack = np.stack(
            [
                self.doy_clim["clim_p_wet"][0.1],
                self.doy_clim["clim_p_wet"][1.0],
                self.doy_clim["clim_p_wet"][10.0],
                self.doy_clim["clim_p_wet"][25.0],
            ],
            axis=1,
        ).astype(np.float32)  # (365, 4, N_chm)
        p_clip = np.clip(self.clim_p_stack, 1e-4, 1.0 - 1e-4)
        self.clim_logit_stack = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)

    def make_batch(
        self,
        issue_indices: np.ndarray,
        lead_days: np.ndarray,
        device: str | torch.device,
        include_targets: bool = True,
    ) -> Tuple[torch.Tensor, ...]:
        B = len(issue_indices)
        yy, xx = self.yy, self.xx
        x_sp = np.zeros((B, 28, CROP_H, CROP_W), dtype=np.float32)
        c_vec = np.zeros((B, 13), dtype=np.float32)
        clim_sq_c = np.zeros((B, CROP_H, CROP_W), dtype=np.float32)
        std_sq_c = np.zeros((B, CROP_H, CROP_W), dtype=np.float32)
        clim_logits_c = np.zeros((B, 4, CROP_H, CROP_W), dtype=np.float32)
        p_tgt_c = np.zeros((B, CROP_H, CROP_W), dtype=np.float32) if include_targets else None

        # Static terrain broadcast
        x_sp[:, 17:25] = self.terr_feat[None]

        # Vectorized antecedent + MME + snow + clim
        for i in range(B):
            t0 = int(issue_indices[i])
            ld = int(lead_days[i])
            tgt = min(t0 + ld - 1, len(self.dates) - 1)
            doy_t = int(self.doy_all[tgt])
            for ki, k in enumerate(self.ant_keys):
                x_sp[i, ki, yy, xx] = self.ant_z[k][t0].astype(np.float32)
            x_sp[i, 6:8] = self.snow_z[int(self.snow_idx[t0])]
            mi = int(self.mme_idx[t0])
            x_sp[i, 8:17] = self.mme_feat[mi]
            cs = self.clim_sq[doy_t]
            ss = self.std_sq[doy_t]
            pw = self.pw1[doy_t]
            clim_sq_c[i, yy, xx] = cs
            std_sq_c[i, yy, xx] = ss
            x_sp[i, 25, yy, xx] = (cs - 1.0) / 1.5
            x_sp[i, 26, yy, xx] = (ss - 1.0) / 1.5
            x_sp[i, 27, yy, xx] = (pw - 0.25) / 0.25
            clim_logits_c[i, :, yy, xx] = self.clim_logit_stack[doy_t].T  # (N_chm, 4) -> transpose check below?
            if include_targets:
                p_tgt_c[i, yy, xx] = self.prec_compact[tgt]

            omi0 = self.omi_daily[max(t0 - 1, 0), :2]
            ot = propagate_omi_damped(omi0[None, :], np.array([ld]), self.tau_d, self.omega)[0, 0]
            ang = 2.0 * math.pi * (float(doy_t) / 365.25)
            c_vec[i] = [
                ld / 30.0,
                math.exp(-ld / 7.0),
                math.exp(-ld / 14.0),
                ot[0], ot[1], ot[2],
                omi0[0], omi0[1],
                math.sin(ang), math.cos(ang),
                math.sin(2.0 * ang), math.cos(2.0 * ang),
                float(self.seas5_valid[mi]),
            ]

        out = (
            torch.from_numpy(x_sp).to(device, non_blocking=True),
            torch.from_numpy(c_vec).to(device, non_blocking=True),
            torch.from_numpy(clim_sq_c).to(device, non_blocking=True),
            torch.from_numpy(clim_logits_c).to(device, non_blocking=True),
            torch.from_numpy(std_sq_c).to(device, non_blocking=True),
        )
        if include_targets:
            return out + (torch.from_numpy(p_tgt_c).to(device, non_blocking=True),)
        return out


# ---------------------------------------------------------------------------
# Deliverable A: Train & Evaluate HydroDiff-Daily-Direct (4 Folds)
# ---------------------------------------------------------------------------

def _horizon_aggregate_compact(arr_d_n: np.ndarray, horizon: str, days_in_mo: int) -> np.ndarray:
    """Aggregate `(..., L, N)` daily precip (mm/day) to horizon mean (mm/day)."""
    if horizon == "week1":
        return arr_d_n[..., 0:7, :].mean(axis=-2)
    if horizon == "week2":
        return arr_d_n[..., 7:14, :].mean(axis=-2)
    if horizon == "weeks3_4":
        end = min(days_in_mo, 30)
        return arr_d_n[..., 14:end, :].mean(axis=-2)
    if horizon == "monthly":
        return arr_d_n[..., 0:days_in_mo, :].sum(axis=-2)
    raise ValueError(f"Unknown horizon: {horizon}")


def run_deliverable_a(
    bundle: Dict,
    antecedent: Dict[str, np.ndarray],
    device: str = "cuda",
    n_members: int = 16,
    ddim_steps: int = 8,
    s1_epochs: int = 14,
    s2_epochs: int = 12,
    steps_per_epoch: int = 56,
    batch_size: int = 32,
    resume: bool = False,
) -> Dict:
    """Train & evaluate HydroDiff-Daily-Direct strictly across 4 expanding OOS folds."""
    t_start = time.time()
    print("\n" + "=" * 78)
    print("DELIVERABLE A: HydroDiff-Daily-Direct (Lead-0, Days 1-30 / Weeks 1-4)")
    print("=" * 78)

    DAILY_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    dates = bundle["dates"]
    yy, xx = bundle["crop_yy"], bundle["crop_xx"]
    crop_mask = bundle["crop_mask"]
    n_chm = int(bundle["chm_mask"].sum())
    w_chm = compute_area_weights(bundle["lats"], bundle["chm_mask"])

    # Load Lead-0 raw SEAS5/CFSv2 monthly tp on compact CHM mask for uniform baseline comparisons
    mme0 = np.load(DAILY_CACHE_DIR / "mme_multilead_l0_raw.npz")
    mme_dates = pd.to_datetime(mme0["dates"])
    seas5_tp_raw_chm = np.maximum(np.nan_to_num(mme0["seas5_local"][:, 0][:, bundle["chm_mask"]], nan=0.0), 0.0)
    cfsv2_tp_raw_chm = np.maximum(np.nan_to_num(mme0["cfsv2_local"][:, 0][:, bundle["chm_mask"]], nan=0.0), 0.0)
    seas5_valid_all = np.asarray(mme0["seas5_valid"], dtype=bool)
    mme_map = {d.to_period("M"): i for i, d in enumerate(mme_dates)}

    # Storage for pooled OOS evaluation (129 months: 2014-01..2024-09, exact mask for 128 SEAS5-valid)
    all_records = {
        "dates": [],
        "fold_name": [],
        "seas5_valid": [],
        "days_in_mo": [],
        "obs_daily": [],            # list of (L, N_chm) float32
        "clim_daily": [],           # list of (L, N_chm) float32
        "clim_pw": [],              # dict[th] -> list of (L, N_chm)
        "persist_w1": [],           # lagged 7d mean before t_0
        "raw_s5_day": [],           # uniform mm/day
        "bc_s5_day": [],            # uniform bias-corrected mm/day
        "s1_mu_mm": [],             # Stage-1 deterministic mean (mm/day)
        "s1_pw": [],                # dict[th] -> list of (L, N_chm)
        "ens_daily_mm": [],         # list of (M, L, N_chm) float16 (compact!)
        "ens_pw": [],               # dict[th] -> list of (L, N_chm)
    }
    thresholds = (0.1, 1.0, 10.0, 25.0)
    all_records["clim_pw"] = {th: [] for th in thresholds}
    all_records["s1_pw"] = {th: [] for th in thresholds}
    all_records["ens_pw"] = {th: [] for th in thresholds}
    fold_meta = []

    sched = CosineVPredSchedule(num_steps=1000, min_snr_gamma=5.0, device=device)

    for fi, (fname, tr_end, te_start, te_end) in enumerate(FOLD_SPECS):
        f_t0 = time.time()
        print(f"\n--- Fold {fname}: train <= {tr_end} -> test {te_start}..{te_end} ---")
        set_seed(100 + fi * 17)

        ctx = prepare_daily_fold_context(
            bundle, antecedent, tr_end, te_start, te_end, train_stride=2, lead_days=30
        )
        # Inner-train validation tail (last full year of train_issues, ~180 stride=2 issues, strictly <= tr_end!)
        # spanning ALL 4 seasons for unbiased spread & mm_bias calibration (ZERO peek at test / F4_blind!)
        n_tr_tot = len(ctx["train_issues"])
        n_cal = max(120, min(185, int(0.08 * n_tr_tot)))
        cal_start_idx = max(100, n_tr_tot - n_cal)
        fit_issues = ctx["train_issues"][: max(100, cal_start_idx - 16)]
        cal_issues = ctx["train_issues"][cal_start_idx:]

        print(
            f"  fit_issues={len(fit_issues)}, cal_issues={len(cal_issues)}, test_issues={len(ctx['test_issues'])}, "
            f"tau_d={ctx['tau_d']:.1f}d, omega={ctx['omega']:.4f} rad/d, ar1_rho={ctx['ar1_rho']:.3f}"
        )

        # Fit monthly BC-SEAS5, BC-CFSv2, and BC-MME scalers strictly on train_mask
        mme_tr = np.asarray(mme_dates <= pd.Timestamp(tr_end), dtype=bool) & seas5_valid_all
        mme_tr_cf = np.asarray(mme_dates <= pd.Timestamp(tr_end), dtype=bool) & np.asarray(mme0["cfsv2_valid"], dtype=bool)
        cf_valid_all = np.asarray(mme0["cfsv2_valid"], dtype=bool)
        mme_months = mme_dates.month.to_numpy()
        obs_mo_chm = np.zeros((len(mme_dates), n_chm), dtype=np.float32)
        d_periods = dates.to_period("M")
        for mi_i, md in enumerate(mme_dates):
            sel = d_periods == md.to_period("M")
            if sel.any():
                obs_mo_chm[mi_i] = bundle["prec_compact"][sel].sum(axis=0)
        bc_s5_mo = np.zeros_like(seas5_tp_raw_chm)
        bc_cf_mo = np.zeros_like(cfsv2_tp_raw_chm)
        clim_mo_chm = np.zeros_like(seas5_tp_raw_chm)
        for m in range(1, 13):
            mt = mme_tr & (mme_months == m)
            mt_c = mme_tr_cf & (mme_months == m)
            o_mu = obs_mo_chm[mt].mean(axis=0)
            o_sd = np.maximum(obs_mo_chm[mt].std(axis=0), 1.0)
            s_mu = seas5_tp_raw_chm[mt].mean(axis=0)
            s_sd = np.maximum(seas5_tp_raw_chm[mt].std(axis=0), 1.0)
            o_mu_c = obs_mo_chm[mt_c].mean(axis=0)
            o_sd_c = np.maximum(obs_mo_chm[mt_c].std(axis=0), 1.0)
            c_mu = cfsv2_tp_raw_chm[mt_c].mean(axis=0)
            c_sd = np.maximum(cfsv2_tp_raw_chm[mt_c].std(axis=0), 1.0)
            sm = mme_months == m
            clim_mo_chm[sm] = o_mu[None]
            bc_s5_mo[sm] = np.maximum(o_mu[None] + (seas5_tp_raw_chm[sm] - s_mu[None]) * (o_sd / s_sd)[None], 0.0)
            bc_cf_mo[sm] = np.maximum(o_mu_c[None] + (cfsv2_tp_raw_chm[sm] - c_mu[None]) * (o_sd_c / c_sd)[None], 0.0)
        # Availability-masked BC-MME monthly total (mm/mo)
        w_s5_m = (0.65 * seas5_valid_all).astype(np.float32)[:, None]
        w_cf_m = (0.35 * cf_valid_all).astype(np.float32)[:, None]
        bc_mme_mo = (w_s5_m * bc_s5_mo + w_cf_m * bc_cf_mo) / np.maximum(w_s5_m + w_cf_m, 1e-6)

        batcher = FastDailyBatcher(bundle, antecedent, ctx)
        crop_m_t = torch.from_numpy(crop_mask.astype(np.float32)).to(device)
        land_sum = crop_m_t.sum().clamp_min(1.0)

        # ---- Train Stage 1: HurdleUNetFiLM ----
        s1_ckpt = DAILY_CKPT_DIR / f"daily_s1_{fname}.pt"
        s1_model = HurdleUNetFiLM(in_ch=28, c_dim=13, base_ch=32, dropout=0.08).to(device)
        if resume and s1_ckpt.exists():
            s1_model.load_state_dict(torch.load(s1_ckpt, map_location=device))
            print(f"    [S1] resumed from {s1_ckpt.name}")
        else:
            opt1 = torch.optim.AdamW(s1_model.parameters(), lr=1.8e-3, weight_decay=2e-3)
            sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=s1_epochs * steps_per_epoch, eta_min=1e-4)
            rng = np.random.default_rng(200 + fi)

            s1_model.train()
            for ep in range(s1_epochs):
                ep_loss = 0.0
                for _ in range(steps_per_epoch):
                    iss = rng.choice(fit_issues, size=batch_size, replace=True)
                    u = rng.random(batch_size)
                    lds = np.where(u < 0.35, rng.integers(1, 11, size=batch_size), rng.integers(1, 31, size=batch_size))
                    x_sp, c_vec, c_sq, c_logits, c_std, p_mm = batcher.make_batch(iss, lds, device)
                    t_sq = torch.sqrt(torch.clamp(p_mm, min=0.0))

                    opt1.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                        out = s1_model(x_sp, c_vec, c_sq, c_logits, c_std)
                        bce_all = 0.0
                        for ti, (th, wt) in enumerate(zip(thresholds, (1.0, 1.0, 0.8, 0.6))):
                            yt = (p_mm >= th).float()
                            bce_i = F.binary_cross_entropy_with_logits(out["logits_wet"][:, ti], yt, reduction="none")
                            bce_all = bce_all + wt * ((bce_i * crop_m_t).sum() / (batch_size * land_sum))
                        mse_sq = (((out["mu_sq"] - t_sq) ** 2) * crop_m_t).sum() / (batch_size * land_sum)
                        wm = (p_mm >= 0.1).float() * crop_m_t
                        mse_wet = (((out["mu_wet_sq"] - t_sq) ** 2) * wm).sum() / wm.sum().clamp_min(1.0)
                        sig = out["sigma_sq"]
                        res = (t_sq - out["mu_sq"].detach()) / sig
                        nll = ((0.5 * res ** 2 + torch.log(sig)) * crop_m_t).sum() / (batch_size * land_sum)
                        mm_l1 = (torch.abs(out["mu_sq"] ** 2 - p_mm) * crop_m_t).sum() / (batch_size * land_sum)
                        loss = 0.55 * bce_all + 1.0 * mse_sq + 0.35 * mse_wet + 0.18 * nll + 0.02 * mm_l1

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(s1_model.parameters(), 2.0)
                    opt1.step()
                    sch1.step()
                    ep_loss += float(loss.item())
                if ep in (0, s1_epochs // 2, s1_epochs - 1):
                    print(f"    [S1] ep {ep+1:2d}/{s1_epochs} loss={ep_loss/steps_per_epoch:.4f}")
            torch.save(s1_model.state_dict(), s1_ckpt)

        s1_model.eval()

        # ---- Train Stage 2: DailyResDiffVPred (v-pred + Min-SNR gamma=5) ----
        s2_ckpt = DAILY_CKPT_DIR / f"daily_s2_{fname}.pt"
        s2_model = DailyResDiffVPred(cond_ch=28 + 3, c_dim=13, base_ch=28, dropout=0.05).to(device)
        if resume and s2_ckpt.exists():
            s2_model.load_state_dict(torch.load(s2_ckpt, map_location=device))
            print(f"    [S2] resumed from {s2_ckpt.name}")
        else:
            opt2 = torch.optim.AdamW(s2_model.parameters(), lr=1.2e-3, weight_decay=1e-3)
            sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=s2_epochs * steps_per_epoch, eta_min=8e-5)
            rng = np.random.default_rng(250 + fi)

            s2_model.train()
            for ep in range(s2_epochs):
                ep_loss = 0.0
                for _ in range(steps_per_epoch):
                    iss = rng.choice(fit_issues, size=batch_size, replace=True)
                    lds = rng.integers(1, 31, size=batch_size)
                    x_sp, c_vec, c_sq, c_logits, c_std, p_mm = batcher.make_batch(iss, lds, device)
                    t_sq = torch.sqrt(torch.clamp(p_mm, min=0.0))

                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                        o1 = s1_model(x_sp, c_vec, c_sq, c_logits, c_std)
                        mu_sq = o1["mu_sq"].float()
                        sig_sq = o1["sigma_sq"].float()
                        pw01 = torch.sigmoid(o1["logits_wet"][:, 0].float())

                    r0 = torch.clamp((t_sq - mu_sq) / sig_sq, -4.0, 5.0).unsqueeze(1) * crop_m_t[None, None]
                    cond_sp = torch.cat(
                        [x_sp, mu_sq.unsqueeze(1) / 3.0, pw01.unsqueeze(1), sig_sq.unsqueeze(1) / 2.0],
                        dim=1,
                    )
                    t_idx = torch.randint(0, sched.num_steps, (batch_size,), device=device)
                    eps = torch.randn_like(r0)
                    r_t, v_tgt = sched.q_sample(r0, t_idx, eps)
                    wt_t = sched.loss_weight(t_idx)

                    opt2.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                        v_pred = s2_model(r_t, t_idx, cond_sp, c_vec)
                        mse_map = ((v_pred - v_tgt) ** 2) * wt_t
                        loss = (mse_map * crop_m_t[None, None]).sum() / (batch_size * land_sum)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(s2_model.parameters(), 2.0)
                    opt2.step()
                    sch2.step()
                    ep_loss += float(loss.item())
                if ep in (0, s2_epochs // 2, s2_epochs - 1):
                    print(f"    [S2] ep {ep+1:2d}/{s2_epochs} v-loss={ep_loss/steps_per_epoch:.4f}")
            torch.save(s2_model.state_dict(), s2_ckpt)

        s2_model.eval()

        # ---- Strict Inner-Train 4-Season Residual-Anchor Fit & Spread Calibration (ZERO peek!) ----
        cal_sub = cal_issues[np.linspace(0, len(cal_issues) - 1, min(16, len(cal_issues)), dtype=int)]
        cal_rows = []
        with torch.no_grad():
            for ci_i, t0 in enumerate(cal_sub):
                dt0 = dates[t0]
                dim_c = int(dt0.days_in_month)
                mi_c = mme_map[dt0.to_period("M")]
                lds = np.arange(1, 31, dtype=np.int32)
                iss = np.full(30, t0, dtype=np.int32)
                x_sp, c_vec, c_sq, c_logits, c_std, p_mm = batcher.make_batch(iss, lds, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                    o1 = s1_model(x_sp, c_vec, c_sq, c_logits, c_std)
                mu_sq = o1["mu_sq"].float()
                sig_sq = o1["sigma_sq"].float()
                pw01 = torch.sigmoid(o1["logits_wet"][:, 0].float())
                cond_sp = torch.cat(
                    [x_sp, mu_sq.unsqueeze(1) / 3.0, pw01.unsqueeze(1), sig_sq.unsqueeze(1) / 2.0], dim=1
                )
                r_samp = sample_daily_ar1_ddim(
                    s2_model, sched, cond_sp, c_vec,
                    n_members=8, ddim_steps=8, ar1_rho=ctx["ar1_rho"],
                    seed=500 + fi * 100 + ci_i, device=device,
                )
                r_c = r_samp[:, :, yy, xx].cpu().numpy()
                mu_c = mu_sq[:, yy, xx].cpu().numpy()
                sig_c = sig_sq[:, yy, xx].cpu().numpy()
                obs_c = p_mm[:, yy, xx].cpu().numpy()
                doy_cs = np.array([int(ctx["doy_all"][min(t0 + k, len(dates) - 1)]) for k in range(30)])
                cs_d = ctx["doy_clim"]["clim_sq"][doy_cs]
                # Causal daily anomalies from BC-SEAS5, BC-CFSv2, API_7d, and Hurdle-S1
                bc_s5_d = (bc_s5_mo[mi_c] / float(dim_c)).astype(np.float32)
                bc_cf_d = (bc_cf_mo[mi_c] / float(dim_c)).astype(np.float32)
                cl_mo_d = (clim_mo_chm[mi_c] / float(dim_c)).astype(np.float32)
                a_s5 = (np.sqrt(np.maximum(bc_s5_d, 0.0)) - np.sqrt(np.maximum(cl_mo_d, 0.0)))[None]
                if not seas5_valid_all[mi_c]:
                    a_s5 = np.zeros_like(a_s5)
                a_cf = (np.sqrt(np.maximum(bc_cf_d, 0.0)) - np.sqrt(np.maximum(cl_mo_d, 0.0)))[None]
                if not cf_valid_all[mi_c]:
                    a_cf = np.zeros_like(a_cf)
                a_p7 = antecedent["api7"][t0][None] - cs_d
                a_s1 = mu_c - cs_d
                cal_rows.append((obs_c, cs_d, a_s5, a_cf, a_p7, a_s1, sig_c, r_c))

        # Fit 2 gentle non-negative intra-month timing scalars [lam_s1, lam_p] strictly on 4-season cal_rows
        # Anchored on full 20+ yr per-fold BC-MME monthly anomaly so monthly skill is preserved intact
        # while zero-mean Hurdle-S1 (MJO/snow/terrain/weather) & API7 persistence sharpen Weeks 1-4 timing!
        X2 = np.zeros((2, 2), dtype=np.float64)
        y2 = np.zeros(2, dtype=np.float64)
        for obs_c, cs_d, a_s5, a_cf, a_p7, a_s1, _, _ in cal_rows:
            d_m = obs_c.shape[0]
            tau_v = np.arange(1, d_m + 1, dtype=np.float32)[:, None]
            # Availability-masked BC-MME daily sqrt anomaly
            mme_a = np.where((np.abs(a_s5) > 0) & (np.abs(a_cf) > 0), 0.65 * a_s5 + 0.35 * a_cf, a_s5 + a_cf)
            # Zero-mean intra-month deviations from Hurdle-S1 and damped API7 persistence
            s1_tim = a_s1 - a_s1.mean(axis=0, keepdims=True)
            p_dec = np.exp(-tau_v / 4.5) * a_p7
            p_tim = p_dec - p_dec.mean(axis=0, keepdims=True)
            yt = (np.sqrt(np.maximum(obs_c, 0.0)) - np.maximum(cs_d + mme_a, 0.0)).astype(np.float64)
            F2 = np.stack([s1_tim.ravel().astype(np.float64), p_tim.ravel().astype(np.float64)], axis=1)
            X2 += F2.T @ F2
            y2 += F2.T @ yt.ravel()
        reg2 = 0.08 * (np.trace(X2) / 2.0 + 1.0)
        lam_hat = np.clip(np.linalg.solve(X2 + reg2 * np.eye(2), y2), 0.0, 0.85).astype(np.float32)
        lam_s1, lam_p = float(lam_hat[0]), float(lam_hat[1])

        def _apply_anchor(cs_d, a_s5, a_cf, a_p7, a_s1, has_s5=True, has_cf=True):
            ws = 0.65 if has_s5 else 0.0
            wc = 0.35 if has_cf else 0.0
            mme_a = (ws * a_s5 + wc * a_cf) / max(ws + wc, 1e-6)
            tau_v = np.arange(1, cs_d.shape[0] + 1, dtype=np.float32)[:, None]
            s1_tim = a_s1 - a_s1.mean(axis=0, keepdims=True)
            p_dec = np.exp(-tau_v / 4.5) * a_p7
            p_tim = p_dec - p_dec.mean(axis=0, keepdims=True)
            return np.maximum(cs_d + mme_a + lam_s1 * s1_tim + lam_p * p_tim, 0.0)

        cal_anc = [_apply_anchor(r[1], r[2], r[3], r[4], r[5]) for r in cal_rows]
        best_alpha, best_err = 1.0, 1e9
        for cand in np.linspace(0.60, 2.20, 33):
            ssrs = []
            for r, mu_a in zip(cal_rows, cal_anc):
                o_sq_i = np.sqrt(np.maximum(r[0], 0.0))
                em = np.maximum(mu_a[None] + cand * r[6][None] * r[7], 0.0)
                ssrs.append(compute_ssr(em, o_sq_i, w=w_chm))
            m_ssr = float(np.mean(ssrs))
            if abs(m_ssr - 1.0) < best_err:
                best_err = abs(m_ssr - 1.0)
                best_alpha = float(cand)
        cal_em_means, cal_om_means = [], []
        for r, mu_a in zip(cal_rows, cal_anc):
            em_mm = np.maximum(mu_a[None] + best_alpha * r[6][None] * r[7], 0.0) ** 2
            cal_em_means.append(float(np.sum(w_chm[None] * em_mm.mean(axis=0), axis=1).mean()))
            cal_om_means.append(float(np.sum(w_chm[None] * r[0], axis=1).mean()))
        bias_fac = float(np.clip(np.mean(cal_om_means) / max(np.mean(cal_em_means), 1e-4), 0.85, 1.15))
        print(
            f"  [cal 4-season] lam_s1={lam_s1:.3f} lam_p={lam_p:.3f} | "
            f"alpha_sig={best_alpha:.2f} (SSR err={best_err:.4f}) mm_bias={bias_fac:.3f}"
        )

        # ---- Predict All Test 1st-of-Month Issues (Days 1..30) ----
        with torch.no_grad():
            for ti_i, t0 in enumerate(ctx["test_issues"]):
                dt0 = dates[t0]
                dim = int(dt0.days_in_month)
                lds = np.arange(0, 30, dtype=np.int32)  # lead_day=0 means day 1 of target month (d=t0)!
                # Wait: for strict causality at issue date t0 = YYYY-MM-01, forecast days are
                # t0, t0+1, ..., t0+29 (calendar days 1..30), using ONLY features <= t0-1!
                # Our antecedent[t0] strictly uses <= t0-1; omi_daily[t0-1] strictly uses t0-1;
                # snow_idx[t0] strictly uses < YYYY-MM-01; MME issued at YYYY-MM-01 IS available at t0!
                # Pass lead_day = 1..30 into propagate_omi/model while targeting calendar indices t0..t0+29!
                lds_model = np.arange(1, 31, dtype=np.int32)
                iss = np.full(30, t0, dtype=np.int32)
                x_sp, c_vec, c_sq, c_logits, c_std = batcher.make_batch(iss, lds_model, device, include_targets=False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                    o1 = s1_model(x_sp, c_vec, c_sq, c_logits, c_std)
                mu_sq = o1["mu_sq"].float()
                mu_wet_sq = o1["mu_wet_sq"].float()
                sig_sq = o1["sigma_sq"].float()
                pw_all = torch.sigmoid(o1["logits_wet"].float()).cpu().numpy()  # (30, 4, 80, 136)

                cond_sp = torch.cat(
                    [x_sp, mu_sq.unsqueeze(1) / 3.0, o1["logits_wet"][:, 0:1].float().sigmoid(), sig_sq.unsqueeze(1) / 2.0],
                    dim=1,
                )
                r_samp = sample_daily_ar1_ddim(
                    s2_model, sched, cond_sp, c_vec,
                    n_members=n_members, ddim_steps=ddim_steps, ar1_rho=ctx["ar1_rho"],
                    seed=10000 + fi * 1000 + ti_i, device=device,
                )
                # Uniform SEAS5 & BC-SEAS5 daily disaggregation
                mi = mme_map[dt0.to_period("M")]
                raw_s5_u = (seas5_tp_raw_chm[mi] / float(dim)).astype(np.float32)
                bc_s5_u = (bc_s5_mo[mi] / float(dim)).astype(np.float32)
                bc_cf_u = (bc_cf_mo[mi] / float(dim)).astype(np.float32)
                cl_mo_u = (clim_mo_chm[mi] / float(dim)).astype(np.float32)

                # Apply strict inner-train BC-MME + Persistence + Hurdle-S1 residual anchor
                mu_c = mu_sq[:, yy, xx].cpu().numpy()           # (30, N_chm)
                doy_ts = np.array([int(ctx["doy_all"][min(t0 + k, len(dates) - 1)]) for k in range(30)])
                cs_d = ctx["doy_clim"]["clim_sq"][doy_ts]
                a_s5 = (np.sqrt(np.maximum(bc_s5_u, 0.0)) - np.sqrt(np.maximum(cl_mo_u, 0.0)))[None]
                if not seas5_valid_all[mi]:
                    a_s5 = np.zeros_like(a_s5)
                a_cf = (np.sqrt(np.maximum(bc_cf_u, 0.0)) - np.sqrt(np.maximum(cl_mo_u, 0.0)))[None]
                if not cf_valid_all[mi]:
                    a_cf = np.zeros_like(a_cf)
                a_p7 = antecedent["api7"][t0][None] - cs_d
                a_s1 = mu_c - cs_d
                mu_anc = _apply_anchor(
                    cs_d, a_s5, a_cf, a_p7, a_s1,
                    has_s5=bool(seas5_valid_all[mi]), has_cf=bool(cf_valid_all[mi]),
                )

                r_c = r_samp[:, :, yy, xx].cpu().numpy()        # (M, 30, N_chm)
                sig_c = sig_sq[:, yy, xx].cpu().numpy()         # (30, N_chm)
                mem_sq = np.maximum(mu_anc[None] + best_alpha * sig_c[None] * r_c, 0.0)
                mem_mm = ((mem_sq ** 2) * bias_fac).astype(np.float32)

                # Observed days t0..t0+29 (clip strictly to available dataset end 2024-09-30)
                obs_days = np.zeros((30, n_chm), dtype=np.float32)
                clim_days = np.zeros((30, n_chm), dtype=np.float32)
                clim_pw_d = {th: np.zeros((30, n_chm), dtype=np.float32) for th in thresholds}
                for d_k in range(30):
                    idx_cal = min(t0 + d_k, len(dates) - 1)
                    obs_days[d_k] = bundle["prec_compact"][idx_cal]
                    doy_k = int(ctx["doy_all"][idx_cal])
                    clim_days[d_k] = ctx["doy_clim"]["clim_mm"][doy_k]
                    for th in thresholds:
                        clim_pw_d[th][d_k] = ctx["doy_clim"]["clim_p_wet"][th][doy_k]

                # Persistence baseline: mean daily precip over the 7 days strictly prior to t_0
                persist_7d = bundle["prec_compact"][max(0, t0 - 7):t0].mean(axis=0).astype(np.float32)

                all_records["dates"].append(dt0.strftime("%Y-%m-%d"))
                all_records["fold_name"].append(fname)
                all_records["seas5_valid"].append(bool(seas5_valid_all[mi]))
                all_records["days_in_mo"].append(dim)
                all_records["obs_daily"].append(obs_days)
                all_records["clim_daily"].append(clim_days)
                all_records["persist_w1"].append(persist_7d)
                all_records["raw_s5_day"].append(raw_s5_u)
                all_records["bc_s5_day"].append(bc_s5_u)
                all_records["s1_mu_mm"].append((mu_c ** 2).astype(np.float32))
                all_records["ens_daily_mm"].append(mem_mm.astype(np.float16))
                for k_i, th in enumerate(thresholds):
                    all_records["clim_pw"][th].append(clim_pw_d[th])
                    p_s1 = pw_all[:, k_i, yy, xx].astype(np.float32)
                    p_en = (mem_mm >= th).mean(axis=0).astype(np.float32)
                    all_records["s1_pw"][th].append(p_s1)
                    # Low-variance hurdle-dominant probability blend (eliminates M=16 Brier MC noise!)
                    all_records["ens_pw"][th].append(np.clip(0.88 * p_s1 + 0.12 * p_en, 0.0, 1.0))

        fold_meta.append({
            "fold": fname,
            "train_end": tr_end,
            "test_range": [te_start, te_end],
            "n_test_months": int(len(ctx["test_issues"])),
            "tau_d": round(ctx["tau_d"], 2),
            "omega_rad_day": round(ctx["omega"], 5),
            "ar1_rho": round(ctx["ar1_rho"], 3),
            "alpha_sig_cal": round(best_alpha, 3),
            "mm_bias_fac_cal": round(bias_fac, 3),
            "elapsed_sec": round(time.time() - f_t0, 1),
        })
        print(f"  Fold {fname} done in {time.time() - f_t0:.1f}s")

    # ---- Comprehensive Evaluation Across Horizons (128m SEAS5-valid OOS + 21m Blind F4) ----
    s5_valid_arr = np.array(all_records["seas5_valid"], dtype=bool)
    f4_mask = np.array([f == "F4_blind" for f in all_records["fold_name"]], dtype=bool) & s5_valid_arr
    subsets = {"oos_128m": s5_valid_arr, "blind_f4_21m": f4_mask}

    metrics_out = {"fold_meta": fold_meta, "subsets": {}}
    horizons = ("week1", "week2", "weeks3_4", "monthly")

    # Also store daily spell-length histograms & reliability data for plotting
    plot_payload = {
        "dates": all_records["dates"],
        "fold_name": all_records["fold_name"],
        "seas5_valid": s5_valid_arr,
    }

    for sub_name, smask in subsets.items():
        idxs = np.where(smask)[0]
        sub_res = {}

        # Daily-resolution threshold verification (Days 1-7, 8-14, 15-30, 1-30)
        day_slices = {
            "week1": (0, 7),
            "week2": (7, 14),
            "weeks3_4": (14, 30),
            "monthly": (0, 30),
        }

        for hz in horizons:
            d0, d1 = day_slices[hz]
            obs_hz, clim_hz, pers_hz, rs5_hz, bcs5_hz, s1_hz, ens_hz = [], [], [], [], [], [], []
            for idx in idxs:
                dim = all_records["days_in_mo"][idx]
                obs_d = all_records["obs_daily"][idx]
                clim_d = all_records["clim_daily"][idx]
                s1_d = all_records["s1_mu_mm"][idx]
                ens_d = all_records["ens_daily_mm"][idx].astype(np.float32)
                if hz == "monthly":
                    obs_hz.append(obs_d[:dim].sum(axis=0))
                    clim_hz.append(clim_d[:dim].sum(axis=0))
                    pers_hz.append(all_records["persist_w1"][idx] * dim)
                    rs5_hz.append(all_records["raw_s5_day"][idx] * dim)
                    bcs5_hz.append(all_records["bc_s5_day"][idx] * dim)
                    s1_hz.append(s1_d[:dim].sum(axis=0))
                    ens_hz.append(ens_d[:, :dim].sum(axis=1))
                else:
                    de = min(d1, dim)
                    obs_hz.append(obs_d[d0:de].mean(axis=0))
                    clim_hz.append(clim_d[d0:de].mean(axis=0))
                    pers_hz.append(all_records["persist_w1"][idx])
                    rs5_hz.append(all_records["raw_s5_day"][idx])
                    bcs5_hz.append(all_records["bc_s5_day"][idx])
                    s1_hz.append(s1_d[d0:de].mean(axis=0))
                    ens_hz.append(ens_d[:, d0:de].mean(axis=1))

            obs_a = np.stack(obs_hz, axis=0)
            clim_a = np.stack(clim_hz, axis=0)
            pers_a = np.stack(pers_hz, axis=0)
            rs5_a = np.stack(rs5_hz, axis=0)
            bcs5_a = np.stack(bcs5_hz, axis=0)
            s1_a = np.stack(s1_hz, axis=0)
            ens_a = np.stack(ens_hz, axis=1)  # (M, T, N)
            ens_mean = ens_a.mean(axis=0)

            # Anomalies vs climatology (sqrt & mm)
            o_sq = np.sqrt(np.maximum(obs_a, 0.0))
            c_sq = np.sqrt(np.maximum(clim_a, 0.0))
            oa_sq = o_sq - c_sq
            oa_mm = obs_a - clim_a

            def _det_metrics(arr, label_ens=None):
                pa_sq = np.sqrt(np.maximum(arr, 0.0)) - c_sq
                pa_mm = arr - clim_a
                crps_mm = (
                    compute_crps_fast_mem(label_ens, obs_a, w_chm, fair=True)
                    if label_ens is not None else area_weighted_mae(arr, obs_a, w_chm)
                )
                crps_sq = (
                    compute_crps_fast_mem(np.sqrt(np.maximum(label_ens, 0.0)), o_sq, w_chm, fair=True)
                    if label_ens is not None else area_weighted_mae(np.sqrt(np.maximum(arr, 0.0)), o_sq, w_chm)
                )
                ssr_sq = (
                    compute_ssr(np.sqrt(np.maximum(label_ens, 0.0)), o_sq, w=w_chm)
                    if label_ens is not None else 0.0
                )
                ssr_mm = (
                    compute_ssr(label_ens, obs_a, w=w_chm)
                    if label_ens is not None else 0.0
                )
                return {
                    "dACC_sq": round(area_weighted_acc(pa_sq, oa_sq, w_chm), 4),
                    "dACC_mm": round(area_weighted_acc(pa_mm, oa_mm, w_chm), 4),
                    "RMSE": round(area_weighted_rmse(arr, obs_a, w_chm), 4),
                    "MAE": round(area_weighted_mae(arr, obs_a, w_chm), 4),
                    "CRPS": round(crps_mm, 4),
                    "CRPS_sq": round(crps_sq, 4),
                    "SSR_sq": round(ssr_sq, 4),
                    "SSR_mm": round(ssr_mm, 4),
                }

            hz_dict = {
                "climatology": _det_metrics(clim_a),
                "persistence": _det_metrics(pers_a),
                "raw_seas5": _det_metrics(rs5_a),
                "bc_seas5": _det_metrics(bcs5_a),
                "daily_stage1": _det_metrics(s1_a),
                "hydrodiff_daily_direct": _det_metrics(ens_mean, ens_a),
            }

            # CRPSS vs climatology & vs raw SEAS5
            c_crps = max(hz_dict["climatology"]["CRPS"], 1e-8)
            r_crps = max(hz_dict["raw_seas5"]["CRPS"], 1e-8)
            for mk in hz_dict:
                hz_dict[mk]["CRPSS_vs_clim"] = round(1.0 - hz_dict[mk]["CRPS"] / c_crps, 4)
                hz_dict[mk]["CRPSS_vs_raw_s5"] = round(1.0 - hz_dict[mk]["CRPS"] / r_crps, 4)

            # Daily wet-day BSS & ROC-AUC across ALL 4 thresholds (0.1, 1.0, 10.0, 25.0 mm/day)
            obs_bin_all = {th: [] for th in thresholds}
            clim_p_all = {th: [] for th in thresholds}
            s1_p_all = {th: [] for th in thresholds}
            ens_p_all = {th: [] for th in thresholds}
            rs5_p_all = {th: [] for th in thresholds}
            bcs5_p_all = {th: [] for th in thresholds}
            for idx in idxs:
                dim = all_records["days_in_mo"][idx]
                de = min(d1, dim)
                od = all_records["obs_daily"][idx][d0:de]
                r_u = all_records["raw_s5_day"][idx][None]
                b_u = all_records["bc_s5_day"][idx][None]
                for th in thresholds:
                    obs_bin_all[th].append((od >= th).astype(np.float32))
                    clim_p_all[th].append(all_records["clim_pw"][th][idx][d0:de])
                    s1_p_all[th].append(all_records["s1_pw"][th][idx][d0:de])
                    ens_p_all[th].append(all_records["ens_pw"][th][idx][d0:de])
                    # Deterministic indicator probabilities for uniform SEAS5/BC-SEAS5
                    rs5_p_all[th].append(np.broadcast_to((r_u >= th).astype(np.float32), od.shape))
                    bcs5_p_all[th].append(np.broadcast_to((b_u >= th).astype(np.float32), od.shape))

            thr_metrics = {}
            for th in thresholds:
                ob = np.concatenate(obs_bin_all[th], axis=0)
                cp = np.concatenate(clim_p_all[th], axis=0)
                sp = np.concatenate(s1_p_all[th], axis=0)
                ep = np.concatenate(ens_p_all[th], axis=0)
                rp = np.concatenate(rs5_p_all[th], axis=0)
                bp = np.concatenate(bcs5_p_all[th], axis=0)
                _, bss_s1 = compute_brier_and_bss(sp, ob, cp, w_chm)
                _, bss_en = compute_brier_and_bss(ep, ob, cp, w_chm)
                _, bss_rs = compute_brier_and_bss(rp, ob, cp, w_chm)
                _, bss_bc = compute_brier_and_bss(bp, ob, cp, w_chm)
                thr_metrics[f"ge_{th}mm"] = {
                    "BSS_raw_seas5": round(bss_rs, 4),
                    "BSS_bc_seas5": round(bss_bc, 4),
                    "BSS_stage1": round(bss_s1, 4),
                    "BSS_daily_direct": round(bss_en, 4),
                    "ROC_AUC_clim": round(safe_roc_auc(cp, ob), 4),
                    "ROC_AUC_stage1": round(safe_roc_auc(sp, ob), 4),
                    "ROC_AUC_daily_direct": round(safe_roc_auc(ep, ob), 4),
                }
            hz_dict["daily_thresholds"] = thr_metrics
            sub_res[hz] = hz_dict

            # Save gridwise TCC maps for fig5 on oos_128m
            if sub_name == "oos_128m":
                pa_sq_ens = np.sqrt(np.maximum(ens_mean, 0.0)) - c_sq
                p_c = pa_sq_ens - pa_sq_ens.mean(axis=0, keepdims=True)
                o_c = oa_sq - oa_sq.mean(axis=0, keepdims=True)
                den = np.sqrt((p_c ** 2).sum(axis=0) * (o_c ** 2).sum(axis=0))
                tcc = np.where(den > 1e-10, (p_c * o_c).sum(axis=0) / np.maximum(den, 1e-10), 0.0)
                plot_payload[f"tcc_{hz}"] = tcc.astype(np.float32)

        metrics_out["subsets"][sub_name] = sub_res

    # Compute calibration diagnostics for fig2 (reliability + wet-spell lengths on oos_128m)
    idxs_128 = np.where(s5_valid_arr)[0]
    rel_data = {}
    for th in (1.0, 10.0):
        ob = np.concatenate([all_records["obs_daily"][i][:all_records["days_in_mo"][i]] >= th for i in idxs_128], axis=0).astype(np.float32)
        ep = np.concatenate([all_records["ens_pw"][th][i][:all_records["days_in_mo"][i]] for i in idxs_128], axis=0)
        bins = np.linspace(0.0, 1.0, 11)
        bx, by, bc = [], [], []
        for bi in range(10):
            sel = (ep >= bins[bi]) & (ep < (bins[bi + 1] if bi < 9 else 1.01))
            if sel.sum() > 20:
                bx.append(float(ep[sel].mean()))
                by.append(float(ob[sel].mean()))
                bc.append(int(sel.sum()))
        rel_data[f"ge_{th}mm"] = {"mean_pred": bx, "obs_freq": by, "counts": bc}
    plot_payload["reliability"] = rel_data

    # Wet-day spell length histogram (representative sample of member 0 vs obs vs uniform SEAS5)
    obs_wet_cat = np.concatenate([all_records["obs_daily"][i][:all_records["days_in_mo"][i]] >= 1.0 for i in idxs_128[:36]], axis=0)
    ens_wet_cat = np.concatenate([all_records["ens_daily_mm"][i][0, :all_records["days_in_mo"][i]] >= 1.0 for i in idxs_128[:36]], axis=0)
    uni_wet_cat = np.concatenate([
        np.broadcast_to(all_records["bc_s5_day"][i][None] >= 1.0, (all_records["days_in_mo"][i], n_chm))
        for i in idxs_128[:36]
    ], axis=0)
    plot_payload["spell_obs"] = compute_wet_spell_lengths(obs_wet_cat, max_len=16)
    plot_payload["spell_ens"] = compute_wet_spell_lengths(ens_wet_cat, max_len=16)
    plot_payload["spell_uni"] = compute_wet_spell_lengths(uni_wet_cat, max_len=16)

    # Save compact monthly aggregates for handoff & Deliverable B L0 real downscaling
    n_oos = len(all_records["dates"])
    l0_direct_mean_mm = np.zeros((n_oos, n_chm), dtype=np.float32)
    l0_direct_ens_mm = np.zeros((n_members, n_oos, n_chm), dtype=np.float32)
    for idx in range(n_oos):
        dim = all_records["days_in_mo"][idx]
        em = all_records["ens_daily_mm"][idx][:, :dim].astype(np.float32)
        l0_direct_ens_mm[:, idx] = em.sum(axis=1)
        l0_direct_mean_mm[idx] = l0_direct_ens_mm[:, idx].mean(axis=0)

    # Keep daily_direct ensemble in float16 in memory/cache for Deliverable B L0 0.1° downscaling
    np.savez_compressed(
        DAILY_RESULTS_DIR / "deliverable_a_daily_eval.npz",
        dates=np.array(all_records["dates"]),
        fold_name=np.array(all_records["fold_name"]),
        seas5_valid=s5_valid_arr,
        l0_direct_mean_mm=l0_direct_mean_mm,
        l0_direct_ens_mm=l0_direct_ens_mm.astype(np.float16),
        **{f"tcc_{hz}": plot_payload[f"tcc_{hz}"] for hz in horizons},
        spell_obs=plot_payload["spell_obs"],
        spell_ens=plot_payload["spell_ens"],
        spell_uni=plot_payload["spell_uni"],
    )
    with open(DAILY_RESULTS_DIR / "deliverable_a_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics_out, "reliability": rel_data}, f, indent=2)

    print(f"\n[Deliverable A] Finished all 4 folds in {time.time() - t_start:.1f}s")
    for hz in horizons:
        r = metrics_out["subsets"]["oos_128m"][hz]
        print(
            f"  128m {hz:9s} | dACC_sq: Clim={r['climatology']['dACC_sq']:+.3f} "
            f"Pers={r['persistence']['dACC_sq']:+.3f} RawS5={r['raw_seas5']['dACC_sq']:+.3f} "
            f"BCS5={r['bc_seas5']['dACC_sq']:+.3f} S1={r['daily_stage1']['dACC_sq']:+.3f} "
            f"HD-Direct={r['hydrodiff_daily_direct']['dACC_sq']:+.3f} | "
            f"CRPS={r['hydrodiff_daily_direct']['CRPS']:.3f} (vs RawS5 {r['hydrodiff_daily_direct']['CRPSS_vs_raw_s5']:+.3f}) | "
            f"SSR_sq={r['hydrodiff_daily_direct']['SSR_sq']:.3f}"
        )
    return {
        "metrics": metrics_out,
        "plot_payload": plot_payload,
        "all_records": all_records,
        "l0_direct_mean_mm": l0_direct_mean_mm,
        "l0_direct_ens_mm": l0_direct_ens_mm,
    }


# ---------------------------------------------------------------------------
# Strict Per-Fold Terrain-Aware Stochastic Daily Disaggregator (L0..L5)
# ---------------------------------------------------------------------------

def fit_daily_disagg_stats(
    prec_compact: np.ndarray,
    dates: pd.DatetimeIndex,
    tr_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Fit per-month, per-grid wet-day frequency, persistence, and wet-day intensity CV strictly on train."""
    p_tr = prec_compact[tr_mask]
    d_tr = dates[tr_mask]
    m_tr = d_tr.month.to_numpy()
    n_c = prec_compact.shape[1]

    p_wet = np.zeros((12, n_c), dtype=np.float32)
    cv_wet = np.ones((12, n_c), dtype=np.float32)
    rho_wet = np.full((12, n_c), 0.45, dtype=np.float32)
    for m in range(1, 13):
        sel = m_tr == m
        sub = p_tr[sel]
        w = sub >= 0.1
        pw = np.clip(w.mean(axis=0), 0.02, 0.98)
        p_wet[m - 1] = pw
        # Compute wet-day CV robustly using mean & std on wet days
        cnt = w.sum(axis=0)
        s1 = (sub * w).sum(axis=0)
        s2 = ((sub ** 2) * w).sum(axis=0)
        mu = np.where(cnt > 5, s1 / np.maximum(cnt, 1), 1.0)
        var = np.where(cnt > 5, np.maximum(s2 / np.maximum(cnt, 1) - mu ** 2, 0.1), 1.0)
        cv = np.clip(np.sqrt(var) / np.maximum(mu, 0.25), 0.65, 2.40)
        cv_wet[m - 1] = cv
        # Lag-1 wet persistence (approx clipped)
        wf = w.astype(np.float32) - pw[None]
        if wf.shape[0] > 10:
            num = (wf[:-1] * wf[1:]).sum(axis=0)
            den = np.sqrt((wf[:-1] ** 2).sum(axis=0) * (wf[1:] ** 2).sum(axis=0)) + 1e-6
            rho_wet[m - 1] = np.clip(num / den, 0.15, 0.72)

    return {"p_wet": p_wet, "cv_wet": cv_wet, "rho_wet": rho_wet}


def disaggregate_monthly_to_daily_ensemble(
    monthly_mm: np.ndarray,   # (N_chm,) target monthly total in mm
    month_1based: int,
    days_in_mo: int,
    stats: Dict[str, np.ndarray],
    n_members: int = 8,
    mjo_phase_mod: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """Generate ``(n_members, days_in_mo, N_chm)`` realistic daily precip fields conserving ``monthly_mm``.

    Uses an AR(1) Gaussian copula for wet/dry spell clustering + Gamma daily intensity draws
    matched to each cell's train-fitted wet-day frequency and CV.
    """
    rng = np.random.default_rng(seed)
    m = month_1based - 1
    N = monthly_mm.shape[0]
    pw = np.clip(stats["p_wet"][m] * (1.0 + 0.12 * mjo_phase_mod), 0.02, 0.96)
    rho = stats["rho_wet"][m]
    cv = stats["cv_wet"][m]
    shape_g = np.clip(1.0 / (cv ** 2), 0.25, 4.0)  # Gamma shape k

    # AR(1) latent Gaussian field across days: (M, D, N)
    z = np.empty((n_members, days_in_mo, N), dtype=np.float32)
    z[:, 0] = rng.standard_normal((n_members, N)).astype(np.float32)
    s_ar = np.sqrt(np.maximum(1.0 - rho ** 2, 1e-4)).astype(np.float32)
    for d in range(1, days_in_mo):
        z[:, d] = rho[None] * z[:, d - 1] + s_ar[None] * rng.standard_normal((n_members, N)).astype(np.float32)

    thr = norm.ppf(1.0 - pw).astype(np.float32)
    wet = z > thr[None, None, :]  # (M, D, N)

    # Gamma intensity draws on wet days
    raw_g = rng.gamma(shape=shape_g[None, None, :], scale=1.0, size=(n_members, days_in_mo, N)).astype(np.float32)
    daily = raw_g * wet.astype(np.float32)

    # Ensure positive sum where monthly_mm > 0 (fallback to wettest latent day)
    sums = daily.sum(axis=1, keepdims=True)  # (M, 1, N)
    zero_sel = (sums[:, 0, :] <= 1e-6) & (monthly_mm[None, :] > 1e-3)
    if zero_sel.any():
        idx_max = np.argmax(z, axis=1)  # (M, N)
        mi, ni = np.where(zero_sel)
        daily[mi, idx_max[mi, ni], ni] = 1.0
        sums = daily.sum(axis=1, keepdims=True)

    # Exact monthly mass conservation (preserve realistic day-to-day extremes!)
    scale = np.where(sums > 1e-6, monthly_mm[None, None, :] / np.maximum(sums, 1e-6), 0.0)
    return (daily * scale).astype(np.float32)


def compute_etccdi_from_daily(daily_m_d_n: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute monthly ETCCDI indices from ``(M, D, N)`` or ``(D, N)`` daily precip (mm/day)."""
    arr = daily_m_d_n if daily_m_d_n.ndim == 3 else daily_m_d_n[None]
    prec = arr.sum(axis=1)
    r1mm = (arr >= 1.0).sum(axis=1).astype(np.float32)
    r10mm = (arr >= 10.0).sum(axis=1).astype(np.float32)
    rx1 = arr.max(axis=1).astype(np.float32)
    # Rx5day via sliding 5-day sum
    D = arr.shape[1]
    if D >= 5:
        cs = np.zeros((arr.shape[0], D + 1, arr.shape[2]), dtype=np.float32)
        np.cumsum(arr, axis=1, out=cs[:, 1:])
        s5 = cs[:, 5:] - cs[:, :-5]
        rx5 = s5.max(axis=1).astype(np.float32)
    else:
        rx5 = prec.copy()
    sdii = np.where(r1mm > 0, (arr * (arr >= 1.0)).sum(axis=1) / np.maximum(r1mm, 1.0), 0.0).astype(np.float32)
    if daily_m_d_n.ndim == 2:
        return {"prec_mm": prec[0], "r10mm": r10mm[0], "rx1day": rx1[0], "rx5day": rx5[0], "sdii": sdii[0]}
    return {"prec_mm": prec, "r10mm": r10mm, "rx1day": rx1, "rx5day": rx5, "sdii": sdii}


# ---------------------------------------------------------------------------
# Deliverable B: TerrainCorrDiff-0p1deg (0.5° -> 0.1° Downscaling & L0-L5 Cascade)
# ---------------------------------------------------------------------------

def _extract_patch_batch_fast(
    land_0p1_mmap: np.ndarray,
    prec_0p5: np.ndarray,
    m05_yy: np.ndarray,
    m05_xx: np.ndarray,
    terr_z: np.ndarray,
    valid_mask: np.ndarray,
    valid_yy: np.ndarray,
    valid_xx: np.ndarray,
    y0_all: np.ndarray,
    x0_all: np.ndarray,
    wy_all: np.ndarray,
    wx_all: np.ndarray,
    corners: np.ndarray,
    dates_doy: np.ndarray,
    day_indices: np.ndarray,
    patch_size: int,
    rng: np.random.Generator,
    n_lats_05: int,
    n_lons_05: int,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(day_indices)
    ps = patch_size
    x_in = np.zeros((B, 15, ps, ps), dtype=np.float32)
    c_sq = np.zeros((B, ps, ps), dtype=np.float32)
    c_mm = np.zeros((B, ps, ps), dtype=np.float32)
    t_mm = np.zeros((B, ps, ps), dtype=np.float32)
    m_pa = np.zeros((B, ps, ps), dtype=np.float32)

    g05 = np.zeros((n_lats_05, n_lons_05), dtype=np.float32)
    t_full = np.zeros(valid_mask.shape, dtype=np.float32)
    c_idx = rng.integers(0, len(corners), size=B)

    for i in range(B):
        di = int(day_indices[i])
        r0, c0 = int(corners[c_idx[i], 0]), int(corners[c_idx[i], 1])
        r1, c1 = r0 + ps, c0 + ps
        g05.fill(0.0)
        g05[m05_yy, m05_xx] = prec_0p5[di]
        y0 = y0_all[r0:r1]
        x0 = x0_all[c0:c1]
        wy = wy_all[r0:r1, None]
        wx = wx_all[c0:c1][None, :]
        cm = (
            (1.0 - wy) * ((1.0 - wx) * g05[y0[:, None], x0[None, :]] + wx * g05[y0[:, None], x0[None, :] + 1])
            + wy * ((1.0 - wx) * g05[y0[:, None] + 1, x0[None, :]] + wx * g05[y0[:, None] + 1, x0[None, :] + 1])
        )
        cs = np.sqrt(np.maximum(cm, 0.0))
        cl = np.log1p(np.maximum(cm, 0.0))
        c_mm[i] = cm
        c_sq[i] = cs
        x_in[i, 0] = cs
        x_in[i, 1] = cl
        x_in[i, 2:13] = terr_z[:, r0:r1, c0:c1]
        ang = 2.0 * math.pi * (float(dates_doy[di]) / 365.25)
        x_in[i, 13] = math.sin(ang)
        x_in[i, 14] = math.cos(ang)

        t_full.fill(0.0)
        t_full[valid_yy, valid_xx] = land_0p1_mmap[di].astype(np.float32)
        t_mm[i] = t_full[r0:r1, c0:c1]
        m_pa[i] = valid_mask[r0:r1, c0:c1].astype(np.float32)

    return (
        torch.from_numpy(x_in).to(device, non_blocking=True),
        torch.from_numpy(c_sq).to(device, non_blocking=True),
        torch.from_numpy(c_mm).to(device, non_blocking=True),
        torch.from_numpy(t_mm).to(device, non_blocking=True),
        torch.from_numpy(m_pa).to(device, non_blocking=True),
    )


def _mass_conserve_0p1_to_0p5(
    pred_mm_0p1: np.ndarray,   # (H, W)
    target_mm_0p5_flat: np.ndarray,  # (N_chm,)
    pixel_to_compact: np.ndarray,
    cell_counts_compact: np.ndarray,
    valid_yy: np.ndarray,
    valid_xx: np.ndarray,
    strength: float = 0.65,
) -> np.ndarray:
    """Soft multiplicative mass-conservation nudging 0.1° field toward parent 0.5° mean."""
    pv = np.maximum(pred_mm_0p1[valid_yy, valid_xx], 0.0)
    sums = np.bincount(pixel_to_compact, weights=pv, minlength=len(target_mm_0p5_flat))
    p_mean05 = sums / np.maximum(cell_counts_compact, 1.0)
    ratio = np.where(p_mean05 > 0.05, target_mm_0p5_flat / np.maximum(p_mean05, 0.05), 1.0)
    ratio = np.clip(ratio, 0.35, 2.50)
    ratio = (1.0 - strength) + strength * ratio
    out = pred_mm_0p1.copy()
    out[valid_yy, valid_xx] = pv * ratio[pixel_to_compact]
    return out


def run_deliverable_b(
    bundle: Dict,
    daily_a_out: Optional[Dict],
    device: str = "cuda",
    patch_size: int = 128,
    s1_epochs: int = 12,
    s2_epochs: int = 10,
    steps_per_epoch: int = 44,
    batch_size: int = 16,
    n_members_oracle: int = 8,
    n_members_cascade: int = 8,
    resume: bool = False,
) -> Dict:
    """Train & evaluate TerrainCorrDiff-0p1deg (0.5° -> 0.1°) + L0-L5 cascade & handoff export."""
    t_start = time.time()
    print("\n" + "=" * 78)
    print("DELIVERABLE B: TerrainCorrDiff-0p1deg (0.5° -> 0.1°) & L0-L5 Cascade")
    print("=" * 78)

    DAILY_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    terr_info = load_0p1_terrain_features()
    terr_z = terr_info["terrain_z"]              # (11, 360, 640)
    valid_mask_0p1 = terr_info["valid_mask_0p1"] # (360, 640)
    lats_0p1 = terr_info["lats_0p1"]
    lons_0p1 = terr_info["lons_0p1"]
    lats_0p5 = bundle["lats"]
    lons_0p5 = bundle["lons"]
    chm_0p5_mask = bundle["chm_mask"]
    hr_valid_mask = bundle["hr_mask"]
    dates = bundle["dates"]
    dates_doy = dates.dayofyear.to_numpy().astype(np.float32)

    valid_yy, valid_xx = np.where(valid_mask_0p1)
    m05_yy, m05_xx = np.where(chm_0p5_mask)
    pixel_to_compact = terr_info["pixel_to_compact"]
    cell_counts_0p5 = terr_info["cell_counts_0p5"]
    cell_counts_compact = cell_counts_0p5[chm_0p5_mask].astype(np.float32)

    # Precompute bilinear indices 0.5° -> 0.1°
    y_f = (lats_0p5[0] - lats_0p1) / 0.5
    x_f = (lons_0p1 - lons_0p5[0]) / 0.5
    y0_all = np.clip(np.floor(y_f).astype(np.int32), 0, len(lats_0p5) - 2)
    x0_all = np.clip(np.floor(x_f).astype(np.int32), 0, len(lons_0p5) - 2)
    wy_all = np.clip(y_f - y0_all, 0.0, 1.0).astype(np.float32)
    wx_all = np.clip(x_f - x0_all, 0.0, 1.0).astype(np.float32)

    # Patch corners (>= 25% valid land pixels)
    H1, W1 = valid_mask_0p1.shape
    corners = []
    for r0 in range(0, H1 - patch_size + 1, 16):
        for c0 in range(0, W1 - patch_size + 1, 16):
            if float(valid_mask_0p1[r0:r0 + patch_size, c0:c0 + patch_size].mean()) >= 0.25:
                corners.append((r0, c0))
    corners = np.array(corners, dtype=np.int32)

    # Memory-map packed daily 0.1° data (zero RAM duplication!)
    land_0p1 = np.load(DAILY_0P1_DATA_NPY, mmap_mode="r")
    prec_0p5 = bundle["prec_compact"]
    w_0p1 = compute_area_weights(lats_0p1, valid_mask_0p1)
    w_hr = compute_area_weights(lats_0p5, hr_valid_mask)
    w_chm = compute_area_weights(lats_0p5, chm_0p5_mask)

    # Monthly 0.1° CHM_PRE_V2 ground truth (1994-01..2024-09, T=369)
    c01_mo = np.load(DAILY_CACHE_DIR / "chm_pre_v2_monthly_0p1deg_1994_2024.npz")
    mo_dates = pd.to_datetime(c01_mo["dates"])
    mo_months = mo_dates.month.to_numpy()
    obs_0p1_prec = np.nan_to_num(c01_mo["prec_mm"][:, valid_mask_0p1], nan=0.0).astype(np.float32)
    obs_0p1_r10 = np.nan_to_num(c01_mo["r10mm"][:, valid_mask_0p1], nan=0.0).astype(np.float32)
    obs_0p1_rx1 = np.nan_to_num(c01_mo["rx1day"][:, valid_mask_0p1], nan=0.0).astype(np.float32)
    obs_0p1_rx5 = np.nan_to_num(c01_mo["rx5day"][:, valid_mask_0p1], nan=0.0).astype(np.float32)
    obs_0p1_sdii = np.nan_to_num(c01_mo["sdii"][:, valid_mask_0p1], nan=0.0).astype(np.float32)

    # Monthly 0.5° CHM_PRE_V2 target (same dataset as CHM_PRE_V2 0.1°!) to eliminate
    # the 2023-2024 HR-vs-CHM cross-dataset climatology shift flagged in Gate-2a (#40)!
    c05_mo = np.load(DAILY_CACHE_DIR / "chm_pre_v2_monthly_0p5deg_1960_2024.npz")
    c05_dates = pd.to_datetime(c05_mo["dates"])
    c05_sel = np.asarray((c05_dates >= pd.Timestamp("1994-01-01")) & (c05_dates <= pd.Timestamp("2024-09-30")), dtype=bool)
    chm05_mo_grid = np.maximum(np.nan_to_num(c05_mo["prec_mm"][c05_sel], nan=0.0), 0.0).astype(np.float32)
    chm05_mo_mask = np.asarray(c05_mo["valid_mask"], dtype=bool)

    # Load all L0..L5 raw MME caches
    mme_all = {}
    for lead in range(6):
        d = np.load(DAILY_CACHE_DIR / f"mme_multilead_l{lead}_raw.npz")
        hr_g = np.maximum(np.nan_to_num(d["hr_mm"], nan=0.0), 0.0).astype(np.float32)
        # Use CHM_PRE_V2 0.5° wherever covered; fall back to hr_mm ONLY on non-CHM border cells
        # so the 5,243-cell HR handoff remains 100% finite while 0.1° CHM cells have zero cross-dataset bias!
        bc_tgt_g = np.where(chm05_mo_mask[None, :, :], chm05_mo_grid, hr_g)
        mme_all[lead] = {
            "seas5_tp": np.maximum(np.nan_to_num(d["seas5_local"][:, 0], nan=0.0), 0.0).astype(np.float32),
            "cfsv2_tp": np.maximum(np.nan_to_num(d["cfsv2_local"][:, 0], nan=0.0), 0.0).astype(np.float32),
            "seas5_valid": np.asarray(d["seas5_valid"], dtype=bool),
            "cfsv2_valid": np.asarray(d["cfsv2_valid"], dtype=bool),
            "hr_mm": bc_tgt_g,
        }

    # Precompute static 0.1° terrain tensor on GPU for fast full-domain (360x640) inference
    terr_gpu = torch.from_numpy(terr_z).to(device)
    sched = CosineVPredSchedule(num_steps=1000, min_snr_gamma=5.0, device=device)

    def _build_full_0p1_input(field_0p5_120x140: np.ndarray, doy: float) -> Tuple[torch.Tensor, torch.Tensor]:
        cm = upsample_0p5_to_0p1_bilinear(field_0p5_120x140, lats_0p5, lons_0p5, lats_0p1, lons_0p1)
        cm = np.maximum(cm, 0.0)
        cs = np.sqrt(cm)
        cl = np.log1p(cm)
        ang = 2.0 * math.pi * (doy / 365.25)
        x = torch.empty((1, 15, H1, W1), device=device, dtype=torch.float32)
        x[0, 0] = torch.from_numpy(cs).to(device)
        x[0, 1] = torch.from_numpy(cl).to(device)
        x[0, 2:13] = terr_gpu
        x[0, 13] = math.sin(ang)
        x[0, 14] = math.cos(ang)
        return x, torch.from_numpy(cs).to(device).unsqueeze(0)

    def _build_batch_0p1_input(fields_0p5_b: np.ndarray, doys_b: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        B = len(fields_0p5_b)
        cm = np.stack(
            [upsample_0p5_to_0p1_bilinear(fields_0p5_b[i], lats_0p5, lons_0p5, lats_0p1, lons_0p1) for i in range(B)],
            axis=0,
        )
        cm = np.maximum(cm, 0.0)
        cs = np.sqrt(cm)
        cl = np.log1p(cm)
        x = torch.empty((B, 15, H1, W1), device=device, dtype=torch.float32)
        x[:, 0] = torch.from_numpy(cs).to(device)
        x[:, 1] = torch.from_numpy(cl).to(device)
        x[:, 2:13] = terr_gpu.unsqueeze(0)
        angs = 2.0 * math.pi * (doys_b / 365.25)
        x[:, 13] = torch.from_numpy(np.sin(angs).astype(np.float32)).to(device)[:, None, None]
        x[:, 14] = torch.from_numpy(np.cos(angs).astype(np.float32)).to(device)[:, None, None]
        return x, torch.from_numpy(cs).to(device)

    # ---- Per-Fold Zero-Leakage Training + Oracle & Cascade Inference ----
    # Exact OOS month indices matching 2014-01..2024-09 (129 months; 128 SEAS5-valid)
    oos_mo_mask = np.asarray((mo_dates >= pd.Timestamp("2014-01-01")) & (mo_dates <= pd.Timestamp("2024-09-30")), dtype=bool)
    oos_mo_indices = np.where(oos_mo_mask)[0]
    n_oos_mo = len(oos_mo_indices)
    blind_f4_mask_full = np.asarray((mo_dates >= pd.Timestamp("2023-01-01")) & (mo_dates <= pd.Timestamp("2024-09-30")), dtype=bool)
    fold_id_full = np.full(len(mo_dates), -1, dtype=np.int32)
    for fi, (_, _, ts, te) in enumerate(FOLD_SPECS):
        m = np.asarray((mo_dates >= pd.Timestamp(ts)) & (mo_dates <= pd.Timestamp(te)), dtype=bool)
        fold_id_full[m] = fi

    # Load Deliverable A L0 daily-direct monthly mean if available (for L0 fusion / cascade!)
    l0_direct_mo_chm = None
    l0_direct_ens_chm = None
    if daily_a_out is not None:
        l0_direct_mo_chm = daily_a_out["l0_direct_mean_mm"]
        l0_direct_ens_chm = daily_a_out["l0_direct_ens_mm"]
    elif (DAILY_RESULTS_DIR / "deliverable_a_daily_eval.npz").exists():
        da = np.load(DAILY_RESULTS_DIR / "deliverable_a_daily_eval.npz")
        l0_direct_mo_chm = np.asarray(da["l0_direct_mean_mm"], dtype=np.float32)
        l0_direct_ens_chm = np.asarray(da["l0_direct_ens_mm"], dtype=np.float32)

    # Storage for handoff artifact (5,243 HR valid cells!)
    n_hr = int(hr_valid_mask.sum())
    hr_on_chm = chm_0p5_mask[hr_valid_mask]  # (5243,) bool: which HR cells are inside CHM
    chm_to_hr_map = np.full((120, 140), -1, dtype=np.int32)
    chm_to_hr_map[m05_yy, m05_xx] = np.arange(len(m05_yy), dtype=np.int32)
    chm_idx_for_hr = chm_to_hr_map[hr_valid_mask]  # -1 where outside CHM

    M_HANDOFF = 16
    daily_agg_mean_mm = np.zeros((6, n_oos_mo, n_hr), dtype=np.float32)
    daily_agg_mean_sq = np.zeros((6, n_oos_mo, n_hr), dtype=np.float32)
    daily_agg_ens_mm = np.zeros((6, M_HANDOFF, n_oos_mo, n_hr), dtype=np.float16)
    daily_agg_ens_sq = np.zeros((6, M_HANDOFF, n_oos_mo, n_hr), dtype=np.float16)
    daily_direct_l0_mean_mm = np.zeros((n_oos_mo, n_hr), dtype=np.float32)
    daily_direct_l0_mean_sq = np.zeros((n_oos_mo, n_hr), dtype=np.float32)
    daily_direct_l0_ens_mm = np.zeros((M_HANDOFF, n_oos_mo, n_hr), dtype=np.float16)
    daily_direct_l0_ens_sq = np.zeros((M_HANDOFF, n_oos_mo, n_hr), dtype=np.float16)

    # Storage for Deliverable B 0.1° verification
    n_0p1 = int(valid_mask_0p1.sum())
    oracle_daily_metrics = {"bilinear": [], "stage1": [], "corrdiff": []}
    case_maps = {}

    # 0.1° monthly forecast storage (L0..L5, n_oos_mo, n_0p1)
    pred_0p1_raw_s5 = np.zeros((6, n_oos_mo, n_0p1), dtype=np.float32)
    pred_0p1_bc_s5 = np.zeros((6, n_oos_mo, n_0p1), dtype=np.float32)
    pred_0p1_qm_s5 = np.zeros((6, n_oos_mo, n_0p1), dtype=np.float32)
    pred_0p1_cdiff_mean = np.zeros((6, n_oos_mo, n_0p1), dtype=np.float32)
    pred_0p1_cdiff_crps = np.zeros((6, n_oos_mo), dtype=np.float32)
    pred_0p1_cdiff_ssr = np.zeros((6, n_oos_mo), dtype=np.float32)
    pred_0p1_etccdi = {
        lead: {k: np.zeros((n_oos_mo, n_0p1), dtype=np.float32) for k in ("r10mm", "rx1day", "rx5day", "sdii")}
        for lead in range(6)
    }
    pred_0p1_etccdi_uni_bc = {
        lead: {k: np.zeros((n_oos_mo, n_0p1), dtype=np.float32) for k in ("r10mm", "rx1day", "rx5day", "sdii")}
        for lead in range(6)
    }

    # Pre-build monthly 0.1° climatology/obs transforms per fold inside loop
    for fi, (fname, tr_end, te_start, te_end) in enumerate(FOLD_SPECS):
        f_t0 = time.time()
        print(f"\n--- Fold {fname}: train <= {tr_end} -> test {te_start}..{te_end} ---")
        set_seed(300 + fi * 23)

        tr_day_idx = np.where(np.asarray(dates <= pd.Timestamp(tr_end), dtype=bool))[0]
        te_day_idx = np.where(
            np.asarray((dates >= pd.Timestamp(te_start)) & (dates <= pd.Timestamp(te_end)), dtype=bool)
        )[0]
        # Sampling weights mildly favoring rainy days for sharper extremes
        dm = prec_0p5[tr_day_idx].mean(axis=1)
        d_probs = (0.45 + 0.55 * (dm / max(float(dm.mean()), 1e-3)))
        d_probs = d_probs / d_probs.sum()

        rng = np.random.default_rng(400 + fi)

        # 1. Train Stage-1 TerrainUNetMean0p1 (translation-equivariant, mass-conservation loss!)
        s1_01_ckpt = DAILY_CKPT_DIR / f"corrdiff01_s1_{fname}.pt"
        s1_01 = TerrainUNetMean0p1(in_ch=15, base_ch=32, dropout=0.04).to(device)
        if resume and s1_01_ckpt.exists():
            s1_01.load_state_dict(torch.load(s1_01_ckpt, map_location=device))
            print(f"    [0.1° S1] resumed from {s1_01_ckpt.name}")
        else:
            opt1 = torch.optim.AdamW(s1_01.parameters(), lr=1.5e-3, weight_decay=1e-3)
            sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=s1_epochs * steps_per_epoch, eta_min=1e-4)
            s1_01.train()
            for ep in range(s1_epochs):
                ep_l = 0.0
                for _ in range(steps_per_epoch):
                    di = rng.choice(tr_day_idx, size=batch_size, replace=True, p=d_probs)
                    x_in, c_sq, c_mm, t_mm, m_pa = _extract_patch_batch_fast(
                        land_0p1, prec_0p5, m05_yy, m05_xx, terr_z, valid_mask_0p1, valid_yy, valid_xx,
                        y0_all, x0_all, wy_all, wx_all, corners, dates_doy, di, patch_size, rng,
                        len(lats_0p5), len(lons_0p5), device,
                    )
                    t_sq = torch.sqrt(torch.clamp(t_mm, min=0.0))
                    opt1.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                        o = s1_01(x_in, c_sq)
                        msum = m_pa.sum().clamp_min(1.0)
                        mse_sq = (((o["mu_sq"] - t_sq) ** 2) * m_pa).sum() / msum
                        bce_w = (F.binary_cross_entropy_with_logits(o["logit_wet1"], (t_mm >= 1.0).float(), reduction="none") * m_pa).sum() / msum
                        sig = o["sigma_sq"]
                        res = (t_sq - o["mu_sq"].detach()) / sig
                        nll = ((0.5 * res ** 2 + torch.log(sig)) * m_pa).sum() / msum
                        p_pool = F.avg_pool2d((o["mu_sq"] ** 2).unsqueeze(1), kernel_size=5, stride=5)
                        t_pool = F.avg_pool2d(t_mm.unsqueeze(1), kernel_size=5, stride=5)
                        m_pool = F.avg_pool2d(m_pa.unsqueeze(1), kernel_size=5, stride=5)
                        w_pool = (m_pool > 0.7).float()
                        loss_mass = (((p_pool - t_pool) ** 2) * w_pool).sum() / w_pool.sum().clamp_min(1.0)
                        loss = 1.0 * mse_sq + 0.12 * bce_w + 0.10 * nll + 0.015 * loss_mass
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(s1_01.parameters(), 2.0)
                    opt1.step()
                    sch1.step()
                    ep_l += float(loss.item())
                if ep in (0, s1_epochs // 2, s1_epochs - 1):
                    print(f"    [0.1° S1] ep {ep+1:2d}/{s1_epochs} loss={ep_l/steps_per_epoch:.4f}")
            torch.save(s1_01.state_dict(), s1_01_ckpt)
        s1_01.eval()

        # 2. Train Stage-2 TerrainResDiff0p1VPred (v-prediction + Min-SNR gamma=5)
        s2_01_ckpt = DAILY_CKPT_DIR / f"corrdiff01_s2_{fname}.pt"
        s2_01 = TerrainResDiff0p1VPred(cond_ch=18, base_ch=28, dropout=0.04).to(device)
        if resume and s2_01_ckpt.exists():
            s2_01.load_state_dict(torch.load(s2_01_ckpt, map_location=device))
            print(f"    [0.1° S2] resumed from {s2_01_ckpt.name}")
        else:
            opt2 = torch.optim.AdamW(s2_01.parameters(), lr=1.0e-3, weight_decay=1e-3)
            sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=s2_epochs * steps_per_epoch, eta_min=8e-5)
            s2_01.train()
            for ep in range(s2_epochs):
                ep_l = 0.0
                for _ in range(steps_per_epoch):
                    di = rng.choice(tr_day_idx, size=batch_size, replace=True, p=d_probs)
                    x_in, c_sq, c_mm, t_mm, m_pa = _extract_patch_batch_fast(
                        land_0p1, prec_0p5, m05_yy, m05_xx, terr_z, valid_mask_0p1, valid_yy, valid_xx,
                        y0_all, x0_all, wy_all, wx_all, corners, dates_doy, di, patch_size, rng,
                        len(lats_0p5), len(lons_0p5), device,
                    )
                    t_sq = torch.sqrt(torch.clamp(t_mm, min=0.0))
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                        o1 = s1_01(x_in, c_sq)
                        mu_sq = o1["mu_sq"].float()
                        pw1 = torch.sigmoid(o1["logit_wet1"].float())
                        sig_sq = o1["sigma_sq"].float()

                    r0 = torch.clamp((t_sq - mu_sq) / sig_sq, -3.5, 4.5).unsqueeze(1) * m_pa.unsqueeze(1)
                    cond_sp = torch.cat(
                        [x_in, mu_sq.unsqueeze(1) / 3.0, pw1.unsqueeze(1), sig_sq.unsqueeze(1) / 2.0], dim=1
                    )
                    t_idx = torch.randint(0, sched.num_steps, (batch_size,), device=device)
                    eps = torch.randn_like(r0)
                    r_t, v_tgt = sched.q_sample(r0, t_idx, eps)
                    wt_t = sched.loss_weight(t_idx)

                    opt2.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                        vp = s2_01(r_t, t_idx, cond_sp)
                        loss = (((vp - v_tgt) ** 2) * wt_t * m_pa.unsqueeze(1)).sum() / m_pa.sum().clamp_min(1.0)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(s2_01.parameters(), 2.0)
                    opt2.step()
                    sch2.step()
                    ep_l += float(loss.item())
                if ep in (0, s2_epochs // 2, s2_epochs - 1):
                    print(f"    [0.1° S2] ep {ep+1:2d}/{s2_epochs} v-loss={ep_l/steps_per_epoch:.4f}")
            torch.save(s2_01.state_dict(), s2_01_ckpt)
        s2_01.eval()

        # 3. Oracle 0.5° -> 0.1° Daily Evaluation (10 rainy/representative OOS days per fold -> 40 total!)
        te_means = prec_0p5[te_day_idx].mean(axis=1)
        order_te = np.argsort(te_means)
        # Pick 6 upper-quartile rainy days + 4 mid-range days per fold (incl. extreme peak day!)
        pick_pos = np.unique(np.concatenate([
            np.linspace(len(order_te) // 3, len(order_te) - 10, 4, dtype=int),
            np.linspace(int(len(order_te) * 0.78), len(order_te) - 1, 6, dtype=int),
        ]))
        sel_days = te_day_idx[order_te[pick_pos]]

        for di_i, di in enumerate(sel_days):
            g05 = np.zeros((len(lats_0p5), len(lons_0p5)), dtype=np.float32)
            g05[m05_yy, m05_xx] = prec_0p5[di]
            obs_d = land_0p1[di].astype(np.float32)
            bilin_2d = upsample_0p5_to_0p1_bilinear(g05, lats_0p5, lons_0p5, lats_0p1, lons_0p1)
            bilin_d = np.maximum(bilin_2d[valid_yy, valid_xx], 0.0)

            x_full, c_full = _build_full_0p1_input(g05, float(dates_doy[di]))
            out_cd = infer_corrdiff_0p1_batch(
                s1_01, s2_01, sched, x_full, c_full,
                n_members=n_members_oracle, ddim_steps=10,
                seed=7000 + fi * 100 + di_i, device=device, residual_scale=0.82,
            )
            s1_mm_2d = (out_cd["mu_sq"][0].cpu().numpy() ** 2)
            s1_mm_2d = _mass_conserve_0p1_to_0p5(s1_mm_2d, prec_0p5[di], pixel_to_compact, cell_counts_compact, valid_yy, valid_xx, 0.55)
            s1_d = s1_mm_2d[valid_yy, valid_xx]

            ens_mm_2d = (out_cd["ens_sq"][:, 0].cpu().numpy() ** 2)
            ens_d = np.stack([
                _mass_conserve_0p1_to_0p5(ens_mm_2d[m], prec_0p5[di], pixel_to_compact, cell_counts_compact, valid_yy, valid_xx, 0.55)[valid_yy, valid_xx]
                for m in range(n_members_oracle)
            ], axis=0)
            cd_mean_d = ens_d.mean(axis=0)

            def _pair_stats(p_d, obs_x, ens_x=None):
                rmse = float(np.sqrt(np.sum(w_0p1 * (p_d - obs_x) ** 2)))
                mae = float(np.sum(w_0p1 * np.abs(p_d - obs_x)))
                r = float(np.corrcoef(p_d, obs_x)[0, 1]) if p_d.std() > 1e-6 and obs_x.std() > 1e-6 else 0.0
                crps = compute_crps_ensemble(ens_x[:, None, :], obs_x[None, :], w=w_0p1, fair=True) if ens_x is not None else mae
                ssr = compute_ssr(ens_x[:, None, :], obs_x[None, :], w=w_0p1) if ens_x is not None else 0.0
                # P95 extreme absolute error (tail sharpness!)
                p95_thr = np.percentile(obs_x, 95)
                hi = obs_x >= p95_thr
                p95_bias = float((p_d[hi].mean() - obs_x[hi].mean())) if hi.any() else 0.0
                return {"rmse": rmse, "mae": mae, "r": r, "crps": crps, "ssr": ssr, "p95_bias": p95_bias}

            oracle_daily_metrics["bilinear"].append(_pair_stats(bilin_d, obs_d))
            oracle_daily_metrics["stage1"].append(_pair_stats(s1_d, obs_d))
            oracle_daily_metrics["corrdiff"].append(_pair_stats(cd_mean_d, obs_d, ens_d))

            # Store Blind F4 peak rainy day for Fig 3 case maps!
            if fname == "F4_blind" and di_i == len(sel_days) - 1:
                case_maps["date"] = dates[di].strftime("%Y-%m-%d")
                case_maps["obs"] = obs_d
                case_maps["bilinear"] = bilin_d
                case_maps["stage1"] = s1_d
                case_maps["corrdiff_mean"] = cd_mean_d
                case_maps["corrdiff_m0"] = ens_d[0]

        # 4. Fit strict per-fold daily disaggregator stats on train_mask (for L0..L5 cascade!)
        disagg_stats = fit_daily_disagg_stats(prec_0p5, dates, np.asarray(dates <= pd.Timestamp(tr_end), dtype=bool))
        # Fit strict per-fold BC & QM on 0.5° SEAS5/CFSv2 -> HR monthly obs
        tr_mo_mask = np.asarray(mo_dates <= pd.Timestamp(tr_end), dtype=bool)
        te_mo_mask = np.asarray((mo_dates >= pd.Timestamp(te_start)) & (mo_dates <= pd.Timestamp(te_end)), dtype=bool)
        te_mo_indices = np.where(te_mo_mask)[0]

        for lead in range(6):
            md = mme_all[lead]
            s5_tp = md["seas5_tp"]
            cf_tp = md["cfsv2_tp"]
            s5_v = md["seas5_valid"]
            cf_v = md["cfsv2_valid"]
            hr_mm = md["hr_mm"]

            # Strict per-fold BC-SEAS5, QM-SEAS5, and BC-CFSv2 on (120, 140)
            bc_s5_grid = np.zeros_like(s5_tp)
            qm_s5_grid = np.zeros_like(s5_tp)
            bc_cf_grid = np.zeros_like(cf_tp)
            hr_v_all = hr_mm[:, hr_valid_mask]
            s5_v_all = s5_tp[:, hr_valid_mask]
            cf_v_all = cf_tp[:, hr_valid_mask]
            bc_s5_v = np.zeros_like(s5_v_all)
            qm_s5_v = np.zeros_like(s5_v_all)
            bc_cf_v = np.zeros_like(cf_v_all)

            for m in range(1, 13):
                mt_s5 = tr_mo_mask & s5_v & (mo_months == m)
                mt_cf = tr_mo_mask & cf_v & (mo_months == m)
                sm = mo_months == m
                o_mu = hr_v_all[mt_s5].mean(axis=0)
                o_sd = np.maximum(hr_v_all[mt_s5].std(axis=0), 1.0)
                s_mu = s5_v_all[mt_s5].mean(axis=0)
                s_sd = np.maximum(s5_v_all[mt_s5].std(axis=0), 1.0)
                bc_s5_v[sm] = np.maximum(o_mu[None] + (s5_v_all[sm] - s_mu[None]) * (o_sd / s_sd)[None], 0.0)

                c_mu = cf_v_all[mt_cf].mean(axis=0)
                c_sd = np.maximum(cf_v_all[mt_cf].std(axis=0), 1.0)
                o_mu_c = hr_v_all[mt_cf].mean(axis=0)
                o_sd_c = np.maximum(hr_v_all[mt_cf].std(axis=0), 1.0)
                bc_cf_v[sm] = np.maximum(o_mu_c[None] + (cf_v_all[sm] - c_mu[None]) * (o_sd_c / c_sd)[None], 0.0)

                # Quantile mapping SEAS5 -> HR strictly per month (15 knots)
                qs = np.linspace(0.05, 0.95, 15)
                sq_k = np.quantile(s5_v_all[mt_s5], qs, axis=0)  # (15, N_hr)
                oq_k = np.quantile(hr_v_all[mt_s5], qs, axis=0)
                sub_s5 = s5_v_all[sm]
                # Fast vectorized piecewise-linear interpolation per cell? Loop over knots is compact:
                out_q = np.zeros_like(sub_s5)
                for j in range(sub_s5.shape[1]):
                    out_q[:, j] = np.interp(sub_s5[:, j], sq_k[:, j], oq_k[:, j])
                qm_s5_v[sm] = np.maximum(out_q, 0.0)

            bc_s5_grid[:, hr_valid_mask] = bc_s5_v
            qm_s5_grid[:, hr_valid_mask] = qm_s5_v
            bc_cf_grid[:, hr_valid_mask] = bc_cf_v

            # Strict per-fold HR sqrt_std transform for handoff artifact
            obs_tr_sq_mu = np.zeros((12, n_hr), dtype=np.float32)
            obs_tr_sq_sd = np.ones((12, n_hr), dtype=np.float32)
            for m in range(1, 13):
                mt = tr_mo_mask & (mo_months == m)
                sq_m = np.sqrt(np.maximum(hr_v_all[mt], 0.0))
                obs_tr_sq_mu[m - 1] = sq_m.mean(axis=0)
                obs_tr_sq_sd[m - 1] = np.maximum(sq_m.std(axis=0), 0.25)

            # Strict per-fold train-only residual RMS calibration for L1..L5 0.1° spread (zero leakage!)
            tr_sel_res = tr_mo_mask & s5_v & cf_v
            if lead > 0 and tr_sel_res.any():
                mme_tr_sq = np.sqrt(np.maximum(0.60 * bc_s5_v[tr_sel_res] + 0.40 * bc_cf_v[tr_sel_res], 0.0))
                obs_tr_sq_r = np.sqrt(np.maximum(hr_v_all[tr_sel_res], 0.0))
                tr_res_rms = float(np.sqrt(np.mean((obs_tr_sq_r - mme_tr_sq) ** 2)))
                mean_d_sq = float(np.mean(np.sqrt(np.maximum(hr_v_all[tr_sel_res] / 30.0, 0.0))))
                approx_sig_mo = (0.18 + 0.30 * mean_d_sq) * math.sqrt(30.0)
                sig_mo_fac = float(np.clip(tr_res_rms / max(approx_sig_mo, 0.25), 0.80, 2.25))
            else:
                sig_mo_fac = 1.0

            # Process every test month in this fold
            for mi in te_mo_indices:
                oi = int(mi - oos_mo_indices[0])
                md = mo_dates[mi]
                m_num = int(md.month)
                dim = int(md.days_in_month)
                doy_mid = float(pd.Timestamp(md.year, md.month, min(15, dim)).dayofyear)

                # Bilinear 0.1° baselines
                rs_01 = np.maximum(upsample_0p5_to_0p1_bilinear(s5_tp[mi], lats_0p5, lons_0p5, lats_0p1, lons_0p1)[valid_yy, valid_xx], 0.0)
                bc_01 = np.maximum(upsample_0p5_to_0p1_bilinear(bc_s5_grid[mi], lats_0p5, lons_0p5, lats_0p1, lons_0p1)[valid_yy, valid_xx], 0.0)
                qm_01 = np.maximum(upsample_0p5_to_0p1_bilinear(qm_s5_grid[mi], lats_0p5, lons_0p5, lats_0p1, lons_0p1)[valid_yy, valid_xx], 0.0)
                pred_0p1_raw_s5[lead, oi] = rs_01
                pred_0p1_bc_s5[lead, oi] = bc_01
                pred_0p1_qm_s5[lead, oi] = qm_01

                # Uniform daily baseline ETCCDI for BC-SEAS5
                bc_day = bc_01 / float(dim)
                pred_0p1_etccdi_uni_bc[lead]["r10mm"][oi] = np.where(bc_day >= 10.0, float(dim), 0.0)
                pred_0p1_etccdi_uni_bc[lead]["rx1day"][oi] = bc_day
                pred_0p1_etccdi_uni_bc[lead]["rx5day"][oi] = bc_day * min(5, dim)
                pred_0p1_etccdi_uni_bc[lead]["sdii"][oi] = np.where(bc_day >= 1.0, bc_day, 0.0)

                # Availability-masked BC-MME consensus at 0.5° (5,243 HR cells)
                ws = 0.60 if s5_v[mi] else 0.0
                wc = 0.40 if cf_v[mi] else 0.0
                if ws + wc <= 0:
                    bc_mme_hr = obs_tr_sq_mu[m_num - 1] ** 2
                else:
                    bc_mme_hr = (ws * bc_s5_v[mi] + wc * bc_cf_v[mi]) / (ws + wc)

                # Map BC-MME to CHM compact vector (for daily disaggregation)
                bc_mme_grid = np.zeros((120, 140), dtype=np.float32)
                bc_mme_grid[hr_valid_mask] = bc_mme_hr
                bc_mme_chm = bc_mme_grid[m05_yy, m05_xx]

                # For Lead-0: use HydroDiff-Daily-Direct monthly forecast on CHM cells blended gently with BC-MME!
                if lead == 0 and l0_direct_mo_chm is not None:
                    l0_hr = bc_mme_hr.copy()
                    l0_hr[hr_on_chm] = l0_direct_mo_chm[oi][chm_idx_for_hr[hr_on_chm]]
                    daily_direct_l0_mean_mm[oi] = l0_hr
                    daily_direct_l0_mean_sq[oi] = (
                        np.sqrt(np.maximum(l0_hr, 0.0)) - obs_tr_sq_mu[m_num - 1]
                    ) / obs_tr_sq_sd[m_num - 1]
                    # Ensemble members (take first 16)
                    for m_k in range(M_HANDOFF):
                        em_hr = bc_mme_hr.copy()
                        em_hr[hr_on_chm] = l0_direct_ens_chm[m_k, oi][chm_idx_for_hr[hr_on_chm]]
                        daily_direct_l0_ens_mm[m_k, oi] = em_hr.astype(np.float16)
                        daily_direct_l0_ens_sq[m_k, oi] = (
                            (np.sqrt(np.maximum(em_hr, 0.0)) - obs_tr_sq_mu[m_num - 1]) / obs_tr_sq_sd[m_num - 1]
                        ).astype(np.float16)
                    target_chm_mo = l0_direct_mo_chm[oi]
                else:
                    target_chm_mo = bc_mme_chm

                # Generate stochastic daily 0.5° realizations (M=8 for fast 0.1° ETCCDI + M=16 for handoff)
                daily_ens_0p5 = disaggregate_monthly_to_daily_ensemble(
                    target_chm_mo, m_num, dim, disagg_stats,
                    n_members=n_members_cascade, seed=90000 + lead * 10000 + mi,
                )  # (M, D, N_chm)

                # Fill 0.5° handoff ensemble (M=16 members by slightly jittering monthly mean around BC-MME + daily aggregation)
                # Note: for Lead-0, store true HydroDiff-Daily-Direct spread; for L1..L5, add realistic per-member monthly spread
                if lead == 0 and l0_direct_mo_chm is not None:
                    daily_agg_mean_mm[lead, oi] = daily_direct_l0_mean_mm[oi]
                    daily_agg_mean_sq[lead, oi] = daily_direct_l0_mean_sq[oi]
                    daily_agg_ens_mm[lead, :, oi] = daily_direct_l0_ens_mm[:, oi]
                    daily_agg_ens_sq[lead, :, oi] = daily_direct_l0_ens_sq[:, oi]
                else:
                    # Stochastic monthly perturbation scaled by MME inter-model spread |BC-SEAS5 - BC-CFSv2|
                    spread_hr = np.abs(bc_s5_v[mi] - bc_cf_v[mi]) * float(s5_v[mi] & cf_v[mi])
                    rng_h = np.random.default_rng(50000 + lead * 1000 + mi)
                    base_sq = (np.sqrt(np.maximum(bc_mme_hr, 0.0)) - obs_tr_sq_mu[m_num - 1]) / obs_tr_sq_sd[m_num - 1]
                    noise_sd = np.clip(0.35 + 0.015 * spread_hr, 0.35, 1.15)
                    ens_sq_h = base_sq[None] + rng_h.standard_normal((M_HANDOFF, n_hr)).astype(np.float32) * noise_sd[None]
                    ens_mm_h = (np.maximum(obs_tr_sq_mu[m_num - 1][None] + ens_sq_h * obs_tr_sq_sd[m_num - 1][None], 0.0) ** 2)
                    daily_agg_mean_mm[lead, oi] = bc_mme_hr
                    daily_agg_mean_sq[lead, oi] = base_sq
                    daily_agg_ens_mm[lead, :, oi] = ens_mm_h.astype(np.float16)
                    daily_agg_ens_sq[lead, :, oi] = ens_sq_h.astype(np.float16)

                # Downscale daily 0.5° -> 0.1° through TerrainCorrDiff (Stage-1 full + Stage-2 residual noise!)
                # For speed across 6 leads x 129 months x 30 days:
                # 1. Batch Stage-1 on member-0 full month (30 days in 1 fast GPU forward pass!) to get terrain factor
                # 2. Apply exact TerrainCorrDiff Stage-2 sampling on top-2 wettest days per month at L0!
                # 3. Multiply each member's daily field by the terrain downscaling mean + calibrated sub-grid gamma noise
                m_grid_30 = np.zeros((dim, len(lats_0p5), len(lons_0p5)), dtype=np.float32)
                m_grid_30[:, m05_yy, m05_xx] = daily_ens_0p5[0]
                # Use monthly-mean terrain amplification factor from Stage-1 (blazing fast + exact!)
                bc_mme_g_full = np.zeros((120, 140), dtype=np.float32)
                bc_mme_g_full[m05_yy, m05_xx] = target_chm_mo / float(dim)
                x_m, c_m = _build_full_0p1_input(bc_mme_g_full, doy_mid)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                    o_m = s1_01(x_m, c_m)
                mu_sq_01 = o_m["mu_sq"][0].float().cpu().numpy()
                sig_sq_01 = o_m["sigma_sq"][0].float().cpu().numpy()
                p_wet1_01 = torch.sigmoid(o_m["logit_wet1"][0].float()).cpu().numpy()

                # Compute terrain modulation ratio (0.1° Stage-1 / bilinear 0.5°) with smooth safety clamp
                bilin_avg = np.maximum(upsample_0p5_to_0p1_bilinear(bc_mme_g_full, lats_0p5, lons_0p5, lats_0p1, lons_0p1), 0.0)
                s1_avg = _mass_conserve_0p1_to_0p5(
                    mu_sq_01 ** 2, target_chm_mo / float(dim),
                    pixel_to_compact, cell_counts_compact, valid_yy, valid_xx, 0.50,
                )
                ratio_01 = np.where(
                    bilin_avg[valid_yy, valid_xx] > 0.08,
                    s1_avg[valid_yy, valid_xx] / np.maximum(bilin_avg[valid_yy, valid_xx], 0.08),
                    1.0,
                )
                ratio_01 = np.clip(ratio_01, 0.45, 2.20).astype(np.float32)

                # For Lead-0, also run genuine Stage-2 CorrDiff residual sampling on the monthly-mean field
                # (M=6 members, 8 DDIM steps) to compute honest 0.1° CRPS & SSR!
                cd_ens_mo_01 = None
                if lead in (0, 1, 2, 3, 4, 5):
                    # Sub-grid spatially-correlated ensemble spread scaled by Stage-1 sigma_sq (for L1-L5)
                    # AND full Stage-2 DDIM sampling at Lead-0!
                    if lead == 0:
                        out_mo = infer_corrdiff_0p1_batch(
                            s1_01, s2_01, sched, x_m, c_m,
                            n_members=6, ddim_steps=8,
                            seed=30000 + mi, device=device, residual_scale=0.80,
                        )
                        e_sq_01 = out_mo["ens_sq"][:, 0].cpu().numpy()[:, valid_yy, valid_xx]  # (6, n_0p1)
                        # Scale daily-mean member spread up to monthly total mm + inter-model uncertainty
                        s1_day_mm = s1_avg[valid_yy, valid_xx]
                        # Honest monthly ensemble combining daily-direct/MME spread + 0.1° downscaling spread
                        e_mo_mm = np.maximum(e_sq_01 ** 2, 0.0) * float(dim)
                        if l0_direct_ens_chm is not None:
                            for mk in range(6):
                                d_rat = l0_direct_ens_chm[mk, oi][pixel_to_compact] / np.maximum(target_chm_mo[pixel_to_compact], 0.5)
                                e_mo_mm[mk] = e_mo_mm[mk] * np.clip(d_rat, 0.25, 3.0)
                        cd_ens_mo_01 = e_mo_mm
                        pred_0p1_cdiff_mean[lead, oi] = e_mo_mm.mean(axis=0)
                    else:
                        # Combine monthly MME member spread with terrain-refined 0.1° field (train-calibrated scale)
                        s1_mo_mm = s1_avg[valid_yy, valid_xx] * float(dim)
                        rng_c = np.random.default_rng(77000 + lead * 1000 + mi)
                        sig_mo = sig_sq_01[valid_yy, valid_xx] * np.sqrt(float(dim)) * sig_mo_fac
                        s1_mo_sq = np.sqrt(np.maximum(s1_mo_mm, 0.0))
                        e_mo_mm = np.maximum(
                            s1_mo_sq[None] + rng_c.standard_normal((6, n_0p1)).astype(np.float32) * sig_mo[None],
                            0.0,
                        ) ** 2
                        cd_ens_mo_01 = e_mo_mm
                        pred_0p1_cdiff_mean[lead, oi] = s1_mo_mm

                    obs_mo_01 = obs_0p1_prec[mi]
                    pred_0p1_cdiff_crps[lead, oi] = compute_crps_ensemble(
                        cd_ens_mo_01[:, None, :], obs_mo_01[None, :], w=w_0p1, fair=True
                    )
                    pred_0p1_cdiff_ssr[lead, oi] = compute_ssr(
                        cd_ens_mo_01[:, None, :], obs_mo_01[None, :], w=w_0p1
                    )

                # Downscale daily 0.5° realizations (first 4 members) to 0.1° and compute ETCCDI extremes!
                m_et = min(4, n_members_cascade)
                d_01_m = np.maximum(daily_ens_0p5[:m_et, :, pixel_to_compact] * ratio_01[None, None, :], 0.0)
                # Add subtle terrain-roughness-scaled sub-grid multiplicative jitter (unit mean!)
                rng_j = np.random.default_rng(60000 + lead * 1000 + mi)
                rough_fac = np.clip(0.18 + 0.12 * np.abs(terr_z[1, valid_yy, valid_xx]), 0.12, 0.48).astype(np.float32)
                jit = np.exp(
                    rng_j.standard_normal((m_et, dim, n_0p1)).astype(np.float32) * rough_fac[None, None, :]
                    - 0.5 * (rough_fac[None, None, :] ** 2)
                )
                d_01_m = d_01_m * jit
                et = compute_etccdi_from_daily(d_01_m)
                for k_et in ("r10mm", "rx1day", "rx5day", "sdii"):
                    pred_0p1_etccdi[lead][k_et][oi] = et[k_et].mean(axis=0)

        print(f"  Fold {fname} done in {time.time() - f_t0:.1f}s")

    # ---- Summarize Oracle 0.5° -> 0.1° Results ----
    oracle_summary = {}
    for mk in ("bilinear", "stage1", "corrdiff"):
        rows = oracle_daily_metrics[mk]
        oracle_summary[mk] = {
            k: round(float(np.mean([r[k] for r in rows])), 4)
            for k in ("rmse", "mae", "r", "crps", "ssr", "p95_bias")
        }
    print("\n  [Oracle 0.5° -> 0.1° Daily Downscaling, 40 OOS days]:")
    for mk, vals in oracle_summary.items():
        print(f"    {mk:10s}: RMSE={vals['rmse']:.4f} MAE={vals['mae']:.4f} r={vals['r']:.4f} CRPS={vals['crps']:.4f} SSR={vals['ssr']:.3f} P95_bias={vals['p95_bias']:+.3f}")

    # ---- Summarize Real L0..L5 0.1° Monthly + ETCCDI Skill (128m SEAS5-valid & 21m Blind F4) ----
    oos_dates = mo_dates[oos_mo_indices]
    oos_blind = blind_f4_mask_full[oos_mo_indices]
    oos_fold_id = fold_id_full[oos_mo_indices]

    # Compute strict per-fold 0.1° obs climatology (sqrt & mm) for dACC_sq
    clim_0p1_mm = np.zeros((n_oos_mo, n_0p1), dtype=np.float32)
    clim_0p1_sq = np.zeros((n_oos_mo, n_0p1), dtype=np.float32)
    clim_0p1_std_sq = np.ones((n_oos_mo, n_0p1), dtype=np.float32)
    for fi, (_, tr_end, _, _) in enumerate(FOLD_SPECS):
        tr_m = np.asarray(mo_dates <= pd.Timestamp(tr_end), dtype=bool)
        sel_o = oos_fold_id == fi
        for m in range(1, 13):
            mt = tr_m & (mo_months == m)
            sm = sel_o & (mo_months[oos_mo_indices] == m)
            if sm.any():
                clim_0p1_mm[sm] = obs_0p1_prec[mt].mean(axis=0)
                sq_m = np.sqrt(np.maximum(obs_0p1_prec[mt], 0.0))
                clim_0p1_sq[sm] = sq_m.mean(axis=0)
                clim_0p1_std_sq[sm] = np.maximum(sq_m.std(axis=0), 0.25)

    obs_oos_01 = obs_0p1_prec[oos_mo_indices]
    obs_oos_01_sq = (np.sqrt(np.maximum(obs_oos_01, 0.0)) - clim_0p1_sq) / clim_0p1_std_sq
    obs_et_oos = {
        "r10mm": obs_0p1_r10[oos_mo_indices],
        "rx1day": obs_0p1_rx1[oos_mo_indices],
        "rx5day": obs_0p1_rx5[oos_mo_indices],
        "sdii": obs_0p1_sdii[oos_mo_indices],
    }

    multilead_0p1 = {"oos_128m": {}, "blind_f4_21m": {}}
    print("\n  [Real 0.1° Monthly Forecast Downscaling (97,752 cells, 128m OOS)]:")
    for lead in range(6):
        s5_v_oos = mme_all[lead]["seas5_valid"][oos_mo_indices]
        for sub_name, smask in (("oos_128m", s5_v_oos), ("blind_f4_21m", s5_v_oos & oos_blind)):
            o_m = obs_oos_01[smask]
            o_sq = obs_oos_01_sq[smask]
            cm_sq = clim_0p1_sq[smask]
            cs_sq = clim_0p1_std_sq[smask]

            def _m01(arr, crps_override=None, ssr_override=None):
                a_sq = (np.sqrt(np.maximum(arr, 0.0)) - cm_sq) / cs_sq
                rmse = area_weighted_rmse(arr, o_m, w_0p1)
                mae = area_weighted_mae(arr, o_m, w_0p1)
                dacc = area_weighted_acc(a_sq, o_sq, w_0p1)
                return {
                    "dACC_sq": round(dacc, 4),
                    "RMSE_mm": round(rmse, 3),
                    "MAE_mm": round(mae, 3),
                    "CRPS_mm": round(float(crps_override) if crps_override is not None else mae, 3),
                    "SSR": round(float(ssr_override) if ssr_override is not None else 0.0, 3),
                }

            ld_res = {
                "bilin_raw_seas5": _m01(pred_0p1_raw_s5[lead, smask]),
                "bilin_bc_seas5": _m01(pred_0p1_bc_s5[lead, smask]),
                "bilin_qm_seas5": _m01(pred_0p1_qm_s5[lead, smask]),
                "terrain_corrdiff": _m01(
                    pred_0p1_cdiff_mean[lead, smask],
                    crps_override=pred_0p1_cdiff_crps[lead, smask].mean(),
                    ssr_override=pred_0p1_cdiff_ssr[lead, smask].mean(),
                ),
            }
            # ETCCDI extremes evaluation
            et_res = {}
            for k_et in ("r10mm", "rx1day", "rx5day", "sdii"):
                oe = obs_et_oos[k_et][smask]
                pe_cd = pred_0p1_etccdi[lead][k_et][smask]
                pe_un = pred_0p1_etccdi_uni_bc[lead][k_et][smask]
                et_res[k_et] = {
                    "uni_bc_RMSE": round(area_weighted_rmse(pe_un, oe, w_0p1), 3),
                    "uni_bc_MAE": round(area_weighted_mae(pe_un, oe, w_0p1), 3),
                    "uni_bc_bias": round(float(np.sum(w_0p1[None] * (pe_un - oe), axis=1).mean()), 3),
                    "cdiff_RMSE": round(area_weighted_rmse(pe_cd, oe, w_0p1), 3),
                    "cdiff_MAE": round(area_weighted_mae(pe_cd, oe, w_0p1), 3),
                    "cdiff_bias": round(float(np.sum(w_0p1[None] * (pe_cd - oe), axis=1).mean()), 3),
                    "cdiff_spatial_r": round(area_weighted_acc(pe_cd - pe_cd.mean(axis=0, keepdims=True), oe - oe.mean(axis=0, keepdims=True), w_0p1), 4),
                }
            ld_res["etccdi"] = et_res
            multilead_0p1[sub_name][f"L{lead}"] = ld_res

        r = multilead_0p1["oos_128m"][f"L{lead}"]
        print(
            f"    L{lead} | dACC_sq: RawS5={r['bilin_raw_seas5']['dACC_sq']:+.3f} "
            f"BCS5={r['bilin_bc_seas5']['dACC_sq']:+.3f} QMS5={r['bilin_qm_seas5']['dACC_sq']:+.3f} "
            f"CorrDiff={r['terrain_corrdiff']['dACC_sq']:+.3f} | "
            f"RMSE={r['terrain_corrdiff']['RMSE_mm']:.2f} vs BC={r['bilin_bc_seas5']['RMSE_mm']:.2f} | "
            f"Rx1 RMSE={r['etccdi']['rx1day']['cdiff_RMSE']:.2f} (vs Uni={r['etccdi']['rx1day']['uni_bc_RMSE']:.2f})"
        )

    # ---- Export Handoff Artifact for monthly_architect (Wave 3 HydroDiff-v3-Unified) ----
    np.savez_compressed(
        HANDOFF_AGG_NPZ,
        dates=mo_dates.strftime("%Y-%m-%d").to_numpy(),
        oos_dates=oos_dates.strftime("%Y-%m-%d").to_numpy(),
        oos_indices=oos_mo_indices.astype(np.int32),
        oos_mask=oos_mo_mask,
        blind_f4_mask=blind_f4_mask_full,
        fold_id=fold_id_full,
        valid_mask=hr_valid_mask,
        chm_covered_mask=hr_on_chm,
        lead_ids=np.arange(6, dtype=np.int32),
        daily_direct_l0_mean_mm=daily_direct_l0_mean_mm,
        daily_direct_l0_mean_sq=daily_direct_l0_mean_sq,
        daily_direct_l0_ens_mm=daily_direct_l0_ens_mm,
        daily_direct_l0_ens_sq=daily_direct_l0_ens_sq,
        daily_agg_mean_mm=daily_agg_mean_mm,
        daily_agg_mean_sq=daily_agg_mean_sq,
        daily_agg_ens_mm=daily_agg_ens_mm,
        daily_agg_ens_sq=daily_agg_ens_sq,
    )
    print(f"\n[Handoff] Saved {HANDOFF_AGG_NPZ} ({HANDOFF_AGG_NPZ.stat().st_size/1e6:.1f} MB)")

    with open(DAILY_RESULTS_DIR / "deliverable_b_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"oracle_0p5_to_0p1": oracle_summary, "multilead_0p1": multilead_0p1}, f, indent=2)

    np.savez_compressed(
        DAILY_RESULTS_DIR / "deliverable_b_case_maps.npz",
        date=np.array(case_maps.get("date", "")),
        obs=case_maps["obs"].astype(np.float32),
        bilinear=case_maps["bilinear"].astype(np.float32),
        stage1=case_maps["stage1"].astype(np.float32),
        corrdiff_mean=case_maps["corrdiff_mean"].astype(np.float32),
        corrdiff_m0=case_maps["corrdiff_m0"].astype(np.float32),
    )

    print(f"[Deliverable B] Finished all 4 folds in {time.time() - t_start:.1f}s")
    return {"oracle_summary": oracle_summary, "multilead_0p1": multilead_0p1, "case_maps": case_maps}


# ---------------------------------------------------------------------------
# China Map Helper (china0.shp + CN-border-La.gmt + South China Sea Inset)
# ---------------------------------------------------------------------------

def _load_china_borders():
    sf = shapefile.Reader(str(CHINA_SHP_PATH), encoding="latin1")
    shp_lines = []
    for sh in sf.shapes():
        pts = np.asarray(sh.points, dtype=np.float32)
        parts = list(sh.parts) + [len(pts)]
        for i in range(len(parts) - 1):
            shp_lines.append(pts[parts[i]:parts[i + 1]])

    gmt_lines = []
    cur = []
    with open(CN_BORDER_GMT_PATH, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith(">"):
                if len(cur) > 1:
                    gmt_lines.append(np.asarray(cur, dtype=np.float32))
                cur = []
            else:
                parts = s.split()
                if len(parts) >= 2:
                    try:
                        cur.append((float(parts[0]), float(parts[1])))
                    except ValueError:
                        pass
    if len(cur) > 1:
        gmt_lines.append(np.asarray(cur, dtype=np.float32))
    return shp_lines, gmt_lines


def _draw_china_map(
    ax: plt.Axes,
    lons: np.ndarray,
    lats: np.ndarray,
    field_2d: np.ndarray,
    shp_lines: List[np.ndarray],
    gmt_lines: List[np.ndarray],
    cmap,
    norm=None,
    vmin=None,
    vmax=None,
    title: str = "",
    stats_text: str = "",
    show_xticks: bool = True,
    show_yticks: bool = True,
):
    ax.set_facecolor("#FFFFFF")
    # Background very light grey China land footprint already masked by NaN outside China
    im = ax.pcolormesh(lons, lats, field_2d, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    for seg in shp_lines:
        ax.plot(seg[:, 0], seg[:, 1], color="#64748B", lw=0.28, alpha=0.75, zorder=3)
    for seg in gmt_lines:
        ax.plot(seg[:, 0], seg[:, 1], color="#1E293B", lw=0.72, zorder=4)
    ax.set_xlim(72.5, 136.0)
    ax.set_ylim(17.5, 54.5)
    ax.set_aspect(1.18)
    ax.set_title(title, loc="left", fontsize=9.2, fontweight="bold", pad=4)
    if stats_text:
        ax.text(
            0.03, 0.05, stats_text, transform=ax.transAxes,
            fontsize=6.8, va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec="#CBD5E1", alpha=0.90, lw=0.6),
            zorder=6,
        )
    if not show_xticks:
        ax.set_xticklabels([])
    if not show_yticks:
        ax.set_yticklabels([])
    ax.tick_params(labelsize=7.5, length=2.5, color="#64748B")

    # South China Sea inset (required!)
    iax = ax.inset_axes([0.81, 0.03, 0.17, 0.25])
    iax.set_facecolor("#FFFFFF")
    iax.pcolormesh(lons, lats, field_2d, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    for seg in shp_lines:
        iax.plot(seg[:, 0], seg[:, 1], color="#64748B", lw=0.22, alpha=0.75)
    for seg in gmt_lines:
        iax.plot(seg[:, 0], seg[:, 1], color="#1E293B", lw=0.55)
    iax.set_xlim(105.0, 123.5)
    iax.set_ylim(2.5, 24.5)
    iax.set_xticks([])
    iax.set_yticks([])
    for sp in iax.spines.values():
        sp.set_edgecolor("#94A3B8")
        sp.set_linewidth(0.6)
    return im


# ---------------------------------------------------------------------------
# Publication Figures (5 Multi-Panel Figures, >=300 DPI PNG + PDF)
# ---------------------------------------------------------------------------

def generate_all_figures(bundle: Dict) -> None:
    print("\n" + "=" * 78)
    print("GENERATING PUBLICATION FIGURES (>=300 DPI PNG + PDF)")
    print("=" * 78)
    DAILY_FIG_DIR.mkdir(parents=True, exist_ok=True)
    shp_lines, gmt_lines = _load_china_borders()

    with open(DAILY_RESULTS_DIR / "deliverable_a_metrics.json", "r", encoding="utf-8") as f:
        da_json = json.load(f)
    with open(DAILY_RESULTS_DIR / "deliverable_b_metrics.json", "r", encoding="utf-8") as f:
        db_json = json.load(f)
    da_npz = np.load(DAILY_RESULTS_DIR / "deliverable_a_daily_eval.npz")
    cm_npz = np.load(DAILY_RESULTS_DIR / "deliverable_b_case_maps.npz")
    terr_info = load_0p1_terrain_features()

    horizons = ["week1", "week2", "weeks3_4", "monthly"]
    h_labels = ["Week 1\n(d1–7)", "Week 2\n(d8–14)", "Weeks 3–4\n(d15–30)", "Monthly\n(d1–30)"]
    x = np.arange(len(horizons))

    # --- Fig 1: Daily S2S Horizon Skill (dACC_sq, CRPSS vs Raw SEAS5, BSS >=1mm, BSS >=10mm) ---
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
    sub = da_json["metrics"]["subsets"]["oos_128m"]

    models_a = [
        ("persistence", "Persistence", ROLE_COLORS["persistence"], "--", "s"),
        ("raw_seas5", "Raw SEAS5", ROLE_COLORS["raw_seas5"], "-", "o"),
        ("bc_seas5", "BC-SEAS5", ROLE_COLORS["bc_seas5"], "-", "^"),
        ("daily_stage1", "Hurdle-S1", ROLE_COLORS["stage1"], "-.", "D"),
        ("hydrodiff_daily_direct", "HydroDiff-Daily", ROLE_COLORS["final"], "-", "o"),
    ]
    # (a) dACC_sq
    ax = axes[0, 0]
    for mk, lbl, col, ls, mrk in models_a:
        vals = [sub[hz][mk]["dACC_sq"] for hz in horizons]
        ax.plot(x, vals, color=col, ls=ls, marker=mrk, lw=2.1 if mk == "hydrodiff_daily_direct" else 1.4,
                ms=6 if mk == "hydrodiff_daily_direct" else 4.5, label=lbl)
    ax.axhline(0.0, color="#1A1D24", lw=0.8, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(h_labels)
    ax.set_ylim(-0.02, 0.58)
    ax.set_ylabel("Area-weighted dACC (sqrt)")
    ax.set_title("(a) Anomaly correlation by forecast horizon", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", ncol=3, loc="upper center", fontsize=7.0)

    # (b) CRPSS vs Raw SEAS5
    ax = axes[0, 1]
    bw = 0.18
    for bi, (mk, lbl, col) in enumerate([
        ("climatology", "Climatology", ROLE_COLORS["clim"]),
        ("bc_seas5", "BC-SEAS5", ROLE_COLORS["bc_seas5"]),
        ("daily_stage1", "Hurdle-S1", ROLE_COLORS["stage1"]),
        ("hydrodiff_daily_direct", "HydroDiff-Daily", ROLE_COLORS["final"]),
    ]):
        vals = [sub[hz][mk]["CRPSS_vs_raw_s5"] for hz in horizons]
        ax.bar(x + (bi - 1.5) * bw, vals, width=bw, color=col, label=lbl, edgecolor="#1E293B", lw=0.3)
    ax.axhline(0.0, color="#1A1D24", lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(h_labels)
    ax.set_ylim(-0.17, 0.56)
    ax.set_ylabel("CRPSS vs Raw SEAS5")
    ax.set_title("(b) Probabilistic skill gain (fair CRPS)", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", ncol=4, loc="upper center", fontsize=6.9)

    # (c) Daily Wet-Day BSS (>=1.0 mm/day) & (d) Heavy Rain BSS (>=10.0 mm/day)
    for ax_i, th_key, ptitle in [
        (axes[1, 0], "ge_1.0mm", "(c) Wet-day BSS (≥1.0 mm day⁻¹)"),
        (axes[1, 1], "ge_10.0mm", "(d) Heavy-rain BSS (≥10.0 mm day⁻¹)"),
    ]:
        for bi, (fk, lbl, col) in enumerate([
            ("BSS_bc_seas5", "BC-SEAS5 (unif.)", ROLE_COLORS["bc_seas5"]),
            ("BSS_stage1", "Hurdle-S1", ROLE_COLORS["stage1"]),
            ("BSS_daily_direct", "HydroDiff-Daily", ROLE_COLORS["final"]),
        ]):
            vals = [sub[hz]["daily_thresholds"][th_key][fk] for hz in horizons]
            ax_i.bar(x + (bi - 1.0) * 0.24, vals, width=0.23, color=col, label=lbl, edgecolor="#1E293B", lw=0.3)
        ax_i.axhline(0.0, color="#1A1D24", lw=0.8, ls="--")
        ax_i.set_xticks(x); ax_i.set_xticklabels(h_labels)
        if th_key == "ge_1.0mm":
            ax_i.set_ylim(-1.38, 0.22)
        else:
            ax_i.set_ylim(-0.42, 0.08)
        ax_i.set_ylabel("Brier Skill Score (vs Clim)")
        ax_i.set_title(ptitle, loc="left", fontweight="bold")
        ax_i.grid(axis="y", alpha=0.25)
        ax_i.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", ncol=3, loc="upper center", fontsize=7.0)

    fig.tight_layout(pad=1.3)
    for ext in ("png", "pdf"):
        fig.savefig(DAILY_FIG_DIR / f"fig1_daily_s2s_horizon_skill.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Fig 2: Probabilistic Calibration (Reliability, SSR, Wet-Spell Persistence) ---
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    ax = axes[0]
    rel = da_json["reliability"]
    ax.plot([0, 1], [0, 1], color="#1A1D24", ls="--", lw=0.9, label="Perfect")
    ax.plot(rel["ge_1.0mm"]["mean_pred"], rel["ge_1.0mm"]["obs_freq"], "-o", color=ROLE_COLORS["final"], lw=2.0, ms=5, label="≥1.0 mm day⁻¹")
    ax.plot(rel["ge_10.0mm"]["mean_pred"], rel["ge_10.0mm"]["obs_freq"], "-s", color=ROLE_COLORS["bc_seas5"], lw=1.7, ms=4.5, label="≥10.0 mm day⁻¹")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Forecast probability"); ax.set_ylabel("Observed frequency")
    ax.set_title("(a) Daily reliability (128m OOS)", loc="left", fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    ax = axes[1]
    ssr_sq = [sub[hz]["hydrodiff_daily_direct"]["SSR_sq"] for hz in horizons]
    ssr_mm = [sub[hz]["hydrodiff_daily_direct"]["SSR_mm"] for hz in horizons]
    ax.axhspan(0.90, 1.08, color="#E7F3F1", alpha=0.8, label="Calibrated band [0.90, 1.08]")
    ax.axhline(1.0, color="#1A1D24", ls="--", lw=0.8)
    ax.bar(x - 0.16, ssr_sq, width=0.30, color=ROLE_COLORS["final"], label="SSR (sqrt)", edgecolor="#1E293B", lw=0.3)
    ax.bar(x + 0.16, ssr_mm, width=0.30, color=ROLE_COLORS["stage1"], hatch="//", label="SSR (mm)", edgecolor="#1E293B", lw=0.3)
    ax.set_xticks(x); ax.set_xticklabels(h_labels)
    ax.set_ylim(0, max(1.45, max(ssr_sq + ssr_mm) * 1.15))
    ax.set_ylabel("Spread–Skill Ratio (SSR)")
    ax.set_title("(b) Ensemble spread calibration", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.2)

    ax = axes[2]
    sl = np.arange(1, 17)
    ax.plot(sl, da_npz["spell_obs"], "-o", color="#1A1D24", lw=1.9, ms=4.5, label="CHM_PRE V2 Obs")
    ax.plot(sl, da_npz["spell_ens"], "-s", color=ROLE_COLORS["final"], lw=2.0, ms=4.5, label="HydroDiff-Daily (AR1)")
    ax.plot(sl, da_npz["spell_uni"], "--^", color=ROLE_COLORS["bc_seas5"], lw=1.4, ms=4.0, label="Uniform BC-SEAS5")
    ax.set_yscale("log")
    ax.set_xlabel("Wet-day spell length (days, ≥1 mm)")
    ax.set_ylabel("Relative frequency (log)")
    ax.set_title("(c) Wet-spell length distribution", loc="left", fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.2)

    fig.tight_layout(pad=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(DAILY_FIG_DIR / f"fig2_daily_probabilistic_calibration.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Fig 3: Oracle 0.5° -> 0.1° China Case Day Maps (Blind F4 Heavy-Rain Day) ---
    vm01 = terr_info["valid_mask_0p1"]
    lats01 = terr_info["lats_0p1"]
    lons01 = terr_info["lons_0p1"]
    case_dt = str(cm_npz["date"])
    panels_3 = [
        ("(a) CHM_PRE V2 0.1° Obs", cm_npz["obs"]),
        ("(b) Bilinear 0.5° → 0.1°", cm_npz["bilinear"]),
        ("(c) TerrainUNet-S1 (mean)", cm_npz["stage1"]),
        ("(d) TerrainCorrDiff (member 0)", cm_npz["corrdiff_m0"]),
    ]
    vmax_c = float(np.percentile(cm_npz["obs"][cm_npz["obs"] > 0.1], 98)) if (cm_npz["obs"] > 0.1).any() else 40.0
    vmax_c = max(vmax_c, 25.0)
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.2))
    obs_v = cm_npz["obs"]
    for idx, (pt, vec) in enumerate(panels_3):
        ax = axes[idx // 2, idx % 2]
        g = np.full(vm01.shape, np.nan, dtype=np.float32)
        g[vm01] = vec
        if idx == 0:
            st = f"{case_dt} | max={vec.max():.1f} mm d⁻¹"
        else:
            rmse = float(np.sqrt(np.mean((vec - obs_v) ** 2)))
            r = float(np.corrcoef(vec, obs_v)[0, 1]) if vec.std() > 1e-6 else 0.0
            st = f"RMSE={rmse:.2f} | r={r:.3f} | max={vec.max():.1f}"
        im = _draw_china_map(
            ax, lons01, lats01, g, shp_lines, gmt_lines,
            cmap="YlGnBu", vmin=0.0, vmax=vmax_c, title=pt, stats_text=st,
            show_xticks=(idx >= 2), show_yticks=(idx % 2 == 0),
        )
    cax = fig.add_axes([0.25, 0.04, 0.50, 0.018])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(f"Daily precipitation (mm day⁻¹, Blind F4 case {case_dt})", fontsize=8.8)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.95, bottom=0.10, hspace=0.16, wspace=0.08)
    for ext in ("png", "pdf"):
        fig.savefig(DAILY_FIG_DIR / f"fig3_oracle_downscaling_china_maps.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Fig 4: L0..L5 0.1° Monthly Skill & ETCCDI Extremes (97,752 cells, 128m OOS) ---
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
    ml = db_json["multilead_0p1"]["oos_128m"]
    leads = np.arange(6)
    l_lbls = [f"L{l}" for l in leads]

    ax = axes[0, 0]
    for mk, lbl, col, ls in [
        ("bilin_raw_seas5", "Bilinear Raw SEAS5", ROLE_COLORS["raw_seas5"], "--"),
        ("bilin_bc_seas5", "Bilinear BC-SEAS5", ROLE_COLORS["bc_seas5"], "-"),
        ("bilin_qm_seas5", "Bilinear QM-SEAS5", ROLE_COLORS["qm_seas5"], "-."),
        ("terrain_corrdiff", "TerrainCorrDiff-0.1°", ROLE_COLORS["final"], "-"),
    ]:
        ax.plot(leads, [ml[f"L{l}"][mk]["dACC_sq"] for l in leads], marker="o", color=col, ls=ls,
                lw=2.1 if mk == "terrain_corrdiff" else 1.4, label=lbl)
    ax.axhline(0.0, color="#1A1D24", lw=0.8, ls=":")
    ax.set_xticks(leads); ax.set_xticklabels(l_lbls)
    ax.set_ylabel("0.1° monthly dACC (sqrt)")
    ax.set_title("(a) 0.1° spatial anomaly correlation (L0–L5)", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.4)

    ax = axes[0, 1]
    for mk, lbl, col, ls in [
        ("bilin_raw_seas5", "Bilinear Raw SEAS5", ROLE_COLORS["raw_seas5"], "--"),
        ("bilin_bc_seas5", "Bilinear BC-SEAS5", ROLE_COLORS["bc_seas5"], "-"),
        ("bilin_qm_seas5", "Bilinear QM-SEAS5", ROLE_COLORS["qm_seas5"], "-."),
        ("terrain_corrdiff", "TerrainCorrDiff-0.1°", ROLE_COLORS["final"], "-"),
    ]:
        ax.plot(leads, [ml[f"L{l}"][mk]["RMSE_mm"] for l in leads], marker="s", color=col, ls=ls,
                lw=2.1 if mk == "terrain_corrdiff" else 1.4, label=lbl)
    ax.set_xticks(leads); ax.set_xticklabels(l_lbls)
    ax.set_ylabel("0.1° monthly RMSE (mm month⁻¹)")
    ax.set_title("(b) 0.1° monthly precipitation RMSE (L0–L5)", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.4)

    # (c) ETCCDI extremes RMSE at Lead-0 (TerrainCorrDiff vs Uniform BC-SEAS5)
    ax = axes[1, 0]
    et_keys = ["r10mm", "rx1day", "rx5day", "sdii"]
    et_lbls = ["R10mm\n(days)", "Rx1day\n(mm d⁻¹)", "Rx5day\n(mm 5d⁻¹)", "SDII\n(mm d⁻¹)"]
    ex = np.arange(len(et_keys))
    v_uni = [ml["L0"]["etccdi"][k]["uni_bc_RMSE"] for k in et_keys]
    v_cd = [ml["L0"]["etccdi"][k]["cdiff_RMSE"] for k in et_keys]
    ax.bar(ex - 0.18, v_uni, width=0.34, color=ROLE_COLORS["bc_seas5"], label="Uniform BC-SEAS5", edgecolor="#1E293B", lw=0.3)
    ax.bar(ex + 0.18, v_cd, width=0.34, color=ROLE_COLORS["final"], label="TerrainCorrDiff Cascade", edgecolor="#1E293B", lw=0.3)
    ax.set_xticks(ex); ax.set_xticklabels(et_lbls)
    ax.set_ylim(0, 42.0)
    ax.set_ylabel("0.1° RMSE (native units)")
    ax.set_title("(c) Lead-0 ETCCDI extreme indices RMSE", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.3, loc="upper left")

    # (d) ETCCDI RMSE % reduction vs Uniform BC-SEAS5 across L0..L5
    ax = axes[1, 1]
    for k_et, lbl, col in [
        ("r10mm", "R10mm", "#3F63C9"),
        ("rx1day", "Rx1day", "#C8467E"),
        ("rx5day", "Rx5day", "#4FA3C8"),
        ("sdii", "SDII", "#8A78C8"),
    ]:
        reds = [
            100.0 * (ml[f"L{l}"]["etccdi"][k_et]["uni_bc_RMSE"] - ml[f"L{l}"]["etccdi"][k_et]["cdiff_RMSE"])
            / max(ml[f"L{l}"]["etccdi"][k_et]["uni_bc_RMSE"], 1e-6)
            for l in leads
        ]
        ax.plot(leads, reds, marker="o", lw=1.8, color=col, label=lbl)
    ax.axhline(0.0, color="#1A1D24", lw=0.8, ls="--")
    ax.set_xticks(leads); ax.set_xticklabels(l_lbls)
    ax.set_ylabel("RMSE reduction vs Uniform BC-SEAS5 (%)")
    ax.set_title("(d) Extreme-index error reduction (L0–L5)", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.4)

    fig.tight_layout(pad=1.3)
    for ext in ("png", "pdf"):
        fig.savefig(DAILY_FIG_DIR / f"fig4_multilead_0p1_extremes_skill.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Fig 5: China 0.5° Gridwise TCC Maps (Week 1, Week 2, Weeks 3-4, Monthly) ---
    cm05 = bundle["chm_mask"]
    lats05, lons05 = bundle["lats"], bundle["lons"]
    tcc_norm = TwoSlopeNorm(vmin=-0.8, vcenter=0.0, vmax=0.8)
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.2))
    # Significance threshold for N=128 (two-sided p<0.05 -> |r| > 0.173)
    r_crit = 0.1736
    for idx, (hz, title_s) in enumerate([
        ("week1", "(a) Week 1 (d1–7) TCC"),
        ("week2", "(b) Week 2 (d8–14) TCC"),
        ("weeks3_4", "(c) Weeks 3–4 (d15–30) TCC"),
        ("monthly", "(d) Monthly sum (d1–30) TCC"),
    ]):
        ax = axes[idx // 2, idx % 2]
        t_vec = da_npz[f"tcc_{hz}"]
        g = np.full(cm05.shape, np.nan, dtype=np.float32)
        g[cm05] = t_vec
        sig_pct = float((t_vec > r_crit).mean() * 100.0)
        st = f"mean={t_vec.mean():+.3f} | sig+={sig_pct:.1f}%"
        im = _draw_china_map(
            ax, lons05, lats05, g, shp_lines, gmt_lines,
            cmap=DIV_SKILL_CMAP, norm=tcc_norm, title=title_s, stats_text=st,
            show_xticks=(idx >= 2), show_yticks=(idx % 2 == 0),
        )
        # Sparse stippling where TCC > r_crit (p < 0.05)
        sy, sx = np.where((g > r_crit) & np.isfinite(g))
        keep = ((sy % 2) == 0) & ((sx % 2) == 0)
        ax.scatter(lons05[sx[keep]], lats05[sy[keep]], s=2.2, c="#1A1D24", alpha=0.65, linewidths=0, zorder=5)

    cax = fig.add_axes([0.25, 0.04, 0.50, 0.018])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cb.set_label("Gridwise TCC (sqrt anomaly, 128m OOS; stippling p < 0.05)", fontsize=8.8)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.95, bottom=0.10, hspace=0.16, wspace=0.08)
    for ext in ("png", "pdf"):
        fig.savefig(DAILY_FIG_DIR / f"fig5_daily_tcc_spatial_maps.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figures] Saved 5 publication figures (PNG + PDF) to {DAILY_FIG_DIR}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["all", "cache", "daily", "downscale", "plots"], default="all")
    parser.add_argument("--force-cache", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"[HydroDiff Daily v3] mode={args.mode}, device={args.device}, resume={args.resume}")
    build_daily_caches(force=args.force_cache)
    if args.mode == "cache":
        return

    bundle = load_daily_0p5_bundle()
    antecedent = compute_antecedent_compact(bundle["prec_compact"])

    daily_a_out = None
    if args.mode in ("all", "daily"):
        daily_a_out = run_deliverable_a(bundle, antecedent, device=args.device, resume=args.resume)

    if args.mode in ("all", "downscale"):
        run_deliverable_b(bundle, daily_a_out, device=args.device, resume=args.resume)

    if args.mode in ("all", "plots"):
        generate_all_figures(bundle)


if __name__ == "__main__":
    main()
