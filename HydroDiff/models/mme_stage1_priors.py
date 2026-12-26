"""Stage 1 Multi-Family Physics-Guided Priors for HydroDiff v3.

Contains 3 diverse, leak-free Stage-1 families + inner-OOF Super-Prior:
  1. MME_Shift_Topo_MOS (Analytical Warm/Cold Regime Engine):
     - Local cell-wise + spatial-shift-gradient + terrain-uplift Ridge MOS
       with pooled + Warm(AMJJAS)/Cold(ONDJFM) shrinkage split
     - Coarse 8x10 Laplacian-regularized MME+Terrain Ridge operator
       (allows neighboring regions to share statistical strength under p ~ n)
     - Global Multi-Sphere EOF Ridge (MME + ocean + fcst_sst + PSL + OMI +
       clean CMFD snow + CHM API) with optional pre-1994 CHM_PRE_V2 EOF basis
     - Strict inner expanding TS-CV convex synthesis + clean OOF residuals
  2. Regime_PhysFiLM_MME (~8k-18k params, 5-seed Cosine+Mixup+EMA zero-peek):
     - Residualized on top of analytical anchor (CRITICAL fix over v2.2!)
     - Wide 4-deg Indo-Pacific-Eurasian MME consensus/spread CNN encoder
     - Zero-init bounded Warm/Cold FiLM conditioned on [Ocean, Snow/API, OMI, Season]
       with cond_drop=0.25 predicting low-rank China EOF residual corrections
     - Dual-target loss (sqrt_std + sqrt_anom variance alignment)
  3. HydroToken_CrossAttn (~12k-24k params, 5-seed Cosine+Mixup+EMA zero-peek):
     - Residualized on top of analytical anchor
     - Low-rank China spatial-EOF / regional queries enriched with static terrain
       embeddings attending over 12 typed physical driver tokens
  4. MME_SuperPrior:
     - Inner-train OOF skill-weighted convex synthesis across Stage-1 families
       with optional mild L2 shrinkage toward the strongest analytical anchor.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize

from HydroDiff.models.physics_prior import (
    AreaWeightedEOF,
    EMAModel,
    StandardScalerNP,
    _ridge_solve,
    count_parameters,
    inner_ts_cv_splits,
)


# ---------------------------------------------------------------------------
# Helpers: EOF basis wrapper (supports pre-1994 CHM_PRE_V2 stabilized basis)
# ---------------------------------------------------------------------------

class FixedOrFitEOF:
    """Area-weighted EOF supporting either train-only SVD or pre-1994 stabilized basis."""

    def __init__(self, n_components: int = 36, scale_pcs: bool = False):
        self.n_components = n_components
        self.scale_pcs = scale_pcs
        self.mean_: Optional[np.ndarray] = None
        self.sqrt_w_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None
        self.pc_std_: Optional[np.ndarray] = None
        self.explained_var_ratio_: Optional[np.ndarray] = None

    def fit(
        self,
        Y_flat: np.ndarray,
        area_weights: np.ndarray,
        pre94_eof: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> "FixedOrFitEOF":
        L = Y_flat.shape[1]
        Y = np.nan_to_num(Y_flat.astype(np.float64), nan=0.0)
        if pre94_eof is not None:
            mu, sqrt_w, vt = pre94_eof
            K = min(self.n_components, vt.shape[0])
            self.mean_ = Y.mean(axis=0, keepdims=True)
            self.sqrt_w_ = sqrt_w.copy()
            self.components_ = vt[:K].copy()
        else:
            self.sqrt_w_ = np.sqrt(area_weights.astype(np.float64) * L)
            self.mean_ = Y.mean(axis=0, keepdims=True)
            Yc = (Y - self.mean_) * self.sqrt_w_[None, :]
            K = min(self.n_components, Yc.shape[0] - 1, L)
            _, S, vt = np.linalg.svd(Yc, full_matrices=False)
            self.components_ = vt[:K]
        Yc = (Y - self.mean_) * self.sqrt_w_[None, :]
        pcs = Yc @ self.components_.T
        self.pc_std_ = np.maximum(pcs.std(axis=0), 1e-6)
        tot_var = float(np.sum(Yc ** 2)) + 1e-12
        self.explained_var_ratio_ = (np.sum(pcs ** 2, axis=0)) / tot_var
        return self

    def transform(self, Y_flat: np.ndarray) -> np.ndarray:
        Y = np.nan_to_num(Y_flat.astype(np.float64), nan=0.0)
        pcs = ((Y - self.mean_) * self.sqrt_w_[None, :]) @ self.components_.T
        if self.scale_pcs:
            pcs = pcs / self.pc_std_[None, :]
        return pcs.astype(np.float32)

    def inverse_transform(self, pcs: np.ndarray) -> np.ndarray:
        Z = np.asarray(pcs, dtype=np.float64)
        if self.scale_pcs:
            Z = Z * self.pc_std_[None, :]
        return ((Z @ self.components_) / self.sqrt_w_[None, :] + self.mean_).astype(np.float32)


def _intra_season_mixup_indices(
    is_warm: torch.Tensor,
    alpha: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample Mixup partner indices strictly within the same Warm/Cold regime."""
    B = is_warm.shape[0]
    perm = torch.arange(B, device=device)
    for flag in (True, False):
        idx = torch.where(is_warm == flag)[0]
        if len(idx) > 1:
            perm[idx] = idx[torch.randperm(len(idx), device=device)]
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    lam = max(lam, 1.0 - lam)  # keep anchor sample >= 0.5
    lam_t = torch.full((B, 1), lam, device=device, dtype=torch.float32)
    return perm, lam_t


def _solve_simplex_weights_oof(
    preds_list: List[np.ndarray],
    y_true: np.ndarray,
    area_w: np.ndarray,
    l2_reg: float = 0.05,
    prior_w: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Solve non-negative simplex weights minimizing area-weighted MSE with L2 shrinkage."""
    K = len(preds_list)
    if K == 1:
        return np.array([1.0], dtype=np.float64)
    if prior_w is None:
        prior_w = np.ones(K, dtype=np.float64) / K
    # Stack (K, T*L) weighted by sqrt(area_w)
    sw = np.sqrt(area_w)[None, :]
    M = np.stack([(p * sw).reshape(-1) for p in preds_list], axis=0).astype(np.float64)
    y = (y_true * sw).reshape(-1).astype(np.float64)
    n_pix = float(y.size)
    G = (M @ M.T) / n_pix
    g = (M @ y) / n_pix
    # Scale l2_reg relative to trace(G)/K (gentle shrinkage so inner OOF truly adapts per lead!)
    reg_scale = l2_reg * max(float(np.trace(G)) / K, 1e-4)

    def obj(w: np.ndarray) -> float:
        return float(w @ G @ w - 2.0 * g @ w + reg_scale * np.sum((w - prior_w) ** 2))

    def grad(w: np.ndarray) -> np.ndarray:
        return 2.0 * (G @ w - g) + 2.0 * reg_scale * (w - prior_w)

    res = minimize(
        obj,
        prior_w.copy(),
        jac=grad,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * K,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-10, "maxiter": 200},
    )
    w_opt = np.clip(res.x, 0.0, 1.0)
    return w_opt / max(w_opt.sum(), 1e-12)


# ---------------------------------------------------------------------------
# Family 1a: Batched Per-Cell Local + Shift-Gradient + Terrain MOS (Warm/Cold)
# ---------------------------------------------------------------------------

def _batched_cell_ridge(
    Xtr: np.ndarray,  # (Ntr, L, F)
    Ytr: np.ndarray,  # (Ntr, L)
    Xev: np.ndarray,  # (Nev, L, F)
    alpha: float,
    device: torch.device,
) -> np.ndarray:
    # Float32 on CPU/GPU is 30-60x faster than consumer-GPU FP64; exact enough with alpha >= 30
    Xt = torch.from_numpy(Xtr.astype(np.float32, copy=False))
    Yt = torch.from_numpy(Ytr.astype(np.float32, copy=False))
    Xe = torch.from_numpy(Xev.astype(np.float32, copy=False))
    xm = Xt.mean(dim=0, keepdim=True)
    ym = Yt.mean(dim=0, keepdim=True)
    Xc = (Xt - xm).permute(1, 0, 2)               # (L, N, F)
    Yc = (Yt - ym).permute(1, 0).unsqueeze(-1)    # (L, N, 1)
    F_dim = Xc.shape[2]
    eye = torch.eye(F_dim, dtype=torch.float32).unsqueeze(0) * float(alpha)
    XtX = torch.bmm(Xc.transpose(1, 2), Xc) + eye
    XtY = torch.bmm(Xc.transpose(1, 2), Yc)
    W = torch.linalg.solve(XtX, XtY).squeeze(-1)
    Xec = (Xe - xm).permute(1, 0, 2)
    pred = torch.bmm(Xec, W.unsqueeze(-1)).squeeze(-1).permute(1, 0) + ym
    return pred.numpy().astype(np.float32)


def _fit_predict_coarse_laplacian_mme(
    mos_tr_flat: np.ndarray,   # (Ntr, L, F)
    y_tr_flat: np.ndarray,     # (Ntr, L)
    mos_te_flat: np.ndarray,   # (Nev, L, F)
    land_mask: np.ndarray,
    terrain_land_z: np.ndarray,  # (10, L)
    splits: List[Tuple[np.ndarray, np.ndarray]],
    area_w: np.ndarray,
    bin_rows: int = 8,
    bin_cols: int = 10,
    device: str = "cuda:0",
) -> Dict:
    """Coarse 8x10 Laplacian-regularized MME+Terrain Ridge operator.

    Pools China land pixels into an 8x10 regional grid, solves a spatially
    coupled Ridge regression penalizing both parameter magnitude (alpha) and
    neighboring-region coefficient differences (lam * D^T D), then projects
    smoothly back to each grid cell's local predictor vector via bilinear-like
    box-assignment weights! Strongly reduces variance under small N (~240-345).
    """
    H, W = land_mask.shape
    Ntr, L, F_dim = mos_tr_flat.shape
    Nev = mos_te_flat.shape[0]

    yy, xx = np.where(land_mask)
    r_idx = np.clip((yy * bin_rows) // H, 0, bin_rows - 1)
    c_idx = np.clip((xx * bin_cols) // W, 0, bin_cols - 1)
    cell_bin = r_idx * bin_cols + c_idx
    active_bins = np.unique(cell_bin)
    B_act = len(active_bins)
    bin_map = {int(b): i for i, b in enumerate(active_bins)}
    pix_to_b = np.array([bin_map[int(b)] for b in cell_bin], dtype=np.int64)

    # Build 2D grid graph Laplacian over active bins
    Lap = np.zeros((B_act, B_act), dtype=np.float64)
    for i, b in enumerate(active_bins):
        br, bc = int(b // bin_cols), int(b % bin_cols)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = (br + dr) * bin_cols + (bc + dc)
            if 0 <= br + dr < bin_rows and 0 <= bc + dc < bin_cols and nb in bin_map:
                j = bin_map[nb]
                Lap[i, i] += 1.0
                Lap[i, j] -= 1.0

    # Pool X and Y per bin for fitting
    # Augment F_dim with small terrain interaction on primary predictor (ch 0)
    ter_sel = terrain_land_z[[0, 1, 4]]  # elev, roughness, slope_mag
    def _augment(X_f: np.ndarray) -> np.ndarray:
        p0 = X_f[:, :, 0:1]  # (N, L, 1)
        inter = p0 * ter_sel.T[None, :, :]  # (N, L, 3)
        return np.concatenate([X_f, inter], axis=2)

    Xtr_a = _augment(mos_tr_flat)
    Xte_a = _augment(mos_te_flat)
    Fa = Xtr_a.shape[2]

    # Precompute sufficient statistics ONCE per inner CV split (strict FP32 for blazing speed!)
    lap_kron = np.kron(Lap.astype(np.float32), np.eye(Fa, dtype=np.float32))
    dim = B_act * Fa
    eye_dim = np.eye(dim, dtype=np.float32)

    def _build_stats(tr_i: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        Xt = Xtr_a[tr_i]
        Yt = y_tr_flat[tr_i]
        xm = np.zeros((B_act, Fa), dtype=np.float32)
        ym = np.zeros(B_act, dtype=np.float32)
        H_mat = np.zeros((dim, dim), dtype=np.float32)
        rhs = np.zeros(dim, dtype=np.float32)
        for bi in range(B_act):
            sel = pix_to_b == bi
            xb = Xt[:, sel, :].reshape(-1, Fa).astype(np.float32, copy=False)
            yb = Yt[:, sel].reshape(-1).astype(np.float32, copy=False)
            w_scale = np.float32(1.0 / max(float(np.sum(sel)), 1.0))
            xm[bi] = xb.mean(axis=0)
            ym[bi] = yb.mean()
            xc = xb - xm[bi][None, :]
            yc = yb - ym[bi]
            s = slice(bi * Fa, (bi + 1) * Fa)
            H_mat[s, s] += (xc.T @ xc) * w_scale
            rhs[s] += (xc.T @ yc) * w_scale
        return H_mat, rhs, xm, ym

    def _solve_from_stats(
        H_t: np.ndarray, rhs_t: np.ndarray, alpha: float, lam: float
    ) -> np.ndarray:
        A = H_t + eye_dim * np.float32(alpha)
        if lam > 0.0:
            A = A + lap_kron * np.float32(lam)
        # Fast float32 Cholesky (symmetric positive-definite since alpha > 0, lam >= 0)
        At = torch.from_numpy(A.astype(np.float32, copy=False))
        bt = torch.from_numpy(rhs_t.astype(np.float32, copy=False)).unsqueeze(-1)
        return torch.linalg.solve(At, bt).squeeze(-1).reshape(B_act, Fa).numpy().astype(np.float32)

    def _apply(X_f: np.ndarray, w_vec: np.ndarray, xm: np.ndarray, ym: np.ndarray) -> np.ndarray:
        wp = w_vec[pix_to_b]      # (L, Fa)
        xmp = xm[pix_to_b]        # (L, Fa)
        ymp = ym[pix_to_b]        # (L,)
        xc = X_f.astype(np.float32, copy=False) - xmp[None, :, :]
        return (np.sum(xc * wp[None, :, :], axis=2) + ymp[None, :]).astype(np.float32)

    split_stats = [_build_stats(tr_i) for tr_i, _ in splits]
    grid_cfg = [(a, l) for a in (100.0, 400.0, 1500.0, 5000.0) for l in (0.0, 200.0, 1000.0, 4000.0)]
    best_cfg = (1500.0, 1000.0)
    best_mse = float("inf")
    for alpha, lam in grid_cfg:
        errs = []
        for (H_t, rhs_t, xm, ym), (_, va_i) in zip(split_stats, splits):
            wv = _solve_from_stats(H_t, rhs_t, alpha, lam)
            pv = _apply(Xtr_a[va_i], wv, xm, ym)
            errs.append(float(np.mean(np.sum(area_w[None, :] * (pv - y_tr_flat[va_i]) ** 2, axis=1))))
        mse = float(np.mean(errs))
        if mse < best_mse:
            best_mse = mse
            best_cfg = (alpha, lam)

    # Full fit & OOF
    H_full, rhs_full, xm_full, ym_full = _build_stats(np.arange(Ntr))
    wv_full = _solve_from_stats(H_full, rhs_full, best_cfg[0], best_cfg[1])
    pred_te = _apply(Xte_a, wv_full, xm_full, ym_full)
    oof_pred = np.zeros((Ntr, L), dtype=np.float32)
    oof_mask = np.zeros(Ntr, dtype=bool)
    for (H_t, rhs_t, xm, ym), (_, va_i) in zip(split_stats, splits):
        wv = _solve_from_stats(H_t, rhs_t, best_cfg[0], best_cfg[1])
        oof_pred[va_i] = _apply(Xtr_a[va_i], wv, xm, ym)
        oof_mask[va_i] = True
    return {
        "pred_te": pred_te,
        "oof_pred": oof_pred,
        "oof_mask": oof_mask,
        "best_alpha": float(best_cfg[0]),
        "best_lap_lam": float(best_cfg[1]),
        "cv_mse": float(best_mse),
        "n_bins": int(B_act),
    }


# ---------------------------------------------------------------------------
# Family 1: MME_Shift_Topo_MOS (Analytical Warm/Cold Regime Engine)
# ---------------------------------------------------------------------------

def fit_predict_mme_shift_topo_mos(
    fd: Dict,
    n_target_eofs: int = 36,
    n_cv_splits: int = 5,
    device: str = "cuda:0",
) -> Dict:
    """Fit analytical Warm/Cold MOS + Coarse Laplacian MME + Global EOF Ridge."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    land_mask = fd["land_mask"]
    area_w = fd["area_weights"]
    y_tr = fd["y_tr_sq"]                  # (Ntr, L)
    Ntr, L = y_tr.shape
    is_warm_tr = fd["is_warm_tr"]
    is_warm_te = fd["is_warm_te"]
    splits = inner_ts_cv_splits(Ntr, n_splits=n_cv_splits, min_train_frac=0.40)

    # --- 1A: Local Shift-Topo MOS (pooled + Warm/Cold regime split shrinkage) ---
    mos_tr_raw = fd["mos_stack_tr"][:, :, land_mask]  # (Ntr, C, L)
    mos_te_raw = fd["mos_stack_te"][:, :, land_mask]  # (Nte, C, L)
    # Add local API memory (ch 0: api_15d) only if enabled for linear MOS/Ridge
    parts_tr = [np.transpose(mos_tr_raw, (0, 2, 1))]
    parts_te = [np.transpose(mos_te_raw, (0, 2, 1))]
    if fd["cfg"]["use_climate_land"] and fd["cfg"].get("include_climate_in_ridge", True):
        parts_tr.append(np.transpose(fd["api_local_tr"][:, :1, :], (0, 2, 1)))
        parts_te.append(np.transpose(fd["api_local_te"][:, :1, :], (0, 2, 1)))
    Xloc_tr = np.concatenate(parts_tr, axis=2).astype(np.float32)  # (Ntr, L, F)
    Xloc_te = np.concatenate(parts_te, axis=2).astype(np.float32)

    alphas_loc = (100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0)
    stride = max(1, L // 650)
    best_a_loc = 1000.0
    best_mse_loc = float("inf")
    for a in alphas_loc:
        errs = []
        for tr_i, va_i in splits:
            p = _batched_cell_ridge(Xloc_tr[tr_i, ::stride, :], y_tr[tr_i, ::stride], Xloc_tr[va_i, ::stride, :], a, dev)
            errs.append(float(np.mean((p - y_tr[va_i, ::stride]) ** 2)))
        m = float(np.mean(errs))
        if m < best_mse_loc:
            best_mse_loc = m
            best_a_loc = a

    # Pooled local MOS OOF & test
    mos_pool_te = _batched_cell_ridge(Xloc_tr, y_tr, Xloc_te, best_a_loc, dev)
    mos_pool_oof = np.zeros_like(y_tr)
    oof_mask = np.zeros(Ntr, dtype=bool)
    for tr_i, va_i in splits:
        mos_pool_oof[va_i] = _batched_cell_ridge(Xloc_tr[tr_i], y_tr[tr_i], Xloc_tr[va_i], best_a_loc, dev)
        oof_mask[va_i] = True

    # Warm / Cold regime-split local MOS (uses higher alpha to prevent halving overfitting)
    def _fit_regime_mos(tr_i: np.ndarray, X_ev: np.ndarray, w_ev: np.ndarray, alpha_reg: float) -> np.ndarray:
        out = np.zeros((len(X_ev), L), dtype=np.float32)
        for flag in (True, False):
            m_tr = tr_i[is_warm_tr[tr_i] == flag]
            m_ev = np.where(w_ev == flag)[0]
            if len(m_ev) == 0:
                continue
            if len(m_tr) < 24:
                out[m_ev] = _batched_cell_ridge(Xloc_tr[tr_i], y_tr[tr_i], X_ev[m_ev], alpha_reg, dev)
            else:
                out[m_ev] = _batched_cell_ridge(Xloc_tr[m_tr], y_tr[m_tr], X_ev[m_ev], alpha_reg, dev)
        return out

    best_a_reg = best_a_loc
    best_reg_w = 0.0
    best_mse_rm = float("inf")
    for a_r in (best_a_loc * 0.5, best_a_loc, best_a_loc * 2.5):
        oof_r = np.zeros_like(y_tr)
        for tr_i, va_i in splits:
            oof_r[va_i] = _fit_regime_mos(tr_i, Xloc_tr[va_i], is_warm_tr[va_i], a_r)
        for rw in (0.0, 0.25, 0.5, 0.75, 1.0):
            bl = (1.0 - rw) * mos_pool_oof[oof_mask] + rw * oof_r[oof_mask]
            mse = float(np.mean(np.sum(area_w[None, :] * (bl - y_tr[oof_mask]) ** 2, axis=1)))
            if mse < best_mse_rm:
                best_mse_rm = mse
                best_a_reg = a_r
                best_reg_w = rw

    mos_reg_oof = np.zeros_like(y_tr)
    for tr_i, va_i in splits:
        mos_reg_oof[va_i] = _fit_regime_mos(tr_i, Xloc_tr[va_i], is_warm_tr[va_i], best_a_reg)
    mos_reg_te = _fit_regime_mos(np.arange(Ntr), Xloc_te, is_warm_te, best_a_reg)

    mos_oof = (1.0 - best_reg_w) * mos_pool_oof + best_reg_w * mos_reg_oof
    mos_te = (1.0 - best_reg_w) * mos_pool_te + best_reg_w * mos_reg_te

    # --- 1B: Coarse 8x10 Laplacian-regularized MME + Terrain Ridge ---
    lap_out = _fit_predict_coarse_laplacian_mme(
        Xloc_tr, y_tr, Xloc_te, land_mask, fd["terrain_land_z"], splits, area_w, device=str(dev)
    )

    # --- 1C: Global Multi-Sphere EOF Ridge (optional pre-1994 CHM_PRE_V2 EOF) ---
    eof_obj = FixedOrFitEOF(n_components=n_target_eofs, scale_pcs=False).fit(
        y_tr, area_w, pre94_eof=fd.get("pre94_eof")
    )
    Ytr_eof = eof_obj.transform(y_tr)
    gx_scaler = StandardScalerNP(clip=5.0)
    Xgl_tr = gx_scaler.fit_transform(fd["global_X_tr"])
    Xgl_te = gx_scaler.transform(fd["global_X_te"])

    alphas_gl = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0)
    best_a_gl = 1000.0
    best_mse_gl = float("inf")
    for a in alphas_gl:
        errs = []
        for tr_i, va_i in splits:
            W_r, b_r = _ridge_solve(Xgl_tr[tr_i], Ytr_eof[tr_i], alpha=a)
            pv = Xgl_tr[va_i] @ W_r + b_r
            errs.append(float(np.mean((pv - Ytr_eof[va_i]) ** 2)))
        m = float(np.mean(errs))
        if m < best_mse_gl:
            best_mse_gl = m
            best_a_gl = a

    W_full, b_full = _ridge_solve(Xgl_tr, Ytr_eof, alpha=best_a_gl)
    glob_te = eof_obj.inverse_transform((Xgl_te @ W_full + b_full).astype(np.float32))
    glob_oof = np.zeros_like(y_tr)
    for tr_i, va_i in splits:
        W_cv, b_cv = _ridge_solve(Xgl_tr[tr_i], Ytr_eof[tr_i], alpha=best_a_gl)
        glob_oof[va_i] = eof_obj.inverse_transform((Xgl_tr[va_i] @ W_cv + b_cv).astype(np.float32))

    # --- 1D: Strict Warm/Cold Global EOF Ridge (on compact driver + dynamic EOFs) ---
    # Regularized with higher alpha; only kept if inner TS-CV improves!
    best_a_glr = best_a_gl * 2.0
    best_mse_glr = float("inf")
    for a in (best_a_gl, best_a_gl * 2.5, best_a_gl * 6.0):
        oof_gr = np.zeros_like(y_tr)
        for tr_i, va_i in splits:
            for flag in (True, False):
                mt = tr_i[is_warm_tr[tr_i] == flag]
                mv = va_i[is_warm_tr[va_i] == flag]
                if len(mv) == 0:
                    continue
                if len(mt) < 30:
                    mt = tr_i
                Wr, br = _ridge_solve(Xgl_tr[mt], Ytr_eof[mt], alpha=a)
                oof_gr[mv] = eof_obj.inverse_transform((Xgl_tr[mv] @ Wr + br).astype(np.float32))
        m = float(np.mean(np.sum(area_w[None, :] * (oof_gr[oof_mask] - y_tr[oof_mask]) ** 2, axis=1)))
        if m < best_mse_glr:
            best_mse_glr = m
            best_a_glr = a

    glob_reg_oof = np.zeros_like(y_tr)
    for tr_i, va_i in splits:
        for flag in (True, False):
            mt = tr_i[is_warm_tr[tr_i] == flag]
            mv = va_i[is_warm_tr[va_i] == flag]
            if len(mv) == 0:
                continue
            if len(mt) < 30:
                mt = tr_i
            Wr, br = _ridge_solve(Xgl_tr[mt], Ytr_eof[mt], alpha=best_a_glr)
            glob_reg_oof[mv] = eof_obj.inverse_transform((Xgl_tr[mv] @ Wr + br).astype(np.float32))

    glob_reg_te = np.zeros((len(Xgl_te), L), dtype=np.float32)
    for flag in (True, False):
        mt = np.where(is_warm_tr == flag)[0]
        me = np.where(is_warm_te == flag)[0]
        if len(me) == 0:
            continue
        if len(mt) < 30:
            mt = np.arange(Ntr)
        Wr, br = _ridge_solve(Xgl_tr[mt], Ytr_eof[mt], alpha=best_a_glr)
        glob_reg_te[me] = eof_obj.inverse_transform((Xgl_te[me] @ Wr + br).astype(np.float32))

    # --- Inner TS-CV optimal convex synthesis of [MOS, CoarseLap, GlobalEOF, GlobalRegimeEOF] ---
    oof_candidates = [mos_oof[oof_mask], lap_out["oof_pred"][oof_mask], glob_oof[oof_mask], glob_reg_oof[oof_mask]]
    w_comb = _solve_simplex_weights_oof(
        oof_candidates, y_tr[oof_mask], area_w, l2_reg=0.002, prior_w=np.array([0.25, 0.30, 0.25, 0.20])
    )
    pred_oof = (
        w_comb[0] * mos_oof
        + w_comb[1] * lap_out["oof_pred"]
        + w_comb[2] * glob_oof
        + w_comb[3] * glob_reg_oof
    ).astype(np.float32)
    pred_te = (
        w_comb[0] * mos_te
        + w_comb[1] * lap_out["pred_te"]
        + w_comb[2] * glob_te
        + w_comb[3] * glob_reg_te
    ).astype(np.float32)

    return {
        "pred_te": pred_te,
        "pred_oof": pred_oof,
        "oof_mask": oof_mask,
        "pred_te_mos": mos_te,
        "pred_oof_mos": mos_oof,
        "pred_te_lap": lap_out["pred_te"],
        "pred_oof_lap": lap_out["oof_pred"],
        "pred_te_glob": glob_te,
        "pred_oof_glob": glob_oof,
        "pred_te_glob_reg": glob_reg_te,
        "pred_oof_glob_reg": glob_reg_oof,
        "weights": [float(x) for x in w_comb],
        "meta": {
            "mos_alpha": float(best_a_loc),
            "mos_regime_w": float(best_reg_w),
            "lap_alpha": float(lap_out["best_alpha"]),
            "lap_lam": float(lap_out["best_lap_lam"]),
            "lap_bins": int(lap_out["n_bins"]),
            "glob_alpha": float(best_a_gl),
            "glob_reg_alpha": float(best_a_glr),
            "weights_mos_lap_glob_glr": [float(x) for x in w_comb],
        },
        "splits": splits,
    }


# ---------------------------------------------------------------------------
# Family 2: Regime_PhysFiLM_MME (~8k-18k params, Residualized Warm/Cold FiLM)
# ---------------------------------------------------------------------------

class _BoundedFiLMBlock(nn.Module):
    def __init__(self, hidden_dim: int, cond_dim: int, dropout: float = 0.35):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.film = nn.Linear(cond_dim, hidden_dim * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(c).chunk(2, dim=-1)
        x = self.norm(h) * (1.0 + 0.4 * torch.tanh(gamma)) + 0.4 * torch.tanh(beta)
        x = self.drop(F.gelu(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return h + x


class RegimePhysFiLMMME(nn.Module):
    """Residualized Warm/Cold FiLM CNN+EOF operator (~10k-18k params).

    Predicts a bounded residual correction Δz_eof on top of the analytical
    MME_Shift_Topo_MOS anchor so small-sample optimization NEVER collapses
    below the analytical dynamical prior!
    """

    def __init__(
        self,
        wide_ch: int,
        dyn_dim: int,
        cond_dim: int,
        n_eofs: int = 32,
        hidden_dim: int = 36,
        dropout: float = 0.40,
    ):
        super().__init__()
        # Compact 4-deg Indo-Pacific-Eurasian consensus/spread CNN encoder
        self.wide_cnn = nn.Sequential(
            nn.Conv2d(wide_ch, 10, kernel_size=3, padding=1),
            nn.GroupNorm(2, 10),
            nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(10, 14, kernel_size=3, padding=1),
            nn.GroupNorm(2, 14),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 3)),
            nn.Flatten(),
        )
        cnn_out = 14 * 6
        self.dyn_proj = nn.Sequential(
            nn.Linear(dyn_dim + cnn_out, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cond_warm = nn.Sequential(nn.Linear(cond_dim, hidden_dim), nn.SiLU())
        self.cond_cold = nn.Sequential(nn.Linear(cond_dim, hidden_dim), nn.SiLU())
        self.blk1 = _BoundedFiLMBlock(hidden_dim, hidden_dim, dropout=dropout)
        self.blk2 = _BoundedFiLMBlock(hidden_dim, hidden_dim, dropout=dropout)
        self.norm_out = nn.LayerNorm(hidden_dim)
        # Separate zero-init Warm / Cold EOF residual heads + learnable small gate
        self.head_warm = nn.Linear(hidden_dim, n_eofs)
        self.head_cold = nn.Linear(hidden_dim, n_eofs)
        nn.init.zeros_(self.head_warm.weight)
        nn.init.zeros_(self.head_warm.bias)
        nn.init.zeros_(self.head_cold.weight)
        nn.init.zeros_(self.head_cold.bias)

    def forward(
        self,
        wide_x: torch.Tensor,
        dyn_x: torch.Tensor,
        cond_x: torch.Tensor,
        is_warm: torch.Tensor,
    ) -> torch.Tensor:
        w_feat = self.wide_cnn(wide_x)
        h = self.dyn_proj(torch.cat([dyn_x, w_feat], dim=-1))
        wm = is_warm.float().unsqueeze(-1)
        c = wm * self.cond_warm(cond_x) + (1.0 - wm) * self.cond_cold(cond_x)
        h = self.blk1(h, c)
        h = self.blk2(h, c)
        hn = self.norm_out(h)
        out_w = self.head_warm(hn)
        out_c = self.head_cold(hn)
        return wm * out_w + (1.0 - wm) * out_c


def _dual_target_residual_loss(
    pred_r_eof: torch.Tensor,
    true_r_eof: torch.Tensor,
    evr_w: torch.Tensor,
    pred_total_eof: torch.Tensor,
    true_total_eof: torch.Tensor,
    cos_weight: float = 0.08,
) -> torch.Tensor:
    """Dual-target loss: variance-weighted residual MSE + gentle spatial cosine/ACC alignment."""
    mse_r = torch.mean(evr_w * (pred_r_eof - true_r_eof) ** 2)
    # Cosine similarity in area-weighted EOF space approximates spatial ACC!
    dot = torch.sum(pred_total_eof * true_total_eof, dim=-1)
    n_p = torch.sqrt(torch.sum(pred_total_eof ** 2, dim=-1) + 1e-6)
    n_t = torch.sqrt(torch.sum(true_total_eof ** 2, dim=-1) + 1e-6)
    acc_loss = torch.mean(1.0 - dot / (n_p * n_t))
    # Gentle amplitude penalty preventing inflated noise
    l2_res = torch.mean(pred_r_eof ** 2)
    return mse_r + cos_weight * acc_loss + 0.08 * l2_res


def train_predict_regime_film_mme(
    fd: Dict,
    anchor_oof: np.ndarray,
    anchor_te: np.ndarray,
    oof_mask: np.ndarray,
    n_eofs: int = 32,
    hidden_dim: int = 36,
    epochs: int = 75,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    weight_decay: float = 1.2e-1,
    mixup_alpha: float = 0.35,
    cond_drop: float = 0.25,
    ema_decay: float = 0.94,
    seeds: Sequence[int] = (11, 22, 33, 44, 55),
    device: str = "cuda:0",
    return_oof: bool = False,
) -> Dict:
    """Train 5-seed zero-peek Regime_PhysFiLM_MME predicting residual over anchor."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    area_w = fd["area_weights"]
    sub = np.asarray(oof_mask, dtype=bool)
    y_tr_all = fd["y_tr_sq"]
    r_tr_sub = y_tr_all[sub] - anchor_oof[sub]

    eof_obj = FixedOrFitEOF(n_components=n_eofs, scale_pcs=True).fit(r_tr_sub, area_w, pre94_eof=fd.get("pre94_eof"))
    r_eof_sub = eof_obj.transform(r_tr_sub)
    # Also compute total target EOFs in unscaled space for cosine ACC loss
    eof_tot = FixedOrFitEOF(n_components=n_eofs, scale_pcs=False).fit(y_tr_all[sub], area_w, pre94_eof=fd.get("pre94_eof"))
    anc_tot_sub = eof_tot.transform(anchor_oof[sub])
    true_tot_sub = eof_tot.transform(y_tr_all[sub])
    pc_scale_r = torch.from_numpy((eof_obj.pc_std_[:r_eof_sub.shape[1]]).astype(np.float32)).to(dev).unsqueeze(0)
    # Projection matrix from residual EOF (unscaled) to total EOF
    proj_mat = (eof_obj.components_ @ eof_tot.components_.T).astype(np.float32)
    proj_t = torch.from_numpy(proj_mat).to(dev)

    # Compact wide consensus + spread tensor (select core channels: tp, h200, h500, u850, v850, mfc)
    wide_idx = [0, 1, 2, 6, 7, 10]
    w_cons_tr = fd["mme_wide_cons_tr"][sub][:, wide_idx]
    w_spr_tr = fd["mme_wide_spread_tr"][sub][:, [0, 2]]
    W_tr = np.concatenate([w_cons_tr, w_spr_tr], axis=1).astype(np.float32)
    W_te = np.concatenate([fd["mme_wide_cons_te"][:, wide_idx], fd["mme_wide_spread_te"][:, [0, 2]]], axis=1).astype(np.float32)

    # Compact dynamic features: top global EOF PCs + local anchor EOF PCs
    anc_pc_tr = eof_tot.transform(anchor_oof[sub])
    anc_pc_te = eof_tot.transform(anchor_te)
    dyn_raw_tr = np.concatenate([fd["token_groups_tr"]["mme_cons_eof"][sub], fd["token_groups_tr"]["seas5_eof"][sub], fd["token_groups_tr"]["cfsv2_eof"][sub], anc_pc_tr[:, :10]], axis=1)
    dyn_raw_te = np.concatenate([fd["token_groups_te"]["mme_cons_eof"], fd["token_groups_te"]["seas5_eof"], fd["token_groups_te"]["cfsv2_eof"], anc_pc_te[:, :10]], axis=1)
    d_sc = StandardScalerNP(clip=5.0)
    c_sc = StandardScalerNP(clip=5.0)
    D_tr = d_sc.fit_transform(dyn_raw_tr)
    D_te = d_sc.transform(dyn_raw_te)
    C_tr = c_sc.fit_transform(fd["driver_cond_tr"][sub])
    C_te = c_sc.transform(fd["driver_cond_te"])

    W_tr_t = torch.from_numpy(W_tr).to(dev)
    D_tr_t = torch.from_numpy(D_tr).to(dev)
    C_tr_t = torch.from_numpy(C_tr).to(dev)
    warm_tr_t = torch.from_numpy(fd["is_warm_tr"][sub]).to(dev)
    r_tr_t = torch.from_numpy(r_eof_sub).to(dev)
    anc_tot_t = torch.from_numpy(anc_tot_sub).to(dev)
    true_tot_t = torch.from_numpy(true_tot_sub).to(dev)

    W_te_t = torch.from_numpy(W_te).to(dev)
    D_te_t = torch.from_numpy(D_te).to(dev)
    C_te_t = torch.from_numpy(C_te).to(dev)
    warm_te_t = torch.from_numpy(fd["is_warm_te"]).to(dev)

    evr = np.asarray(eof_obj.explained_var_ratio_, dtype=np.float32)
    evr_w = evr / max(float(evr.mean()), 1e-8)
    evr_w_t = torch.from_numpy(evr_w).to(dev).unsqueeze(0)

    def _fit_one_subset(keep_idx: np.ndarray, eval_W: torch.Tensor, eval_D: torch.Tensor, eval_C: torch.Tensor, eval_warm: torch.Tensor, run_seeds: Sequence[int]) -> Tuple[np.ndarray, int]:
        ki = torch.from_numpy(keep_idx).to(dev)
        N_k = len(keep_idx)
        preds_eof = []
        n_params = 0
        for sd in run_seeds:
            torch.manual_seed(sd)
            np.random.seed(sd)
            model = RegimePhysFiLMMME(
                wide_ch=W_tr.shape[1],
                dyn_dim=D_tr.shape[1],
                cond_dim=C_tr.shape[1],
                n_eofs=r_eof_sub.shape[1],
                hidden_dim=hidden_dim,
                dropout=0.40,
            ).to(dev)
            n_params = count_parameters(model)
            ema = EMAModel(model, decay=ema_decay)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
            model.train()
            for _ in range(epochs):
                perm = ki[torch.randperm(N_k, device=dev)]
                for st in range(0, N_k, batch_size):
                    idx = perm[st : st + batch_size]
                    wb, db, cb, wm_b = W_tr_t[idx], D_tr_t[idx], C_tr_t[idx], warm_tr_t[idx]
                    rb, at_b, tt_b = r_tr_t[idx], anc_tot_t[idx], true_tot_t[idx]
                    if mixup_alpha > 0 and len(idx) > 3:
                        p_idx, lam = _intra_season_mixup_indices(wm_b, mixup_alpha, dev)
                        lam_w = lam.view(-1, 1, 1, 1)
                        wb = lam_w * wb + (1.0 - lam_w) * wb[p_idx]
                        db = lam * db + (1.0 - lam) * db[p_idx]
                        cb = lam * cb + (1.0 - lam) * cb[p_idx]
                        rb = lam * rb + (1.0 - lam) * rb[p_idx]
                        at_b = lam * at_b + (1.0 - lam) * at_b[p_idx]
                        tt_b = lam * tt_b + (1.0 - lam) * tt_b[p_idx]
                    if cond_drop > 0:
                        keep_c = (torch.rand(len(idx), 1, device=dev) >= cond_drop).float()
                        cb = cb * keep_c
                    pred_r = model(wb, db, cb, wm_b)
                    pred_tot = at_b + (pred_r * pc_scale_r) @ proj_t
                    loss = _dual_target_residual_loss(pred_r, rb, evr_w_t, pred_tot, tt_b)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    ema.update(model)
                sched.step()
            ema.shadow.eval()
            with torch.no_grad():
                pe = ema.shadow(eval_W, eval_D, eval_C, eval_warm).cpu().numpy()
            preds_eof.append(pe)
        mean_r = np.mean(preds_eof, axis=0)
        return eof_obj.inverse_transform(mean_r), n_params

    # Full training fit -> test residual
    r_te_grid, n_params = _fit_one_subset(np.arange(len(r_tr_sub)), W_te_t, D_te_t, C_te_t, warm_te_t, seeds)
    # Apply conservative residual gain shrinkage (learned on inner OOF when return_oof=True)
    gain = 1.0
    oof_full = anchor_oof.copy()
    if return_oof:
        sub_idx = np.where(sub)[0]
        # 3-block sequential inner OOF strictly inside sub
        r_oof_sub = np.zeros_like(r_tr_sub)
        n_sub = len(sub_idx)
        cuts = np.array_split(np.arange(n_sub), 3)
        for k in range(3):
            va_k = cuts[k]
            tr_k = np.concatenate([cuts[j] for j in range(3) if j != k])
            va_t = torch.from_numpy(va_k).to(dev)
            rk, _ = _fit_one_subset(tr_k, W_tr_t[va_t], D_tr_t[va_t], C_tr_t[va_t], warm_tr_t[va_t], seeds[:3])
            r_oof_sub[va_k] = rk
        # Optimal non-negative shrinkage gain g in [0, 1] strictly minimizing MSE on OOF
        sw = area_w[None, :]
        num = float(np.sum(sw * r_oof_sub * r_tr_sub))
        den = float(np.sum(sw * r_oof_sub * r_oof_sub))
        gain = float(np.clip(num / max(den, 1e-8), 0.0, 1.0))
        oof_full[sub_idx] = anchor_oof[sub_idx] + gain * r_oof_sub

    pred_te = (anchor_te + gain * r_te_grid).astype(np.float32)
    return {
        "pred_te": pred_te,
        "pred_oof": oof_full.astype(np.float32),
        "resid_gain": float(gain),
        "n_params": int(n_params),
    }


# ---------------------------------------------------------------------------
# Family 3: HydroToken_CrossAttn (~12k-24k params, Physical-Token Cross-Attn)
# ---------------------------------------------------------------------------

class HydroTokenCrossAttn(nn.Module):
    """Compact Physical-Token Cross-Attention Residual Operator.

    China spatial-EOF queries (enriched with static DEM terrain embeddings)
    attend over 12 typed physical driver tokens (SEAS5, CFSv2, MME consensus,
    MME spread, wide circulation, ERSST, fcst_sst, PSL, snow, API, OMI MJO,
    season) to produce a regularized residual correction Δz_eof.
    """

    def __init__(
        self,
        token_dims: Sequence[int],
        n_eofs: int = 32,
        d_model: int = 32,
        n_heads: int = 4,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.n_eofs = n_eofs
        self.d_model = d_model
        self.tok_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(td, d_model), nn.LayerNorm(d_model), nn.GELU())
            for td in token_dims
        ])
        self.tok_type_emb = nn.Parameter(torch.randn(1, len(token_dims), d_model) * 0.02)
        # Learnable EOF queries (initialized small) + terrain projection (10 -> d_model)
        self.eof_queries = nn.Parameter(torch.randn(1, n_eofs, d_model) * 0.05)
        self.terrain_proj = nn.Linear(10, d_model)
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        # Warm/Cold regime scalar heads per EOF mode (zero-initialized!)
        self.head_warm = nn.Linear(d_model, 1)
        self.head_cold = nn.Linear(d_model, 1)
        nn.init.zeros_(self.head_warm.weight)
        nn.init.zeros_(self.head_warm.bias)
        nn.init.zeros_(self.head_cold.weight)
        nn.init.zeros_(self.head_cold.bias)

    def forward(
        self,
        tokens_list: List[torch.Tensor],
        eof_terrain_emb: torch.Tensor,  # (n_eofs, 10)
        is_warm: torch.Tensor,
    ) -> torch.Tensor:
        B = tokens_list[0].shape[0]
        kv = torch.stack([p(t) for p, t in zip(self.tok_projs, tokens_list)], dim=1) + self.tok_type_emb
        kv = self.kv_norm(kv)
        q_base = self.eof_queries + self.terrain_proj(eof_terrain_emb).unsqueeze(0)  # (1, K, d)
        q = self.q_norm(q_base.expand(B, -1, -1))
        attn_out, _ = self.attn(q, kv, kv, need_weights=False)
        h = q + attn_out
        h = h + self.ffn(h)
        ow = self.head_warm(h).squeeze(-1)  # (B, K)
        oc = self.head_cold(h).squeeze(-1)
        wm = is_warm.float().unsqueeze(-1)
        return wm * ow + (1.0 - wm) * oc


TOKEN_ORDER = (
    "seas5_eof", "cfsv2_eof", "mme_cons_eof", "mme_spread_eof", "wide_circ",
    "ocean_ersst", "fcst_sst", "psl", "snow", "api", "omi_mjo", "season",
)


def train_predict_hydrotoken_crossattn(
    fd: Dict,
    anchor_oof: np.ndarray,
    anchor_te: np.ndarray,
    oof_mask: np.ndarray,
    n_eofs: int = 32,
    d_model: int = 28,
    n_heads: int = 4,
    epochs: int = 75,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    weight_decay: float = 1.0e-1,
    mixup_alpha: float = 0.35,
    tok_drop: float = 0.15,
    ema_decay: float = 0.94,
    seeds: Sequence[int] = (101, 202, 303, 404, 505),
    device: str = "cuda:0",
    return_oof: bool = False,
) -> Dict:
    """Train 5-seed zero-peek HydroToken_CrossAttn residual operator."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    area_w = fd["area_weights"]
    sub = np.asarray(oof_mask, dtype=bool)
    y_tr_all = fd["y_tr_sq"]
    r_tr_sub = y_tr_all[sub] - anchor_oof[sub]

    eof_obj = FixedOrFitEOF(n_components=n_eofs, scale_pcs=True).fit(r_tr_sub, area_w, pre94_eof=fd.get("pre94_eof"))
    r_eof_sub = eof_obj.transform(r_tr_sub)
    eof_tot = FixedOrFitEOF(n_components=n_eofs, scale_pcs=False).fit(y_tr_all[sub], area_w, pre94_eof=fd.get("pre94_eof"))
    anc_tot_sub = eof_tot.transform(anchor_oof[sub])
    true_tot_sub = eof_tot.transform(y_tr_all[sub])
    pc_scale_r = torch.from_numpy((eof_obj.pc_std_[:r_eof_sub.shape[1]]).astype(np.float32)).to(dev).unsqueeze(0)
    proj_t = torch.from_numpy((eof_obj.components_ @ eof_tot.components_.T).astype(np.float32)).to(dev)

    # Terrain embedding projected onto each spatial EOF loading (K, 10)
    ter_z = fd["terrain_land_z"]  # (10, L)
    # Absolute normalized loadings highlight which terrain each EOF lives on
    load_abs = np.abs(eof_obj.components_)
    load_abs = load_abs / np.maximum(load_abs.sum(axis=1, keepdims=True), 1e-8)
    eof_ter = (load_abs @ ter_z.T).astype(np.float32)  # (K, 10)
    eof_ter_t = torch.from_numpy(eof_ter).to(dev)

    # Scale each token group strictly on train
    tok_tr_t, tok_te_t, tok_dims = [], [], []
    for k in TOKEN_ORDER:
        sc = StandardScalerNP(clip=5.0)
        xt = sc.fit_transform(fd["token_groups_tr"][k][sub])
        xe = sc.transform(fd["token_groups_te"][k])
        tok_tr_t.append(torch.from_numpy(xt).to(dev))
        tok_te_t.append(torch.from_numpy(xe).to(dev))
        tok_dims.append(int(xt.shape[1]))

    warm_tr_t = torch.from_numpy(fd["is_warm_tr"][sub]).to(dev)
    warm_te_t = torch.from_numpy(fd["is_warm_te"]).to(dev)
    r_tr_t = torch.from_numpy(r_eof_sub).to(dev)
    anc_tot_t = torch.from_numpy(anc_tot_sub).to(dev)
    true_tot_t = torch.from_numpy(true_tot_sub).to(dev)

    evr = np.asarray(eof_obj.explained_var_ratio_, dtype=np.float32)
    evr_w_t = torch.from_numpy(evr / max(float(evr.mean()), 1e-8)).to(dev).unsqueeze(0)

    def _fit_one(keep_idx: np.ndarray, eval_toks: List[torch.Tensor], eval_warm: torch.Tensor, run_seeds: Sequence[int]) -> Tuple[np.ndarray, int]:
        ki = torch.from_numpy(keep_idx).to(dev)
        N_k = len(keep_idx)
        preds = []
        n_params = 0
        for sd in run_seeds:
            torch.manual_seed(sd)
            np.random.seed(sd)
            model = HydroTokenCrossAttn(
                token_dims=tok_dims,
                n_eofs=r_eof_sub.shape[1],
                d_model=d_model,
                n_heads=n_heads,
                dropout=0.35,
            ).to(dev)
            n_params = count_parameters(model)
            ema = EMAModel(model, decay=ema_decay)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
            model.train()
            for _ in range(epochs):
                perm = ki[torch.randperm(N_k, device=dev)]
                for st in range(0, N_k, batch_size):
                    idx = perm[st : st + batch_size]
                    tb = [t[idx] for t in tok_tr_t]
                    wm_b = warm_tr_t[idx]
                    rb, at_b, tt_b = r_tr_t[idx], anc_tot_t[idx], true_tot_t[idx]
                    if mixup_alpha > 0 and len(idx) > 3:
                        p_idx, lam = _intra_season_mixup_indices(wm_b, mixup_alpha, dev)
                        tb = [lam * t + (1.0 - lam) * t[p_idx] for t in tb]
                        rb = lam * rb + (1.0 - lam) * rb[p_idx]
                        at_b = lam * at_b + (1.0 - lam) * at_b[p_idx]
                        tt_b = lam * tt_b + (1.0 - lam) * tt_b[p_idx]
                    if tok_drop > 0:
                        # Randomly drop non-MME physical tokens (indices 4..10)
                        tb_d = []
                        for ti, t_item in enumerate(tb):
                            if 4 <= ti <= 10:
                                km = (torch.rand(len(idx), 1, device=dev) >= tok_drop).float()
                                tb_d.append(t_item * km)
                            else:
                                tb_d.append(t_item)
                        tb = tb_d
                    pred_r = model(tb, eof_ter_t, wm_b)
                    pred_tot = at_b + (pred_r * pc_scale_r) @ proj_t
                    loss = _dual_target_residual_loss(pred_r, rb, evr_w_t, pred_tot, tt_b)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    ema.update(model)
                sched.step()
            ema.shadow.eval()
            with torch.no_grad():
                preds.append(ema.shadow(eval_toks, eof_ter_t, eval_warm).cpu().numpy())
        return eof_obj.inverse_transform(np.mean(preds, axis=0)), n_params

    r_te_grid, n_params = _fit_one(np.arange(len(r_tr_sub)), tok_te_t, warm_te_t, seeds)
    gain = 1.0
    oof_full = anchor_oof.copy()
    if return_oof:
        sub_idx = np.where(sub)[0]
        r_oof_sub = np.zeros_like(r_tr_sub)
        cuts = np.array_split(np.arange(len(sub_idx)), 3)
        for k in range(3):
            va_k = cuts[k]
            tr_k = np.concatenate([cuts[j] for j in range(3) if j != k])
            va_t = torch.from_numpy(va_k).to(dev)
            rk, _ = _fit_one(tr_k, [t[va_t] for t in tok_tr_t], warm_tr_t[va_t], seeds[:3])
            r_oof_sub[va_k] = rk
        sw = area_w[None, :]
        num = float(np.sum(sw * r_oof_sub * r_tr_sub))
        den = float(np.sum(sw * r_oof_sub * r_oof_sub))
        gain = float(np.clip(num / max(den, 1e-8), 0.0, 1.0))
        oof_full[sub_idx] = anchor_oof[sub_idx] + gain * r_oof_sub

    pred_te = (anchor_te + gain * r_te_grid).astype(np.float32)
    return {
        "pred_te": pred_te,
        "pred_oof": oof_full.astype(np.float32),
        "resid_gain": float(gain),
        "n_params": int(n_params),
    }


def synthesize_super_prior(
    oof_dict: Dict[str, np.ndarray],
    te_dict: Dict[str, np.ndarray],
    y_tr: np.ndarray,
    oof_mask: np.ndarray,
    area_w: np.ndarray,
    l2_reg: float = 0.08,
) -> Dict:
    """Strict inner-train OOF convex synthesis of Stage-1 families."""
    names = list(oof_dict.keys())
    oofs = [oof_dict[k][oof_mask] for k in names]
    prior_w = np.ones(len(names), dtype=np.float64) / len(names)
    if "mme_shift_topo" in names:
        prior_w[:] = 0.25 / max(len(names) - 1, 1)
        prior_w[names.index("mme_shift_topo")] = 0.75
    w_opt = _solve_simplex_weights_oof(oofs, y_tr[oof_mask], area_w, l2_reg=l2_reg, prior_w=prior_w)
    pred_oof = np.zeros_like(y_tr)
    pred_te = np.zeros_like(next(iter(te_dict.values())))
    for k, w in zip(names, w_opt):
        pred_oof += float(w) * oof_dict[k]
        pred_te += float(w) * te_dict[k]
    return {
        "pred_oof": pred_oof.astype(np.float32),
        "pred_te": pred_te.astype(np.float32),
        "weights": {k: float(w) for k, w in zip(names, w_opt)},
    }
