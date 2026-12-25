"""Stage 1: Deterministic Physics-Guided Mean Priors (HydroDiff v2.0).

Designed for very small monthly climate sample sizes (~200-345 months) with
strong inductive bias and strict zero-leakage fitting on training folds only.

Classes:
    AreaWeightedEOF: Truncated SVD EOF decomposition with sqrt(cos(lat)) weighting.
    PhysLocalMOS: Per-grid-cell + spatial-context Ridge MOS calibration of SEAS5.
    PhysRidgePrior: Land-EOF regularized Ridge regression combining local SEAS5,
        physics-guided predictors, wide-domain EOF PCs, causal SST, and seasonality.
    PhysFiLMResidualNet: Compact PyTorch FiLM-modulated neural prior (~5k-25k params)
        with heavy weight decay, Mixup, CosineAnnealingLR, and EMA (zero test peek).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Utilities: dates, inner time-series CV, area-weighted EOF, EMA
# ---------------------------------------------------------------------------

def extract_month_sincos(dates: Sequence) -> np.ndarray:
    """Return [N, 2] array of (sin, cos) of calendar month (1..12)."""
    months = []
    for d in dates:
        s = str(d)
        # Handle YYYY-MM-DD, YYYY-MM, YYYYMM, numpy datetime64
        digits = "".join(ch for ch in s if ch.isdigit())
        if len(digits) >= 6:
            m = int(digits[4:6])
        else:
            raise ValueError(f"Cannot parse calendar month from date: {d!r}")
        months.append(m)
    m_arr = np.asarray(months, dtype=np.float32)
    angle = 2.0 * np.pi * (m_arr - 1.0) / 12.0
    return np.stack([np.sin(angle), np.cos(angle)], axis=-1).astype(np.float32)


def extract_season_phase(dates: Sequence) -> np.ndarray:
    """Return [N, 4] array of 1st and 2nd calendar-month harmonics."""
    months = []
    for d in dates:
        s = str(d)
        digits = "".join(ch for ch in s if ch.isdigit())
        months.append(int(digits[4:6]))
    m_arr = np.asarray(months, dtype=np.float32)
    a1 = 2.0 * np.pi * (m_arr - 1.0) / 12.0
    a2 = 4.0 * np.pi * (m_arr - 1.0) / 12.0
    return np.stack([np.sin(a1), np.cos(a1), np.sin(a2), np.cos(a2)], axis=-1).astype(np.float32)


def compute_cos_lat_weights(lats: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute normalized sqrt(cos(lat)) weights on valid mask pixels [L]."""
    lats_arr = np.asarray(lats, dtype=np.float64)
    mask_b = np.asarray(mask, dtype=bool)
    if lats_arr.ndim == 1:
        cos_w = np.clip(np.cos(np.deg2rad(lats_arr)), 1e-6, 1.0)
        lat_grid = np.broadcast_to(cos_w[:, None], mask_b.shape)
    else:
        lat_grid = np.clip(np.cos(np.deg2rad(lats_arr)), 1e-6, 1.0)
    w = lat_grid[mask_b]
    w = w / np.mean(w)
    return w.astype(np.float64)


def inner_ts_cv_splits(
    n_samples: int,
    n_splits: int = 4,
    min_train_frac: float = 0.45,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Build expanding-window inner time-series CV splits strictly inside train."""
    idx = np.arange(n_samples)
    min_train = max(24, int(round(n_samples * min_train_frac)))
    rem = n_samples - min_train
    if rem < n_splits * 6:
        n_splits = max(2, rem // 6)
    if n_splits < 2 or rem < 12:
        cut = max(1, int(0.75 * n_samples))
        return [(idx[:cut], idx[cut:])]
    val_size = rem // n_splits
    splits = []
    for k in range(n_splits):
        val_start = min_train + k * val_size
        val_end = n_samples if k == n_splits - 1 else val_start + val_size
        splits.append((idx[:val_start], idx[val_start:val_end]))
    return splits


class StandardScalerNP:
    """Simple leak-free feature standardizer with clipping."""

    def __init__(self, eps: float = 1e-6, clip: float = 5.0):
        self.eps = eps
        self.clip = clip
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "StandardScalerNP":
        Xf = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        self.mean_ = Xf.mean(axis=0, keepdims=True)
        self.std_ = np.maximum(Xf.std(axis=0, keepdims=True), self.eps)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        Xf = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Z = (Xf - self.mean_) / self.std_
        if self.clip is not None:
            Z = np.clip(Z, -self.clip, self.clip)
        return Z.astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class AreaWeightedEOF:
    """Area-weighted truncated SVD EOF projector fitted strictly on train data."""

    def __init__(self, n_components: int = 32, center: bool = True, scale_pcs: bool = False):
        self.n_components = n_components
        self.center = center
        self.scale_pcs = scale_pcs
        self.mean_: Optional[np.ndarray] = None
        self.sqrt_w_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None  # [K, L] weighted space
        self.pc_std_: Optional[np.ndarray] = None      # [K]
        self.explained_var_ratio_: Optional[np.ndarray] = None
        self.mask_: Optional[np.ndarray] = None
        self.spatial_shape_: Optional[Tuple[int, int]] = None

    def _flatten(self, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if X.ndim == 3:
            return X[:, mask]
        if X.ndim == 2:
            return X
        raise ValueError(f"Expected 2D or 3D array, got shape {X.shape}")

    def fit(
        self,
        X: np.ndarray,
        mask: np.ndarray,
        lats: Optional[np.ndarray] = None,
    ) -> "AreaWeightedEOF":
        mask_b = np.asarray(mask, dtype=bool)
        self.mask_ = mask_b
        self.spatial_shape_ = mask_b.shape

        Xf = np.nan_to_num(self._flatten(X, mask_b).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        N, L = Xf.shape

        if lats is not None:
            w = compute_cos_lat_weights(lats, mask_b)
        else:
            w = np.ones(L, dtype=np.float64)
        self.sqrt_w_ = np.sqrt(w)

        if self.center:
            self.mean_ = Xf.mean(axis=0, keepdims=True)
        else:
            self.mean_ = np.zeros((1, L), dtype=np.float64)

        Xc = (Xf - self.mean_) * self.sqrt_w_[None, :]
        K = min(self.n_components, N - 1, L)
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.components_ = Vt[:K]  # [K, L]
        total_var = float(np.sum(S ** 2)) + 1e-12
        self.explained_var_ratio_ = (S[:K] ** 2) / total_var

        pcs_raw = Xc @ self.components_.T
        self.pc_std_ = np.maximum(pcs_raw.std(axis=0), 1e-6)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.components_ is not None and self.mask_ is not None
        Xf = np.nan_to_num(self._flatten(X, self.mask_).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Xc = (Xf - self.mean_) * self.sqrt_w_[None, :]
        pcs = Xc @ self.components_.T
        if self.scale_pcs:
            pcs = pcs / self.pc_std_[None, :]
        return pcs.astype(np.float32)

    def inverse_transform(self, pcs: np.ndarray, to_grid: bool = True) -> np.ndarray:
        assert self.components_ is not None and self.mask_ is not None
        Z = np.asarray(pcs, dtype=np.float64)
        if self.scale_pcs:
            Z = Z * self.pc_std_[None, :]
        Xc = Z @ self.components_
        Xf = Xc / self.sqrt_w_[None, :] + self.mean_
        if not to_grid:
            return Xf.astype(np.float32)
        N = Xf.shape[0]
        H, W = self.spatial_shape_
        out = np.zeros((N, H, W), dtype=np.float32)
        out[:, self.mask_] = Xf.astype(np.float32)
        return out

    def fit_transform(self, X: np.ndarray, mask: np.ndarray, lats: Optional[np.ndarray] = None) -> np.ndarray:
        return self.fit(X, mask, lats).transform(X)


class EMAModel:
    """Exponential moving average tracker for PyTorch module weights."""

    def __init__(self, model: nn.Module, decay: float = 0.94):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for sp, p in zip(self.shadow.parameters(), model.parameters()):
            sp.data.mul_(d).add_(p.data, alpha=1.0 - d)
        for sb, b in zip(self.shadow.buffers(), model.buffers()):
            sb.data.copy_(b.data)


def _ridge_solve(X: np.ndarray, Y: np.ndarray, alpha: float) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form Ridge regression with unpenalized intercept (float64)."""
    Xf = np.asarray(X, dtype=np.float64)
    Yf = np.asarray(Y, dtype=np.float64)
    x_mean = Xf.mean(axis=0, keepdims=True)
    y_mean = Yf.mean(axis=0, keepdims=True)
    Xc = Xf - x_mean
    Yc = Yf - y_mean
    D = Xc.shape[1]
    A = Xc.T @ Xc + alpha * np.eye(D, dtype=np.float64)
    W = np.linalg.solve(A, Xc.T @ Yc)
    b = y_mean - x_mean @ W
    return W, b


def _spatial_box_mean(arr: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Fast NaN-safe box mean over (..., H, W) using PyTorch avg_pool2d."""
    if ksize <= 1:
        return arr
    pad = ksize // 2
    t = torch.from_numpy(np.nan_to_num(arr.astype(np.float32), nan=0.0))
    orig_shape = t.shape
    t2 = t.reshape(-1, 1, orig_shape[-2], orig_shape[-1])
    out = F.avg_pool2d(F.pad(t2, (pad, pad, pad, pad), mode="replicate"), kernel_size=ksize, stride=1)
    return out.reshape(orig_shape).numpy()


def _extract_wide_eofs(
    wide_tr: np.ndarray,
    wide_te: np.ndarray,
    n_pcs_per_var: int = 6,
    max_channels: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract orthogonal EOF PCs per channel from wide domain [N, C, H, W]."""
    assert wide_tr.ndim == 4 and wide_te.ndim == 4
    C = wide_tr.shape[1] if max_channels is None else min(wide_tr.shape[1], max_channels)
    pcs_tr_list, pcs_te_list = [], []
    for c in range(C):
        Xtr = np.nan_to_num(wide_tr[:, c].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Xte = np.nan_to_num(wide_te[:, c].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Ntr, H, W = Xtr.shape
        Xtr_f = Xtr.reshape(Ntr, H * W)
        Xte_f = Xte.reshape(Xte.shape[0], H * W)
        # Skip constant/empty channels
        if np.std(Xtr_f) < 1e-6:
            continue
        mu = Xtr_f.mean(axis=0, keepdims=True)
        Xc_tr = Xtr_f - mu
        Xc_te = Xte_f - mu
        # Gram-matrix SVD when N < D (mathematically identical, 50x faster!)
        if Ntr < Xc_tr.shape[1]:
            G = Xc_tr @ Xc_tr.T  # [Ntr, Ntr]
            eigvals, U = np.linalg.eigh(G)
            order = np.argsort(eigvals)[::-1]
            eigvals = np.maximum(eigvals[order], 0.0)
            U = U[:, order]
            K = min(n_pcs_per_var, Ntr - 1, int(np.sum(eigvals > 1e-12)))
            if K == 0:
                continue
            S = np.sqrt(eigvals[:K])
            Vt = (U[:, :K].T @ Xc_tr) / S[:, None]
            proj_tr = U[:, :K] * S[None, :]
            proj_te = Xc_te @ Vt.T
        else:
            _, S, Vt = np.linalg.svd(Xc_tr, full_matrices=False)
            K = min(n_pcs_per_var, len(S), Ntr - 1)
            proj_tr = Xc_tr @ Vt[:K].T
            proj_te = Xc_te @ Vt[:K].T
        std = np.maximum(proj_tr.std(axis=0, keepdims=True), 1e-6)
        pcs_tr_list.append((proj_tr / std).astype(np.float32))
        pcs_te_list.append((proj_te / std).astype(np.float32))
    if not pcs_tr_list:
        return np.zeros((len(wide_tr), 1), dtype=np.float32), np.zeros((len(wide_te), 1), dtype=np.float32)
    return np.concatenate(pcs_tr_list, axis=1), np.concatenate(pcs_te_list, axis=1)


# ---------------------------------------------------------------------------
# Model 1: PhysLocalMOS (ultra-low-variance local + context Ridge anchor)
# ---------------------------------------------------------------------------

class PhysLocalMOS:
    """Per-grid-cell Ridge MOS calibration with local + spatial-context features.

    Uses a single global regularization strength `alpha` selected strictly via
    expanding inner time-series CV on the training fold.
    """

    def __init__(
        self,
        alphas: Sequence[float] = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0),
        context_ksize: int = 5,
        use_season: bool = True,
        tp_channel_indices: Sequence[int] = (0,),
        n_cv_splits: int = 4,
    ):
        self.alphas = tuple(float(a) for a in alphas)
        self.context_ksize = context_ksize
        self.use_season = use_season
        self.tp_channel_indices = tuple(tp_channel_indices)
        self.n_cv_splits = n_cv_splits
        self.best_alpha_: float = 1000.0

    def _build_local_features(
        self,
        lr_local: np.ndarray,
        dates: Optional[Sequence],
        land_mask: np.ndarray,
    ) -> np.ndarray:
        """Return [N, L, F] array of local + context features on land pixels."""
        X_raw = np.nan_to_num(lr_local.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        # X_raw: [N, C, H, W]
        feats = [X_raw[:, :, land_mask]]  # [N, C, L]
        if self.context_ksize > 1:
            tp_sel = X_raw[:, list(self.tp_channel_indices), :, :]
            tp_ctx = _spatial_box_mean(tp_sel, ksize=self.context_ksize)
            feats.append(tp_ctx[:, :, land_mask])
        if self.use_season and dates is not None:
            sc = extract_month_sincos(dates)  # [N, 2]
            L = int(land_mask.sum())
            sc_exp = np.broadcast_to(sc[:, :, None], (len(sc), 2, L))
            feats.append(sc_exp)
        F_cat = np.concatenate(feats, axis=1)  # [N, F, L]
        return np.transpose(F_cat, (0, 2, 1)).astype(np.float32)  # [N, L, F]

    def _fit_eval_cell_ridge(
        self,
        Xtr: np.ndarray,  # [Ntr, L, F]
        Ytr: np.ndarray,  # [Ntr, L]
        Xev: np.ndarray,  # [Nev, L, F]
        alpha: float,
        stride: int = 1,
    ) -> np.ndarray:
        Ntr, L, D = Xtr.shape
        Nev = Xev.shape[0]
        preds = np.zeros((Nev, L), dtype=np.float32)
        eye = alpha * np.eye(D, dtype=np.float64)
        for j in range(0, L, stride):
            x = Xtr[:, j, :].astype(np.float64)
            y = Ytr[:, j].astype(np.float64)
            xm = x.mean(axis=0, keepdims=True)
            ym = y.mean()
            xc = x - xm
            yc = y - ym
            w = np.linalg.solve(xc.T @ xc + eye, xc.T @ yc)
            preds[:, j] = ((Xev[:, j, :].astype(np.float64) - xm) @ w + ym).astype(np.float32)
        return preds

    def fit_predict(
        self,
        lr_local_tr: np.ndarray,
        y_tr_sq: np.ndarray,
        lr_local_te: np.ndarray,
        land_mask: np.ndarray,
        dates_tr: Optional[Sequence] = None,
        dates_te: Optional[Sequence] = None,
    ) -> Dict[str, Union[np.ndarray, float]]:
        """Fit on train with inner TS-CV and predict on both train (OOF) and test."""
        mask_b = np.asarray(land_mask, dtype=bool)
        H, W = mask_b.shape
        Xtr = self._build_local_features(lr_local_tr, dates_tr, mask_b)
        Xte = self._build_local_features(lr_local_te, dates_te, mask_b)
        Ytr = np.nan_to_num(y_tr_sq[:, mask_b].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        # Subsample every 6th land pixel during inner CV and use vectorized GPU solve
        splits = inner_ts_cv_splits(len(Xtr), n_splits=self.n_cv_splits)
        stride_cv = max(1, Xtr.shape[1] // 600)
        best_alpha = self.alphas[0]
        best_mse = float("inf")
        for alpha in self.alphas:
            sq_errs = []
            for tr_i, va_i in splits:
                p = self._fit_eval_cell_ridge_vec(
                    Xtr[tr_i, ::stride_cv, :],
                    Ytr[tr_i, ::stride_cv],
                    Xtr[va_i, ::stride_cv, :],
                    alpha=alpha,
                )
                sq_errs.append(np.mean((p - Ytr[va_i, ::stride_cv]) ** 2))
            mse = float(np.mean(sq_errs))
            if mse < best_mse:
                best_mse = mse
                best_alpha = alpha
        self.best_alpha_ = best_alpha

        # Full train -> test prediction (per-cell fast batched Cholesky/solve)
        pred_te_flat = self._fit_eval_cell_ridge_vec(Xtr, Ytr, Xte, alpha=best_alpha)
        pred_te = np.zeros((len(Xte), H, W), dtype=np.float32)
        pred_te[:, mask_b] = pred_te_flat

        return {
            "pred_te": pred_te,
            "best_alpha": float(best_alpha),
            "inner_cv_mse": float(best_mse),
        }

    def _fit_eval_cell_ridge_vec(
        self,
        Xtr: np.ndarray,  # [Ntr, L, F]
        Ytr: np.ndarray,  # [Ntr, L]
        Xev: np.ndarray,  # [Nev, L, F]
        alpha: float,
    ) -> np.ndarray:
        """Vectorized per-cell Ridge using torch batched solve on CPU/GPU."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Xt = torch.from_numpy(Xtr).to(device=device, dtype=torch.float64)   # [N, L, F]
        Yt = torch.from_numpy(Ytr).to(device=device, dtype=torch.float64)   # [N, L]
        Xe = torch.from_numpy(Xev).to(device=device, dtype=torch.float64)   # [M, L, F]

        xm = Xt.mean(dim=0, keepdim=True)
        ym = Yt.mean(dim=0, keepdim=True)
        Xc = (Xt - xm).permute(1, 0, 2)        # [L, N, F]
        Yc = (Yt - ym).permute(1, 0).unsqueeze(-1)  # [L, N, 1]

        L, _, F_dim = Xc.shape
        eye = torch.eye(F_dim, device=device, dtype=torch.float64).unsqueeze(0) * alpha
        XtX = torch.bmm(Xc.transpose(1, 2), Xc) + eye    # [L, F, F]
        XtY = torch.bmm(Xc.transpose(1, 2), Yc)          # [L, F, 1]
        W = torch.linalg.solve(XtX, XtY).squeeze(-1)     # [L, F]

        Xec = (Xe - xm).permute(1, 0, 2)                 # [L, M, F]
        pred = torch.bmm(Xec, W.unsqueeze(-1)).squeeze(-1).permute(1, 0) + ym  # [M, L]
        return pred.cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Model 2: PhysRidgePrior (global + ocean + local EOF Ridge regression)
# ---------------------------------------------------------------------------

class PhysRidgePrior:
    """Physics-Guided Multi-Predictor Ridge Prior in China Land-EOF space.

    Combines:
      1. Wide-domain Indo-Pacific-Eurasian EOF PCs (fitted strictly on train)
      2. Local China SEAS5 tp + physics channels EOF PCs (fitted strictly on train)
      3. Strictly causal ERSST v5 ocean indices / PCs
      4. Seasonal sin/cos harmonics
    Optionally blends with a local per-cell PhysLocalMOS anchor using weights
    fitted strictly via inner time-series CV on train.
    """

    def __init__(
        self,
        n_target_eofs: int = 36,
        n_wide_pcs_per_var: int = 5,
        n_local_pcs_per_var: int = 4,
        alphas: Sequence[float] = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0),
        use_local_mos_blend: bool = True,
        n_cv_splits: int = 4,
    ):
        self.n_target_eofs = n_target_eofs
        self.n_wide_pcs_per_var = n_wide_pcs_per_var
        self.n_local_pcs_per_var = n_local_pcs_per_var
        self.alphas = tuple(float(a) for a in alphas)
        self.use_local_mos_blend = use_local_mos_blend
        self.n_cv_splits = n_cv_splits

        self.target_eof_: Optional[AreaWeightedEOF] = None
        self.best_alpha_: float = 300.0
        self.mos_weight_: float = 0.0
        self.scaler_: Optional[StandardScalerNP] = None
        self.feature_dim_: int = 0

    def _build_features(
        self,
        lr_local_tr: np.ndarray,
        lr_local_te: np.ndarray,
        lr_wide_tr: Optional[np.ndarray],
        lr_wide_te: Optional[np.ndarray],
        ersst_tr: Optional[np.ndarray],
        ersst_te: Optional[np.ndarray],
        dates_tr: Optional[Sequence],
        dates_te: Optional[Sequence],
    ) -> Tuple[np.ndarray, np.ndarray]:
        tr_parts, te_parts = [], []

        # Local domain EOF PCs (per channel)
        loc_tr, loc_te = _extract_wide_eofs(
            lr_local_tr, lr_local_te, n_pcs_per_var=self.n_local_pcs_per_var
        )
        tr_parts.append(loc_tr)
        te_parts.append(loc_te)

        # Wide Indo-Pacific-Eurasian domain EOF PCs
        if lr_wide_tr is not None and lr_wide_te is not None:
            w_tr, w_te = _extract_wide_eofs(
                lr_wide_tr, lr_wide_te, n_pcs_per_var=self.n_wide_pcs_per_var
            )
            tr_parts.append(w_tr)
            te_parts.append(w_te)

        # Strictly causal ERSST v5 ocean indices / PCs
        if ersst_tr is not None and ersst_te is not None and ersst_tr.size > 0:
            e_tr = ersst_tr.reshape(len(ersst_tr), -1)
            e_te = ersst_te.reshape(len(ersst_te), -1)
            tr_parts.append(e_tr.astype(np.float32))
            te_parts.append(e_te.astype(np.float32))

        # Seasonal harmonics
        if dates_tr is not None and dates_te is not None:
            tr_parts.append(extract_month_sincos(dates_tr))
            te_parts.append(extract_month_sincos(dates_te))

        Xtr = np.concatenate(tr_parts, axis=1)
        Xte = np.concatenate(te_parts, axis=1)

        scaler = StandardScalerNP(clip=5.0)
        Xtr_s = scaler.fit_transform(Xtr)
        Xte_s = scaler.transform(Xte)
        self.scaler_ = scaler
        self.feature_dim_ = Xtr_s.shape[1]
        return Xtr_s, Xte_s

    def fit_predict(
        self,
        lr_local_tr: np.ndarray,
        y_tr_sq: np.ndarray,
        lr_local_te: np.ndarray,
        land_mask: np.ndarray,
        lats: Optional[np.ndarray] = None,
        lr_wide_tr: Optional[np.ndarray] = None,
        lr_wide_te: Optional[np.ndarray] = None,
        ersst_tr: Optional[np.ndarray] = None,
        ersst_te: Optional[np.ndarray] = None,
        dates_tr: Optional[Sequence] = None,
        dates_te: Optional[Sequence] = None,
        return_oof: bool = False,
    ) -> Dict[str, Union[np.ndarray, float]]:
        """Fit strictly on train fold using inner TS-CV; return test (and optional OOF) predictions."""
        mask_b = np.asarray(land_mask, dtype=bool)
        H, W = mask_b.shape
        Ytr_clean = np.nan_to_num(y_tr_sq.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        # Target area-weighted land EOF (fitted strictly on train)
        eof = AreaWeightedEOF(n_components=self.n_target_eofs, center=True, scale_pcs=False)
        Ytr_eof = eof.fit_transform(Ytr_clean, mask_b, lats)  # [Ntr, K]
        self.target_eof_ = eof

        # Build global feature matrix (strictly train-fitted EOFs & scalers)
        Xtr, Xte = self._build_features(
            lr_local_tr, lr_local_te,
            lr_wide_tr, lr_wide_te,
            ersst_tr, ersst_te,
            dates_tr, dates_te,
        )

        # Inner time-series CV to pick Ridge alpha strictly on train
        splits = inner_ts_cv_splits(len(Xtr), n_splits=self.n_cv_splits)
        best_alpha = self.alphas[0]
        best_mse = float("inf")
        for alpha in self.alphas:
            errs = []
            for tr_i, va_i in splits:
                W_r, b_r = _ridge_solve(Xtr[tr_i], Ytr_eof[tr_i], alpha=alpha)
                pred_va = Xtr[va_i] @ W_r + b_r
                errs.append(np.mean((pred_va - Ytr_eof[va_i]) ** 2))
            mse = float(np.mean(errs))
            if mse < best_mse:
                best_mse = mse
                best_alpha = alpha
        self.best_alpha_ = best_alpha

        # Fit global Ridge on full train
        W_full, b_full = _ridge_solve(Xtr, Ytr_eof, alpha=best_alpha)
        pred_eof_tr = (Xtr @ W_full + b_full).astype(np.float32)
        pred_eof_te = (Xte @ W_full + b_full).astype(np.float32)

        pred_te_global = eof.inverse_transform(pred_eof_te, to_grid=True)
        pred_tr_global = eof.inverse_transform(pred_eof_tr, to_grid=True)

        # Build leak-free OOF predictions on train (for Stage-2 residual diffusion!)
        oof_mask = np.zeros(len(Xtr), dtype=bool)
        oof_pred_tr = pred_tr_global.copy()
        if return_oof:
            for tr_i, va_i in splits:
                W_cv, b_cv = _ridge_solve(Xtr[tr_i], Ytr_eof[tr_i], alpha=best_alpha)
                p_va = (Xtr[va_i] @ W_cv + b_cv).astype(np.float32)
                oof_pred_tr[va_i] = eof.inverse_transform(p_va, to_grid=True)
                oof_mask[va_i] = True

        mos_out = None
        mos_w = 0.0
        pred_te_final = pred_te_global
        if self.use_local_mos_blend:
            mos = PhysLocalMOS(n_cv_splits=self.n_cv_splits)
            mos_out = mos.fit_predict(
                lr_local_tr, Ytr_clean, lr_local_te, mask_b, dates_tr=dates_tr, dates_te=dates_te
            )
            pred_te_mos = mos_out["pred_te"]
            # Estimate inner-CV blend weight strictly on train via last expanding validation splits
            mos_cv_preds, glob_cv_preds, y_cv_list = [], [], []
            Xloc_tr = mos._build_local_features(lr_local_tr, dates_tr, mask_b)
            Ytr_flat = Ytr_clean[:, mask_b]
            for tr_i, va_i in splits:
                W_cv, b_cv = _ridge_solve(Xtr[tr_i], Ytr_eof[tr_i], alpha=best_alpha)
                pg = eof.inverse_transform((Xtr[va_i] @ W_cv + b_cv).astype(np.float32), to_grid=False)
                pm = mos._fit_eval_cell_ridge_vec(
                    Xloc_tr[tr_i], Ytr_flat[tr_i], Xloc_tr[va_i], alpha=mos.best_alpha_
                )
                glob_cv_preds.append(pg)
                mos_cv_preds.append(pm)
                y_cv_list.append(Ytr_flat[va_i])
            pg_all = np.concatenate(glob_cv_preds, axis=0)
            pm_all = np.concatenate(mos_cv_preds, axis=0)
            yt_all = np.concatenate(y_cv_list, axis=0)

            best_w = 0.0
            best_bmse = float("inf")
            for w in np.linspace(0.0, 1.0, 21):
                blend = (1.0 - w) * pg_all + w * pm_all
                bmse = float(np.mean((blend - yt_all) ** 2))
                if bmse < best_bmse:
                    best_bmse = bmse
                    best_w = float(w)
            mos_w = best_w
            self.mos_weight_ = mos_w
            pred_te_final = (1.0 - mos_w) * pred_te_global + mos_w * pred_te_mos

            if return_oof:
                # Re-use inner-CV blend for honest residual targets
                start = 0
                for (_, va_i), pg, pm in zip(splits, glob_cv_preds, mos_cv_preds):
                    bl = (1.0 - mos_w) * pg + mos_w * pm
                    grid_bl = np.zeros((len(va_i), H, W), dtype=np.float32)
                    grid_bl[:, mask_b] = bl
                    oof_pred_tr[va_i] = grid_bl
                    start += len(va_i)

        res: Dict[str, Union[np.ndarray, float]] = {
            "pred_te": pred_te_final.astype(np.float32),
            "pred_te_global": pred_te_global.astype(np.float32),
            "pred_tr_fit": pred_tr_global.astype(np.float32),
            "X_tr": Xtr.astype(np.float32),
            "X_te": Xte.astype(np.float32),
            "best_alpha": float(best_alpha),
            "inner_cv_mse": float(best_mse),
            "mos_weight": float(mos_w),
            "feature_dim": int(Xtr.shape[1]),
        }
        if mos_out is not None:
            res["pred_te_mos"] = mos_out["pred_te"].astype(np.float32)
            res["mos_alpha"] = float(mos_out["best_alpha"])
        if return_oof:
            res["pred_tr_oof"] = oof_pred_tr.astype(np.float32)
            res["oof_mask"] = oof_mask
        return res


# ---------------------------------------------------------------------------
# Model 3: PhysFiLMResidualNet (compact ~5k-25k param PyTorch FiLM prior)
# ---------------------------------------------------------------------------

class _FiLMBlock(nn.Module):
    def __init__(self, hidden_dim: int, cond_dim: int, dropout: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.film = nn.Linear(cond_dim, hidden_dim * 2)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
        h = F.gelu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        return x + self.drop(h)


class PhysFiLMResidualNet(nn.Module):
    """Compact FiLM-modulated physics prior predicting land-EOF coefficients.

    Architecture (~8k-25k trainable parameters depending on input/EOF dims):
      - Linear+LayerNorm branch for dynamic local/wide EOF features
      - Linear+SiLU conditioning branch for causal SST + seasonal sin/cos
      - 2 lightweight FiLM residual blocks with heavy dropout
      - Zero-initialized linear head predicting land-EOF anomaly coefficients
        (optionally as a residual on top of a baseline linear skip connection).
    """

    def __init__(
        self,
        dyn_dim: int,
        cond_dim: int,
        n_eofs: int = 36,
        hidden_dim: int = 48,
        n_blocks: int = 2,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.dyn_proj = nn.Sequential(
            nn.Linear(dyn_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [_FiLMBlock(hidden_dim, hidden_dim, dropout=dropout) for _ in range(n_blocks)]
        )
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, n_eofs)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x_dyn: torch.Tensor, x_cond: torch.Tensor) -> torch.Tensor:
        h = self.dyn_proj(x_dyn)
        c = self.cond_proj(x_cond)
        for blk in self.blocks:
            h = blk(h, c)
        return self.head(self.norm_out(h))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_predict_film_prior(
    X_dyn_tr: np.ndarray,
    X_cond_tr: np.ndarray,
    y_tr_sq: np.ndarray,
    X_dyn_te: np.ndarray,
    X_cond_te: np.ndarray,
    land_mask: np.ndarray,
    lats: Optional[np.ndarray] = None,
    n_eofs: int = 36,
    hidden_dim: int = 48,
    n_blocks: int = 2,
    dropout: float = 0.35,
    epochs: int = 55,
    batch_size: int = 32,
    lr: float = 2e-3,
    weight_decay: float = 8e-2,
    mixup_alpha: float = 0.25,
    ema_decay: float = 0.94,
    seeds: Sequence[int] = (42, 102, 202),
    device: Optional[str] = None,
) -> Dict[str, Union[np.ndarray, int, float]]:
    """Train a multi-seed ensemble of PhysFiLMResidualNet with ZERO peek at test.

    Uses fixed epoch schedule, CosineAnnealingLR, heavy weight decay, Mixup,
    and EMA. Never uses val/test for early stopping or hyperparameter tuning.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    mask_b = np.asarray(land_mask, dtype=bool)
    Ytr_clean = np.nan_to_num(y_tr_sq.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    # Fit EOF and scalers strictly on train
    eof = AreaWeightedEOF(n_components=n_eofs, center=True, scale_pcs=True)
    Y_eof_tr = eof.fit_transform(Ytr_clean, mask_b, lats)  # unit-variance targets [Ntr, K]

    dyn_scaler = StandardScalerNP(clip=5.0)
    cond_scaler = StandardScalerNP(clip=5.0)
    Xd_tr = dyn_scaler.fit_transform(X_dyn_tr)
    Xd_te = dyn_scaler.transform(X_dyn_te)
    Xc_tr = cond_scaler.fit_transform(X_cond_tr)
    Xc_te = cond_scaler.transform(X_cond_te)

    xd_tr_t = torch.from_numpy(Xd_tr).to(dev)
    xc_tr_t = torch.from_numpy(Xc_tr).to(dev)
    y_tr_t = torch.from_numpy(Y_eof_tr).to(dev)
    xd_te_t = torch.from_numpy(Xd_te).to(dev)
    xc_te_t = torch.from_numpy(Xc_te).to(dev)

    # Variance-weighted MSE matching physical EOF energy
    evr = np.asarray(eof.explained_var_ratio_, dtype=np.float32)
    evr_w = evr / (evr.mean() + 1e-12)
    evr_w_t = torch.from_numpy(evr_w).to(dev).unsqueeze(0)

    preds_te_eof = []
    preds_tr_eof = []
    n_params = 0
    N = len(Xd_tr)

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        model = PhysFiLMResidualNet(
            dyn_dim=Xd_tr.shape[1],
            cond_dim=Xc_tr.shape[1],
            n_eofs=Y_eof_tr.shape[1],
            hidden_dim=hidden_dim,
            n_blocks=n_blocks,
            dropout=dropout,
        ).to(dev)
        n_params = count_parameters(model)
        ema = EMAModel(model, decay=ema_decay)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=lr * 0.01
        )

        model.train()
        for _ in range(epochs):
            perm = torch.randperm(N, device=dev)
            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                bd = xd_tr_t[idx]
                bc = xc_tr_t[idx]
                by = y_tr_t[idx]

                if mixup_alpha > 0.0 and len(idx) >= 4:
                    lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                    rp = torch.randperm(len(idx), device=dev)
                    bd = lam * bd + (1.0 - lam) * bd[rp]
                    bc = lam * bc + (1.0 - lam) * bc[rp]
                    by = lam * by + (1.0 - lam) * by[rp]

                pred = model(bd, bc)
                loss = torch.mean(evr_w_t * (pred - by) ** 2)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ema.update(model)
            scheduler.step()

        ema.shadow.eval()
        with torch.no_grad():
            preds_te_eof.append(ema.shadow(xd_te_t, xc_te_t).cpu().numpy())
            preds_tr_eof.append(ema.shadow(xd_tr_t, xc_tr_t).cpu().numpy())

    mean_te_eof = np.mean(preds_te_eof, axis=0)
    mean_tr_eof = np.mean(preds_tr_eof, axis=0)

    return {
        "pred_te": eof.inverse_transform(mean_te_eof, to_grid=True),
        "pred_tr_fit": eof.inverse_transform(mean_tr_eof, to_grid=True),
        "n_params": int(n_params),
        "n_seeds": int(len(seeds)),
    }
