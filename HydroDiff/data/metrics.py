"""Meteorological and Hydrological Spatial & Probabilistic Evaluation Metrics.

Includes:
- Backward-compatible unweighted helpers: ``compute_acc``, ``compute_rmse``,
  ``compute_mae``, ``compute_spatial_metrics``.
- Leak-free ``PrecipitationTransforms`` mirroring Lead1_Forecast:
  ``sqrt_std`` (std floor 0.25), ``sqrt_anom``, ``abs_anom``, ``log1p_std``
  (std floor 0.15), ``spi`` (25 empirical quantile knots), ``signed_log1p``,
  and climatological-variance Jensen correction on inverse transforms.
- Area-weighted (cos(lat)) verification metrics across physical mm, ``sqrt_std``,
  and SPI-1 spaces: ``dACC_sq``, ``dTCC_sq``, ``dMSESS_sq``, ``rmse_mm``,
  ``mae_mm``, ``msess_mm_vs_clim``, ``msess_mm_vs_seas5``, ``acc_abs``,
  ``acc_spi``, ``hss3_cal``, ``amp_ratio_sq``, ``csi_eq_amp``.
- Probabilistic ensemble metrics: ``compute_crps_ensemble`` (fair empirical CRPS)
  and ``compute_ssr`` (Spread-Skill Ratio).
- Fair self-climatology SEAS5 baseline evaluation and paired Wilcoxon +
  year-block bootstrap significance testing.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
from scipy.stats import norm, t as student_t, wilcoxon


def to_numpy(tensor_or_array: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    """Convert tensor to numpy array if needed."""
    if isinstance(tensor_or_array, torch.Tensor):
        return tensor_or_array.detach().cpu().numpy()
    return np.asarray(tensor_or_array)


# ---------------------------------------------------------------------------
# Backward-compatible unweighted metrics
# ---------------------------------------------------------------------------

def compute_acc(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray],
    mask: Union[torch.Tensor, np.ndarray],
) -> float:
    """Compute Anomaly Correlation Coefficient (ACC) over valid masked pixels."""
    p = to_numpy(pred)
    t = to_numpy(target)
    m = to_numpy(mask).astype(bool)

    valid_p = p[m]
    valid_t = t[m]
    if valid_p.size == 0 or valid_t.size == 0:
        return 0.0

    p_anom = valid_p - np.mean(valid_p)
    t_anom = valid_t - np.mean(valid_t)
    var_p = np.sum(p_anom ** 2)
    var_t = np.sum(t_anom ** 2)
    if var_p < 1e-12 or var_t < 1e-12:
        return 0.0

    acc = np.sum(p_anom * t_anom) / np.sqrt(var_p * var_t)
    return float(np.clip(acc, -1.0, 1.0))


def compute_rmse(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray],
    mask: Union[torch.Tensor, np.ndarray],
) -> float:
    """Compute Root Mean Squared Error (RMSE) over valid masked pixels."""
    p = to_numpy(pred)
    t = to_numpy(target)
    m = to_numpy(mask).astype(bool)
    diff = p[m] - t[m]
    if diff.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(diff ** 2)))


def compute_mae(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray],
    mask: Union[torch.Tensor, np.ndarray],
) -> float:
    """Compute Mean Absolute Error (MAE) over valid masked pixels."""
    p = to_numpy(pred)
    t = to_numpy(target)
    m = to_numpy(mask).astype(bool)
    diff = np.abs(p[m] - t[m])
    if diff.size == 0:
        return 0.0
    return float(np.mean(diff))


def compute_spatial_metrics(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray],
    mask: Union[torch.Tensor, np.ndarray],
) -> Dict[str, float]:
    """Compute a complete dictionary of unweighted spatial evaluation metrics."""
    p = to_numpy(pred)
    t = to_numpy(target)
    m = to_numpy(mask).astype(bool)
    valid_p = p[m]
    valid_t = t[m]

    if valid_p.size == 0 or valid_t.size == 0:
        return {
            "acc": 0.0,
            "rmse": 0.0,
            "mae": 0.0,
            "gt_mean": 0.0,
            "gt_std": 0.0,
            "pred_mean": 0.0,
            "pred_std": 0.0,
            "bias": 0.0,
            "amplitude_ratio": 1.0,
        }

    acc = compute_acc(p, t, m)
    rmse = compute_rmse(p, t, m)
    mae = compute_mae(p, t, m)
    gt_mean = float(np.mean(valid_t))
    gt_std = float(np.std(valid_t))
    pred_mean = float(np.mean(valid_p))
    pred_std = float(np.std(valid_p))
    amplitude_ratio = float(pred_std / gt_std) if gt_std > 1e-6 else 1.0
    bias = float(pred_mean - gt_mean)

    return {
        "acc": acc,
        "rmse": rmse,
        "mae": mae,
        "gt_mean": gt_mean,
        "gt_std": gt_std,
        "pred_mean": pred_mean,
        "pred_std": pred_std,
        "bias": bias,
        "amplitude_ratio": amplitude_ratio,
    }


# ---------------------------------------------------------------------------
# Area weights & leak-free precipitation transforms (Lead1_Forecast parity)
# ---------------------------------------------------------------------------

def compute_area_weights(lats_1d: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Normalized cos(lat) weights on valid China grid points, shape (N_valid,)."""
    cos_lat = np.cos(np.deg2rad(np.asarray(lats_1d, dtype=np.float64)))
    w2d = np.repeat(cos_lat[:, None], valid_mask.shape[1], axis=1)
    w = w2d[valid_mask]
    return w / np.sum(w)


class PrecipitationTransforms:
    """Fits all climatologies and monotonic transformations strictly on train_mask."""

    def __init__(
        self,
        obs_mm: np.ndarray,
        months: np.ndarray,
        valid_mask: np.ndarray,
        train_mask: np.ndarray,
    ):
        self.valid_mask = np.asarray(valid_mask, dtype=bool)
        self.n_valid = int(self.valid_mask.sum())
        if obs_mm.ndim == 3:
            obs_v = np.maximum(obs_mm[:, self.valid_mask].astype(np.float64), 0.0)
        elif obs_mm.ndim == 2:
            obs_v = np.maximum(obs_mm.astype(np.float64), 0.0)
        else:
            raise ValueError(f"Expected obs_mm shape (T, H, W) or (T, N_valid), got {obs_mm.shape}")

        obs_tr = obs_v[train_mask]
        m_tr = np.asarray(months, dtype=np.int32)[train_mask]

        self.clim_mm = np.zeros((12, self.n_valid), dtype=np.float64)
        self.std_mm = np.zeros((12, self.n_valid), dtype=np.float64)
        self.clim_sqrt = np.zeros((12, self.n_valid), dtype=np.float64)
        self.std_sqrt = np.zeros((12, self.n_valid), dtype=np.float64)
        self.clim_log1p = np.zeros((12, self.n_valid), dtype=np.float64)
        self.std_log1p = np.zeros((12, self.n_valid), dtype=np.float64)
        self.q33_mm = np.zeros((12, self.n_valid), dtype=np.float64)
        self.q67_mm = np.zeros((12, self.n_valid), dtype=np.float64)
        self.q90_mm = np.zeros((12, self.n_valid), dtype=np.float64)

        self.spi_probs = np.linspace(0.02, 0.98, 25)
        self.spi_z_knots = norm.ppf(self.spi_probs)
        self.spi_mm_knots = np.zeros((12, len(self.spi_probs), self.n_valid), dtype=np.float64)

        global_sub = obs_tr
        for m in range(1, 13):
            idx = m_tr == m
            sub = obs_tr[idx] if np.any(idx) else global_sub
            self.clim_mm[m - 1] = np.mean(sub, axis=0)
            self.std_mm[m - 1] = np.maximum(np.std(sub, axis=0), 1.0)

            sq = np.sqrt(np.maximum(sub, 0.0))
            self.clim_sqrt[m - 1] = np.mean(sq, axis=0)
            self.std_sqrt[m - 1] = np.maximum(np.std(sq, axis=0), 0.25)

            lg = np.log1p(np.maximum(sub, 0.0))
            self.clim_log1p[m - 1] = np.mean(lg, axis=0)
            self.std_log1p[m - 1] = np.maximum(np.std(lg, axis=0), 0.15)

            self.q33_mm[m - 1] = np.percentile(sub, 33.333, axis=0)
            self.q67_mm[m - 1] = np.percentile(sub, 66.667, axis=0)
            self.q90_mm[m - 1] = np.percentile(sub, 90.0, axis=0)
            self.spi_mm_knots[m - 1] = np.quantile(sub, self.spi_probs, axis=0)

    # --- Forward transforms from physical mm (T, N_valid) ---
    def to_abs_anom(self, mm_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        return mm_v - self.clim_mm[months - 1]

    def to_sqrt_anom(self, mm_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(mm_v, 0.0)) - self.clim_sqrt[months - 1]

    def to_sqrt_std(self, mm_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        return (np.sqrt(np.maximum(mm_v, 0.0)) - self.clim_sqrt[months - 1]) / self.std_sqrt[months - 1]

    def to_log1p_std(self, mm_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        return (np.log1p(np.maximum(mm_v, 0.0)) - self.clim_log1p[months - 1]) / self.std_log1p[months - 1]

    def to_frac_anom(self, mm_v: np.ndarray, months: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        c = self.clim_mm[months - 1]
        return (mm_v - c) / (c + eps)

    def to_signed_log1p_frac(self, mm_v: np.ndarray, months: np.ndarray, eps: float = 1.0) -> np.ndarray:
        c = self.clim_mm[months - 1]
        f = (mm_v - c) / (c + eps)
        return np.sign(f) * np.log1p(np.abs(f))

    def to_spi(self, mm_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        """Empirical quantile-normal SPI-1 transform via 25 fixed knots."""
        t_len, n_pts = mm_v.shape
        out = np.empty((t_len, n_pts), dtype=np.float64)
        z_k = self.spi_z_knots
        for m in range(1, 13):
            idx = np.where(months == m)[0]
            if len(idx) == 0:
                continue
            knots = self.spi_mm_knots[m - 1]
            vals = np.maximum(mm_v[idx], 0.0)
            res = np.empty_like(vals)
            for j in range(n_pts):
                kj = knots[:, j]
                if kj[-1] <= kj[0] + 1e-8:
                    res[:, j] = 0.0
                else:
                    res[:, j] = np.interp(vals[:, j], kj, z_k)
            out[idx] = np.clip(res, -2.5, 2.5)
        return out

    # --- Inverse transforms back to physical mm (T, N_valid) ---
    def from_abs_anom(self, y_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        return np.maximum(y_v + self.clim_mm[months - 1], 0.0)

    def from_sqrt_anom(
        self, y_v: np.ndarray, months: np.ndarray, residual_var_frac: float = 1.0
    ) -> np.ndarray:
        """Climatological-variance Jensen correction from sqrt(P) anomaly to mm/month."""
        s = np.maximum(y_v + self.clim_sqrt[months - 1], 0.0)
        jensen = np.maximum(self.clim_mm[months - 1] - self.clim_sqrt[months - 1] ** 2, 0.0)
        return np.maximum(s * s + residual_var_frac * jensen, 0.0)

    def from_sqrt_std(
        self, y_v: np.ndarray, months: np.ndarray, residual_var_frac: float = 1.0
    ) -> np.ndarray:
        """Climatological-variance Jensen correction from sqrt_std to mm/month."""
        s = np.maximum(y_v * self.std_sqrt[months - 1] + self.clim_sqrt[months - 1], 0.0)
        jensen = np.maximum(self.clim_mm[months - 1] - self.clim_sqrt[months - 1] ** 2, 0.0)
        return np.maximum(s * s + residual_var_frac * jensen, 0.0)

    def from_log1p_std(
        self, y_v: np.ndarray, months: np.ndarray, residual_var_frac: float = 1.0
    ) -> np.ndarray:
        lg = np.clip(y_v * self.std_log1p[months - 1] + self.clim_log1p[months - 1], 0.0, 9.0)
        base_mm = np.maximum(np.expm1(lg), 0.0)
        zero_mm = np.maximum(np.expm1(self.clim_log1p[months - 1]), 0.0)
        ratio = np.where(zero_mm > 1e-3, self.clim_mm[months - 1] / np.maximum(zero_mm, 1e-3), 1.0)
        ratio = 1.0 + residual_var_frac * (np.clip(ratio, 0.5, 3.0) - 1.0)
        return np.maximum(base_mm * ratio, 0.0)

    def from_spi(self, z_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        t_len, n_pts = z_v.shape
        out = np.empty((t_len, n_pts), dtype=np.float64)
        z_k = self.spi_z_knots
        for m in range(1, 13):
            idx = np.where(months == m)[0]
            if len(idx) == 0:
                continue
            knots = self.spi_mm_knots[m - 1]
            zc = np.clip(z_v[idx], z_k[0], z_k[-1])
            res = np.empty_like(zc)
            for j in range(n_pts):
                res[:, j] = np.interp(zc[:, j], z_k, knots[:, j])
            out[idx] = np.maximum(res, 0.0)
        return out

    def from_signed_log1p_frac(self, y_v: np.ndarray, months: np.ndarray, eps: float = 1.0) -> np.ndarray:
        c = self.clim_mm[months - 1]
        yc = np.clip(y_v, -6.0, 6.0)
        f = np.sign(yc) * np.expm1(np.abs(yc))
        return np.maximum(c + (c + eps) * f, 0.0)

    def forward_by_name(self, name: str, mm_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        dispatch = {
            "abs_anom": self.to_abs_anom,
            "sqrt_anom": self.to_sqrt_anom,
            "sqrt_std": self.to_sqrt_std,
            "log1p_std": self.to_log1p_std,
            "spi": self.to_spi,
            "signed_log1p": self.to_signed_log1p_frac,
        }
        if name not in dispatch:
            raise ValueError(f"Unknown target name: {name}")
        return dispatch[name](mm_v, months)

    def inverse_by_name(self, name: str, y_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        dispatch = {
            "abs_anom": self.from_abs_anom,
            "sqrt_anom": self.from_sqrt_anom,
            "sqrt_std": self.from_sqrt_std,
            "log1p_std": self.from_log1p_std,
            "spi": self.from_spi,
            "signed_log1p": self.from_signed_log1p_frac,
        }
        if name not in dispatch:
            raise ValueError(f"Unknown target name: {name}")
        return dispatch[name](y_v, months)


# ---------------------------------------------------------------------------
# Area-weighted deterministic & probabilistic verification suite
# ---------------------------------------------------------------------------

def weighted_spatial_acc_series(pred: np.ndarray, obs: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Area-weighted centered spatial ACC per month, inputs shape (T, N)."""
    p_m = np.sum(pred * w[None, :], axis=1, keepdims=True)
    o_m = np.sum(obs * w[None, :], axis=1, keepdims=True)
    pa = pred - p_m
    oa = obs - o_m
    cov = np.sum(w[None, :] * pa * oa, axis=1)
    vp = np.sum(w[None, :] * pa * pa, axis=1)
    vo = np.sum(w[None, :] * oa * oa, axis=1)
    denom = np.sqrt(np.maximum(vp * vo, 1e-24))
    acc = np.where(denom > 1e-12, cov / denom, 0.0)
    return np.clip(acc, -1.0, 1.0)


def gridwise_tcc(pred: np.ndarray, obs: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Gridwise temporal correlation across time (axis=0), returns (grid_tcc, mean_tcc, sig_pct)."""
    pa = pred - np.mean(pred, axis=0, keepdims=True)
    oa = obs - np.mean(obs, axis=0, keepdims=True)
    num = np.sum(pa * oa, axis=0)
    den = np.sqrt(np.sum(pa * pa, axis=0) * np.sum(oa * oa, axis=0))
    r = np.where(den > 1e-12, np.clip(num / np.maximum(den, 1e-12), -1.0, 1.0), 0.0)
    mean_r = float(np.sum(w * r))
    dof = max(pred.shape[0] - 2, 1)
    t_crit = float(student_t.ppf(0.975, dof))
    r_crit = t_crit / np.sqrt(dof + t_crit ** 2)
    sig_pct = float(np.sum(w * (r > r_crit)) * 100.0)
    return r, mean_r, sig_pct


def tercile_hss(
    pred_mm: np.ndarray,
    obs_mm: np.ndarray,
    q33: np.ndarray,
    q67: np.ndarray,
    months: np.ndarray,
    w: np.ndarray,
) -> float:
    """3-category (Below / Normal / Above) area-weighted Heidke Skill Score."""
    lo = q33[months - 1]
    hi = q67[months - 1]
    pc = np.where(pred_mm < lo, 0, np.where(pred_mm > hi, 2, 1))
    oc = np.where(obs_mm < lo, 0, np.where(obs_mm > hi, 2, 1))
    w2 = np.broadcast_to(w[None, :], pc.shape)
    total = np.sum(w2)
    hits = np.sum(w2 * (pc == oc))
    expected = 0.0
    for c in (0, 1, 2):
        expected += np.sum(w2 * (pc == c)) * np.sum(w2 * (oc == c)) / total
    denom = total - expected
    return float((hits - expected) / denom) if denom > 1e-12 else 0.0


def equal_amplitude_csi(
    pred_anom: np.ndarray,
    obs_anom: np.ndarray,
    w: np.ndarray,
    pct: float = 90.0,
) -> Tuple[float, float]:
    """Compute amplitude ratio and equal-amplitude extreme wet CSI (above p90)."""
    p_mean = np.sum(w[None, :] * pred_anom, axis=1, keepdims=True)
    o_mean = np.sum(w[None, :] * obs_anom, axis=1, keepdims=True)
    p_sd = np.sqrt(np.sum(w[None, :] * (pred_anom - p_mean) ** 2, axis=1))
    o_sd = np.sqrt(np.sum(w[None, :] * (obs_anom - o_mean) ** 2, axis=1))
    amp_ratio = float(np.mean(p_sd / np.maximum(o_sd, 1e-8)))

    p_centered = pred_anom - p_mean
    scale = np.where(p_sd > 1e-8, o_sd / np.maximum(p_sd, 1e-8), 0.0)[:, None]
    p_eq = p_centered * scale + o_mean

    thr = float(np.percentile(obs_anom, pct))
    pe = p_eq > thr
    oe = obs_anom > thr
    w2 = np.broadcast_to(w[None, :], pe.shape)
    h = np.sum(w2 * (pe & oe))
    m = np.sum(w2 * (~pe & oe))
    f = np.sum(w2 * (pe & ~oe))
    csi = float(h / max(h + m + f, 1e-12))
    return amp_ratio, csi


def compute_crps_ensemble(
    ens_members: np.ndarray,
    obs: np.ndarray,
    w: Optional[np.ndarray] = None,
    fair: bool = True,
) -> float:
    """Area-weighted empirical CRPS for ensemble forecast.

    Args:
        ens_members: shape ``(M, T, N)`` where ``M`` is ensemble size.
        obs: shape ``(T, N)``.
        w: optional area weights of shape ``(N,)`` (normalized internally).
        fair: if True and ``M > 1``, uses unbiased fair CRPS denominator ``M*(M-1)``.
    """
    ens = np.asarray(ens_members, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    if ens.ndim != 3:
        raise ValueError(f"Expected ens_members shape (M, T, N), got {ens.shape}")
    m_size = ens.shape[0]

    # Term 1: E_X[|X - y|]
    term1 = np.mean(np.abs(ens - y[None, :, :]), axis=0)  # (T, N)

    # Term 2: 0.5 * E_{X,X'}[|X - X'|] computed in O(M log M) via sorting
    if m_size <= 1:
        crps_grid = term1
    else:
        ens_sorted = np.sort(ens, axis=0)
        # sum_{i < j} (x_j - x_i) = sum_k (2*k - M + 1) * x_k (0-indexed)
        coeff = (2.0 * np.arange(m_size, dtype=np.float64) - (m_size - 1.0))[:, None, None]
        sum_abs_diff = np.sum(coeff * ens_sorted, axis=0)  # sum over i<j
        # Total sum over all (i, j) pairs is 2 * sum_{i<j}
        if fair:
            # 0.5 * (2 * sum_{i<j}) / (M * (M - 1)) = sum_{i<j} / (M * (M - 1))
            term2 = sum_abs_diff / float(m_size * (m_size - 1))
        else:
            term2 = sum_abs_diff / float(m_size * m_size)
        crps_grid = term1 - term2

    if w is not None:
        wn = np.asarray(w, dtype=np.float64)
        wn = wn / np.sum(wn)
        return float(np.mean(np.sum(crps_grid * wn[None, :], axis=1)))
    return float(np.mean(crps_grid))


def compute_ssr(
    ens_members: np.ndarray,
    obs: np.ndarray,
    w: Optional[np.ndarray] = None,
) -> float:
    """Area-weighted Spread-Skill Ratio (SSR): unbiased RMS spread / ensemble-mean RMSE."""
    ens = np.asarray(ens_members, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    if ens.ndim != 3:
        raise ValueError(f"Expected ens_members shape (M, T, N), got {ens.shape}")
    m_size = ens.shape[0]
    if m_size <= 1:
        return 0.0

    ens_mean = np.mean(ens, axis=0)
    ens_var = np.var(ens, axis=0, ddof=1)  # unbiased sample variance
    mse_grid = (ens_mean - y) ** 2

    if w is not None:
        wn = np.asarray(w, dtype=np.float64)
        wn = wn / np.sum(wn)
        mean_var = float(np.mean(np.sum(ens_var * wn[None, :], axis=1)))
        mean_mse = float(np.mean(np.sum(mse_grid * wn[None, :], axis=1)))
    else:
        mean_var = float(np.mean(ens_var))
        mean_mse = float(np.mean(mse_grid))

    # Standard ensemble correction sqrt((M+1)/M) for finite M exchangeability
    spread = np.sqrt(max(mean_var * (m_size + 1.0) / m_size, 0.0))
    skill = np.sqrt(max(mean_mse, 1e-12))
    return float(spread / skill)


def evaluate_predictions(
    pred_mm: np.ndarray,
    obs_mm: np.ndarray,
    seas5_mm: np.ndarray,
    months: np.ndarray,
    tf: PrecipitationTransforms,
    w: np.ndarray,
    seas5_tf: Optional[PrecipitationTransforms] = None,
    ens_sq: Optional[np.ndarray] = None,
) -> Dict[str, Union[float, np.ndarray]]:
    """Evaluate predictions (in physical mm on valid China mask, shape (T, N_valid)).

    Returns all Lead1_Forecast keys plus ``dACC_sq``, ``dTCC_sq``, ``dMSESS_sq``,
    ``hss3_cal``, ``amp_ratio_sq`` aliases, and optional ``crps_sq`` / ``ssr_sq``
    when ``ens_sq`` (shape ``(M, T, N_valid)``) is supplied.
    """
    pred_mm = np.maximum(np.asarray(pred_mm, dtype=np.float64), 0.0)
    obs_mm = np.maximum(np.asarray(obs_mm, dtype=np.float64), 0.0)
    seas5_mm = np.maximum(np.asarray(seas5_mm, dtype=np.float64), 0.0)
    clim_mm = tf.clim_mm[months - 1]

    # 1. Physical mm error metrics
    mse_pred_mm = float(np.mean(np.sum(w[None, :] * (pred_mm - obs_mm) ** 2, axis=1)))
    mse_clim_mm = float(np.mean(np.sum(w[None, :] * (clim_mm - obs_mm) ** 2, axis=1)))
    mse_seas_mm = float(np.mean(np.sum(w[None, :] * (seas5_mm - obs_mm) ** 2, axis=1)))
    rmse_mm = float(np.sqrt(mse_pred_mm))
    mae_mm = float(np.mean(np.sum(w[None, :] * np.abs(pred_mm - obs_mm), axis=1)))
    msess_mm_vs_clim = float(1.0 - mse_pred_mm / max(mse_clim_mm, 1e-12))
    msess_mm_vs_seas5 = float(1.0 - mse_pred_mm / max(mse_seas_mm, 1e-12))

    # 2. Absolute anomaly space (mm)
    p_abs = tf.to_abs_anom(pred_mm, months)
    o_abs = tf.to_abs_anom(obs_mm, months)
    acc_abs_s = weighted_spatial_acc_series(p_abs, o_abs, w)
    _, tcc_abs, sig_abs = gridwise_tcc(p_abs, o_abs, w)

    # 3. Standardized sqrt anomaly space (primary variance-stabilized space)
    p_sq = tf.to_sqrt_std(pred_mm, months)
    o_sq = tf.to_sqrt_std(obs_mm, months)
    acc_sq_s = weighted_spatial_acc_series(p_sq, o_sq, w)
    _, tcc_sq, sig_sq = gridwise_tcc(p_sq, o_sq, w)
    mse_sq_pred = float(np.mean(np.sum(w[None, :] * (p_sq - o_sq) ** 2, axis=1)))
    mse_sq_clim = float(np.mean(np.sum(w[None, :] * (0.0 - o_sq) ** 2, axis=1)))
    rmse_sq = float(np.sqrt(mse_sq_pred))
    msess_sq_vs_clim = float(1.0 - mse_sq_pred / max(mse_sq_clim, 1e-12))

    # 4. SPI-1 quantile-normal space
    p_spi = tf.to_spi(pred_mm, months)
    o_spi = tf.to_spi(obs_mm, months)
    acc_spi_s = weighted_spatial_acc_series(p_spi, o_spi, w)
    _, tcc_spi, _ = gridwise_tcc(p_spi, o_spi, w)
    mse_spi_pred = float(np.mean(np.sum(w[None, :] * (p_spi - o_spi) ** 2, axis=1)))
    mse_spi_clim = float(np.mean(np.sum(w[None, :] * (0.0 - o_spi) ** 2, axis=1)))
    rmse_spi = float(np.sqrt(mse_spi_pred))
    msess_spi_vs_clim = float(1.0 - mse_spi_pred / max(mse_spi_clim, 1e-12))

    # 5. Signed-log1p & raw fractional anomaly ACC
    p_l1p = tf.to_signed_log1p_frac(pred_mm, months)
    o_l1p = tf.to_signed_log1p_frac(obs_mm, months)
    acc_l1p_s = weighted_spatial_acc_series(p_l1p, o_l1p, w)

    p_frac = tf.to_frac_anom(pred_mm, months)
    o_frac = tf.to_frac_anom(obs_mm, months)
    acc_frac_s = weighted_spatial_acc_series(p_frac, o_frac, w)

    # 6. Categorical & Amplitude-controlled extreme metrics
    sc_pct = float(np.mean(np.sum(w[None, :] * ((p_sq * o_sq) > 0), axis=1)) * 100.0)
    hss3 = tercile_hss(pred_mm, obs_mm, tf.q33_mm, tf.q67_mm, months, w)
    amp_ratio, csi_eq = equal_amplitude_csi(p_sq, o_sq, w, pct=90.0)

    # 7. Probabilistic ensemble metrics (in sqrt_std space)
    if ens_sq is not None:
        crps_sq = compute_crps_ensemble(ens_sq, o_sq, w=w, fair=True)
        ssr_sq = compute_ssr(ens_sq, o_sq, w=w)
    else:
        # For deterministic forecast, CRPS reduces to area-weighted MAE
        crps_sq = float(np.mean(np.sum(w[None, :] * np.abs(p_sq - o_sq), axis=1)))
        ssr_sq = 0.0

    dacc_sq = float(np.mean(acc_sq_s))
    return {
        # Primary short names requested for HydroDiff v2
        "dACC_sq": dacc_sq,
        "dTCC_sq": float(tcc_sq),
        "dMSESS_sq": msess_sq_vs_clim,
        "rmse_sq": rmse_sq,
        "hss3_cal": hss3,
        "amp_ratio_sq": amp_ratio,
        "crps_sq": crps_sq,
        "ssr_sq": ssr_sq,
        # Full Lead1_Forecast keys
        "acc_abs": float(np.mean(acc_abs_s)),
        "tcc_abs": float(tcc_abs),
        "sig_abs_pct": float(sig_abs),
        "rmse_mm": rmse_mm,
        "mae_mm": mae_mm,
        "msess_mm_vs_clim": msess_mm_vs_clim,
        "msess_mm_vs_seas5": msess_mm_vs_seas5,
        "acc_sqrt": dacc_sq,
        "tcc_sqrt": float(tcc_sq),
        "sig_sqrt_pct": float(sig_sq),
        "rmse_sqrt": rmse_sq,
        "msess_sqrt_vs_clim": msess_sq_vs_clim,
        "acc_spi": float(np.mean(acc_spi_s)),
        "tcc_spi": float(tcc_spi),
        "rmse_spi": rmse_spi,
        "msess_spi_vs_clim": msess_spi_vs_clim,
        "acc_log1p": float(np.mean(acc_l1p_s)),
        "acc_frac": float(np.mean(acc_frac_s)),
        "sc_pct": sc_pct,
        "tercile_hss": hss3,
        "amp_ratio_sqrt": amp_ratio,
        "csi_eq_amp": csi_eq,
        "_acc_abs_series": acc_abs_s,
        "_acc_sqrt_series": acc_sq_s,
        "_acc_spi_series": acc_spi_s,
    }


def evaluate_seas5_bias_corrected_anom(
    seas5_mm: np.ndarray,
    obs_mm: np.ndarray,
    months: np.ndarray,
    obs_tf: PrecipitationTransforms,
    seas5_tf: PrecipitationTransforms,
    w: np.ndarray,
) -> Dict[str, Dict[str, Union[float, np.ndarray]]]:
    """Evaluate raw SEAS5 (self-climatology anomalies), bias-corrected SEAS5, and QM SEAS5."""
    seas5_abs_anom = seas5_tf.to_abs_anom(seas5_mm, months)
    seas5_bc_mm = np.maximum(obs_tf.clim_mm[months - 1] + seas5_abs_anom, 0.0)

    seas5_spi = seas5_tf.to_spi(seas5_mm, months)
    seas5_qm_mm = obs_tf.from_spi(seas5_spi, months)

    raw_res = evaluate_predictions(seas5_mm, obs_mm, seas5_mm, months, obs_tf, w)

    o_abs = obs_tf.to_abs_anom(obs_mm, months)
    o_sq = obs_tf.to_sqrt_std(obs_mm, months)
    o_spi = obs_tf.to_spi(obs_mm, months)
    o_l1p = obs_tf.to_signed_log1p_frac(obs_mm, months)
    o_frac = obs_tf.to_frac_anom(obs_mm, months)

    s_abs = seas5_tf.to_abs_anom(seas5_mm, months)
    s_sq = seas5_tf.to_sqrt_std(seas5_mm, months)
    s_spi = seas5_tf.to_spi(seas5_mm, months)
    s_l1p = seas5_tf.to_signed_log1p_frac(seas5_mm, months)
    s_frac = seas5_tf.to_frac_anom(seas5_mm, months)

    acc_abs_s = weighted_spatial_acc_series(s_abs, o_abs, w)
    _, tcc_abs, sig_abs = gridwise_tcc(s_abs, o_abs, w)
    acc_sq_s = weighted_spatial_acc_series(s_sq, o_sq, w)
    _, tcc_sq, sig_sq = gridwise_tcc(s_sq, o_sq, w)
    acc_spi_s = weighted_spatial_acc_series(s_spi, o_spi, w)
    _, tcc_spi, _ = gridwise_tcc(s_spi, o_spi, w)
    acc_l1p_s = weighted_spatial_acc_series(s_l1p, o_l1p, w)
    acc_frac_s = weighted_spatial_acc_series(s_frac, o_frac, w)

    mse_sq_s = float(np.mean(np.sum(w[None, :] * (s_sq - o_sq) ** 2, axis=1)))
    mse_sq_c = float(np.mean(np.sum(w[None, :] * (o_sq ** 2), axis=1)))
    mse_spi_s = float(np.mean(np.sum(w[None, :] * (s_spi - o_spi) ** 2, axis=1)))
    mse_spi_c = float(np.mean(np.sum(w[None, :] * (o_spi ** 2), axis=1)))

    amp_ratio, csi_eq = equal_amplitude_csi(s_sq, o_sq, w, pct=90.0)
    sc_pct = float(np.mean(np.sum(w[None, :] * ((s_sq * o_sq) > 0), axis=1)) * 100.0)
    hss3 = tercile_hss(seas5_qm_mm, obs_mm, obs_tf.q33_mm, obs_tf.q67_mm, months, w)
    crps_sq = float(np.mean(np.sum(w[None, :] * np.abs(s_sq - o_sq), axis=1)))

    dacc_sq = float(np.mean(acc_sq_s))
    dmsess_sq = float(1.0 - mse_sq_s / max(mse_sq_c, 1e-12))

    fair_raw = dict(raw_res)
    fair_raw.update({
        "dACC_sq": dacc_sq,
        "dTCC_sq": float(tcc_sq),
        "dMSESS_sq": dmsess_sq,
        "rmse_sq": float(np.sqrt(mse_sq_s)),
        "hss3_cal": hss3,
        "amp_ratio_sq": amp_ratio,
        "crps_sq": crps_sq,
        "ssr_sq": 0.0,
        "acc_abs": float(np.mean(acc_abs_s)),
        "tcc_abs": float(tcc_abs),
        "sig_abs_pct": float(sig_abs),
        "acc_sqrt": dacc_sq,
        "tcc_sqrt": float(tcc_sq),
        "sig_sqrt_pct": float(sig_sq),
        "rmse_sqrt": float(np.sqrt(mse_sq_s)),
        "msess_sqrt_vs_clim": dmsess_sq,
        "acc_spi": float(np.mean(acc_spi_s)),
        "tcc_spi": float(tcc_spi),
        "rmse_spi": float(np.sqrt(mse_spi_s)),
        "msess_spi_vs_clim": float(1.0 - mse_spi_s / max(mse_spi_c, 1e-12)),
        "acc_log1p": float(np.mean(acc_l1p_s)),
        "acc_frac": float(np.mean(acc_frac_s)),
        "sc_pct": sc_pct,
        "tercile_hss": hss3,
        "amp_ratio_sqrt": amp_ratio,
        "csi_eq_amp": csi_eq,
        "_acc_abs_series": acc_abs_s,
        "_acc_sqrt_series": acc_sq_s,
        "_acc_spi_series": acc_spi_s,
    })

    bc_res = evaluate_predictions(seas5_bc_mm, obs_mm, seas5_mm, months, obs_tf, w)
    qm_res = evaluate_predictions(seas5_qm_mm, obs_mm, seas5_mm, months, obs_tf, w)
    return {"raw_seas5": fair_raw, "bc_seas5": bc_res, "qm_seas5": qm_res}


def paired_significance(
    series_a: np.ndarray,
    series_b: np.ndarray,
    years: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-sided paired Wilcoxon test + year-block bootstrap 95% CI for (series_a - series_b)."""
    diff = np.asarray(series_a, dtype=np.float64) - np.asarray(series_b, dtype=np.float64)
    mean_diff = float(np.mean(diff))
    win_rate = float(np.mean(diff > 0) * 100.0)
    try:
        _, p_wilcox = wilcoxon(diff, alternative="two-sided")
        p_wilcox = float(p_wilcox)
    except Exception:
        p_wilcox = 1.0

    uniq_years = np.unique(years)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    year_indices = [np.where(years == y)[0] for y in uniq_years]
    n_y = len(uniq_years)
    for b in range(n_boot):
        chosen = rng.integers(0, n_y, size=n_y)
        idx = np.concatenate([year_indices[c] for c in chosen])
        boot_means[b] = float(np.mean(diff[idx]))
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean_diff": mean_diff,
        "win_rate_pct": win_rate,
        "wilcoxon_p": p_wilcox,
        "boot_ci_lo": float(ci_lo),
        "boot_ci_hi": float(ci_hi),
    }
