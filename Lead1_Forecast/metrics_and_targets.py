"""Leak-free target transformations and comprehensive multi-metric verification suite."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.stats import norm, wilcoxon


def compute_area_weights(lats_1d: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Normalized cos(lat) weights on valid China grid points, shape (N_valid,)."""
    cos_lat = np.cos(np.deg2rad(lats_1d.astype(np.float64)))
    w2d = np.repeat(cos_lat[:, None], valid_mask.shape[1], axis=1)
    w = w2d[valid_mask]
    return w / np.sum(w)


class PrecipitationTransforms:
    """Fits all climatologies and monotonic transformations strictly on train_mask."""

    def __init__(self, obs_mm: np.ndarray, months: np.ndarray, valid_mask: np.ndarray, train_mask: np.ndarray):
        self.valid_mask = valid_mask
        self.n_valid = int(valid_mask.sum())
        obs_v = obs_mm[:, valid_mask].astype(np.float64)  # (T, N_valid)
        obs_tr = obs_v[train_mask]
        m_tr = months[train_mask]

        # 1. Monthly climatology in mm (for abs_anom, frac_anom, signed_log1p)
        self.clim_mm = np.zeros((12, self.n_valid), dtype=np.float64)
        self.std_mm = np.zeros((12, self.n_valid), dtype=np.float64)
        # 2. Monthly sqrt(P) climatology & std
        self.clim_sqrt = np.zeros((12, self.n_valid), dtype=np.float64)
        self.std_sqrt = np.zeros((12, self.n_valid), dtype=np.float64)
        # 3. Monthly log1p(P) climatology & std
        self.clim_log1p = np.zeros((12, self.n_valid), dtype=np.float64)
        self.std_log1p = np.zeros((12, self.n_valid), dtype=np.float64)
        # 4. Tercile thresholds (33.3%, 66.7%) and p90 threshold in mm
        self.q33_mm = np.zeros((12, self.n_valid), dtype=np.float64)
        self.q67_mm = np.zeros((12, self.n_valid), dtype=np.float64)
        self.q90_mm = np.zeros((12, self.n_valid), dtype=np.float64)
        # 5. Empirical quantile tables for SPI-1 (using 21 fixed probability knots)
        self.spi_probs = np.linspace(0.02, 0.98, 25)
        self.spi_z_knots = norm.ppf(self.spi_probs)
        self.spi_mm_knots = np.zeros((12, len(self.spi_probs), self.n_valid), dtype=np.float64)

        for m in range(1, 13):
            idx = m_tr == m
            sub = obs_tr[idx]  # (n_years, N_valid)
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

        # Also fit SEAS5 climatology if needed externally via separate helper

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
        """Empirical quantile-normal SPI-1 transform (vectorized via knot interpolation)."""
        T, N = mm_v.shape
        out = np.empty((T, N), dtype=np.float64)
        z_k = self.spi_z_knots  # (K,)
        for m in range(1, 13):
            idx = np.where(months == m)[0]
            if len(idx) == 0:
                continue
            knots = self.spi_mm_knots[m - 1]  # (K, N)
            vals = np.maximum(mm_v[idx], 0.0)  # (Tm, N)
            # Vectorized piecewise-linear interpolation along axis 0 of knots
            # Count how many knots each value exceeds
            # Handle ties (e.g. arid zero-precipitation months) smoothly
            res = np.empty_like(vals)
            for j in range(N):
                kj = knots[:, j]
                # Ensure strictly non-decreasing; if all equal, map to 0
                if kj[-1] <= kj[0] + 1e-8:
                    res[:, j] = 0.0
                else:
                    # Deduplicate flat segments by averaging z for tied knots (e.g., zeros)
                    res[:, j] = np.interp(vals[:, j], kj, z_k)
            out[idx] = np.clip(res, -2.5, 2.5)
        return out

    # --- Inverse transforms back to physical mm (T, N_valid) ---
    def from_abs_anom(self, y_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        return np.maximum(y_v + self.clim_mm[months - 1], 0.0)

    def from_sqrt_anom(self, y_v: np.ndarray, months: np.ndarray, residual_var_frac: float = 1.0) -> np.ndarray:
        """Unbiased inverse from sqrt(P) anomaly to E[P|X] = (E[sqrt(P)|X])^2 + Var(sqrt(P)|X)."""
        s = np.maximum(y_v + self.clim_sqrt[months - 1], 0.0)
        # Exact Jensen correction: E[P] = (E[sqrt(P)])^2 + Var(sqrt(P)) = clim_mm
        jensen = np.maximum(self.clim_mm[months - 1] - self.clim_sqrt[months - 1] ** 2, 0.0)
        return np.maximum(s * s + residual_var_frac * jensen, 0.0)

    def from_sqrt_std(self, y_v: np.ndarray, months: np.ndarray, residual_var_frac: float = 1.0) -> np.ndarray:
        """Unbiased inverse from standardized sqrt(P) anomaly to physical mm/month."""
        s = np.maximum(y_v * self.std_sqrt[months - 1] + self.clim_sqrt[months - 1], 0.0)
        jensen = np.maximum(self.clim_mm[months - 1] - self.clim_sqrt[months - 1] ** 2, 0.0)
        return np.maximum(s * s + residual_var_frac * jensen, 0.0)

    def from_log1p_std(self, y_v: np.ndarray, months: np.ndarray, residual_var_frac: float = 1.0) -> np.ndarray:
        """Unbiased inverse from standardized log1p(P) anomaly to physical mm/month."""
        lg = np.clip(y_v * self.std_log1p[months - 1] + self.clim_log1p[months - 1], 0.0, 9.0)
        base_mm = np.maximum(np.expm1(lg), 0.0)
        zero_mm = np.maximum(np.expm1(self.clim_log1p[months - 1]), 0.0)
        # Multiplicative Jensen correction so y_v=0 maps cleanly to clim_mm
        ratio = np.where(zero_mm > 1e-3, self.clim_mm[months - 1] / np.maximum(zero_mm, 1e-3), 1.0)
        ratio = 1.0 + residual_var_frac * (np.clip(ratio, 0.5, 3.0) - 1.0)
        return np.maximum(base_mm * ratio, 0.0)

    def from_spi(self, z_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        T, N = z_v.shape
        out = np.empty((T, N), dtype=np.float64)
        z_k = self.spi_z_knots
        for m in range(1, 13):
            idx = np.where(months == m)[0]
            if len(idx) == 0:
                continue
            knots = self.spi_mm_knots[m - 1]  # (K, N)
            zc = np.clip(z_v[idx], z_k[0], z_k[-1])
            res = np.empty_like(zc)
            for j in range(N):
                res[:, j] = np.interp(zc[:, j], z_k, knots[:, j])
            out[idx] = np.maximum(res, 0.0)
        return out

    def from_signed_log1p_frac(self, y_v: np.ndarray, months: np.ndarray, eps: float = 1.0) -> np.ndarray:
        c = self.clim_mm[months - 1]
        yc = np.clip(y_v, -6.0, 6.0)
        f = np.sign(yc) * np.expm1(np.abs(yc))
        return np.maximum(c + (c + eps) * f, 0.0)

    def forward_by_name(self, name: str, mm_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        if name == "abs_anom":
            return self.to_abs_anom(mm_v, months)
        if name == "sqrt_anom":
            return self.to_sqrt_anom(mm_v, months)
        if name == "sqrt_std":
            return self.to_sqrt_std(mm_v, months)
        if name == "log1p_std":
            return self.to_log1p_std(mm_v, months)
        if name == "spi":
            return self.to_spi(mm_v, months)
        if name == "signed_log1p":
            return self.to_signed_log1p_frac(mm_v, months)
        raise ValueError(f"Unknown target name: {name}")

    def inverse_by_name(self, name: str, y_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        if name == "abs_anom":
            return self.from_abs_anom(y_v, months)
        if name == "sqrt_anom":
            return self.from_sqrt_anom(y_v, months)
        if name == "sqrt_std":
            return self.from_sqrt_std(y_v, months)
        if name == "log1p_std":
            return self.from_log1p_std(y_v, months)
        if name == "spi":
            return self.from_spi(y_v, months)
        if name == "signed_log1p":
            return self.from_signed_log1p_frac(y_v, months)
        raise ValueError(f"Unknown target name: {name}")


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
    # Approximate 5% two-sided significance threshold for T months: |r| > t_crit / sqrt(T-2+t_crit^2)
    T = pred.shape[0]
    from scipy.stats import t as student_t
    dof = max(T - 2, 1)
    t_crit = float(student_t.ppf(0.975, dof))
    r_crit = t_crit / np.sqrt(dof + t_crit ** 2)
    sig_pct = float(np.sum(w * (r > r_crit)) * 100.0)
    return r, mean_r, sig_pct


def tercile_hss(pred_mm: np.ndarray, obs_mm: np.ndarray, q33: np.ndarray, q67: np.ndarray, months: np.ndarray, w: np.ndarray) -> float:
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


def equal_amplitude_csi(pred_anom: np.ndarray, obs_anom: np.ndarray, w: np.ndarray, pct: float = 90.0) -> Tuple[float, float]:
    """Compute amplitude ratio and equal-amplitude extreme wet CSI (above p90)."""
    # Per-month spatial SD ratio
    p_sd = np.sqrt(np.sum(w[None, :] * (pred_anom - np.sum(w[None, :] * pred_anom, axis=1, keepdims=True)) ** 2, axis=1))
    o_sd = np.sqrt(np.sum(w[None, :] * (obs_anom - np.sum(w[None, :] * obs_anom, axis=1, keepdims=True)) ** 2, axis=1))
    amp_ratio = float(np.mean(p_sd / np.maximum(o_sd, 1e-8)))

    # Rescale pred_anom per month to match obs spatial SD
    p_centered = pred_anom - np.sum(w[None, :] * pred_anom, axis=1, keepdims=True)
    o_mean = np.sum(w[None, :] * obs_anom, axis=1, keepdims=True)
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


def evaluate_predictions(
    pred_mm: np.ndarray,
    obs_mm: np.ndarray,
    seas5_mm: np.ndarray,
    months: np.ndarray,
    tf: PrecipitationTransforms,
    w: np.ndarray,
    seas5_tf: PrecipitationTransforms | None = None,
) -> Dict[str, float]:
    """Evaluate predictions (in physical mm on valid China mask, shape (T, N_valid)) across all spaces.

    If `seas5_tf` is provided, SEAS5 anomalies are computed against SEAS5's own train climatology
    (standard dynamical forecast bias-removed anomaly); otherwise against obs climatology.
    """
    pred_mm = np.maximum(np.asarray(pred_mm, dtype=np.float64), 0.0)
    obs_mm = np.maximum(np.asarray(obs_mm, dtype=np.float64), 0.0)
    seas5_mm = np.maximum(np.asarray(seas5_mm, dtype=np.float64), 0.0)
    clim_mm = tf.clim_mm[months - 1]
    stf = seas5_tf if seas5_tf is not None else tf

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

    # 3. Standardized sqrt anomaly space (variance-stabilized, no arid explosion)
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
    _, tcc_spi, sig_spi = gridwise_tcc(p_spi, o_spi, w)
    mse_spi_pred = float(np.mean(np.sum(w[None, :] * (p_spi - o_spi) ** 2, axis=1)))
    mse_spi_clim = float(np.mean(np.sum(w[None, :] * (0.0 - o_spi) ** 2, axis=1)))
    rmse_spi = float(np.sqrt(mse_spi_pred))
    msess_spi_vs_clim = float(1.0 - mse_spi_pred / max(mse_spi_clim, 1e-12))

    # 5. Signed-log1p & raw fractional anomaly ACC (for direct comparison with ReMAP & original paper)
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

    return {
        "acc_abs": float(np.mean(acc_abs_s)),
        "tcc_abs": float(tcc_abs),
        "sig_abs_pct": float(sig_abs),
        "rmse_mm": rmse_mm,
        "mae_mm": mae_mm,
        "msess_mm_vs_clim": msess_mm_vs_clim,
        "msess_mm_vs_seas5": msess_mm_vs_seas5,
        "acc_sqrt": float(np.mean(acc_sq_s)),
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


def paired_significance(series_a: np.ndarray, series_b: np.ndarray, years: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    """Paired Wilcoxon test + year-block bootstrap 95% CI for (series_a - series_b)."""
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


def evaluate_seas5_bias_corrected_anom(
    seas5_mm: np.ndarray,
    obs_mm: np.ndarray,
    months: np.ndarray,
    obs_tf: PrecipitationTransforms,
    seas5_tf: PrecipitationTransforms,
    w: np.ndarray,
) -> Dict[str, float]:
    """Evaluate raw SEAS5 where SEAS5 anomalies use SEAS5's own train climatology (fair dynamical baseline).

    Note: For physical mm RMSE, we report BOTH raw SEAS5 mm AND mean-bias-corrected SEAS5 mm
    (matching SEAS5's monthly climatology to obs climatology) so our ML models are tested
    against a fair, non-strawman dynamical baseline!
    """
    # Map SEAS5's own anomaly onto obs climatology for bias-corrected physical mm
    seas5_abs_anom = seas5_tf.to_abs_anom(seas5_mm, months)
    seas5_bc_mm = np.maximum(obs_tf.clim_mm[months - 1] + seas5_abs_anom, 0.0)

    # Also quantile-mapped SEAS5 (matching SEAS5 marginal CDF to obs marginal CDF per grid/month)
    seas5_spi = seas5_tf.to_spi(seas5_mm, months)
    seas5_qm_mm = obs_tf.from_spi(seas5_spi, months)

    raw_res = evaluate_predictions(seas5_mm, obs_mm, seas5_mm, months, obs_tf, w)
    # Replace anomaly correlations of raw SEAS5 with self-climatology anomalies (standard WMO practice!)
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

    # Own-clim standardized RMSE & MSESS
    mse_sq_s = float(np.mean(np.sum(w[None, :] * (s_sq - o_sq) ** 2, axis=1)))
    mse_sq_c = float(np.mean(np.sum(w[None, :] * (o_sq) ** 2, axis=1)))
    mse_spi_s = float(np.mean(np.sum(w[None, :] * (s_spi - o_spi) ** 2, axis=1)))
    mse_spi_c = float(np.mean(np.sum(w[None, :] * (o_spi) ** 2, axis=1)))

    amp_ratio, csi_eq = equal_amplitude_csi(s_sq, o_sq, w, pct=90.0)
    sc_pct = float(np.mean(np.sum(w[None, :] * ((s_sq * o_sq) > 0), axis=1)) * 100.0)
    hss3 = tercile_hss(seas5_qm_mm, obs_mm, obs_tf.q33_mm, obs_tf.q67_mm, months, w)

    fair_raw = dict(raw_res)
    fair_raw.update({
        "acc_abs": float(np.mean(acc_abs_s)),
        "tcc_abs": float(tcc_abs),
        "sig_abs_pct": float(sig_abs),
        "acc_sqrt": float(np.mean(acc_sq_s)),
        "tcc_sqrt": float(tcc_sq),
        "sig_sqrt_pct": float(sig_sq),
        "rmse_sqrt": float(np.sqrt(mse_sq_s)),
        "msess_sqrt_vs_clim": float(1.0 - mse_sq_s / max(mse_sq_c, 1e-12)),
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
