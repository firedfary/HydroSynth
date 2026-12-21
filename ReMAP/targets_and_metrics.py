"""Leak-free precipitation transformations (with Jensen correction) and unified verification suite."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, norm, t as student_t, wilcoxon

from utils.eval_precip.metrics_categorical import cma_ps_score, evaluate_event_metrics
from utils.eval_precip.metrics_spatial import multiscale_fss

SEASONS: Dict[str, Tuple[int, ...]] = {
    "DJF": (12, 1, 2),
    "MAM": (3, 4, 5),
    "JJA": (6, 7, 8),
    "SON": (9, 10, 11),
    "MJJAS": (5, 6, 7, 8, 9),
    "NDJFM": (11, 12, 1, 2, 3),
}

REGIONS: Dict[str, Tuple[float, float, float, float]] = {
    "Northwest": (35.0, 50.0, 73.0, 105.0),
    "North": (35.0, 42.0, 105.0, 120.0),
    "Northeast": (40.0, 54.0, 120.0, 135.0),
    "Yangtze": (27.0, 35.0, 105.0, 122.0),
    "South": (20.0, 27.0, 105.0, 123.0),
    "Southwest": (22.0, 35.0, 97.0, 105.0),
}


def compute_area_weights(lats_1d: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Normalized cos(lat) weights on valid China land grid points, shape (N_valid,)."""
    cos_lat = np.cos(np.deg2rad(lats_1d.astype(np.float64)))
    w2d = np.repeat(cos_lat[:, None], valid_mask.shape[1], axis=1)
    w = w2d[valid_mask]
    return w / np.sum(w)


def define_region_masks(lats_1d: np.ndarray, lons_1d: np.ndarray, valid_mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Return boolean masks on valid_mask vectors (N_valid,) for China diagnostic regions."""
    lon2d, lat2d = np.meshgrid(lons_1d, lats_1d)
    lat_v = lat2d[valid_mask]
    lon_v = lon2d[valid_mask]
    out = {"All_China": np.ones(len(lat_v), dtype=bool)}
    for name, (la0, la1, lo0, lo1) in REGIONS.items():
        out[name] = (lat_v >= la0) & (lat_v < la1) & (lon_v >= lo0) & (lon_v < lo1)
    return out


class PrecipitationTransforms:
    """Fits monthly climatologies, SDs, and quantile maps strictly on train_mask."""

    def __init__(self, precip_mm: np.ndarray, months: np.ndarray, valid_mask: np.ndarray, train_mask: np.ndarray):
        self.valid_mask = valid_mask
        self.n_valid = int(valid_mask.sum())
        arr_v = np.maximum(precip_mm[:, valid_mask].astype(np.float64), 0.0)
        tr_v = arr_v[train_mask]
        m_tr = months[train_mask]

        self.clim_mm = np.zeros((12, self.n_valid), dtype=np.float64)
        self.std_mm = np.zeros((12, self.n_valid), dtype=np.float64)
        self.clim_sqrt = np.zeros((12, self.n_valid), dtype=np.float64)
        self.std_sqrt = np.zeros((12, self.n_valid), dtype=np.float64)
        self.q33_mm = np.zeros((12, self.n_valid), dtype=np.float64)
        self.q67_mm = np.zeros((12, self.n_valid), dtype=np.float64)

        self.spi_probs = np.linspace(0.02, 0.98, 25)
        self.spi_z_knots = norm.ppf(self.spi_probs)
        self.spi_mm_knots = np.zeros((12, len(self.spi_probs), self.n_valid), dtype=np.float64)

        for m in range(1, 13):
            sub = tr_v[m_tr == m]
            if len(sub) == 0:
                raise ValueError(f"Empty training samples for month {m}")
            self.clim_mm[m - 1] = np.mean(sub, axis=0)
            self.std_mm[m - 1] = np.maximum(np.std(sub, axis=0), 1.0)
            sq = np.sqrt(sub)
            self.clim_sqrt[m - 1] = np.mean(sq, axis=0)
            self.std_sqrt[m - 1] = np.maximum(np.std(sq, axis=0), 0.25)
            self.q33_mm[m - 1] = np.percentile(sub, 33.333, axis=0)
            self.q67_mm[m - 1] = np.percentile(sub, 66.667, axis=0)
            self.spi_mm_knots[m - 1] = np.quantile(sub, self.spi_probs, axis=0)

    def to_abs_anom(self, mm_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        return mm_v - self.clim_mm[months - 1]

    def to_sqrt_anom(self, mm_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(mm_v, 0.0)) - self.clim_sqrt[months - 1]

    def to_sqrt_std(self, mm_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        return (np.sqrt(np.maximum(mm_v, 0.0)) - self.clim_sqrt[months - 1]) / self.std_sqrt[months - 1]

    def to_frac_anom(self, mm_v: np.ndarray, months: np.ndarray, eps: float = 0.1) -> np.ndarray:
        c = self.clim_mm[months - 1]
        return (mm_v - c) / np.maximum(c, eps)

    def to_signed_log1p(self, mm_v: np.ndarray, months: np.ndarray, eps: float = 0.1) -> np.ndarray:
        f = self.to_frac_anom(mm_v, months, eps=eps)
        return np.sign(f) * np.log1p(np.abs(f))

    def to_spi(self, mm_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        T, N = mm_v.shape
        out = np.empty((T, N), dtype=np.float64)
        z_k = self.spi_z_knots
        for m in range(1, 13):
            idx = np.where(months == m)[0]
            if len(idx) == 0:
                continue
            knots = self.spi_mm_knots[m - 1]
            vals = np.maximum(mm_v[idx], 0.0)
            res = np.empty_like(vals)
            for j in range(N):
                kj = knots[:, j]
                res[:, j] = 0.0 if kj[-1] <= kj[0] + 1e-8 else np.interp(vals[:, j], kj, z_k)
            out[idx] = np.clip(res, -2.5, 2.5)
        return out

    def from_sqrt_anom(self, y_v: np.ndarray, months: np.ndarray, residual_var_frac: float = 1.0) -> np.ndarray:
        """Unbiased inverse using climatological-variance Jensen correction."""
        s = np.maximum(y_v + self.clim_sqrt[months - 1], 0.0)
        jensen = np.maximum(self.clim_mm[months - 1] - self.clim_sqrt[months - 1] ** 2, 0.0)
        return np.maximum(s * s + residual_var_frac * jensen, 0.0)

    def from_sqrt_std(self, y_v: np.ndarray, months: np.ndarray, residual_var_frac: float = 1.0) -> np.ndarray:
        """Unbiased inverse from standardized sqrt(P) anomaly to physical mm/month."""
        s = np.maximum(y_v * self.std_sqrt[months - 1] + self.clim_sqrt[months - 1], 0.0)
        jensen = np.maximum(self.clim_mm[months - 1] - self.clim_sqrt[months - 1] ** 2, 0.0)
        return np.maximum(s * s + residual_var_frac * jensen, 0.0)

    def from_spi(self, z_v: np.ndarray, months: np.ndarray) -> np.ndarray:
        T, N = z_v.shape
        out = np.empty((T, N), dtype=np.float64)
        z_k = self.spi_z_knots
        for m in range(1, 13):
            idx = np.where(months == m)[0]
            if len(idx) == 0:
                continue
            knots = self.spi_mm_knots[m - 1]
            zc = np.clip(z_v[idx], z_k[0], z_k[-1])
            res = np.empty_like(zc)
            for j in range(N):
                res[:, j] = np.interp(zc[:, j], z_k, knots[:, j])
            out[idx] = np.maximum(res, 0.0)
        return out


def weighted_spatial_acc_series(pred: np.ndarray, obs: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Area-weighted centered spatial ACC per month for shape (T, N)."""
    p_m = np.sum(pred * w[None, :], axis=1, keepdims=True)
    o_m = np.sum(obs * w[None, :], axis=1, keepdims=True)
    pa = pred - p_m
    oa = obs - o_m
    cov = np.sum(w[None, :] * pa * oa, axis=1)
    vp = np.sum(w[None, :] * pa * pa, axis=1)
    vo = np.sum(w[None, :] * oa * oa, axis=1)
    denom = np.sqrt(np.maximum(vp * vo, 1e-24))
    return np.clip(np.where(denom > 1e-12, cov / denom, 0.0), -1.0, 1.0)


def gridwise_tcc(pred: np.ndarray, obs: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Gridwise temporal correlation across time axis=0."""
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


def equal_amplitude_csi(pred_anom: np.ndarray, obs_anom: np.ndarray, w: np.ndarray, pct: float = 90.0) -> Tuple[float, float]:
    """Amplitude ratio and equal-amplitude extreme wet CSI (above p90)."""
    p_m = np.sum(w[None, :] * pred_anom, axis=1, keepdims=True)
    o_m = np.sum(w[None, :] * obs_anom, axis=1, keepdims=True)
    p_sd = np.sqrt(np.sum(w[None, :] * (pred_anom - p_m) ** 2, axis=1))
    o_sd = np.sqrt(np.sum(w[None, :] * (obs_anom - o_m) ** 2, axis=1))
    amp_ratio = float(np.mean(p_sd / np.maximum(o_sd, 1e-8)))

    scale = np.where(p_sd > 1e-8, o_sd / np.maximum(p_sd, 1e-8), 0.0)[:, None]
    p_eq = (pred_anom - p_m) * scale + o_m

    thr = float(np.percentile(obs_anom, pct))
    pe = p_eq > thr
    oe = obs_anom > thr
    w2 = np.broadcast_to(w[None, :], pe.shape)
    h = np.sum(w2 * (pe & oe))
    m = np.sum(w2 * (~pe & oe))
    f = np.sum(w2 * (pe & ~oe))
    return amp_ratio, float(h / max(h + m + f, 1e-12))


def calibrated_tercile_hss(pz: np.ndarray, oz: np.ndarray, w: np.ndarray) -> float:
    """3-category calibrated tercile HSS using +/-0.4307 SD of each field."""
    p_sd = np.std(pz, axis=0, keepdims=True) + 1e-8
    o_sd = np.std(oz, axis=0, keepdims=True) + 1e-8
    pc = np.where(pz < -0.4307 * p_sd, 0, np.where(pz > 0.4307 * p_sd, 2, 1))
    oc = np.where(oz < -0.4307 * o_sd, 0, np.where(oz > 0.4307 * o_sd, 2, 1))
    w2 = np.broadcast_to(w[None, :], pc.shape)
    hits = np.sum(w2 * (pc == oc))
    tot = np.sum(w2)
    exp_h = sum(np.sum(w2 * (pc == c)) * np.sum(w2 * (oc == c)) / tot for c in (0, 1, 2))
    return float((hits - exp_h) / max(tot - exp_h, 1e-12))


def paired_significance(
    series_a: np.ndarray,
    series_b: np.ndarray,
    years: np.ndarray,
    n_boot: int = 2000,
    block_length: int = 3,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired Wilcoxon, Exact Sign test, Year-block Bootstrap, and 3m Moving-Block Bootstrap."""
    a = np.asarray(series_a, dtype=np.float64)
    b = np.asarray(series_b, dtype=np.float64)
    diff = a - b
    mean_diff = float(np.mean(diff))
    win_rate = float(np.mean(diff > 0) * 100.0)
    try:
        _, p_wilcox = wilcoxon(diff, alternative="two-sided")
        p_wilcox = float(p_wilcox)
    except Exception:
        p_wilcox = 1.0

    nz = diff[np.abs(diff) > 1e-12]
    wins = int(np.sum(nz > 0))
    sign_p = float(binomtest(wins, len(nz), 0.5, alternative="two-sided").pvalue) if len(nz) > 0 else 1.0

    # Vectorized year-block bootstrap
    uniq_y = np.unique(years)
    y_idx = [np.where(years == y)[0] for y in uniq_y]
    y_sums = np.asarray([diff[idx].sum() for idx in y_idx], dtype=np.float64)
    y_lens = np.asarray([len(idx) for idx in y_idx], dtype=np.float64)
    rng = np.random.default_rng(seed)
    ch = rng.integers(0, len(uniq_y), size=(n_boot, len(uniq_y)))
    yb = y_sums[ch].sum(axis=1) / y_lens[ch].sum(axis=1)

    # Vectorized 3-month circular moving-block bootstrap
    T = len(diff)
    n_blk = int(np.ceil(T / block_length))
    offsets = np.arange(block_length)
    starts = rng.integers(0, T, size=(n_boot, n_blk))
    idx = ((starts[:, :, None] + offsets[None, None, :]) % T).reshape(n_boot, -1)[:, :T]
    mb = diff[idx].mean(axis=1)

    return {
        "mean_diff": mean_diff,
        "win_rate_pct": win_rate,
        "wilcoxon_p": p_wilcox,
        "sign_test_p": sign_p,
        "year_boot_ci_lo": float(np.percentile(yb, 2.5)),
        "year_boot_ci_hi": float(np.percentile(yb, 97.5)),
        "year_boot_prob_pos": float(np.mean(yb > 0)),
        "mbb3_ci_lo": float(np.percentile(mb, 2.5)),
        "mbb3_ci_hi": float(np.percentile(mb, 97.5)),
        "mbb3_prob_pos": float(np.mean(mb > 0)),
    }


def compute_full_metric_block(
    pz: np.ndarray,
    pmm: np.ndarray,
    pabs: np.ndarray,
    pspi: np.ndarray,
    pfrac: np.ndarray,
    obs_z: np.ndarray,
    obs_mm: np.ndarray,
    obs_abs: np.ndarray,
    obs_spi: np.ndarray,
    obs_frac: np.ndarray,
    clim_mm: np.ndarray,
    seas_mm: np.ndarray,
    months: np.ndarray,
    years: np.ndarray,
    w: np.ndarray,
    valid_mask: np.ndarray,
    ref_acc_z_s: np.ndarray | None = None,
) -> Tuple[Dict[str, object], np.ndarray]:
    """Unified multi-space verification metrics (physical mm, sqrt_std, SPI, categorical, FSS)."""
    acc_z_s = weighted_spatial_acc_series(pz, obs_z, w)
    acc_abs_s = weighted_spatial_acc_series(pabs, obs_abs, w)
    acc_spi_s = weighted_spatial_acc_series(pspi, obs_spi, w)
    p_l1p = np.sign(pfrac) * np.log1p(np.abs(pfrac))
    o_l1p = np.sign(obs_frac) * np.log1p(np.abs(obs_frac))
    acc_l1p_s = weighted_spatial_acc_series(p_l1p, o_l1p, w)

    _, d_tcc, d_sig = gridwise_tcc(pz, obs_z, w)
    _, tcc_abs, _ = gridwise_tcc(pabs, obs_abs, w)
    _, tcc_spi, _ = gridwise_tcc(pspi, obs_spi, w)

    mse_mm = float(np.mean(np.sum(w[None, :] * (pmm - obs_mm) ** 2, axis=1)))
    mse_clim_mm = float(np.mean(np.sum(w[None, :] * (clim_mm - obs_mm) ** 2, axis=1)))
    mse_seas_mm = float(np.mean(np.sum(w[None, :] * (seas_mm - obs_mm) ** 2, axis=1)))
    mse_z = float(np.mean(np.sum(w[None, :] * (pz - obs_z) ** 2, axis=1)))
    mse_clim_z = float(np.mean(np.sum(w[None, :] * obs_z ** 2, axis=1)))

    rmse_mm = float(np.sqrt(mse_mm))
    mae_mm = float(np.mean(np.sum(w[None, :] * np.abs(pmm - obs_mm), axis=1)))
    msess_mm_clim = float(1.0 - mse_mm / max(mse_clim_mm, 1e-12))
    msess_mm_seas = float(1.0 - mse_mm / max(mse_seas_mm, 1e-12))
    d_msess = float(1.0 - mse_z / max(mse_clim_z, 1e-12))

    hss3_cal = calibrated_tercile_hss(pz, obs_z, w)
    amp_ratio, csi_eq = equal_amplitude_csi(pz, obs_z, w, pct=90.0)
    w2 = np.broadcast_to(w[None, :], pfrac.shape)
    cma_ps = float(cma_ps_score(pfrac, obs_frac, weights=w2)["cma_ps"])

    # Real categorical ETS on standardized sqrt_std space (symmetry-aware thresholds)
    cat_ets = {}
    for name, op, thr in (
        ("Dry_Severe_z<-0.84", "<", -0.84),
        ("Dry_Mod_z<-0.43", "<", -0.4307),
        ("Wet_Mod_z>0.43", ">", 0.4307),
        ("Wet_Severe_z>0.84", ">", 0.84),
    ):
        cat_ets[name] = float(evaluate_event_metrics(pz, obs_z, op, thr, weights=w)["ets"])

    # Real Multiscale FSS on grid (wet anomaly z > 0.4307)
    pz_grid = np.zeros((len(pz), *valid_mask.shape), dtype=np.float64)
    oz_grid = np.zeros_like(pz_grid)
    pz_grid[:, valid_mask] = pz
    oz_grid[:, valid_mask] = obs_z
    fss = multiscale_fss(pz_grid, oz_grid, threshold=0.4307, scales=(1, 3, 5, 7, 15), mask=valid_mask)

    seas_acc = {
        sn: float(np.mean(acc_z_s[np.isin(months, ml)]))
        for sn, ml in SEASONS.items()
        if np.isin(months, ml).any()
    }

    out: Dict[str, object] = {
        "n_months": int(len(months)),
        "rmse_mm": rmse_mm,
        "mae_mm": mae_mm,
        "msess_mm_vs_clim": msess_mm_clim,
        "msess_mm_vs_seas5": msess_mm_seas,
        "acc_abs": float(np.mean(acc_abs_s)),
        "tcc_abs": float(tcc_abs),
        "dACC_sq": float(np.mean(acc_z_s)),
        "dTCC_sq": float(d_tcc),
        "dSig_sq_pct": float(d_sig),
        "dMSESS_sq": d_msess,
        "acc_spi": float(np.mean(acc_spi_s)),
        "tcc_spi": float(tcc_spi),
        "acc_log1p": float(np.mean(acc_l1p_s)),
        "hss3_cal": hss3_cal,
        "amp_ratio_sq": float(amp_ratio),
        "csi_eq_amp": float(csi_eq),
        "cma_ps": cma_ps,
        "categorical_ets": cat_ets,
        "fss_wet_z_gt_043": {str(k): float(v) for k, v in fss.items()},
        "seasonal_dACC": seas_acc,
    }
    if ref_acc_z_s is not None:
        out["sig_dACC_vs_seas5"] = paired_significance(acc_z_s, ref_acc_z_s, years)
    return out, acc_z_s
