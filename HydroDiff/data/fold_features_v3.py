"""Strict Zero-Leakage Multi-Lead MME Feature Builder for HydroDiff v3.

Builds aligned, per-fold standardized arrays for Leads 0..5 combining:
  - ECMWF SEAS5.1 (valid-masked: excludes corrupt 201109, 201110, 201701)
  - NCEP CFSv2 (369/369 full coverage; SST availability-masked)
  - JMA CPS3 & NCC CSM1.1 (availability-masked renormalization)
  - Multi-lead low-pass tp, multi-scale mask-aware smoothing (sm3/sm7),
    and meridional/zonal rainband-displacement gradients (dy, dx)
  - Static 250 m -> 0.5 deg DEM + ERA5 terrain covariates & uplift physics
  - Linear-detrended ERSSTv5 + dynamical fcst_sst + PSL ocean indices
  - Lead-gated OMI MJO features
  - Clean-masked CMFD V2.0 snowpack (log1p + train winsorization; fixes
    2019-12..2024 Korea/Changbai border artifact!)
  - CHM_PRE_V2 antecedent precipitation index (API) land memory
  - Optional pre-1994 CHM_PRE_V2 (1960-1993) EOF basis stabilization

All climatologies, stds, detrending slopes, winsorization caps, EOF bases,
MME consensus weights, and quantile knots are fitted EXCLUSIVELY on
``train_mask & seas5_valid``.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from HydroDiff.data.dataset import get_4fold_splits
from HydroDiff.data.metrics import PrecipitationTransforms, compute_area_weights
from HydroDiff.project_paths import paths

CACHE_DIR = paths.cache_dir
CLIMATE_MEM_PATH = CACHE_DIR / "causal_climate_land_memory.npz"
STATIC_TERRAIN_PATH = CACHE_DIR / "static_terrain_0p5deg.npz"
CHM_PRE94_PATH = CACHE_DIR / "chm_pre_v2_monthly_0p5deg_1960_2024.npz"

# Local 16 channels in mme_multilead_l{k}_raw.npz:
# 0:tp, 1:h200, 2:h500, 3:slp, 4:t850, 5:u200, 6:u850, 7:v850,
# 8:wspd850, 9:ushear, 10:mfc_proxy, 11:tadv850, 12:h500_gx, 13:h500_gy,
# 14:oro_uplift, 15:moist_upslope
BASE_LOCAL_IDX = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)
TERRAIN_LOCAL_IDX = (14, 15)


@dataclass
class FeatureConfigV3:
    use_mme: bool = True
    use_jma_ncc: bool = True
    use_fcst_sst: bool = True
    use_terrain: bool = True
    use_climate_land: bool = True
    include_climate_in_ridge: bool = True
    use_shift_grads: bool = True
    use_pre94_eof: bool = False
    pre94_eof_blend: float = 0.35
    clip_z: float = 4.0
    n_wide_eof: int = 5
    n_sst_eof: int = 8
    n_fcst_sst_eof: int = 8
    n_snow_eof: int = 6
    n_api_eof: int = 6

    def to_dict(self) -> Dict:
        return asdict(self)


def get_mme_cache_path(lead: int) -> Path:
    return CACHE_DIR / f"mme_multilead_l{int(lead)}_raw.npz"


# ---------------------------------------------------------------------------
# In-memory cache loader (avoids re-reading 880 MB NPZ across folds/ablations)
# ---------------------------------------------------------------------------

_RAW_CACHE: Dict[str, Dict] = {}


def load_static_caches() -> Dict:
    if "_static_v3" in _RAW_CACHE:
        return _RAW_CACHE["_static_v3"]
    with np.load(CLIMATE_MEM_PATH, allow_pickle=False) as c:
        mem = {k: c[k] for k in c.files}
    with np.load(STATIC_TERRAIN_PATH, allow_pickle=False) as t:
        ter = {k: t[k] for k in t.files}
    pre94 = None
    if CHM_PRE94_PATH.exists():
        with np.load(CHM_PRE94_PATH, allow_pickle=False) as p:
            pre94 = {k: p[k] for k in p.files}
    bundle = {"mem": mem, "terrain": ter, "pre94": pre94}
    _RAW_CACHE["_static_v3"] = bundle
    return bundle


def load_lead_raw_v3(lead: int, keep_in_memory: bool = True) -> Dict:
    key = f"lead_{int(lead)}"
    if key in _RAW_CACHE:
        return _RAW_CACHE[key]
    p = get_mme_cache_path(lead)
    if not p.exists():
        raise FileNotFoundError(f"Missing MME raw cache: {p}")
    with np.load(p, allow_pickle=False) as d:
        data = {k: d[k] for k in d.files}
    if keep_in_memory:
        _RAW_CACHE[key] = data
    return data


# ---------------------------------------------------------------------------
# Leak-free transforms & spatial operators
# ---------------------------------------------------------------------------

def mask_aware_box_smooth(arr: np.ndarray, land_mask: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Mask-aware 2D box smoothing over (..., H, W) so borders never bleed zeros."""
    if ksize <= 1:
        return arr.astype(np.float32)
    pad = ksize // 2
    orig_shape = arr.shape
    H, W = orig_shape[-2], orig_shape[-1]
    m_f = land_mask.astype(np.float32)
    x = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0) * m_f
    xt = torch.from_numpy(x.reshape(-1, 1, H, W))
    mt = torch.from_numpy(m_f.reshape(1, 1, H, W))
    num = F.avg_pool2d(F.pad(xt, (pad, pad, pad, pad), mode="replicate"), ksize, stride=1)
    den = F.avg_pool2d(F.pad(mt, (pad, pad, pad, pad), mode="replicate"), ksize, stride=1)
    out = torch.where(den > 1e-6, num / torch.clamp(den, min=1e-6), torch.zeros_like(num))
    return out.reshape(orig_shape).numpy().astype(np.float32)


def spatial_gradients_grid(arr: np.ndarray, land_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute centered meridional (dy) and zonal (dx) finite differences on (T, H, W)."""
    sm = mask_aware_box_smooth(arr, land_mask, ksize=5)
    dy = np.gradient(sm, axis=-2).astype(np.float32)
    dx = np.gradient(sm, axis=-1).astype(np.float32)
    # Zero out gradients off-land cleanly
    dy[:, ~land_mask] = 0.0
    dx[:, ~land_mask] = 0.0
    return dy, dx


def scatter_flat(flat: np.ndarray, land_mask: np.ndarray) -> np.ndarray:
    H, W = land_mask.shape
    out = np.zeros((flat.shape[0], H, W), dtype=np.float32)
    out[:, land_mask] = np.nan_to_num(flat.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return out


def _deseason_zscore_masked(
    arr: np.ndarray,
    months: np.ndarray,
    fit_mask: np.ndarray,
    sqrt_channels: Tuple[int, ...] = (),
    clip_z: float = 4.0,
    spatial_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Deseasonalize (calendar-month clim) and Z-score strictly on fit_mask."""
    x = np.asarray(arr, dtype=np.float32).copy()
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    for c in sqrt_channels:
        x[:, c] = np.sqrt(np.maximum(x[:, c], 0.0))

    c_dim = x.shape[1]
    x_tr = x[fit_mask]
    m_tr = months[fit_mask]
    g_clim = x_tr.mean(axis=0)
    anom = np.empty_like(x, dtype=np.float32)
    for m in range(1, 13):
        tr_m = m_tr == m
        clim_m = x_tr[tr_m].mean(axis=0) if np.any(tr_m) else g_clim
        idx = months == m
        if np.any(idx):
            anom[idx] = x[idx] - clim_m[None, ...]

    out = np.empty_like(anom, dtype=np.float32)
    for c in range(c_dim):
        if spatial_mask is not None:
            vals = anom[fit_mask, c][:, spatial_mask]
            mu = float(np.mean(vals))
            sd = float(np.std(vals))
        else:
            vals = anom[fit_mask, c]
            mu = float(np.mean(vals))
            sd = float(np.std(vals))
        sd = sd if sd > 1e-8 else 1.0
        zc = np.clip((anom[:, c] - mu) / sd, -clip_z, clip_z)
        if spatial_mask is not None:
            zc[:, ~spatial_mask] = 0.0
        out[:, c] = zc
    return out


def _fit_linear_detrend_zscore(
    feats: np.ndarray,
    fit_mask: np.ndarray,
    time_idx: np.ndarray,
    clip_z: float = 4.0,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Linearly detrend each column strictly using fit_mask rows, then Z-score."""
    X = np.asarray(feats, dtype=np.float64).copy()
    T, D = X.shape
    t = time_idx.astype(np.float64)
    out = np.zeros((T, D), dtype=np.float32)
    for j in range(D):
        if valid_mask is not None:
            m = fit_mask & valid_mask[:, j] & np.isfinite(X[:, j])
            mv_all = valid_mask[:, j] & np.isfinite(X[:, j])
        else:
            m = fit_mask & np.isfinite(X[:, j])
            mv_all = np.isfinite(X[:, j])
        if int(m.sum()) < 12:
            continue
        tj = t[m]
        xj = X[m, j]
        t_mu = tj.mean()
        x_mu = xj.mean()
        denom = float(np.sum((tj - t_mu) ** 2))
        slope = float(np.sum((tj - t_mu) * (xj - x_mu)) / denom) if denom > 1e-8 else 0.0
        resid = np.zeros(T, dtype=np.float64)
        resid[mv_all] = X[mv_all, j] - (x_mu + slope * (t[mv_all] - t_mu))
        r_mu = float(np.mean(resid[m]))
        r_sd = float(np.std(resid[m]))
        if r_sd < 1e-8:
            continue
        z = np.clip((resid - r_mu) / r_sd, -clip_z, clip_z)
        z[~mv_all] = 0.0
        out[:, j] = z.astype(np.float32)
    return out


def _fit_transform_svd_pcs(
    field_all: np.ndarray,
    fit_mask: np.ndarray,
    n_pcs: int,
    valid_2d_mask: Optional[np.ndarray] = None,
    area_sqrt_weights: Optional[np.ndarray] = None,
    clip_z: float = 4.0,
) -> np.ndarray:
    """Gram-SVD EOF PCs fitted strictly on fit_mask, returning standardized (T, K)."""
    T = field_all.shape[0]
    if valid_2d_mask is not None:
        flat = field_all[:, valid_2d_mask].astype(np.float64)
    else:
        flat = field_all.reshape(T, -1).astype(np.float64)
    flat = np.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
    mu = flat[fit_mask].mean(axis=0, keepdims=True)
    Xc = flat - mu
    if area_sqrt_weights is not None:
        Xc = Xc * area_sqrt_weights[None, :]
    Xtr = Xc[fit_mask]
    Ntr = Xtr.shape[0]
    if Ntr < 8 or Xtr.shape[1] < 2:
        return np.zeros((T, 1), dtype=np.float32)
    if Ntr < Xtr.shape[1]:
        G = Xtr @ Xtr.T
        eigvals, U = np.linalg.eigh(G)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        U = U[:, order]
        k = min(int(n_pcs), Ntr - 1, int(np.sum(eigvals > 1e-12)))
        if k == 0:
            return np.zeros((T, 1), dtype=np.float32)
        S = np.sqrt(eigvals[:k])
        Vt = (U[:, :k].T @ Xtr) / S[:, None]
    else:
        _, S, Vt = np.linalg.svd(Xtr, full_matrices=False)
        k = min(int(n_pcs), len(S), Ntr - 1)
        Vt = Vt[:k]
    pcs = Xc @ Vt.T
    pc_mu = pcs[fit_mask].mean(axis=0, keepdims=True)
    pc_sd = np.maximum(pcs[fit_mask].std(axis=0, keepdims=True), 1e-8)
    return np.clip((pcs - pc_mu) / pc_sd, -clip_z, clip_z).astype(np.float32)


def _compute_causal_lp_member_tp(
    adj_tp_local: np.ndarray,
    adj_months: np.ndarray,
    land_mask: np.ndarray,
    fit_mask: np.ndarray,
    lead_time: int,
    clip_z: float = 4.0,
) -> np.ndarray:
    """Causal multi-lead low-pass tp in own-clim sqrt_std space (0.20, 0.55, 0.25)."""
    if lead_time == 0:
        weights = np.array([0.0, 0.70, 0.30], dtype=np.float32)
    elif lead_time == 5:
        weights = np.array([0.30, 0.70, 0.0], dtype=np.float32)
    else:
        weights = np.array([0.20, 0.55, 0.25], dtype=np.float32)
    T = adj_tp_local.shape[0]
    L = int(land_mask.sum())
    out = np.zeros((T, L), dtype=np.float32)
    for s in range(3):
        if weights[s] == 0.0:
            continue
        tp_v = np.maximum(np.nan_to_num(adj_tp_local[:, s][:, land_mask], nan=0.0), 0.0).astype(np.float64)
        m_s = adj_months[:, s].astype(np.int32)
        sq = np.sqrt(tp_v)
        sq_tr = sq[fit_mask]
        m_tr = m_s[fit_mask]
        g_mean = sq_tr.mean(axis=0)
        g_std = np.maximum(sq_tr.std(axis=0), 0.25)
        clim = np.zeros((12, L), dtype=np.float64)
        std = np.ones((12, L), dtype=np.float64)
        for m in range(1, 13):
            idx_tr = m_tr == m
            if np.any(idx_tr):
                clim[m - 1] = sq_tr[idx_tr].mean(axis=0)
                std[m - 1] = np.maximum(sq_tr[idx_tr].std(axis=0), 0.25)
            else:
                clim[m - 1] = g_mean
                std[m - 1] = g_std
        z = np.clip((sq - clim[m_s - 1]) / std[m_s - 1], -clip_z, clip_z).astype(np.float32)
        out += weights[s] * z
    return out


def _member_tp_sqrt_std(
    tp_grid: np.ndarray,
    months: np.ndarray,
    land_mask: np.ndarray,
    fit_mask: np.ndarray,
    clip_z: float = 4.0,
) -> Tuple[np.ndarray, bool]:
    """Fast vectorized own-clim sqrt_std (T, L) using fit_mask (identical to PrecipitationTransforms)."""
    if int(fit_mask.sum()) < 36:
        return np.zeros((tp_grid.shape[0], int(land_mask.sum())), dtype=np.float32), False
    tp_v = np.maximum(np.nan_to_num(tp_grid[:, land_mask], nan=0.0), 0.0).astype(np.float64)
    sq = np.sqrt(tp_v)
    sq_tr = sq[fit_mask]
    m_tr = months[fit_mask]
    g_mean = sq_tr.mean(axis=0)
    g_std = np.maximum(sq_tr.std(axis=0), 0.25)
    clim = np.zeros((12, int(land_mask.sum())), dtype=np.float64)
    std = np.ones((12, int(land_mask.sum())), dtype=np.float64)
    for m in range(1, 13):
        idx = m_tr == m
        if np.any(idx):
            clim[m - 1] = sq_tr[idx].mean(axis=0)
            std[m - 1] = np.maximum(sq_tr[idx].std(axis=0), 0.25)
        else:
            clim[m - 1] = g_mean
            std[m - 1] = g_std
    sq_std = np.clip((sq - clim[months - 1]) / std[months - 1], -clip_z, clip_z).astype(np.float32)
    return sq_std, True


def _member_scalar_z(
    field_grid: np.ndarray,
    valid_arr: np.ndarray,
    months: np.ndarray,
    land_mask: np.ndarray,
    fit_mask: np.ndarray,
    clip_z: float = 4.0,
) -> np.ndarray:
    """Deseasonalize & Z-score a single 2D field (e.g., h500) on valid & fit_mask."""
    T = field_grid.shape[0]
    L = int(land_mask.sum())
    fm = fit_mask & valid_arr
    if int(fm.sum()) < 36:
        return np.zeros((T, L), dtype=np.float32)
    flat = np.nan_to_num(field_grid[:, land_mask], nan=0.0).astype(np.float64)
    g_mean = flat[fm].mean(axis=0)
    anom = np.zeros_like(flat)
    for m in range(1, 13):
        im_tr = fm & (months == m)
        cm = flat[im_tr].mean(axis=0) if np.any(im_tr) else g_mean
        im = valid_arr & (months == m)
        if np.any(im):
            anom[im] = flat[im] - cm[None, :]
    sd = max(float(np.std(anom[fm])), 1e-6)
    out = np.clip(anom / sd, -clip_z, clip_z).astype(np.float32)
    out[~valid_arr] = 0.0
    return out


def compute_pre94_stabilized_eof(
    y_tr_sq_flat: np.ndarray,
    land_mask: np.ndarray,
    lats: np.ndarray,
    n_components: int,
    blend_lam: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute an area-weighted spatial EOF basis stabilized with pre-1994 CHM_PRE_V2.

    Uses strictly 1960-01..1993-12 (408 months < train_start 1994-01 for ALL folds).
    On the 4,190 core cells covered by CHM_PRE_V2, forms an empirical-Bayes
    shrunk correlation basis; border cells retain strictly train-only HR variance.

    Returns:
        (mean_flat [1, L], sqrt_w [L], components [K, L])
    """
    static = load_static_caches()
    pre = static["pre94"]
    L = int(land_mask.sum())
    w = compute_area_weights(lats, land_mask) * L
    sqrt_w = np.sqrt(w)

    Y = np.nan_to_num(y_tr_sq_flat.astype(np.float64), nan=0.0)
    mu = Y.mean(axis=0, keepdims=True)
    Yc = (Y - mu) * sqrt_w[None, :]
    Ntr = Yc.shape[0]
    cov_tr = (Yc.T @ Yc) / max(Ntr - 1, 1)

    if pre is None or blend_lam <= 0.0:
        _, _, vt = np.linalg.svd(Yc, full_matrices=False)
        K = min(n_components, Ntr - 1, L)
        return mu, sqrt_w, vt[:K]

    pre_dates = pd.to_datetime(pre["dates"])
    pre_sel = np.asarray(pre_dates < pd.Timestamp("1994-01-01"), dtype=bool)
    pre_months = np.asarray(pre_dates.month, dtype=np.int32)[pre_sel]
    pre_mask = np.asarray(pre["valid_mask"], dtype=bool) & land_mask
    pre_mm = np.maximum(np.nan_to_num(pre["prec_mm"][pre_sel], nan=0.0), 0.0).astype(np.float64)

    # Map pre_mask positions into flat land_mask index
    land_idx_grid = np.full(land_mask.shape, -1, dtype=np.int32)
    land_idx_grid[land_mask] = np.arange(L, dtype=np.int32)
    core_idx = land_idx_grid[pre_mask]
    has_pre = np.zeros(L, dtype=bool)
    has_pre[core_idx] = True

    pre_v = np.sqrt(pre_mm[:, pre_mask])
    pre_z = np.zeros_like(pre_v)
    for m in range(1, 13):
        im = pre_months == m
        if np.any(im):
            cm = pre_v[im].mean(axis=0)
            cs = np.maximum(pre_v[im].std(axis=0), 0.25)
            pre_z[im] = np.clip((pre_v[im] - cm) / cs, -4.0, 4.0)
    # Match pre94 per-cell variance to train_mask HR weighted variance on core cells
    pre_zc = (pre_z - pre_z.mean(axis=0, keepdims=True)) * sqrt_w[None, core_idx]
    pre_cov_core = (pre_zc.T @ pre_zc) / max(pre_zc.shape[0] - 1, 1)

    # Fast synthetic matrix approach: stack sqrt(1-lam)*Yc_tr and sqrt(lam)*P_ext
    # Fill border cells (~1053 px) of pre94 using nearest core cell from CHM_PRE_V2
    if np.any(~has_pre):
        yy, xx = np.where(land_mask)
        coords_core = np.stack([yy[has_pre], xx[has_pre]], axis=1)
        coords_miss = np.stack([yy[~has_pre], xx[~has_pre]], axis=1)
        tree = cKDTree(coords_core)
        _, nn = tree.query(coords_miss, k=1)
        pre_full = np.zeros((pre_zc.shape[0], L), dtype=np.float64)
        pre_full[:, has_pre] = pre_zc
        # Rescale border cell by its local sqrt_w ratio
        ratio_w = sqrt_w[~has_pre] / np.maximum(sqrt_w[core_idx[nn]], 1e-6)
        pre_full[:, ~has_pre] = pre_zc[:, nn] * ratio_w[None, :]
    else:
        pre_full = pre_zc

    # Match total Frobenius energy of pre94 matrix to train matrix so blend_lam is exact
    e_tr = float(np.sum(Yc ** 2) / max(Ntr - 1, 1))
    e_pre = float(np.sum(pre_full ** 2) / max(pre_full.shape[0] - 1, 1))
    scale_pre = np.sqrt(e_tr / max(e_pre, 1e-12))

    # Combined weighted data matrix whose Gram/outer product IS (1-lam)*cov_tr + lam*cov_pre
    A_tr = Yc * np.sqrt((1.0 - blend_lam) / max(Ntr - 1, 1))
    A_pre = pre_full * (scale_pre * np.sqrt(blend_lam / max(pre_full.shape[0] - 1, 1)))
    A_comb = np.concatenate([A_tr, A_pre], axis=0)
    _, _, vt = np.linalg.svd(A_comb, full_matrices=False)
    K = min(n_components, A_comb.shape[0] - 1, L)
    return mu, sqrt_w, vt[:K]


# ---------------------------------------------------------------------------
# Main strict per-fold builder
# ---------------------------------------------------------------------------

def build_fold_data_v3(
    lead_time: int,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    cfg: Optional[FeatureConfigV3] = None,
) -> Dict:
    """Build strictly leak-free per-fold HydroDiff v3 features for one lead & fold."""
    if cfg is None:
        cfg = FeatureConfigV3()

    raw = load_lead_raw_v3(lead_time)
    static = load_static_caches()
    mem = static["mem"]
    ter = static["terrain"]

    dates_all = pd.to_datetime(raw["dates"])
    init_dates_all = [str(x) for x in raw["init_dates"]]
    months_all = np.asarray(raw["months"], dtype=np.int32)
    years_all = np.asarray(dates_all.year, dtype=np.int32)
    lats = np.asarray(raw["latitudes"], dtype=np.float32)
    lons = np.asarray(raw["longitudes"], dtype=np.float32)
    wide_lats = np.asarray(raw["wide_lats"], dtype=np.float32)
    land_mask = np.asarray(raw["valid_mask"], dtype=bool)
    seas5_valid = np.asarray(raw["seas5_valid"], dtype=bool)
    cfsv2_valid = np.asarray(raw["cfsv2_valid"], dtype=bool)
    cfsv2_sst_valid = np.asarray(raw["cfsv2_sst_valid"], dtype=bool)
    jma_tp_valid = np.asarray(raw["jma_tp_valid"], dtype=bool)
    jma_h500_valid = np.asarray(raw["jma_h500_valid"], dtype=bool)
    ncc_valid = np.asarray(raw["ncc_valid"], dtype=bool)
    T = len(dates_all)
    L = int(land_mask.sum())
    time_idx = np.arange(T, dtype=np.float64)

    # Strict training & test evaluation masks (aligned with SEAS5-valid months)
    tr_full = np.asarray(train_mask, dtype=bool)
    te_full = np.asarray(test_mask, dtype=bool)
    tr_valid = tr_full & seas5_valid
    te_valid = te_full & seas5_valid
    area_w = compute_area_weights(lats, land_mask)

    # Target observations & strictly train-fitted obs_tf
    hr_mm_all = np.maximum(np.nan_to_num(raw["hr_mm"][:, land_mask], nan=0.0), 0.0).astype(np.float64)
    obs_tf = PrecipitationTransforms(hr_mm_all, months_all, land_mask, tr_valid)
    y_sq_all = obs_tf.to_sqrt_std(hr_mm_all, months_all).astype(np.float32)
    y_sq_anom_all = obs_tf.to_sqrt_anom(hr_mm_all, months_all).astype(np.float32)

    # --- Member 1: SEAS5.1 ---
    s5_loc_raw = np.asarray(raw["seas5_local"], dtype=np.float32)  # (T, 16, H, W)
    s5_wide_raw = np.asarray(raw["seas5_wide"], dtype=np.float32)  # (T, 11, 22, 37)
    s5_tp_mm_all = np.maximum(np.nan_to_num(s5_loc_raw[:, 0][:, land_mask], nan=0.0), 0.0).astype(np.float64)
    s5_tf = PrecipitationTransforms(s5_tp_mm_all, months_all, land_mask, tr_valid)
    s5_tp_sq_all = np.clip(s5_tf.to_sqrt_std(s5_tp_mm_all, months_all), -cfg.clip_z, cfg.clip_z).astype(np.float32)
    s5_tp_sq_all[~seas5_valid] = 0.0
    s5_bc_mm_all = np.maximum(obs_tf.clim_mm[months_all - 1] + s5_tf.to_abs_anom(s5_tp_mm_all, months_all), 0.0).astype(np.float32)
    s5_qm_mm_all = np.zeros_like(s5_tp_mm_all, dtype=np.float32)
    if np.any(te_valid):
        s5_qm_mm_all[te_valid] = obs_tf.from_spi(
            s5_tf.to_spi(s5_tp_mm_all[te_valid], months_all[te_valid]), months_all[te_valid]
        ).astype(np.float32)
    s5_tp_lp_all = _compute_causal_lp_member_tp(
        raw["seas5_adj_tp"], raw["seas5_adj_months"], land_mask, tr_valid, lead_time, cfg.clip_z
    )
    s5_tp_lp_all[~seas5_valid] = 0.0

    # --- Member 2: CFSv2 ---
    cf_loc_raw = np.asarray(raw["cfsv2_local"], dtype=np.float32)
    cf_wide_raw = np.asarray(raw["cfsv2_wide"], dtype=np.float32)
    cf_tp_sq_all, cf_tf = _member_tp_sqrt_std(cf_loc_raw[:, 0], months_all, land_mask, tr_valid & cfsv2_valid, cfg.clip_z)
    cf_tp_lp_all = _compute_causal_lp_member_tp(
        raw["cfsv2_adj_tp"], raw["cfsv2_adj_months"], land_mask, tr_valid & cfsv2_valid, lead_time, cfg.clip_z
    )
    cf_tp_lp_all[~cfsv2_valid] = 0.0

    # --- Members 3 & 4: JMA CPS3 & NCC CSM1.1 (availability-masked) ---
    jma_tp_sq_all, jma_tf = _member_tp_sqrt_std(raw["jma_tp_local"], months_all, land_mask, tr_valid & jma_tp_valid, cfg.clip_z)
    jma_tp_sq_all[~jma_tp_valid] = 0.0
    ncc_tp_sq_all, ncc_tf = _member_tp_sqrt_std(raw["ncc_tp_local"], months_all, land_mask, tr_valid & ncc_valid, cfg.clip_z)
    ncc_tp_sq_all[~ncc_valid] = 0.0

    # --- Strictly train-only member skill weights & availability-masked MME consensus ---
    def _train_skill_score(pred_sq: np.ndarray, vmask: np.ndarray) -> float:
        fm = tr_valid & vmask
        if int(fm.sum()) < 36:
            return 0.0
        # Area-weighted pooled correlation with obs y_sq on train_valid
        p = pred_sq[fm]
        o = y_sq_all[fm]
        num = float(np.sum(area_w[None, :] * p * o))
        den = float(np.sqrt(np.sum(area_w[None, :] * p * p) * np.sum(area_w[None, :] * o * o)))
        return max(num / max(den, 1e-12), 0.0)

    r_s5 = _train_skill_score(s5_tp_sq_all, seas5_valid)
    r_cf = _train_skill_score(cf_tp_sq_all, cfsv2_valid) if (cfg.use_mme and cf_tf) else 0.0
    r_jm = _train_skill_score(jma_tp_sq_all, jma_tp_valid) if (cfg.use_mme and cfg.use_jma_ncc and jma_tf) else 0.0
    r_nc = _train_skill_score(ncc_tp_sq_all, ncc_valid) if (cfg.use_mme and cfg.use_jma_ncc and ncc_tf) else 0.0

    # Floor positive weights gently so MME diversity helps even when one model dominates L0
    def _mme_combine(arrays: List[np.ndarray], valids: List[np.ndarray], base_w: List[float]) -> Tuple[np.ndarray, np.ndarray]:
        num = np.zeros((T, L), dtype=np.float32)
        den = np.zeros((T, 1), dtype=np.float32)
        # First pass: weighted mean
        for a, v, bw in zip(arrays, valids, base_w):
            if bw <= 0.0:
                continue
            vf = v.astype(np.float32)[:, None]
            num += (bw * vf) * a
            den += bw * vf
        mean = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
        # Second pass: weighted std (spread across available models)
        var_num = np.zeros((T, L), dtype=np.float32)
        for a, v, bw in zip(arrays, valids, base_w):
            if bw <= 0.0:
                continue
            vf = v.astype(np.float32)[:, None]
            var_num += (bw * vf) * (a - mean) ** 2
        std = np.sqrt(np.where(den > 1e-6, var_num / np.maximum(den, 1e-6), 0.0)).astype(np.float32)
        return mean, std

    w_s5 = max(r_s5, 0.05) ** 1.3
    w_cf = (max(r_cf, 0.03) ** 1.3) if (cfg.use_mme and cf_tf) else 0.0
    w_jm = (max(r_jm, 0.03) ** 1.3) if (cfg.use_mme and cfg.use_jma_ncc and jma_tf) else 0.0
    w_nc = (max(r_nc, 0.03) ** 1.3) if (cfg.use_mme and cfg.use_jma_ncc and ncc_tf) else 0.0

    # Also keep equal-weight lp consensus vs weighted lp consensus
    mme_tp_cons, mme_tp_spread = _mme_combine(
        [s5_tp_sq_all, cf_tp_sq_all, jma_tp_sq_all, ncc_tp_sq_all],
        [seas5_valid, cfsv2_valid, jma_tp_valid, ncc_valid],
        [w_s5, w_cf, w_jm, w_nc],
    )
    mme_tp_lp_cons, mme_tp_lp_spread = _mme_combine(
        [s5_tp_lp_all, cf_tp_lp_all, jma_tp_sq_all, ncc_tp_sq_all],
        [seas5_valid, cfsv2_valid, jma_tp_valid, ncc_valid],
        [w_s5, w_cf, w_jm, w_nc],
    )
    mme_s5_cf_abs = np.abs(s5_tp_lp_all - cf_tp_lp_all).astype(np.float32)

    # H500 consensus across available members
    s5_h500_z = _member_scalar_z(s5_loc_raw[:, 2], seas5_valid, months_all, land_mask, tr_valid, cfg.clip_z)
    cf_h500_z = _member_scalar_z(cf_loc_raw[:, 2], cfsv2_valid, months_all, land_mask, tr_valid, cfg.clip_z)
    jm_h500_z = _member_scalar_z(raw["jma_h500_local"], jma_h500_valid, months_all, land_mask, tr_valid, cfg.clip_z)
    nc_h500_z = _member_scalar_z(raw["ncc_h500_local"], ncc_valid, months_all, land_mask, tr_valid, cfg.clip_z)
    mme_h500_cons, mme_h500_spread = _mme_combine(
        [s5_h500_z, cf_h500_z, jm_h500_z, nc_h500_z],
        [seas5_valid, cfsv2_valid, jma_h500_valid, ncc_valid],
        [1.0, 0.8 if cfg.use_mme else 0.0, 0.6 if (cfg.use_mme and cfg.use_jma_ncc) else 0.0, 0.4 if (cfg.use_mme and cfg.use_jma_ncc) else 0.0],
    )

    # --- Deseasonalized local & wide dynamic fields ---
    s5_loc_z = _deseason_zscore_masked(s5_loc_raw, months_all, tr_valid, sqrt_channels=(0,), clip_z=cfg.clip_z, spatial_mask=land_mask)
    s5_loc_z[:, 0, land_mask] = s5_tp_sq_all
    s5_wide_z = _deseason_zscore_masked(s5_wide_raw, months_all, tr_valid, sqrt_channels=(0,), clip_z=cfg.clip_z)

    # Build local MOS stack (compact, physically ordered channels on (T, C, H, W))
    local_channels_grid: List[np.ndarray] = [
        scatter_flat(s5_tp_sq_all, land_mask),       # 0: SEAS5 tp sqrt_std
        scatter_flat(s5_tp_lp_all, land_mask),       # 1: SEAS5 low-pass tp
        s5_loc_z[:, 2],                              # 2: SEAS5 h500
        s5_loc_z[:, 6],                              # 3: SEAS5 u850
        s5_loc_z[:, 7],                              # 4: SEAS5 v850
        s5_loc_z[:, 10],                             # 5: SEAS5 mfc_proxy
        s5_loc_z[:, 4],                              # 6: SEAS5 t850
        s5_loc_z[:, 1],                              # 7: SEAS5 h200
        s5_loc_z[:, 5],                              # 8: SEAS5 u200
        s5_loc_z[:, 9],                              # 9: SEAS5 ushear
        s5_loc_z[:, 11],                             # 10: SEAS5 tadv850
    ]
    mos_compact_ch = [0, 1, 2, 3, 4, 5]

    if cfg.use_mme:
        cf_loc_z = _deseason_zscore_masked(cf_loc_raw, months_all, tr_valid & cfsv2_valid, sqrt_channels=(0,), clip_z=cfg.clip_z, spatial_mask=land_mask)
        cf_loc_z[:, 0, land_mask] = cf_tp_sq_all
        cf_wide_z = _deseason_zscore_masked(cf_wide_raw, months_all, tr_valid & cfsv2_valid, sqrt_channels=(0,), clip_z=cfg.clip_z)
        mme_tp_lp_grid = scatter_flat(mme_tp_lp_cons, land_mask)
        mme_tp_grid = scatter_flat(mme_tp_cons, land_mask)
        mme_h500_grid = scatter_flat(mme_h500_cons, land_mask)
        local_channels_grid.extend([
            scatter_flat(cf_tp_lp_all, land_mask),   # 11: CFSv2 low-pass tp
            mme_tp_grid,                             # 12: MME tp consensus
            mme_tp_lp_grid,                          # 13: MME lp tp consensus
            mme_h500_grid,                           # 14: MME h500 consensus
            cf_loc_z[:, 10],                         # 15: CFSv2 mfc_proxy
        ])
        mos_compact_ch.extend([11, 13, 14])
        if cfg.use_jma_ncc and jma_tf:
            local_channels_grid.append(scatter_flat(jma_tp_sq_all, land_mask))
        # Consensus wide grid (0.55 SEAS5 + 0.45 CFSv2) + spread
        mme_wide_cons = (0.55 * s5_wide_z + 0.45 * cf_wide_z).astype(np.float32)
        mme_wide_spread = np.abs(s5_wide_z - cf_wide_z).astype(np.float32)
    else:
        mme_tp_lp_grid = scatter_flat(s5_tp_lp_all, land_mask)
        mme_h500_grid = s5_loc_z[:, 2]
        mme_wide_cons = s5_wide_z
        mme_wide_spread = np.zeros_like(s5_wide_z)

    if cfg.use_terrain:
        local_channels_grid.extend([
            s5_loc_z[:, 14],                         # SEAS5 oro_uplift
            s5_loc_z[:, 15],                         # SEAS5 moist_upslope
        ])
        mos_compact_ch.append(len(local_channels_grid) - 1)
        if cfg.use_mme:
            local_channels_grid.append(cf_loc_z[:, 15])  # CFSv2 moist_upslope

    # Spatial multi-scale smoothing & rainband displacement gradients (dy, dx)
    shift_feats_grid: List[np.ndarray] = []
    if cfg.use_shift_grads:
        s5_sm3 = mask_aware_box_smooth(scatter_flat(s5_tp_lp_all, land_mask), land_mask, 3)
        s5_sm7 = mask_aware_box_smooth(scatter_flat(s5_tp_lp_all, land_mask), land_mask, 7)
        cons_sm3 = mask_aware_box_smooth(mme_tp_lp_grid, land_mask, 3)
        cons_sm7 = mask_aware_box_smooth(mme_tp_lp_grid, land_mask, 7)
        c_dy, c_dx = spatial_gradients_grid(mme_tp_lp_grid, land_mask)
        h_dy, h_dx = spatial_gradients_grid(mme_h500_grid, land_mask)
        shift_feats_grid = [s5_sm3, s5_sm7, cons_sm3, cons_sm7, c_dy, c_dx, h_dy, h_dx]
        # Scale gradient channels smoothly strictly on train
        for idx_g in range(4, 8):
            sd_g = max(float(np.std(shift_feats_grid[idx_g][tr_valid][:, land_mask])), 1e-6)
            shift_feats_grid[idx_g] = np.clip(shift_feats_grid[idx_g] / sd_g, -cfg.clip_z, cfg.clip_z).astype(np.float32)

    local_stack = np.stack(local_channels_grid, axis=1).astype(np.float32)  # (T, C_loc, H, W)
    mos_stack_parts = [local_stack[:, mos_compact_ch]]
    if cfg.use_shift_grads:
        # Include sm3, sm7, dy, dx of MME lp tp & h500 dy, dx
        mos_stack_parts.append(np.stack([shift_feats_grid[2], shift_feats_grid[3], shift_feats_grid[4], shift_feats_grid[5], shift_feats_grid[6]], axis=1))
    mos_stack = np.concatenate(mos_stack_parts, axis=1).astype(np.float32)

    # Static terrain standardized features on China land cells (10, L)
    ter_arr = np.asarray(ter["terrain"], dtype=np.float32)  # (10, 120, 140)
    ter_flat = ter_arr[:, land_mask]  # (10, L)
    ter_mu = ter_flat.mean(axis=1, keepdims=True)
    ter_sd = np.maximum(ter_flat.std(axis=1, keepdims=True), 1e-6)
    terrain_land_z = np.clip((ter_flat - ter_mu) / ter_sd, -4.0, 4.0).astype(np.float32)

    # --- Wide-domain EOF PCs (area-weighted) ---
    cos_w_wide = np.sqrt(np.clip(np.cos(np.deg2rad(wide_lats)), 1e-6, 1.0))
    wide_eof_parts = []
    for c_idx in range(mme_wide_cons.shape[1]):
        fld = mme_wide_cons[:, c_idx] * cos_w_wide[None, :, None]
        wide_eof_parts.append(_fit_transform_svd_pcs(fld, tr_valid, cfg.n_wide_eof, clip_z=cfg.clip_z))
    wide_eof_all = np.concatenate(wide_eof_parts, axis=1).astype(np.float32)

    # Local consensus EOF PCs
    sqrt_aw = np.sqrt(area_w * L)
    loc_eof_parts = [
        _fit_transform_svd_pcs(s5_tp_lp_all, tr_valid, 6, area_sqrt_weights=sqrt_aw, clip_z=cfg.clip_z),
        _fit_transform_svd_pcs(mme_tp_lp_cons, tr_valid, 6, area_sqrt_weights=sqrt_aw, clip_z=cfg.clip_z),
        _fit_transform_svd_pcs(mme_h500_cons, tr_valid, 5, area_sqrt_weights=sqrt_aw, clip_z=cfg.clip_z),
    ]
    if cfg.use_mme:
        loc_eof_parts.append(_fit_transform_svd_pcs(cf_tp_lp_all, tr_valid, 5, area_sqrt_weights=sqrt_aw, clip_z=cfg.clip_z))
    if cfg.use_terrain:
        oro_flat = s5_loc_z[:, 14, land_mask]
        loc_eof_parts.append(_fit_transform_svd_pcs(oro_flat, tr_valid, 4, area_sqrt_weights=sqrt_aw, clip_z=cfg.clip_z))
    local_eof_all = np.concatenate(loc_eof_parts, axis=1).astype(np.float32)

    # --- Causal Climate, Forecast SST, MJO, Snow & API aligned on init_dates ---
    mem_inits = {str(x): i for i, x in enumerate(mem["init_dates"])}
    mem_idx = np.array([mem_inits[dt_s] for dt_s in init_dates_all], dtype=np.int64)

    # ERSSTv5 observed lagged indices (lags 1, 2 + lag1-lag3 trend) - LINEAR DETRENDED
    ersst_raw = np.asarray(mem["ersst_idx_lags"][mem_idx], dtype=np.float32)  # (T, 6, 16)
    ersst_feat_raw = np.concatenate([ersst_raw[:, 0, :], ersst_raw[:, 1, :], ersst_raw[:, 0, :] - ersst_raw[:, 2, :]], axis=1)
    ersst_idx_z = _fit_linear_detrend_zscore(ersst_feat_raw, tr_valid, time_idx, clip_z=cfg.clip_z)

    # ERSSTv5 lag-1 spatial field EOFs (strictly causal)
    ersst_fld = np.asarray(mem["ersst_field_lag1"][mem_idx], dtype=np.float32)
    ersst_omask = np.asarray(mem["ersst_ocean_mask"], dtype=bool)
    ersst_lats = np.asarray(mem["ersst_lats"], dtype=np.float32)
    ersst_aw = np.sqrt(compute_area_weights(ersst_lats, ersst_omask))
    # Remove calendar-month clim & detrend global mean softly via deseasonalization
    ersst_fld_z = _deseason_zscore_masked(ersst_fld[:, None, :, :], months_all, tr_valid, clip_z=cfg.clip_z, spatial_mask=ersst_omask)[:, 0]
    ersst_eof_z = _fit_transform_svd_pcs(ersst_fld_z, tr_valid, cfg.n_sst_eof, valid_2d_mask=ersst_omask, area_sqrt_weights=ersst_aw, clip_z=cfg.clip_z)

    # Dynamical Forecast SST (SEAS5 + avail-masked CFSv2) - LINEAR DETRENDED
    fcst_sst_idx_z = np.zeros((T, 7), dtype=np.float32)
    fcst_sst_eof_z = np.zeros((T, cfg.n_fcst_sst_eof), dtype=np.float32)
    if cfg.use_fcst_sst:
        s5_fsst_idx = np.asarray(raw["seas5_fcst_sst_idx"], dtype=np.float32)
        cf_fsst_idx = np.asarray(raw["cfsv2_fcst_sst_idx"], dtype=np.float32)
        # Availability-masked consensus of dynamical SST indices
        fsst_cons = np.zeros_like(s5_fsst_idx)
        for ti in range(T):
            w_t = 0.0
            acc = np.zeros(7, dtype=np.float64)
            if seas5_valid[ti] and np.all(np.isfinite(s5_fsst_idx[ti])):
                acc += 0.55 * s5_fsst_idx[ti]
                w_t += 0.55
            if cfg.use_mme and cfsv2_sst_valid[ti] and np.all(np.isfinite(cf_fsst_idx[ti])):
                acc += 0.45 * cf_fsst_idx[ti]
                w_t += 0.45
            if w_t > 0:
                fsst_cons[ti] = (acc / w_t).astype(np.float32)
        fsst_v = seas5_valid | (cfsv2_sst_valid if cfg.use_mme else np.zeros(T, dtype=bool))
        fsst_vmask = np.broadcast_to(fsst_v[:, None], (T, 7))
        fcst_sst_idx_z = _fit_linear_detrend_zscore(fsst_cons, tr_valid, time_idx, clip_z=cfg.clip_z, valid_mask=fsst_vmask)

        s5_fsst_fld = np.asarray(raw["seas5_fcst_sst_wide"], dtype=np.float32)
        s5_fsst_omask = np.asarray(raw["seas5_sst_ocean_mask"], dtype=bool)
        s5_fsst_lats = np.asarray(raw["seas5_sst_lats"], dtype=np.float32)
        s5_fsst_aw = np.sqrt(compute_area_weights(s5_fsst_lats, s5_fsst_omask))
        s5_fsst_z = _deseason_zscore_masked(s5_fsst_fld[:, None, :, :], months_all, tr_valid, clip_z=cfg.clip_z, spatial_mask=s5_fsst_omask)[:, 0]
        fcst_sst_eof_z = _fit_transform_svd_pcs(s5_fsst_z, tr_valid, cfg.n_fcst_sst_eof, valid_2d_mask=s5_fsst_omask, area_sqrt_weights=s5_fsst_aw, clip_z=cfg.clip_z)

    # PSL, OMI (lead-gated), Clean CMFD Snow, CHM API
    psl_z = np.zeros((T, 16), dtype=np.float32)
    omi_z = np.zeros((T, 11), dtype=np.float32)
    snow_reg_z = np.zeros((T, 10), dtype=np.float32)
    snow_eof_z = np.zeros((T, cfg.n_snow_eof), dtype=np.float32)
    api_reg_z = np.zeros((T, 20), dtype=np.float32)
    api_eof_z = np.zeros((T, cfg.n_api_eof), dtype=np.float32)
    api_local_z = np.zeros((T, 2, L), dtype=np.float32)
    snow_clean_mask = np.asarray(mem["cmfd_snow_clean_mask"], dtype=bool) & land_mask

    if cfg.use_climate_land:
        # PSL lag1 + (lag1 - lag3) trend, linearly detrended
        psl_raw = np.asarray(mem["psl_indices_lag1_to_lag3"][mem_idx], dtype=np.float32)  # (T, 3, 8)
        psl_comb = np.concatenate([psl_raw[:, 0, :], psl_raw[:, 0, :] - psl_raw[:, 2, :]], axis=1)
        psl_z = _fit_linear_detrend_zscore(psl_comb, tr_valid, time_idx, clip_z=cfg.clip_z)

        # OMI MJO (naturally gated by lead decay tau=1.5 months)
        omi_raw = np.asarray(mem["omi_features"][mem_idx], dtype=np.float32)  # (T, 11)
        omi_mu = omi_raw[tr_valid].mean(axis=0, keepdims=True)
        omi_sd = np.maximum(omi_raw[tr_valid].std(axis=0, keepdims=True), 1e-6)
        mjo_gate = float(np.exp(-lead_time / 1.5))
        omi_z = (np.clip((omi_raw - omi_mu) / omi_sd, -cfg.clip_z, cfg.clip_z) * mjo_gate).astype(np.float32)

        # CRITICAL: CMFD snowpack with clean mask + log1p + train winsorization!
        snow_reg_raw = np.log1p(np.maximum(np.asarray(mem["cmfd_snow_regional"][mem_idx], dtype=np.float32), 0.0)).reshape(T, -1)
        lo_sr = np.percentile(snow_reg_raw[tr_valid], 0.5, axis=0, keepdims=True)
        hi_sr = np.percentile(snow_reg_raw[tr_valid], 99.5, axis=0, keepdims=True)
        snow_reg_w = np.clip(snow_reg_raw, lo_sr, hi_sr)
        snow_reg_z = _fit_linear_detrend_zscore(snow_reg_w, tr_valid, time_idx, clip_z=cfg.clip_z)

        snow_sp_raw = np.log1p(np.maximum(np.nan_to_num(np.asarray(mem["cmfd_snow_0p5deg"][mem_idx], dtype=np.float32), nan=0.0), 0.0))
        snow_sp_raw[:, :, ~snow_clean_mask] = 0.0
        # Train-only spatial upper cap on clean mask (prevents any residual border spikes)
        for ch in range(snow_sp_raw.shape[1]):
            cap = float(np.percentile(snow_sp_raw[tr_valid, ch][:, snow_clean_mask], 99.5))
            snow_sp_raw[:, ch] = np.clip(snow_sp_raw[:, ch], 0.0, max(cap, 0.1))
        snow_sp_z = _deseason_zscore_masked(snow_sp_raw, months_all, tr_valid, clip_z=cfg.clip_z, spatial_mask=snow_clean_mask)
        snow_aw = np.sqrt(compute_area_weights(lats, snow_clean_mask))
        snow_eof_z = _fit_transform_svd_pcs(snow_sp_z[:, 1], tr_valid, cfg.n_snow_eof, valid_2d_mask=snow_clean_mask, area_sqrt_weights=snow_aw, clip_z=cfg.clip_z)

        # CHM API land memory (clean historical soil-moisture proxy)
        api_reg_raw = np.asarray(mem["chm_api_regional"][mem_idx], dtype=np.float32).copy()  # (T, 4, 5)
        api_reg_raw[:, :3, :] = np.log1p(np.maximum(api_reg_raw[:, :3, :], 0.0))
        api_reg_flat = api_reg_raw.reshape(T, -1)
        api_reg_z = _fit_linear_detrend_zscore(api_reg_flat, tr_valid, time_idx, clip_z=cfg.clip_z)

        api_sp_raw = np.nan_to_num(np.asarray(mem["chm_api_0p5deg"][mem_idx], dtype=np.float32), nan=0.0)
        api_sp_raw[:, :3] = np.log1p(np.maximum(api_sp_raw[:, :3], 0.0))
        api_sp_z = _deseason_zscore_masked(api_sp_raw, months_all, tr_valid, clip_z=cfg.clip_z, spatial_mask=land_mask)
        api_eof_z = _fit_transform_svd_pcs(api_sp_z[:, 1], tr_valid, cfg.n_api_eof, valid_2d_mask=land_mask, area_sqrt_weights=sqrt_aw, clip_z=cfg.clip_z)
        # Keep api_15d (ch 0) & api_45d (ch 1) on land mask for local MOS persistence
        api_local_z = api_sp_z[:, :2, land_mask].astype(np.float32)

    # Calendar harmonics (1st & 2nd) & warm indicator (AMJJAS: 4..9)
    a1 = 2.0 * np.pi * (months_all.astype(np.float32) - 1.0) / 12.0
    a2 = 4.0 * np.pi * (months_all.astype(np.float32) - 1.0) / 12.0
    season_harm = np.stack([np.sin(a1), np.cos(a1), np.sin(a2), np.cos(a2)], axis=-1).astype(np.float32)
    is_warm = ((months_all >= 4) & (months_all <= 9)).astype(bool)
    lead_norm = np.full((T, 1), lead_time / 5.0, dtype=np.float32)

    # Compact ocean + land + MJO conditioning vectors
    ocean_cond = np.concatenate([ersst_idx_z[:, :16], ersst_eof_z[:, :6], fcst_sst_idx_z, fcst_sst_eof_z[:, :6]], axis=1).astype(np.float32)
    land_mjo_cond = np.concatenate([psl_z[:, :8], omi_z, snow_reg_z[:, :6], snow_eof_z[:, :4], api_reg_z[:, :10], api_eof_z[:, :4]], axis=1).astype(np.float32)
    driver_cond = np.concatenate([ocean_cond, land_mjo_cond, season_harm, lead_norm], axis=1).astype(np.float32)

    # Per-month MME uncertainty / spread summary features (for heteroscedastic diffusion!)
    mme_spread_mean = np.sum(area_w[None, :] * mme_tp_lp_spread, axis=1, keepdims=True).astype(np.float32)
    mme_s5cf_mean = np.sum(area_w[None, :] * mme_s5_cf_abs, axis=1, keepdims=True).astype(np.float32)
    mme_h500_spr_mean = np.sum(area_w[None, :] * mme_h500_spread, axis=1, keepdims=True).astype(np.float32)
    s5_amp = np.sqrt(np.sum(area_w[None, :] * s5_tp_lp_all ** 2, axis=1, keepdims=True)).astype(np.float32)
    mme_amp = np.sqrt(np.sum(area_w[None, :] * mme_tp_lp_cons ** 2, axis=1, keepdims=True)).astype(np.float32)
    spread_feats = np.concatenate([mme_spread_mean, mme_s5cf_mean, mme_h500_spr_mean, s5_amp, mme_amp, season_harm[:, :2], is_warm.astype(np.float32)[:, None]], axis=1).astype(np.float32)

    # Pre-1994 stabilized target EOF basis (optional)
    pre94_eof_tuple = None
    if cfg.use_pre94_eof:
        pre94_eof_tuple = compute_pre94_stabilized_eof(
            y_sq_all[tr_valid], land_mask, lats, n_components=40, blend_lam=cfg.pre94_eof_blend
        )

    # Build structured typed tokens for HydroToken_CrossAttn (T, N_tokens, D_raw)
    # Kept clean as a dict of named arrays so models can tokenize cleanly
    token_groups = {
        "seas5_eof": _fit_transform_svd_pcs(s5_tp_lp_all, tr_valid, 8, area_sqrt_weights=sqrt_aw, clip_z=cfg.clip_z),
        "cfsv2_eof": _fit_transform_svd_pcs(cf_tp_lp_all if cfg.use_mme else s5_tp_lp_all, tr_valid, 8, area_sqrt_weights=sqrt_aw, clip_z=cfg.clip_z),
        "mme_cons_eof": _fit_transform_svd_pcs(mme_tp_lp_cons, tr_valid, 8, area_sqrt_weights=sqrt_aw, clip_z=cfg.clip_z),
        "mme_spread_eof": _fit_transform_svd_pcs(mme_tp_lp_spread if cfg.use_mme else np.zeros_like(s5_tp_lp_all), tr_valid, 6, area_sqrt_weights=sqrt_aw, clip_z=cfg.clip_z),
        "wide_circ": wide_eof_all[:, :16],
        "ocean_ersst": np.concatenate([ersst_idx_z[:, :12], ersst_eof_z[:, :4]], axis=1),
        "fcst_sst": np.concatenate([fcst_sst_idx_z, fcst_sst_eof_z[:, :5]], axis=1),
        "psl": psl_z[:, :12],
        "snow": np.concatenate([snow_reg_z[:, :6], snow_eof_z[:, :4]], axis=1),
        "api": np.concatenate([api_reg_z[:, :8], api_eof_z[:, :4]], axis=1),
        "omi_mjo": omi_z,
        "season": np.concatenate([season_harm, lead_norm], axis=1),
    }

    # Global flat feature vector for Stage-1 analytical Ridge & FiLM
    global_parts = [
        local_eof_all,
        wide_eof_all,
        ersst_idx_z[:, :16],
        ersst_eof_z,
    ]
    if cfg.use_fcst_sst:
        global_parts.extend([fcst_sst_idx_z, fcst_sst_eof_z])
    if cfg.use_climate_land and cfg.include_climate_in_ridge:
        global_parts.extend([psl_z[:, :12], omi_z, snow_reg_z[:, :6], snow_eof_z, api_reg_z[:, :10], api_eof_z])
    global_parts.append(season_harm)
    global_X_all = np.concatenate(global_parts, axis=1).astype(np.float32)

    return {
        "lead_time": int(lead_time),
        "cfg": cfg.to_dict(),
        "land_mask": land_mask,
        "snow_clean_mask": snow_clean_mask,
        "lats": lats,
        "lons": lons,
        "area_weights": area_w,
        "terrain_land_z": terrain_land_z,
        "tr_mask": tr_valid,
        "te_mask": te_valid,
        "obs_tf": obs_tf,
        "s5_tf": s5_tf,
        "member_weights": {"s5": float(w_s5), "cf": float(w_cf), "jma": float(w_jm), "ncc": float(w_nc)},
        "member_r_train": {"s5": float(r_s5), "cf": float(r_cf), "jma": float(r_jm), "ncc": float(r_nc)},
        "pre94_eof": pre94_eof_tuple,
        # Train arrays (already filtered to tr_valid)
        "dates_tr": dates_all[tr_valid],
        "months_tr": months_all[tr_valid],
        "years_tr": years_all[tr_valid],
        "is_warm_tr": is_warm[tr_valid],
        "y_tr_mm": hr_mm_all[tr_valid].astype(np.float32),
        "y_tr_sq": y_sq_all[tr_valid],
        "y_tr_sq_anom": y_sq_anom_all[tr_valid],
        "mos_stack_tr": mos_stack[tr_valid],
        "local_stack_tr": local_stack[tr_valid],
        "mme_wide_cons_tr": mme_wide_cons[tr_valid],
        "mme_wide_spread_tr": mme_wide_spread[tr_valid],
        "mme_tp_lp_tr": mme_tp_lp_cons[tr_valid],
        "mme_tp_lp_spread_tr": mme_tp_lp_spread[tr_valid],
        "mme_s5_cf_abs_tr": mme_s5_cf_abs[tr_valid],
        "api_local_tr": api_local_z[tr_valid],
        "global_X_tr": global_X_all[tr_valid],
        "driver_cond_tr": driver_cond[tr_valid],
        "ocean_cond_tr": ocean_cond[tr_valid],
        "spread_feats_tr": spread_feats[tr_valid],
        "token_groups_tr": {k: v[tr_valid] for k, v in token_groups.items()},
        # Test arrays (already filtered to te_valid)
        "dates_te": dates_all[te_valid],
        "months_te": months_all[te_valid],
        "years_te": years_all[te_valid],
        "is_warm_te": is_warm[te_valid],
        "y_te_mm": hr_mm_all[te_valid].astype(np.float32),
        "y_te_sq": y_sq_all[te_valid],
        "y_te_sq_anom": y_sq_anom_all[te_valid],
        "s5_tp_te_mm": s5_tp_mm_all[te_valid].astype(np.float32),
        "s5_bc_te_mm": s5_bc_mm_all[te_valid],
        "s5_qm_te_mm": s5_qm_mm_all,
        "s5_sq_te": s5_tp_sq_all[te_valid],
        "cf_sq_te": cf_tp_sq_all[te_valid],
        "mme_cons_sq_te": mme_tp_cons[te_valid],
        "mos_stack_te": mos_stack[te_valid],
        "local_stack_te": local_stack[te_valid],
        "mme_wide_cons_te": mme_wide_cons[te_valid],
        "mme_wide_spread_te": mme_wide_spread[te_valid],
        "mme_tp_lp_te": mme_tp_lp_cons[te_valid],
        "mme_tp_lp_spread_te": mme_tp_lp_spread[te_valid],
        "mme_s5_cf_abs_te": mme_s5_cf_abs[te_valid],
        "api_local_te": api_local_z[te_valid],
        "global_X_te": global_X_all[te_valid],
        "driver_cond_te": driver_cond[te_valid],
        "ocean_cond_te": ocean_cond[te_valid],
        "spread_feats_te": spread_feats[te_valid],
        "token_groups_te": {k: v[te_valid] for k, v in token_groups.items()},
    }
