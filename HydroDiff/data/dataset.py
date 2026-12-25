"""Leak-Free Multi-Lead HydroDiff Dataset & Fold Data Builder.

Provides:
- ``PrecipitationTransforms`` (re-exported from ``metrics.py``).
- ``get_4fold_splits(dates)`` matching Lead1_Forecast's 4-fold expanding OOS
  (F1 2014-2016, F2 2017-2019, F3 2020-2022, F4 blind 2023-01..2024-09).
- ``build_fold_data(lead_time, train_mask, test_mask, ...)`` producing strictly
  per-fold normalized, zero-leakage arrays in ``sqrt_std`` space with derived
  physics channels, causal multi-lead low-pass SEAS5 ``tp``, wide-domain EOF PCs,
  and strictly causal ERSST v5 ocean indices & EOF PCs.
- Backward-compatible ``PairedDownscalingDataset``, ``FullDomainSpatialTransform``,
  and ``create_spatiotemporal_splits``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from HydroDiff.data.metrics import PrecipitationTransforms, compute_area_weights
from HydroDiff.data.prepare_lr_data import (
    build_multilead_cache,
    get_hr_metadata_and_raw_mm,
    get_multilead_cache_path,
    load_raw_paired_arrays,
)

__all__ = [
    "PrecipitationTransforms",
    "FullDomainSpatialTransform",
    "PairedDownscalingDataset",
    "build_fold_data",
    "get_4fold_splits",
    "create_spatiotemporal_splits",
]


# ---------------------------------------------------------------------------
# 4-fold expanding OOS splitter (Lead1_Forecast parity)
# ---------------------------------------------------------------------------

def get_4fold_splits(dates: Union[pd.DatetimeIndex, np.ndarray, Sequence[str]]) -> List[Dict]:
    """Return 4 expanding OOS folds matching Lead1_Forecast exactly.

    - F1: 1994..2013 -> 2014..2016
    - F2: 1994..2016 -> 2017..2019
    - F3: 1994..2019 -> 2020..2022
    - F4 (blind): 1994..2022 -> 2023-01..2024-09
    """
    dt_idx = pd.to_datetime(dates)
    specs = [
        ("F1", "2013-12-31", "2014-01-01", "2016-12-31"),
        ("F2", "2016-12-31", "2017-01-01", "2019-12-31"),
        ("F3", "2019-12-31", "2020-01-01", "2022-12-31"),
        ("F4_blind", "2022-12-31", "2023-01-01", "2024-09-30"),
    ]
    folds = []
    for name, tr_end, te_start, te_end in specs:
        tr_mask = np.asarray(dt_idx <= pd.Timestamp(tr_end), dtype=bool)
        te_mask = np.asarray(
            (dt_idx >= pd.Timestamp(te_start)) & (dt_idx <= pd.Timestamp(te_end)),
            dtype=bool,
        )
        folds.append(
            {
                "name": name,
                "train_mask": tr_mask,
                "test_mask": te_mask,
                "n_train": int(tr_mask.sum()),
                "n_test": int(te_mask.sum()),
                "train_range": (str(dt_idx[tr_mask][0].date()), str(dt_idx[tr_mask][-1].date())),
                "test_range": (str(dt_idx[te_mask][0].date()), str(dt_idx[te_mask][-1].date())),
            }
        )
    return folds


# ---------------------------------------------------------------------------
# Strict train-only deseasonalization, Z-scoring, and EOF helpers
# ---------------------------------------------------------------------------

def _deseasonalize_and_zscore(
    arr: np.ndarray,
    months: np.ndarray,
    tr_mask: np.ndarray,
    sqrt_channels: Tuple[int, ...] = (0,),
    clip_z: float = 4.0,
) -> np.ndarray:
    """Deseasonalize (own train clim) & Z-score strictly on ``tr_mask``."""
    x = np.asarray(arr, dtype=np.float32).copy()
    for c in sqrt_channels:
        x[:, c] = np.sqrt(np.maximum(x[:, c], 0.0))

    c_dim = x.shape[1]
    x_tr = x[tr_mask]
    m_tr = months[tr_mask]

    global_clim = x_tr.mean(axis=0)
    anom = np.empty_like(x, dtype=np.float32)
    for m in range(1, 13):
        tr_m = m_tr == m
        clim_m = x_tr[tr_m].mean(axis=0) if np.any(tr_m) else global_clim
        idx = months == m
        if np.any(idx):
            anom[idx] = x[idx] - clim_m[None, ...]

    out = np.empty_like(anom, dtype=np.float32)
    for c in range(c_dim):
        std_c = float(np.std(anom[tr_mask, c]))
        std_c = std_c if std_c > 1e-8 else 1.0
        mean_c = float(np.mean(anom[tr_mask, c]))
        out[:, c] = np.clip((anom[:, c] - mean_c) / std_c, -clip_z, clip_z)
    return out


def _fit_transform_svd_pcs(
    field_all: np.ndarray,
    tr_mask: np.ndarray,
    n_pcs: int,
    valid_2d_mask: Optional[np.ndarray] = None,
    area_sqrt_weights: Optional[np.ndarray] = None,
    clip_z: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit SVD/EOF PCs strictly on ``tr_mask`` and standardize each PC on train."""
    t_len = field_all.shape[0]
    if valid_2d_mask is not None:
        flat = field_all[:, valid_2d_mask].astype(np.float64)
    else:
        flat = field_all.reshape(t_len, -1).astype(np.float64)

    flat = np.nan_to_num(flat, nan=0.0)
    mu = flat[tr_mask].mean(axis=0, keepdims=True)
    flat_c = flat - mu
    if area_sqrt_weights is not None:
        flat_c = flat_c * area_sqrt_weights[None, :]

    k = min(int(n_pcs), int(tr_mask.sum()) - 1, flat_c.shape[1])
    _, _, vt = np.linalg.svd(flat_c[tr_mask], full_matrices=False)
    pcs = flat_c @ vt[:k].T  # (T, k)

    pc_mu = pcs[tr_mask].mean(axis=0, keepdims=True)
    pc_sd = np.maximum(pcs[tr_mask].std(axis=0, keepdims=True), 1e-8)
    pcs_z = np.clip((pcs - pc_mu) / pc_sd, -clip_z, clip_z).astype(np.float32)
    return pcs_z[tr_mask], pcs_z


def _compute_causal_lp_tp(
    adj_tp_local: np.ndarray,
    adj_months: np.ndarray,
    adj_lead_ids: np.ndarray,
    land_mask: np.ndarray,
    months: np.ndarray,
    tr_mask: np.ndarray,
    lead_time: int,
    clip_z: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute causal low-pass filtered SEAS5 tp in sqrt_std space using same-init leads."""
    # adj_tp_local: (T, 3, H, W), land_mask: (H, W)
    # Weights matching Lead1_Forecast: 0.20*L_{k-1} + 0.55*L_k + 0.25*L_{k+1}
    # For boundary leads (k=0 -> [0,0,1], k=5 -> [4,5,5]), duplicate merges cleanly.
    if lead_time == 0:
        weights = np.array([0.0, 0.70, 0.30], dtype=np.float32)
    elif lead_time == 5:
        weights = np.array([0.30, 0.70, 0.0], dtype=np.float32)
    else:
        weights = np.array([0.20, 0.55, 0.25], dtype=np.float32)

    t_len = adj_tp_local.shape[0]
    n_valid = int(land_mask.sum())
    sq_std_slots = np.zeros((t_len, 3, n_valid), dtype=np.float32)

    for s in range(3):
        if weights[s] == 0.0:
            continue
        tp_v = np.maximum(adj_tp_local[:, s][:, land_mask].astype(np.float64), 0.0)
        m_s = adj_months[:, s].astype(np.int32)
        sq = np.sqrt(tp_v)
        sq_tr = sq[tr_mask]
        m_tr = m_s[tr_mask]

        clim = np.zeros((12, n_valid), dtype=np.float64)
        std = np.ones((12, n_valid), dtype=np.float64)
        g_mean = sq_tr.mean(axis=0)
        g_std = np.maximum(sq_tr.std(axis=0), 0.25)
        for m in range(1, 13):
            idx_tr = m_tr == m
            if np.any(idx_tr):
                clim[m - 1] = sq_tr[idx_tr].mean(axis=0)
                std[m - 1] = np.maximum(sq_tr[idx_tr].std(axis=0), 0.25)
            else:
                clim[m - 1] = g_mean
                std[m - 1] = g_std
        sq_std = (sq - clim[m_s - 1]) / std[m_s - 1]
        sq_std_slots[:, s] = np.clip(sq_std, -clip_z, clip_z).astype(np.float32)

    lp = (
        weights[0] * sq_std_slots[:, 0]
        + weights[1] * sq_std_slots[:, 1]
        + weights[2] * sq_std_slots[:, 2]
    ).astype(np.float32)
    return lp, weights


def build_fold_data(
    lead_time: int,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    cache_path: Optional[Union[str, Path]] = None,
    auto_build: bool = True,
    clip_z: float = 4.0,
    n_wide_eof: int = 6,
    n_sst_eof: int = 8,
) -> Dict:
    """Build strictly leak-free per-fold train/test tensors for a given SEAS5 lead time.

    Every climatology, std, Z-score scaler, EOF basis, and quantile knot is fitted
    EXCLUSIVELY on ``train_mask``. Zero future or test-split statistics are touched.
    """
    lead_k = int(lead_time)
    c_path = Path(cache_path) if cache_path is not None else get_multilead_cache_path(lead_k)
    if not c_path.exists():
        if not auto_build:
            raise FileNotFoundError(f"Cache not found: {c_path}")
        c_path = build_multilead_cache(lead_k, output_path=c_path)

    with np.load(c_path) as d:
        lr_local_raw = np.asarray(d["lr_local"], dtype=np.float32)       # (T, 14, 120, 140)
        lr_wide_raw = np.asarray(d["lr_wide"], dtype=np.float32)         # (T, 11, 22, 37)
        adj_tp_local = np.asarray(d["adj_tp_local"], dtype=np.float32)   # (T, 3, 120, 140)
        adj_months = np.asarray(d["adj_months"], dtype=np.int32)         # (T, 3)
        adj_lead_ids = np.asarray(d["adj_lead_ids"], dtype=np.int32)     # (3,)
        hr_mm_grid = np.asarray(d["hr_mm"], dtype=np.float32)            # (T, 120, 140)
        land_mask = np.asarray(d["valid_mask"], dtype=bool)              # (120, 140)
        ersst_idx_lags = np.asarray(d["ersst_idx_lags"], dtype=np.float32)       # (T, 4, 12)
        ersst_field_lag1 = np.asarray(d["ersst_field_lag1"], dtype=np.float32)   # (T, Hs, Ws)
        ersst_ocean_mask = np.asarray(d["ersst_ocean_mask"], dtype=bool)
        ersst_lats = np.asarray(d["ersst_lats"], dtype=np.float32)
        dates_all = pd.to_datetime(d["dates"])
        months_all = np.asarray(d["months"], dtype=np.int32)
        lats = np.asarray(d["latitudes"], dtype=np.float32)
        lons = np.asarray(d["longitudes"], dtype=np.float32)
        wide_lats = np.asarray(d["wide_lats"], dtype=np.float32)
        local_var_names = [str(v) for v in d["local_var_names"]]
        wide_var_names = [str(v) for v in d["wide_var_names"]]
        ersst_idx_names = [str(v) for v in d["ersst_index_names"]]

    tr_mask = np.asarray(train_mask, dtype=bool)
    te_mask = np.asarray(test_mask, dtype=bool)
    if tr_mask.shape[0] != len(dates_all) or te_mask.shape[0] != len(dates_all):
        raise ValueError(
            f"Mask length mismatch for Lead-{lead_k}: cache has {len(dates_all)}, "
            f"got tr={tr_mask.shape[0]}, te={te_mask.shape[0]}"
        )
    if np.any(tr_mask & te_mask):
        raise ValueError("train_mask and test_mask overlap!")

    area_weights = compute_area_weights(lats, land_mask)
    years_all = np.asarray(dates_all.year, dtype=np.int32)

    # 1. Target & SEAS5 precipitation transforms strictly on tr_mask
    obs_mm_v = np.maximum(hr_mm_grid[:, land_mask].astype(np.float64), 0.0)
    seas5_tp_mm_v = np.maximum(lr_local_raw[:, 0][:, land_mask].astype(np.float64), 0.0)

    obs_tf = PrecipitationTransforms(obs_mm_v, months_all, land_mask, tr_mask)
    seas5_tf = PrecipitationTransforms(seas5_tp_mm_v, months_all, land_mask, tr_mask)

    y_all_sq = obs_tf.to_sqrt_std(obs_mm_v, months_all).astype(np.float32)
    seas5_all_sq = seas5_tf.to_sqrt_std(seas5_tp_mm_v, months_all).astype(np.float32)

    # Fair bias-corrected SEAS5 in physical mm (obs train clim + SEAS5 abs anom)
    seas5_abs_anom = seas5_tf.to_abs_anom(seas5_tp_mm_v, months_all)
    seas5_bc_all_mm = np.maximum(obs_tf.clim_mm[months_all - 1] + seas5_abs_anom, 0.0).astype(
        np.float32
    )

    # 2. Local fields (deseasonalized using SEAS5 own train clim, sqrt for tp, Z-scored on train)
    lr_local_z = _deseasonalize_and_zscore(
        lr_local_raw, months_all, tr_mask, sqrt_channels=(0,), clip_z=clip_z
    )

    # 3. Causal multi-lead low-pass SEAS5 tp in sqrt_std space
    lp_all_sq, lp_weights = _compute_causal_lp_tp(
        adj_tp_local=adj_tp_local,
        adj_months=adj_months,
        adj_lead_ids=adj_lead_ids,
        land_mask=land_mask,
        months=months_all,
        tr_mask=tr_mask,
        lead_time=lead_k,
        clip_z=clip_z,
    )

    # 4. Wide Indo-Pacific-Eurasian fields (deseasonalized, sqrt for tp, Z-scored on train)
    lr_wide_z = _deseasonalize_and_zscore(
        lr_wide_raw, months_all, tr_mask, sqrt_channels=(0,), clip_z=clip_z
    )
    wide_cos_w = np.sqrt(np.maximum(np.cos(np.deg2rad(wide_lats)), 0.1))
    wide_w2d = np.repeat(wide_cos_w[:, None], lr_wide_z.shape[3], axis=1).ravel()
    wide_eof_vars = ("tp", "h500", "slp", "u850", "v850")
    wide_eof_list = []
    for vname in wide_eof_vars:
        if vname in wide_var_names:
            c_idx = wide_var_names.index(vname)
            _, pcs_all = _fit_transform_svd_pcs(
                lr_wide_z[:, c_idx],
                tr_mask=tr_mask,
                n_pcs=n_wide_eof,
                area_sqrt_weights=wide_w2d,
                clip_z=clip_z,
            )
            wide_eof_list.append(pcs_all)
    wide_eof_all = np.concatenate(wide_eof_list, axis=1).astype(np.float32)

    # 5. Strictly causal ERSST v5 regional indices + tendency (lag1 - lag3)
    # ersst_idx_lags: (T, 4, 12) for lags [init-1, init-2, init-3, init-4]
    idx_flat = ersst_idx_lags.reshape(len(dates_all), -1)  # (T, 48)
    idx_tend = ersst_idx_lags[:, 0, :] - ersst_idx_lags[:, 2, :]  # (T, 12)
    ersst_raw_feat = np.concatenate([idx_flat, idx_tend], axis=1).astype(np.float32)
    # Deseasonalize indices on train & Z-score
    idx_anom = np.empty_like(ersst_raw_feat)
    for m in range(1, 13):
        tr_m = tr_mask & (months_all == m)
        clim_m = ersst_raw_feat[tr_m].mean(axis=0) if np.any(tr_m) else ersst_raw_feat[tr_mask].mean(axis=0)
        sel = months_all == m
        if np.any(sel):
            idx_anom[sel] = ersst_raw_feat[sel] - clim_m[None, :]
    idx_mu = idx_anom[tr_mask].mean(axis=0, keepdims=True)
    idx_sd = np.maximum(idx_anom[tr_mask].std(axis=0, keepdims=True), 1e-6)
    ersst_idx_z = np.clip((idx_anom - idx_mu) / idx_sd, -clip_z, clip_z).astype(np.float32)

    # 6. Strictly causal Indo-Pacific SSTA EOF PCs (lag1 = init-1) fitted strictly on train
    sst_cos_w = np.sqrt(np.maximum(np.cos(np.deg2rad(ersst_lats)), 0.1))
    sst_w2d = np.repeat(sst_cos_w[:, None], ersst_field_lag1.shape[2], axis=1)
    sst_w_ocean = sst_w2d[ersst_ocean_mask]
    _, ersst_eof_all = _fit_transform_svd_pcs(
        ersst_field_lag1,
        tr_mask=tr_mask,
        n_pcs=n_sst_eof,
        valid_2d_mask=ersst_ocean_mask,
        area_sqrt_weights=sst_w_ocean,
        clip_z=clip_z,
    )
    ersst_lags_all = np.concatenate([ersst_idx_z, ersst_eof_all], axis=1).astype(np.float32)

    # 7. Seasonal sin/cos encoding
    angles = 2.0 * np.pi * (months_all.astype(np.float32) - 1.0) / 12.0
    month_sincos = np.stack([np.sin(angles), np.cos(angles)], axis=1).astype(np.float32)

    return {
        "lead_time": lead_k,
        "y_tr_sq": y_all_sq[tr_mask],
        "y_te_sq": y_all_sq[te_mask],
        "y_tr_mm": obs_mm_v[tr_mask].astype(np.float32),
        "y_te_mm": obs_mm_v[te_mask].astype(np.float32),
        "tr_mask": tr_mask,
        "te_mask": te_mask,
        "land_mask": land_mask,
        "area_weights": area_weights.astype(np.float64),
        "lats": lats,
        "lons": lons,
        "dates_all": dates_all,
        "dates_tr": dates_all[tr_mask],
        "dates_te": dates_all[te_mask],
        "months_tr": months_all[tr_mask],
        "months_te": months_all[te_mask],
        "years_tr": years_all[tr_mask],
        "years_te": years_all[te_mask],
        "transforms": obs_tf,
        "seas5_transforms": seas5_tf,
        "lr_local_tr": lr_local_z[tr_mask],
        "lr_local_te": lr_local_z[te_mask],
        "lr_wide_tr": lr_wide_z[tr_mask],
        "lr_wide_te": lr_wide_z[te_mask],
        "wide_eof_tr": wide_eof_all[tr_mask],
        "wide_eof_te": wide_eof_all[te_mask],
        "seas5_tp_tr_mm": seas5_tp_mm_v[tr_mask].astype(np.float32),
        "seas5_tp_te_mm": seas5_tp_mm_v[te_mask].astype(np.float32),
        "seas5_bc_te_mm": seas5_bc_all_mm[te_mask],
        "seas5_sq_tr": seas5_all_sq[tr_mask],
        "seas5_sq_te": seas5_all_sq[te_mask],
        "seas5_tp_lp_tr": lp_all_sq[tr_mask],
        "seas5_tp_lp_te": lp_all_sq[te_mask],
        "lp_weights": lp_weights,
        "ersst_idx_tr": ersst_idx_z[tr_mask],
        "ersst_idx_te": ersst_idx_z[te_mask],
        "ersst_eof_tr": ersst_eof_all[tr_mask],
        "ersst_eof_te": ersst_eof_all[te_mask],
        "ersst_lags_tr": ersst_lags_all[tr_mask],
        "ersst_lags_te": ersst_lags_all[te_mask],
        "month_sincos_tr": month_sincos[tr_mask],
        "month_sincos_te": month_sincos[te_mask],
        "local_var_names": local_var_names,
        "wide_var_names": wide_var_names,
        "ersst_idx_names": ersst_idx_names,
        "cache_path": str(c_path),
    }


# ---------------------------------------------------------------------------
# Backward-compatible spatial transform & PyTorch dataset
# ---------------------------------------------------------------------------

class FullDomainSpatialTransform:
    """Symmetric padding and unpadding transform for meteorological grids."""

    def __init__(
        self,
        orig_shape: Tuple[int, int] = (120, 140),
        target_shape: Tuple[int, int] = (128, 144),
    ):
        self.orig_h, self.orig_w = orig_shape
        self.target_h, self.target_w = target_shape
        diff_h = self.target_h - self.orig_h
        diff_w = self.target_w - self.orig_w
        if diff_h < 0 or diff_w < 0:
            raise ValueError(f"Target shape {target_shape} must be >= original shape {orig_shape}")
        self.pad_top = diff_h // 2
        self.pad_bottom = diff_h - self.pad_top
        self.pad_left = diff_w // 2
        self.pad_right = diff_w - self.pad_left

    def pad_array(self, arr: np.ndarray, fill_value: float = 0.0) -> np.ndarray:
        pad_width = [(0, 0)] * (arr.ndim - 2) + [
            (self.pad_top, self.pad_bottom),
            (self.pad_left, self.pad_right),
        ]
        return np.pad(arr, pad_width, mode="constant", constant_values=fill_value)

    def unpad_array(self, arr: np.ndarray) -> np.ndarray:
        return arr[..., self.pad_top : self.pad_top + self.orig_h, self.pad_left : self.pad_left + self.orig_w]

    def pad_tensor(self, tensor: torch.Tensor, fill_value: float = 0.0) -> torch.Tensor:
        return F.pad(
            tensor,
            (self.pad_left, self.pad_right, self.pad_top, self.pad_bottom),
            mode="constant",
            value=fill_value,
        )

    def unpad_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor[..., self.pad_top : self.pad_top + self.orig_h, self.pad_left : self.pad_left + self.orig_w]


def compute_normalizer_stats(hr_data: np.ndarray) -> Tuple[float, float]:
    """Compute mean and std strictly over valid finite pixels."""
    valid_values = hr_data[np.isfinite(hr_data)]
    if valid_values.size == 0:
        return 0.0, 1.0
    mean = float(np.mean(valid_values))
    std = float(np.std(valid_values))
    return mean, (std if std >= 1e-6 else 1.0)


def fit_train_lr_preprocessor(
    lr_raw_train: np.ndarray,
    months_train: np.ndarray,
    clim_floor_mm: float = 0.1,
) -> dict:
    """Fit monthly climatology and Z-score statistics strictly on training split."""
    n_channels, h, w = lr_raw_train.shape[1:]
    monthly_clim = np.zeros((12, n_channels, h, w), dtype=np.float32)
    global_clim = lr_raw_train.mean(axis=0).astype(np.float32)
    for m in range(1, 13):
        idx = np.where(months_train == m)[0]
        monthly_clim[m - 1] = lr_raw_train[idx].mean(axis=0) if len(idx) > 0 else global_clim

    lr_anom_train = apply_lr_climatology(lr_raw_train, months_train, monthly_clim, clim_floor_mm)
    lr_mean = np.zeros(n_channels, dtype=np.float32)
    lr_std = np.ones(n_channels, dtype=np.float32)
    for c in range(n_channels):
        lr_mean[c] = float(np.mean(lr_anom_train[:, c]))
        std_c = float(np.std(lr_anom_train[:, c]))
        lr_std[c] = std_c if std_c >= 1e-6 else 1.0
    return {
        "monthly_clim": monthly_clim,
        "lr_mean": lr_mean,
        "lr_std": lr_std,
        "clim_floor_mm": float(clim_floor_mm),
    }


def apply_lr_climatology(
    lr_raw: np.ndarray,
    months: np.ndarray,
    monthly_clim: np.ndarray,
    clim_floor_mm: float = 0.1,
) -> np.ndarray:
    lr_anom = np.zeros_like(lr_raw, dtype=np.float32)
    for m in range(1, 13):
        idx = np.where(months == m)[0]
        if len(idx) == 0:
            continue
        clim_m = monthly_clim[m - 1]
        denom0 = np.maximum(clim_m[0], clim_floor_mm)
        lr_anom[idx, 0] = (lr_raw[idx, 0] - clim_m[0]) / denom0
        lr_anom[idx, 1:] = lr_raw[idx, 1:] - clim_m[1:]
    return lr_anom


def transform_lr_with_stats(
    lr_raw: np.ndarray,
    months: np.ndarray,
    lr_stats: dict,
) -> Tuple[np.ndarray, np.ndarray]:
    lr_anom = apply_lr_climatology(
        lr_raw=lr_raw,
        months=months,
        monthly_clim=lr_stats["monthly_clim"],
        clim_floor_mm=lr_stats["clim_floor_mm"],
    )
    mean = lr_stats["lr_mean"][None, :, None, None]
    std = lr_stats["lr_std"][None, :, None, None]
    return ((lr_anom - mean) / std).astype(np.float32), lr_anom[:, 0].astype(np.float32)


def fit_train_linear_prior(
    lr_tp_anom_train: np.ndarray,
    hr_train: np.ndarray,
) -> Tuple[float, float]:
    valid = np.isfinite(hr_train) & np.isfinite(lr_tp_anom_train)
    x = lr_tp_anom_train[valid].astype(np.float64)
    y = hr_train[valid].astype(np.float64)
    if x.size == 0 or np.var(x) < 1e-12:
        return 1.0, 0.0
    slope = float(np.cov(x, y, ddof=0)[0, 1] / np.var(x))
    intercept = float(np.mean(y) - slope * np.mean(x))
    return slope, intercept


class PairedDownscalingDataset(Dataset):
    """Paired PyTorch dataset for conditional diffusion downscaling."""

    def __init__(
        self,
        hr_data: np.ndarray | torch.Tensor,
        lr_data: np.ndarray | torch.Tensor,
        mean: Optional[float] = None,
        std: Optional[float] = None,
        prior_data: Optional[np.ndarray | torch.Tensor] = None,
        raw_lr_tp_anom: Optional[np.ndarray] = None,
        spatial_crop: Optional[Tuple[int, int, int, int]] = None,
        spatial_transform: Optional[FullDomainSpatialTransform] = None,
        return_prior: bool = False,
    ):
        super().__init__()
        if isinstance(hr_data, torch.Tensor):
            hr_data = hr_data.cpu().numpy()
        if isinstance(lr_data, torch.Tensor):
            lr_data = lr_data.cpu().numpy()
        if isinstance(prior_data, torch.Tensor):
            prior_data = prior_data.cpu().numpy()

        hr_data = np.asarray(hr_data, dtype=np.float32)
        lr_data = np.asarray(lr_data, dtype=np.float32)
        if hr_data.ndim == 3:
            hr_data = np.expand_dims(hr_data, axis=1)

        if prior_data is None:
            prior_arr = np.zeros_like(hr_data, dtype=np.float32)
        else:
            prior_arr = np.asarray(prior_data, dtype=np.float32)
            if prior_arr.ndim == 3:
                prior_arr = np.expand_dims(prior_arr, axis=1)

        if spatial_crop is not None:
            y1, y2, x1, x2 = spatial_crop
            hr_data = hr_data[:, :, y1:y2, x1:x2]
            lr_data = lr_data[:, :, y1:y2, x1:x2]
            prior_arr = prior_arr[:, :, y1:y2, x1:x2]
            if raw_lr_tp_anom is not None:
                raw_lr_tp_anom = raw_lr_tp_anom[:, y1:y2, x1:x2]

        self.mask = np.isfinite(hr_data)
        self.hr_raw_unpadded = hr_data.copy()
        self.prior_unpadded = np.nan_to_num(prior_arr, nan=0.0).astype(np.float32)
        self.raw_lr_tp_anom = (
            np.asarray(raw_lr_tp_anom, dtype=np.float32) if raw_lr_tp_anom is not None else None
        )
        self.return_prior = return_prior

        target_phys = np.where(self.mask, hr_data - self.prior_unpadded, np.nan).astype(np.float32)
        if mean is None or std is None:
            self.mean, self.std = compute_normalizer_stats(target_phys)
        else:
            self.mean, self.std = float(mean), float(std)

        target_norm = np.where(self.mask, (target_phys - self.mean) / self.std, 0.0).astype(np.float32)
        lr_clean = np.nan_to_num(lr_data, nan=0.0).astype(np.float32)
        mask_clean = self.mask.astype(np.float32)
        prior_padded = self.prior_unpadded.copy()

        self.spatial_transform = spatial_transform
        if self.spatial_transform is not None:
            target_norm = self.spatial_transform.pad_array(target_norm, fill_value=0.0)
            lr_clean = self.spatial_transform.pad_array(lr_clean, fill_value=0.0)
            mask_clean = self.spatial_transform.pad_array(mask_clean, fill_value=0.0)
            prior_padded = self.spatial_transform.pad_array(prior_padded, fill_value=0.0)

        self.hr_tensor = torch.from_numpy(target_norm)
        self.lr_tensor = torch.from_numpy(lr_clean)
        self.mask_tensor = torch.from_numpy(mask_clean)
        self.prior_tensor = torch.from_numpy(prior_padded)

    def __len__(self) -> int:
        return self.hr_tensor.shape[0]

    def __getitem__(self, idx: int):
        if self.return_prior:
            return (
                self.hr_tensor[idx],
                self.lr_tensor[idx],
                self.mask_tensor[idx],
                self.prior_tensor[idx],
            )
        return self.hr_tensor[idx], self.lr_tensor[idx], self.mask_tensor[idx]

    def denormalize(
        self,
        target_norm: torch.Tensor | np.ndarray,
        prior: Optional[torch.Tensor | np.ndarray] = None,
    ) -> np.ndarray:
        arr = target_norm.detach().cpu().numpy() if isinstance(target_norm, torch.Tensor) else target_norm.copy()
        if self.spatial_transform is not None:
            arr = self.spatial_transform.unpad_array(arr)
        phys = arr * self.std + self.mean
        if prior is not None:
            p_arr = prior.detach().cpu().numpy() if isinstance(prior, torch.Tensor) else prior.copy()
            if self.spatial_transform is not None and p_arr.shape[-2:] != phys.shape[-2:]:
                p_arr = self.spatial_transform.unpad_array(p_arr)
            phys = phys + p_arr
        return phys

    def get_stats(self) -> dict:
        return {
            "mean": self.mean,
            "std": self.std,
            "num_samples": len(self),
            "hr_shape": list(self.hr_tensor.shape),
            "lr_shape": list(self.lr_tensor.shape),
            "valid_ratio": float(self.mask_tensor.mean().item()),
            "padded": self.spatial_transform is not None,
        }


def create_spatiotemporal_splits(
    hr_npz_path: Optional[Union[str, Path]] = None,
    lr_cache_path: Optional[Union[str, Path]] = None,
    split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    pad_to: Optional[Tuple[int, int]] = (128, 144),
    spatial_crop: Optional[Tuple[int, int, int, int]] = None,
    clim_floor_mm: float = 0.1,
    residual_mode: bool = True,
    return_prior: bool = True,
    target_mode: str = "sqrt_std",
) -> Dict[str, Union[PairedDownscalingDataset, dict, FullDomainSpatialTransform]]:
    """Backward-compatible leakage-free Train/Val/Test split builder (defaults to safe sqrt_std)."""
    bundle = load_raw_paired_arrays(
        hr_npz_path=Path(hr_npz_path) if hr_npz_path is not None else None,
        lr_cache_path=Path(lr_cache_path) if lr_cache_path is not None else None,
    )
    lr_raw_all = bundle["lr_raw"]
    dates_all = bundle["dates"]
    months_all = bundle["months"]
    n_total = len(lr_raw_all)

    train_ratio, val_ratio, _ = split_ratios
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val

    train_slice = slice(0, n_train)
    val_slice = slice(n_train, n_train + n_val)
    test_slice = slice(n_train + n_val, n_total)
    tr_mask = np.zeros(n_total, dtype=bool)
    tr_mask[train_slice] = True

    if target_mode == "sqrt_std":
        meta = get_hr_metadata_and_raw_mm(
            hr_npz_path=Path(hr_npz_path) if hr_npz_path is not None else None
        )
        date_to_idx = {d: i for i, d in enumerate(meta["dates"])}
        sel_idx = [date_to_idx[d] for d in dates_all]
        hr_mm = meta["hr_mm"][sel_idx]
        valid_mask = meta["valid_mask"]
        obs_tf = PrecipitationTransforms(hr_mm, months_all, valid_mask, tr_mask)
        y_v = obs_tf.to_sqrt_std(hr_mm[:, valid_mask], months_all).astype(np.float32)
        hr_all = np.full_like(hr_mm, np.nan, dtype=np.float32)
        hr_all[:, valid_mask] = y_v
    else:
        hr_all = bundle["hr"]
        obs_tf = None

    lr_stats = fit_train_lr_preprocessor(
        lr_raw_train=lr_raw_all[train_slice],
        months_train=months_all[train_slice],
        clim_floor_mm=clim_floor_mm,
    )
    lr_norm_all, lr_tp_anom_all = transform_lr_with_stats(lr_raw_all, months_all, lr_stats)

    if residual_mode:
        prior_slope, prior_intercept = fit_train_linear_prior(
            lr_tp_anom_train=lr_tp_anom_all[train_slice],
            hr_train=hr_all[train_slice],
        )
        prior_all = (prior_slope * lr_tp_anom_all + prior_intercept).astype(np.float32)
    else:
        prior_slope, prior_intercept = 0.0, 0.0
        prior_all = np.zeros_like(hr_all, dtype=np.float32)

    train_hr_subset = hr_all[train_slice]
    train_prior_subset = prior_all[train_slice]
    if spatial_crop is not None:
        y1, y2, x1, x2 = spatial_crop
        train_hr_subset = train_hr_subset[:, y1:y2, x1:x2]
        train_prior_subset = train_prior_subset[:, y1:y2, x1:x2]

    train_target_subset = np.where(
        np.isfinite(train_hr_subset), train_hr_subset - train_prior_subset, np.nan
    )
    train_mean, train_std = compute_normalizer_stats(train_target_subset)
    hr_train_mean, hr_train_std = compute_normalizer_stats(train_hr_subset)

    orig_shape = (
        (hr_all.shape[1], hr_all.shape[2])
        if spatial_crop is None
        else (spatial_crop[1] - spatial_crop[0], spatial_crop[3] - spatial_crop[2])
    )
    transform = (
        FullDomainSpatialTransform(orig_shape=orig_shape, target_shape=pad_to)
        if pad_to is not None
        else None
    )

    train_ds = PairedDownscalingDataset(
        hr_all[train_slice], lr_norm_all[train_slice], train_mean, train_std,
        prior_all[train_slice], lr_tp_anom_all[train_slice], spatial_crop, transform, return_prior,
    )
    val_ds = PairedDownscalingDataset(
        hr_all[val_slice], lr_norm_all[val_slice], train_mean, train_std,
        prior_all[val_slice], lr_tp_anom_all[val_slice], spatial_crop, transform, return_prior,
    )
    test_ds = PairedDownscalingDataset(
        hr_all[test_slice], lr_norm_all[test_slice], train_mean, train_std,
        prior_all[test_slice], lr_tp_anom_all[test_slice], spatial_crop, transform, return_prior,
    )

    stats = {
        "train_mean": train_mean,
        "train_std": train_std,
        "hr_train_mean": hr_train_mean,
        "hr_train_std": hr_train_std,
        "target_mode": target_mode,
        "residual_mode": bool(residual_mode),
        "prior_ols_slope": prior_slope,
        "prior_ols_intercept": prior_intercept,
        "lr_clim_floor_mm": clim_floor_mm,
        "lr_normalization": "train_only_monthly_anomaly_zscore",
        "lead_time": 0,
        "lr_cache_path": bundle["lr_cache_path"],
        "n_total": n_total,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "train_date_range": [dates_all[0].strftime("%Y-%m"), dates_all[n_train - 1].strftime("%Y-%m")],
        "val_date_range": [dates_all[n_train].strftime("%Y-%m"), dates_all[n_train + n_val - 1].strftime("%Y-%m")],
        "test_date_range": [dates_all[n_train + n_val].strftime("%Y-%m"), dates_all[-1].strftime("%Y-%m")],
    }
    return {
        "train": train_ds,
        "val": val_ds,
        "test": test_ds,
        "stats": stats,
        "transform": transform,
        "lr_stats": lr_stats,
        "transforms": obs_tf,
    }
