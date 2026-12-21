"""Paired Meteorological Downscaling Dataset, Spatial Transforms, and Leakage-Free Temporal Partitioning."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from HydroDiff.data.prepare_lr_data import load_raw_paired_arrays


class FullDomainSpatialTransform:
    """
    Symmetric padding and unpadding transform for meteorological grids.

    Adapts non-power-of-two domain (e.g., 120 x 140) to divisibility-friendly
    dimensions (e.g., 128 x 144) for deep multi-stage UNet architectures.
    """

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
        """Pad a 2D, 3D, or 4D numpy array along last two dimensions (H, W)."""
        ndim = arr.ndim
        pad_width = [(0, 0)] * (ndim - 2) + [
            (self.pad_top, self.pad_bottom),
            (self.pad_left, self.pad_right),
        ]
        return np.pad(arr, pad_width, mode="constant", constant_values=fill_value)

    def unpad_array(self, arr: np.ndarray) -> np.ndarray:
        """Crop padded numpy array back to original (orig_h, orig_w)."""
        h_end = self.pad_top + self.orig_h
        w_end = self.pad_left + self.orig_w
        return arr[..., self.pad_top : h_end, self.pad_left : w_end]

    def pad_tensor(self, tensor: torch.Tensor, fill_value: float = 0.0) -> torch.Tensor:
        """Pad a PyTorch tensor along last two dimensions (F.pad takes left, right, top, bottom)."""
        return F.pad(
            tensor,
            (self.pad_left, self.pad_right, self.pad_top, self.pad_bottom),
            mode="constant",
            value=fill_value,
        )

    def unpad_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """Crop padded PyTorch tensor back to original (orig_h, orig_w)."""
        h_end = self.pad_top + self.orig_h
        w_end = self.pad_left + self.orig_w
        return tensor[..., self.pad_top : h_end, self.pad_left : w_end]


def compute_normalizer_stats(hr_data: np.ndarray) -> Tuple[float, float]:
    """Compute mean and std strictly over valid finite pixels."""
    valid_mask = np.isfinite(hr_data)
    valid_values = hr_data[valid_mask]
    if valid_values.size == 0:
        return 0.0, 1.0

    mean = float(np.mean(valid_values))
    std = float(np.std(valid_values))
    if std < 1e-6:
        std = 1.0
    return mean, std


def fit_train_lr_preprocessor(
    lr_raw_train: np.ndarray,
    months_train: np.ndarray,
    clim_floor_mm: float = 0.1,
) -> dict:
    """Fit monthly climatology and Z-score statistics STRICTLY on the training split."""
    n_channels = lr_raw_train.shape[1]
    _, h, w = lr_raw_train.shape[1], lr_raw_train.shape[2], lr_raw_train.shape[3]

    monthly_clim = np.zeros((12, n_channels, h, w), dtype=np.float32)
    global_clim = lr_raw_train.mean(axis=0).astype(np.float32)

    for m in range(1, 13):
        idx = np.where(months_train == m)[0]
        if len(idx) > 0:
            monthly_clim[m - 1] = lr_raw_train[idx].mean(axis=0)
        else:
            monthly_clim[m - 1] = global_clim

    # Transform training split into anomalies to compute channel mean & std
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
    """Convert raw LR fields into anomalies using pre-fitted training climatology."""
    lr_anom = np.zeros_like(lr_raw, dtype=np.float32)
    for m in range(1, 13):
        idx = np.where(months == m)[0]
        if len(idx) == 0:
            continue
        clim_m = monthly_clim[m - 1]  # [10, H, W]
        # Channel 0: precipitation anomaly fraction with floor matching HR observation pipeline
        denom0 = np.maximum(clim_m[0], clim_floor_mm)
        lr_anom[idx, 0] = (lr_raw[idx, 0] - clim_m[0]) / denom0
        # Channels 1..9: standard circulation/thermodynamic anomaly
        lr_anom[idx, 1:] = lr_raw[idx, 1:] - clim_m[1:]
    return lr_anom


def transform_lr_with_stats(
    lr_raw: np.ndarray,
    months: np.ndarray,
    lr_stats: dict,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply training-fitted climatology and Z-score normalization to LR fields."""
    lr_anom = apply_lr_climatology(
        lr_raw=lr_raw,
        months=months,
        monthly_clim=lr_stats["monthly_clim"],
        clim_floor_mm=lr_stats["clim_floor_mm"],
    )
    mean = lr_stats["lr_mean"][None, :, None, None]
    std = lr_stats["lr_std"][None, :, None, None]
    lr_norm = ((lr_anom - mean) / std).astype(np.float32)
    return lr_norm, lr_anom[:, 0].astype(np.float32)


def fit_train_linear_prior(
    lr_tp_anom_train: np.ndarray,
    hr_train: np.ndarray,
) -> Tuple[float, float]:
    """Fit simple 2-parameter OLS scaling ``hr ~ slope * lr_tp_anom + intercept`` on Train."""
    valid = np.isfinite(hr_train) & np.isfinite(lr_tp_anom_train)
    x = lr_tp_anom_train[valid].astype(np.float64)
    y = hr_train[valid].astype(np.float64)
    if x.size == 0 or np.var(x) < 1e-12:
        return 1.0, 0.0
    slope = float(np.cov(x, y, ddof=0)[0, 1] / np.var(x))
    intercept = float(np.mean(y) - slope * np.mean(x))
    return slope, intercept


class PairedDownscalingDataset(Dataset):
    """
    Paired dataset for conditional diffusion downscaling:
    - Target: High-resolution precipitation anomaly (or residual over coarse prior)
    - Condition: Multi-channel low-resolution driving variables (C_cond channels)
    - Mask: Valid observation mask (1 for valid station/land grid, 0 for missing/ocean/padding)
    - Prior: Optional coarse deterministic baseline field (0.0 in direct mode)
    """

    def __init__(
        self,
        hr_data: np.ndarray | torch.Tensor,
        lr_data: np.ndarray | torch.Tensor,
        mean: Optional[float] = None,
        std: Optional[float] = None,
        prior_data: Optional[np.ndarray | torch.Tensor] = None,
        raw_lr_tp_anom: Optional[np.ndarray] = None,
        spatial_crop: Optional[Tuple[int, int, int, int]] = None,  # (y1, y2, x1, x2)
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
            hr_data = np.expand_dims(hr_data, axis=1)  # [N, 1, H, W]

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

        self.mask = np.isfinite(hr_data)  # [N, 1, H, W]
        self.hr_raw_unpadded = hr_data.copy()
        self.prior_unpadded = np.nan_to_num(prior_arr, nan=0.0).astype(np.float32)
        self.raw_lr_tp_anom = (
            np.asarray(raw_lr_tp_anom, dtype=np.float32)
            if raw_lr_tp_anom is not None
            else None
        )
        self.return_prior = return_prior

        # Target in physical space is (hr - prior)
        target_phys = np.where(self.mask, hr_data - self.prior_unpadded, np.nan).astype(np.float32)

        if mean is None or std is None:
            self.mean, self.std = compute_normalizer_stats(target_phys)
        else:
            self.mean, self.std = float(mean), float(std)

        target_normalized = np.where(
            self.mask, (target_phys - self.mean) / self.std, 0.0
        ).astype(np.float32)

        lr_clean = np.nan_to_num(lr_data, nan=0.0).astype(np.float32)
        mask_clean = self.mask.astype(np.float32)
        prior_padded = self.prior_unpadded.copy()

        self.spatial_transform = spatial_transform
        if self.spatial_transform is not None:
            target_normalized = self.spatial_transform.pad_array(target_normalized, fill_value=0.0)
            lr_clean = self.spatial_transform.pad_array(lr_clean, fill_value=0.0)
            mask_clean = self.spatial_transform.pad_array(mask_clean, fill_value=0.0)
            prior_padded = self.spatial_transform.pad_array(prior_padded, fill_value=0.0)

        self.hr_tensor = torch.from_numpy(target_normalized)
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
        """
        Convert normalized model output (and optional prior) back to physical units.
        Unpads automatically if spatial_transform was used.
        """
        if isinstance(target_norm, torch.Tensor):
            arr = target_norm.detach().cpu().numpy()
        else:
            arr = target_norm.copy()

        if self.spatial_transform is not None:
            arr = self.spatial_transform.unpad_array(arr)

        phys = arr * self.std + self.mean

        if prior is not None:
            if isinstance(prior, torch.Tensor):
                p_arr = prior.detach().cpu().numpy()
            else:
                p_arr = prior.copy()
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
) -> Dict[str, Union[PairedDownscalingDataset, dict, FullDomainSpatialTransform]]:
    """
    Construct strictly leakage-free temporal Train / Val / Test partitions.

    All statistical parameters are estimated EXCLUSIVELY from the training split:
    1. Monthly climatology for all 10 LR channels (with 0.1 mm floor for Ch 0 tp).
    2. Channel-wise Z-score mean & std for all 10 LR channels.
    3. Coarse 2-parameter OLS prior (slope, intercept) mapping LR Ch 0 -> HR (if residual_mode=True).
    4. Target (HR or HR - prior) mean & std over valid training pixels.
    """
    bundle = load_raw_paired_arrays(
        hr_npz_path=Path(hr_npz_path) if hr_npz_path is not None else None,
        lr_cache_path=Path(lr_cache_path) if lr_cache_path is not None else None,
    )
    hr_all = bundle["hr"]          # [366, 120, 140]
    lr_raw_all = bundle["lr_raw"]  # [366, 10, 120, 140]
    dates_all = bundle["dates"]
    months_all = bundle["months"]

    n_total = len(hr_all)
    train_ratio, val_ratio, _ = split_ratios
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val

    train_slice = slice(0, n_train)
    val_slice = slice(n_train, n_train + n_val)
    test_slice = slice(n_train + n_val, n_total)

    # 1. Fit LR climatology & Z-score normalizer STRICTLY on training partition
    lr_stats = fit_train_lr_preprocessor(
        lr_raw_train=lr_raw_all[train_slice],
        months_train=months_all[train_slice],
        clim_floor_mm=clim_floor_mm,
    )
    lr_norm_all, lr_tp_anom_all = transform_lr_with_stats(lr_raw_all, months_all, lr_stats)

    # 2. Fit deterministic coarse prior STRICTLY on training partition (for residual diffusion)
    if residual_mode:
        prior_slope, prior_intercept = fit_train_linear_prior(
            lr_tp_anom_train=lr_tp_anom_all[train_slice],
            hr_train=hr_all[train_slice],
        )
        prior_all = (prior_slope * lr_tp_anom_all + prior_intercept).astype(np.float32)
    else:
        prior_slope, prior_intercept = 0.0, 0.0
        prior_all = np.zeros_like(hr_all, dtype=np.float32)

    # 3. Compute target (HR or residual) normalizer STRICTLY on training partition
    train_hr_subset = hr_all[train_slice]
    train_prior_subset = prior_all[train_slice]
    if spatial_crop is not None:
        y1, y2, x1, x2 = spatial_crop
        train_hr_subset = train_hr_subset[:, y1:y2, x1:x2]
        train_prior_subset = train_prior_subset[:, y1:y2, x1:x2]

    train_target_subset = np.where(
        np.isfinite(train_hr_subset),
        train_hr_subset - train_prior_subset,
        np.nan,
    )
    train_mean, train_std = compute_normalizer_stats(train_target_subset)

    # Also compute raw HR stats on train for reporting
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
        hr_data=hr_all[train_slice],
        lr_data=lr_norm_all[train_slice],
        mean=train_mean,
        std=train_std,
        prior_data=prior_all[train_slice],
        raw_lr_tp_anom=lr_tp_anom_all[train_slice],
        spatial_crop=spatial_crop,
        spatial_transform=transform,
        return_prior=return_prior,
    )

    val_ds = PairedDownscalingDataset(
        hr_data=hr_all[val_slice],
        lr_data=lr_norm_all[val_slice],
        mean=train_mean,
        std=train_std,
        prior_data=prior_all[val_slice],
        raw_lr_tp_anom=lr_tp_anom_all[val_slice],
        spatial_crop=spatial_crop,
        spatial_transform=transform,
        return_prior=return_prior,
    )

    test_ds = PairedDownscalingDataset(
        hr_data=hr_all[test_slice],
        lr_data=lr_norm_all[test_slice],
        mean=train_mean,
        std=train_std,
        prior_data=prior_all[test_slice],
        raw_lr_tp_anom=lr_tp_anom_all[test_slice],
        spatial_crop=spatial_crop,
        spatial_transform=transform,
        return_prior=return_prior,
    )

    stats = {
        "train_mean": train_mean,
        "train_std": train_std,
        "hr_train_mean": hr_train_mean,
        "hr_train_std": hr_train_std,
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
        "train_indices": [0, n_train - 1],
        "val_indices": [n_train, n_train + n_val - 1],
        "test_indices": [n_train + n_val, n_total - 1],
        "train_date_range": [dates_all[0].strftime("%Y-%m"), dates_all[n_train - 1].strftime("%Y-%m")],
        "val_date_range": [dates_all[n_train].strftime("%Y-%m"), dates_all[n_train + n_val - 1].strftime("%Y-%m")],
        "test_date_range": [dates_all[n_train + n_val].strftime("%Y-%m"), dates_all[-1].strftime("%Y-%m")],
        "split_ratios": list(split_ratios),
        "orig_shape": list(orig_shape),
        "target_shape": list(pad_to) if pad_to is not None else None,
        "lr_channel_train_means": [float(x) for x in lr_stats["lr_mean"]],
        "lr_channel_train_stds": [float(x) for x in lr_stats["lr_std"]],
    }

    return {
        "train": train_ds,
        "val": val_ds,
        "test": test_ds,
        "stats": stats,
        "transform": transform,
        "lr_stats": lr_stats,
    }
