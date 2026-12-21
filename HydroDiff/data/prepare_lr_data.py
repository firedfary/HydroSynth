"""Leak-free Raw Condition Builder for HydroDiff.

Extracts raw ECMWF SEAS5 Lead-0 ensemble mean fields directly from NetCDF files,
aligns dates strictly with ``hr_observations_ref1994_2010.npz``, and performs
sample-independent spatial interpolation onto the target (120, 140) grid.

Crucially, NO cross-time climatology, Z-score, or min-max statistics are computed
here. All temporal statistics are deferred to ``create_spatiotemporal_splits``
and computed strictly on the training partition to guarantee zero data leakage.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from HydroDiff.project_paths import paths

VARIABLES_ORDER: Tuple[str, ...] = (
    "tp",
    "h200",
    "h500",
    "slp",
    "t2m",
    "t850",
    "u200",
    "u850",
    "v200",
    "v850",
)
DEFAULT_EXCLUDED_DATES = ("2011-09-01", "2011-10-01", "2017-01-01")
DEFAULT_RAW_LR_CACHE = paths.cache_dir / "lr_ecmwf_lead0_raw.npz"


def get_hr_metadata_and_aligned_dates(
    hr_npz_path: Path | None = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """Load target observation coordinates, aligned dates, and HR anomaly array."""
    if hr_npz_path is None:
        hr_npz_path = (
            paths.workspace_root
            / "cache"
            / "U_Net_3D"
            / "station_observations"
            / "hr_observations_ref1994_2010.npz"
        )
    if not hr_npz_path.exists():
        raise FileNotFoundError(f"HR observation archive not found: {hr_npz_path}")

    npz = np.load(hr_npz_path)
    dates = pd.to_datetime(npz["dates"])
    excluded = set(pd.to_datetime(DEFAULT_EXCLUDED_DATES))
    aligned_mask = (dates <= pd.Timestamp("2024-09-01")) & ~dates.isin(excluded)

    aligned_dates = pd.DatetimeIndex(dates[aligned_mask])
    hr_aligned = np.asarray(npz["anomaly_fraction"][aligned_mask], dtype=np.float32)
    latitudes = np.asarray(npz["latitudes"], dtype=np.float32)
    longitudes = np.asarray(npz["longitudes"], dtype=np.float32)
    return latitudes, longitudes, aligned_dates, hr_aligned


def build_raw_lr_condition_cache(
    output_path: Path | None = None,
    hr_npz_path: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Build sample-independent raw interpolated ECMWF SEAS5 Lead-0 fields.

    Each monthly NetCDF file ``MODESv21_ecmwf_seas51_YYYYMM_monthly_em.nc`` is
    indexed at ``time=0`` (Lead-0 concurrent monthly mean for spatial downscaling),
    interpolated spatially onto the exact HR observation coordinates, and saved
    with zero cross-time aggregation.
    """
    out_path = Path(output_path) if output_path is not None else DEFAULT_RAW_LR_CACHE
    if out_path.exists() and not overwrite:
        return out_path

    latitudes, longitudes, aligned_dates, _ = get_hr_metadata_and_aligned_dates(hr_npz_path)
    nc_dir = paths.get_raw_data("model_data/MODESv21_ecmwf_seas51")
    if not nc_dir.exists():
        raise FileNotFoundError(f"ECMWF SEAS5 directory not found: {nc_dir}")

    cond_list = []
    months = []
    date_strs = []

    for dt in aligned_dates:
        ym_str = dt.strftime("%Y%m")
        fpath = nc_dir / f"MODESv21_ecmwf_seas51_{ym_str}_monthly_em.nc"
        if not fpath.exists():
            raise FileNotFoundError(f"Missing monthly SEAS5 NetCDF file: {fpath}")

        with xr.open_dataset(fpath) as ds:
            # Verify time=0 corresponds to target month YYYY-MM
            lead0_time = pd.Timestamp(ds["time"].values[0])
            if lead0_time.year != dt.year or lead0_time.month != dt.month:
                raise ValueError(
                    f"Date mismatch in {fpath}: expected {dt:%Y-%m}, got {lead0_time:%Y-%m}"
                )

            sel = ds[list(VARIABLES_ORDER)].isel(time=0).sel(
                longitude=slice(float(longitudes.min()) - 1.0, float(longitudes.max()) + 1.5),
                latitude=slice(float(latitudes.max()) + 1.0, float(latitudes.min()) - 0.5),
            )
            interp_ds = sel.interp(
                latitude=latitudes,
                longitude=longitudes,
                method="linear",
            )
            arr = interp_ds.to_array().to_numpy().astype(np.float32)  # [10, 120, 140]

        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite interpolated values detected in {fpath}")

        # Convert total precipitation rate (m/s) -> approximate mm/month
        arr[0] = arr[0] * (31.0 * 24.0 * 3600.0 * 1000.0)
        cond_list.append(arr)
        months.append(int(dt.month))
        date_strs.append(dt.strftime("%Y-%m-%d"))

    lr_raw = np.stack(cond_list, axis=0).astype(np.float32)  # [N, 10, 120, 140]
    months_arr = np.asarray(months, dtype=np.int32)
    dates_arr = np.asarray(date_strs, dtype="<U10")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        lr_raw=lr_raw,
        dates=dates_arr,
        months=months_arr,
        variables=np.asarray(VARIABLES_ORDER),
        latitudes=latitudes,
        longitudes=longitudes,
        lead_time=np.int32(0),
    )
    return out_path


def load_raw_paired_arrays(
    hr_npz_path: Path | None = None,
    lr_cache_path: Path | None = None,
    rebuild_lr_cache: bool = False,
) -> dict:
    """Load aligned unnormalized HR observations and unnormalized LR Lead-0 fields."""
    latitudes, longitudes, aligned_dates, hr_aligned = get_hr_metadata_and_aligned_dates(
        hr_npz_path
    )
    cache_path = build_raw_lr_condition_cache(
        output_path=lr_cache_path,
        hr_npz_path=hr_npz_path,
        overwrite=rebuild_lr_cache,
    )
    lr_npz = np.load(cache_path)
    lr_raw = np.asarray(lr_npz["lr_raw"], dtype=np.float32)
    dates_lr = pd.to_datetime(lr_npz["dates"])
    months_lr = np.asarray(lr_npz["months"], dtype=np.int32)

    if len(dates_lr) != len(aligned_dates) or not np.all(dates_lr == aligned_dates):
        raise ValueError("Aligned HR dates and cached LR dates do not match!")

    return {
        "hr": hr_aligned,
        "lr_raw": lr_raw,
        "dates": aligned_dates,
        "months": months_lr,
        "latitudes": latitudes,
        "longitudes": longitudes,
        "lr_cache_path": str(cache_path),
    }


if __name__ == "__main__":
    path = build_raw_lr_condition_cache(overwrite=True)
    data = np.load(path)
    print(f"Built leak-free raw LR cache: {path}")
    print(f"  lr_raw shape : {data['lr_raw'].shape}")
    print(f"  date range   : {data['dates'][0]} to {data['dates'][-1]} ({len(data['dates'])} months)")
    print(f"  lead_time    : {int(data['lead_time'])}")
    print(f"  variables    : {list(data['variables'])}")
