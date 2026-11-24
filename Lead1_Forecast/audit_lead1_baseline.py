"""Audit raw SEAS5 Lead-1 baselines across all metrics, periods, seasons, and regions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.paths import SubprojectPaths
from metrics_and_targets import (
    PrecipitationTransforms,
    compute_area_weights,
    evaluate_predictions,
    evaluate_seas5_bias_corrected_anom,
)


def define_regions(lats_1d: np.ndarray, lons_1d: np.ndarray, valid_mask: np.ndarray) -> dict[str, np.ndarray]:
    lon2d, lat2d = np.meshgrid(lons_1d, lats_1d)
    lat_v = lat2d[valid_mask]
    lon_v = lon2d[valid_mask]
    return {
        "All_China": np.ones(len(lat_v), dtype=bool),
        "East_Monsoon": lon_v >= 105.0,
        "North_China": (lon_v >= 105.0) & (lat_v > 35.0),
        "Yangtze_Huai": (lon_v >= 105.0) & (lat_v >= 27.0) & (lat_v <= 35.0),
        "South_China": (lon_v >= 105.0) & (lat_v < 27.0),
        "Southwest": (lon_v < 105.0) & (lat_v <= 37.0),
        "Northwest": (lon_v < 105.0) & (lat_v > 37.0),
    }


def main():
    paths = SubprojectPaths(__file__).ensure_dirs()
    raw_dir = paths.cache_dir / "lead1_raw_v1"
    exp_dir = paths.get_exp_dir("baseline_audit_v1")

    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    dates = pd.DatetimeIndex(manifest["dates"])
    months = np.asarray(dates.month)
    obs_mm = np.load(raw_dir / "obs_mm.npy")
    seas5_mm = np.load(raw_dir / "seas5_tp_mm.npy")
    valid_mask = np.load(raw_dir / "valid_mask.npy")
    china_lats = np.load(raw_dir / "china_lats.npy")
    china_lons = np.load(raw_dir / "china_lons.npy")

    w = compute_area_weights(china_lats, valid_mask)
    obs_v = obs_mm[:, valid_mask]
    seas5_v = seas5_mm[:, valid_mask]

    train_mask = np.asarray(dates <= "2017-12-01")
    val_mask = np.asarray((dates >= "2018-01-01") & (dates <= "2022-12-01"))
    test_mask = np.asarray(dates >= "2023-01-01")
    eval_all_mask = val_mask | test_mask  # 2018-01..2024-09 (81 months)

    obs_tf = PrecipitationTransforms(obs_mm, months, valid_mask, train_mask)
    seas5_tf = PrecipitationTransforms(seas5_mm, months, valid_mask, train_mask)

    summary = {}
    for pname, pmask in (
        ("train_1994_2017", train_mask),
        ("val_2018_2022", val_mask),
        ("test_2023_2024", test_mask),
        ("oos_2018_2024", eval_all_mask),
    ):
        res = evaluate_seas5_bias_corrected_anom(
            seas5_v[pmask], obs_v[pmask], months[pmask], obs_tf, seas5_tf, w
        )
        # Also Climatology baseline
        clim_pred = obs_tf.clim_mm[months[pmask] - 1]
        res["climatology"] = evaluate_predictions(clim_pred, obs_v[pmask], seas5_v[pmask], months[pmask], obs_tf, w)

        clean = {}
        print(f"\n=== Period: {pname} ({int(pmask.sum())} months) ===", flush=True)
        for k, d in res.items():
            clean[k] = {mk: mv for mk, mv in d.items() if not mk.startswith("_")}
            print(
                f"  {k:12s} | ACC_abs={d['acc_abs']:.4f} TCC_abs={d['tcc_abs']:.4f} "
                f"RMSE_mm={d['rmse_mm']:.2f} MSESS_clim={d['msess_mm_vs_clim']:+.4f} | "
                f"ACC_sqrt={d['acc_sqrt']:.4f} TCC_sqrt={d['tcc_sqrt']:.4f} MSESS_sq={d['msess_sqrt_vs_clim']:+.4f} | "
                f"ACC_spi={d['acc_spi']:.4f} ACC_frac={d['acc_frac']:.4f} | "
                f"SC={d['sc_pct']:.1f}% HSS3={d['tercile_hss']:.4f} CSI_eq={d['csi_eq_amp']:.4f}",
                flush=True,
            )
        summary[pname] = clean

    # Seasonal breakdown on OOS 2018-2024 (81 months) and full record (366 months)
    seasons = {
        "MJJAS_warm": [5, 6, 7, 8, 9],
        "JJA_summer": [6, 7, 8],
        "NDJFM_cold": [11, 12, 1, 2, 3],
        "DJF_winter": [12, 1, 2],
        "MAM_spring": [3, 4, 5],
        "SON_autumn": [9, 10, 11],
    }
    print("\n=== SEAS5 Lead-1 Seasonal Breakdown (OOS 2018-2024, 81m) ===", flush=True)
    seas_summary = {}
    for sname, mlist in seasons.items():
        sm = eval_all_mask & np.isin(months, mlist)
        r = evaluate_seas5_bias_corrected_anom(seas5_v[sm], obs_v[sm], months[sm], obs_tf, seas5_tf, w)["raw_seas5"]
        seas_summary[sname] = {mk: mv for mk, mv in r.items() if not mk.startswith("_")}
        print(
            f"  {sname:12s} (n={int(sm.sum()):2d}) | ACC_abs={r['acc_abs']:.4f} ACC_sqrt={r['acc_sqrt']:.4f} "
            f"ACC_spi={r['acc_spi']:.4f} TCC_sqrt={r['tcc_sqrt']:.4f} RMSE_mm={r['rmse_mm']:.2f}",
            flush=True,
        )

    # Regional breakdown on OOS 2018-2024 (81m)
    print("\n=== SEAS5 Lead-1 Regional Breakdown (OOS 2018-2024, 81m) ===", flush=True)
    regions = define_regions(china_lats, china_lons, valid_mask)
    reg_summary = {}
    for rname, rmask in regions.items():
        rw = w[rmask] / w[rmask].sum()
        # Evaluate raw SEAS5 own-clim sqrt anomaly in region
        s_sq = seas5_tf.to_sqrt_std(seas5_v[eval_all_mask], months[eval_all_mask])[:, rmask]
        o_sq = obs_tf.to_sqrt_std(obs_v[eval_all_mask], months[eval_all_mask])[:, rmask]
        from metrics_and_targets import weighted_spatial_acc_series, gridwise_tcc
        r_acc = float(np.mean(weighted_spatial_acc_series(s_sq, o_sq, rw)))
        _, r_tcc, _ = gridwise_tcc(s_sq, o_sq, rw)
        r_rmse = float(np.sqrt(np.mean(np.sum(rw[None, :] * (seas5_v[eval_all_mask][:, rmask] - obs_v[eval_all_mask][:, rmask]) ** 2, axis=1))))
        reg_summary[rname] = {"n_cells": int(rmask.sum()), "acc_sqrt": r_acc, "tcc_sqrt": r_tcc, "rmse_mm": r_rmse}
        print(f"  {rname:14s} (cells={int(rmask.sum()):4d}) | ACC_sqrt={r_acc:.4f} TCC_sqrt={r_tcc:.4f} RMSE_mm={r_rmse:.2f}", flush=True)

    payload = {"periods": summary, "seasons_oos": seas_summary, "regions_oos": reg_summary}
    (exp_dir / "baseline_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved baseline audit to {exp_dir / 'baseline_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
