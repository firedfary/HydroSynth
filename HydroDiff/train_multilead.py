"""Train & Run Full 4-Fold Expanding OOS Multi-Lead HydroDiff v2.0 Pipeline.

Evaluates Lead-0, Lead-1, Lead-2, Lead-3 (and optional 4, 5) on China monthly
precipitation matching Lead1_Forecast's exact 4-fold expanding OOS splits:
  - F1: 1994..2013 -> 2014..2016
  - F2: 1994..2016 -> 2017..2019
  - F3: 1994..2019 -> 2020..2022
  - F4 (blind): 1994..2022 -> 2023-01..2024-09

Models & Ablations logged per fold and lead:
  - clim_zero      : Training-fold monthly climatology (zero anomaly)
  - raw_seas5      : Raw SEAS5 (fair self-climatology anomalies for dACC/dMSESS)
  - bc_seas5       : Bias-corrected SEAS5 (obs train clim + SEAS5 abs anom)
  - qm_seas5       : Quantile-mapped SEAS5 (SPI-1 transfer)
  - phys_mos       : Stage-1a PhysLocalMOS (per-cell + 5x5 context Ridge)
  - phys_ridge_eof : Stage-1b PhysRidgePrior global land-EOF Ridge alone
  - phys_ridge     : Stage-1  PhysRidgePrior (EOF + local MOS inner-CV blend)
  - phys_film      : Stage-1c PhysFiLMResidualNet (compact multi-seed FiLM net)
  - phys_blend     : Equal-weight blend (0.5 * phys_ridge + 0.5 * phys_film)
  - hydrodiff_v2   : Stage-2  PhysRidgePrior + EOF Conditional Residual Diffusion (M=40)
  - hydrodiff_blend: Stage-2  PhysBlend      + EOF Conditional Residual Diffusion (M=40)

Outputs saved strictly under D:\\Hydro_Workspace\\results\\HydroDiff\\multilead_v2\\
(via HydroDiff.project_paths.experiment_dir).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from HydroDiff.data.dataset import build_fold_data, get_4fold_splits
from HydroDiff.data.metrics import (
    PrecipitationTransforms,
    evaluate_predictions,
    evaluate_seas5_bias_corrected_anom,
)
from HydroDiff.data.prepare_lr_data import get_multilead_cache_path
from HydroDiff.models.eof_diffusion import train_and_sample_eof_diffusion
from HydroDiff.models.physics_prior import (
    AreaWeightedEOF,
    PhysLocalMOS,
    PhysRidgePrior,
    train_predict_film_prior,
)
from HydroDiff.project_paths import experiment_dir


def scatter_flat_to_grid(flat: np.ndarray, land_mask: np.ndarray) -> np.ndarray:
    """Scatter (N, N_valid) land array onto (N, H, W) grid with zeros off-land."""
    N = flat.shape[0]
    H, W = land_mask.shape
    out = np.zeros((N, H, W), dtype=np.float32)
    out[:, land_mask] = np.nan_to_num(flat.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return out


def gather_grid_to_flat(grid: np.ndarray, land_mask: np.ndarray) -> np.ndarray:
    """Gather (..., H, W) grid onto (..., N_valid) land array."""
    return grid[..., land_mask].astype(np.float32)


def run_single_lead(
    lead: int,
    out_dir: Path,
    device: str,
    n_members: int = 40,
    n_eofs_prior: int = 36,
    n_eofs_diff: int = 32,
    diff_epochs: int = 160,
    film_epochs: int = 55,
    ddim_steps: int = 40,
    ddim_eta: float = 1.0,
    prediction_type: str = "epsilon",
    residual_mean_scale: float = 0.0,
    diff_hidden_dim: int = 48,
    diff_dropout: float = 0.35,
    diff_wd: float = 8e-2,
    cond_drop_prob: float = 0.25,
    compact_film: bool = False,
    auto_calibrate_spread: bool = False,
    seed: int = 42,
) -> Dict:
    t0_lead = time.time()
    cache_path = get_multilead_cache_path(lead)
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache missing for Lead-{lead}: {cache_path}")

    with np.load(cache_path) as d:
        dates_all = pd.to_datetime(d["dates"])
        land_mask = np.asarray(d["valid_mask"], dtype=bool)
        lats = np.asarray(d["latitudes"], dtype=np.float32)
        lons = np.asarray(d["longitudes"], dtype=np.float32)

    folds = get_4fold_splits(dates_all)
    print(f"\n{'='*72}")
    print(f"HydroDiff v2.0 | Lead-{lead} | device={device} | folds={len(folds)} | valid_cells={int(land_mask.sum())}")
    print(f"{'='*72}")

    # Accumulators across folds (all stored as flat [T_te, N_valid] or [M, T_te, N_valid])
    acc_obs_mm: List[np.ndarray] = []
    acc_obs_sq: List[np.ndarray] = []
    acc_seas5_mm: List[np.ndarray] = []
    acc_seas5_bc_mm: List[np.ndarray] = []
    acc_seas5_qm_mm: List[np.ndarray] = []
    acc_seas5_sq: List[np.ndarray] = []
    acc_clim_mm: List[np.ndarray] = []
    acc_dates: List[np.ndarray] = []
    acc_months: List[np.ndarray] = []
    acc_years: List[np.ndarray] = []
    acc_fold_id: List[np.ndarray] = []

    model_keys = [
        "phys_mos",
        "phys_ridge_eof",
        "phys_ridge",
        "phys_film",
        "phys_blend",
        "hydrodiff_v2",
        "hydrodiff_blend",
    ]
    preds_mm: Dict[str, List[np.ndarray]] = {k: [] for k in model_keys}
    preds_sq: Dict[str, List[np.ndarray]] = {k: [] for k in model_keys}
    ens_sq_dict: Dict[str, List[np.ndarray]] = {"hydrodiff_v2": [], "hydrodiff_blend": []}
    fold_diagnostics: List[Dict] = []

    for fi, fold in enumerate(folds):
        tf0 = time.time()
        fname = fold["name"]
        fd = build_fold_data(
            lead_time=lead,
            train_mask=fold["train_mask"],
            test_mask=fold["test_mask"],
            cache_path=cache_path,
            auto_build=False,
        )
        obs_tf: PrecipitationTransforms = fd["transforms"]
        s5_tf: PrecipitationTransforms = fd["seas5_transforms"]
        months_te = fd["months_te"]
        w = fd["area_weights"]

        y_tr_sq_grid = scatter_flat_to_grid(fd["y_tr_sq"], land_mask)
        y_te_mm = fd["y_te_mm"]
        y_te_sq = fd["y_te_sq"]

        # Append causal multi-lead low-pass SEAS5 tp as extra local channel (index 14)
        lp_tr_grid = scatter_flat_to_grid(fd["seas5_tp_lp_tr"], land_mask)[:, None, :, :]
        lp_te_grid = scatter_flat_to_grid(fd["seas5_tp_lp_te"], land_mask)[:, None, :, :]
        lr_loc_tr = np.concatenate([fd["lr_local_tr"], lp_tr_grid], axis=1)
        lr_loc_te = np.concatenate([fd["lr_local_te"], lp_te_grid], axis=1)

        # Compact causal conditioning vector (ocean indices/EOFs + seasonal sin/cos + normalized lead)
        lead_tr = np.full((len(months_te) * 0 + len(fd["months_tr"]), 1), lead / 5.0, dtype=np.float32)
        lead_te = np.full((len(months_te), 1), lead / 5.0, dtype=np.float32)
        cond_tr = np.concatenate([fd["ersst_lags_tr"], fd["month_sincos_tr"], lead_tr], axis=1)
        cond_te = np.concatenate([fd["ersst_lags_te"], fd["month_sincos_te"], lead_te], axis=1)

        # --- Stage 1a/b: PhysRidgePrior (includes PhysLocalMOS + inner-CV blend) ---
        pr = PhysRidgePrior(
            n_target_eofs=n_eofs_prior,
            n_wide_pcs_per_var=4,
            n_local_pcs_per_var=4,
            use_local_mos_blend=True,
            n_cv_splits=4,
        )
        pr_out = pr.fit_predict(
            lr_local_tr=lr_loc_tr,
            y_tr_sq=y_tr_sq_grid,
            lr_local_te=lr_loc_te,
            land_mask=land_mask,
            lats=lats,
            lr_wide_tr=fd["lr_wide_tr"],
            lr_wide_te=fd["lr_wide_te"],
            ersst_tr=fd["ersst_lags_tr"],
            ersst_te=fd["ersst_lags_te"],
            dates_tr=fd["dates_tr"],
            dates_te=fd["dates_te"],
            return_oof=True,
        )

        # --- Stage 1c: PhysFiLMResidualNet (compact multi-seed FiLM neural prior) ---
        if compact_film:
            tp_eof = AreaWeightedEOF(n_components=6, center=True, scale_pcs=True)
            tp_pc_tr = tp_eof.fit_transform(fd["seas5_tp_lp_tr"], land_mask, lats)
            tp_pc_te = tp_eof.transform(fd["seas5_tp_lp_te"])
            film_dyn_tr = np.concatenate([fd["wide_eof_tr"][:, :18], tp_pc_tr], axis=1)
            film_dyn_te = np.concatenate([fd["wide_eof_te"][:, :18], tp_pc_te], axis=1)
            film_cond_tr = np.concatenate([fd["ersst_eof_tr"][:, :6], fd["month_sincos_tr"], lead_tr], axis=1)
            film_cond_te = np.concatenate([fd["ersst_eof_te"][:, :6], fd["month_sincos_te"], lead_te], axis=1)
            film_hdim, film_drop, film_wd, film_mix, film_lr = 28, 0.40, 1.5e-1, 0.40, 1.5e-3
            film_seeds = (seed, seed + 101, seed + 202, seed + 303, seed + 404)
        else:
            film_dyn_tr, film_dyn_te = pr_out["X_tr"], pr_out["X_te"]
            film_cond_tr, film_cond_te = cond_tr, cond_te
            film_hdim, film_drop, film_wd, film_mix, film_lr = 48, 0.35, 8e-2, 0.25, 2e-3
            film_seeds = (seed, seed + 101, seed + 202)

        film_out = train_predict_film_prior(
            X_dyn_tr=film_dyn_tr,
            X_cond_tr=film_cond_tr,
            y_tr_sq=y_tr_sq_grid,
            X_dyn_te=film_dyn_te,
            X_cond_te=film_cond_te,
            land_mask=land_mask,
            lats=lats,
            n_eofs=n_eofs_prior,
            hidden_dim=film_hdim,
            n_blocks=2,
            dropout=film_drop,
            epochs=film_epochs,
            batch_size=32,
            lr=film_lr,
            weight_decay=film_wd,
            mixup_alpha=film_mix,
            ema_decay=0.94,
            seeds=film_seeds,
            device=device,
        )

        # Reuse PhysLocalMOS prediction computed inside PhysRidgePrior
        p_mos_sq = gather_grid_to_flat(pr_out["pred_te_mos"], land_mask)
        p_ridge_eof_sq = gather_grid_to_flat(pr_out["pred_te_global"], land_mask)
        p_ridge_sq = gather_grid_to_flat(pr_out["pred_te"], land_mask)
        p_film_sq = gather_grid_to_flat(film_out["pred_te"], land_mask)
        if compact_film:
            p_blend_sq = 0.45 * p_mos_sq + 0.30 * p_ridge_sq + 0.25 * p_film_sq
        else:
            p_blend_sq = 0.5 * p_ridge_sq + 0.5 * p_film_sq

        # --- Stage 2: HydroDiff-v2 (EOF Conditional Residual Diffusion on Stage-1 Ridge OOF) ---
        # Include compact wide_eof PCs in Stage-2 conditioning for circulation-regime spread
        diff_cond_tr = np.concatenate([cond_tr, fd["wide_eof_tr"][:, :18]], axis=1)
        diff_cond_te = np.concatenate([cond_te, fd["wide_eof_te"][:, :18]], axis=1)

        # Stage-2 anchor: use PhysRidgePrior (which already blends global EOF + local MOS via inner TS-CV)
        oof_mask = np.asarray(pr_out["oof_mask"], dtype=bool)
        diff_out = train_and_sample_eof_diffusion(
            y_tr_sq=y_tr_sq_grid,
            prior_tr=pr_out["pred_tr_oof"],
            prior_te=pr_out["pred_te"],
            cond_tr=diff_cond_tr,
            cond_te=diff_cond_te,
            land_mask=land_mask,
            lats=lats,
            n_eofs=n_eofs_diff,
            hidden_dim=diff_hidden_dim,
            n_blocks=2,
            dropout=diff_dropout,
            num_timesteps=200,
            num_inference_steps=ddim_steps,
            ddim_eta=ddim_eta,
            n_members=n_members,
            epochs=diff_epochs,
            batch_size=32,
            lr=1.5e-3,
            weight_decay=diff_wd,
            ema_decay=0.96,
            cond_drop_prob=cond_drop_prob,
            cfg_scale=1.0,
            prediction_type=prediction_type,
            residual_mean_scale=residual_mean_scale,
            spread_scale=1.0,
            auto_calibrate_spread=auto_calibrate_spread,
            train_subset_mask=oof_mask,
            seed=seed + fi * 17 + lead * 100,
            device=device,
        )

        # Combine diffusion residual ensemble with Stage-1 Ridge (HydroDiff-v2)
        ens_hd_sq = gather_grid_to_flat(diff_out["ens_te"], land_mask)      # [M, T_te, N_valid]
        p_hd_sq = ens_hd_sq.mean(axis=0)
        resid_mean_sq = gather_grid_to_flat(diff_out["resid_mean_te"], land_mask) * float(residual_mean_scale)
        resid_anom_sq = ens_hd_sq - p_hd_sq[None, ...]
        ens_hd_blend_sq = p_blend_sq[None, ...] + resid_mean_sq[None, ...] + resid_anom_sq
        p_hd_blend_sq = ens_hd_blend_sq.mean(axis=0)

        # Inverse transform to physical mm (climatological-variance Jensen correction)
        fold_sq = {
            "phys_mos": p_mos_sq,
            "phys_ridge_eof": p_ridge_eof_sq,
            "phys_ridge": p_ridge_sq,
            "phys_film": p_film_sq,
            "phys_blend": p_blend_sq,
            "hydrodiff_v2": p_hd_sq,
            "hydrodiff_blend": p_hd_blend_sq,
        }
        fold_mm = {k: obs_tf.from_sqrt_std(v, months_te).astype(np.float32) for k, v in fold_sq.items()}

        # Store accumulators
        acc_obs_mm.append(y_te_mm)
        acc_obs_sq.append(y_te_sq)
        acc_seas5_mm.append(fd["seas5_tp_te_mm"])
        acc_seas5_bc_mm.append(fd["seas5_bc_te_mm"])
        acc_seas5_qm_mm.append(obs_tf.from_spi(s5_tf.to_spi(fd["seas5_tp_te_mm"], months_te), months_te).astype(np.float32))
        acc_seas5_sq.append(fd["seas5_sq_te"])
        acc_clim_mm.append(obs_tf.clim_mm[months_te - 1].astype(np.float32))
        acc_dates.append(np.asarray([str(d.date()) for d in fd["dates_te"]]))
        acc_months.append(months_te)
        acc_years.append(fd["years_te"])
        acc_fold_id.append(np.full(len(months_te), fi + 1, dtype=np.int32))

        for k in model_keys:
            preds_sq[k].append(fold_sq[k])
            preds_mm[k].append(fold_mm[k])
        ens_sq_dict["hydrodiff_v2"].append(ens_hd_sq)
        ens_sq_dict["hydrodiff_blend"].append(ens_hd_blend_sq)

        # Quick fold print
        s5_ev = evaluate_seas5_bias_corrected_anom(fd["seas5_tp_te_mm"], y_te_mm, months_te, obs_tf, s5_tf, w)
        pr_ev = evaluate_predictions(fold_mm["phys_ridge"], y_te_mm, fd["seas5_tp_te_mm"], months_te, obs_tf, w, seas5_tf=s5_tf)
        hd_ev = evaluate_predictions(
            fold_mm["hydrodiff_v2"], y_te_mm, fd["seas5_tp_te_mm"], months_te, obs_tf, w,
            seas5_tf=s5_tf, ens_sq=ens_hd_sq,
        )
        print(
            f"  {fname:8s} (tr={fold['n_train']:3d}, te={fold['n_test']:2d}, {time.time()-tf0:4.1f}s) | "
            f"SEAS5 dACC={s5_ev['raw_seas5']['dACC_sq']:+.4f} RMSE={s5_ev['raw_seas5']['rmse_mm']:5.2f} | "
            f"Ridge dACC={pr_ev['dACC_sq']:+.4f} RMSE={pr_ev['rmse_mm']:5.2f} (a={pr_out['best_alpha']:.0f}, w={pr_out['mos_weight']:.2f}) | "
            f"HDv2 dACC={hd_ev['dACC_sq']:+.4f} RMSE={hd_ev['rmse_mm']:5.2f} CRPS={hd_ev['crps_sq']:.3f} SSR={hd_ev['ssr_sq']:.2f} "
            f"zStd={diff_out['z_ens_std']:.2f}"
        )

        fold_diagnostics.append({
            "fold": fname,
            "n_train": fold["n_train"],
            "n_test": fold["n_test"],
            "ridge_alpha": float(pr_out["best_alpha"]),
            "ridge_mos_weight": float(pr_out["mos_weight"]),
            "mos_alpha": float(pr_out["mos_alpha"]),
            "film_params": int(film_out["n_params"]),
            "diff_params": int(diff_out["n_params"]),
            "diff_eof_var_explained": float(diff_out["eof_var_explained"]),
            "diff_spread_scale": float(diff_out.get("spread_scale_used", 1.0)),
            "diff_z_ens_std": float(diff_out["z_ens_std"]),
            "diff_final_loss": float(diff_out["final_train_loss"]),
            "raw_seas5_dACC": float(s5_ev["raw_seas5"]["dACC_sq"]),
            "bc_seas5_dACC": float(s5_ev["bc_seas5"]["dACC_sq"]),
            "phys_ridge_dACC": float(pr_ev["dACC_sq"]),
            "hydrodiff_v2_dACC": float(hd_ev["dACC_sq"]),
            "hydrodiff_v2_crps": float(hd_ev["crps_sq"]),
            "hydrodiff_v2_ssr": float(hd_ev["ssr_sq"]),
        })

    # Concatenate across all 4 folds and save compressed npz
    save_dict = {
        "lead_time": np.int32(lead),
        "obs_mm": np.concatenate(acc_obs_mm, axis=0),
        "obs_sq": np.concatenate(acc_obs_sq, axis=0),
        "seas5_mm": np.concatenate(acc_seas5_mm, axis=0),
        "seas5_bc_mm": np.concatenate(acc_seas5_bc_mm, axis=0),
        "seas5_qm_mm": np.concatenate(acc_seas5_qm_mm, axis=0),
        "seas5_sq": np.concatenate(acc_seas5_sq, axis=0),
        "clim_mm": np.concatenate(acc_clim_mm, axis=0),
        "dates": np.concatenate(acc_dates, axis=0),
        "months": np.concatenate(acc_months, axis=0),
        "years": np.concatenate(acc_years, axis=0),
        "fold_id": np.concatenate(acc_fold_id, axis=0),
        "land_mask": land_mask,
        "lats": lats,
        "lons": lons,
    }
    for k in model_keys:
        save_dict[f"pred_mm__{k}"] = np.concatenate(preds_mm[k], axis=0)
        save_dict[f"pred_sq__{k}"] = np.concatenate(preds_sq[k], axis=0)
    for k, lst in ens_sq_dict.items():
        save_dict[f"ens_sq__{k}"] = np.concatenate(lst, axis=1)  # [M, T_total, N_valid]

    out_npz = out_dir / f"lead{lead}_oos_preds.npz"
    np.savez_compressed(out_npz, **save_dict)
    elapsed = time.time() - t0_lead
    print(f"  -> Saved {out_npz} ({elapsed:.1f}s)")
    return {"lead": lead, "elapsed_sec": float(elapsed), "folds": fold_diagnostics, "npz": str(out_npz)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-lead HydroDiff v2.0 (4-fold expanding OOS).")
    parser.add_argument("--leads", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--exp-name", type=str, default="multilead_v2")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n-members", type=int, default=40)
    parser.add_argument("--n-eofs-prior", type=int, default=36)
    parser.add_argument("--n-eofs-diff", type=int, default=32)
    parser.add_argument("--diff-epochs", type=int, default=160)
    parser.add_argument("--film-epochs", type=int, default=55)
    parser.add_argument("--ddim-steps", type=int, default=40)
    parser.add_argument("--ddim-eta", type=float, default=1.0)
    parser.add_argument("--prediction-type", type=str, default="epsilon", choices=["epsilon", "sample"])
    parser.add_argument("--residual-mean-scale", type=float, default=0.0)
    parser.add_argument("--diff-hidden-dim", type=int, default=48)
    parser.add_argument("--diff-dropout", type=float, default=0.35)
    parser.add_argument("--diff-wd", type=float, default=8e-2)
    parser.add_argument("--cond-drop-prob", type=float, default=0.25)
    parser.add_argument("--compact-film", action="store_true")
    parser.add_argument("--auto-calibrate-spread", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = experiment_dir(args.exp_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "exp_name": args.exp_name,
        "leads": args.leads,
        "device": args.device,
        "n_members": args.n_members,
        "n_eofs_prior": args.n_eofs_prior,
        "n_eofs_diff": args.n_eofs_diff,
        "diff_epochs": args.diff_epochs,
        "film_epochs": args.film_epochs,
        "ddim_steps": args.ddim_steps,
        "ddim_eta": args.ddim_eta,
        "prediction_type": args.prediction_type,
        "residual_mean_scale": args.residual_mean_scale,
        "diff_hidden_dim": args.diff_hidden_dim,
        "diff_dropout": args.diff_dropout,
        "diff_wd": args.diff_wd,
        "cond_drop_prob": args.cond_drop_prob,
        "compact_film": args.compact_film,
        "auto_calibrate_spread": args.auto_calibrate_spread,
        "seed": args.seed,
        "lead_results": [],
    }
    for lead in args.leads:
        res = run_single_lead(
            lead=lead,
            out_dir=out_dir,
            device=args.device,
            n_members=args.n_members,
            n_eofs_prior=args.n_eofs_prior,
            n_eofs_diff=args.n_eofs_diff,
            diff_epochs=args.diff_epochs,
            film_epochs=args.film_epochs,
            ddim_steps=args.ddim_steps,
            ddim_eta=args.ddim_eta,
            prediction_type=args.prediction_type,
            residual_mean_scale=args.residual_mean_scale,
            diff_hidden_dim=args.diff_hidden_dim,
            diff_dropout=args.diff_dropout,
            diff_wd=args.diff_wd,
            cond_drop_prob=args.cond_drop_prob,
            compact_film=args.compact_film,
            auto_calibrate_spread=args.auto_calibrate_spread,
            seed=args.seed,
        )
        summary["lead_results"].append(res)

    summary_path = out_dir / "train_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved training summary to {summary_path}")


if __name__ == "__main__":
    main()
