"""Train Multi-Lead HydroDiff v3 Pipeline (Leads 0..5, 4-Fold Expanding OOS).

Strict Zero-Leakage & Zero-Peek Protocol:
  - F1: 1994..2013 -> 2014..2016
  - F2: 1994..2016 -> 2017..2019
  - F3: 1994..2019 -> 2020..2022
  - F4_blind: 1994..2022 -> 2023-01..2024-09
  Use `--folds 1 2 3` for ALL feature/architecture ablations so F4_blind stays
  100% untouched until final frozen evaluation!

Saves all outputs strictly to D:\\Hydro_Workspace\\results\\HydroDiff\\<exp_name>\\.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from HydroDiff.data.dataset import get_4fold_splits
from HydroDiff.data.fold_features_v3 import (
    FeatureConfigV3,
    _RAW_CACHE,
    build_fold_data_v3,
    load_lead_raw_v3,
)
from HydroDiff.data.metrics import (
    compute_area_weights,
    compute_crps_ensemble,
    compute_ssr,
    weighted_spatial_acc_series,
)
from HydroDiff.models.hetero_diffusion_v3 import (
    invert_ensemble_per_member_mm,
    train_and_sample_hetero_diffusion_v3,
)
from HydroDiff.models.mme_stage1_priors import (
    fit_predict_mme_shift_topo_mos,
    synthesize_super_prior,
    train_predict_hydrotoken_crossattn,
    train_predict_regime_film_mme,
)
from HydroDiff.project_paths import experiment_dir


ABLATION_PRESETS: Dict[str, FeatureConfigV3] = {
    "seas5_only": FeatureConfigV3(
        use_mme=False, use_jma_ncc=False, use_fcst_sst=False,
        use_terrain=False, use_climate_land=False, use_shift_grads=False, use_pre94_eof=False,
    ),
    "seas5_fcst_shift": FeatureConfigV3(
        use_mme=False, use_jma_ncc=False, use_fcst_sst=True,
        use_terrain=False, use_climate_land=False, use_shift_grads=True, use_pre94_eof=False,
    ),
    "mme_cfsv2": FeatureConfigV3(
        use_mme=True, use_jma_ncc=False, use_fcst_sst=True,
        use_terrain=False, use_climate_land=False, use_shift_grads=True, use_pre94_eof=False,
    ),
    "mme_all": FeatureConfigV3(
        use_mme=True, use_jma_ncc=True, use_fcst_sst=True,
        use_terrain=False, use_climate_land=False, use_shift_grads=True, use_pre94_eof=False,
    ),
    "mme_terrain": FeatureConfigV3(
        use_mme=True, use_jma_ncc=True, use_fcst_sst=True,
        use_terrain=True, use_climate_land=False, use_shift_grads=True, use_pre94_eof=False,
    ),
    "full": FeatureConfigV3(
        use_mme=True, use_jma_ncc=True, use_fcst_sst=True,
        use_terrain=True, use_climate_land=True, use_shift_grads=True, use_pre94_eof=False,
    ),
    "full_pre94": FeatureConfigV3(
        use_mme=True, use_jma_ncc=True, use_fcst_sst=True,
        use_terrain=True, use_climate_land=True, use_shift_grads=True, use_pre94_eof=True,
        pre94_eof_blend=0.35,
    ),
    # v3_optimal (frozen strictly via F1-F3 zero-peek ablation!):
    # Keeps winning MME+fcst_sst+shift+DEM core in analytical Ridge while passing FULL
    # PSL/OMI/clean-CMFD-snow/CHM-API driver tokens to neural FiLM/CrossAttn & Hetero Diffusion,
    # with gentle 25% pre-1994 CHM_PRE_V2 EOF covariance stabilization.
    "v3_optimal": FeatureConfigV3(
        use_mme=True, use_jma_ncc=True, use_fcst_sst=True,
        use_terrain=True, use_climate_land=True, include_climate_in_ridge=False,
        use_shift_grads=True, use_pre94_eof=True, pre94_eof_blend=0.25,
    ),
}


def _quick_eval_str(p_sq: np.ndarray, o_sq: np.ndarray, w: np.ndarray) -> float:
    return float(np.mean(weighted_spatial_acc_series(p_sq, o_sq, w)))


def run_single_lead(
    lead: int,
    out_dir: Path,
    cfg: FeatureConfigV3,
    fold_ids: List[int],
    device: str,
    n_members: int = 50,
    n_eofs_prior: int = 36,
    n_eofs_diff: int = 36,
    diff_epochs: int = 180,
    nn_epochs: int = 75,
    ddim_steps: int = 28,
    skip_neural: bool = False,
    skip_diffusion: bool = False,
    use_hetero_cal: bool = True,
    use_spatial_hetero: bool = True,
    compute_nn_oof: bool = False,
    seed: int = 42,
) -> Dict:
    t0_lead = time.time()
    raw = load_lead_raw_v3(lead)
    dates_all = pd.to_datetime(raw["dates"])
    folds = get_4fold_splits(dates_all)
    land_mask = np.asarray(raw["valid_mask"], dtype=bool)
    lats = np.asarray(raw["latitudes"], dtype=np.float32)
    lons = np.asarray(raw["longitudes"], dtype=np.float32)

    print(f"\n{'='*86}")
    print(f"HydroDiff v3 | Lead-{lead} | folds={fold_ids} | device={device} | M={n_members} | pre94={cfg.use_pre94_eof}")
    print(f"{'='*86}")

    acc = {
        "obs_mm": [], "obs_sq": [], "obs_sq_anom": [],
        "s5_mm": [], "s5_bc_mm": [], "s5_qm_mm": [], "s5_sq": [],
        "cf_sq": [], "mme_cons_sq": [], "clim_mm": [],
        "dates": [], "months": [], "years": [], "fold_id": [],
    }
    model_keys = ["mme_mos", "mme_lap", "mme_glob", "mme_glob_reg", "mme_shift_topo"]
    if not skip_neural:
        model_keys.extend(["regime_film", "hydrotoken_xattn", "mme_super_prior"])
    if not skip_diffusion:
        model_keys.extend(["hydrodiff_v3"])

    preds_sq: Dict[str, List[np.ndarray]] = {k: [] for k in model_keys}
    preds_mm: Dict[str, List[np.ndarray]] = {k: [] for k in model_keys}
    ens_sq_list: List[np.ndarray] = []
    ens_mm_list: List[np.ndarray] = []
    scale_te_list: List[np.ndarray] = []
    eof_var_exp_folds: List[float] = []
    fold_diag: List[Dict] = []

    for fi, fold in enumerate(folds, start=1):
        if fi not in fold_ids:
            continue
        tf0 = time.time()
        fd = build_fold_data_v3(lead, fold["train_mask"], fold["test_mask"], cfg=cfg)
        obs_tf = fd["obs_tf"]
        w = fd["area_weights"]
        m_te = fd["months_te"]
        o_te_sq = fd["y_te_sq"]

        # --- Stage 1 Family 1: MME_Shift_Topo_MOS ---
        f1 = fit_predict_mme_shift_topo_mos(fd, n_target_eofs=n_eofs_prior, n_cv_splits=5, device=device)
        oof_mask = f1["oof_mask"]

        fold_sq: Dict[str, np.ndarray] = {
            "mme_mos": f1["pred_te_mos"],
            "mme_lap": f1["pred_te_lap"],
            "mme_glob": f1["pred_te_glob"],
            "mme_glob_reg": f1["pred_te_glob_reg"],
            "mme_shift_topo": f1["pred_te"],
        }
        oof_dict = {"mme_shift_topo": f1["pred_oof"]}
        te_dict = {"mme_shift_topo": f1["pred_te"]}

        diag = {
            "fold": fold["name"],
            "n_train": int(fd["tr_mask"].sum()),
            "n_test": int(fd["te_mask"].sum()),
            "member_r_train": fd["member_r_train"],
            "member_weights": fd["member_weights"],
            "stage1_f1_meta": f1["meta"],
        }

        super_oof = f1["pred_oof"]
        super_te = f1["pred_te"]

        # --- Stage 1 Families 2 & 3: Neural Residualized Operators ---
        if not skip_neural:
            f2 = train_predict_regime_film_mme(
                fd, anchor_oof=f1["pred_oof"], anchor_te=f1["pred_te"], oof_mask=oof_mask,
                n_eofs=min(32, n_eofs_prior), epochs=nn_epochs, device=device,
                seeds=(seed + fi * 13, seed + fi * 13 + 11, seed + fi * 13 + 22, seed + fi * 13 + 33, seed + fi * 13 + 44),
                return_oof=compute_nn_oof,
            )
            f3 = train_predict_hydrotoken_crossattn(
                fd, anchor_oof=f1["pred_oof"], anchor_te=f1["pred_te"], oof_mask=oof_mask,
                n_eofs=min(32, n_eofs_prior), epochs=nn_epochs, device=device,
                seeds=(seed + fi * 17 + 101, seed + fi * 17 + 202, seed + fi * 17 + 303, seed + fi * 17 + 404, seed + fi * 17 + 505),
                return_oof=compute_nn_oof,
            )
            fold_sq["regime_film"] = f2["pred_te"]
            fold_sq["hydrotoken_xattn"] = f3["pred_te"]
            if compute_nn_oof:
                oof_dict["regime_film"] = f2["pred_oof"]
                oof_dict["hydrotoken_xattn"] = f3["pred_oof"]
                te_dict["regime_film"] = f2["pred_te"]
                te_dict["hydrotoken_xattn"] = f3["pred_te"]
                sp = synthesize_super_prior(oof_dict, te_dict, fd["y_tr_sq"], oof_mask, w, l2_reg=0.005)
                super_oof, super_te = sp["pred_oof"], sp["pred_te"]
                diag["super_weights"] = sp["weights"]
            else:
                # Conservative zero-peek prior synthesis anchored on MME_Shift_Topo_MOS
                # (keeps neural residual diversity bounded cleanly without peeking!)
                super_oof = f1["pred_oof"]
                super_te = (0.60 * f1["pred_te"] + 0.20 * f2["pred_te"] + 0.20 * f3["pred_te"]).astype(np.float32)
                diag["super_weights"] = {"mme_shift_topo": 0.60, "regime_film": 0.20, "hydrotoken_xattn": 0.20}
            fold_sq["mme_super_prior"] = super_te
            diag["film_params"] = f2["n_params"]
            diag["film_gain"] = f2["resid_gain"]
            diag["xattn_params"] = f3["n_params"]
            diag["xattn_gain"] = f3["resid_gain"]

        # --- Stage 2: Heteroscedastic v-Pred Residual Diffusion ---
        if not skip_diffusion:
            d_out = train_and_sample_hetero_diffusion_v3(
                fd,
                prior_oof=super_oof,
                prior_te=super_te,
                oof_mask=oof_mask,
                n_eofs=n_eofs_diff,
                num_inference_steps=ddim_steps,
                n_members=n_members,
                epochs=diff_epochs,
                use_hetero_cal=use_hetero_cal,
                use_spatial_hetero=use_spatial_hetero,
                seed=seed + fi * 31 + lead * 100,
                device=device,
            )
            fold_sq["hydrodiff_v3"] = d_out["mean_te_sq"]
            ens_sq_list.append(d_out["ens_te_sq"])
            ens_mm_list.append(d_out["ens_te_mm"])
            scale_te_list.append(d_out["scale_te"])
            eof_var_exp_folds.append(d_out["eof_var_explained"])
            diag["diff_params"] = d_out["n_params"]
            diag["diff_eof_var_exp"] = d_out["eof_var_explained"]
            diag["diff_hetero_meta"] = d_out["hetero_meta"]
            diag["diff_final_loss"] = d_out["final_train_loss"]

        # Physical mm predictions (note: HydroDiff-v3 uses per-member inverted mean!)
        fold_mm: Dict[str, np.ndarray] = {}
        for k, v in fold_sq.items():
            if k == "hydrodiff_v3" and not skip_diffusion:
                fold_mm[k] = ens_mm_list[-1].mean(axis=0).astype(np.float32)
            else:
                fold_mm[k] = obs_tf.from_sqrt_std(v, m_te).astype(np.float32)

        # Store accumulators
        acc["obs_mm"].append(fd["y_te_mm"])
        acc["obs_sq"].append(o_te_sq)
        acc["obs_sq_anom"].append(fd["y_te_sq_anom"])
        acc["s5_mm"].append(fd["s5_tp_te_mm"])
        acc["s5_bc_mm"].append(fd["s5_bc_te_mm"])
        acc["s5_qm_mm"].append(fd["s5_qm_te_mm"][fd["te_mask"]])
        acc["s5_sq"].append(fd["s5_sq_te"])
        acc["cf_sq"].append(fd["cf_sq_te"])
        acc["mme_cons_sq"].append(fd["mme_cons_sq_te"])
        acc["clim_mm"].append(obs_tf.clim_mm[m_te - 1].astype(np.float32))
        acc["dates"].append(np.asarray([str(d.date()) for d in fd["dates_te"]]))
        acc["months"].append(m_te)
        acc["years"].append(fd["years_te"])
        acc["fold_id"].append(np.full(len(m_te), fi, dtype=np.int32))
        for k in model_keys:
            preds_sq[k].append(fold_sq[k])
            preds_mm[k].append(fold_mm[k])

        # Concise progress log
        a_s5 = _quick_eval_str(fd["s5_sq_te"], o_te_sq, w)
        a_f1 = _quick_eval_str(fold_sq["mme_shift_topo"], o_te_sq, w)
        extra = ""
        if not skip_neural:
            a_fm = _quick_eval_str(fold_sq["regime_film"], o_te_sq, w)
            a_xa = _quick_eval_str(fold_sq["hydrotoken_xattn"], o_te_sq, w)
            a_sp = _quick_eval_str(fold_sq["mme_super_prior"], o_te_sq, w)
            extra += f" | FiLM={a_fm:+.4f} XAttn={a_xa:+.4f} Sup={a_sp:+.4f}"
        if not skip_diffusion:
            c_hd = compute_crps_ensemble(ens_sq_list[-1], o_te_sq, w=w, fair=True)
            s_hd = compute_ssr(ens_sq_list[-1], o_te_sq, w=w)
            extra += f" | CRPS={c_hd:.4f} SSR={s_hd:.2f}"
        print(
            f"  {fold['name']:8s} (tr={diag['n_train']:3d}, te={diag['n_test']:2d}, {time.time()-tf0:5.1f}s) | "
            f"S5={a_s5:+.4f} F1={a_f1:+.4f} (w={np.round(f1['weights'],2)}){extra}"
        )
        diag["quick_dacc"] = {"raw_seas5": a_s5, "mme_shift_topo": a_f1}
        fold_diag.append(diag)

    # Concatenate & save
    save_dict = {
        "lead_time": np.int32(lead),
        "land_mask": land_mask,
        "lats": lats,
        "lons": lons,
        "fold_ids_run": np.asarray(fold_ids, dtype=np.int32),
    }
    for k, v in acc.items():
        save_dict[k] = np.concatenate(v, axis=0)
    for k in model_keys:
        save_dict[f"pred_sq__{k}"] = np.concatenate(preds_sq[k], axis=0)
        save_dict[f"pred_mm__{k}"] = np.concatenate(preds_mm[k], axis=0)
    if not skip_diffusion:
        save_dict["ens_sq__hydrodiff_v3"] = np.concatenate(ens_sq_list, axis=1)
        save_dict["ens_mm__hydrodiff_v3"] = np.concatenate(ens_mm_list, axis=1)
        save_dict["scale_te__hydrodiff_v3"] = np.concatenate(scale_te_list, axis=0)
        save_dict["eof_var_exp_folds"] = np.asarray(eof_var_exp_folds, dtype=np.float32)

    out_npz = out_dir / f"lead{lead}_oos_preds.npz"
    np.savez_compressed(out_npz, **save_dict)
    _RAW_CACHE.pop(f"lead_{lead}", None)
    elapsed = time.time() - t0_lead
    print(f"  -> Saved {out_npz} ({elapsed:.1f}s)")
    return {"lead": lead, "elapsed_sec": float(elapsed), "folds": fold_diag, "npz": str(out_npz)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HydroDiff v3 Multi-Lead (L0..L5).")
    parser.add_argument("--exp-name", type=str, default="multilead_v3")
    parser.add_argument("--leads", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--ablation-preset", type=str, default="v3_optimal", choices=list(ABLATION_PRESETS.keys()))
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n-members", type=int, default=50)
    parser.add_argument("--n-eofs-prior", type=int, default=36)
    parser.add_argument("--n-eofs-diff", type=int, default=36)
    parser.add_argument("--diff-epochs", type=int, default=180)
    parser.add_argument("--nn-epochs", type=int, default=75)
    parser.add_argument("--ddim-steps", type=int, default=28)
    parser.add_argument("--skip-neural", action="store_true")
    parser.add_argument("--skip-diffusion", action="store_true")
    parser.add_argument("--no-hetero-cal", action="store_true")
    parser.add_argument("--no-spatial-hetero", action="store_true")
    parser.add_argument("--compute-nn-oof", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = ABLATION_PRESETS[args.ablation_preset]
    out_dir = experiment_dir(args.exp_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "exp_name": args.exp_name,
        "ablation_preset": args.ablation_preset,
        "feature_cfg": cfg.to_dict(),
        "leads": args.leads,
        "folds": args.folds,
        "n_members": args.n_members,
        "skip_neural": args.skip_neural,
        "skip_diffusion": args.skip_diffusion,
        "use_hetero_cal": not args.no_hetero_cal,
        "use_spatial_hetero": not args.no_spatial_hetero,
        "compute_nn_oof": args.compute_nn_oof,
        "seed": args.seed,
        "lead_results": [],
    }
    for lead in args.leads:
        res = run_single_lead(
            lead=lead,
            out_dir=out_dir,
            cfg=cfg,
            fold_ids=args.folds,
            device=args.device,
            n_members=args.n_members,
            n_eofs_prior=args.n_eofs_prior,
            n_eofs_diff=args.n_eofs_diff,
            diff_epochs=args.diff_epochs,
            nn_epochs=args.nn_epochs,
            ddim_steps=args.ddim_steps,
            skip_neural=args.skip_neural,
            skip_diffusion=args.skip_diffusion,
            use_hetero_cal=not args.no_hetero_cal,
            use_spatial_hetero=not args.no_spatial_hetero,
            compute_nn_oof=args.compute_nn_oof,
            seed=args.seed,
        )
        summary["lead_results"].append(res)

    s_path = out_dir / "train_summary.json"
    with open(s_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved HydroDiff v3 summary: {s_path}")


if __name__ == "__main__":
    main()
