"""Multi-Member Ensemble Evaluation for HydroDiff on the Independent Test Split.

Evaluates:
1. Deterministic skill of the Ensemble Mean (ACC, RMSE, MAE, Bias, Amplitude Ratio).
2. Individual stochastic member skill distribution (ACC, RMSE, MAE, positive ratio).
3. Direct comparison against strictly leak-free baselines on the exact same test split:
   - Zero Anomaly (Climatology)
   - Raw LR Ch0 (ECMWF SEAS5 Lead-0 precipitation anomaly, train-only climatology)
   - Train OLS Prior (2-parameter OLS scaling of Raw LR Ch0 fitted on Train)
4. Spatial Ensemble Spread and Spread-Skill Ratio (SSR).
5. Multi-panel visualizations & structured JSON metrics saved to <HYDRO_WORKSPACE>/results/HydroDiff/full_run/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from HydroDiff.data.dataset import create_spatiotemporal_splits
from HydroDiff.data.metrics import compute_acc, compute_mae, compute_rmse, compute_spatial_metrics
from HydroDiff.diffusion.gaussian_diffusion import GaussianDiffusion
from HydroDiff.models.conditional_unet import ConditionalUNet
from HydroDiff.project_paths import experiment_dir
from HydroDiff.train_full import compute_split_baselines


def evaluate_ensemble_pipeline(
    checkpoint_path: str | Path | None = None,
    num_members: int = 10,
    ddim_steps: int = 25,
    eta: float = 0.5,
    batch_size: int = 8,
    device_str: str = "cuda:0" if torch.cuda.is_available() else "cpu",
) -> dict:
    device = torch.device(device_str)
    print("============================================================")
    print(" HydroDiff Step 3: Multi-Member Ensemble Test Evaluation   ")
    print(f" Device: {device} | Ensemble Members K: {num_members}")
    print(f" DDIM Steps: {ddim_steps} | Stochasticity Eta: {eta}")
    print("============================================================")

    exp_dir = experiment_dir("full_run")
    ckpt_dir = exp_dir / "checkpoints"
    fig_dir = exp_dir / "figures"
    log_dir = exp_dir / "logs"

    if checkpoint_path is None:
        checkpoint_path = ckpt_dir / "best_model.pt"
    else:
        checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = checkpoint.get("config", {})
    base_channels = cfg.get("base_channels", 32)
    prediction_type = cfg.get("prediction_type", "sample")
    num_timesteps = cfg.get("num_timesteps", 100)
    residual_mode = cfg.get("residual_mode", True)

    splits = create_spatiotemporal_splits(
        split_ratios=(0.8, 0.1, 0.1),
        pad_to=(128, 144),
        spatial_crop=None,
        clim_floor_mm=0.1,
        residual_mode=residual_mode,
        return_prior=True,
    )

    test_ds = splits["test"]
    stats = splits["stats"]
    transform = splits["transform"]
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    print(
        f"Test samples: {len(test_ds)} "
        f"({stats['test_date_range'][0]} to {stats['test_date_range'][1]}, Lead-0 downscaling)"
    )

    test_baselines = compute_split_baselines(test_ds)

    model = ConditionalUNet(
        in_channels=1,
        condition_channels=10,
        out_channels=1,
        base_channels=base_channels,
        channel_multipliers=(1, 2, 4),
        num_res_blocks=2,
        dropout=0.0,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    diffusion = GaussianDiffusion(
        num_timesteps=num_timesteps,
        beta_schedule="cosine",
        prediction_type=prediction_type,
    ).to(device)

    # Create one independent generator per ensemble member OUTSIDE the batch loop
    member_generators = [
        torch.Generator(device=device).manual_seed(42 + k * 1000) for k in range(num_members)
    ]

    print(f"\nGenerating {num_members} ensemble members per test sample...")
    all_gt_phys = []
    all_cond_first_ch = []
    all_masks = []
    all_member_phys = [[] for _ in range(num_members)]

    with torch.no_grad():
        for b_x0, b_cond, b_mask, b_prior in test_loader:
            b_size = b_x0.shape[0]
            b_cond_dev = b_cond.to(device)

            gt_p = test_ds.denormalize(b_x0, prior=b_prior)                # [B, 1, 120, 140]
            m_np = transform.unpad_tensor(b_mask).cpu().numpy()             # [B, 1, 120, 140]
            c_np = transform.unpad_tensor(b_cond)[:, :1].cpu().numpy()      # [B, 1, 120, 140]

            all_gt_phys.append(gt_p)
            all_masks.append(m_np)
            all_cond_first_ch.append(c_np)

            for k in range(num_members):
                recon_norm = diffusion.ddim_sample(
                    model=model,
                    condition=b_cond_dev,
                    shape=(b_size, 1, 128, 144),
                    num_inference_steps=ddim_steps,
                    eta=eta,
                    generator=member_generators[k],
                )
                recon_phys = test_ds.denormalize(recon_norm, prior=b_prior)  # [B, 1, 120, 140]
                all_member_phys[k].append(recon_phys)

    gt_all = np.concatenate(all_gt_phys, axis=0)         # [N_test, 1, 120, 140]
    masks_all = np.concatenate(all_masks, axis=0)        # [N_test, 1, 120, 140]
    cond_all = np.concatenate(all_cond_first_ch, axis=0) # [N_test, 1, 120, 140]
    N_test = gt_all.shape[0]

    members_stacked = np.stack([np.concatenate(m_list, axis=0) for m_list in all_member_phys], axis=0)
    ens_mean = np.mean(members_stacked, axis=0)
    ens_spread = np.std(members_stacked, axis=0, ddof=1) if num_members > 1 else np.zeros_like(ens_mean)

    ens_mean_metrics = []
    member_accs = [[] for _ in range(num_members)]
    member_rmses = [[] for _ in range(num_members)]
    member_maes = [[] for _ in range(num_members)]
    spread_list = []

    for i in range(N_test):
        m = masks_all[i, 0].astype(bool)
        t = gt_all[i, 0]
        p_mean = ens_mean[i, 0]
        s = ens_spread[i, 0]

        ens_mean_metrics.append(compute_spatial_metrics(p_mean, t, m))
        spread_list.append(float(np.mean(s[m])))

        for k in range(num_members):
            p_k = members_stacked[k, i, 0]
            member_accs[k].append(compute_acc(p_k, t, m))
            member_rmses[k].append(compute_rmse(p_k, t, m))
            member_maes[k].append(compute_mae(p_k, t, m))

    ens_mean_accs = [m["acc"] for m in ens_mean_metrics]
    ens_mean_rmses = [m["rmse"] for m in ens_mean_metrics]
    ens_mean_maes = [m["mae"] for m in ens_mean_metrics]

    mean_acc = float(np.mean(ens_mean_accs))
    mean_rmse = float(np.mean(ens_mean_rmses))
    mean_mae = float(np.mean(ens_mean_maes))
    mean_bias = float(np.mean([m["bias"] for m in ens_mean_metrics]))
    mean_amp_ratio = float(np.mean([m["amplitude_ratio"] for m in ens_mean_metrics]))
    ens_pos_ratio = float(np.mean([a > 0 for a in ens_mean_accs]))

    mean_spread = float(np.mean(spread_list))
    spread_skill_ratio = float(mean_spread / mean_rmse) if mean_rmse > 1e-6 else 0.0

    member_mean_accs = [float(np.mean(accs)) for accs in member_accs]
    avg_individual_acc = float(np.mean(member_mean_accs))
    avg_individual_rmse = float(np.mean(member_rmses))
    avg_individual_mae = float(np.mean(member_maes))
    member_pos_ratio = float(np.mean(np.array(member_accs) > 0))

    raw_base = test_baselines["raw_lr_ch0"]
    ols_base = test_baselines["train_ols_prior"]
    zero_base = test_baselines["zero_anomaly"]

    print("============================================================")
    print(f" Independent Test Split ({N_test} Months: {stats['test_date_range'][0]} to {stats['test_date_range'][1]}) ")
    print("============================================================")
    print(f" [Baseline] Zero Anomaly    : RMSE={zero_base['rmse']:.4f}, MAE={zero_base['mae']:.4f}")
    print(f" [Baseline] Raw LR Ch0      : ACC={raw_base['acc']:.4f} (Pos {raw_base['pos_acc_ratio']*100:.1f}%), RMSE={raw_base['rmse']:.4f}, MAE={raw_base['mae']:.4f}")
    print(f" [Baseline] Train OLS Prior : ACC={ols_base['acc']:.4f} (Pos {ols_base['pos_acc_ratio']*100:.1f}%), RMSE={ols_base['rmse']:.4f}, MAE={ols_base['mae']:.4f}")
    print("------------------------------------------------------------")
    print(f" HydroDiff Ensemble Mean    : ACC={mean_acc:.4f} (Std: {np.std(ens_mean_accs):.4f}, Pos {ens_pos_ratio*100:.1f}%)")
    print(f" HydroDiff Ensemble RMSE/MAE: RMSE={mean_rmse:.4f}, MAE={mean_mae:.4f}, AmpRatio={mean_amp_ratio:.4f}")
    print(f" HydroDiff Single Member Avg: ACC={avg_individual_acc:.4f} (Range: {min(member_mean_accs):.4f}-{max(member_mean_accs):.4f}, Pos {member_pos_ratio*100:.1f}%)")
    print(f" HydroDiff Single RMSE/MAE  : RMSE={avg_individual_rmse:.4f}, MAE={avg_individual_mae:.4f}")
    print(f" Average Ensemble Spread    : {mean_spread:.4f} | SSR = {spread_skill_ratio:.4f}")
    print(f" Ensemble Gain over Members : +{(mean_acc - avg_individual_acc):.4f} ACC")
    print(f" Skill Delta vs Raw LR Ch0  : {(mean_acc - raw_base['acc']):+.4f} ACC | {(mean_rmse - raw_base['rmse']):+.4f} RMSE")
    print("============================================================")

    best_acc_idx = int(np.argmax(ens_mean_accs))
    median_acc = float(np.median(ens_mean_accs))
    median_acc_idx = int(np.argmin(np.abs(np.array(ens_mean_accs) - median_acc)))

    vis_cases = [
        ("ensemble_evaluation.png", best_acc_idx, f"High-Skill Case (Sample {best_acc_idx})"),
        ("ensemble_evaluation_typical.png", median_acc_idx, f"Typical Median-Skill Case (Sample {median_acc_idx})"),
    ]

    saved_figs = []
    for filename, vis_idx, case_title in vis_cases:
        t_vis = np.where(masks_all[vis_idx, 0] > 0, gt_all[vis_idx, 0], np.nan)
        c_vis = cond_all[vis_idx, 0]
        m_vis = np.where(masks_all[vis_idx, 0] > 0, ens_mean[vis_idx, 0], np.nan)
        err_vis = np.where(masks_all[vis_idx, 0] > 0, np.abs(ens_mean[vis_idx, 0] - gt_all[vis_idx, 0]), np.nan)
        spd_vis = np.where(masks_all[vis_idx, 0] > 0, ens_spread[vis_idx, 0], np.nan)

        fig, axs = plt.subplots(2, 5, figsize=(22, 9), dpi=160)
        fig.suptitle(f"HydroDiff Test Set Ensemble Evaluation - {case_title}", fontsize=16, y=0.98)

        im0 = axs[0, 0].imshow(t_vis, cmap="RdBu_r")
        axs[0, 0].set_title(f"Ground Truth Observation\n(Test Sample {vis_idx})", fontsize=12)
        plt.colorbar(im0, ax=axs[0, 0], fraction=0.046, pad=0.04)

        im1 = axs[0, 1].imshow(c_vis, cmap="Blues")
        axs[0, 1].set_title("Driving Condition (Ch 0)\n(Leak-Free Coarse Precip)", fontsize=12)
        plt.colorbar(im1, ax=axs[0, 1], fraction=0.046, pad=0.04)

        im2 = axs[0, 2].imshow(m_vis, cmap="RdBu_r")
        s_acc = ens_mean_accs[vis_idx]
        s_rmse = ens_mean_rmses[vis_idx]
        axs[0, 2].set_title(f"Ensemble Mean (K={num_members})\n(ACC={s_acc:.4f}, RMSE={s_rmse:.4f})", fontsize=12)
        plt.colorbar(im2, ax=axs[0, 2], fraction=0.046, pad=0.04)

        im3 = axs[0, 3].imshow(err_vis, cmap="YlOrRd")
        axs[0, 3].set_title("Absolute Error Map\n|Ens Mean - GT|", fontsize=12)
        plt.colorbar(im3, ax=axs[0, 3], fraction=0.046, pad=0.04)

        im4 = axs[0, 4].imshow(spd_vis, cmap="Purples")
        axs[0, 4].set_title("Ensemble Spread $\\sigma_K$\n(Uncertainty)", fontsize=12)
        plt.colorbar(im4, ax=axs[0, 4], fraction=0.046, pad=0.04)

        for k in range(min(5, num_members)):
            m_k = np.where(masks_all[vis_idx, 0] > 0, members_stacked[k, vis_idx, 0], np.nan)
            im_k = axs[1, k].imshow(m_k, cmap="RdBu_r")
            k_acc = member_accs[k][vis_idx]
            axs[1, k].set_title(f"Ensemble Member {k+1}\n(ACC={k_acc:.4f})", fontsize=12)
            plt.colorbar(im_k, ax=axs[1, k], fraction=0.046, pad=0.04)

        for row in axs:
            for ax in row:
                ax.set_xticks([])
                ax.set_yticks([])

        plt.tight_layout()
        fig_path = fig_dir / filename
        plt.savefig(fig_path, bbox_inches="tight")
        plt.close()
        saved_figs.append(str(fig_path))
        print(f"Saved ensemble visualization figure to: {fig_path}")

    results = {
        "status": "COMPLETED",
        "residual_mode": residual_mode,
        "lead_time": 0,
        "test_date_range": stats["test_date_range"],
        "num_test_samples": N_test,
        "num_members": num_members,
        "ddim_steps": ddim_steps,
        "eta": eta,
        "ensemble_mean_acc": mean_acc,
        "ensemble_mean_acc_std": float(np.std(ens_mean_accs)),
        "ensemble_mean_pos_acc_ratio": ens_pos_ratio,
        "ensemble_mean_rmse": mean_rmse,
        "ensemble_mean_mae": mean_mae,
        "ensemble_mean_bias": mean_bias,
        "ensemble_mean_amplitude_ratio": mean_amp_ratio,
        "average_member_acc": avg_individual_acc,
        "member_acc_range": [min(member_mean_accs), max(member_mean_accs)],
        "average_member_pos_acc_ratio": member_pos_ratio,
        "average_member_rmse": avg_individual_rmse,
        "average_member_mae": avg_individual_mae,
        "ensemble_gain_acc": mean_acc - avg_individual_acc,
        "ensemble_spread_mean": mean_spread,
        "spread_skill_ratio": spread_skill_ratio,
        "test_baselines": test_baselines,
        "skill_delta_vs_raw_lr_acc": mean_acc - raw_base["acc"],
        "skill_delta_vs_raw_lr_rmse": mean_rmse - raw_base["rmse"],
        "skill_delta_vs_ols_prior_acc": mean_acc - ols_base["acc"],
        "skill_delta_vs_ols_prior_rmse": mean_rmse - ols_base["rmse"],
        "best_sample_idx": best_acc_idx,
        "best_sample_acc": float(ens_mean_accs[best_acc_idx]),
        "best_sample_rmse": float(ens_mean_rmses[best_acc_idx]),
        "best_sample_member_accs": [float(member_accs[k][best_acc_idx]) for k in range(min(5, num_members))],
        "median_sample_idx": median_acc_idx,
        "median_sample_acc": float(ens_mean_accs[median_acc_idx]),
        "median_sample_rmse": float(ens_mean_rmses[median_acc_idx]),
        "median_sample_member_accs": [float(member_accs[k][median_acc_idx]) for k in range(min(5, num_members))],
        "figure_paths": saved_figs,
        "checkpoint_evaluated": str(checkpoint_path),
    }

    json_path = log_dir / "test_ensemble_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print(f"Saved test ensemble metrics to: {json_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HydroDiff Multi-Member Ensemble Test Evaluation")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint (default: best_model.pt)")
    parser.add_argument("--members", type=int, default=10, help="Number of ensemble members K")
    parser.add_argument("--ddim_steps", type=int, default=25, help="Number of DDIM steps")
    parser.add_argument("--eta", type=float, default=0.5, help="DDIM stochasticity parameter")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Device")

    args = parser.parse_args()
    evaluate_ensemble_pipeline(
        checkpoint_path=args.checkpoint,
        num_members=args.members,
        ddim_steps=args.ddim_steps,
        eta=args.eta,
        batch_size=args.batch_size,
        device_str=args.device,
    )
