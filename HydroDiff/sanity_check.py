"""Step 1: Sanity Check & Overfitting Verification for HydroDiff (Leak-Free Pipeline).

Verifies:
1. Conditional UNet + Gaussian Diffusion training loop with channel concatenation.
2. Effective masked MSE loss calculation using leak-free raw ECMWF Lead-0 conditions.
3. Stable training convergence on paired real meteorological samples.
4. Fast deterministic DDIM reverse sampling (50 steps).
5. Accurate reconstruction with ACC >= 0.95 and exact physical scale restoration.
6. Clean output saving to <HYDRO_WORKSPACE>/results/HydroDiff/sanity_check/.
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

# Add project root to sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from HydroDiff.data.dataset import PairedDownscalingDataset
from HydroDiff.data.metrics import compute_acc, compute_rmse
from HydroDiff.data.prepare_lr_data import load_raw_paired_arrays
from HydroDiff.diffusion.gaussian_diffusion import GaussianDiffusion
from HydroDiff.models.conditional_unet import ConditionalUNet
from HydroDiff.project_paths import experiment_dir


def run_sanity_check(
    total_steps: int = 2000,
    lr: float = 5e-4,
    device_str: str = "cuda:0" if torch.cuda.is_available() else "cpu",
    spatial_crop: tuple[int, int, int, int] = (16, 80, 32, 96),  # 64x64 dense observation area
    num_samples: int = 2,
    num_timesteps: int = 100,
    ddim_steps: int = 50,
    prediction_type: str = "sample",
) -> dict:
    device = torch.device(device_str)
    print("============================================================")
    print(" HydroDiff Step 1: Sanity Check & Overfitting Verification ")
    print(f" Device: {device} | Total Steps: {total_steps} | LR: {lr}")
    print(f" Prediction Type: {prediction_type} | Timesteps T: {num_timesteps}")
    print(f" Spatial Crop: {spatial_crop} (64x64) | Samples: {num_samples}")
    print("============================================================")

    exp_dir = experiment_dir("sanity_check")
    ckpt_dir = exp_dir / "checkpoints"
    fig_dir = exp_dir / "figures"
    log_dir = exp_dir / "logs"

    print("Loading unnormalized paired raw arrays (leak-free Lead-0 condition)...")
    bundle = load_raw_paired_arrays()
    hr_raw = bundle["hr"][:num_samples]        # [N, 120, 140]
    lr_raw = bundle["lr_raw"][:num_samples]    # [N, 10, 120, 140]

    # Channel-wise Z-score strictly on the selected overfitting samples
    # (Skip monthly climatology subtraction here because num_samples=2 has 1 sample/month)
    lr_norm = np.zeros_like(lr_raw, dtype=np.float32)
    for c in range(lr_raw.shape[1]):
        mu_c = float(np.mean(lr_raw[:, c]))
        std_c = float(np.std(lr_raw[:, c]))
        lr_norm[:, c] = (lr_raw[:, c] - mu_c) / (std_c if std_c >= 1e-6 else 1.0)

    dataset = PairedDownscalingDataset(
        hr_data=hr_raw,
        lr_data=lr_norm,
        spatial_crop=spatial_crop,
        return_prior=False,
    )
    stats = dataset.get_stats()
    print(f"Dataset stats: mean={stats['mean']:.4f}, std={stats['std']:.4f}, valid_ratio={stats['valid_ratio']*100:.1f}%")

    dataloader = DataLoader(dataset, batch_size=num_samples, shuffle=False)

    model = ConditionalUNet(
        in_channels=1,
        condition_channels=10,
        out_channels=1,
        base_channels=64,
        channel_multipliers=(1, 2, 4),
        num_res_blocks=2,
        dropout=0.0,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"ConditionalUNet initialized: {total_params:,} trainable parameters.")

    diffusion = GaussianDiffusion(
        num_timesteps=num_timesteps,
        beta_schedule="cosine",
        prediction_type=prediction_type,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    print(f"\nStarting overfitting training ({total_steps} gradient steps with {prediction_type}-prediction, T={num_timesteps})...")
    loss_history = []

    model.train()
    data_iter = iter(dataloader)

    for step in range(1, total_steps + 1):
        try:
            x_0, cond, mask = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            x_0, cond, mask = next(data_iter)

        x_0 = x_0.to(device)
        cond = cond.to(device)
        mask = mask.to(device)

        optimizer.zero_grad()
        loss, _ = diffusion.compute_loss(model, x_0, cond, mask=mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        loss_history.append(loss.item())

        if step % 250 == 0 or step == 1 or step == total_steps:
            current_lr = scheduler.get_last_lr()[0]
            print(f"Step [{step:04d}/{total_steps:04d}] - Loss: {loss.item():.6f} | LR: {current_lr:.6e}")

    print(f"\nRunning DDIM reverse sampling ({ddim_steps} steps, eta=0.0)...")
    model.eval()

    sample_idx = 0
    x_0_norm, cond, mask = dataset[sample_idx]
    cond = cond.unsqueeze(0).to(device)
    mask_np = mask.squeeze().numpy()

    gen = torch.Generator(device=device).manual_seed(42)
    with torch.no_grad():
        x_recon_norm, intermediates = diffusion.ddim_sample(
            model=model,
            condition=cond,
            shape=(1, 1, 64, 64),
            num_inference_steps=ddim_steps,
            eta=0.0,
            generator=gen,
            return_intermediates=True,
        )

    x_recon_physical = dataset.denormalize(x_recon_norm.squeeze().cpu().numpy())
    x_gt_physical = dataset.denormalize(x_0_norm.squeeze().numpy())

    final_acc = compute_acc(x_recon_physical, x_gt_physical, mask_np)
    final_rmse = compute_rmse(x_recon_physical, x_gt_physical, mask_np)

    gt_mean = float(np.mean(x_gt_physical[mask_np > 0]))
    gt_std = float(np.std(x_gt_physical[mask_np > 0]))
    recon_mean = float(np.mean(x_recon_physical[mask_np > 0]))
    recon_std = float(np.std(x_recon_physical[mask_np > 0]))

    print("\n============================================================")
    print(" Overfitting & Reconstruction Verification Results ")
    print("============================================================")
    print(f" Final Loss (step {total_steps}) : {loss_history[-1]:.6f}")
    print(f" Reconstruction ACC          : {final_acc:.4f}  (Target: >= 0.95)")
    print(f" Reconstruction RMSE         : {final_rmse:.4f}")
    print(f" Ground Truth Range          : Mean={gt_mean:.4f}, Std={gt_std:.4f}")
    print(f" Reconstructed Range         : Mean={recon_mean:.4f}, Std={recon_std:.4f}")
    print(f" Amplitude Ratio (Recon/GT)  : {recon_std / gt_std:.4f}  (Target: ~1.00)")
    print("============================================================")

    ckpt_path = ckpt_dir / "sanity_check_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "total_steps": total_steps,
            "loss": loss_history[-1],
            "acc": final_acc,
            "rmse": final_rmse,
            "stats": stats,
        },
        ckpt_path,
    )
    print(f"Saved checkpoint to: {ckpt_path}")

    fig, axs = plt.subplots(1, 5, figsize=(20, 4), dpi=150)

    gt_plot = np.where(mask_np > 0, x_gt_physical, np.nan)
    im0 = axs[0].imshow(gt_plot, cmap="RdBu_r")
    axs[0].set_title(f"Ground Truth Observation\n(Mean={gt_mean:.2f}, Std={gt_std:.2f})")
    plt.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04)

    cond_ch0 = cond[0, 0].cpu().numpy()
    im1 = axs[1].imshow(cond_ch0, cmap="Blues")
    axs[1].set_title("Driving Condition (Ch 0)\n(Leak-Free Coarse Precip)")
    plt.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)

    init_noise = intermediates[0].squeeze().cpu().numpy()
    im2 = axs[2].imshow(init_noise, cmap="coolwarm")
    axs[2].set_title("Initial Pure Noise $x_T$\n(Standard Gaussian)")
    plt.colorbar(im2, ax=axs[2], fraction=0.046, pad=0.04)

    recon_plot = np.where(mask_np > 0, x_recon_physical, np.nan)
    im3 = axs[3].imshow(recon_plot, cmap="RdBu_r")
    axs[3].set_title(f"DDIM Reconstructed $\\hat{{x}}_0$\n(ACC={final_acc:.4f}, RMSE={final_rmse:.4f})")
    plt.colorbar(im3, ax=axs[3], fraction=0.046, pad=0.04)

    error_map = np.where(mask_np > 0, np.abs(x_recon_physical - x_gt_physical), np.nan)
    im4 = axs[4].imshow(error_map, cmap="Reds")
    axs[4].set_title(f"Absolute Error Map\n(Max Err={np.nanmax(error_map):.4f})")
    plt.colorbar(im4, ax=axs[4], fraction=0.046, pad=0.04)

    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    fig_path = fig_dir / "sanity_check_reconstruction.png"
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close()
    print(f"Saved reconstruction comparison figure to: {fig_path}")

    results = {
        "status": "PASSED" if final_acc >= 0.95 else "NEEDS_TUNING",
        "final_loss": loss_history[-1],
        "acc": final_acc,
        "rmse": final_rmse,
        "gt_mean": gt_mean,
        "gt_std": gt_std,
        "recon_mean": recon_mean,
        "recon_std": recon_std,
        "amplitude_ratio": recon_std / gt_std,
        "num_samples": num_samples,
        "total_steps": total_steps,
        "ddim_steps": ddim_steps,
        "num_timesteps": num_timesteps,
        "prediction_type": prediction_type,
        "max_abs_error": float(np.nanmax(error_map)),
        "ckpt_path": str(ckpt_path),
        "figure_path": str(fig_path),
    }

    log_path = log_dir / "sanity_check_metrics.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print(f"Saved metrics summary to: {log_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HydroDiff Step 1 Sanity Check")
    parser.add_argument("--total_steps", type=int, default=2000, help="Number of overfitting gradient steps")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Device")
    parser.add_argument("--num_samples", type=int, default=2, help="Number of overfitting samples")
    parser.add_argument("--num_timesteps", type=int, default=100, help="Number of diffusion timesteps")
    parser.add_argument("--ddim_steps", type=int, default=50, help="Number of DDIM sampling steps")
    parser.add_argument("--prediction_type", type=str, default="sample", choices=["sample", "epsilon"], help="Prediction type")

    args = parser.parse_args()
    run_sanity_check(
        total_steps=args.total_steps,
        lr=args.lr,
        device_str=args.device,
        num_samples=args.num_samples,
        num_timesteps=args.num_timesteps,
        ddim_steps=args.ddim_steps,
        prediction_type=args.prediction_type,
    )
