"""Step 2: Spatiotemporal Data Partitioning, Leakage Perturbation Audit, and Pipeline Verification.

Verifies:
1. Temporal split integrity (train/val/test) avoiding cross-year data leakage.
2. True end-to-end normalization & climatology leakage audit (both HR and all 10 LR channels
   computed strictly on Train, verified via an active future-perturbation invariance test).
3. Full-domain spatial transform: (120, 140) -> (128, 144) padding and unpadding round-trip.
4. Exact physical denormalize round-trip (target + coarse prior == ground-truth HR).
5. Forward diffusion loss pass and reverse DDIM sampling on the full padded grid.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from HydroDiff.data.dataset import (
    create_spatiotemporal_splits,
    fit_train_linear_prior,
    fit_train_lr_preprocessor,
    transform_lr_with_stats,
)
from HydroDiff.data.metrics import compute_spatial_metrics
from HydroDiff.data.prepare_lr_data import load_raw_paired_arrays
from HydroDiff.diffusion.gaussian_diffusion import GaussianDiffusion
from HydroDiff.models.conditional_unet import ConditionalUNet
from HydroDiff.project_paths import experiment_dir


def run_step2_verification(device_str: str = "cuda:0" if torch.cuda.is_available() else "cpu") -> dict:
    device = torch.device(device_str)
    print("============================================================")
    print(" HydroDiff Step 2: Leak-Free Spatiotemporal Pipeline Audit ")
    print(f" Device: {device}")
    print("============================================================")

    exp_dir = experiment_dir("pipeline_verification")
    log_dir = exp_dir / "logs"

    # 1. Temporal Splits & Spatial Padding
    print("\n[1/6] Creating temporal splits with full-domain padding (120, 140) -> (128, 144)...")
    split_bundle = create_spatiotemporal_splits(
        split_ratios=(0.8, 0.1, 0.1),
        pad_to=(128, 144),
        spatial_crop=None,
        residual_mode=True,
        return_prior=True,
    )

    train_ds = split_bundle["train"]
    val_ds = split_bundle["val"]
    test_ds = split_bundle["test"]
    stats = split_bundle["stats"]
    transform = split_bundle["transform"]
    lr_stats = split_bundle["lr_stats"]

    print(f"Total samples: {stats['n_total']}")
    print(f"  Train samples: {stats['n_train']} (indices {stats['train_indices'][0]}..{stats['train_indices'][1]}, {stats['train_date_range'][0]}..{stats['train_date_range'][1]})")
    print(f"  Val samples:   {stats['n_val']} (indices {stats['val_indices'][0]}..{stats['val_indices'][1]}, {stats['val_date_range'][0]}..{stats['val_date_range'][1]})")
    print(f"  Test samples:  {stats['n_test']} (indices {stats['test_indices'][0]}..{stats['test_indices'][1]}, {stats['test_date_range'][0]}..{stats['test_date_range'][1]})")
    print(f"Residual Target Normalizer (Train-Only): Mean={stats['train_mean']:.4f}, Std={stats['train_std']:.4f}")
    print(f"Coarse OLS Prior (Train-Only): slope={stats['prior_ols_slope']:.4f}, intercept={stats['prior_ols_intercept']:.4f}")

    assert stats["train_indices"][1] < stats["val_indices"][0], "Train and Val overlap!"
    assert stats["val_indices"][1] < stats["test_indices"][0], "Val and Test overlap!"

    # 2. Active Future-Perturbation Invariance Audit (proves zero Val/Test leakage in LR & HR)
    print("\n[2/6] Running active future-perturbation invariance audit...")
    raw_bundle = load_raw_paired_arrays()
    n_train = stats["n_train"]
    lr_perturbed = raw_bundle["lr_raw"].copy()
    hr_perturbed = raw_bundle["hr"].copy()
    # Inject extreme values into Val & Test splits only
    lr_perturbed[n_train:] = lr_perturbed[n_train:] * 10.0 + 9999.0
    hr_perturbed[n_train:] = hr_perturbed[n_train:] * 10.0 - 500.0

    lr_stats_pert = fit_train_lr_preprocessor(
        lr_raw_train=lr_perturbed[:n_train],
        months_train=raw_bundle["months"][:n_train],
        clim_floor_mm=0.1,
    )
    _, lr_tp_anom_pert = transform_lr_with_stats(lr_perturbed, raw_bundle["months"], lr_stats_pert)
    slope_pert, intercept_pert = fit_train_linear_prior(lr_tp_anom_pert[:n_train], hr_perturbed[:n_train])

    assert np.allclose(lr_stats["monthly_clim"], lr_stats_pert["monthly_clim"], atol=1e-6), "LR climatology leaked Val/Test!"
    assert np.allclose(lr_stats["lr_mean"], lr_stats_pert["lr_mean"], atol=1e-6), "LR mean leaked Val/Test!"
    assert np.allclose(lr_stats["lr_std"], lr_stats_pert["lr_std"], atol=1e-6), "LR std leaked Val/Test!"
    assert abs(slope_pert - stats["prior_ols_slope"]) < 1e-6, "OLS prior slope leaked Val/Test!"
    assert abs(intercept_pert - stats["prior_ols_intercept"]) < 1e-6, "OLS prior intercept leaked Val/Test!"

    # Also verify Train LR Z-score has mean ~ 0 and std ~ 1 across all 10 channels
    train_lr_unpadded = transform.unpad_tensor(train_ds.lr_tensor).numpy()
    for c in range(10):
        ch_mean = float(train_lr_unpadded[:, c].mean())
        ch_std = float(train_lr_unpadded[:, c].std())
        assert abs(ch_mean) < 1e-4, f"LR channel {c} train mean not zero: {ch_mean}"
        assert abs(ch_std - 1.0) < 1e-3, f"LR channel {c} train std not one: {ch_std}"
    print("Leakage perturbation audit PASSED: 0.0 difference under extreme Val/Test perturbation.")

    # 3. Verify Spatial Padding, Unpadding, and Physical Denormalize Round-trip
    print("\n[3/6] Auditing spatial padding, mask isolation, and denormalize round-trip...")
    x0_train, cond_train, mask_train, prior_train = train_ds[0]
    assert x0_train.shape == (1, 128, 144)
    assert cond_train.shape == (10, 128, 144)
    assert mask_train.shape == (1, 128, 144)
    assert prior_train.shape == (1, 128, 144)

    padded_mask_np = mask_train.squeeze().numpy()
    assert padded_mask_np[:4, :].sum() == 0, "Top padding contains non-zero mask!"
    assert padded_mask_np[-4:, :].sum() == 0, "Bottom padding contains non-zero mask!"
    assert padded_mask_np[:, :2].sum() == 0, "Left padding contains non-zero mask!"
    assert padded_mask_np[:, -2:].sum() == 0, "Right padding contains non-zero mask!"

    # Verify exact HR round-trip on Test split
    test_idx0 = stats["test_indices"][0]
    t_x0, _, t_mask, t_prior = test_ds[0]
    rec_hr = test_ds.denormalize(t_x0.unsqueeze(0), prior=t_prior.unsqueeze(0))[0, 0]
    m0 = transform.unpad_tensor(t_mask).numpy()[0].astype(bool)
    roundtrip_err = float(np.max(np.abs(rec_hr[m0] - raw_bundle["hr"][test_idx0][m0])))
    assert roundtrip_err < 1e-5, f"Denormalize round-trip error too large: {roundtrip_err}"
    print(f"Spatial & round-trip audit PASSED: padded borders=0, test HR round-trip max error={roundtrip_err:.2e}.")

    # 4. DataLoaders Verification
    print("\n[4/6] Testing PyTorch DataLoaders (batch_size=8)...")
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, drop_last=True)
    b_x0, b_cond, b_mask, b_prior = next(iter(train_loader))
    print(f"  b_x0: {b_x0.shape}, b_cond: {b_cond.shape}, b_mask: {b_mask.shape}, b_prior: {b_prior.shape}")

    # 5. UNet & Diffusion Forward Pass on Full Grid (128, 144)
    print("\n[5/6] Testing UNet & Diffusion forward loss on full padded grid...")
    model = ConditionalUNet(
        in_channels=1,
        condition_channels=10,
        out_channels=1,
        base_channels=32,
        channel_multipliers=(1, 2, 4),
        num_res_blocks=2,
    ).to(device)

    diffusion = GaussianDiffusion(
        num_timesteps=100,
        beta_schedule="cosine",
        prediction_type="sample",
    ).to(device)

    loss, _ = diffusion.compute_loss(model, b_x0.to(device), b_cond.to(device), mask=b_mask.to(device))
    print(f"Forward pass successful! Computed masked Loss: {loss.item():.6f}")

    # 6. DDIM Reverse Sampling & Metrics Evaluation on Full Grid
    print("\n[6/6] Testing DDIM reverse sampling & residual reconstruction on Full Grid...")
    gen = torch.Generator(device=device).manual_seed(42)
    with torch.no_grad():
        recon_norm = diffusion.ddim_sample(
            model=model,
            condition=b_cond[:2].to(device),
            shape=(2, 1, 128, 144),
            num_inference_steps=5,
            eta=0.0,
            generator=gen,
        )

    recon_physical = train_ds.denormalize(recon_norm, prior=b_prior[:2])
    gt_physical = train_ds.denormalize(b_x0[:2], prior=b_prior[:2])
    eval_mask = transform.unpad_tensor(b_mask[:2]).cpu().numpy()

    assert recon_physical.shape == (2, 1, 120, 140)
    sample_metrics = compute_spatial_metrics(
        pred=recon_physical[0, 0],
        target=gt_physical[0, 0],
        mask=eval_mask[0, 0],
    )
    print("Evaluation metrics computed successfully on (120, 140) original grid:")
    for k, v in sample_metrics.items():
        print(f"  {k:16s}: {v:.4f}")

    audit_results = {
        "status": "PASSED",
        "leakage_perturbation_audit": "PASSED",
        "roundtrip_max_error": roundtrip_err,
        "n_total": stats["n_total"],
        "n_train": stats["n_train"],
        "n_val": stats["n_val"],
        "n_test": stats["n_test"],
        "train_date_range": stats["train_date_range"],
        "val_date_range": stats["val_date_range"],
        "test_date_range": stats["test_date_range"],
        "train_mean": stats["train_mean"],
        "train_std": stats["train_std"],
        "prior_ols_slope": stats["prior_ols_slope"],
        "prior_ols_intercept": stats["prior_ols_intercept"],
        "orig_shape": stats["orig_shape"],
        "padded_shape": stats["target_shape"],
        "forward_loss_test": loss.item(),
        "sample_metrics": sample_metrics,
    }

    report_path = log_dir / "step2_pipeline_verification.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=4)
    print(f"\nStep 2 Pipeline Verification saved to: {report_path}")
    print("============================================================")
    print(" Step 2 Verification PASSED: Zero Leakage Verified!         ")
    print("============================================================")

    return audit_results


if __name__ == "__main__":
    run_step2_verification()
