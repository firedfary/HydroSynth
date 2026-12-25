"""Gaussian Diffusion Engine for Conditional Downscaling & EOF Residual Diffusion.

Implements:
- Cosine and linear beta schedules (Nichol & Dhariwal 2021).
- Closed-form forward diffusion q(x_t | x_0).
- Masked training loss for ``epsilon``, ``sample`` (x_0), or ``v`` prediction.
- Fixed DDIM reverse sampling (Song et al. 2020) using ``np.linspace`` so
  ``t = T - 1`` and ``t = 0`` are always covered.
- Optional ``clip_x0`` for stability in EOF / normalized precipitation spaces.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def betas_for_alpha_bar(num_diffusion_timesteps: int, max_beta: float = 0.999) -> torch.Tensor:
    """Discretize cosine alpha_bar schedule from t = [0, 1]."""
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        alpha_bar_t1 = math.cos((t1 + 0.008) / 1.008 * math.pi / 2) ** 2
        alpha_bar_t2 = math.cos((t2 + 0.008) / 1.008 * math.pi / 2) ** 2
        beta = min(1.0 - alpha_bar_t2 / alpha_bar_t1, max_beta)
        betas.append(beta)
    return torch.tensor(betas, dtype=torch.float32)


def extract(
    tensor: torch.Tensor,
    timesteps: torch.Tensor,
    broadcast_shape: Tuple[int, ...],
) -> torch.Tensor:
    """Extract coefficients at specified timesteps and reshape for broadcasting."""
    res = tensor.to(timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res.unsqueeze(-1)
    return res


def build_ddim_timesteps(num_timesteps: int, num_inference_steps: int) -> list[int]:
    """Return strictly decreasing unique DDIM timesteps ALWAYS covering T-1 and 0."""
    steps = max(1, min(int(num_inference_steps), int(num_timesteps)))
    raw = np.linspace(0, num_timesteps - 1, steps).round().astype(np.int64)
    uniq = np.unique(raw)[::-1]
    return [int(t) for t in uniq]


class GaussianDiffusion(nn.Module):
    """Gaussian Diffusion process wrapper for training and sampling."""

    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_schedule: str = "cosine",
        prediction_type: str = "epsilon",
    ):
        super().__init__()
        self.num_timesteps = int(num_timesteps)
        self.prediction_type = prediction_type

        if prediction_type not in ("epsilon", "sample", "v"):
            raise ValueError(f"Unknown prediction_type: {prediction_type}")

        if beta_schedule == "cosine":
            betas = betas_for_alpha_bar(self.num_timesteps)
        elif beta_schedule == "linear":
            betas = torch.linspace(1e-4, 0.02, self.num_timesteps, dtype=torch.float32)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1.0))

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer(
            "posterior_log_variance_clipped",
            torch.log(torch.clamp(posterior_variance, min=1e-20)),
        )

    def q_sample(
        self,
        x_0: torch.Tensor,
        timesteps: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward diffusion q(x_t | x_0): diffuse target to timestep t."""
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_alpha_bar = extract(self.sqrt_alphas_cumprod, timesteps, x_0.shape)
        sqrt_one_minus_alpha_bar = extract(self.sqrt_one_minus_alphas_cumprod, timesteps, x_0.shape)
        return sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise

    def get_v(self, x_0: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """Compute velocity target v = sqrt(alpha_bar) * eps - sqrt(1 - alpha_bar) * x_0."""
        sqrt_alpha_bar = extract(self.sqrt_alphas_cumprod, timesteps, x_0.shape)
        sqrt_one_minus_alpha_bar = extract(self.sqrt_one_minus_alphas_cumprod, timesteps, x_0.shape)
        return sqrt_alpha_bar * noise - sqrt_one_minus_alpha_bar * x_0

    def compute_loss(
        self,
        model: nn.Module,
        x_0: torch.Tensor,
        condition: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute masked diffusion training loss for epsilon, sample, or v prediction."""
        batch_size = x_0.shape[0]
        timesteps = torch.randint(0, self.num_timesteps, (batch_size,), device=x_0.device).long()
        noise = torch.randn_like(x_0)
        x_t = self.q_sample(x_0=x_0, timesteps=timesteps, noise=noise)

        model_out = model(x_t, timesteps, condition)

        if self.prediction_type == "epsilon":
            target = noise
        elif self.prediction_type == "sample":
            target = x_0
        elif self.prediction_type == "v":
            target = self.get_v(x_0, noise, timesteps)
        else:
            raise NotImplementedError(f"Prediction type {self.prediction_type} not supported")

        loss_raw = (model_out - target) ** 2

        if sample_weights is not None:
            w = sample_weights.float().to(x_0.device)
            while len(w.shape) < len(loss_raw.shape):
                w = w.unsqueeze(-1)
            loss_raw = loss_raw * w

        if mask is not None:
            mask_expanded = mask.float().expand_as(loss_raw)
            loss = (loss_raw * mask_expanded).sum() / (mask_expanded.sum() + 1e-8)
        else:
            loss = loss_raw.mean()

        metrics = {
            "loss": float(loss.item()),
            "pred_mean": float(model_out.mean().item()),
            "pred_std": float(model_out.std().item()),
        }
        return loss, metrics

    @torch.no_grad()
    def predict_x0_from_eps(
        self,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        """Invert diffusion equation: x_0 = (x_t - sqrt(1 - alpha_bar) * eps) / sqrt(alpha_bar)."""
        sqrt_recip_alpha = extract(self.sqrt_recip_alphas_cumprod, timesteps, x_t.shape)
        sqrt_recipm1_alpha = extract(self.sqrt_recipm1_alphas_cumprod, timesteps, x_t.shape)
        return sqrt_recip_alpha * x_t - sqrt_recipm1_alpha * eps

    def _model_out_to_x0_eps(
        self,
        model_out: torch.Tensor,
        x_t: torch.Tensor,
        alpha_bar_t: torch.Tensor,
        clip_x0: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sqrt_ab = torch.sqrt(torch.clamp(alpha_bar_t, min=1e-8))
        sqrt_1m_ab = torch.sqrt(torch.clamp(1.0 - alpha_bar_t, min=1e-8))

        if self.prediction_type == "epsilon":
            eps_pred = model_out
            pred_x0 = (x_t - sqrt_1m_ab * eps_pred) / sqrt_ab
            if clip_x0 is not None:
                pred_x0 = torch.clamp(pred_x0, -clip_x0, clip_x0)
                eps_pred = (x_t - sqrt_ab * pred_x0) / sqrt_1m_ab
        elif self.prediction_type == "sample":
            pred_x0 = model_out
            if clip_x0 is not None:
                pred_x0 = torch.clamp(pred_x0, -clip_x0, clip_x0)
            eps_pred = (x_t - sqrt_ab * pred_x0) / sqrt_1m_ab
        elif self.prediction_type == "v":
            pred_x0 = sqrt_ab * x_t - sqrt_1m_ab * model_out
            eps_pred = sqrt_ab * model_out + sqrt_1m_ab * x_t
            if clip_x0 is not None:
                pred_x0 = torch.clamp(pred_x0, -clip_x0, clip_x0)
                eps_pred = (x_t - sqrt_ab * pred_x0) / sqrt_1m_ab
        else:
            raise NotImplementedError(f"Prediction type {self.prediction_type} not supported")

        return pred_x0, eps_pred

    @torch.no_grad()
    def ddim_sample(
        self,
        model: nn.Module,
        condition: torch.Tensor,
        shape: Tuple[int, ...],
        num_inference_steps: int = 50,
        eta: float = 0.0,
        generator: Optional[torch.Generator] = None,
        return_intermediates: bool = False,
        clip_x0: Optional[float] = None,
        noise_scale: float = 1.0,
    ) -> torch.Tensor | Tuple[torch.Tensor, list]:
        """Fast DDIM reverse sampling covering t = T-1 down to t = 0."""
        device = condition.device
        batch_size = shape[0]

        timesteps = build_ddim_timesteps(self.num_timesteps, num_inference_steps)

        x_t = torch.randn(shape, generator=generator, device=device).float() * float(noise_scale)
        intermediates = [x_t.clone()]

        for i, t_idx in enumerate(timesteps):
            t = torch.full((batch_size,), t_idx, device=device, dtype=torch.long)
            prev_t_idx = timesteps[i + 1] if i + 1 < len(timesteps) else -1
            prev_t = (
                torch.full((batch_size,), prev_t_idx, device=device, dtype=torch.long)
                if prev_t_idx >= 0
                else None
            )

            model_out = model(x_t, t, condition)
            alpha_bar_t = extract(self.alphas_cumprod, t, x_t.shape)
            alpha_bar_prev = (
                extract(self.alphas_cumprod, prev_t, x_t.shape)
                if prev_t is not None
                else torch.ones_like(alpha_bar_t)
            )

            pred_x0, eps_pred = self._model_out_to_x0_eps(
                model_out=model_out,
                x_t=x_t,
                alpha_bar_t=alpha_bar_t,
                clip_x0=clip_x0,
            )

            if prev_t_idx < 0:
                x_t = pred_x0
            else:
                sigma = eta * torch.sqrt(
                    torch.clamp(
                        (1.0 - alpha_bar_prev)
                        / torch.clamp(1.0 - alpha_bar_t, min=1e-8)
                        * (1.0 - alpha_bar_t / torch.clamp(alpha_bar_prev, min=1e-8)),
                        min=0.0,
                    )
                )
                pred_dir = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma ** 2, min=0.0)) * eps_pred
                noise = (
                    torch.randn(x_t.shape, generator=generator, device=device)
                    if eta > 0
                    else 0.0
                )
                x_t = torch.sqrt(alpha_bar_prev) * pred_x0 + pred_dir + sigma * noise

            if return_intermediates:
                intermediates.append(x_t.clone())

        if return_intermediates:
            return x_t, intermediates
        return x_t

    @torch.no_grad()
    def ddim_sample_v(
        self,
        model: nn.Module,
        condition: torch.Tensor,
        shape: Tuple[int, ...],
        num_inference_steps: int = 50,
        eta: float = 0.0,
        generator: Optional[torch.Generator] = None,
        clip_x0: Optional[float] = 6.0,
        noise_scale: float = 1.0,
    ) -> torch.Tensor:
        """Convenience wrapper for DDIM sampling when using v-prediction or sample-prediction."""
        return self.ddim_sample(
            model=model,
            condition=condition,
            shape=shape,
            num_inference_steps=num_inference_steps,
            eta=eta,
            generator=generator,
            return_intermediates=False,
            clip_x0=clip_x0,
            noise_scale=noise_scale,
        )
