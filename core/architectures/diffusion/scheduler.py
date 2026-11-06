from typing import Optional

import math

import torch
from torch import nn


class DiffusionNoiseScheduler(nn.Module):
    """
    DDPM noise scheduler supporting linear and cosine schedules.

    The scheduler implements the forward diffusion process:

        x_t = sqrt(alpha_bar_t) * x_0
              + sqrt(1 - alpha_bar_t) * noise

    Input tensors may have any shape beginning with a batch dimension.
    """

    SUPPORTED_SCHEDULES = {"linear", "cosine"}

    def __init__(
        self,
        num_timesteps: int = 1000,
        schedule: str = "linear",
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        cosine_offset: float = 0.008,
    ):
        super().__init__()

        if (
            isinstance(num_timesteps, bool)
            or not isinstance(num_timesteps, int)
            or num_timesteps < 2
        ):
            raise ValueError(
                "num_timesteps must be an integer of at least 2."
            )

        if not isinstance(schedule, str):
            raise ValueError("schedule must be a string.")

        schedule = schedule.strip().lower()

        if schedule not in self.SUPPORTED_SCHEDULES:
            raise ValueError(
                f"Unsupported schedule '{schedule}'. "
                f"Choose from {sorted(self.SUPPORTED_SCHEDULES)}."
            )

        if (
            isinstance(beta_start, bool)
            or not isinstance(beta_start, (int, float))
            or not math.isfinite(beta_start)
            or not 0.0 < beta_start < 1.0
        ):
            raise ValueError("beta_start must be between 0 and 1.")

        if (
            isinstance(beta_end, bool)
            or not isinstance(beta_end, (int, float))
            or not math.isfinite(beta_end)
            or not 0.0 < beta_end < 1.0
        ):
            raise ValueError("beta_end must be between 0 and 1.")

        if beta_start >= beta_end:
            raise ValueError("beta_start must be smaller than beta_end.")

        if (
            isinstance(cosine_offset, bool)
            or not isinstance(cosine_offset, (int, float))
            or not math.isfinite(cosine_offset)
            or cosine_offset < 0.0
        ):
            raise ValueError(
                "cosine_offset must be a finite non-negative number."
            )

        self.num_timesteps = num_timesteps
        self.schedule = schedule

        if schedule == "linear":
            betas = torch.linspace(
                float(beta_start),
                float(beta_end),
                num_timesteps,
                dtype=torch.float32,
            )
        else:
            steps = torch.arange(
                num_timesteps + 1,
                dtype=torch.float64,
            )

            normalized_time = steps / num_timesteps

            angles = (
                (normalized_time + float(cosine_offset))
                / (1.0 + float(cosine_offset))
            ) * (math.pi / 2.0)

            alpha_bar = torch.cos(angles).square()
            alpha_bar = alpha_bar / alpha_bar[0]

            betas = 1.0 - (
                alpha_bar[1:] / alpha_bar[:-1]
            )

            betas = betas.clamp(min=1e-8, max=0.999)
            betas = betas.float()

        alphas = 1.0 - betas
        alpha_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_cumprod", alpha_cumprod)

        self.register_buffer(
            "sqrt_alpha_cumprod",
            torch.sqrt(alpha_cumprod),
        )

        self.register_buffer(
            "sqrt_one_minus_alpha_cumprod",
            torch.sqrt(1.0 - alpha_cumprod),
        )

        self.register_buffer(
            "sqrt_recip_alphas",
            torch.rsqrt(alphas),
        )

        previous_alpha_cumprod = torch.cat([
            torch.ones(1, dtype=alpha_cumprod.dtype),
            alpha_cumprod[:-1],
        ])

        self.register_buffer(
            "previous_alpha_cumprod",
            previous_alpha_cumprod,
        )

        posterior_variance = (
            betas
            * (1.0 - previous_alpha_cumprod)
            / (1.0 - alpha_cumprod)
        )

        self.register_buffer(
            "posterior_variance",
            posterior_variance.clamp(min=0.0),
        )

    def _validate_timesteps(
        self,
        timesteps: torch.Tensor,
        batch_size: int,
    ) -> None:
        if not isinstance(timesteps, torch.Tensor):
            raise TypeError("timesteps must be a PyTorch tensor.")

        if timesteps.ndim != 1:
            raise ValueError(
                "timesteps must have shape [batch]."
            )

        if timesteps.shape[0] != batch_size:
            raise ValueError(
                "timesteps batch size must match the input batch size."
            )

        if timesteps.dtype not in (torch.int32, torch.int64):
            raise TypeError(
                "timesteps must use int32 or int64."
            )

        if timesteps.numel() == 0:
            raise ValueError("timesteps cannot be empty.")

        if torch.any(timesteps < 0) or torch.any(
            timesteps >= self.num_timesteps
        ):
            raise ValueError(
                "Timestep is outside the configured diffusion range."
            )

    def extract(
        self,
        coefficients: torch.Tensor,
        timesteps: torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract one coefficient per batch element and reshape it
        for broadcasting over the reference tensor.
        """

        if not isinstance(reference, torch.Tensor):
            raise TypeError("reference must be a PyTorch tensor.")

        if reference.ndim < 1 or reference.shape[0] == 0:
            raise ValueError(
                "reference must have a non-empty batch dimension."
            )

        self._validate_timesteps(
            timesteps,
            batch_size=reference.shape[0],
        )

        values = coefficients.to(device=reference.device)

        selected = values.index_select(
            0,
            timesteps.to(device=reference.device, dtype=torch.long),
        )

        shape = (reference.shape[0],) + (1,) * (reference.ndim - 1)

        return selected.reshape(shape).to(dtype=reference.dtype)

    def add_noise(
        self,
        clean_samples: torch.Tensor,
        timesteps: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply the forward diffusion process.

        Returns:
            noisy_samples: The original samples with noise added.
            noise: The actual noise used in the operation.
        """

        if not isinstance(clean_samples, torch.Tensor):
            raise TypeError("clean_samples must be a PyTorch tensor.")

        if not clean_samples.is_floating_point():
            raise TypeError("clean_samples must use a floating-point dtype.")

        if clean_samples.ndim < 2:
            raise ValueError(
                "clean_samples must have at least two dimensions."
            )

        if clean_samples.shape[0] == 0:
            raise ValueError("clean_samples cannot have an empty batch.")

        if clean_samples.numel() == 0:
            raise ValueError("clean_samples cannot be empty.")

        self._validate_timesteps(
            timesteps,
            batch_size=clean_samples.shape[0],
        )

        if noise is None:
            noise = torch.randn(
                clean_samples.shape,
                device=clean_samples.device,
                dtype=clean_samples.dtype,
                generator=generator,
            )
        else:
            if not isinstance(noise, torch.Tensor):
                raise TypeError("noise must be a PyTorch tensor.")

            if noise.shape != clean_samples.shape:
                raise ValueError(
                    "noise must have exactly the same shape as clean_samples."
                )

            if noise.device != clean_samples.device:
                raise ValueError(
                    "noise and clean_samples must be on the same device."
                )

            if not noise.is_floating_point():
                raise TypeError("noise must be floating point.")

            if noise.dtype != clean_samples.dtype:
                raise ValueError(
                    "noise and clean_samples must have the same dtype."
                )

        signal_scale = self.extract(
            self.sqrt_alpha_cumprod,
            timesteps,
            clean_samples,
        )

        noise_scale = self.extract(
            self.sqrt_one_minus_alpha_cumprod,
            timesteps,
            clean_samples,
        )

        noisy_samples = (
            signal_scale * clean_samples
            + noise_scale * noise
        )

        return noisy_samples, noise

    def sample_timesteps(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Sample independent random timesteps for a batch."""

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer.")

        return torch.randint(
            low=0,
            high=self.num_timesteps,
            size=(batch_size,),
            device=device,
            generator=generator,
        )
