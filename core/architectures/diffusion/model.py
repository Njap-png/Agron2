from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from .denoiser import DiffusionDenoiser
from .scheduler import DiffusionNoiseScheduler


class DiffusionModel(nn.Module):
    """
    One-dimensional Denoising Diffusion Probabilistic Model (DDPM).

    Training:
        clean samples -> add noise -> predict noise -> calculate MSE.

    Generation:
        random noise -> iterative reverse diffusion -> generated samples.
    """

    def __init__(
        self,
        input_channels: int = 1,
        hidden_channels: int = 64,
        time_embedding_dim: int = 128,
        num_residual_blocks: int = 4,
        num_timesteps: int = 1000,
        schedule: str = "linear",
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        cosine_offset: float = 0.008,
        dropout: float = 0.0,
        max_period: float = 10000.0,
    ):
        super().__init__()

        self.num_timesteps = num_timesteps
        self.input_channels = input_channels

        self.scheduler = DiffusionNoiseScheduler(
            num_timesteps=num_timesteps,
            schedule=schedule,
            beta_start=beta_start,
            beta_end=beta_end,
            cosine_offset=cosine_offset,
        )

        self.denoiser = DiffusionDenoiser(
            input_channels=input_channels,
            hidden_channels=hidden_channels,
            time_embedding_dim=time_embedding_dim,
            num_residual_blocks=num_residual_blocks,
            dropout=dropout,
            max_period=max_period,
        )

    def training_loss(
        self,
        clean_samples: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """
        Calculate the DDPM noise-prediction training objective.

        If timesteps or noise are omitted, they are sampled randomly.
        """

        if not isinstance(clean_samples, torch.Tensor):
            raise TypeError("clean_samples must be a PyTorch tensor.")

        if clean_samples.ndim != 3:
            raise ValueError(
                "clean_samples must have shape "
                "[batch, channels, sequence_length]."
            )

        if clean_samples.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} channels, "
                f"got {clean_samples.shape[1]}."
            )

        if not clean_samples.is_floating_point():
            raise TypeError("clean_samples must be floating point.")

        if not torch.isfinite(clean_samples).all():
            raise ValueError("clean_samples must contain only finite values.")

        if clean_samples.shape[0] == 0 or clean_samples.shape[2] == 0:
            raise ValueError("clean_samples cannot have an empty batch or sequence.")

        if timesteps is None:
            timesteps = self.scheduler.sample_timesteps(
                batch_size=clean_samples.shape[0],
                device=clean_samples.device,
                generator=generator,
            )

        if noise is None:
            noise = torch.randn(
                clean_samples.shape,
                device=clean_samples.device,
                dtype=clean_samples.dtype,
                generator=generator,
            )

        noisy_samples, actual_noise = self.scheduler.add_noise(
            clean_samples,
            timesteps,
            noise=noise,
        )

        predicted_noise = self.denoiser(
            noisy_samples,
            timesteps,
        )

        return F.mse_loss(predicted_noise, actual_noise)

    def forward(
        self,
        clean_samples: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Forward training interface returning the scalar DDPM loss."""

        return self.training_loss(
            clean_samples,
            timesteps=timesteps,
            noise=noise,
            generator=generator,
        )

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        sequence_length: int,
        device: Optional[torch.device] = None,
        generator: Optional[torch.Generator] = None,
        initial_noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate continuous sequences using reverse DDPM sampling.

        The model's current training/evaluation mode is preserved.
        """

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer.")

        if (
            isinstance(sequence_length, bool)
            or not isinstance(sequence_length, int)
            or sequence_length <= 0
        ):
            raise ValueError("sequence_length must be a positive integer.")

        parameter = next(self.denoiser.parameters())

        if device is None:
            device = parameter.device
        else:
            device = torch.device(device)

        if device != parameter.device:
            raise ValueError(
                "Sampling device must match the model parameter device."
            )

        if initial_noise is None:
            samples = torch.randn(
                batch_size,
                self.input_channels,
                sequence_length,
                device=device,
                dtype=parameter.dtype,
                generator=generator,
            )
        else:
            if not isinstance(initial_noise, torch.Tensor):
                raise TypeError("initial_noise must be a PyTorch tensor.")

            expected_shape = (
                batch_size,
                self.input_channels,
                sequence_length,
            )

            if initial_noise.shape != expected_shape:
                raise ValueError(
                    f"initial_noise must have shape {expected_shape}."
                )

            if initial_noise.device != device:
                raise ValueError("initial_noise must match the model device.")

            if initial_noise.dtype != parameter.dtype:
                raise ValueError("initial_noise must match the model dtype.")

            if not initial_noise.is_floating_point():
                raise TypeError("initial_noise must be floating point.")

            if not torch.isfinite(initial_noise).all():
                raise ValueError("initial_noise must contain only finite values.")

            samples = initial_noise.clone()

        was_training = self.training
        self.eval()

        try:
            for timestep in reversed(range(self.num_timesteps)):
                timesteps = torch.full(
                    (batch_size,),
                    timestep,
                    device=device,
                    dtype=torch.long,
                )

                predicted_noise = self.denoiser(
                    samples,
                    timesteps,
                )

                beta = self.scheduler.extract(
                    self.scheduler.betas,
                    timesteps,
                    samples,
                )

                sqrt_recip_alpha = self.scheduler.extract(
                    self.scheduler.sqrt_recip_alphas,
                    timesteps,
                    samples,
                )

                sqrt_one_minus_alpha_cumprod = self.scheduler.extract(
                    self.scheduler.sqrt_one_minus_alpha_cumprod,
                    timesteps,
                    samples,
                )

                posterior_variance = self.scheduler.extract(
                    self.scheduler.posterior_variance,
                    timesteps,
                    samples,
                )

                mean = sqrt_recip_alpha * (
                    samples
                    - beta
                    * predicted_noise
                    / sqrt_one_minus_alpha_cumprod.clamp(min=1e-12)
                )

                if timestep > 0:
                    noise = torch.randn(
                        samples.shape,
                        device=device,
                        dtype=samples.dtype,
                        generator=generator,
                    )

                    samples = mean + torch.sqrt(
                        posterior_variance.clamp(min=0.0)
                    ) * noise
                else:
                    samples = mean

            return samples

        finally:
            self.train(was_training)
