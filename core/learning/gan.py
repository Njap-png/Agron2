import torch
from torch import nn


class Generator(nn.Module):
    """Generates synthetic feature vectors from random noise."""

    def __init__(
        self,
        noise_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
    ):
        super().__init__()

        for name, value in (
            ("noise_dim", noise_dim),
            ("output_dim", output_dim),
            ("hidden_dim", hidden_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        self.noise_dim = noise_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim

        self.network = nn.Sequential(
            nn.Linear(noise_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        if not isinstance(noise, torch.Tensor):
            raise TypeError("noise must be a torch.Tensor")

        if noise.ndim != 2 or noise.shape[1] != self.noise_dim:
            raise ValueError(
                f"noise must have shape [batch, {self.noise_dim}]"
            )

        if not noise.is_floating_point():
            raise TypeError("noise must have a floating-point dtype")

        if noise.shape[0] == 0 or not torch.isfinite(noise).all():
            raise ValueError("noise must be nonempty and finite")

        return self.network(noise)


class Discriminator(nn.Module):
    """Predicts whether feature vectors are real or generated."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
    ):
        super().__init__()

        for name, value in (
            ("input_dim", input_dim),
            ("hidden_dim", hidden_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data: torch.Tensor) -> torch.Tensor:
        if not isinstance(data, torch.Tensor):
            raise TypeError("data must be a torch.Tensor")

        if data.ndim != 2 or data.shape[1] != self.input_dim:
            raise ValueError(
                f"data must have shape [batch, {self.input_dim}]"
            )

        if not data.is_floating_point():
            raise TypeError("data must have a floating-point dtype")

        if data.shape[0] == 0 or not torch.isfinite(data).all():
            raise ValueError("data must be nonempty and finite")

        return self.network(data)


class GenerativeAdversarialNetwork(nn.Module):
    """A modular GAN with separate generator and discriminator networks."""

    def __init__(
        self,
        noise_dim: int,
        data_dim: int,
        hidden_dim: int = 128,
    ):
        super().__init__()

        if isinstance(data_dim, bool) or not isinstance(data_dim, int) or data_dim <= 0:
            raise ValueError("data_dim must be a positive integer")

        self.noise_dim = noise_dim
        self.data_dim = data_dim
        self.hidden_dim = hidden_dim

        self.generator = Generator(
            noise_dim=noise_dim,
            output_dim=data_dim,
            hidden_dim=hidden_dim,
        )

        self.discriminator = Discriminator(
            input_dim=data_dim,
            hidden_dim=hidden_dim,
        )

        self.loss_function = nn.BCEWithLogitsLoss()

    def generate(self, noise: torch.Tensor) -> torch.Tensor:
        return self.generator(noise)

    def discriminate(self, data: torch.Tensor) -> torch.Tensor:
        return self.discriminator(data)

    def discriminator_loss(
        self,
        real_logits: torch.Tensor,
        fake_logits: torch.Tensor,
    ) -> torch.Tensor:
        if not isinstance(real_logits, torch.Tensor) or not isinstance(fake_logits, torch.Tensor):
            raise TypeError("logits must be tensors")

        if real_logits.shape != fake_logits.shape:
            raise ValueError("real and fake logits must have matching shapes")

        if real_logits.numel() == 0:
            raise ValueError("logits must not be empty")

        real_targets = torch.ones_like(real_logits)
        fake_targets = torch.zeros_like(fake_logits)

        real_loss = self.loss_function(real_logits, real_targets)
        fake_loss = self.loss_function(fake_logits, fake_targets)

        return (real_loss + fake_loss) / 2

    def generator_loss(self, fake_logits: torch.Tensor) -> torch.Tensor:
        if not isinstance(fake_logits, torch.Tensor):
            raise TypeError("fake_logits must be a torch.Tensor")

        if fake_logits.numel() == 0:
            raise ValueError("fake_logits must not be empty")

        real_targets = torch.ones_like(fake_logits)

        return self.loss_function(fake_logits, real_targets)

    def sample(
        self,
        num_samples: int,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
            raise ValueError("num_samples must be a positive integer")

        parameter = next(self.generator.parameters())
        target_device = parameter.device if device is None else torch.device(device)

        noise = torch.randn(
            num_samples,
            self.noise_dim,
            device=target_device,
            dtype=parameter.dtype,
        )

        was_training = self.generator.training

        try:
            self.generator.eval()
            with torch.no_grad():
                return self.generate(noise)
        finally:
            self.generator.train(was_training)
