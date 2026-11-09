import torch
from torch import nn

from core.learning.gan import GenerativeAdversarialNetwork
from core.monitoring import get_logger


logger = get_logger("agron.learning.gan_trainer")


class GANTrainer:
    """Coordinates alternating training of a generator and discriminator."""

    def __init__(
        self,
        model: GenerativeAdversarialNetwork,
        generator_optimizer: torch.optim.Optimizer,
        discriminator_optimizer: torch.optim.Optimizer,
    ):
        if not isinstance(model, GenerativeAdversarialNetwork):
            raise TypeError("model must be a GenerativeAdversarialNetwork")

        if not isinstance(generator_optimizer, torch.optim.Optimizer):
            raise TypeError("generator_optimizer must be a PyTorch optimizer")

        if not isinstance(discriminator_optimizer, torch.optim.Optimizer):
            raise TypeError("discriminator_optimizer must be a PyTorch optimizer")

        self.model = model
        self.generator_optimizer = generator_optimizer
        self.discriminator_optimizer = discriminator_optimizer

        self._validate_optimizer_parameters()

        self.steps = 0

    def _validate_optimizer_parameters(self) -> None:
        generator_parameters = {
            id(parameter)
            for parameter in self.model.generator.parameters()
        }
        discriminator_parameters = {
            id(parameter)
            for parameter in self.model.discriminator.parameters()
        }

        generator_optimizer_parameters = {
            id(parameter)
            for group in self.generator_optimizer.param_groups
            for parameter in group["params"]
        }
        discriminator_optimizer_parameters = {
            id(parameter)
            for group in self.discriminator_optimizer.param_groups
            for parameter in group["params"]
        }

        if not generator_optimizer_parameters:
            raise ValueError("generator_optimizer has no parameters")

        if not discriminator_optimizer_parameters:
            raise ValueError("discriminator_optimizer has no parameters")

        if generator_optimizer_parameters & discriminator_optimizer_parameters:
            raise ValueError("Generator and discriminator optimizers must be independent")

        if not generator_optimizer_parameters.issubset(generator_parameters):
            raise ValueError("generator_optimizer contains unrelated parameters")

        if not discriminator_optimizer_parameters.issubset(discriminator_parameters):
            raise ValueError("discriminator_optimizer contains unrelated parameters")

        if generator_optimizer_parameters != generator_parameters:
            raise ValueError("generator_optimizer must cover all generator parameters")

        if discriminator_optimizer_parameters != discriminator_parameters:
            raise ValueError("discriminator_optimizer must cover all discriminator parameters")

    def train_step(self, real_data: torch.Tensor) -> dict[str, float]:
        """Run one GAN training step with lifecycle logging."""

        logger.debug(
            "Starting GAN training step %s.",
            self.steps + 1,
        )

        try:
            metrics = self._train_step(real_data)
        except Exception:
            logger.exception(
                "GAN training step %s failed.",
                self.steps + 1,
            )
            raise

        logger.info(
            "GAN training step %s completed. "
            "Discriminator loss: %.6f; generator loss: %.6f.",
            self.steps,
            metrics["discriminator_loss"],
            metrics["generator_loss"],
        )

        return metrics

    def _train_step(self, real_data: torch.Tensor) -> dict[str, float]:
        if not isinstance(real_data, torch.Tensor):
            raise TypeError("real_data must be a torch.Tensor")

        if real_data.ndim != 2 or real_data.shape[1] != self.model.data_dim:
            raise ValueError(
                f"real_data must have shape [batch, {self.model.data_dim}]"
            )

        if real_data.shape[0] == 0:
            raise ValueError("real_data must not be empty")

        if not real_data.is_floating_point():
            raise TypeError("real_data must have a floating-point dtype")

        if not torch.isfinite(real_data).all():
            raise ValueError("real_data must contain only finite values")

        parameter = next(self.model.generator.parameters())

        if real_data.device != parameter.device:
            raise ValueError("real_data and GAN model must be on the same device")

        if real_data.dtype != parameter.dtype:
            raise ValueError("real_data and GAN model must have the same dtype")

        batch_size = real_data.shape[0]
        noise = torch.randn(
            batch_size,
            self.model.noise_dim,
            device=real_data.device,
            dtype=real_data.dtype,
        )

        self.model.train()

        # Phase 1: update the discriminator.
        self.discriminator_optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            fake_data = self.model.generate(noise)

        real_logits = self.model.discriminate(real_data)
        fake_logits = self.model.discriminate(fake_data)

        discriminator_loss = self.model.discriminator_loss(
            real_logits,
            fake_logits,
        )

        if not torch.isfinite(discriminator_loss):
            raise FloatingPointError("Discriminator loss is not finite")

        discriminator_loss.backward()
        self.discriminator_optimizer.step()

        # Phase 2: update the generator.
        self.generator_optimizer.zero_grad(set_to_none=True)

        discriminator_parameters = list(self.model.discriminator.parameters())
        previous_requires_grad = [
            parameter.requires_grad
            for parameter in discriminator_parameters
        ]

        try:
            for parameter in discriminator_parameters:
                parameter.requires_grad_(False)

            noise = torch.randn(
                batch_size,
                self.model.noise_dim,
                device=real_data.device,
                dtype=real_data.dtype,
            )

            generated_data = self.model.generate(noise)
            generated_logits = self.model.discriminate(generated_data)

            generator_loss = self.model.generator_loss(generated_logits)

            if not torch.isfinite(generator_loss):
                raise FloatingPointError("Generator loss is not finite")

            generator_loss.backward()
            self.generator_optimizer.step()

        finally:
            for parameter, requires_grad in zip(
                discriminator_parameters,
                previous_requires_grad,
            ):
                parameter.requires_grad_(requires_grad)

        self.steps += 1

        return {
            "discriminator_loss": float(discriminator_loss.detach().item()),
            "generator_loss": float(generator_loss.detach().item()),
            "steps": float(self.steps),
        }
