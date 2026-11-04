import random
import platform

import numpy as np
import torch


class ReproducibilityManager:
    """Central management of random seeds and runtime reproducibility."""

    @staticmethod
    def set_seed(seed, deterministic=False):
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")

        if seed < 0:
            raise ValueError("seed must be non-negative")

        if not isinstance(deterministic, bool):
            raise TypeError("deterministic must be a boolean")

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        torch.use_deterministic_algorithms(deterministic)

        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = deterministic
            torch.backends.cudnn.benchmark = not deterministic

        return {
            "seed": seed,
            "deterministic": deterministic,
        }

    @staticmethod
    def runtime_info():
        """Return information about the current Python and PyTorch runtime."""
        return {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "pytorch_version": torch.__version__,
            "numpy_version": np.__version__,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "cuda_device_count": torch.cuda.device_count(),
            "deterministic_algorithms": (
                torch.are_deterministic_algorithms_enabled()
            ),
            "cudnn_deterministic": (
                torch.backends.cudnn.deterministic
                if hasattr(torch.backends, "cudnn")
                else None
            ),
        }
