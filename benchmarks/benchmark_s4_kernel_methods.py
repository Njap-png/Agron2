import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.benchmark import Timer

from core.architectures.s4.convolution import S4Convolution


CONFIGURATIONS = [
    (64, 32, 512),
    (128, 64, 512),
]

MIN_RUN_TIME = 0.3


def generate_kernel(model, length, method):
    A_bar, B_bar = model.state_space.discrete_parameters()
    C = model.state_space.C.float()

    powers = torch.arange(
        length,
        device=A_bar.device,
        dtype=torch.float32,
    )

    if method == "power":
        transitions = A_bar.unsqueeze(-1).pow(
            powers.view(1, 1, -1)
        )

    elif method == "exp_log":
        transitions = torch.exp(
            torch.log(A_bar).unsqueeze(-1)
            * powers.view(1, 1, -1)
        )

    elif method == "cumprod":
        if length == 1:
            transitions = torch.ones_like(A_bar).unsqueeze(-1)
        else:
            repeated = A_bar.unsqueeze(-1).expand(
                -1, -1, length - 1
            )

            factors = torch.cat(
                [
                    torch.ones_like(A_bar).unsqueeze(-1),
                    repeated,
                ],
                dim=-1,
            )

            transitions = torch.cumprod(factors, dim=-1)

    else:
        raise ValueError(method)

    return (
        C.unsqueeze(-1)
        * B_bar.unsqueeze(-1)
        * transitions
    ).sum(dim=1)


def measure(function):
    result = Timer(
        stmt="function()",
        globals={"function": function},
    ).blocked_autorange(min_run_time=MIN_RUN_TIME)

    return result.median * 1000


def main():
    torch.set_num_threads(6)
    torch.manual_seed(42)

    methods = ["power", "exp_log", "cumprod"]

    print("=" * 90)
    print("S4 KERNEL GENERATION METHOD COMPARISON")
    print("=" * 90)
    print(f"PyTorch: {torch.__version__}")
    print(f"CPU threads: {torch.get_num_threads()}")
    print()

    print(
        f"{'D_MODEL':>8} {'STATE':>7} {'LENGTH':>8} "
        f"{'METHOD':<12} {'FORWARD ms':>13} {'FWD+BWD ms':>13}"
    )
    print("-" * 90)

    for d_model, state_dimension, length in CONFIGURATIONS:
        model = S4Convolution(d_model, state_dimension)

        reference = generate_kernel(model, length, "power")

        for method in methods:
            candidate = generate_kernel(model, length, method)

            torch.testing.assert_close(
                candidate,
                reference,
                rtol=1e-4,
                atol=1e-6,
            )

            def forward():
                with torch.no_grad():
                    generate_kernel(model, length, method)

            def backward():
                parameters = tuple(
                    parameter
                    for name, parameter
                    in model.state_space.named_parameters()
                    if name != "D"
                )

                kernel = generate_kernel(model, length, method)

                gradients = torch.autograd.grad(
                    kernel.square().mean(),
                    parameters,
                )

                assert all(
                    gradient is not None
                    and torch.isfinite(gradient).all()
                    for gradient in gradients
                )

            forward_ms = measure(forward)
            backward_ms = measure(backward)

            print(
                f"{d_model:>8} {state_dimension:>7} "
                f"{length:>8} {method:<12} "
                f"{forward_ms:>13.4f} {backward_ms:>13.4f}"
            )

            print(" " * 4 + "Kernel equivalence: PASSED")

    print("\nAll methods completed.")
    print("Forward and gradient timings are CPU-only.")


if __name__ == "__main__":
    main()
