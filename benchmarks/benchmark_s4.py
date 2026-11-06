import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.benchmark import Timer

from core.architectures.s4.convolution import S4Convolution


BATCH_SIZE = 2
D_MODEL = 16
STATE_DIMENSION = 16
SEQUENCE_LENGTHS = [32, 128, 256, 512]
MIN_RUN_TIME = 0.2


def measure(function, label):
    result = Timer(
        stmt="function()",
        globals={"function": function},
        label=label,
    ).blocked_autorange(min_run_time=MIN_RUN_TIME)

    return result.median * 1000, result.iqr * 1000


def main():
    torch.set_num_threads(6)
    torch.manual_seed(42)

    print("=" * 72)
    print("AGRON S4 CPU PERFORMANCE BENCHMARK")
    print("=" * 72)
    print(f"PyTorch: {torch.__version__}")
    print(f"CPU threads: {torch.get_num_threads()}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Model dimension: {D_MODEL}")
    print(f"State dimension: {STATE_DIMENSION}")
    print(f"Sequence lengths: {SEQUENCE_LENGTHS}")
    print()

    print(
        f"{'Length':>8} {'Operation':<20} "
        f"{'Median (ms)':>14} {'IQR (ms)':>12}"
    )
    print("-" * 60)

    for length in SEQUENCE_LENGTHS:
        torch.manual_seed(42)

        fft_model = S4Convolution(
            d_model=D_MODEL,
            state_dimension=STATE_DIMENSION,
        )

        recurrent_model = fft_model.state_space

        inputs = torch.randn(
            BATCH_SIZE,
            length,
            D_MODEL,
        )

        # Verify numerical agreement before timing.
        with torch.no_grad():
            fft_output = fft_model(inputs)
            recurrent_output = recurrent_model(inputs)

        torch.testing.assert_close(
            fft_output,
            recurrent_output,
            rtol=1e-4,
            atol=1e-6,
        )

        print(f"\nSequence length: {length}")
        print("Numerical equivalence: PASSED")

        # Forward-only measurements.
        def fft_forward():
            with torch.no_grad():
                fft_model(inputs)

        def recurrent_forward():
            with torch.no_grad():
                recurrent_model(inputs)

        # Kernel generation measured separately.
        def kernel_generation():
            fft_model.generate_kernel(length)

        measurements = [
            ("FFT forward", fft_forward),
            ("Recurrent forward", recurrent_forward),
            ("Kernel generation", kernel_generation),
        ]

        for name, function in measurements:
            median, iqr = measure(function, name)
            print(
                f"{length:>8} {name:<20} "
                f"{median:>14.4f} {iqr:>12.4f}"
            )

        # Forward + backward measurements.
        fft_inputs = inputs.clone().requires_grad_(True)
        recurrent_inputs = inputs.clone().requires_grad_(True)

        def fft_backward():
            fft_model.zero_grad(set_to_none=True)
            fft_inputs.grad = None
            fft_model(fft_inputs).square().mean().backward()

        def recurrent_backward():
            recurrent_model.zero_grad(set_to_none=True)
            recurrent_inputs.grad = None
            recurrent_model(recurrent_inputs).square().mean().backward()

        for name, function in [
            ("FFT forward+backward", fft_backward),
            ("Recurrent fwd+bwd", recurrent_backward),
        ]:
            median, iqr = measure(function, name)
            print(
                f"{length:>8} {name:<20} "
                f"{median:>14.4f} {iqr:>12.4f}"
            )

    print("\n" + "=" * 72)
    print("BENCHMARK COMPLETED")
    print("=" * 72)
    print("Results are CPU measurements, not GPU performance claims.")


if __name__ == "__main__":
    main()
