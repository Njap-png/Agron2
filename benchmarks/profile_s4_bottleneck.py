import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.benchmark import Timer

from core.architectures.s4.convolution import S4Convolution


CONFIGURATIONS = [
    (64, 32, 512),
    (128, 64, 128),
    (128, 64, 512),
]

BATCH_SIZE = 2
MIN_RUN_TIME = 0.3


def measure(function):
    result = Timer(
        stmt="function()",
        globals={"function": function},
    ).blocked_autorange(min_run_time=MIN_RUN_TIME)

    return result.median * 1000


def main():
    torch.set_num_threads(6)
    torch.manual_seed(42)

    print("=" * 100)
    print("AGRON S4 BOTTLENECK PROFILING - CPU")
    print("=" * 100)
    print(f"PyTorch: {torch.__version__}")
    print(f"CPU threads: {torch.get_num_threads()}")
    print()

    print(
        f"{'D_MODEL':>8} {'STATE':>7} {'LENGTH':>8} "
        f"{'Kernel gen':>13} {'FFT apply':>13} "
        f"{'Full FFT':>13} {'Recurrent':>13}"
    )
    print("-" * 100)

    for d_model, state_dimension, length in CONFIGURATIONS:
        model = S4Convolution(
            d_model=d_model,
            state_dimension=state_dimension,
        )

        inputs = torch.randn(BATCH_SIZE, length, d_model)

        with torch.no_grad():
            kernel = model.generate_kernel(length)
            fft_length = 2 * length

            kernel_fft = torch.fft.rfft(
                kernel,
                n=fft_length,
                dim=-1,
            )

        def kernel_generation():
            with torch.no_grad():
                model.generate_kernel(length)

        def fft_application():
            with torch.no_grad():
                signal = inputs.float().transpose(1, 2)

                signal_fft = torch.fft.rfft(
                    signal,
                    n=fft_length,
                    dim=-1,
                )

                result_fft = signal_fft * kernel_fft.unsqueeze(0)

                result = torch.fft.irfft(
                    result_fft,
                    n=fft_length,
                    dim=-1,
                )

                result = result[..., :length]

                result = result + (
                    signal
                    * model.state_space.D.float().view(1, -1, 1)
                )

                result.transpose(1, 2)

        def full_fft():
            with torch.no_grad():
                model(inputs)

        def recurrent():
            with torch.no_grad():
                model.state_space(inputs)

        # Confirm the precomputed-kernel application is correct.
        with torch.no_grad():
            expected = model(inputs)
            signal = inputs.float().transpose(1, 2)

            signal_fft = torch.fft.rfft(
                signal,
                n=fft_length,
                dim=-1,
            )

            result = torch.fft.irfft(
                signal_fft * kernel_fft.unsqueeze(0),
                n=fft_length,
                dim=-1,
            )[..., :length]

            result = result + (
                signal
                * model.state_space.D.float().view(1, -1, 1)
            )

            result = result.transpose(1, 2)

            torch.testing.assert_close(
                expected,
                result,
                rtol=1e-4,
                atol=1e-6,
            )

        timings = [
            measure(kernel_generation),
            measure(fft_application),
            measure(full_fft),
            measure(recurrent),
        ]

        print(
            f"{d_model:>8} {state_dimension:>7} {length:>8} "
            f"{timings[0]:>13.4f} "
            f"{timings[1]:>13.4f} "
            f"{timings[2]:>13.4f} "
            f"{timings[3]:>13.4f}"
        )

        print(" " * 4 + "Precomputed-kernel numerical equivalence: PASSED")

    print("\nProfiling completed successfully.")
    print("All measurements are CPU-only.")


if __name__ == "__main__":
    main()
