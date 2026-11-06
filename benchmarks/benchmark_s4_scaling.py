import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.benchmark import Timer

from core.architectures.s4.convolution import S4Convolution


BATCH_SIZE = 2
MODEL_DIMENSIONS = [64, 128]
STATE_DIMENSIONS = [32, 64]
SEQUENCE_LENGTHS = [128, 256, 512]
MIN_RUN_TIME = 0.2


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
    print("AGRON S4 SCALING BENCHMARK - CPU")
    print("=" * 100)
    print(f"PyTorch: {torch.__version__}")
    print(f"CPU threads: {torch.get_num_threads()}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Model dimensions: {MODEL_DIMENSIONS}")
    print(f"State dimensions: {STATE_DIMENSIONS}")
    print(f"Sequence lengths: {SEQUENCE_LENGTHS}")
    print()

    print(
        f"{'D_MODEL':>8} {'STATE':>7} {'LENGTH':>8} "
        f"{'FFT fwd':>12} {'REC fwd':>12} "
        f"{'FWD speedup':>13} {'FFT train':>12} "
        f"{'REC train':>12} {'Train speedup':>14}"
    )
    print("-" * 110)

    results = []

    for d_model in MODEL_DIMENSIONS:
        for state_dimension in STATE_DIMENSIONS:
            for length in SEQUENCE_LENGTHS:

                torch.manual_seed(42)

                fft_model = S4Convolution(
                    d_model=d_model,
                    state_dimension=state_dimension,
                )

                recurrent_model = fft_model.state_space

                inputs = torch.randn(
                    BATCH_SIZE,
                    length,
                    d_model,
                )

                # Confirm correctness before measuring speed.
                with torch.no_grad():
                    fft_output = fft_model(inputs)
                    recurrent_output = recurrent_model(inputs)

                torch.testing.assert_close(
                    fft_output,
                    recurrent_output,
                    rtol=1e-4,
                    atol=1e-6,
                )

                def fft_forward():
                    with torch.no_grad():
                        fft_model(inputs)

                def recurrent_forward():
                    with torch.no_grad():
                        recurrent_model(inputs)

                fft_inputs = inputs.clone().requires_grad_(True)
                recurrent_inputs = inputs.clone().requires_grad_(True)

                def fft_training():
                    fft_model.zero_grad(set_to_none=True)
                    fft_inputs.grad = None
                    fft_model(fft_inputs).square().mean().backward()

                def recurrent_training():
                    recurrent_model.zero_grad(set_to_none=True)
                    recurrent_inputs.grad = None
                    recurrent_model(recurrent_inputs).square().mean().backward()

                fft_forward_ms = measure(fft_forward)
                recurrent_forward_ms = measure(recurrent_forward)

                fft_training_ms = measure(fft_training)
                recurrent_training_ms = measure(recurrent_training)

                forward_speedup = (
                    recurrent_forward_ms / fft_forward_ms
                )

                training_speedup = (
                    recurrent_training_ms / fft_training_ms
                )

                results.append({
                    "d_model": d_model,
                    "state": state_dimension,
                    "length": length,
                    "fft_forward": fft_forward_ms,
                    "recurrent_forward": recurrent_forward_ms,
                    "forward_speedup": forward_speedup,
                    "fft_training": fft_training_ms,
                    "recurrent_training": recurrent_training_ms,
                    "training_speedup": training_speedup,
                })

                print(
                    f"{d_model:>8} {state_dimension:>7} {length:>8} "
                    f"{fft_forward_ms:>12.4f} "
                    f"{recurrent_forward_ms:>12.4f} "
                    f"{forward_speedup:>12.2f}x "
                    f"{fft_training_ms:>12.4f} "
                    f"{recurrent_training_ms:>12.4f} "
                    f"{training_speedup:>12.2f}x"
                )

                print(" " * 4 + "Numerical equivalence: PASSED")

    print("\n" + "=" * 100)
    print("SCALING BENCHMARK COMPLETED")
    print("=" * 100)

    average_forward = sum(
        item["forward_speedup"] for item in results
    ) / len(results)

    average_training = sum(
        item["training_speedup"] for item in results
    ) / len(results)

    print(f"Configurations tested: {len(results)}")
    print(f"Average forward speedup: {average_forward:.2f}x")
    print(f"Average training speedup: {average_training:.2f}x")
    print("All configurations passed numerical-equivalence checks.")
    print("Measurements are CPU-only.")


if __name__ == "__main__":
    main()
