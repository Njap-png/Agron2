# Agron 2 evaluation

The evaluation package contains a small, versioned baseline suite and utilities for reproducible reports. The suite is diagnostic, not a claim of general model quality.

## Benchmark contract

- Manifest: evaluation/benchmark_manifest.json (schema 1, suite version 1.0.0).
- Case definitions: default case/scenario constants in the four evaluator modules. Their stable case IDs and prompts are part of the versioned source revision.
- Scoring limits and unsupported areas: see the manifest and M04_BASELINE_ASSESSMENT.md.
- Human-review rubric: HUMAN_REVIEW_RUBRIC.md.
- Human-review queue construction: evaluation.human_review.
- Run provenance: evaluation.run_metadata.
- Inference timing: evaluation.performance.
- Descriptive baseline comparison: evaluation.comparison.

## Run the task suite

Load the supported generator, then run the suite into a new output directory. Do not write over the historical files in evaluation/results.

    from core.generation.text_generator import AgronTextGenerator
    from evaluation.evaluator import EvaluationSuite

    generator = AgronTextGenerator.from_pretrained(device="cpu")
    reports = EvaluationSuite(output_dir="evaluation/runs/candidate-001").evaluate(generator)

Each report contains run metadata where the generator exposes the relevant artifacts. Model/tokenizer fingerprints may be absent for custom test doubles; reports record that as null rather than inventing an identity.

## Create human-review queue

    from evaluation.human_review import build_human_review_queue, save_human_review_queue

    queue = build_human_review_queue(reports)
    save_human_review_queue(queue, "evaluation/runs/candidate-001/human_review_queue.json")

The queue is unscored and excludes model fingerprints and run metadata so reviewers can assess output without seeing candidate identity. Follow the two-reviewer procedure in HUMAN_REVIEW_RUBRIC.md. No human score should be fabricated or inferred from automatic checks.

## Measure inference performance

    from core.generation.config import GenerationConfig
    from evaluation.performance import benchmark_inference, save_benchmark_report

    report = benchmark_inference(
        generator,
        ["Explain photosynthesis in simple terms."],
        generation_config=GenerationConfig(max_new_tokens=24, do_sample=False, seed=42),
        warmup_runs=1,
        repetitions=3,
    )
    save_benchmark_report(report, "evaluation/runs/candidate-001/inference_performance.json")

The generator must already be loaded. The benchmark reports per-prompt latency, median/p95 latency, generated-token throughput, and CUDA peak allocation when available. Model-load cold start, time-to-first-token, and portable CPU tensor peak memory are not reported because the current API/runtime does not expose them reliably.

## Compare to the historical baseline

Use compare_evaluation_reports with mappings keyed by benchmark ID. The comparison is descriptive only; it does not apply arbitrary release thresholds or claim statistical significance. Small samples and heuristic scores require human interpretation.

## CI

GitHub Actions runs the full pytest suite and a bounded evaluation contract smoke suite on Python 3.11 CPU. It also evaluates the packaged initialization checkpoint and uploads fresh reports, a blind human-review queue, a descriptive baseline comparison, and CPU inference measurements as an artifact. The historical baseline JSON files remain unchanged.

CUDA tests and measurements are optional and were not verified by the CPU runner. The current packaged checkpoint is randomly initialized, so its poor quality scores are diagnostic only.
