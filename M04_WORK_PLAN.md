# M04 — Evaluation and quality assurance

**Status:** ACTIVE  
**Milestone:** M04 only. M05 and later milestones remain inactive.  
**Execution constraints:** free/local/CPU-first; no paid compute; no pretraining or SFT; do not change model weights; preserve the historical baseline reports unchanged.

## M03 closeout dependency

M03 is DONE. The documentation/checklist closeout commit `0d4ba366d2e2b55615fd3e85f654dd13188a0a2c` passed full CI in [run #81](https://github.com/Njap-png/Agron2/actions/runs/49730694911). That run completed successfully on the exact current `main` head.

## Inspection findings

- The repository already has a unified `EvaluationSuite` and four task evaluators: English conversation, instruction following, mathematics/reasoning, and programming/cybersecurity.
- Historical reports exist under `evaluation/results/`. The baseline is weak and is produced by the randomly initialized packaged checkpoint. Existing report fields explicitly mark subjective answer/conversation quality as not assessed and cybersecurity safety/technical accuracy as requiring human review.
- The current evaluators mostly use deterministic lexical/format checks. These are useful compliance signals, not proof of semantic correctness, reasoning quality, or safety.
- The existing benchmark cases are small (12 conversation scenarios/24 turns, 12 instruction cases, 12 math cases, 24 programming/cybersecurity cases). Sample size and rubric limits must remain visible.
- `core/learning/benchmarking.py` measures training-step time, token throughput, loss, optimizer steps, and CUDA peak memory. It is not a complete inference latency/throughput benchmark.
- CI already runs the full pytest suite, Ruff, mypy, Bandit, pip-audit, compile checks, tiny overfit smoke test, packaged checkpoint/tokenizer/generation verification, and preserves evaluation reports. It currently targets Python 3.11 CPU only.
- Tests exist for the evaluation suite and individual task evaluators, plus tokenizer/model/generation/checkpoint and training components. A test inventory and critical-path coverage map are still needed to identify missing integration and benchmark guarantees.
- There is no verified trained model. M04 must report this honestly; model-quality scores are baseline diagnostics, not a release-quality gate or a reason to start training.

## Work plan and acceptance evidence

1. **M04.1 — Software quality inventory**
   - Inventory test modules by critical subsystem and map them to production paths.
   - Identify missing/weak tests for tokenizer, model/loss, generation, checkpointing, data/training/inference integration, and regression coverage.
   - Verify the supported Python/environment matrix against actual project metadata and CI; do not claim a multi-version matrix unless implemented and run.
   - Review CI coverage for formatting/lint, types, dependencies, secrets/security, and test execution. Add missing checks only where useful and compatible with the free runner.
   - Add regression tests for any defects discovered during this milestone.

2. **M04.2 — Fixed, versioned model benchmark suite**
   - Define a versioned benchmark manifest with stable IDs, categories, prompts, expected outputs/checks, scoring rules, and dataset/source provenance.
   - Preserve existing four benchmark domains as the initial baseline; add schema/version validation and deterministic case selection.
   - Clearly distinguish objective exact/structural checks, heuristic compliance, and human-review-only dimensions.
   - Include conversation/multi-turn, instruction/format, arithmetic/reasoning, coding, and cybersecurity safety review categories. Mark tool-use, persistent-memory, and multi-agent tasks NOT APPLICABLE / NOT IMPLEMENTED until those capabilities exist; do not score missing systems as model failures.
   - Record model/checkpoint fingerprint, tokenizer identity, source revision, config, generation settings, seed, environment, sample size, timestamp, and benchmark version with every run.
   - Do not fabricate human-review scores. Provide a review queue or rubric for subjective quality, correctness, and safety.

3. **M04.3 — System performance baselines**
   - Add a reproducible inference benchmark for CPU: prompt/prefill latency, time to first generated token where measurable, generation latency, tokens/second, peak process memory where reliable, and batch-size/context-length metadata.
   - Separate cold-start from warmed measurements; use fixed seeds and report repetitions plus median/dispersion.
   - Report CUDA measurements as unavailable on the current runner; add optional CUDA support without making CI require a GPU.
   - Measure training throughput only with the existing benchmark utility and synthetic/tiny data; do not start training runs.
   - Add tool/agent completion, recovery, and cost metrics only when those systems are implemented and have deterministic test fixtures.

4. **M04.4 — Reporting and release gates**
   - Save machine-readable JSON and readable Markdown reports with a stable schema.
   - Add baseline comparison and regression-diff output without imposing arbitrary quality thresholds before a reliable trained model exists.
   - Preserve historical baseline reports; create new timestamped/revisioned results rather than overwriting them.
   - Document limitations, sample sizes, rubric, uncertainty, and non-applicable capability areas.
   - Integrate smoke-level benchmark/schema validation into CI; keep longer performance runs manually triggered or bounded for free CI.

5. **Closeout**
   - Run targeted tests, full pytest, lint/type/security/dependency checks, and the M04 benchmark smoke suite.
   - Produce `M04_EVALUATION_QUALITY_REPORT.md` with exact commands, results, commit hashes, run URLs, baseline comparison, and limitations.
   - Update `full_checklist.md` only for acceptance items actually evidenced. Mark M04 DONE only after all mandatory criteria and the exit gate pass.

## Risks and guardrails

- Randomly initialized weights make quality results poor and unstable across revisions; no model-quality improvement is expected in M04.
- Lexical heuristics can be gamed and may miss semantic correctness. Never label them human quality scores.
- Small benchmark sizes provide weak statistical confidence. Report denominators and avoid broad generalization.
- Human review is required for subjective conversation quality, factual/technical correctness, and cybersecurity safety.
- Data governance/provenance remains unresolved. No corpus expansion or training is authorized by M04.
- The current CI runner is CPU-only and Python 3.11; CUDA and other Python versions remain unverified unless separate runners are actually used.

## Progress recorded

**M04 status: DONE — 2026-12-16.** The defined engineering exit gate passed on commit `9b2e503b04c75802e23f14b7c0885ee17b28e0f2`; see M04_EVALUATION_QUALITY_REPORT.md.

- CI workflow [#116](https://github.com/Njap-png/Agron2/actions/runs/49752554739) completed successfully.
- Full suite: 6,592 passed, 2 skipped (CUDA unavailable), 112 warnings, 2 subtests passed; 22.81 seconds.
- Compile, tiny overfit smoke, packaged checkpoint/tokenizer/generation, historical report preservation, evaluation manifest/performance validation, Ruff, mypy, Bandit, Gitleaks (no leaks), and pip-audit (no known vulnerabilities) passed.
- Inspected the uploaded m04-evaluation-reports artifact: four evaluator reports, baseline comparison, 60-item unreviewed human-review queue, and CPU inference report.
- CPU inference smoke baseline: median 0.194420 s, mean 0.194617 s, p95 0.195263 s, aggregate 123.319 generated tokens/s; already-loaded generator, one prompt, three measured repetitions.
- Human review remains unperformed; no subjective scores are claimed. Tool-use, persistent-memory, and multi-agent evaluations remain not implemented/not applicable.
- Runtime support evidence is Python 3.11 CPU only. CUDA, cold-start, TTFT, and reliable CPU peak tensor memory remain unavailable/unverified.
- Historical baseline preservation CI step passed; new results are stored in the run artifact.

## M04 closeout

The report records exact commands/results, benchmark denominators, baseline deltas, performance scope, human-review status, limitations, and criterion-by-criterion acceptance. M04 is DONE; M05 is the next milestone and may be activated as the sole active milestone.
