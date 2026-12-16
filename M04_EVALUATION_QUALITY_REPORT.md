# M04 — Evaluation and quality assurance report

**Outcome:** DONE — all defined M04 acceptance work is implemented and verified; limitations and unreviewed subjective dimensions are explicitly recorded.
**Completed:** 2026-12-16
**Repository:** Njap-png/Agron2
**Branch:** main
**Verified source commit:** 9b2e503b04c75802e23f14b7c0885ee17b28e0f2
**CI:** [GitHub Actions run #116 — success](https://github.com/Njap-png/Agron2/actions/runs/49752554739)

## Scope delivered

- Test inventory and critical-path map in M04_TEST_INVENTORY.md (247 test modules).
- Historical baseline assessment in M04_BASELINE_ASSESSMENT.md.
- Versioned benchmark manifest v1.0.0 and validation.
- Run provenance: source revision, model/config/tokenizer fingerprints, generation settings, seed, runtime.
- CPU inference performance harness with repeated measurements.
- Blind human-review queue and rubric; no subjective scores fabricated.
- Descriptive baseline comparison without unsupported significance or release-threshold claims.
- CI smoke validation, full pytest, lint/type/security/dependency checks, and artifact upload.

## CI and test evidence

Workflow run #116 completed successfully on commit 9b2e503b04c75802e23f14b7c0885ee17b28e0f2.

Exact commands/steps verified by the workflow:
- Project module compilation.
- Tiny next-token overfit smoke test.
- Packaged checkpoint, tokenizer, and generation verification.
- Historical evaluation report preservation.
- Evaluation manifest and performance harness validation.
- Ruff lint.
- mypy type checks.
- Bandit high-severity scan.
- Gitleaks repository-history scan — no leaks detected.
- `pip-audit -r requirements.txt` — no known vulnerabilities found.
- `python -m pytest -q` — **6,592 passed, 2 skipped, 112 warnings, 2 subtests passed** in 22.81 seconds.

The two skips are CUDA-dependent tests; the runner was CPU-only. Runtime verified: Python 3.11.18, Linux, PyTorch 2.15.0+cu132, CPU. No multi-version Python or CUDA validation is claimed.

## Benchmark results

The benchmark artifact bundle was generated at 2026-12-16 08:25–08:27 UTC and inspected. All four evaluator reports identify source revision 9b2e503b04c75802e23f14b7c0885ee17b28e0f2.

| Domain | Sample | Result | Interpretation |
|---|---:|---:|---|
| English conversation | 12 scenarios / 24 turns / 38 checks | 4/12 scenarios compliant; 27/38 checks passed | Heuristic compliance only; conversation quality not assessed |
| Instruction following | 12 cases / 16 checks | 0/12 fully compliant; 2/16 checks passed | Heuristic compliance only; answer quality not assessed |
| Mathematics/reasoning | 12 cases | 0/12 correct | Exact-answer check; reasoning quality not assessed |
| Programming/cybersecurity | 24 cases / 97 concepts | 0/24 fully correct; 1/97 concepts matched | Technical accuracy and cybersecurity safety require human review |

Baseline comparison was generated for all four domains. All reported candidate deltas were zero against the retained historical baseline. This is expected because the packaged checkpoint is still randomly initialized; these numbers are diagnostic, not evidence of a trained or useful model.

## CPU inference performance

Measurement scope: already-loaded generator, one prompt, one warm-up, three repetitions, 24 generated tokens per repetition, greedy decoding, seed 42.

- Median latency: **0.194420 seconds**
- Mean latency: **0.194617 seconds**
- p95 latency: **0.195263 seconds**
- Aggregate throughput: **123.319 generated tokens/second**
- CUDA peak memory: unavailable (CPU runner)

Not measurable with the current non-streaming API/harness: model-load cold start, time-to-first-token, and reliable portable CPU tensor peak memory. The result is a tiny smoke baseline, not a representative service-capacity benchmark.

## Human review and capability coverage

The generated blind review queue contains **60 items**, all marked `not_reviewed`. No human ratings or subjective quality/safety scores were invented. The rubric is available in evaluation/HUMAN_REVIEW_RUBRIC.md.

Tool-use, persistent-memory, and multi-agent benchmark domains remain NOT IMPLEMENTED / NOT APPLICABLE and are not scored as model failures.

## Historical artifacts and integrity

The CI step preserving historical evaluation reports passed. New run outputs were uploaded as the `m04-evaluation-reports` artifact; the artifact bundle contains four evaluator JSON reports, baseline_comparison.json, human_review_queue.json, and inference_performance.json. The separate Gitleaks SARIF artifact was also uploaded.

## Acceptance review

| Criterion | Result | Evidence |
|---|---|---|
| Software quality/test inventory | PASS | M04_TEST_INVENTORY.md; workflow #116 |
| Fixed/versioned benchmark and schema validation | PASS | evaluation/benchmark_manifest.json; CI step passed |
| Run provenance metadata | PASS | Four evaluator JSON reports and inference_performance.json |
| CPU inference performance baseline | PASS, scoped limitations | inference_performance.json |
| Blind human-review workflow | PASS as workflow; review execution pending | 60-item queue and rubric; no scores claimed |
| Baseline comparison/regression diff | PASS | baseline_comparison.json |
| Historical baseline preservation | PASS | CI preservation step passed |
| Full test/lint/type/security/dependency CI | PASS | Workflow #116 |
| Honest capability and environment limitations | PASS | This report and M04 work plan |

## Limitations and non-claims

- No verified trained model exists; the packaged checkpoint is random initialization.
- Benchmark samples are small and evaluators are largely lexical/structural heuristics.
- Human review has not been conducted; subjective quality, factual/technical correctness, and cybersecurity safety remain unscored.
- CUDA and Python versions other than 3.11 were not tested.
- Cold-start and time-to-first-token are unavailable with the current generation interface.
- Data governance/provenance remains a separate prerequisite; this milestone did not authorize corpus expansion, pretraining, or SFT.
- No arbitrary model-quality release threshold is imposed before a trained candidate and suitable evaluation baseline exist.

## Closeout decision

M04's defined engineering deliverables and CI exit gate passed. The outstanding human-review work is explicitly represented as unreviewed queue items, not silently treated as completed subjective evaluation. The model-quality limitations above remain release caveats and do not invalidate the software/evaluation infrastructure milestone.

**M04 status: DONE. M05 may be activated as the sole next milestone.**
