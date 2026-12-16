# M04 — Software test inventory

**Inventory revision:** M04 initial audit  
**Repository:** Njap-png/Agron2, branch main  
**Current test modules:** 247 files matching tests/test_*.py.  
**Last verified full suite before M04 changes:** 6,567 passed, 2 skipped, 112 warnings, 2 subtests passed in [CI run #81](https://github.com/Njap-png/Agron2/actions/runs/49730694911).

## Critical-path coverage map

| Area | Representative tests | Current observation |
|---|---|---|
| Tokenizer | test_tokenizer.py, test_agron_tokenizer.py, test_tokenizer_provenance_audit.py | Broad unit coverage; provenance and artifact compatibility are tested. |
| Transformer/model | test_transformer_language_model.py, test_transformer_model_config.py, architecture integration tests | M03 added direct validation, causal, gradient, and optimizer-update coverage. |
| Generation | test_generation_config.py, test_generation_engine.py, test_generation_sampling.py, test_text_generation_interface.py | Greedy/sampling/beam, EOS, boundaries, state restoration, and invalid logits covered. |
| Checkpointing | test_inference_checkpoint.py, test_sft_checkpoint_manager.py | Inference artifact and training-resume checkpoint paths have separate tests. |
| Training/data | test_pretraining_*.py, test_sft_*.py, test_data_loading.py, test_build_processed_dataset.py | Numerous unit/integration tests; data rights/provenance remain a separate M05 gate. |
| Evaluation | test_evaluation_suite.py, test_*_evaluation.py | Four task evaluators; M04 adds manifest/provenance and inference performance tests. |
| Memory/retrieval | test_retrieval_memory_*.py | Retrieval components have unit coverage; no production persistent user-memory benchmark contract. |
| Agents/tools | test_agent_*.py, test_tool_*.py, test_chat_interface.py | Partial/experimental subsystems; no complete production tool-use benchmark contract. |
| Security/configuration | test_config.py, test_logging_redaction.py, test_mitre_review_manifest.py | Config/logging checks exist; full secret-scanning coverage and broad multi-version CI are not yet demonstrated. |

## CI coverage verified

The current GitHub Actions workflow runs Python 3.11 on Ubuntu CPU and includes:
- Project/module compilation.
- Tiny next-token overfit smoke test.
- Packaged checkpoint/tokenizer/generation integration smoke test.
- Historical evaluation report artifact preservation.
- Full pytest suite.
- Ruff lint on selected production/test paths.
- mypy on configured boundaries.
- Bandit high-severity scan.
- pip-audit dependency audit.
- Gitleaks repository-history secret scanning.

CUDA-specific tests are skipped on the CPU runner. A multi-Python-version matrix is not configured. The workflow does not establish broad independent secret scanning. These are tracked gaps, not completed claims.

## M04 additions under verification

- evaluation/benchmark_manifest.json: fixed v1.0.0 benchmark inventory and scoring caveats.
- evaluation/run_metadata.py: model/tokenizer/config/generation/environment provenance.
- evaluation/performance.py: repeated loaded-generator CPU/optional-CUDA latency and throughput measurements; explicitly excludes cold-start and TTFT.
- evaluation/human_review.py and evaluation/HUMAN_REVIEW_RUBRIC.md: blind review queue and scoring procedure.
- evaluation/comparison.py: descriptive baseline deltas without arbitrary release thresholds.
- tests/test_evaluation_manifest.py, tests/test_evaluation_performance.py, tests/test_evaluation_human_review.py, and tests/test_evaluation_comparison.py: contract and regression coverage.
- CI now runs the evaluation contract tests, lints the new evaluation paths, scans repository history for secrets, and captures CPU inference, comparison, and blind-review reports as an artifact.

This inventory is a map of existing tests, not a claim that all 245 modules have equal depth or cover every production path.
