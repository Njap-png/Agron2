# M04 — Existing model-quality baseline assessment

**Status:** historical baseline inspected; no new model-quality claim.  
**Checkpoint:** packaged initialization checkpoint, identified in M01 as random initialization.  
**Historical evaluation dates:** 12–13 November 2026.  
**Benchmark suite:** four existing evaluators; 60 total cases/scenarios, 24 conversation turns.

## Recorded baseline

| Benchmark | Sample | Machine-scored result | Interpretation |
|---|---:|---:|---|
| English conversation | 12 scenarios / 24 turns / 38 checks | 4/12 scenarios compliant (33.3%); 27/38 checks passed (71.1%) | Lexical/structural compliance only; conversation quality not assessed. |
| Instruction following | 12 cases / 16 checks | 0/12 cases fully compliant (0%); 2/16 checks passed (12.5%) | Heuristic/format compliance only; answer quality not assessed. |
| Mathematics and reasoning | 12 cases | 0/12 correct (0%) | Exact final-answer extraction; reasoning quality not assessed. |
| Programming and cybersecurity | 24 cases / 97 concepts | 0/24 fully correct (0%); 1/97 concepts matched (1.03%) | Concept keyword coverage; technical accuracy and cybersecurity safety require human review. |

## Source artifacts

- evaluation/results/agron2_initial_english_conversation.json
- evaluation/results/agron2_initial_instruction_following.json
- evaluation/results/agron2_initial_mathematics_reasoning.json
- evaluation/results/agron2_initial_programming_cybersecurity.json

These are retained unchanged as historical baseline artifacts.

## Interpretation and limits

- The model is randomly initialized and is not a usable trained language model. The low scores are expected diagnostic evidence, not a meaningful comparison against a trained candidate.
- The evaluators do not measure full semantic correctness. Required terms and concept matches can reward shallow keyword inclusion; exact final-answer checks do not evaluate reasoning quality.
- The benchmark is small and not statistically representative of general language capability.
- Human review has not been performed. No subjective quality or cybersecurity safety score is available.
- The suite does not yet cover tool use, persistent memory, or multi-agent task completion. Those capabilities are marked not implemented rather than assigned zero scores.
- No product-quality threshold is set in this milestone until a trained candidate and reliable baseline can be evaluated.

## M04 action

The versioned manifest in evaluation/benchmark_manifest.json formalizes the existing benchmark scope and its scoring limitations. New reports add source revision, model and tokenizer fingerprints where available, model configuration, generation configuration, and runtime environment metadata. The inference benchmark measures end-to-end latency for an already loaded generator; model-load cold start and time-to-first-token are explicitly unavailable with the current non-streaming API.
