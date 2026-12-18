# Agron 2 — Full Project Checklist

> **Purpose:** The complete, evidence-driven roadmap for building Agron 2 into (1) a capable, independently trained language model and (2) a reliable autonomous AI system built around that model.
>
> **Planning rule:** This is the target scope, not a claim that the work is already complete. Existing code, checklists, and architecture labels count as implemented only after inspection, tests, and measurable evidence. Check items only when the acceptance evidence is recorded.
>
> **Execution direction:** The roadmap is designed backwards from the finished product (Milestone 15 → Milestone 1), while implementation proceeds forwards from the foundation (Milestone 1 → Milestone 15).

---

## Project-wide definition of done

- [ ] The language model can hold coherent multi-turn conversations and follow instructions reliably.
- [ ] Model weights are trained and released with documented data, tokenizer, configuration, training recipe, and evaluation results.
- [ ] The system can plan and complete multi-step tasks using authorized tools, memory, and specialist agents.
- [ ] The system verifies important outputs, communicates uncertainty, and asks for approval before consequential actions.
- [ ] Memory is persistent, useful, inspectable, correctable, and subject to retention/deletion controls.
- [ ] The system runs reproducibly on supported local and hosted environments.
- [ ] APIs, user interface, deployment, monitoring, security, documentation, and recovery procedures are production-ready.
- [ ] ARIE can propose and test improvements in isolated experiments, but cannot silently rewrite or promote the production model.
- [ ] All release claims are backed by reproducible tests and benchmark reports.

## Project-wide engineering rules

- [ ] Follow **Understand → Design → Implement → Test → Measure → Document → Commit** for every meaningful change.
- [ ] Keep stable production paths separate from experiments and prototypes.
- [ ] Prefer one dependable primary language-model architecture; retain alternate architectures only when comparative experiments show value.
- [ ] Do not scale training until tokenizer, data pipeline, loss, attention, generation, and checkpoint recovery are validated.
- [ ] Version datasets, tokenizer, model configuration, checkpoints, evaluation sets, and experiment metadata.
- [ ] Preserve known-good checkpoints and support rollback.
- [ ] Make runs reproducible: record seeds, code revision, configuration, data version, environment, hardware, and metrics.
- [ ] Never commit secrets, credentials, private user data, or unlicensed datasets.
- [ ] Treat web content, files, tool outputs, and generated code as untrusted input.
- [ ] Run untrusted code only in a restricted sandbox with resource and network limits.
- [ ] Require explicit permission for destructive, external, financial, account, or otherwise consequential actions.
- [ ] Use benchmark regression gates before promoting models or agent changes.
- [ ] Estimate compute, storage, time, and cost before large training runs.
- [ ] Record known limitations honestly; do not mark a feature complete because a file or class exists.

---

# Part I — Finished-product milestones (reverse plan)

## M15 — Complete Agron 2.0 product

### M15.1 Product integration
- [ ] Integrate the language model, inference runtime, reasoning layer, memory, tools, agents, and orchestration.
- [ ] Define stable interfaces between every subsystem.
- [ ] Ensure the user-facing controller can route requests to the correct capability.
- [ ] Ensure failures in one subsystem do not crash the entire application.
- [ ] Add end-to-end tests for common and complex user journeys.

### M15.2 User experience
- [ ] Build a clean chat interface.
- [ ] Support streaming responses where available.
- [ ] Show tool activity and task progress transparently.
- [ ] Allow users to stop, pause, resume, and cancel tasks.
- [ ] Show citations or source references when retrieval/web sources are used.
- [ ] Provide controls for memory review, correction, and deletion.
- [ ] Provide clear error, timeout, and approval states.
- [ ] Make the interface usable on desktop and mobile layouts.

### M15.3 Product reliability and release
- [ ] Add authentication and authorization if multi-user hosting is supported.
- [ ] Add rate limits, abuse protection, and resource quotas.
- [ ] Add monitoring, structured logs, metrics, and alerting.
- [ ] Add backup and restore procedures for application data and memory.
- [ ] Run security, privacy, performance, and end-to-end release checks.
- [ ] Publish versioned release notes and known limitations.
- [ ] Complete a release candidate review and rollback drill.

**Exit gate:** A clean installation can run the complete product; core journeys pass end-to-end tests; release artifacts and rollback instructions are available.

## M14 — Deployment, packaging, and distribution

### M14.1 Model packaging
- [ ] Define a versioned model artifact format.
- [ ] Package model weights, tokenizer, model configuration, generation defaults, and metadata together.
- [ ] Verify checksums and artifact integrity.
- [ ] Document model license, training-data limitations, and intended use.
- [ ] Publish a model card and reproducible loading example.

### M14.2 Inference distribution
- [ ] Provide a supported Python loading interface.
- [ ] Support CPU inference where practical.
- [ ] Support compatible GPU inference.
- [ ] Validate precision and quantization options against quality.
- [ ] Provide batching and streaming generation interfaces.
- [ ] Document memory and hardware requirements.

### M14.3 Service deployment
- [ ] Provide a REST API.
- [ ] Provide streaming API behavior and error semantics.
- [ ] Add health/readiness endpoints.
- [ ] Containerize supported deployments where appropriate.
- [ ] Add deployment configuration and environment-variable documentation.
- [ ] Add secrets management; never store credentials in source control.
- [ ] Add persistent storage and backup configuration where required.
- [ ] Add automated deployment and smoke tests.
- [ ] Test upgrades, rollback, and clean reinstall.

### M14.4 Distribution and documentation
- [ ] Publish source package and installation instructions.
- [ ] Publish model artifacts to the selected model registry when ready.
- [ ] Document local, notebook, and hosted deployment paths.
- [ ] Document API authentication, limits, and examples.
- [ ] Document supported hardware, software versions, and known limitations.

**Exit gate:** Another developer can install, load, serve, test, upgrade, and roll back Agron 2 using the published instructions.

## M13 — ARIE: Agron Recursive Improvement Engine

### M13.1 Inspection and diagnosis
- [ ] Define ARIE's scope and permission boundaries.
- [ ] Collect benchmark results, error cases, latency, memory, and training diagnostics.
- [ ] Identify recurring failure patterns and rank them by impact.
- [ ] Distinguish model failures from data, prompt, tool, and infrastructure failures.
- [ ] Maintain a traceable issue and experiment history.

### M13.2 Hypothesis generation
- [ ] Generate improvement hypotheses from measured weaknesses.
- [ ] State the expected benefit, risks, cost, and affected components.
- [ ] Identify the smallest experiment that can test each hypothesis.
- [ ] Reject proposals that lack a measurable success criterion.
- [ ] Require human review for high-impact or expensive experiments.

### M13.3 Isolated experimentation
- [ ] Create reproducible experiment configurations.
- [ ] Run experiments in isolated branches, containers, or sandboxes.
- [ ] Limit CPU, GPU, memory, storage, network, and execution time.
- [ ] Keep production weights and user data inaccessible to untrusted experiments.
- [ ] Record code revision, dataset version, seed, configuration, and artifacts.
- [ ] Compare each experiment against a fixed baseline.

### M13.4 Validation and promotion
- [ ] Run the full relevant evaluation suite.
- [ ] Check for regressions, safety failures, data leakage, and benchmark contamination.
- [ ] Require minimum improvement and acceptable confidence before promotion.
- [ ] Produce a human-readable experiment report.
- [ ] Require approval before production promotion.
- [ ] Preserve the previous stable model and support immediate rollback.
- [ ] Never allow autonomous self-modification of production code or weights without the defined review and release gates.

**Exit gate:** ARIE can discover weaknesses, run bounded experiments, report evidence, and recommend a controlled promotion; it cannot bypass safety or release controls.

## M12 — Autonomous intelligence and multi-agent system

### M12.1 Executive controller
- [ ] Classify incoming requests by intent, complexity, risk, and required capabilities.
- [ ] Decide whether to answer directly, retrieve information, use a tool, or delegate.
- [ ] Maintain task state and a clear user-visible status.
- [ ] Route work to the correct model, specialist, or tool.
- [ ] Apply permission and approval policies before execution.

### M12.2 Planning and task decomposition
- [ ] Convert goals into explicit sub-tasks.
- [ ] Track dependencies, prerequisites, and completion conditions.
- [ ] Estimate time, resource needs, and uncertainty.
- [ ] Support sequential and parallel execution where safe.
- [ ] Re-plan when new information or failures occur.
- [ ] Detect loops, stalled tasks, and unnecessary work.

### M12.3 Agent framework
- [ ] Define a common agent interface and capability registry.
- [ ] Build specialist agents only for validated use cases.
- [ ] Define agent inputs, outputs, permissions, and resource budgets.
- [ ] Support structured handoffs and shared task state.
- [ ] Prevent agents from escalating their own privileges.
- [ ] Record agent decisions and tool actions for audit.

### M12.4 Execution supervision
- [ ] Monitor progress, timeouts, and resource use.
- [ ] Retry only when retrying is safe and useful.
- [ ] Recover from tool and agent failures.
- [ ] Verify sub-task results before accepting them.
- [ ] Resolve conflicting agent outputs through evidence and explicit policy.
- [ ] Ask the user for clarification or approval when required.
- [ ] Produce a final summary of completed work and remaining limitations.

**Exit gate:** The system completes a fixed suite of multi-step tasks with reliable planning, bounded execution, verification, and safe recovery.

## M11 — Tool-use ecosystem

### M11.1 Tool contract
- [ ] Define a common tool schema and invocation protocol.
- [ ] Validate arguments and outputs against schemas.
- [ ] Add tool discovery and capability descriptions.
- [ ] Add permission scopes and per-tool authorization.
- [ ] Add timeouts, retries, rate limits, and cancellation.
- [ ] Log calls, results, errors, and provenance without leaking secrets.

### M11.2 Core tools
- [ ] Build safe calculator and structured computation support.
- [ ] Build sandboxed Python execution.
- [ ] Build restricted terminal/code execution.
- [ ] Build file reading and writing with explicit path boundaries.
- [ ] Build retrieval and web-search integration.
- [ ] Build database interfaces with least-privilege access.
- [ ] Build API connectors with scoped credentials.
- [ ] Add additional tools only when they solve a demonstrated user need.

### M11.3 Tool reasoning and safety
- [ ] Teach the model when a tool is needed and when it is not.
- [ ] Parse tool calls robustly.
- [ ] Handle malformed calls and invalid arguments.
- [ ] Interpret results and distinguish tool output from verified facts.
- [ ] Defend against prompt injection in retrieved content.
- [ ] Require confirmation for destructive or externally consequential actions.
- [ ] Test tool selection, argument accuracy, result interpretation, and refusal boundaries.

**Exit gate:** The model can select and use authorized tools reliably, explain relevant actions, and recover safely from failures.

## M10 — Persistent memory system

### M10.1 Memory types and data model
- [ ] Define working memory for the current task.
- [ ] Define episodic memory for relevant past interactions and events.
- [ ] Define semantic memory for stable facts and concepts.
- [ ] Define long-term user/project memory with explicit policies.
- [ ] Define structured schemas, provenance, timestamps, and confidence.

### M10.2 Storage and retrieval
- [ ] Select storage appropriate to structured and unstructured memory.
- [ ] Add embeddings/vector retrieval if justified by evaluation.
- [ ] Add keyword and metadata filtering.
- [ ] Rank memories by relevance, recency, confidence, and task context.
- [ ] Retrieve only the minimum relevant information.
- [ ] Keep memory retrieval inspectable and traceable.

### M10.3 Memory maintenance
- [ ] Summarize long interactions without losing important constraints.
- [ ] Deduplicate repeated information.
- [ ] Detect contradictions and stale facts.
- [ ] Support correction and updating.
- [ ] Separate user-provided facts from model inferences.
- [ ] Avoid storing sensitive information unless explicitly permitted and necessary.
- [ ] Define retention, export, and deletion behavior.
- [ ] Ensure deletion propagates to indexes and derived stores where applicable.

### M10.4 Memory evaluation
- [ ] Create cross-session retrieval benchmarks.
- [ ] Test relevant recall and irrelevant-memory suppression.
- [ ] Test updates, contradictions, and deletion.
- [ ] Test privacy boundaries and multi-user isolation.
- [ ] Measure retrieval latency and storage cost.

**Exit gate:** Memory improves multi-session task performance while remaining controllable, auditable, and privacy-aware.

## M09 — Reasoning and specialized capabilities

### M09.1 Reasoning foundation
- [ ] Define a reasoning interface independent of the base model.
- [ ] Implement task decomposition and intermediate-state tracking.
- [ ] Add explicit uncertainty and confidence handling.
- [ ] Add answer verification and consistency checks.
- [ ] Prevent unsupported reasoning traces from being presented as evidence.

### M09.2 Specialist capabilities
- [ ] Mathematics: arithmetic, algebra, and progressively harder problems.
- [ ] Coding: generation, explanation, debugging, and test-driven repair.
- [ ] Science: concept explanation, quantitative problems, and source-grounded answers.
- [ ] Logic: constraints, deduction, and structured puzzles.
- [ ] Research: retrieval, evidence comparison, synthesis, and citation.
- [ ] Data analysis: structured data inspection and reproducible computation.
- [ ] Add domain specialists only with dedicated data and benchmarks.

### M09.3 External reasoning methods
- [ ] Integrate calculators and symbolic solvers where appropriate.
- [ ] Evaluate search and tree-search methods on suitable tasks.
- [ ] Evaluate retrieval-augmented generation for knowledge-intensive tasks.
- [ ] Evaluate code execution for computational verification.
- [ ] Compare each method against a simpler baseline.
- [ ] Use the least complex method that meets the quality target.

### M09.4 Verification
- [ ] Verify math with independent computation where possible.
- [ ] Run generated code against tests in a sandbox.
- [ ] Check research claims against sources.
- [ ] Detect contradictions and missing assumptions.
- [ ] Communicate uncertainty and unresolved parts.

**Exit gate:** Each specialist capability meets its benchmark target and can identify when it needs external verification.

## M08 — Instruction tuning, alignment, and behavior training

### M08.1 Instruction data
- [ ] Define the supported conversation and instruction formats.
- [ ] Build high-quality single-turn and multi-turn instruction data.
- [ ] Include task diversity: writing, explanation, reasoning, math, code, science, and structured output.
- [ ] Add tool-use examples only after tool schemas are stable.
- [ ] Add refusal, privacy, and safe-completion examples.
- [ ] Filter low-quality, duplicated, malformed, and unsafe records.

### M08.2 Supervised fine-tuning
- [ ] Verify base checkpoint and tokenizer compatibility.
- [ ] Verify prompt/response masking and loss calculation.
- [ ] Create leakage-resistant train, validation, and test splits.
- [ ] Run a tiny overfit test before a full SFT run.
- [ ] Run reproducible SFT with logged configuration and metrics.
- [ ] Evaluate multi-turn coherence and instruction adherence.
- [ ] Save resumable checkpoints and optimizer/scheduler state.
- [ ] Compare against the untuned base model.

### M08.3 Preference and behavior optimization
- [ ] Collect preference comparisons with clear quality criteria.
- [ ] Evaluate DPO or another suitable preference-optimization method.
- [ ] Confirm data quality and split integrity before training.
- [ ] Measure helpfulness, correctness, calibration, and refusal behavior.
- [ ] Check for reward hacking and regressions.
- [ ] Keep preference tuning optional until SFT and base quality are sound.

### M08.4 Regression and safety
- [ ] Run the full fixed benchmark suite after every candidate.
- [ ] Test hallucination, prompt injection, privacy, and harmful-request handling.
- [ ] Test instruction hierarchy and conflicting instructions.
- [ ] Reject candidates that improve one metric by causing unacceptable regressions.

**Exit gate:** Instruction-tuned model demonstrates repeatable improvement over the base checkpoint without unacceptable safety or capability regressions.

## M07 — Pretrained language model

### M07.1 Tokenizer
- [ ] Select and document tokenizer algorithm and vocabulary strategy.
- [ ] Define special tokens, end-of-sequence, padding, and unknown-token behavior.
- [ ] Train or validate tokenizer against licensed, representative text.
- [ ] Test encode/decode round trips and Unicode handling.
- [ ] Measure token fertility, vocabulary coverage, and sequence lengths.
- [ ] Freeze and version tokenizer before major training runs.

### M07.2 Primary model architecture
- [ ] Choose and document the primary production architecture.
- [ ] Validate embedding dimensions and vocabulary compatibility.
- [ ] Validate positional encoding/embedding behavior.
- [ ] Validate causal attention masks and attention implementation.
- [ ] Validate normalization, residual paths, and feed-forward blocks.
- [ ] Validate initialization and parameter counts.
- [ ] Keep experimental architectures behind comparable benchmarks.

### M07.3 Training objective and loop
- [ ] Validate next-token prediction and shifted labels.
- [ ] Validate padding and loss masking.
- [ ] Verify loss numerically on a tiny known batch.
- [ ] Verify gradients are finite and parameters update.
- [ ] Demonstrate the model can overfit a tiny dataset.
- [ ] Implement efficient batching and sequence packing where appropriate.
- [ ] Track training and validation loss.
- [ ] Detect divergence, NaNs, and overfitting.

### M07.4 Generation and inference
- [ ] Validate autoregressive generation step by step.
- [ ] Validate EOS stopping and maximum-length handling.
- [ ] Implement temperature, top-k, and top-p sampling.
- [ ] Implement repetition controls only with measured benefit.
- [ ] Validate deterministic greedy generation.
- [ ] Test batch and single-prompt generation.
- [ ] Test CPU and supported GPU execution.
- [ ] Fix corrupted, repetitive, or garbled output before scaling.

### M07.5 Model checkpoint
- [ ] Save model weights and complete configuration.
- [ ] Save tokenizer version and metadata.
- [ ] Validate save/load equivalence.
- [ ] Support resumable training checkpoints.
- [ ] Document inference and checkpoint compatibility.

**Exit gate:** The model passes unit tests, tiny-dataset overfit, checkpoint round-trip, generation sanity checks, and a reproducible baseline evaluation.

## M06 — Scalable and reproducible training infrastructure

### M06.1 Hardware and profiling
- [ ] Detect available CPU, GPU, memory, and accelerator features.
- [ ] Benchmark forward, backward, and optimizer steps.
- [ ] Measure peak memory and throughput.
- [ ] Estimate training time and compute cost before large runs.

### M06.2 Training reliability
- [ ] Centralize validated training configuration.
- [ ] Implement mixed precision with safe fallbacks.
- [ ] Implement gradient accumulation and clipping.
- [ ] Implement optimizer and scheduler configuration.
- [ ] Implement warmup and learning-rate schedules.
- [ ] Implement efficient data loading and deterministic shuffling.
- [ ] Add optional activation/gradient checkpointing.
- [ ] Log loss, learning rate, throughput, memory, and gradient health.

### M06.3 Checkpointing and recovery
- [ ] Save model, optimizer, scheduler, scaler, step, epoch, and RNG state.
- [ ] Write checkpoints atomically.
- [ ] Validate checkpoint integrity.
- [ ] Resume from interruption and reproduce expected next steps.
- [ ] Retain best, latest, and milestone checkpoints.
- [ ] Define retention and backup policies.

### M06.4 Compute environments
- [ ] Support local development and small test runs.
- [ ] Support notebook/Colab experiments where practical.
- [ ] Keep persistent artifacts in durable storage.
- [ ] Document environment setup and GPU limitations.
- [ ] Keep training provider-agnostic.
- [ ] Add multi-GPU/distributed training only when scale requires it.

**Exit gate:** A training run can be reproduced, monitored, interrupted, resumed, and cost-estimated.

## M05 — Curated and versioned training data

**Status: ACTIVE — sole active milestone.** See [M05_WORK_PLAN.md](M05_WORK_PLAN.md) and [M05_SOURCE_GOVERNANCE_AUDIT.md](M05_SOURCE_GOVERNANCE_AUDIT.md). Full CPU CI passed in [run #137](https://github.com/Njap-png/Agron2/actions/runs/49760900497). Canonical source IDs were added to seven acquisition manifests; this is metadata reconciliation only. No source has been newly approved and no training is authorized.

### M05.1 Source governance
- [x] Create a dataset source registry. (Existing registry audited; see M05_SOURCE_GOVERNANCE_AUDIT.md.)
- [ ] Record source, license, permitted use, collection date, and provenance.
- [ ] Reject data with unclear or incompatible rights.
- [ ] Define privacy and sensitive-data handling rules.

### M05.2 Ingestion and normalization
- [ ] Build repeatable ingestion pipelines.
- [ ] Normalize text encoding and formats.
- [ ] Extract useful text from supported source formats.
- [ ] Detect malformed, empty, corrupted, and non-target records.
- [ ] Preserve provenance through transformations.

### M05.3 Quality and safety filtering
- [ ] Remove exact duplicates.
- [ ] Detect near-duplicates.
- [ ] Filter spam, boilerplate, low-quality, and machine-corrupted text.
- [ ] Detect and handle personal or sensitive information.
- [ ] Apply safety and harmful-content policies.
- [ ] Score quality and classify by domain/language.
- [ ] Inspect representative samples manually.

### M05.4 Dataset composition
- [ ] Measure language, domain, length, and token distributions.
- [ ] Balance data according to the intended model scope.
- [ ] Create train/validation/test splits.
- [ ] Prevent document and benchmark leakage across splits.
- [ ] Create manifests with hashes and counts.
- [ ] Version every processed dataset.
- [ ] Record preprocessing code and configuration.
- [ ] Produce a data quality report before training.

**Exit gate:** Every training dataset has documented provenance, permissions, statistics, quality checks, version, and leakage-resistant splits.

**Evidence update (2026-12-16):** The source registry exists and has been audited. Canonical `source_id` fields are now present in the seven existing acquisition manifests used by the tokenizer provenance audit. Source revisions, record-level provenance, rights/content/access approvals, privacy filtering, quality statistics, versioned rebuilds, and leakage-resistant splits remain incomplete; therefore the remaining checklist items stay unchecked.

## M04 — Evaluation and quality assurance

**Status: DONE — scoped work-plan exit gate passed.** See [M04_WORK_PLAN.md](M04_WORK_PLAN.md), [M04_EVALUATION_QUALITY_REPORT.md](M04_EVALUATION_QUALITY_REPORT.md), and [CI run #116](https://github.com/Njap-png/Agron2/actions/runs/49752554739). The broader wishlist below retains unchecked items for capabilities not implemented or not measurable yet (including human review execution, CUDA/multi-Python coverage, tool/memory/agent benchmarks, long-context, science/logic and time-to-first-token); these are not represented as completed.

### M04.1 Software quality tests
- [ ] Inventory existing tests and identify untested critical paths.
- [ ] Add unit tests for tokenizer, model, loss, generation, and checkpointing.
- [ ] Add integration tests for training and inference pipelines.
- [ ] Add regression tests for every fixed defect.
- [ ] Add CI for supported Python versions and environments.
- [ ] Add formatting, linting, and static checks.
- [ ] Add dependency and secret scanning.

### M04.2 Model benchmarks
- [ ] Create a fixed, versioned benchmark suite.
- [ ] Test general conversation and multi-turn coherence.
- [ ] Test instruction following and structured outputs.
- [ ] Test mathematics and quantitative reasoning.
- [ ] Test coding, debugging, and code explanation.
- [ ] Test science and factual knowledge.
- [ ] Test logic and constraint solving.
- [ ] Test long-context behavior.
- [ ] Test refusal, privacy, and prompt-injection resistance.
- [ ] Test tool selection and execution.
- [ ] Test memory retrieval and multi-step agent tasks.
- [ ] Separate automatic metrics from human review.
- [ ] Report sample sizes, scoring rubrics, and uncertainty.

### M04.3 System benchmarks
- [ ] Measure latency and time to first token.
- [ ] Measure tokens per second and throughput.
- [ ] Measure CPU/GPU and memory use.
- [ ] Measure tool and agent task completion rates.
- [ ] Measure failure recovery and timeout behavior.
- [ ] Track cost per representative workload.

### M04.4 Reporting and release gates
- [ ] Save machine-readable results and readable reports.
- [ ] Compare each candidate against a stable baseline.
- [ ] Track regressions across releases.
- [ ] Define minimum thresholds only after a reliable baseline exists.
- [ ] Require all critical tests to pass before release.

**Exit gate:** Every model/system change can be compared against a repeatable benchmark and software test baseline.

## M03 — Reliable core model and inference architecture

**Status: DONE — evidence:** [M03_RELIABLE_CORE_MODEL.md](M03_RELIABLE_CORE_MODEL.md); [full CPU CI run #80](https://github.com/Njap-png/Agron2/actions/runs/49729284644); [M03 closeout CI run #81](https://github.com/Njap-png/Agron2/actions/runs/49730694911).

### M03.1 Configuration and interfaces
- [x] Define typed, validated model configuration.
- [x] Define stable tokenizer, model, generation, and checkpoint interfaces.
- [x] Validate configuration compatibility and defaults.
- [x] Keep experimental components from silently changing production behavior.

### M03.2 Core components
- [x] Validate token embeddings and output projection.
- [x] Validate positional representation.
- [x] Validate attention and causal masking.
- [x] Validate feed-forward layers.
- [x] Validate normalization and residual connections.
- [x] Validate parameter initialization and model dimensions.
- [x] Validate forward pass shapes and numerical stability.
- [x] Validate loss and gradient flow.

### M03.3 Generation
- [x] Define generation API and defaults.
- [x] Implement greedy and sampling strategies.
- [x] Implement stop tokens and length constraints.
- [x] Implement safe batching; KV cache is not implemented and this limitation is documented.
- [x] Validate deterministic behavior under fixed settings.
- [x] Add generation tests for empty, short, long, and malformed prompts.

### M03.4 Checkpoint compatibility
- [x] Define checkpoint schema and version.
- [x] Validate model/tokenizer/config matching.
- [x] Provide clear errors for incompatible checkpoints.
- [x] No schema migration was required for version 1; unsupported versions are rejected. Add migration tests when a later schema version is introduced.

**Exit gate:** Core model and inference components have documented contracts and passing tests. **PASSED.**

## M02 — Engineering foundation

### M02.1 Repository structure and standards
- [x] Document current structure before moving files.
- [x] Define module boundaries and dependency direction.
- [x] Consolidate duplicate or conflicting implementations.
- [x] Establish configuration conventions.
- [x] Establish logging and error-handling conventions.
- [x] Establish code style and naming conventions.

### M02.2 Developer workflow
- [x] Document clean environment setup.
- [x] Pin or constrain dependencies appropriately.
- [x] Add development and test dependencies.
- [x] Add automated test commands.
- [x] Add lint, format, type-check, and security-check commands.
- [x] Add CI workflow.
- [x] Add contribution and branching guidance.

### M02.3 Reliability and security
- [x] Validate input boundaries and file paths.
- [x] Keep secrets in environment/secret stores.
- [x] Add dependency vulnerability checks.
- [x] Add safe logging and redaction.
- [x] Define artifact and data backup procedures.
- [x] Define release and versioning conventions.

### M02.4 Documentation
- [x] Maintain README with current setup and status.
- [x] Maintain architecture documentation.
- [x] Maintain configuration reference.
- [x] Maintain training and inference guides.
- [x] Maintain troubleshooting guide.
- [x] Maintain changelog and technical-debt register.

**Exit gate:** A new contributor can install the project, run tests, understand the architecture, and make a safe, reviewable change.

## M01 — Repository baseline and technical audit

### M01.1 Repository inventory
- [x] Confirm repository, default branch, permissions, and working state.
- [x] Inventory every directory and important file.
- [x] Identify entry points, configs, scripts, tests, workflows, and documentation.
- [x] Map dependencies between modules.
- [x] Identify duplicate, abandoned, experimental, and production code.
- [x] Identify large artifacts and generated files.

### M01.2 Implementation verification
- [x] Inspect tokenizer implementation and tests.
- [x] Inspect primary model architecture and attention masks.
- [x] Inspect generation and reproduce current output behavior.
- [x] Inspect pretraining loop and objective.
- [x] Inspect SFT pipeline, data manifests, and checkpoint loader.
- [x] Inspect dataset counts, provenance, quality, and splits.
- [x] Inspect checkpoint availability and compatibility.
- [x] Inspect evaluation scripts and historical reports.
- [x] Inspect memory, agent, tool, and improvement modules without assuming their maturity.
- [x] Inspect security boundaries and dependency health.

### M01.3 Baseline execution
- [x] Install dependencies in a clean environment.
- [x] Run the existing test suite.
- [x] Record failures and skipped tests.
- [x] Run a tiny model forward/loss test.
- [x] Run a tiny training/overfit test where feasible.
- [x] Run generation sanity checks.
- [x] Run checkpoint save/load checks.
- [x] Run the existing evaluation suite and preserve results.
- [x] Record hardware and runtime limitations.

### M01.4 Audit outputs
- [x] Produce a verified implementation inventory.
- [x] Separate working, partial, broken, unverified, and missing components.
- [x] Create a dependency and risk map.
- [x] Create a prioritized defect list.
- [x] Identify the first critical blocker.
- [x] Create an implementation plan with effort and resource estimates.
- [x] Update this checklist with evidence and links to tests/commits.

**Exit gate:** We have an evidence-backed understanding of the repository and a ranked, actionable repair backlog.

---

# Part II — First execution backlog

These tasks start the actual engineering work after this roadmap is committed.

- [x] **A01 — Full repository audit:** inspect tree, default branch, history, configuration, workflows, and module ownership.
- [x] **A02 — Test baseline:** inventory and run tests; record exact failures and environment.
- [x] **A03 — Tokenizer audit:** test encode/decode, special tokens, Unicode, padding, and vocabulary boundaries.
- [x] **A04 — Generation diagnosis:** reproduce corrupted/repetitive output; isolate tokenizer, weights, prompt formatting, decoding, and sampling causes.
- [x] **A05 — Architecture audit:** inspect forward pass, tensor shapes, causal mask, attention, residuals, and normalization.
- [x] **A06 — Training audit:** verify next-token targets, shifted labels, masking, loss, gradients, and optimizer updates.
- [x] **A07 — Fine-tuning/checkpoint audit:** verify SFT data flow, splits, resume behavior, checkpoint contents, and loader compatibility.
- [x] **A08 — Data audit:** verify dataset counts, source licenses, provenance, filtering, duplicates, and split leakage.
- [x] **A09 — Reproducible baseline:** run and preserve a small benchmark with exact config, seed, code revision, and environment.
- [x] **A10 — Technical audit report:** rank blockers by severity, impact, dependency, effort, and risk; define the first repair.

---

# Part III — Implementation sequence and dependencies

Implementation proceeds in this order. Work may overlap only when dependencies are clear.

1. **Foundation:** M01 repository audit, then M02 engineering fixes needed for safe iteration.
2. **Correctness before scale:** M03 core model and M04 tests/evaluation; repair generation and checkpoint defects.
3. **Data and training:** M05 data pipeline, M06 training reliability, M07 validated pretraining.
4. **Useful model behavior:** M08 instruction tuning, then M09 reasoning and specialist capabilities.
5. **System capabilities:** M10 memory and M11 tools, with their own privacy and safety tests.
6. **Autonomy:** M12 executive controller, planning, agents, verification, and recovery.
7. **Controlled improvement:** M13 ARIE after stable benchmarks, experiment isolation, and release gates exist.
8. **Product release:** M14 packaging/deployment, then M15 complete product integration and release.

## Dependency rules

- [ ] Tokenizer and model correctness precede large-scale pretraining.
- [ ] Dataset governance and leakage checks precede training on new corpora.
- [ ] Reproducible checkpointing precedes long GPU runs.
- [ ] A stable base model and evaluation suite precede serious SFT/preference optimization.
- [ ] Stable tool schemas precede tool-use training and autonomous orchestration.
- [ ] Memory privacy and retrieval tests precede persistent user memory.
- [ ] Verification and permissions precede autonomous external actions.
- [ ] ARIE isolation and rollback precede any automated experiment promotion.
- [ ] Deployment automation and monitoring precede public production release.

---

# Part IV — Quality targets and release gates

The following are **provisional product goals**, not current performance claims. We will finalize thresholds after the baseline suite, scoring rubrics, and sample sizes are established.

- [ ] Curated conversation quality: target at least 95% acceptable responses on the agreed evaluation set.
- [ ] Instruction following: target at least 90%.
- [ ] Basic/intermediate mathematics: target at least 85%.
- [ ] Coding task suite: target at least 85%.
- [ ] Reasoning task suite: target at least 85%.
- [ ] Controlled memory retrieval: target at least 95%.
- [ ] Tool-use task suite: target at least 90%.
- [ ] Multi-step autonomous task suite: target at least 85%.
- [ ] No unresolved critical security, privacy, data-rights, or data-loss defects.
- [ ] No release candidate may regress critical safety or core-quality metrics beyond agreed tolerances.
- [ ] Report dataset size, benchmark version, sample size, rubric, confidence/uncertainty, and known limitations alongside every score.
- [ ] Use human review for subjective quality; do not treat simple rule checks as proof of intelligence.

## Required release evidence

- [ ] Source revision and release tag.
- [ ] Model and tokenizer versions/checksums.
- [ ] Training configuration and data manifests.
- [ ] Reproducible evaluation report.
- [ ] Software test and CI results.
- [ ] Security/privacy review.
- [ ] Hardware and deployment requirements.
- [ ] Known limitations and intended-use statement.
- [ ] Upgrade, backup, and rollback instructions.

---

# Part V — Living project records

Maintain these records as the project evolves:

- [ ] `full_checklist.md` — this complete roadmap and evidence checklist.
- [ ] `PROJECT_CHECKLIST.md` — concise current status and next actions, kept synchronized with this roadmap.
- [ ] `ROADMAP.md` — milestone sequence, dependencies, and release targets.
- [ ] `ARCHITECTURE.md` — current verified architecture and subsystem contracts.
- [ ] `EXPERIMENT_LOG.md` — training, evaluation, and ARIE experiments.
- [ ] `TECHNICAL_DEBT.md` — defects, risks, workarounds, and planned cleanup.
- [ ] Dataset registry/manifests — sources, permissions, versions, hashes, and statistics.
- [ ] Benchmark history — immutable results for each candidate and release.
- [ ] Model cards/release notes — artifact details, evaluation, limitations, and changes.

## Status legend

Use these labels in notes and reports:

- **NOT STARTED** — no work or evidence yet.
- **IN PROGRESS** — work is underway; not accepted.
- **BLOCKED** — cannot proceed until a dependency or decision is resolved.
- **NEEDS VERIFICATION** — code or artifacts exist, but behavior has not been proven.
- **DONE** — acceptance criteria passed and evidence is recorded.
- **DEFERRED** — intentionally postponed with a reason.

## Current project status at the time this roadmap is added

- [x] M01 and M02 are marked complete only against their recorded audit, implementation, and CI evidence; this checklist update records status, not independent new test results.
- [x] Existing architecture/checklist claims were independently inspected during M01; unresolved defects remain tracked in the audit and technical-debt records.
- [x] The evaluation evidence shows weak conversational results and corrupted/repetitive generations; generation quality remains an M03 priority.
- [x] Model and SFT configuration files exist, but no usable trained model or reproducible production training run is claimed.
- [x] M03 reliable core model and inference architecture completed with CI evidence.
- [x] M04 evaluation and quality assurance completed; report and CI run #116 recorded.
- [x] M05 curated and versioned training data activated as the sole active milestone; work plan recorded.
- [ ] Next engineering action: M05.1 source governance and registry audit.

---

**Guiding principle:** We are not trying to make the checklist look complete. We are building a system that demonstrably works, one verified milestone at a time.


---

# Part VI — Mandatory one-milestone-at-a-time execution protocol

This protocol governs every milestone. It overrides any temptation to begin later milestones early.

## A. Milestone control

- [ ] Declare exactly one milestone as **ACTIVE**.
- [ ] Keep every other milestone **NOT STARTED**, **BLOCKED**, or **NEEDS VERIFICATION** as appropriate.
- [ ] Before starting, read the milestone's full scope, dependencies, and exit gate.
- [ ] Create a milestone work plan listing sub-milestones, tasks, files likely affected, risks, tests, and evidence required.
- [ ] Identify existing implementation that may be reused, repaired, or retired.
- [ ] Do not expand scope mid-milestone without recording why and updating the plan.
- [ ] If a newly discovered issue belongs to a later milestone, record it in the backlog; do not start that work unless it blocks the active milestone.
- [ ] If a dependency from an earlier milestone is found broken, stop and resolve or formally reopen that earlier milestone before proceeding.

## B. Standard work cycle for every sub-milestone

1. **Inspect:** Read relevant code, configs, tests, history, and artifacts. Reproduce current behavior.
2. **Specify:** Write the expected behavior, interfaces, edge cases, and acceptance tests.
3. **Plan:** Identify the smallest safe implementation steps and affected files.
4. **Implement:** Make focused changes; avoid unrelated refactors.
5. **Test:** Run targeted tests first, then relevant integration and regression tests.
6. **Debug:** Fix failures and repeat the tests; do not hide or skip unexplained failures.
7. **Measure:** Capture quality, reliability, performance, and resource metrics where relevant.
8. **Review:** Inspect the diff for correctness, security, maintainability, and unintended changes.
9. **Document:** Update docs, configuration references, and evidence records.
10. **Commit:** Commit a coherent, tested unit of work with a descriptive message.

## C. Evidence required to mark a task DONE

- [ ] The implementation or configuration is present at the expected location.
- [ ] The intended behavior is demonstrated by a test or reproducible manual procedure.
- [ ] Relevant edge cases and failure behavior are tested.
- [ ] No unexplained test failures remain in the affected scope.
- [ ] Regression tests pass.
- [ ] Documentation reflects actual behavior.
- [ ] The commit or artifact reference is recorded.
- [ ] Any limitation or deferred item is explicitly documented.

A task may be marked **DONE** only when its evidence is recorded. If code exists but has not been tested, use **NEEDS VERIFICATION**. If tests fail, use **IN PROGRESS** or **BLOCKED**, not DONE.

## D. Formal milestone closeout review

A milestone is not complete until all of the following are true:

- [ ] Every required sub-milestone is DONE or explicitly resolved through an approved scope change.
- [ ] Every mandatory acceptance criterion passes.
- [ ] Relevant unit, integration, regression, and end-to-end tests pass.
- [ ] Security, privacy, data integrity, and failure handling have been reviewed where applicable.
- [ ] Performance/resource behavior is measured where relevant.
- [ ] Documentation and configuration references are updated.
- [ ] Known limitations and remaining technical debt are recorded.
- [ ] Changes are committed and the commit references are recorded.
- [ ] The milestone completion report is written.
- [ ] The next milestone's dependencies are confirmed ready.

Only then change the milestone status to **DONE** and activate the next milestone.

## E. Required milestone completion report

At the end of each milestone, produce a report containing:

- **Milestone:** identifier and name.
- **Outcome:** DONE, BLOCKED, or NOT DONE.
- **Scope delivered:** what changed and what was intentionally excluded.
- **Sub-milestones:** each status and evidence.
- **Tests:** exact commands/procedures, pass/fail counts, and environment.
- **Measurements:** benchmark, quality, latency, memory, or cost results where relevant.
- **Commits:** commit hashes and changed-file summary.
- **Defects:** fixed issues and unresolved issues.
- **Risks/limitations:** what users and developers must know.
- **Acceptance review:** criterion-by-criterion pass/fail.
- **Next step:** the next milestone may start only if the exit gate is satisfied.

## F. Change control and milestone reopening

- [ ] Keep changes within the active milestone unless a dependency forces otherwise.
- [ ] Do not silently rewrite earlier acceptance criteria to make a milestone appear complete.
- [ ] If a later discovery invalidates an earlier result, reopen the affected milestone and record the reason.
- [ ] Preserve stable commits/checkpoints before risky changes.
- [ ] Prefer small commits that can be reviewed and reverted independently.
- [ ] Never delete data, weights, or user artifacts without an explicit backup and approval.
- [ ] Do not deploy, publish, or promote a model merely because a training run completed.

## G. Progress reporting cadence

At the beginning of a milestone:
- [ ] State its objective, scope, dependencies, and exit gate.
- [ ] List the sub-milestones and the order in which they will be completed.
- [ ] Identify risks and the first concrete task.

During a milestone:
- [ ] Report what was inspected, changed, tested, and committed.
- [ ] Keep a clear list of completed tasks, remaining tasks, blockers, and decisions needed.
- [ ] Do not report a sub-milestone as complete without evidence.

At milestone close:
- [ ] Present the completion report.
- [ ] Confirm whether the exit gate passed.
- [ ] Ask for approval before moving to the next milestone if a material scope, cost, or product decision is required.

## H. Active milestone register

Only one row may be ACTIVE at a time.

| Milestone | Status | Rule |
|---|---|---|
| M01 — Repository baseline and technical audit | DONE | Evidence recorded in M01 audit and baseline artifacts |
| M02 — Engineering foundation | DONE | Evidence recorded in M02_ENGINEERING_FOUNDATION.md and CI run |
| M03 — Reliable core model and inference | DONE | Closeout evidence recorded in M03_RELIABLE_CORE_MODEL.md and CI run #81 |
| M04 — Evaluation and quality assurance | DONE | Closeout report M04_EVALUATION_QUALITY_REPORT.md; CI run #116 passed |
| M05 — Curated and versioned training data | ACTIVE | Sole active milestone; work plan M05_WORK_PLAN.md; no training authorized |
| M06 — Scalable training infrastructure | NOT STARTED | Wait for validated correctness and data |
| M07 — Pretrained language model | NOT STARTED | Wait for M03–M06 prerequisites |
| M08 — Instruction tuning and alignment | NOT STARTED | Wait for a validated base model |
| M09 — Reasoning and specialized capabilities | NOT STARTED | Wait for reliable model/evaluation foundation |
| M10 — Persistent memory | NOT STARTED | Wait for stable system interfaces |
| M11 — Tool-use ecosystem | NOT STARTED | Wait for stable model and tool contracts |
| M12 — Autonomous intelligence and agents | NOT STARTED | Wait for memory, tools, verification, and permissions |
| M13 — ARIE recursive improvement | NOT STARTED | Wait for benchmark, isolation, and release gates |
| M14 — Deployment and distribution | NOT STARTED | Wait for stable model/system artifacts |
| M15 — Complete Agron 2.0 product | NOT STARTED | Final integration and release |

**Ordering note:** Some test/evaluation work is a dependency that must be introduced earlier than its formal milestone. We may implement only the minimum prerequisite needed to validate the active milestone, while keeping the formal milestone sequence and closeout discipline intact. This does not authorize starting a second milestone.

## I. First active milestone: M01

M01 begins with repository discovery and verification, not feature development.

- [ ] A01 — Inventory the full repository tree, default branch, workflows, configs, entry points, tests, and important artifacts.
- [ ] A02 — Inventory and run the existing tests; record exact environment and failures.
- [ ] A03 — Inspect tokenizer behavior and test encode/decode invariants.
- [ ] A04 — Reproduce and isolate corrupted/repetitive generation.
- [ ] A05 — Inspect model forward pass, tensor dimensions, causal masking, and numerical stability.
- [ ] A06 — Inspect pretraining objective, labels, loss masking, gradients, and optimizer updates.
- [ ] A07 — Inspect SFT data flow, split manifests, checkpoint save/resume, and loading.
- [ ] A08 — Verify dataset counts, provenance, permissions, filtering, and leakage controls.
- [ ] A09 — Run a small reproducible baseline evaluation and preserve its artifacts.
- [ ] A10 — Publish the technical audit report and prioritized repair plan.

**M01 completion condition:** A01–A10 are evidenced, critical defects and dependencies are ranked, the current system status is accurate, and the next milestone can be planned from verified facts. No large-scale training or broad feature expansion begins during M01.


M05 follow-up evidence (2026-12-16): GSM8K's existing MIT notice file was verified and its stale notice-pending hold reason corrected in the provenance review and source registry. Historical acquisition revision and content review remain open. No rights approval or training eligibility is implied.

M05 implementation evidence (2026-12-16): Added a fail-closed cardinality check so supplied source-document ID arrays must map one-to-one to parsed records in both validation and processed-data building. Added a regression test confirming mismatches fail before output creation. Rights review, missing upstream IDs, immutable revisions, and dataset approvals remain open.

M05 implementation evidence (2026-12-16): All seven acquired dataset manifests were found to lack record-level `source_document_ids`. Dataset-level source IDs do not resolve this gap. Added explicit mapped/unmapped record counts and coverage ratio to validator and processed-build summaries, plus a regression test for partial mapping. Historical processed outputs remain untouched; lineage completeness remains an open exit criterion.


M05 CI evidence (2026-12-16): Full CPU quality workflow #165 passed all 15 steps, including complete pytest, lint, type checks, security scans, and dependency audit. [Run #165](https://github.com/Njap-png/Agron2/actions/runs/49772560558).

M05 follow-up evidence (2026-12-16): Historical source-revision investigation inspected all seven acquired dataset manifests, the original GSM8K manifest in Git history, and the current download/import code. All seven historical acquisition manifests lack an immutable upstream revision; the GSM8K manifest already lacked it in the 2026-11-12 commit. Its separate provenance review proves an exact match to pinned snapshot `740312add88f781978c0658806c59bc2815b9866`, but not that this was the original fetch revision. The other six sources lack equivalent snapshot-match evidence. Current downloader safeguards only future downloads and cannot reconstruct historical fetch revisions. Added [M05_REVISION_LINEAGE_AUDIT.md](M05_REVISION_LINEAGE_AUDIT.md); no current upstream hash was substituted. M05 remains ACTIVE.

M05 safeguard and CI evidence (2026-12-18): Added a pretraining-manifest guard and regression test that reject sources marked `excluded` or `excluded_evaluation_only`. The first full workflow (#172) exposed one unrelated numerical-tolerance edge case in the GAN Fréchet-distance test (6,602 passed, 2 skipped, 1 failed). Corrected identical-feature handling to return exact zero; full quality workflow #173 then passed all 15 main steps on commit `c5ccfe43f8a6fb32a956135305ac0f1a936fc54d`. [Run #173](https://github.com/Njap-png/Agron2/actions/runs/50275468831).

M05 critical data finding (2026-12-18): Read-only reconciliation of the historical processed manifest and SFT split shows 97 PhysGym records in the old 1,000-example science_physics corpus: 91 were assigned to train and 6 to validation. PhysGym is now explicitly evaluation-only, so the historical SFT split is not safe for training and its validation partition is contaminated. Preserve the old files unchanged; no training is permitted from this split. A future replacement must be a new versioned corpus/split after rights and provenance approval, excluding PhysGym from training. Current SFT eligibility attestation remains absent and the fail-closed gate remains active. No raw/processed data or split files were modified; M05 remains ACTIVE.


M05 quality/privacy implementation (2026-12-18): Added a read-only audit utility with normalized exact-duplicate detection, word 3-shingle Jaccard near-duplicate candidates (default threshold 0.85), and conservative sensitive-data candidate patterns (email, US SSN, phone-like strings, AWS access-key ID, GitHub token, private-key marker). Reports contain locations/categories and input hashes, not matched sensitive values. Added focused regression tests and workflow lint coverage. The tool does not mutate data, remove records, or establish eligibility. Raw corpus files are absent from the public repository tree, so the audit has not been run against the corpus; no new corpus quality/privacy counts are claimed. Historical report remains untouched. M05 remains ACTIVE.
