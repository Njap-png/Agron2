# M05.1 — Source governance and registry audit

**Status:** Initial inventory complete; source eligibility remains unresolved.  
**Repository:** Njap-png/Agron2, main  
**Audit basis:** data/manifests/pretraining_source_registry.json (registry v1.0.0) and data/manifests/tokenizer_provenance_audit.json (format v1).  
**Decision:** No source is newly approved by this audit. Training remains prohibited until source-specific evidence and intended-use approval are complete.

## Registry policy observed

- Default decision is `exclude_until_reviewed`.
- Document-level review is required.
- Preserve attribution and provenance; respect opt-out/removal requests.
- Share-alike, non-commercial, non-derivative, custom/ambiguous terms and third-party copyrighted material require review.
- The registry says the commercial-use assumption is unconfirmed; conservative source selection is required until the project owner confirms intended use.

## Source-by-source registry status

| Source | License/provenance finding | Acquisition | Registry decision | M05 disposition |
|---|---|---|---|---|
| Common Pile | License varies by document/source; subset and document-level terms unreviewed | Not started | Candidate | HOLD; no acquisition |
| The Stack | Original repository licenses required; gated access and opt-outs apply | Not started | Candidate | HOLD; no acquisition |
| MITRE ATT&CK | MITRE-specific terms recorded; required notice and exact release recorded, but content/access review incomplete | Not started | Candidate | HOLD pending content/access review and notice handling |
| NIST Publications | Publication and third-party content must be reviewed individually | Not started | Candidate | HOLD pending publication-level selection/review |
| OWASP Documentation | Project-specific terms; candidate API Security project identifies CC BY-SA 4.0 | Not started | Candidate | HOLD pending share-alike obligations and project-specific review |
| Alpaca Cleaned | Dataset card/upstream identify CC BY-NC 4.0; repository metadata conflicts; Apache-2.0 applies to code, not dataset | Completed | Rejected; training excluded | EXCLUDED; retain existing files unchanged |
| GSM8K | MIT terms reviewed; pinned snapshot reproduces local file, but historical acquisition revision is unproven and content review remains pending | Completed | Candidate; eligibility held | HOLD until historical provenance caveat accepted, content review complete, and license notice confirmed |
| Nan-Do Python | Apache-2.0 declared, but underlying CodeSearchNet repository licenses/attribution and record IDs unresolved | Completed | Candidate; eligibility held | HOLD |
| Nan-Do JavaScript | Same underlying CodeSearchNet license/attribution and revision gaps; processed mapping is missing in tokenizer audit | Completed | Candidate; eligibility held | HOLD; repair mapping only after lineage is proven |
| Heimdall Cybersecurity | Apache-2.0 declared; no separate completed review and no historical pinned revision | Completed | Candidate; eligibility held | HOLD |
| PhysGym | CC0-1.0 declared, but independent review incomplete and acquisition partial | Incomplete | Candidate; eligibility held | HOLD; do not treat partial acquisition as eligible |
| Physics Reasoning Dataset | MIT declared; independent provenance/license review incomplete and historical revision not pinned | Completed | Candidate; eligibility held | HOLD |

## Tokenizer corpus audit

The read-only tokenizer provenance audit reports:
- Six tokenizer training files; all six local size/SHA-256 checks match their recorded values.
- Seven mapped dataset source entries.
- Four sources pending provenance review.
- One source reviewed and excluded (Alpaca Cleaned).
- One candidate held pending review (GSM8K).
- One source with incomplete acquisition (PhysGym).
- `training_eligibility_established: false`.

File integrity is not proof of source permission. A declared license field, a successful download, a repository's code license, or a processed-manifest mapping does not independently establish dataset rights or document-level provenance.

## Confirmed gaps and inconsistencies

1. Project intended-use policy is unresolved in the source registry: commercial use is marked unconfirmed. The existing Alpaca review excludes the dataset on CC BY-NC 4.0 grounds and references a commercial-use requirement. The owner must confirm the intended-use policy before final rights decisions that depend on it.
2. Several completed acquisitions lack historical pinned revisions.
3. Nan-Do code datasets lack underlying repository license mapping, attribution, upstream parquet hashes, and preserved record-level IDs.
4. Heimdall lacks completed independent provenance/license review.
5. GSM8K's MIT notice is present at data/licenses/gsm8k/LICENSE and matches the required copyright and permission notice. The provenance review has been corrected to remove the stale notice-pending reason. Historical acquisition revision and document-level content review remain unresolved.
6. PhysGym is partial; do not treat its 97 records as an approved dataset.
7. The tokenizer audit maps Nan-Do JavaScript to a processed source file but reports `processed_manifest_reference_found: false`.
8. SFT split-manifest fingerprints disagree with current processed files, as recorded in docs/TRAINING.md and the M01 technical audit.
9. The current audit does not approve, exclude, download, modify, or assign splits to sources; no training approval is granted.

## Additional upstream evidence inspected (2026-12-16)

The Hugging Face repository cards and official project terms were checked for relevant candidates. These checks confirm published declarations and obligations; they are not legal opinions and do not replace record-level review.

- **Nan-Do Python and JavaScript:** the current dataset cards declare Apache 2.0 and describe the content as CodeSearchNet-derived GitHub source code with summaries. The cards identify GitHub as the source collection and do not provide a per-record mapping of original repository licenses in the card itself. Keep both on HOLD until upstream repository licenses, attribution, exact source revision, and record-level IDs can be reconciled. References: https://huggingface.co/datasets/Nan-Do/code-search-net-python and https://huggingface.co/datasets/Nan-Do/code-search-net-javascript.
- **Heimdall Cybersecurity:** the current card declares Apache 2.0 and describes a corpus curated from 100,000+ public technical sources. The card's aggregate claim does not provide a verifiable record-level source/license ledger in the reviewed text. Keep on HOLD pending source-level provenance, content rights, and acquisition revision evidence. Reference: https://huggingface.co/datasets/AlicanKiraz0/Cybersecurity-Dataset-Heimdall-v1.1.
- **PhysGym:** the current card declares CC0 1.0 and says the 97 problems are provided as an evaluation dataset, with all problems in one file and no predefined train/test split. Reserve it for evaluation; exclude it from training to avoid benchmark contamination unless a separately documented, leakage-safe use is justified. Reference: https://huggingface.co/datasets/YimengChen/PhysGym.
- **GSM8K:** the current dataset card declares MIT and identifies the original OpenAI repository/license. This supports the license declaration but does not repair the historical acquisition-revision gap recorded in the local provenance review. Reference: https://huggingface.co/datasets/openai/gsm8k.
- **The Stack:** the dataset card says each file remains subject to the original repository license and attribution terms, exposes provenance metadata, and is updated for validated removal requests. It also describes limitations in automatic license detection and requires users to keep their copy current with removal updates. Treat this as a per-file license/provenance project, not a single blanket license. It is gated and must not be acquired until the exact version/subset and obligations are reviewed. Reference: https://huggingface.co/datasets/bigcode/the-stack.
- **OWASP API Security Project:** the official project page identifies CC BY-SA 4.0. It allows commercial use subject to attribution and share-alike obligations for adapted material. Because the current core policy does not include share-alike by default, keep it on HOLD pending an explicit project policy decision. Reference: https://owasp.org/projects/api-security-project.
- **MITRE ATT&CK:** official MITRE terms grant a royalty-free license for research, development, and commercial purposes, provided the required copyright designation and license are reproduced. The local registry already contains the notice text, but content/access review and acquisition are still pending. Reference: https://attack.mitre.org/resources/legal-and-branding/terms-of-use/.
- **Alpaca Cleaned:** the current Hugging Face metadata declares CC BY 4.0 while the dataset card and upstream documentation state CC BY-NC 4.0. This reinforces the existing conservative EXCLUDED decision; no rights are inferred from the metadata conflict. Reference: https://huggingface.co/datasets/yahma/alpaca-cleaned.

## Required next actions

- Resolve intended-use policy with the project owner.
- Reconcile GSM8K license-notice evidence and JavaScript processed-manifest mapping.
- Complete source-specific revision, license, attribution, access, privacy, and document-level review for each candidate.
- Keep every unresolved source on HOLD and Alpaca Cleaned EXCLUDED.
- Add tests proving that corpus building rejects HOLD/EXCLUDED sources and cannot silently treat registry candidates as eligible.
- Only after eligibility is proven, rebuild approved processed data and leakage-resistant splits into new versioned outputs. Preserve historical inputs/manifests.

**M05.1 initial inventory result:** DONE as an inventory task; source eligibility is NOT DONE. No dataset is authorized for training by this report.


## Source-ID reconciliation update — 2026-12-16

Canonical registry IDs have now been added to the seven existing acquisition manifests referenced by the tokenizer provenance audit: `alpaca_cleaned`, `gsm8k`, `nan_do_python`, `nan_do_javascript`, `heimdall_cybersecurity`, `physgym`, and `physics_reasoning_dataset`. This resolves the missing canonical source-ID field at the acquisition-manifest layer and enables the existing processed-data builder/validator to propagate IDs on a future build.

This is an identity-mapping repair only. It does not establish historical source revisions, document-level provenance, license permission, content/access approval, or training eligibility. The historical processed manifest and processed corpus remain unchanged; the JavaScript mapping in that historical manifest remains absent until a new versioned build is performed. Alpaca remains excluded; GSM8K, Nan-Do Python/JavaScript, Heimdall, PhysGym, and Physics Reasoning Dataset remain held/pending review as previously documented. No new data was acquired and no training was run.


## GSM8K notice reconciliation — 2026-12-16

The tracked `data/licenses/gsm8k/LICENSE` file was inspected and contains the MIT copyright notice and permission notice required by the recorded license. The provenance review previously listed notice placement as a hold reason despite also recording the notice file and `notice_preservation_status: preserved`. That stale reason has been removed. GSM8K remains on HOLD because the original downloader did not pin its revision and document-level content review is still pending; this correction does not grant training eligibility.


## Record-ID mapping integrity update — 2026-12-16

The validator and processed-data builder now fail closed when a supplied `source_document_ids` list does not have exactly one entry per parsed record. This prevents silently partial record-level lineage. The new regression test asserts that no output directory or manifest is created on mismatch. The guard does not manufacture upstream IDs; sources without complete identifiers remain unresolved and must not be represented as fully traceable.


## Record-level provenance coverage reporting — 2026-12-16

The seven acquired source manifests were inspected; all lack `source_document_ids`. Dataset-level `source_id` mappings are present but cannot substitute for record-level lineage. Both validation and future processed builds now expose the number of records with and without upstream document IDs and a coverage ratio. Partial mapping entries are retained as null and counted as unmapped; no synthetic IDs are created. The existing historical processed manifest is not rewritten.


## Historical revision investigation (2026-12-16)

A separate read-only audit of all seven acquired manifests and repository history is recorded in `M05_REVISION_LINEAGE_AUDIT.md`. All seven acquisition manifests lack an immutable upstream `source_revision`; the GSM8K manifest as committed on 2026-11-12 (Agron2 commit `2986b75fb1feb86090f7392b5b0bd8ea9d8ca09c`) already lacked the field. GSM8K's separate provenance review nevertheless establishes that its local formatted file exactly matches a regeneration from pinned snapshot `740312add88f781978c0658806c59bc2815b9866`; this does not prove that the original downloader fetched that revision. The other six sources have no equivalent snapshot-match evidence in the reviewed manifests. The downloader now requires a full Hugging Face commit hash for new downloads and rejects resume against a different revision, but cannot recover historical fetch revisions. The Physics Reasoning Dataset archive hash is only a local content fingerprint. Historical downloader revisions remain UNKNOWN; no current revision is backfilled and all existing HOLD/EXCLUDED decisions remain unchanged.


## PhysGym training exclusion control — 2026-12-16

The PhysGym dataset card identifies its 97 problems as an evaluation dataset and provides no predefined train/test split. The source registry now records `training_eligibility: excluded_evaluation_only` and an explicit evaluation-only restriction. This is a conservative dataset-use boundary, not a rights approval: license, access, provenance, and acquisition reviews remain pending, and the acquisition manifest still reports an incomplete 97-example import. The SFT eligibility gate requires the exact value `eligible`, so an evaluation-only source cannot satisfy the training gate. Added a regression test proving that an evaluation-only registry value blocks SFT even when the attestation hash is refreshed. Existing raw/processed files and split manifests were not modified.

## Historical SFT benchmark-contamination finding — 2026-12-18

A read-only cross-reference of `data/manifests/processed_dataset_expanded_manifest.json` and `data/manifests/sft_split_manifest.json` found that the historical `science_physics` corpus contains 1,000 examples: 97 mapped to `science_physics/physgym.txt` and 903 to `science_physics/physics_reasoning_dataset.txt`. The historical split assigns 950 examples to train and 50 to validation. Matching each source record number against the split IDs shows:

| Source | Train | Validation | Total |
|---|---:|---:|---:|
| PhysGym (evaluation-only) | 91 | 6 | 97 |
| Physics Reasoning Dataset | 857 | 46 | 903 |
| Total | 950 | 50 | 1,000 |

This establishes that the old SFT split includes 91 PhysGym examples in training and six in validation. Since PhysGym is now explicitly `excluded_evaluation_only`, the historical SFT split is contaminated for any training use and its validation partition is also not a clean independent evaluation. Do not use this split for SFT or claim it is leakage-safe.

The old artifacts are preserved unchanged. This audit does not delete, rewrite, or relabel the historical processed corpus or split. Any future eligible corpus and split must be generated as new versioned outputs after source rights/provenance approvals, with PhysGym excluded from all training partitions and any evaluation use separately controlled.

The existing SFT eligibility gate remains fail-closed: no `sft_training_eligibility.json` attestation exists, the processed manifest lacks the required source-file provenance structure, and source eligibility is not established. The split manifest's existing fingerprints cover six dataset files, tokenizer, tokenizer metadata, model config, and the processed manifest; they do not include the later source registry/eligibility-attestation inputs required by the current gate. No fingerprint was regenerated because doing so would not resolve rights, lineage, or benchmark contamination.

No raw/processed data, tokenizer, split manifest, or training artifact was modified. No dataset was acquired and no training was started.


## Read-only quality and privacy audit capability — 2026-12-18

Added a separate, deterministic audit utility at `data/quality_audit.py`. Exact duplicates are identified using normalized full-record hashes; near duplicates use word 3-shingle Jaccard similarity with a documented default threshold of 0.85. Conservative pattern checks flag email addresses, US SSNs, phone-like strings, AWS access-key IDs, GitHub tokens, and private-key markers.

The report contains record locations, source IDs where available, input-file SHA-256 values, and finding categories only. It never copies matched sensitive values or snippets into the report and never mutates, deletes, redacts, or approves source records. Pattern findings are review candidates, not determinations. Near-duplicate and sensitive-data checks have documented false-negative/false-positive limitations and require human review.

This is an implementation capability only. Raw corpus files are not present in the public repository tree, so the new audit has not been run against the current corpus and no new duplicate/privacy counts are asserted. The historical `quality_report.json` remains unchanged. No rights, provenance, training eligibility, or split-contamination blocker is cleared.
