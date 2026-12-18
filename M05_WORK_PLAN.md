# M05 — Curated and versioned training data

**Status:** ACTIVE  
**Milestone:** M05 only. M06 and later milestones remain inactive.  
**Execution constraints:** free/local/CPU-first; no paid compute; no pretraining or SFT; no new dataset acquisition until its rights and content review is complete; preserve existing raw and processed data unchanged unless a reviewed, reproducible rebuild is explicitly justified.

## M04 dependency and closeout

M04 is DONE. Its report is M04_EVALUATION_QUALITY_REPORT.md; full CPU CI passed in [run #116](https://github.com/Njap-png/Agron2/actions/runs/49752554739). M03 is also DONE.

## Initial M05 inspection findings

- The repository has an existing source registry at data/manifests/pretraining_source_registry.json and source/processed manifests. This is a foundation, not evidence that every source is eligible.
- The read-only tokenizer provenance audit at data/manifests/tokenizer_provenance_audit.json reports six tokenizer corpus files with matching local size/SHA-256, seven mapped source entries, and **training_eligibility_established=false**.
- Source status counts in that audit: four pending provenance review, one reviewed/excluded, one candidate held pending review, and one acquisition incomplete.
- Alpaca Cleaned is explicitly excluded because the dataset card/upstream documentation identifies CC BY-NC 4.0 while repository metadata conflicts; its current imported files must remain excluded unless valid written rights or a valid alternative license is documented.
- GSM8K is a candidate on hold: a pinned snapshot was used to reproduce the local file exactly and MIT terms were reviewed, but historical acquisition revision was not recorded and the required license notice location must be confirmed.
- Nan-Do Python and JavaScript records declare Apache-2.0 at the dataset layer, but underlying CodeSearchNet repository licenses, record-level attribution, upstream hashes/IDs, and historical revisions are unresolved.
- Heimdall cybersecurity has a declared Apache-2.0 label but lacks a completed independent provenance/license review and historical pinned revision.
- PhysGym acquisition is incomplete; the related physics reasoning dataset is pending source-level review.
- The dataset builder records file hashes and source metadata, validates records, and avoids overwriting existing outputs. It does not itself grant source rights or guarantee that every input is training-eligible.
- docs/TRAINING.md explicitly prohibits full pretraining/SFT until provenance, source rights, splits, tokenizer/checkpoint compatibility, and cost preflight are resolved. The SFT manifest fingerprint drift remains a P0 issue.

## Work plan and acceptance evidence

1. **M05.1 — Source governance and registry audit**
   - Inventory every source referenced by tokenizer, processed, SFT, and pretraining manifests.
   - Reconcile source IDs, repository/dataset URLs, exact revisions, subset/configuration/split, acquisition files, hashes, license notices, and transformation lineage.
   - Review source-level and document-level license evidence; distinguish declared labels from verified terms.
   - Record attribution, share-alike, non-commercial, privacy, opt-out/removal, and third-party content obligations.
   - Keep unclear, conflicting, incomplete, or unreviewed sources on HOLD/EXCLUDED; do not infer permission from public availability, code license, successful download, or local checksum.
   - Add regression tests for fail-closed eligibility and source-registry validation where gaps are found.

2. **M05.2 — Reproducible ingestion and normalization**
   - Audit current raw-to-processed ingestion paths and manifest schemas.
   - Ensure every accepted record maps to a source and source-document identifier where available.
   - Validate UTF-8, empty/malformed/corrupt records, field extraction, record counts, and deterministic transformations.
   - Preserve original raw files and historical manifests; use new versioned outputs for rebuilds.
   - Ensure processing refuses sources that are not explicitly eligible for the intended use.
   - Do not ingest or download new external corpora until their source review is complete.

3. **M05.3 — Quality, privacy, and safety filtering**
   - Measure exact and near duplicates at document/record level.
   - Detect malformed, boilerplate, spam, low-quality, and machine-corrupted records.
   - Add privacy/sensitive-data detection and a documented handling policy.
   - Apply domain-specific quality and safety checks; preserve exclusion reasons and source lineage.
   - Create a reproducible representative manual-review sample. Do not mark manual review complete without recorded decisions.

4. **M05.4 — Dataset composition, splits, and versioning**
   - Measure language, domain, length, token, and source distributions.
   - Define intended dataset composition without balancing around unapproved sources.
   - Create deterministic train/validation/test splits after eligibility is established.
   - Prevent document and benchmark leakage across splits.
   - Generate immutable manifests with source revisions, counts, hashes, preprocessing code/configuration, and split fingerprints.
   - Resolve SFT processed-file/manifest fingerprint drift only from approved sources.
   - Produce a dataset quality and provenance report before any training is considered.

5. **Closeout**
   - Run targeted data tests, full pytest, lint/type/security/dependency checks, and deterministic pipeline/split verification.
   - Produce M05_DATA_QUALITY_REPORT.md with source-by-source decisions, exact commands/results, hashes, counts, split/leakage evidence, and limitations.
   - Update full_checklist.md only for evidenced acceptance items.
   - Do not start M06 or training until M05 exit gate passes and a separate training/cost decision is approved.

## Risks and guardrails

- The current audit explicitly says training eligibility is not established. The milestone must not silently turn candidate sources into approved sources.
- A repository-level Apache-2.0 license does not automatically license third-party dataset contents or underlying source repositories.
- Publicly accessible content is not automatically licensed for model training.
- Existing tokenizer weights and processed corpora have provenance concerns; integrity hashes alone do not resolve rights.
- Dataset quality, privacy, safety, and benchmark contamination require record-level checks, not only file-level manifests.
- M05 is data engineering and governance only. It authorizes no pretraining, SFT, tokenizer retraining, paid compute, or unreviewed dataset acquisition.

## Progress recorded

- Completed the initial source registry/tokenizer provenance inventory; see M05_SOURCE_GOVERNANCE_AUDIT.md.
- Registry v1.0.0 contains 12 candidate/source entries. Five not-yet-acquired candidates remain pending (Common Pile, The Stack, MITRE ATT&CK, NIST publications, OWASP); seven current tokenizer corpus source entries have no training eligibility established.
- Tokenizer provenance audit: six local corpus files pass size/SHA-256 integrity checks, but source rights remain unresolved; four pending, one excluded (Alpaca Cleaned), one held (GSM8K), one acquisition incomplete (PhysGym).
- Confirmed critical source gaps: Nan-Do underlying CodeSearchNet licenses/attribution and record IDs unresolved; Heimdall independent review absent; GSM8K historical revision caveat and license-notice discrepancy; JavaScript processed-manifest mapping absent; SFT manifest fingerprints drift.
- No raw/processed dataset was modified, no new corpus downloaded, and no training was started.

## First concrete task

The initial evidence matrix is recorded in M05_SOURCE_GOVERNANCE_AUDIT.md. Next: reconcile registry/acquisition/provenance metadata and implement regression coverage proving that HOLD/EXCLUDED sources cannot enter a training-eligible corpus. Keep unresolved sources on HOLD; do not infer approval.


## Follow-up implementation evidence (2026-12-16)

- Added canonical `source_id` values to all seven existing acquisition manifests that correspond to the tokenizer provenance audit: Alpaca Cleaned, GSM8K, Nan-Do Python, Nan-Do JavaScript, Heimdall Cybersecurity, PhysGym, and Physics Reasoning Dataset. These IDs are metadata links to the existing registry, not rights approvals or revision claims.
- The processed-data builder and validator already propagate `source_id` when present in acquisition manifests; the new manifest metadata now allows future reproducible builds to retain those identifiers.
- The historical `processed_dataset_expanded_manifest.json` was deliberately left unchanged. It predates this mapping, lacks the complete source-file provenance structure, and must not be rewritten in place. A new versioned processed build is still required after eligibility and policy decisions are resolved.
- Full CI run #137 passed all 15 workflow steps after the unused-import correction. The source-ID manifest updates have their own CI run pending verification; see the latest run for the current branch before relying on them.
- No raw data, processed corpus, tokenizer, model weights, or rights decisions were changed. No dataset was approved and no training was started.


## GSM8K license-notice reconciliation (2026-12-16)

Inspected `data/licenses/gsm8k/LICENSE` and confirmed that the MIT copyright and permission notice is present. Corrected the GSM8K provenance review and source registry to remove the stale notice-pending hold reason. GSM8K remains on HOLD because its historical acquisition revision was not pinned and document-level content review is incomplete. This is a documentation/evidence correction only; no source is approved and no data or training artifacts were changed.


## Record-level provenance cardinality guard (2026-12-16)

The processed-data builder and read-only dataset validator now reject acquisition manifests whose `source_document_ids` list length differs from the number of parsed source records. Previously, a short list could silently leave trailing records without source IDs. A regression test verifies that the builder fails before creating processed outputs. This enforces mapping completeness when IDs are supplied; it does not invent missing IDs or establish source rights. Existing historical processed outputs remain untouched.


## Explicit record-level provenance coverage (2026-12-16)

Auditing all seven acquired dataset manifests showed that none currently contains a `source_document_ids` array. This is a real lineage gap: canonical `source_id` values identify the dataset family but do not identify individual upstream records. The validator and processed-data builder now report source-record totals, mapped/unmapped record counts and coverage ratio; null or absent upstream IDs remain explicitly unmapped. A regression test verifies that partial mappings are reported honestly without fabricating IDs. This does not retroactively modify the existing processed corpus.


## Historical source-revision audit (2026-12-16)

- Added `M05_REVISION_LINEAGE_AUDIT.md` after inspecting all seven acquired dataset manifests, the original GSM8K manifest in Git history, the current downloader, and the physics-reasoning importer.
- All seven historical acquisition manifests lack an immutable upstream `source_revision`. The GSM8K manifest at commit `2986b75fb1feb86090f7392b5b0bd8ea9d8ca09c` (2026-11-12) also lacks that field. However, its separate provenance review records an exact byte-for-byte regeneration of the local 1,000-example file from pinned snapshot `740312add88f781978c0658806c59bc2815b9866`. This establishes snapshot equivalence, not the historical downloader revision, which the review explicitly says was not pinned.
- The other six acquisitions have no equivalent snapshot-match evidence in the reviewed manifests. The downloader's current `--revision` requirement protects future downloads/resumes but cannot reconstruct old revisions. The Physics Reasoning archive SHA-256 identifies local bytes only, not an upstream commit.
- Disposition: historical downloader revisions remain UNKNOWN. Preserve GSM8K's separately verified pinned-snapshot equivalence without claiming it was the original fetch revision. Do not substitute current upstream revisions or fabricate hashes. M05 remains ACTIVE and no source is approved by this audit.


## PhysGym benchmark-contamination safeguard — 2026-12-16

- Registry disposition is now explicit: PhysGym is `excluded_evaluation_only`, consistent with its dataset card's evaluation-only characterization and lack of a predefined split.
- Added a regression test confirming that the SFT eligibility validator rejects a source carrying this exclusion, even if an attestation is regenerated against the updated registry.
- This does not complete PhysGym's rights/provenance review or repair the partial acquisition. Its existing records remain unsuitable for training; raw/processed corpora and split manifests were left untouched.

## Historical SFT split contamination finding (2026-12-18)

A read-only join of the historical processed-manifest source records with `data/manifests/sft_split_manifest.json` confirmed that the 97 PhysGym records are distributed across the old SFT split: **91 in train and 6 in validation**. The remaining 903 Physics Reasoning Dataset records are split 857 train / 46 validation. Total: 950 train and 50 validation.

Because PhysGym is explicitly reserved for evaluation only, this historical split is **not safe for SFT** and its validation set is not an uncontaminated benchmark. Preserve the old manifest and processed files as historical artifacts; do not train from them or silently rewrite them. A replacement must be a new versioned build/split, after eligibility and source approvals, with PhysGym excluded from all training partitions and evaluation handling documented separately.

The current SFT gate correctly remains closed: the required eligibility attestation is absent, old processed provenance is incomplete, and the old split fingerprints do not include the current registry/eligibility inputs. Do not refresh hashes as a substitute for approvals. No dataset files or split artifacts were changed; no training or acquisition occurred.

CI evidence: full quality workflow **#173 passed all 15 main steps** after the Fréchet-distance numerical edge-case correction. [Run #173](https://github.com/Njap-png/Agron2/actions/runs/50275468831). This verifies code/test integrity for that commit; it does not clear the data-governance or split-contamination blockers.


## Read-only quality and privacy audit implementation (2026-12-18)

Added `data/quality_audit.py` and focused tests. The tool:
- Computes exact duplicate matches from normalized full-record text.
- Flags near duplicates using deterministic word 3-shingle Jaccard similarity (default threshold 0.85), with the method and threshold recorded in the report.
- Detects candidate email addresses, US SSNs, phone-number-like strings, AWS access-key IDs, GitHub tokens, and private-key markers. It stores only finding categories and record locations, never matched values or snippets.
- Includes input-file SHA-256 values and record/source identifiers where available; refuses a supplied record-ID list with mismatched cardinality.
- Is read-only with respect to source records. It does not delete, redact, approve, or mark records eligible. Findings require human review; false negatives and false positives remain possible.
- Writes a separate `quality_privacy_audit.json` report. The historical `quality_report.json` is not overwritten.
- The audit is not yet run against the repository's raw corpus because the raw files are not present in the public repository tree. Therefore no current corpus duplicate/privacy counts are claimed. This implementation does not resolve rights, record-level lineage gaps, or the historical PhysGym split contamination.
