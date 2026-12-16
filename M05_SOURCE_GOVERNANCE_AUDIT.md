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
5. GSM8K has a verified MIT notice recorded in its provenance review, but its audit still says the planned notice location must be confirmed; reconcile this discrepancy before eligibility.
6. PhysGym is partial; do not treat its 97 records as an approved dataset.
7. The tokenizer audit maps Nan-Do JavaScript to a processed source file but reports `processed_manifest_reference_found: false`.
8. SFT split-manifest fingerprints disagree with current processed files, as recorded in docs/TRAINING.md and the M01 technical audit.
9. The current audit does not approve, exclude, download, modify, or assign splits to sources; no training approval is granted.

## Required next actions

- Resolve intended-use policy with the project owner.
- Reconcile GSM8K license-notice evidence and JavaScript processed-manifest mapping.
- Complete source-specific revision, license, attribution, access, privacy, and document-level review for each candidate.
- Keep every unresolved source on HOLD and Alpaca Cleaned EXCLUDED.
- Add tests proving that corpus building rejects HOLD/EXCLUDED sources and cannot silently treat registry candidates as eligible.
- Only after eligibility is proven, rebuild approved processed data and leakage-resistant splits into new versioned outputs. Preserve historical inputs/manifests.

**M05.1 initial inventory result:** DONE as an inventory task; source eligibility is NOT DONE. No dataset is authorized for training by this report.
