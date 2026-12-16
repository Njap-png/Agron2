# M05 — Historical source revision and lineage audit

**Audit date:** 2026-12-16  
**Scope:** Existing acquired dataset manifests and the repository history available on `main`.  
**Disposition:** Historical upstream revisions remain UNKNOWN for all seven acquired dataset sources. No revision has been inferred or backfilled.

## Method and findings

Inspected the seven acquisition manifests and the downloader/import code. The manifests are:

| Source ID | Acquisition manifest | Current revision field | Other integrity/identity evidence |
|---|---|---|---|
| `alpaca_cleaned` | `data/manifests/alpaca_cleaned.json` | Missing | Repository, split, example count, local raw-file hash in registry audit |
| `gsm8k` | `data/manifests/gsm8k.json` | Missing in acquisition manifest; separate review pins an equivalent snapshot | Repository, configuration `main`, split, 1,000 examples; review proves exact local-file regeneration from snapshot `740312add88f781978c0658806c59bc2815b9866` |
| `nan_do_python` | `data/manifests/nan_do_python.json` | Missing | Repository, split, example count |
| `nan_do_javascript` | `data/manifests/nan_do_javascript.json` | Missing | Repository, split, example count |
| `heimdall_cybersecurity` | `data/manifests/heimdall_cybersecurity.json` | Missing | Repository, split, example count |
| `physgym` | `data/manifests/physgym.json` | Missing | Repository, split, 97 examples, status incomplete |
| `physics_reasoning_dataset` | `data/manifests/physics_reasoning_dataset.json` | Missing | Repository and source archive SHA-256; manifest has no immutable revision |

Git history confirms the acquisition-manifest field is a historical gap, not merely a recent metadata omission. The GSM8K manifest at commit `2986b75fb1feb86090f7392b5b0bd8ea9d8ca09c` (2026-11-12) lacked `source_revision`. Importantly, `data/manifests/gsm8k_provenance_review.json` separately documents a pinned snapshot (`740312add88f781978c0658806c59bc2815b9866`) and a byte-for-byte regeneration match for the local 1,000-example formatted file. This establishes that the local GSM8K file is reproducible from that pinned snapshot, but the review explicitly says the original downloader did not pin a revision; it does not prove that this was the historical revision fetched. The remaining six sources have no equivalent snapshot-match evidence in the reviewed manifests. The physics-reasoning import manifest records a content SHA-256, but no source revision.

The current `data/download_datasets.py` requires a full 40-character Hugging Face commit hash through `--revision`, passes it to `load_dataset`, and refuses to resume if an existing manifest's revision differs. That is a sound rule for future/repeated downloads. It does not recover the missing historical value from older manifests, and the existing historical manifests do not contain the required hash.

## Important distinction

- Local SHA-256 values prove the identity of bytes currently held locally (when recomputed and matched); alone they do not identify the upstream repository commit from which those bytes were downloaded. GSM8K is stronger: its separate review records exact regeneration from a named pinned snapshot, establishing snapshot equivalence without proving the original fetch revision.
- Dataset repository, configuration, split, and timestamp metadata narrow the source but do not establish an immutable snapshot.
- A current upstream revision cannot safely be substituted for the historical acquisition revision.
- Git commit history of this Agron2 repository records when local files were committed, not the Hugging Face dataset revision used by the earlier downloader.
- No source revision, record identifier, license, or training permission is synthesized by this audit.

## Required disposition and remediation

1. Keep the historical downloader revision explicitly UNKNOWN for all seven acquisitions. For GSM8K, retain the separate verified-equivalent snapshot evidence and its limitation; do not relabel it as the historical downloader revision. Keep affected sources on HOLD/EXCLUDED according to existing rights/content decisions.
2. Do not rewrite historical manifests with a current upstream hash.
3. For any future approved acquisition, require and persist the exact immutable upstream commit before downloading; persist source repository, configuration, split, per-record upstream IDs where available, local content hash, and acquisition tool/version.
4. If original download logs, shell history, cached dataset metadata, or archived source snapshots are later recovered, compare them to the local bytes and record the evidence and confidence before changing a revision from UNKNOWN.
5. For Physics Reasoning Dataset, retain the archive SHA-256 as a local byte-integrity fingerprint, not as a substitute for upstream revision metadata.

## Acceptance status

**Historical revision reconciliation: PARTIALLY EVIDENCED / BLOCKED.** GSM8K is reproducible from a specific pinned snapshot, but its original downloader revision remains unproven. The other six acquisitions have no equivalent snapshot-match evidence in the reviewed records. This is a documented data-lineage limitation, not a reason to fabricate revisions or silently reacquire data. M05 remains ACTIVE and training eligibility remains unestablished.
