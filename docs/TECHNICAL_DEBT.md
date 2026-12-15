# Technical-debt register

This register tracks verified limitations; it is not a substitute for the milestone checklist.

| Priority | Item | Current evidence | Required resolution |
|---|---|---|---|
| P0 | Tokenizer/source training eligibility unresolved | M01 provenance audit: training eligibility not established; Alpaca Cleaned excluded; other sources pending/held | Complete source-by-source rights review and rebuild tokenizer from approved data |
| P0 | SFT manifest drift | Current processed files and tokenizer metadata do not match recorded fingerprints | Rebuild approved datasets, split manifest and hashes from pinned revisions |
| P0 | Full pretraining corpus absent | Default corpus manifest and raw documents directory not tracked | Acquire and review permitted corpus; produce verified manifest and statistics |
| P1 | Current model is not pretrained | Packaged checkpoint metadata says fresh random initialization | Run approved, reproducible pretraining only after P0 gates |
| P1 | Generation quality unusable | M01 fixed evaluation and generation reproduction | Train a valid checkpoint, then evaluate against fixed baseline |
| P1 | Duplicated Colab inference source | Packaged source differs in some file sizes from root tree | Make root implementation canonical and pin bundle to source revision |
| P2 | Empty subsystem modules | Agent, memory, ARIE, sandbox and algorithm entry points include empty placeholders | Implement only in the relevant later milestones with contracts/tests |
| P2 | No repository-wide license declaration | No root LICENSE found in inventory | Project owner must choose and approve a source license; do not infer one |
| P2 | Legacy lint findings outside the primary language-model path | Initial whole-repository Ruff scan reported 74 findings in experimental, benchmark, notebook and test code | Address incrementally when those areas are actively maintained; primary model-path lint is a required CI gate |
| P2 | No stable release/version policy | No release tags/version metadata were verified during M01 | Define versioning and artifact provenance before publishing releases |
| P2 | Experimental architecture sprawl | Many alternate architecture packages coexist | Keep experimental code isolated; promote only with comparative evidence |

## Closure policy

Close an item only when the fix is committed and its regression evidence is linked. Do not downgrade P0 items because documentation now describes them.
