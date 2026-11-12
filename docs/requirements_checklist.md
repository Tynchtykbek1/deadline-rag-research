# Final milestone requirements checklist

Last verified: 7 November 2026. This is an evidence checklist, not a claim that
all planned experiments have run. No commit or push was performed.

| Requirement | Status | Evidence / remaining action |
|---|---|---|
| Preserve corpus, benchmark, settings and exact held-out IDs | Complete | `results/final/freeze.json`; `test_selected_ids.json` (100); `dev_selected_ids.json` (3); full freeze verification passed |
| Check running evaluation before launching | Complete | No Python/Ollama process returned by Get-Process; no execution.lock or final test/study checkpoints; CIM command-line inventory denied |
| Reuse verified full-dev comparison | Complete | 602 queries for each of four methods, `results/dev_restored`; copied into `results/final/retrieval_dev602.csv` |
| Two-level hierarchy comparison | Complete | Fixed 30-query dev comparison; quality loss and candidate reduction reported separately |
| Reuse 12 deadline trials | Complete | All checkpoint fingerprints and result hashes checked by consolidation; `results/final/deadlines.csv` |
| Distinguish publication from internal return | Complete | 8/12 publication deadlines met; 12/12 internal; maximum publication overshoot 67.4894 ms; 0/12 completed answers |
| Held-out test100, five methods | Pending, unrun | Frozen sample exists; no test100 checkpoints. Run ordinary-CMD command in README; identical reruns reuse valid records |
| Three-question generation and exploratory judge | Pending, unrun | Fixed dev sample; no study checkpoints. Existing shared-server quarantine must be recovered; no automatic retry of attempted generation/judge calls |
| Answer citation limitations | Complete | Structured diagnostic and support error documented; self-judge independence limitations stated |
| English internship report | Draft complete; experimental completion pending | `docs/internship_report.md`; HTML export in `results/final/internship_report.html`; missing metrics explicitly pending |
| README and resumption instructions | Complete | Current milestone section, one exact CMD command, files to attach |
| Final protocol verification | Complete | `final_eval.py prepare` passed all frozen input/model/code/version checks; five final protocol unit tests passed |
| Frozen report HTML export | Complete via compatibility entry point | `scripts/run_frozen_final.py refresh` supplies intended FINAL global; original frozen files unchanged |
| Full 2,398-query test, clean latency rerun, larger answer study | Pending, not run | Outside current bounded final protocol; no estimates presented as observations |
| WikiLLM and medical images | Future work, not implemented | Report limitations and extensions |

The original freeze includes source hashes. Do not edit frozen scripts, regenerate
the freeze, resample IDs or clear attempt markers to force a retry. Use
`run_frozen_final.py` for refresh/all: it only supplies the missing HTML output
path to the existing report module. An interrupted generation attempt may require
manual review and remains visible; checkpoint existence does not imply success.
