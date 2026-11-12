# Final milestone requirements checklist

Audit update 12 November 2026.

| Requirement | Evidence | Status |
|---|---|---|
| Topic-disjoint benchmark | `data/benchmark/benchmark_manifest.json` and processed input | Rebuilt five benchmark outputs with matching digests |
| Fixed held-out and study samples | `results/final/freeze.json` and selection files | Reproduced 100 test IDs and three dev IDs |
| Five test100 retrieval comparisons | `results/final/test100/` | Verified 500 ranking checkpoints and recalculated metrics |
| Development comparisons | `retrieval_dev602.csv` and `hierarchy_dev30.csv` in `results/final/` | Historical summaries available. Raw neural dev602 and dev30 runs needed for independent verification |
| Cold-model deadline trials | `results/final/deadlines.csv` | Recalculated 8/12 on-time publications and 0/12 completed answers from consolidated rows |
| Warm paired deadline trials | `results/paired_warm_local/` | Verified 26 publication payloads. All 24 timed trials were late and sources-only |
| Preliminary answer review | `results/final/study3/` | Two structurally accepted answers and one abstention. Same-model judge evidence is exploratory |
| Student explanation and report | `docs/project_explained_simply.md` and `docs/internship_report.md` | Current Markdown. Archived HTML is a historical export |
| Strict frozen inference replay | `scripts/final_eval.py` and original Windows environment | Requires original model cache, dependency versions and byte-matched sources |
| Full test inference and broader usefulness review | 2,398 eligible test queries | Full test run and independent answer review remain outside the recorded protocol |

Use the [audit](repository_audit.md) for verification scope and outstanding work.
