# Hierarchical and Deadline-Aware Retrieval-Augmented Generation

This UniME internship project studies how much useful, source-supported output a
local RAG pipeline can deliver within a time budget. It compares five retrieval
methods on a topic-disjoint MedQuAD benchmark and measures evidence, generated
answers and publication time in separate experiments. The software includes a
Python research CLI and an optional Streamlit demo in `demo/`. Its medical data is used for
retrieval and evidence experiments.

- [Technical report, December 2026 (start here)](docs/technical_report.md)
- [Internship report, detailed audit version (November)](docs/internship_report.md)
- [Repository audit and research integrity review](docs/repository_audit.md)
- [Plain-English guide for the oral defense](docs/project_explained_simply.md)
- [Optional demo dashboard (setup and usage)](demo/README.md)

## Run without models

Use Python 3.10 or newer from the repository root. The following commands need
only the Python standard library. Choose fresh output paths when repeating a
command that writes files.

```sh
python -m unittest discover -s scripts -p "test_*.py"
python scripts/verify_audit_snapshot.py --replay-lexical
python scripts/build_benchmark.py --output .cache/audit-runs/rebuilt-benchmark
python scripts/compare_retrieval.py --methods bm25 --limit 3 --output .cache/audit-runs/dev-bm25-smoke
python scripts/compare_retrieval.py --verify-only --limit 3 --output .cache/audit-runs/dev-bm25-smoke
python scripts/rag_cli.py retrieve --mode hierarchical --query "What is Aarskog-Scott syndrome?" --output .cache/audit-runs/hierarchy-demo
python scripts/progressive_answer_poc.py --output .cache/audit-runs/extractor-demo
```

The verifier reads the tracked processed data and test100 checkpoints, rebuilds
the benchmark in a temporary directory, checks both frozen selections and
recomputes the held-out retrieval table from saved rankings. The optional flag
repeats BM25 and hierarchical ranking for the fixed 100 queries. Saved p95
values refer to the original host.
The rebuild's processed-input digest may differ on LF and CRLF checkouts. The
five benchmark output digests are the reproducibility check.

## Neural retrieval and local generation

Install the neural/runtime dependencies in a virtual environment with
`python -m pip install -r requirements.txt`. The requirements specify compatible
ranges. The historical dependency versions and model revisions are recorded
separately in [freeze.json](results/final/freeze.json).

```sh
python scripts/compare_retrieval.py --methods bm25 dense hybrid reranked --device cpu --threads 2 --dense-revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --cross-revision 233902d25c440f23af6f7d6e94d2946bac0bee0a --limit 3 --output .cache/audit-runs/neural-smoke
```

This starts a **new dev run** and can fetch the pinned model snapshots. Add
`--local-files-only` to require an existing model cache. For an Ollama demo,
start a local server with `qwen2.5-coder:3b` already installed. Probe the server
before running a single deadline request.

```sh
python scripts/rag_cli.py probe --output .cache/audit-runs/ollama-probe
python scripts/rag_cli.py deadline --deadline 5 --query "What is Aarskog-Scott syndrome?" --output .cache/audit-runs/deadline-demo
```

The worker can return evidence when generation is unfinished. Check
[deadline lifecycle and recovery](docs/generation-recovery.md) if cancellation is
unconfirmed. The current supervisor is best effort. Its internal return timer
and the experiment runner's publication timer have different boundaries.

## December 2026 experiments (laptop, Windows CMD)

These need a local Ollama server with the named models installed. They write new result folders and do
not change `results/final/`.

```bat
REM Passage level (BM25 only, no models, about 1 minute)
python scripts\run_passages.py

REM Fast answers on 20 dev queries (warm model, about 15 minutes per model)
python scripts\fast_answers.py --model qwen2.5-coder:3b
python scripts\fast_answers.py --model qwen2.5:1.5b --conditions fast
python scripts\fast_answers.py --model qwen3:4b --conditions fast

REM Deadlines 1/3/5/10 s, 12 cold trials, with another model
python scripts\isolated_deadlines.py --model qwen2.5:1.5b --output results\isolated_cold_qwen15b

REM Answer evaluation: 40 answers, 20 scored, LLM judge agreement
python scripts\fast_answers.py --queries 40 --conditions fast --output results\answer_eval_40
python scripts\judge_agreement.py interactive --run results\answer_eval_40 --limit 20
REM score the answers in review_interactive.html and download manual_labels.csv into results\answer_eval_40
REM (do not look at judge scores first). Another scorer: a CSV with the same columns, e.g. claude_labels.csv
python scripts\judge_agreement.py judge --run results\answer_eval_40
python scripts\judge_agreement.py agree --run results\answer_eval_40
REM other scorer, e.g. an AI model: add --labels claude_labels.csv --annotator "Claude (AI)"
```

**Windows note.** With `core.autocrlf=true` Git can check out `data/benchmark` with CRLF line endings and the
frozen-benchmark hash check then fails ("Frozen benchmark hash mismatch"). Check out these files with LF
endings, for example `git -c core.autocrlf=false checkout-index -f -a` in a fresh clone.

Explanations and results: [passage level](docs/passage-level.md), [fast answers](docs/fast-answers.md),
[cloud reference row](docs/cloud-baseline.md), [technical report](docs/technical_report.md).

## Code and evidence

| Area | Entry points or artifacts |
|---|---|
| MedQuAD sampling and benchmark | `scripts/prepare_dataset.py`, `scripts/build_benchmark.py`, `data/processed/`, `data/benchmark/` |
| Retrieval and scoring | `scripts/run_bm25.py`, `scripts/compare_retrieval.py`, `scripts/retrieval_utils.py`, `scripts/evaluation.py` |
| Interactive research CLI | `scripts/rag_cli.py`, `scripts/local_rag.py`, `scripts/deadline_rag.py` |
| Historical test100 and study3 protocol | `scripts/final_eval.py`, `scripts/run_frozen_final.py`, `scripts/final_report.py` |
| Saved retrieval results | [Test100 table](results/final/retrieval_test100.csv), [602-query dev table](results/final/retrieval_dev602.csv), [30-query hierarchy table](results/final/hierarchy_dev30.csv) |
| Generation and deadlines | [Study3 review](results/final/answer_review.md), [cold deadline rows](results/final/deadlines.csv), [warm paired summary](results/paired_warm_local/summary.csv) |
| Diagnostics | `scripts/isolated_deadlines.py`, `scripts/paired_warm.py`, `scripts/diagnostic_*_compare.py`, `scripts/progressive_answer_poc.py` |

All five methods have saved results on the same 100 held-out queries. The
cross-encoder reached Recall@1 of 0.84 with 8.54 s saved p95 retrieval latency.
Hierarchical BM25 had Recall@1 of 0.35 and 17.8 ms p95, versus 0.40 and 7.8 ms
for flat BM25. The original cold records confirm 8 of 12 on-time evidence publications.
All 24 warm timed trials published sources after their deadline. Neither set of timed
trials produced a completed generated answer. The three-question study used a
separate 120-second budget and recorded two structurally accepted answers and
one abstention.

The historical runner is retained to document the frozen protocol. Full
inference replay requires the original byte-matched source, model and dependency
environment. Historical report consolidation also requires original inputs
absent from this checkout. Use the offline verifier above for this snapshot. Submit
the [current Markdown report](docs/internship_report.md) or a fresh export.
The archived HTML contains older status wording. The
[submission verification](docs/repository_audit.md#submission-verification) lists
the 33 recovered source files, the companion evidence archive and the Windows
hash-check procedure.
