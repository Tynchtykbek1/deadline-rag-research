# Final evaluation and internship report ? 7 November 2026

Current evidence: [English report](docs/internship_report.md),
[requirements checklist](docs/requirements_checklist.md),
[progress](docs/progress.md), and [machine-readable status](results/final/status.json).
The report is a completed draft with explicitly pending test100/study3 experiments.
The older milestone sections below describe historical states; their initial
socket blocker and zero-generation statements do not supersede the final report.
A later structured diagnostic did complete, with a documented citation-support error.

Verified inputs are the existing 602-query dev comparison and the 12 isolated
cold-model deadline trials. Publication met 8/12 deadlines (internal return 12/12),
with zero completed generated answers and maximum publication overshoot 67.4894 ms.
The held-out 100 IDs and three dev study IDs already exist with frozen settings.
No final inference checkpoints or active Python/Ollama processes were found at
resumption. Full frozen hash/version verification passed. No evaluation was repeated.

## Finish pending experiments in ordinary Windows CMD

First quit Ollama from its tray menu / stop any existing dedicated server terminal.
The following **single CMD command** checks and archives the existing quarantine,
starts a local server in the background, then runs the frozen test100 and study3
protocol. Recovery failure stops the chain; do not delete the marker manually.
The local server remains running afterwards; quit it normally when finished.
No model is downloaded. Preserve the same output directory when resuming.

```bat
cd /d D:\Portfolio\deadline-rag-research && .venv\Scripts\python.exe scripts\recover_ollama.py && start "" /b ollama serve > results\final\ollama-server.log 2>&1 && .venv\Scripts\python.exe scripts\run_frozen_final.py all
```

The wrapper supplies the report module's missing output-directory global. It
preserves every frozen script, settings file, selected ID and checkpoint identity.
Test inference resumes completed query/method records; generation/judge attempt
sentinels prevent repeat calls. Inspect `execution.log` after interruption. A
remaining execution.lock must be investigated against live processes before any
manual removal. Study3 may stop on quarantine; failed attempts are retained.
The retained dev outlier gives an approximate 26.4-minute test estimate, excluding
setup; this is not a runtime guarantee. Generation/judge calls have 120-second caps.

Attach these result files after completion (or archive the entire `results/final/`):

- `results/final/execution.log` and `results/final/ollama-server.log`
- `results/final/status.json` and `results/final/provenance.json`
- `results/final/retrieval_test100.csv` and `results/final/test100/comparison.csv`
- `results/final/answer_review.csv` and `results/final/answer_review.md`
- All JSON checkpoints in `results/final/test100/` and `results/final/study3/`

Refresh without inference using
`.venv\Scripts\python.exe scripts\run_frozen_final.py refresh`.
The English report and optional HTML export regenerate from artifacts. The current
report remains DRAFT until pending outputs are available. Larger test evaluation,
clean latency reruns, WikiLLM and medical images have not been run/implemented.

---

# Experimental RAG retrieval testbed

UniME internship supervised by Francesco La Rosa. Small Python CLI project.
Milestone 2 adds local generation, a two-level retrieval prototype and preliminary
deadline execution. No UI, vector database or orchestration framework.

## Milestone 2: local RAG and bounded execution

Implementation and independent verification are complete. **Real generation is
blocked inside Codex**: local Ollama connections fail with `WinError 10013`.
The installed `qwen2.5-coder:3b` has 1.93 GB of weight data, but no successful
real model answer or actual inference device is claimed. No model was downloaded.
About 0.75 GB RAM was free at inspection; MX230 has 2 GB VRAM. Runtime uses BM25
on CPU and requests CPU generation, avoiding additional neural retriever loading.

Authoritative bounded results: [`results/milestone2_verified/summary.json`](results/milestone2_verified/summary.json),
[30-query comparison](results/milestone2_verified/retrieval30/comparison.csv),
[ordinary RAG attempts](results/milestone2_verified/rag_smoke/comparison.csv),
[deadline attempts](results/milestone2_verified/deadlines/comparison.csv).

| 30-query dev subset, seed 42 | P@1 | Recall@5 | NDCG@10 | Mean retrieval ms | Mean eligible docs |
|---|---:|---:|---:|---:|---:|
| Flat BM25 | 0.5333 | 0.9333 | 0.7631 | 8.960 | 3000 |
| Topic -> document BM25, top 5 topics | 0.3333 | 0.7667 | 0.6502 | 6.152 | 14.57 |

The hierarchy reduced candidates and performed worse on this subset. No quality
improvement is claimed. This is two levels, not a passage hierarchy. Topic routing
uses the query text and corpus content, never the query's known topic or qrels.
The original 602-query evaluation was not repeated.

Three ordinary smoke attempts and three dev queries x deadlines 1/3/5/10 returned
three evidence documents each after Ollama socket failure; **zero model answers**.
Deadline mean returns were 77.34 / 100.48 / 80.59 / 77.68 ms, with zero observed
overshoot on this fast failure path. This does not establish successful LLM deadline
performance. Time to first evidence, per-request times and errors are preserved.

Eighteen new fake-worker/control tests and thirteen existing tests pass. Fake
completion tests are separate from real experiments. See
[docs/methodology.md](docs/methodology.md) for timing boundaries, cancellation,
fallback policy, prompt/citation limits and official Ollama documentation sources.

From the project root, using the existing venv (new runtime code is standard-library):

```powershell
.\.venv\Scripts\python.exe scripts/test_milestone2.py
# Ordinary local RAG, with a 30-second safety cap:
.\.venv\Scripts\python.exe scripts/rag_cli.py rag --query "What is Aarskog-Scott syndrome?" --output results/rag_new
# Separate topic -> document configuration:
.\.venv\Scripts\python.exe scripts/rag_cli.py retrieve --mode hierarchical --topic-k 5 --candidate-k 50 --query "What is Aarskog-Scott syndrome?" --output results/hierarchy_new
# One warm indexed-service request, including all online stages in one budget:
.\.venv\Scripts\python.exe scripts/rag_cli.py deadline --deadline 3 --query "What is Aarskog-Scott syndrome?" --output results/deadline_new
```

Bounded experiment reproduction commands (new directories; no large grid):

```powershell
.\.venv\Scripts\python.exe scripts/rag_cli.py compare --output results/m2_repro30
.\.venv\Scripts\python.exe scripts/rag_cli.py rag-smoke --output results/m2_repro_rag
.\.venv\Scripts\python.exe scripts/rag_cli.py deadline-smoke --output results/m2_repro_deadlines
```

Use `--resume` with the identical command/configuration to reuse atomic job
checkpoints. Input, code, configuration and local model identities must match.
Completed errors are preserved rather than retried. **After restoring Ollama
access, use a new output directory.** Failed/intermediate diagnostic directories
are preserved; the final verified directory above is authoritative.

For the generation blocker, use **ordinary PowerShell outside Codex**:

```powershell
Set-Location D:\Portfolio\deadline-rag-research
ollama list
# If no local server is running, start `ollama serve` in a separate terminal.
.\.venv\Scripts\python.exe scripts/rag_cli.py rag-smoke --model qwen2.5-coder:3b --output results/m2_outside_rag
.\.venv\Scripts\python.exe scripts/rag_cli.py deadline-smoke --model qwen2.5-coder:3b --output results/m2_outside_deadlines
```

Free RAM first. A proposed smaller general instruction alternative is
[`qwen2.5:0.5b`, 398 MB](https://ollama.com/library/qwen2.5:0.5b), not downloaded
or silently substituted. If explicitly choosing it, run `ollama pull qwen2.5:0.5b`
and pass `--model qwen2.5:0.5b` with new output directories.

Request timing is explicitly warm **retrieval indexes**, not assumed warm Ollama.
Spawn/index setup is separately recorded; model loading, if needed, remains in the
generation budget. Completed evidence is saved early. Latest structurally valid
snapshots survive timeout; partial generation never becomes an answer. Worker
shutdown is bounded and reaped before reuse. An unconfirmed server cancellation
quarantines further generation via `.cache/ollama-pending/`; use the checked,
diagnostic-preserving [recovery procedure](docs/generation-recovery.md) after
quitting the local server. This is
best effort on a general-purpose OS, not hard real-time execution.

## Milestone 1: preserved complete-dev retrieval results

All four methods have been evaluated on the complete **602-query dev set**.
Both neural models were loaded from cached, pinned snapshots without network
access. Tested versions: sentence-transformers 5.7.0, transformers 5.20.2,
torch 2.14.1+cpu and NumPy 2.2.6.

The authoritative current run is
[`results/dev_restored/comparison.csv`](results/dev_restored/comparison.csv).
It records all nine macro metrics and latency statistics.
`experiment.json` records hashes, actual installed package
versions, RAM/GPU, configuration, index timing, and online timing boundaries.
`verification.json` records offline replay, `final_checks.json` records validation,
and `error_analysis.md` contains ten real cross-method disagreements, with query
IDs, ranking positions, observations and hypotheses. Earlier directories are
preserved, including the original
`results/bm25_dev/` and the separate legacy-entry-point reproduction.

| Method | P@1 | Recall@5 | NDCG@10 | Mean / p50 / p95 online ms |
|---|---:|---:|---:|---:|
| BM25 | 0.3388704319 | 0.9684385382 | 0.6936594052 | 8.697 / 7.730 / 15.459 |
| Dense | 0.6063122924 | 0.9368770764 | 0.8015529432 | 42.425 / 40.483 / 57.679 |
| RRF hybrid | 0.5016611296 | 0.9717607973 | 0.7765839999 | 59.439 / 58.032 / 79.065 |
| Hybrid + cross-encoder | 0.8222591362 | 0.9850498339 | 0.9229585873 | 15707.764* / 5241.493 / 7853.663 |

These timings are one real CPU run. **The reranker mean includes a 6,261,173.874 ms
outlier on `q_0000691-3` (about 104 minutes).** A tool wait during this part of
execution also stalled for about 105 minutes; the cause is unconfirmed. No samples
were removed or replaced. See `execution_notes.json` and raw `latencies.jsonl`.
Do not interpret the mean as uninterrupted steady-state performance. Original
BM25 control metrics and rankings remain identical; timing differs across runs.

## Installation (PowerShell, project root)

Python 3.10+; all dependencies belong in `.venv`. Network access to the package
index and Hugging Face is required for first-time neural setup. Never install
these packages globally.

```powershell
Set-Location D:\Portfolio\deadline-rag-research
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/test_retrieval.py
```

RAM inspection found about 12.7 GB total; available RAM varies between runs.
NVIDIA MX230 has 2 GB VRAM. Default device is CPU; free memory before neural
execution. `--device auto` only chooses CUDA when PyTorch supports the GPU's
architecture and at least 4 GiB VRAM is present. No global thread settings change.
Numerical libraries use two threads by default; BM25 runs serially. Neural
inference uses deterministic algorithms and seed 42.

## Run and compare

Run a smoke test first in a **new** output directory:

```powershell
.\.venv\Scripts\python.exe scripts/compare_retrieval.py --limit 3 --local-files-only --dense-revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --cross-revision 233902d25c440f23af6f7d6e94d2946bac0bee0a --output results/smoke_new
```

One command compares all four methods over all 602 dev queries:

```powershell
.\.venv\Scripts\python.exe scripts/compare_retrieval.py --local-files-only --dense-revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --cross-revision 233902d25c440f23af6f7d6e94d2946bac0bee0a --output results/dev_new
```

Output directories must not exist. A blocked model is recorded with its exception;
independent methods continue and the command exits with code 1. If only the
cross-encoder fails to load, dense and hybrid still run. A successful full run
exits with code 0. Runtime failures after successful initialization propagate;
partial artifacts must not be presented as complete results.

To reproduce the available BM25 experiment without third-party packages:

```powershell
.\.venv\Scripts\python.exe scripts/compare_retrieval.py --methods bm25 --output results/bm25_new
```

Verify saved scores/rank order and recompute metrics without model inference:

```powershell
.\.venv\Scripts\python.exe scripts/compare_retrieval.py --output results/dev_restored --verify-only
.\.venv\Scripts\python.exe scripts/analyze_dev.py --run results/dev_new
```

`--verify-only` checks current input hashes, sorted saved scores, duplicate and
unknown IDs, per-query metrics and aggregates. For hybrid it also recomputes RRF
from saved component rankings. This is **offline replay**, not repeated neural
inference or an online latency benchmark. Use `--limit 3` when replaying a smoke
run. `analyze_dev.py` writes ten real disagreements when multiple methods exist;
with BM25 alone it clearly labels its ten-case fallback and the blocker.

The commands above reuse already cached models. For initial downloads, omit
`--local-files-only` on a connected machine. Later runs should pin the **actual
commit hashes** from `experiment.json`:
`--dense-revision <dense-commit> --cross-revision <cross-commit>`. Initial `main`
is resolved to an actual repository commit before loading. Models are downloaded
under `.cache/models`; normalized float32 corpus embeddings under
`.cache/embeddings`. Cache identity includes corpus SHA256, model ID, actual
revision, encoding/tokenizer settings, dtype, device, batch size and library
versions. Array checksum, shape, finiteness and normalization are checked too.
Virtual environments, model downloads and embeddings are Git-ignored.

## Fixed protocol

- Corpus: 3,000 MedQuAD `3_GHR_QA` QA pairs sampled with seed 42. Documents
  contain topic + answer, with no question field. One shared corpus; 212 dev
  topics / 602 queries, 848 test topics / 2,398 queries; no topic-label overlap.
  Existing corpus, queries, qrels and splits are immutable in this milestone.
- Existing BM25 (`k1=1.5`, `b=0.75`, positive Robertson IDF) is reused.
  Dense uses `sentence-transformers/all-MiniLM-L6-v2` and NumPy dot products on
  normalized embeddings (cosine). Each retrieves 50; RRF constant is 60.
  Cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` reranks the top 50 fused
  candidates. All score ties use ascending document IDs. No alternate model is used.
- Shared binary evaluator computes macro Precision, Recall and NDCG at 1, 5, 10,
  supports multiple positive qrels, and rejects unknown IDs and duplicate rankings.
  Each query contributes equally. Precision divides by K even for shorter lists;
  recall divides by all labelled positives; ideal DCG uses min(K, positive count).
- **Dev only**: the new CLI has no test-evaluation option. Test files are only
  byte-hashed against the manifest; no test queries or rankings are read for
  evaluation or error analysis. The original entry point remains compatible:
  `python scripts/run_bm25.py --split dev --output results/legacy_new`.
- Per method, online queries run independently without cached query embeddings,
  cached retrieval lists or cached cross-encoder scores. Timing includes query
  encoding, retrieval/sorting, fusion, reranking and GPU synchronization as
  applicable. Loading/download, corpus indexing or cache loading, warmup,
  evaluation and output I/O are separate. Truncation probes are outside timing;
  the lightweight forward-length guard is included. One whole-pipeline query is warmed up
  before timing. Query batch = 1; corpus encoding batch = 8; rerank batch = 4.
  p50 is the median; p95 is the nearest-rank 95th percentile.
- Dense limit is **256** tokens: **825/3000 documents (27.5%)** truncate.
  Cross-encoder pair limit is **512**: **1360/30100 dev candidate pairs (4.5183%)**
  truncate; document-only lower bound with an empty query is 4.2%.
  Actual embedding-layer inputs were guarded across all 1810 dense and 7840
  cross-encoder forward batches, including probes/warmup. Maximum observed lengths
  were 256 and 512. Raw-length warnings are measurements, not inference failures;
  see [docs/sequence_lengths.md](docs/sequence_lengths.md). Warnings are not suppressed.
- Supported ST 5.7 APIs are `get_embedding_dimension()` and `max_seq_length`.
  The updated smoke and the full run's first three queries reproduce the original
  smoke rankings and scores exactly; all 602-query metrics replay exactly offline.

## Limitations and preparation scripts

Qrels label original answers and are incomplete. Seven answer templates are shared
across topic splits. Titles aid matching; related diseases and aliases may cross
topic boundaries. Truncation can discard answer content. **Not all leakage is
eliminated**, and retrieval metrics do not establish medical correctness.

The existing standard-library preparation scripts remain available:
`scripts/check_dataset.py` audits the processed sample;
`scripts/inspect_medquad.py` inspects local raw data.
`scripts/prepare_dataset.py` and `scripts/build_benchmark.py` **overwrite data**;
they were not run during this milestone. See [docs/progress.md](docs/progress.md)
for completed work, blockers and remaining experiments.
