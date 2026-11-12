# Final milestone resumption ? 7 November 2026

The test100 and study3 runs below were pending on 7 November. Both are present in the 12 November snapshot. See the current [audit](repository_audit.md) for verification and remaining gaps.

The historical milestone-2 stop instruction below is superseded by the user's
request to resume final evaluation and reporting. No commit or push.

- Inspected working tree, final artifacts and checkpoint directories before any
  evaluation launch. Get-Process returned no Python/Ollama processes. CIM process
  command-line inspection was denied. No final execution.lock, test100 directory
  or study3 directory existed. Historical experiment checkpoints were retained.
- Existing freeze and exact 100 test / 3 dev IDs reused. `final_eval.py prepare`
  passed input, model, code, package and generator-identity validation. No frozen
  source/settings/selection files were edited and no model was downloaded.
- Consolidation checked all 12 isolated deadline checkpoint fingerprints and
  payload hashes and reused the verified four-method 602-query dev artifacts.
  No dev reranking or deadline trial was repeated. Results: 8/12 publication
  deadlines met, 12/12 internal returns, 0/12 answers, max overshoot 67.4894 ms.
- Five final protocol tests passed. Refresh exposed an undefined FINAL global
  only at the optional HTML export. Added `scripts/run_frozen_final.py` to bind
  the intended output path without changing frozen source hashes. Refresh now
  succeeds and exports the English Markdown and HTML report.
- Added `docs/requirements_checklist.md`, updated README with current findings,
  exact ordinary-CMD completion command and attachment list. English draft is
  artifact-backed and states all pending work. Earlier socket-only milestone
  findings are historical; the later completed structured diagnostic is included.
- First unfinished experimental step is test100, then study3. Both remain PENDING,
  unrun: the frozen protocol already assigns the long evaluation to ordinary CMD
  (26.4-minute projection from retained means). Shared Ollama quarantine from the
  earlier interrupted trial is still present; recovery must collect independent
  shutdown evidence in ordinary CMD before study3. It was not manually cleared.

Use the single README command after quitting any existing Ollama instance. Reuse
valid final checkpoints on subsequent runs. Do not resample, retune, regenerate
the freeze or retry generation/judge attempt sentinels. Current report status is
DRAFT; final experiment completion depends on the external command's artifacts.

---

# Project progress - milestone 2

UniME internship, supervisor Francesco La Rosa. One agent; no commit or push.

## Completed in milestone 2

- Read existing guidance/code/README/progress and `results/dev_restored`.
  No AGENTS.md found in the workspace or checked ancestor directories.
  Preserved user changes, frozen benchmark and original results. No 602-query
  evaluation repeated, no test evaluation, no final report started.
- Added minimal standard-library CLI local RAG with bounded Ollama requests,
  evidence-only prompt, ID citation validation, insufficient-evidence fallback,
  and evidence preservation on backend errors. IDs/citation checks are structural,
  not factual or medical correctness checks.
- Added genuine topic -> document BM25 routing from corpus-only topic
  representations. Candidate topics come from actual query text, never known
  query-topic metadata. Topic count and candidate/evidence budgets configurable.
- Added preliminary deadlines 1/3/5/10 with one monotonic perf_counter budget,
  early completed evidence, latest valid completed snapshots, bounded process
  termination and persistent generation quarantine after uncertain cancellation.
  One worker; immutable commands avoid observed Windows sharing races.
- Added atomic per-query checkpoints/resume validating config/input/code/model
  identities and result hashes. Verified resume reused all checkpoint bytes
  without additional generation attempts.
- Eighteen deterministic fake-worker/control tests and thirteen prior retrieval
  tests pass; compile check passed. Fake tests are not real model experiments.
- Ran the deterministic 30-query dev comparison, without generation/neural
  reranking. Final authoritative results: `results/milestone2_verified`.
  Earlier diagnostic runs retained, including a coarse-clock run and an IPC
  sharing-error run. Final high-resolution results and all source hashes verified.
- Ran three real ordinary RAG attempts and exactly 3 fixed queries x 4 deadlines
  in the final bounded deadline smoke. All 15 preserved three evidence documents;
  all generation attempts hit WinError 10013. No real successful answers claimed.
- Verified hierarchy gate on all real 30-query records, valid ranking IDs,
  no workers or pending generation markers left, preserved old outlier and hashes.
- README commands updated; `docs/methodology.md` specifies warm/cold conditions,
  timing scope, fallback/cancellation, official API sources and limitations.

## Actual bounded results

| 30-query dev retrieval | P@1 | Recall@5 | NDCG@10 | Mean / p50 / p95 ms | Mean eligible docs |
|---|---:|---:|---:|---:|---:|
| Flat BM25 | 0.5333 | 0.9333 | 0.7631 | 8.960 / 8.661 / 12.774 | 3000 |
| Two-level BM25 | 0.3333 | 0.7667 | 0.6502 | 6.152 / 6.279 / 9.049 | 14.57 |

The prototype has lower quality on this subset; no hierarchy improvement claimed.
Generation answers: 0/3 ordinary, 0/12 deadline, due to the local socket blocker.
Ordinary returns: 621.92, 76.83, 179.38 ms, all evidence outputs.

| Requested deadline s | Requests | Mean return ms | Mean time to first evidence ms | Max overshoot ms |
|---:|---:|---:|---:|---:|
| 1 | 3 | 77.34 | 49.93 | 0 |
| 3 | 3 | 100.48 | 66.34 | 0 |
| 5 | 3 | 80.59 | 52.70 | 0 |
| 10 | 3 | 77.68 | 44.44 | 0 |

These are real retrieval plus fast Ollama-failure measurements, not successful
LLM deadline generation. Retrieval indexes are explicitly warm; spawn/index setup
is excluded and recorded separately. Ollama residency is unknown, not warmed by
this implementation. Model loading would count inside requests if reachable.

## Blocked and next action

Ollama executable client 0.40.14 exists. Local disk manifest confirms installed
`qwen2.5-coder:3b`, 1,929,903,072 weight bytes, manifest SHA
`ce40a49b0aa2b3b607d26a603e0f2db06a256cecbc9cca7adf893ae11a80275a`.
Server version/residency/device and real generation quality remain unknown.
`ollama list` and Python HTTP both fail to reach 127.0.0.1:11434 with
`[WinError 10013] An attempt was made to access a socket in a way forbidden by its access permissions`.
No model downloaded and no cloud/paid API used. Hardware: 12.7 GB RAM, about
0.75 GB available at initial inspection; MX230 2 GB VRAM. CPU retrieval only;
requested generation CPU with two threads, temperature 0, seed 42, 2048 context,
128 output tokens. Actual model inference was not performed.

Run `ollama list` in ordinary PowerShell outside Codex; if the server is not
running, start `ollama serve` in another terminal. Free RAM, then execute the
outside-Codex smoke commands in README with NEW output directories. Completed
error checkpoints are deliberately not retried on resume. The installed model
is coding-specialized; if a smaller general instruction model is required,
`qwen2.5:0.5b` (published 398 MB) is proposed only, not downloaded/substituted.

Successful real ordinary generation, real generation cancellation behavior and
successful deadline-constrained generation remain unverified/blocked. Independent
implementation, fake tests, retrieval comparison and failure-path smoke are done.
Stop at this milestone; do not launch a full evaluation or final report.

The historical 104-minute outlier is preserved unchanged, with unknown cause.
The historical record below remains for the completed retrieval milestone.

---

## Historical milestone 1 - 2026-11-06

UniME internship, supervisor Francesco La Rosa. Single-agent execution.

## Completed

- All four requested methods completed on all 602 dev queries, in
  `results/dev_restored/`. No test evaluation or inspection of test rankings.
- Preserved source data, benchmark, original BM25 results, the user's
  `results/smoke_restored`, and all earlier experiment directories.
- Validated original smoke: four methods, three queries each, 50 distinct known
  document IDs per query, finite scores, valid score order and exact metric replay.
- Installed versions verified from metadata and source: sentence-transformers
  5.7.0, transformers 5.20.2, torch 2.14.1+cpu, NumPy 2.2.6, Hub 2.4.0.
  Replaced deprecated dimension and length APIs with `get_embedding_dimension()`
  and `max_seq_length`; minimum ST dependency is 5.7.
- Added offline pinned-snapshot reuse with matching file-exclusion filters.
  Both requested models loaded locally without online model_info requests:
  dense revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, cross-encoder revision
  `233902d25c440f23af6f7d6e94d2946bac0bee0a`.
- Investigated raw-token warnings 641 > 256 and 639 > 512. These occur during
  untruncated length measurement, outside inference. Kept warnings visible.
  Actual long-input probes: dense 1000 -> 256; cross pair 1006 -> 512 tokens.
  Real embedding-layer guards checked every forward batch (1810 dense, 7840 cross)
  without exceeding limits. See `docs/sequence_lengths.md`.
- Repeated three-query smoke after fixes in `results/smoke_truncation_checked`:
  rankings, scores and metrics exactly equal the original smoke for all methods.
  The full run's first three rankings and scores also match this checked smoke.
- Thirteen tests passed, including manually calculated evaluator and RRF cases,
  duplicate/unknown IDs, nonfinite scores, cache invalidation, forward-length
  guard rejection, and offline snapshot filtering. Source hashes match executed code.
- BM25 control reproduced exactly: P@1 0.3388704318936877, Recall@5
  0.96843853820598, NDCG@10 0.6936594051880304; all original top-10 rankings
  and scores match. All methods' full metrics replay with zero difference.
- Corpus embeddings reused from a validated cache. BM25 indexing 0.2974 s;
  dense cache loading/validation 0.0432 s, separate from online query latency.
- Dense truncation: 825/3000 documents, 27.5%. Cross empty-query document lower
  bound: 4.2%; actual candidate pairs: 1360/30100, 4.5183%, affecting 140 unique
  documents. No corpus changes or chunking.
- Saved all nine macro metrics, rankings, per-query metrics, raw latencies,
  environment/package versions, model revisions, hashes and configuration.
  `error_analysis.md` contains ten actual method disagreements with IDs and ranks.
- Earlier source audit (preserved in `results/retrieval_dev_final`) reconstructed
  all 3000 selected records exactly from 1086 original XML files, seed 42.
  Corpus, dev inputs and byte-only test hashes still match the manifest.
- No commits, pushes, global Git settings, new RAG components or model substitutions.

## Actual complete-dev results

| Method | P@1 | Recall@5 | NDCG@10 | Mean / p50 / p95 ms |
|---|---:|---:|---:|---:|
| BM25 | 0.3388704319 | 0.9684385382 | 0.6936594052 | 8.697 / 7.730 / 15.459 |
| Dense | 0.6063122924 | 0.9368770764 | 0.8015529432 | 42.425 / 40.483 / 57.679 |
| Hybrid | 0.5016611296 | 0.9717607973 | 0.7765839999 | 59.439 / 58.032 / 79.065 |
| Reranked | 0.8222591362 | 0.9850498339 | 0.9229585873 | 15707.764 / 5241.493 / 7853.663 |

CPU, query batch 1, neural threads 2 / interop 1, rerank batch 4; BM25 serial.
Online timing includes each pipeline's query encoding, retrieval, fusion and
reranking where applicable, synchronization and the length guard. Loading,
corpus indexing/cache loading, probes, warmup, I/O and evaluation are excluded.

## Blocked / limitations

No remaining dependency or model blocker: earlier DNS installation failure was
resolved by the user, and this run reused cached models. Failed diagnostic smoke
runs were retained; their outer-model hook was corrected to observe the embedding
layer because ST 5.7 directly calls the HF model's forward method.

Latency is not a clean uninterrupted performance benchmark. During reranking a
55-second tool wait took 6297.823 seconds. Query `q_0000691-3` recorded
6261173.874 ms (about 104 minutes), versus the next largest 10715.139 ms.
Exact cause is unconfirmed. The outlier is retained in raw latency and mean;
no samples were dropped, replaced or used to invent an adjusted timing.
See `execution_notes.json` and `reranked/latencies.jsonl`.

Incomplete qrels, seven shared answer templates, topic-title matching, disease
aliases and neural truncation remain limitations. Not all leakage is eliminated.
Retrieval metrics do not measure medical correctness.

## Remaining

Required retrieval experiments and the ten-example dev analysis are complete.
If a clean latency comparison is needed, rerun a separately labelled experiment
while the host stays awake and stable; preserve this run's unfiltered timings.
Milestone 1 scope excluded generation and hierarchy; milestone 2 is documented
above. No test evaluation or LLM-as-a-Judge has been added.
