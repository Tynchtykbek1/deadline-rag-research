# Repository audit and research integrity review

Audit date 12 November 2026. Repository
[Tynchtykbek1/deadline-rag-research](https://github.com/Tynchtykbek1/deadline-rag-research),
branch [audit-snapshot-2026-11-12](https://github.com/Tynchtykbek1/deadline-rag-research/tree/audit-snapshot-2026-11-12),
commit [1f46f22c1c0648af17597ded32e270864ff9e55a](https://github.com/Tynchtykbek1/deadline-rag-research/commit/1f46f22c1c0648af17597ded32e270864ff9e55a).
The Linux checkout had 641 tracked files and a shallow history of one commit.
The original Windows workspace, model cache, Ollama installation and raw
MedQuAD XML were unavailable. All fixes were made locally. No commit or push
was performed.

## Architecture and experiment ownership

| Stage | Implementation and boundary |
|---|---|
| Sample and benchmark | `prepare_dataset.py` reads sorted `3_GHR_QA` XMLs, drops empty and duplicate case-folded QA pairs, then samples 3,000 with seed 42. `build_benchmark.py` deduplicates normalized topic-answer documents, makes the topic split and writes binary qrels. |
| Ranking | `run_bm25.py` implements positive-IDF BM25 with unique query terms and ID tie-breaking. `compare_retrieval.py` loads pinned Sentence Transformers models, caches normalized corpus vectors and ranks by dot product. `retrieval_utils.py` implements RRF with constant 60. The cross-encoder reorders the 50 fused candidates. |
| Hierarchy | `local_rag.py` builds BM25 over topic aggregates. It selects five positive-score topics and constructs a per-query BM25 index over their documents. The worker receives the query text and corpus. The runtime has no gold topic or qrel lookup. |
| Deadline orchestration | `rag_cli.py` drives `DeadlineService`. The worker writes numbered JSON snapshots with atomic replacement. The supervisor keeps eligible snapshots and terminates an over-budget worker. The CLI can save first evidence through a callback. The isolated and warm runners measure final publication separately. |
| Generation and citations | `local_rag.py` takes up to three context views and uses loopback Ollama. It accepts terminal stop output, checks the claim schema and resolves source labels against the supplied passages. A pending marker guards subsequent calls when cancellation is unconfirmed. |
| Evaluation | `evaluation.py` and `run_bm25.py` compute macro precision, recall and binary nDCG at 1, 5 and 10. `final_eval.py` owns the historical test100 and study3 protocol. `final_report.py` consolidates prior runs. `verify_audit_snapshot.py` checks the tracked evidence on a fresh checkout. |
| Experiments | `isolated_deadlines.py` uses Windows Job ownership. `paired_warm.py` uses a broker that drains late generation. `diagnostic_*_compare.py` tests one question with model or context changes. `progressive_answer_poc.py` is a separate extractive prototype. Its candidate stage has different timing from the deadline runner. |
| Tests and research records | `scripts/test_*.py` covers ranking, citations, worker timing, checkpointing, quarantine, recovery and platform control. `docs/internship_report.md` is the current synthesis. `results/` holds original exports and selected raw runs. |

`run_frozen_final.py` supplies a missing output global for the optional historical
HTML export. It delegates to `final_eval.py`. Use it only with the historical
inputs and byte-matched protocol. There is no need to consolidate or rerun
inference to verify the saved test100 rankings. Existing diagnostic runners
remain available for independent experiments.

## Findings and fixes

| Severity | Finding and evidence | Disposition |
|---|---|---|
| P0 | `DeadlineService.request` could accept a snapshot after the parent work cutoff when the worker stamped it earlier. The returned elapsed value also excluded diagnostics and response construction. | Check parent time after validation before promoting a snapshot, include job setup and response construction in internal timing, reject nonfinite budgets and overlapping requests. Added deterministic cutoff and input regressions. |
| P1 | The project summary omitted the completed warm results. Cold summary shows 12/12 internal returns and 8/12 on-time publications. Warm `details.json` shows 24/24 late publications with sources only. | Updated the report, README and checklist to include both protocols and use publication for deadline compliance. |
| P0 | The standalone BM25 and benchmark-builder CLIs could overwrite tracked outputs with default arguments. | The commands reject existing output directories. Verified both refusal paths and fresh-output reproduction. |
| P1 | A fresh Linux checkout fails `compare_retrieval.py` at the processed-input hash. The tracked LF file matches the Windows CRLF digest after line-ending conversion. Historical `final_eval.record` also rejects the LF form of `freeze.json`. | The normal dev comparison accepts the exact manifest digest or a digest-equivalent uniform line-ending conversion. The read-only verifier recognizes that conversion for frozen inputs and checkpoint references. The historical strict inference checks remain in `final_eval.py`. |
| P1 | README, progress and report text described completed test100 and study3 runs as pending. Historical refresh depends on 33 missing provenance entries and a host-specific freeze. | Updated current documentation and added a read-only audit entry point. Historical HTML, freeze, split, selected IDs and numerical artifacts are retained. |
| P1 | A completed structured answer can cite a valid label that fails to support its claim. The saved diagnostic review flags this in the first claim. The original response is missing here. Study3 judge prose also names sources absent from one answer and awards full completeness despite noting missing detail in another. | The report separates structural validity and semantic support. Cite the judge as exploratory, and assess claim-to-source support independently before reporting an answer-quality rate. |
| P1 | The context diagnostic grouped all positive cache reuse together. The two conditions had 24 cached tokens each in the first repetition and reused almost their entire prompts in the second. The scripts also used run-specific quarantine directories against the same local server. | New context runs report cached count and fraction. Missing metrics remain unavailable in output, and both diagnostics use the existing shared per-server quarantine. Original experiment files are preserved. |
| P1 | The extractive prototype called its pre-write candidate timing publication. Optional generation happens before the file write. | New output names that boundary `candidate_stage_ready_ms`. The prototype remains a candidate experiment with manual relevance review. |
| P1 | Two mock Windows tests imported `_winapi` directly and failed on Linux. Paired-warm tests depended on a cache directory created elsewhere in the suite. | Injected a fake Windows module and used ordinary temporary directories for independent tests. The native Windows test retains its platform guard. |

The supervisor has a small cleanup margin. Scheduling, filesystem writes, OS
termination and caller callbacks can consume it. A callback runs synchronously
and counts toward internal return, so keep it short. Worker termination and
server cancellation are separate. The isolated runner checks its owned
Windows process tree. The warm broker keeps the stream open until terminal
acknowledgement, with late results reserved for diagnostics. Direct HTTP
stream calls can also block within a socket read. The parent worker boundary
is the outer timeout mechanism for the deadline path.

The simple hierarchy re-estimates IDF and average document length within the
selected topics. This changes the scoring corpus and creates query-time index
cost. The held-out data show higher p95 and lower nDCG than flat BM25. Keep this
result in the report. The reranker improves ordering on its candidate set, but
its latency comparison includes both first-stage retrievers, fusion and the
cross-encoder. The experiments use the same held-out queries and ranking
depth. Their workload estimates exclude initialization and I/O. No measured
results establish performance on other hardware.

## Research integrity

| Evidence | Verification and interpretation |
|---|---|
| Benchmark | Rebuilt all five benchmark outputs from the tracked sample in a temporary directory with matching SHA-256 values. There are 3,000 documents, 1,060 topics, 602 dev queries from 212 topics and 2,398 test queries from 848 topics. Normalized topics and queries are disjoint. Seven normalized answer templates cross the split. The corpus is shared and includes reference-answer documents by design. Topic titles, related topics, possible aliases and incomplete qrels limit external validity. |
| Provenance | The sample records the XML filenames and deterministic sampling seed. The upstream MedQuAD revision and source XML bytes are absent, so raw-to-sample reproduction remains unverified. The freeze and selected IDs are internally consistent. The shallow snapshot cannot independently establish when the settings were frozen relative to test access. |
| Test100 | Verified all 500 ranking payload hashes, the five evaluation checkpoints and both saved CSVs. Each method used the same deterministic 100 IDs and the same qrels. Reproduced BM25 and hierarchical rank order for all 100, with tiny floating-point differences in three hierarchical score lists. Reproduced RRF from the saved lexical and dense lists and checked that reranking retained each fused candidate set. Dense embeddings and cross-encoder scores were not regenerated. |
| Metric definitions | For each query, precision divides labelled hits by K, recall divides by positive labels and nDCG discounts the position of each hit by log2(rank + 1). Then the code averages across queries. With one positive label per query, recall is a labelled-hit rate. This evaluation leaves unlabelled alternatives and answer faithfulness unmeasured. |
| Dev results | Recomputed the separately tracked 602-query BM25 baseline from its saved rankings. P@1 was 0.338870, R@5 was 0.968439 and nDCG@10 was 0.693659. The full dev602 comparison and dev30 hierarchy rows are available as summaries. The 104-minute reranker outlier remains in the historical mean and its cause is unverified. |
| Cold deadline | Recomputed the tracked 12 summary rows. There were 8/12 on-time publications, 12/12 in-budget internal returns and 0/12 completed answers. Maximum publication overshoot was 67.49 ms. Final evidence contained a labelled document in all 12 cases and first evidence in eight according to the consolidated review. The raw isolated trials and first snapshots are absent, so these relevance counts and underlying process timings remain summary-backed. |
| Warm deadline | Compared all 26 published JSON payloads with their records in `details.json`. Two untimed baselines published structurally accepted answers in 39.2 and 59.8 s. All 24 timed trials published sources only and were late by 47.0–162.0 ms. Fixed A-before-B order, three dev questions, shared-host variability and prompt-cache carryover limit conclusions about mode differences. |
| Study3 | Verified all three generation payloads and their query IDs. Two structurally accepted outputs returned internally at 31.6 and 37.8 s. One abstention returned at 45.4 s. Both judge records score every dimension 2/2, with inconsistencies noted above. These are individual development examples. |
| Model and context diagnostics | One 3B and one 1.5B run on the same question recorded 48.9 s and 24.3 s and produced 136 and 88 output tokens. Both used two reported CPU threads. The separate 1.5B context diagnostic used four threads, two orders, 691 versus 439 prompt tokens and variable cache reuse. Server-side total, prompt evaluation and generation durations have distinct meanings. Neither experiment isolates an average causal speedup. |
| Extractive prototype | The saved heuristic selected two definition sentences and abstained once on three manually inspected development cases. The old extraction picked a prevalence sentence and a resource list for two of those questions. The newer sample contains definition questions only. Exact copying gives traceability. Coverage, entity matching, relevance and useful abstention still need held-out annotation across intents. |

## Validation and next steps

- Python 3.12 on Linux. 84 unit and control tests passed. The native Windows
  Job Object test was skipped on Linux. Syntax compilation and
  `git diff --check` passed.
- The offline verifier, three-query BM25 smoke and saved-score verification,
  and three-query extractive smoke ran successfully. The latter yielded two
  candidates and one sources-only result. No neural or Ollama inference was
  rerun, and there were no model downloads.
- The original snapshot has 6 exact and 1 line-ending-equivalent frozen input
  digest, and 9 exact plus 8 line-ending-equivalent frozen code digests.
  The 22 pinned neural model files are absent. Of 41 entries in consolidated
  provenance, 8 match the tracked snapshot by exact or line-ending-equivalent
  hash and 33 are absent. Key missing directories include `results/dev_restored`,
  `results/milestone2_verified`, `results/isolated_cold_1788_30484` and
  `results/rag_structured_31345_21638`. The audit patch changes four
  freeze-pinned scripts. Use the original Windows environment for an exact
  historical inference replay.

1. Before submitting, recover the missing historical run directories and the
   upstream MedQuAD revision from the original workspace if available. Check the
   files against `results/final/provenance.json` and preserve the original exports.
2. Submit the current Markdown report with the saved test100 and deadline tables.
   Use the plain-English guide to rehearse why ranking success and response
   success are different measurements.
3. For the next answer study, define the usefulness and claim-support rubric
   before collecting a larger held-out sample. Use an independent reviewer.
   Record evidence readiness, candidate readiness, final publication, generation
   completion and server settlement separately. Use fresh output directories.
