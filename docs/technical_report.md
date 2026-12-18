# Deadline-Aware Hierarchical RAG on MedQuAD — Technical Report

**Internship, University of Messina (L-31).** Student: Tynchtykbek. Supervisor: Prof. Francesco La Rosa.
Version: 18 December 2026, branch `ui-demo`. This report follows the six tasks of the project proposal
(email of 31 October 2026). For every task it separates **implemented**, **verified result**,
**limitation** and **future work**. Detailed audit notes from November are in
[internship_report.md](internship_report.md) and [repository_audit.md](repository_audit.md).

Hardware for all local runs: laptop, Intel i5-8265U (4 cores / 8 threads), about 12.7 GB RAM, CPU only
(`num_gpu=0`), Windows, Ollama. No result in this report was produced on a GPU.

## Summary

| Task | Status | Main evidence |
|---|---|---|
| 1 Dataset | Done | 3,000 MedQuAD GHR pairs, topic-disjoint dev/test split, SHA-256 manifest |
| 2 Retrieval models | Done | 5 methods on the same 100 held-out test queries and 602 dev queries |
| 3 Local RAG | Done, slow | Answers with S1–S3 citations and an "insufficient evidence" status; 15–30 s per answer on CPU |
| 4 Hierarchy | Done (3 levels) | topic → document → passage; hierarchy is worse than flat BM25 on this data |
| 5 Deadlines | Mechanism done, answers late | Evidence always arrives in time; full answers do not fit 1–10 s on this CPU |
| 6 Evaluation | Partly done | Retrieval metrics complete; answer quality only with automatic proxies and a small manual review |

## 1. Dataset (Task 1)

**Implemented.** `scripts/prepare_dataset.py` reads the MedQuAD folder `3_GHR_QA` (Genetics Home
Reference): 1,086 XML files, one file per disease, 5,430 question–answer pairs. Empty and duplicate pairs
are checked; on this folder the checks removed nothing (0 empty, 0 duplicates). A fixed random sample
(seed 42) gives **3,000 pairs from 1,060 disease topics**. `scripts/build_benchmark.py` creates the corpus
(3,000 documents = topic title + answer), the queries and the relevance labels (qrels). The split is
**topic-disjoint**: dev has 602 queries from 212 topics, test has 2,398 queries from 848 topics, so no
disease appears in both.

**Verified.** Rebuilding the benchmark reproduces the tracked files (hashes in
`data/benchmark/benchmark_manifest.json`).

**Limitations.** One source only (GHR, genetic diseases). Each query has exactly one labelled relevant
document, so qrels are incomplete: another document can also answer the question. 251 of 3,000 answers
share 9 template texts (for example the "autosomal recessive" sentence); they were kept because the topic
differs.

## 2. Retrieval models (Task 2)

**Implemented.** BM25 (k1 = 1.5, b = 0.75), dense retrieval with `all-MiniLM-L6-v2`, hybrid retrieval with
Reciprocal Rank Fusion (constant 60), hybrid + cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`, top 50),
and a hierarchical BM25 (Section 4). Metrics: Precision, Recall and nDCG at K = 1, 5, 10, plus retrieval
latency (mean, p50, p95). The test queries were fixed (100 IDs, `Random(2026)`) and configurations were
frozen before the test run.

**Verified result** (`results/final/retrieval_test100.csv`, 100 held-out test queries):

| Method | Recall@1 | Recall@5 | nDCG@10 | p95 latency |
|---|---:|---:|---:|---:|
| BM25 | 0.40 | 0.98 | 0.723 | 7.8 ms |
| Dense | 0.60 | 0.92 | 0.794 | 47.8 ms |
| Hybrid RRF | 0.59 | 0.96 | 0.807 | 69.2 ms |
| Hybrid + cross-encoder | **0.84** | **1.00** | **0.931** | 8,542.6 ms |
| Hierarchical BM25 | 0.35 | 0.86 | 0.658 | 17.8 ms |

The cross-encoder is clearly the best for quality but about 1,000 times slower than BM25 on CPU. This is
the central quality–latency trade-off of the project. BM25 finds the right document in the top 5 almost
always (0.98), so it is a good fast first stage.

**Limitations.** Only 100 of 2,398 test queries were evaluated. The dense model truncates 825 of 3,000
documents (256-token limit). Dev602 contains one unexplained reranker timing outlier (about 104 minutes,
query `q_0000691-3`).

## 3. Local RAG pipeline (Task 3)

**Implemented.** `scripts/local_rag.py`: question → BM25 retrieval → top-3 evidence labelled S1, S2, S3 →
local model `qwen2.5-coder:3b` via Ollama → structured JSON answer. Each claim must cite S1–S3; the model
can answer `insufficient_evidence`. Local validation rejects broken JSON, unknown sources and answers cut
by the token limit. Temperature 0, seed 42, context 2,048 tokens.

**Verified result.** The pipeline produces cited answers. In the December fast-answer experiment
(Section 5.2) the 3B model answered 14–16 of 20 dev questions, abstained on 3–4, and needed
**22–29 s per answer on average**.

**Limitations.** The model was chosen because it was already installed and runs without a GPU; it is a
coding model and was not validated for medical answers (see [model choice](#model-choice)). Format
validation checks the citation labels, not whether the source really supports the claim.

## 4. Hierarchical retrieval (Task 4)

**Implemented.** Two hierarchies:
- topic → document (November): BM25 selects 5 topics, then ranks only their documents;
- topic → document → **passage** (December, `scripts/passage_retrieval.py`): documents are split into
  passages of whole sentences; a document gets the score of its best passage (MaxP); the top-3 passages
  can be the LLM evidence. Passage size (40/60/100 words) was chosen on dev602 (best: 100 words), then
  test100 was run once.

**Verified result** (test100, BM25 only, `results/passage_level/`):

| Method | Recall@1 | Recall@5 | nDCG@10 | Evidence length (top 3) |
|---|---:|---:|---:|---:|
| Flat BM25, documents | 0.40 | 0.98 | 0.723 | ≈ 2,300 chars |
| Hierarchical, documents | 0.35 | 0.86 | 0.658 | ≈ 2,400 chars |
| Flat BM25, passages | 0.38 | 0.97 | 0.714 | 1,286 chars |
| Hierarchical, passages | 0.31 | 0.80 | 0.627 | 1,387 chars |

**Interpretation.** On this dataset the hierarchy does **not** improve retrieval: when the topic step
chooses a wrong topic, the right document is lost (Recall@5 0.98 → 0.86). Passages do not improve
retrieval either, but they make the LLM evidence **about 45% shorter**, which is useful for speed.

**Limitations.** No passage-level relevance labels, so we only measure whether the passage comes from the
right document. Hierarchy was not compared on answer quality.

## 5. Deadline-aware execution (Task 5)

### 5.1 Deadlines of 1, 3, 5 and 10 seconds

**Implemented.** `scripts/deadline_rag.py` runs retrieval and generation in a worker and, at the deadline,
publishes the latest valid result: first evidence (documents), then an answer if it is ready.
`scripts/isolated_deadlines.py` runs 12 cold-model trials (3 dev queries × 4 deadlines), each with its own
Ollama server. Since December it accepts `--model`.

**Verified result** (`results/final/deadlines.csv`, `qwen2.5-coder:3b`):
- evidence returned in **12 / 12** trials; first evidence after 30–62 ms;
- the answer file was published on time in **8 / 12** trials (maximum overshoot 67 ms);
- **0 / 12** complete generated answers within the deadline.

**Second model, `qwen2.5:1.5b`, same protocol** (run 18 December 2026, laptop on AC power, Ollama 0.40.14,
12 cold trials in 259 s): **0 / 12** complete answers. All 12 trials ended with `outcome = timeout` and
published evidence only; publication overshoot 0–34 ms; first evidence after 53–103 ms. The cold start of
the 1.5B server alone (readiness) took 12.8–22.0 s (median 13.1 s), longer than every deadline, so a
smaller model does not solve the problem. A first attempt of this run overlapped with an Ollama shutdown
and is not used.

### 5.2 Fast answers: can a full answer fit in 10 seconds?

**Implemented.** `scripts/fast_answers.py` compares on 20 dev queries with a warm model: *baseline*
(document evidence ≤ 3,000 chars, 384 output tokens, 2 threads) and *fast* (top-3 passages ≈ 1,230 chars,
160 output tokens, 4 threads).

**Verified result** (`results/fast_answers/summary_all_runs.csv`, run 17 December 2026):

| Model / setting | Answers | Within 10 s | Mean time | Token F1 | Relevant doc cited |
|---|---:|---:|---:|---:|---:|
| qwen2.5-coder:3b baseline | 16 (+4 insufficient) | 0 / 20 | 29.2 s | 0.348 | 12 |
| qwen2.5-coder:3b fast | 14 (+3 insufficient, 3 cut) | 1 / 20 | 21.7 s | 0.384 | 7 |
| qwen2.5:1.5b fast | 11 (+1 insufficient, 8 cut) | 2 / 20 | 15.0 s | 0.354 | 2 |
| qwen3:4b fast | 13 (+3 insufficient, 4 cut) | 0 / 20 | 33.7 s | 0.419 | 9 |

**Interpretation.** The 10-second target is **not reached** on this CPU. The 3B model generates about
8 tokens/s, and reading the prompt alone takes 6–13 s. Faster settings save about a quarter of the time;
the smaller model is faster but cites the relevant document much less often. An exploratory cloud row
(Gemini, not approved by the supervisor, time not comparable) is in [cloud-baseline.md](cloud-baseline.md).

**Limitations.** 3 queries for deadlines and 20 for fast answers; one laptop; one run each. The deadline
service returns the *latest* valid snapshot, not a quality-ranked *best* one. Best effort, not hard real time.

<a id="model-choice"></a>
### 5.3 Model choice

All experiments use `qwen2.5-coder:3b` (1.93 GB weights). The reason was practical: it was installed and
fits in RAM without a GPU. Changing the model in the middle would break comparability. The professor
suggested Qwen3:4b (4.0 B parameters, 2.5 GB, general instruction model with a thinking mode that we turn
off). On CPU it is expected to be slower, so it cannot reach 10 s either. Measured
result (18 December 2026, same 20 dev queries and fast settings): mean **33.7 s** per answer (0 of 20 within
10 s, 4 answers cut by the 160-token limit), token F1 0.419 and the relevant document cited in 9 answers,
against 21.7 s, 0.384 and 7 for the 3B model. So Qwen3:4b is about 55% slower and slightly better on these
automatic proxies; with 20 queries and one run each this difference is a hint, not a proof.

## 6. Evaluation (Task 6)

**Implemented and verified for retrieval:** P@K, Recall@K, nDCG@K, latency mean/p50/p95, deadline
satisfaction, time to first evidence.

**Answer quality.** Retrieval metrics do not show whether the *answer* is correct. Three methods exist:
1. automatic proxies (`fast_answers.py`): token F1 and ROUGE-L against the MedQuAD reference, lexical
   citation support, "relevant document cited" — results in Section 5.2;
2. LLM judge (`final_eval.py`, Study 3): 0–2 scores for correctness, completeness, faithfulness and
   citation support. On 2 answers it gave 2/2 everywhere but made factual mistakes about the citations
   (`results/final/answer_review.md`), and it is the same model as the generator;
3. scoring plus judge agreement (`scripts/judge_agreement.py`, December): 20 dev answers are scored 0–2 for
   correctness and faithfulness by one annotator (here an AI assistant, see below); the LLM judge scores the
   same answers; we report exact agreement, weighted Cohen's kappa, and how token F1 relates to the score.

**Result of method 3 (18 December 2026).** The 3B model answered 40 dev queries in the fast setting: 32
completed answers, 5 `insufficient_evidence`, 3 cut by the token limit; mean 23.5 s per answer, 2 of 40
within 10 s, mean token F1 0.389 on the 32 answers, relevant document cited in 24 of them. A seeded sample
of **20 completed answers** was scored on correctness (against the MedQuAD reference) and faithfulness
(against the evidence the model saw) with the 0–2 rubric of Study 3.

**Who scored: an AI assistant (Claude).** The scores were
assigned by Claude with the written guide `evaluation/manual_scoring_guide.md` (reasons per answer are
kept in the project files), and then compared with the local LLM judge (`qwen2.5-coder:3b`, the generator
itself). The comparison therefore measures **agreement between two models**. The 20 AI scores: correctness 0/1/2 = 3/9/8, faithfulness 0/1/2 = 1/8/11. Typical problems found:
invented details (for Lesch-Nyhan a gene that is in neither reference nor evidence), a claim citing the
page of a different disease, and answers that say "yes, inherited" without the inheritance pattern or that
answer a different question.

| 20 answers | Correctness | Faithfulness |
|---|---:|---:|
| Exact agreement, Claude vs local judge | 0.45 | 0.45 |
| Within one point | 0.85 | 0.95 |
| Weighted Cohen's kappa | 0.02 | −0.17 |
| Mean score: Claude / local judge | 1.25 / 1.95 | 1.50 / 1.90 |

The local judge is lenient: it gave 2 to 19 of 20 answers for correctness and never gave 0, while Claude gave
0 to three answers. Agreement beyond chance is therefore about zero (kappa 0.02 and −0.17), and the high
"within one point" values only reflect that the judge almost always scores high. **The same-model judge is
not reliable for answer quality in this setup.** Some of its written explanations describe content of the reference answer that the answer itself did not contain (for example it credited an answer for the autosomal dominant pattern that the answer never stated). The automatic token F1 follows the Claude correctness score
much better (Spearman 0.73; mean F1 0.18, 0.24 and 0.56 for scores 0, 1 and 2), but it is a lexical proxy
and 20 answers are a small sample.

**Limitations.** Only 20 answers; one annotator, who is an AI model; the judge is from the same model
family as the generator; scores follow the MedQuAD reference text and are not a medical judgement. An independent human review is future work (Section 7). The small result files of these runs are in `results/december_2026/`.

## 7. Conclusions and future work

- A fully local RAG pipeline on a laptop CPU works and gives traceable, cited answers, but a complete
  answer takes 15–30 s. Within 1–10 s the system can reliably deliver **evidence**, not answers.
- Reranking gives the best retrieval (Recall@1 0.84) at seconds of extra latency; BM25 is the best fast
  first stage.
- Topic hierarchies did not help on MedQuAD GHR; passages mainly help by shortening the prompt.
- Answer quality is the weakest-measured part of the project. The same-model judge agrees with an independent
  scorer no better than chance (kappa ≈ 0) and is too lenient, so its scores should not be trusted.

**Future work (thesis, not done):** independent blinded human evaluation with more annotators (the scores here come from an AI assistant); a judge from a
different model family; GPU or streaming to reach the 10 s target; progressive retrieval that improves the
answer over time; a WikiLLM-inspired structured-knowledge system compared with flat and hierarchical RAG
(the reference and architecture are to be agreed with the supervisor; a small pilot exists in a separate
branch and is not part of these results).

**Use of AI tools.** Much of the code was written with AI assistants (Codex, Claude) under the student's
direction; every number in this report comes from files in the repository, listed next to each table.
