# Local retrieval and deadline-aware evidence delivery
## UniME internship - EXPLORATORY FINAL
Supervisor Francesco La Rosa. Evidence verification update 18 November 2026.
The 100-query held-out retrieval run and three-question development study both
have saved artifacts. The [submission verification](repository_audit.md#submission-verification)
records the reviewed commit and the evidence available for each result.

### 1. Problem and scope
The internship investigates whether a small, reproducible retrieval-augmented
generation system can provide useful intermediate evidence under restricted local
compute and short response budgets. Two questions must be separated: whether a
retriever finds labelled documents, and whether a generated answer accurately
uses those documents. A third question concerns when an output becomes available
to a caller. A valid JSON answer, a successful unit test and a timely evidence
snapshot are different observations; none establishes clinical reliability.

The implementation is a Python command-line testbed, without a vector database
or orchestration service. Retrieval settings were fixed using development work.
The saved protocol specifies freezing configurations and source, input and model
hashes before selecting 100 test IDs with Random(2026) from sorted IDs. The same 100 IDs
are assigned to all five methods. This is a **100-query held-out test subset**,
not the complete 2,398-query test set. The selected IDs and freeze record are in
`results/final/`; parameters must not be adjusted after observing test results.

```text
Frozen corpus -> lexical / dense / fused / reranked / topic routing
                          | ranked evidence
                          v
Query -> bounded worker -> structured local Ollama -> claims + source labels
                          | deadline snapshot          | local validation
                          v                            v
                  published evidence              completed answer
                          |                            |
                  owned-server cleanup -----> checkpoints / evaluation
References and qrels -----------------------> evaluation only
```

### 2. Dataset and benchmark construction
The source is MedQuAD, whose maintainers describe 47,457 medical QA pairs from
12 NIH websites [1]. This experiment uses only a fixed 3,000-pair sample from
`3_GHR_QA`, not the entire collection. Sampling used seed 42. The sample covers
**1,060 disease topics**, a broad topic set but a small, source-specific and
nonrepresentative collection. Documents contain topic title and answer text;
the question is not a document field. Normalized topic/answer deduplication and
topic-disjoint splitting produce 602 dev queries across 212 topics and 2,398 test
queries across 848 topics. All methods share the same 3,000-document corpus.

Binary qrels identify original answer documents. They are incomplete: an unlabelled
document may still answer a query. Seven normalized answer templates cross split
boundaries. Titles facilitate matching; related diseases and aliases can also
cross topic labels. Thus topic separation does not eliminate all leakage. The
submission review preserves the tracked benchmark files and experiment records.

<!-- PAGE -->
### 3. Retrieval methods and evaluation
BM25 uses k1=1.5, b=0.75 and positive Robertson IDF [2]. Dense retrieval uses
normalized embeddings from all-MiniLM-L6-v2 and cosine/dot-product ranking [3].
Hybrid retrieval combines the top 50 lexical and dense results using Reciprocal
Rank Fusion with constant 60 [4]. Hybrid+reranker scores the top 50 fused candidates
with ms-marco-MiniLM-L-6-v2 [5]. Ties use ascending document IDs. The two-level
hierarchy first ranks corpus-derived topic representations, selects five topics,
then applies BM25 only to documents in those topics. It never uses the query's
known topic or reference answer for routing.

Precision, Recall and NDCG are macro-averaged at K=1,5,10: nine metrics per method.
Precision divides by K even when fewer documents are returned; Recall uses all
labelled positives. Full tables are in `retrieval_dev602.csv`, `hierarchy_dev30.csv`
and `retrieval_test100.csv`. Online latency includes query encoding, search,
sorting, fusion and reranking as applicable, with device synchronization.
Model and index loading, cache validation, warmup and result I/O sit outside
this timer. Hierarchical BM25 builds its restricted per-query index inside
the timer.

| Method, 602 dev queries | P@1 | R@5 | NDCG@10 | Mean / p50 / p95 ms |
|---|---:|---:|---:|---:|
| bm25 | 0.339 | 0.968 | 0.694 | 8.7 / 7.7 / 15.5 |
| dense | 0.606 | 0.937 | 0.802 | 42.4 / 40.5 / 57.7 |
| hybrid | 0.502 | 0.972 | 0.777 | 59.4 / 58.0 / 79.1 |
| reranked | 0.822 | 0.985 | 0.923 | 15707.8 / 5241.5 / 7853.7 |

The reranker gives the strongest reported dev ranking metrics, at much higher CPU
cost. Its mean retains an unexplained **6,261,173.874 ms (about 104-minute)** outlier
for q_0000691-3. Its cause is unconfirmed. The audit reproduced the dev602 retrieval metrics from 2,408 saved rankings
and confirmed the outlier and reranker latency statistics from the original
602 timing records. The outlier is recorded in
`results/final/status.json`. The mean and percentile values are from
`results/final/retrieval_dev602.csv`.

On the separate 30-query dev subset, flat BM25 achieved P@1=0.5333,
R@5=0.9333 and NDCG@10=0.7631. Hierarchical BM25 achieved 0.3333, 0.7667 and
0.6502 respectively. Mean eligible documents fell from 3,000 to 14.57, with mean
latency 8.960 versus 6.152 ms. The 30-query and 602-query tables describe separate
experiments.

| Method, 100 held-out queries | Recall@1 | Recall@10 | nDCG@10 | Saved p95 ms |
|---|---:|---:|---:|---:|
| BM25 | 0.40 | 0.99 | 0.723 | 7.8 |
| Dense | 0.60 | 0.96 | 0.794 | 47.8 |
| Hybrid RRF | 0.59 | 0.99 | 0.807 | 69.2 |
| Hybrid + cross-encoder | 0.84 | 1.00 | 0.931 | 8542.6 |
| Hierarchical BM25 | 0.35 | 0.99 | 0.658 | 17.8 |

The audit recalculated the table from 500 ranking checkpoints and the frozen
qrels, reproduced both lexical rankings from the corpus and reconstructed hybrid
RRF from the saved BM25 and dense lists. The cross-encoder reranked the same 50
fused candidates and placed more labelled documents near the top, with median
retrieval latency above 5 seconds. The hierarchy gave weaker rankings and higher p95 than flat BM25
on these 100 queries. The dev30 retrieval metrics were replayed on the fixed
30-query sample. The recovered dev30 table reports lower historical mean
latency for the hierarchy. Workload size and per-query indexing overhead affect these comparisons.

The saved test100 setup records 825/3,000 dense documents (27.5%) exceeding
the 256-token limit. The historical dev602 notes report 1,360/30,100 reranking
pairs (4.5183%) exceeding 512 tokens. The underlying development records are
absent from the snapshot. Truncation applies to model inputs. The hardware is a
Windows host with about 12.7 GB RAM and an NVIDIA MX230 with 2 GB VRAM. The recorded retrieval experiments used CPU and two neural threads.

<!-- PAGE -->
### 4. Local generation and preliminary quality assessment
The installed qwen2.5-coder:3b model is used through Ollama's local generate API
and structured outputs [6,7]. This coding-oriented model is not validated for
medical answering. Settings remain temperature 0, seed 42, two threads, requested
CPU execution, context 2048 and 384 output tokens. Evidence consists of at most
three documents, each viewed through a 1,400-character cap with 3,000 characters
overall. These character limits do not guarantee that every prompt fits a token
window. Omitted text and available server token/timing fields are retained.

The model returns status plus a short claims array. Each claim must provide text
and source labels drawn from the request-local S1/S2/S3 mapping to document IDs.
Local validation rejects malformed JSON, missing/unknown sources and token-limit
endings. Only model-provided claim/source pairs are rendered. Sources are never
invented for uncited prose. Prompts require preservation of qualifiers such as
"some cases", "may" and percentages. Format validation cannot establish that a
source supports a claim, and the stored faithfulness field remains not assessed.

The consolidated diagnostic review in `results/final/structured_review.json`
reports an internal return of 64,015.2 ms and first evidence at 49.357 ms.
It records a **citation-support error**: claim 1 cited S1 alone, while its
developmental description and male predominance required S3. Claim 2 retained
"some cases." The original request record and cited passages confirm this
specific support gap.

A separate preliminary study fixes three distinct dev IDs with seed 2026, at most
one generation per question (120 seconds each), and at most one judge call for each
completed answer. References are read only after generation and used exclusively
for evaluation. Failure/abstention/raw-output records are retained; persisted call
sentinels prevent automatic retries after interruption. Unconfirmed requests halt
the study through the existing pending-marker protection.

The exploratory judge uses the same installed model: this is **self-evaluation
with limited independence**, not ground truth or human annotation. A 0/1/2 rubric
scores correctness and completeness against the reference, and faithfulness and
citation support against evidence. Prompt/data, scores, explanations and failures
are recorded. Question, answer, reference and evidence are explicitly untrusted
data. Bounded judge views may omit reference/evidence text; full references and
omission counts are retained for review. The readable table is
`results/final/answer_review.md`. The study recorded two structurally accepted
answers and one abstention. The accepted answers returned internally in 31.6
and 37.8 seconds. Both received 2/2 in every model-judged dimension. For
`q_0000612-2`, the judge incorrectly counted S1 among the answer's citations. For `q_0000950-1`, the judge awarded full completeness and
credited coverage of complications absent from the answer. The saved scores
describe the same-model judge output. This study has no independent answer-quality
estimate.

<!-- PAGE -->
### 5. Deadline results and lifecycle
The consolidated cold-model records in `results/final/deadlines.csv` describe
three fixed dev queries, each at 1/3/5/10 seconds. The recorded protocol starts
an owned local Ollama server on a separate port in a Windows Job Object for each
trial. Readiness and retrieval-index setup occur before the request budget. Model
loading, when reached, falls within that budget. "Cold-model" means no resident model in the new server,
not flushed filesystem caches or an otherwise idle machine.

All **12/12** trials returned evidence; **0/12** returned a completed generated
answer. Publication, including serialization/flush overhead, met the exact budget
in **8/12** cases. Maximum publication overshoot was
**67.4894 ms**. The internal service return met all 12 budgets. The supervisor
observed its first eligible evidence snapshot at **30.09–61.64 ms**, before the
early-evidence file write. Final publication is the deadline metric. All rows
record HTTP transmission as unknown, so the onset of server inference is unverified.

| Timing component | Minimum ms | Maximum ms |
|---|---:|---:|
| Server readiness, excluded | 4913.1 | 13621.6 |
| Index setup, excluded | 722.8 | 1511.6 |
| Response publication | 989.7 | 10067.5 |
| Owned-server cleanup, after publication | 14.0 | 31.3 |
| Total case duration | 8695.5 | 23856.2 |

The consolidated rows report that **12/12** final evidence sets and **8/12**
first snapshots contain a labelled positive under the dev qrels. The audit
recalculated these counts from the original evidence IDs and dev qrels. The
12 original trial checkpoints and first snapshots reproduce the published
deadline table and summary.
This label-based comparison measures retrieval relevance within incomplete qrels.

Response publication and server cleanup are distinct events. Client socket closure
or worker termination alone is not confirmation that a shared server cancelled.
The isolated runner verifies zero active processes in its owned Job before clearing
quarantine and proceeding. Cleanup/resource occupation can continue after response
publication; total CLI duration is not bounded by the response deadline. The
[historical lifecycle note](deadline-lifecycle.md) describes a separate, incomplete
shared-server experiment. It is outside the cold and warm trial totals.

A separate warm experiment paired hybrid retrieval with hybrid plus reranking.
The two untimed baseline trials produced structurally accepted answers in
39.2 and 59.8 seconds. All 24 deadline trials published sources only, and all
24 exceeded their 1, 3, 5 or 10 second budget at publication. The saved
diagnostics contain terminal server responses for 18 timed trials and record
that generation was never submitted in the other six. The fixed A-before-B
order, small query set and variable prompt-cache reuse limit causal conclusions
about reranking latency.

<!-- PAGE -->
### 6. Conclusions, limitations and thesis extensions
The implemented pipeline supports reproducible comparisons, structural generation
validation, early evidence publication and conservative process cleanup. Observed
dev results favour cross-encoder reranking for ranking quality at significant CPU
cost; the current topic hierarchy sacrifices quality while narrowing candidates.
The negative generation/deadline findings are equally important: structured output
does not guarantee citation support, and a 1-10 second cold-model budget produced
no complete answers on this hardware. Observed overshoots preclude a hard real-time
claim. This is an engineering prototype, not a clinical decision-support validation.

The main threats to validity are incomplete qrels, repeated answer templates,
topic-title effects and related-disease leakage; truncation; a small, selected
generation sample; coding-model suitability; self-judging bias; unknown HTTP
transmission; setup excluded from deadline budgets; host memory contention; and
the unexplained timing outlier. The 1,060-topic sample provides breadth without
establishing representativeness. Unit-test counts are software checks only and
are never used as evidence of answer quality.

A three-question extractive proof of concept copied two definition sentences
and abstained on the third question. All three ask for definitions.
The source text is copied verbatim. That supports traceability of the extraction.
It leaves question relevance and sufficiency for manual review. The historical
candidate-stage timing excludes file publication and any later generation.

One model diagnostic recorded 48.9 s for Qwen2.5-Coder 3B and 24.3 s for
Qwen2.5 1.5B on one prompt. Output length also changed from 136 to 88 tokens.
In the four context runs, 1,200 characters reduced the reported prompt length
from 691 to 439 tokens. Prompt-cache reuse and generation length differed across
runs. The shorter context also omitted more evidence. These diagnostics show
observed timings for specific runs, with no general estimate of speed or quality.

Future thesis work can investigate passage-level hierarchies, evidence/claim
entailment checks, independent blinded human review, a suitable independent judge,
larger held-out evaluation, latency distributions under controlled resource load,
and a documented server cancellation protocol. WikiLLM integration and medical
images remain **future thesis work**, not implemented internship results. They
would require separate data provenance, task definitions and safety evaluation.

### Reproducibility and evidence
This snapshot includes test100 rankings, study3 generation and judge records,
warm paired trials, and the final development and cold-deadline summaries.
The companion `deadline-rag-original-evidence.zip` contains the 33 provenance
files outside the reviewed GitHub commit. All 33 SHA-256 hashes matched
`results/final/provenance.json`. The archive includes the original dev30 table,
while historical dev30 timings and non-reranker dev602 timings remain backed
by the recorded tables. The audit verifies the tracked data and
saved test100 metrics with `python scripts/verify_audit_snapshot.py --replay-lexical`.
Frozen settings and samples are in `results/final/`. Use this Markdown report
or a new export for submission. The HTML in that directory preserves an earlier
report with outdated experiment-status wording.

### Primary references
1. [MedQuAD repository, dataset maintainers](https://github.com/abachaa/MedQuAD).
2. [Robertson and Zaragoza, The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019), 2009.
3. [Sentence Transformers: all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
4. [Cormack, Clarke and Buettcher, Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf), SIGIR 2009.
5. [Sentence Transformers: ms-marco-MiniLM-L-6-v2 model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2).
6. [Qwen2.5-Coder-3B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct).
7. [Ollama Generate API](https://docs.ollama.com/api/generate) and [structured outputs](https://docs.ollama.com/capabilities/structured-outputs).
