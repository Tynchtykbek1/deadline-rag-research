# Local retrieval and deadline-aware evidence delivery
## UniME internship - EXPLORATORY FINAL
Supervisor: Francesco La Rosa. Final milestone, 7 November 2026.
No author name, student number or degree programme is asserted because none was
verified for this project. Held-out retrieval: **executed**.
Three-question answer/judge study: **recorded**.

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
The final held-out protocol freezes configurations, source/input/model hashes
before selecting 100 test IDs with Random(2026) from sorted IDs. The same 100 IDs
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
benchmark files and previous experiments were preserved byte-for-byte.

<!-- PAGE -->
### 3. Retrieval methods and evaluation
BM25 uses k1=1.5, b=0.75 and positive Robertson IDF [2]. Dense retrieval uses
normalized embeddings from all-MiniLM-L6-v2 and cosine/dot-product ranking [3].
Hybrid retrieval combines the top 50 lexical and dense results using Reciprocal
Rank Fusion with constant 60 [4]. Hybrid+reranker scores the top 50 fused candidates
with ms-marco-MiniLM-L6-v2 [5]. Ties use ascending document IDs. The two-level
hierarchy first ranks corpus-derived topic representations, selects five topics,
then applies BM25 only to documents in those topics. It never uses the query's
known topic or reference answer for routing.

Precision, Recall and NDCG are macro-averaged at K=1,5,10: nine metrics per method.
Precision divides by K even when fewer documents are returned; Recall uses all
labelled positives. Full tables are in `retrieval_dev602.csv`, `hierarchy_dev30.csv`
and `retrieval_test100.csv`. Missing held-out cells remain explicitly pending.
Online latency includes query encoding, search, sorting, fusion and reranking as
applicable, with device synchronization. Model/index loading, cache validation,
warmup and result I/O are measured separately. Expensive test inference checkpoints
each query/method; valid corpus embeddings and pinned model snapshots are reused.

| Method, 602 dev queries | P@1 | R@5 | NDCG@10 | Mean / p50 / p95 ms |
|---|---:|---:|---:|---:|
| bm25 | 0.339 | 0.968 | 0.694 | 8.7 / 7.7 / 15.5 |
| dense | 0.606 | 0.937 | 0.802 | 42.4 / 40.5 / 57.7 |
| hybrid | 0.502 | 0.972 | 0.777 | 59.4 / 58.0 / 79.1 |
| reranked | 0.822 | 0.985 | 0.923 | 15707.8 / 5241.5 / 7853.7 |

The reranker gives the strongest reported dev ranking metrics, at much higher CPU
cost. Its mean retains an unexplained **6,261,173.874 ms (about 104-minute)** outlier
for q_0000691-3; the cause is unconfirmed. No sample was deleted or replaced. This
mean is not a clean steady-state performance estimate. A 100-query runtime
projection is approximately 26.4 minutes using retained means, versus roughly
9 minutes using medians, before setup. The conservative projection exceeds the
20-minute execution threshold, so held-out inference is prepared for ordinary CMD
with resume rather than run inside this session. Host stalls can take longer.

On the separate 30-query dev subset, flat BM25 achieved P@1=0.5333,
R@5=0.9333 and NDCG@10=0.7631. Hierarchical BM25 achieved 0.3333, 0.7667 and
0.6502 respectively. Mean eligible documents fell from 3,000 to 14.57, with mean
latency 8.960 versus 6.152 ms. This hierarchy reduced search work but **did not
improve retrieval quality**. The 30-query subset must not be pooled with 602-query
metrics as if they were the same experiment.

Neural truncation is material: 825/3,000 dense documents (27.5%) exceeded the
256-token limit. For the historical reranker, 1,360/30,100 evaluated pairs (4.5183%)
exceeded 512 tokens. The original corpus is unchanged; truncation affects model
views. The hardware is a Windows host with about 12.7 GB RAM and an NVIDIA MX230
with 2 GB VRAM; the recorded retrieval experiments used CPU and two neural threads.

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

One structured diagnostic completed in 64,015.2 ms with first evidence at 49.357 ms
(`results/rag_structured_31345_21638`). It preserved "some cases" in the FGD1 claim.
However, claim 1 cited S1 alone while its developmental description and male
predominance required S3. This is a documented **citation-support error**, despite
status=completed and valid=true. Earlier free-text failures and rejected answers
remain preserved. This single, repeatedly inspected development question is not
an unbiased quality estimate, and no additional question-specific tuning was done.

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
`results/final/answer_review.md`. Current study status: **recorded**.

<!-- PAGE -->
### 5. Deadline results and lifecycle
The completed experiment is `results/isolated_cold_1788_30484`: three fixed dev
queries, each at 1/3/5/10 seconds. Each trial starts an owned local Ollama server
on a separate port in a Windows Job Object. Readiness and retrieval-index setup
occur before the request budget; no model is preloaded. Model loading is therefore
inside the request budget. "Cold-model" means no resident model in the new server,
not flushed filesystem caches or an otherwise idle machine.

All **12/12** trials returned evidence; **0/12** returned a completed generated
answer. Publication, including serialization/flush overhead, met the exact budget
in **8/12** cases. Maximum publication overshoot was
**67.4894 ms**. Internal worker return met all 12 budgets;
it is a separate timing boundary and must not replace publication in deadline
satisfaction. First evidence ranged from **30.09 to
61.64 ms**. HTTP transmission is recorded as unknown
for all cases; entering the generation stage does not prove server inference began.

| Timing component | Minimum ms | Maximum ms |
|---|---:|---:|
| Server readiness, excluded | 4913.1 | 13621.6 |
| Index setup, excluded | 722.8 | 1511.6 |
| Response publication | 989.7 | 10067.5 |
| Owned-server cleanup, after publication | 14.0 | 31.3 |
| Total case duration | 8695.5 | 23856.2 |

Deadline evidence was checked against dev qrels: **12/12**
final evidence sets and **8/12** saved first
snapshots contain a labelled positive. `deadlines.csv` records per-case evidence
precision/recall and first-snapshot relevance. First-labelled-relevant snapshot
time is reported only when that saved snapshot has a qrel match; otherwise it is
unavailable. This is an offline label-based check, not proof of usefulness or
clinical correctness. Incomplete qrels limit conclusions about unlabelled evidence.

Response publication and server cleanup are distinct events. Client socket closure
or worker termination alone is not confirmation that a shared server cancelled.
The isolated runner verifies zero active processes in its owned Job before clearing
quarantine and proceeding. Cleanup/resource occupation can continue after response
publication; total CLI duration is not bounded by the response deadline. The earlier
shared-server experiment in `deadline_structured_2347_16316` remains **1/12**, paused
after an unconfirmed request. It is not merged with the isolated protocol.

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

Held-out test100 and the three-question study remain pending until their ordinary
terminal outputs exist. This draft intentionally leaves missing metrics blank and
does not extrapolate dev quality to unseen queries. The frozen protocol, explicit
call limits and resumable checkpoints allow completion without retuning. Refresh
consolidated tables after execution with `python scripts/final_eval.py refresh`.
The report's status and tables are regenerated from artifacts, not manually filled.

Future thesis work can investigate passage-level hierarchies, evidence/claim
entailment checks, independent blinded human review, a suitable independent judge,
larger held-out evaluation, latency distributions under controlled resource load,
and a documented server cancellation protocol. WikiLLM integration and medical
images remain **future thesis work**, not implemented internship results. They
would require separate data provenance, task definitions and safety evaluation.

### Reproducibility and evidence
Primary evidence: `results/dev_restored`, `results/milestone2_verified/retrieval30`,
`results/rag_structured_31345_21638`, and `results/isolated_cold_1788_30484`.
Consolidation and source hashes: `results/final/provenance.json`. Frozen settings
and exact samples: `freeze.json`, `test_selected_ids.json`, `dev_selected_ids.json`.
Relevant code: `compare_retrieval.py` (cached neural pipelines), `local_rag.py`
(structured generation), `isolated_deadlines.py` (owned trials), `final_eval.py`
(held-out/study protocol), and `final_report.py` (artifact-only consolidation).

### Primary references
1. [MedQuAD repository, dataset maintainers](https://github.com/abachaa/MedQuAD).
2. [Robertson and Zaragoza, The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019), 2009.
3. [Sentence Transformers: all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
4. [Cormack, Clarke and Buettcher, Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf), SIGIR 2009.
5. [Sentence Transformers: ms-marco-MiniLM-L6-v2 model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2).
6. [Qwen2.5-Coder-3B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct).
7. [Ollama Generate API](https://docs.ollama.com/api/generate) and [structured outputs](https://docs.ollama.com/capabilities/structured-outputs).
