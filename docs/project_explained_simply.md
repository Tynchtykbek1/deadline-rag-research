# Explaining the project in simple English

## What problem does it solve?

A RAG system searches a collection of documents and gives selected text to a
language model. The model uses the text to answer the question and cite its
sources. This project asks what a local computer can deliver in 1, 3, 5 or 10
seconds. The user might receive a complete answer, a set of sources, or a message
that the system found too little evidence.

## Follow a question through the pipeline

1. The retriever ranks documents from a shared collection of 3,000 MedQuAD
   entries. Each document has a topic and an answer text.
2. The system takes up to three of the top-ranked documents and trims the text
   to fit the context budget. Each source gets a short label such as S1.
3. Ollama runs a local model. The model can return short claims with labels or
   say that the evidence is insufficient.
4. Python checks the response format and whether the labels point to sources
   in the prompt. A person can then check whether each cited passage supports
   its claim.
5. The supervisor watches the clock and keeps the latest eligible snapshot.
   If time runs out during generation, the sources can still be returned.
   The experiment measures publication separately from the Python function's
   return time because saving and printing the response also take time.

## Why use five search methods?

| Method | What it does | Why test it? |
|---|---|---|
| BM25 | Ranks documents using matching words | Provides a fast baseline |
| Dense retrieval | Compares the question vector with document vectors | Can find related text when words differ |
| Hybrid RRF | Combines the two ranked lists by position | Gives both search methods a say |
| Hybrid + reranking | Scores each of the top 50 hybrid candidates together with the question | Can move useful documents higher, with extra computation |
| Hierarchical BM25 | Selects five topics, then searches documents within them | Tests whether reducing the search area helps. A missed topic can hide its best document |

## What did we observe?

- On 100 held-out queries, reranking put the labelled answer document first in
  84 cases. BM25 put it first in 40. The saved 95th-percentile retrieval time
  was about 8.54 seconds for reranking and 7.8 milliseconds for BM25.
- The hierarchy narrowed the search. Its held-out top result was correct by
  the benchmark label in 35 cases, and its p95 was about 17.8 milliseconds.
  Building the small index for every question takes time too.
- In the cold-model trial, evidence was published on time in eight of 12
  cases. In the warm experiment, all 24 timed publications were late. Neither
  timed experiment produced a completed model answer.
- In a separate three-question study with a 120-second budget, the model
  produced two structurally valid answers and abstained once. The same model
  judged its own answers, so the scores need independent review.
- An extractive prototype copied a relevant sentence for two definition
  questions and abstained on the third. It measures candidate readiness.
  A wider test would need other question types and independent annotation.

## What should I be able to explain to my professor?

**Why keep topics separate?** The development queries guide design choices.
The held-out queries come from different normalized topics. Both splits search
the same corpus because finding an existing answer document is the task.
Related topics and seven shared answer templates still limit independence.

**What is Recall@10?** Here each query has one labelled answer document.
Recall@10 is the fraction of questions for which that document is among the
first ten. nDCG@10 gives more credit when the labelled document appears earlier.

**Why does fast retrieval still lead to slow answers?** The local language
model must process the prompt and then generate text token by token. Reranking
can also take several seconds. Source selection, model completion, citation
support and publication are separate things to measure.

**What would make the next experiment stronger?** Fix the publication metric
before the run. Use more held-out questions and define what counts as a useful
answer. Have an independent reviewer check claims against their cited text.
Record prompt-cache reuse, token counts and the machine settings.
