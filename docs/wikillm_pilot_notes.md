# WikiLLM pilot: notes (exploratory, December 2026)

## Status
This is an exploratory pilot, not a thesis result. In the email of 31 Oct 2026 the
supervisor placed the WikiLLM comparison in Stage 2 (the thesis). He described it as a
"WikiLLM-inspired system based on structured knowledge navigation", and the exact
scientific reference will be chosen together with him. This pilot follows Andrej
Karpathy's "LLM Wiki" idea (GitHub gist, 4 April 2026).

## What was built (`scripts/wikillm_pilot.py`)
1. **Ingest:** the local model writes one wiki page per topic. Each section cites one
   source document. The run also writes `index.md` and `log.md`.
2. **Lint:** plain code checks for invalid citations, empty sections and uncited documents.
3. **Query:** the model reads `index.md`, picks one page, and ranks its sections. The cited
   documents of those sections are the ranked result.
4. **Scoring:** Recall@1/@5 against the dev qrels. BM25 is scored on the same questions,
   over the full corpus and over the pilot documents only.

Setup: 10 dev topics, 31 documents, 31 queries. Model `qwen2.5-coder:3b` via Ollama, CPU
only, `num_predict` 768, `num_ctx` 4096, sources cut to 1,500 characters. The test split was
not used.

## Runs (on the student's Windows PC, 18 Dec 2026)
| Run | Limit per call | Pages built | Queries answered | Outcome |
|---|---|---|---|---|
| 1 | 180 s | 6/10 | 0/31 | invalid: a timeout on page 7 triggered the project's Ollama quarantine, so every later call was blocked |
| 2 | 400 s | 9/10 | 18/31 | partial: query 18 timed out (682 s) and the quarantine blocked the last 13 queries |

The acatalasemia page failed in run 2 with "Incomplete generation". The most likely cause
is the 768-token output limit, but `done_reason` was not logged, so this is a hypothesis.

Ingest time was about 128 s per page on average (66–187 s).

## Results of run 2 on the 18 answered queries
| Method | Recall@1 | Recall@5 | Time per query |
|---|---|---|---|
| WikiLLM pilot | 0.72 | 0.72 | about 84 s median |
| BM25, full corpus (3,000 docs) | 0.28 | 1.00 | milliseconds |
| BM25, pilot docs only | 0.28 | 0.94 | milliseconds |

The model chose the right page for 14 of the 18 queries. The wiki returns the documents of
only one page, so R@1 = R@5. When the page is wrong or missing, the result is 0. For the
4 acatalasemia questions there was no page, and the model picked "aceruloplasminemia".
Eighteen queries are far too few for firm conclusions, so these numbers are only a signal.

Run 2 `report.json` over all 31 queries, with failures counted as 0: wiki R@1 = R@5 = 0.42,
query errors 13.

## Faithfulness finding
The run 2 pages were checked by hand against `data/benchmark/corpus.jsonl`. About 10
sections state facts that the cited document does not contain. Examples:
- 1p36 deletion syndrome: "autosomal recessive". The cited document is only a list of resources.
- 3-M syndrome: "intellectual disability, muscle weakness". This is not in any source.
- Several pages give a frequency of "1 in 100,000" that has no source.
- Aarskog-Scott: "affects males and females". The source says "mainly affects males".

Lint reported 0 invalid citations for all of them. A valid citation id does not mean
the text is supported.

## Limitations of this implementation (fixable)
- One timeout quarantines all later calls, and the run cannot resume.
- The output limit (768 tokens) is probably too small, and `done_reason` is not logged.
- Only one page is returned per query, and there is no multi-step navigation.
- The model is a small 3B model on CPU.

## Limitations of the method for this project
- An LLM call during retrieval (about 84 s per query here) cannot meet the 1–10 s deadlines.
- MedQuAD questions need one document, not multi-hop reasoning, so the wiki's main strength
  is not used.
- Rewriting the sources into pages introduces unsupported facts.

## Possible next steps (after the supervisor chooses the reference)
- Navigation without rewriting: the model only chooses the path topic → document → passage
  in the original data (compare ReAct, MemWalker, RAPTOR).
- A hybrid: the wiki or an index only selects the topic, and the answer comes from the
  original documents via BM25.
- Fix the pilot code: resume after failure, stop cleanly on quarantine, raise the output
  limit, log `done_reason`.

Raw outputs of run 2 are in `results/wikillm_pilot_run2/`.
