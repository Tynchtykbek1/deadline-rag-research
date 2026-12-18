# Passage level (topic → document → passage)

Added 17 December 2026. Code: `scripts/passage_retrieval.py`, experiment: `scripts/run_passages.py`,
tests: `scripts/test_passages.py`, results: `results/passage_level/`. Frozen `results/final/` is unchanged.

## What it does

1. Every benchmark document is split into passages of whole sentences, about N words each.
   The topic title is added to each passage for indexing. Long bullet lists without a full stop are
   cut into N-word windows.
2. `passage_flat`: BM25 over all passages. `passage_hierarchical`: BM25 picks 5 topics first, then
   BM25 ranks only the passages of those topics.
3. A document gets the score of its best passage (MaxP). Metrics stay at document level, so they
   are comparable with the frozen test100 table.
4. The top 3 passages can be used as prompt evidence (`make_passage_context`) instead of cut
   document prefixes.

## Protocol

Passage size was chosen on dev (602 queries) from 40, 60 and 100 words by the best nDCG@10 of
`passage_hierarchical`. The winner was 100 words. Test100 was then run once with this size.
Only BM25 is used, so the run needs no models. Reproduce with `python scripts/run_passages.py`
(about 1 minute on a laptop CPU).

## Results on test100 (same 100 frozen queries)

| Method | R@1 | R@5 | nDCG@10 | Mean context, top 3 (chars) |
|---|---|---|---|---|
| bm25 documents (frozen) | 0.40 | 0.98 | 0.723 | about 2,300 (documents cut at 1,400) |
| hierarchical documents (frozen) | 0.35 | 0.86 | 0.658 | about 2,400 |
| passage_flat, 100 words | 0.38 | 0.97 | 0.714 | 1,286 |
| passage_hierarchical, 100 words | 0.31 | 0.80 | 0.627 | 1,387 |

## Interpretation

- Passages did **not** improve document retrieval. Flat passages are about equal to BM25 on whole
  documents; hierarchical passages are slightly worse than hierarchical documents.
- Reason: in MedQuAD every query has exactly one relevant answer document, and documents of the
  same topic share words. Cutting them into passages makes them even harder to tell apart.
- Benefit: the evidence given to the language model is about 45% shorter (1,286 vs 2,292 characters
  on test100). Shorter prompts are needed for the 10-second answer target.
- Limitation: there are no passage-level relevance labels, so we cannot say whether the chosen
  passage contains the exact answer. Only document-level relevance is measured.
