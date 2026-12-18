# Fast answers and answer quality (10-second target)

Run 17 December 2026 on the student's laptop (Intel i5-8265U, 4 cores / 8 threads, AC power,
Ollama 0.40.14, CPU only). Script: `scripts/fast_answers.py` at commit 34fdb19. 20 dev queries
(`random.Random(2026)`), test set not used. Warm model; answers run to completion.

Files here: `results/fast_answers/summary_all_runs.csv`, `results/fast_answers/per_query_fast.csv`
(copied from the run report). Full `answers.jsonl` and `manual_labels.csv` are on the laptop in
`.cache/fast-run/results/fast_answers/<model>/`.

## Conditions

| | baseline | fast |
|---|---|---|
| Evidence | top 3 documents, cut, ≤3,000 chars (≈2,200) | top 3 passages of 100 words (≈1,230 chars) |
| Max output tokens | 384 | 160 |
| CPU threads | 2 | 4 |

## Results (blocked runs)

| Model / condition | Answers | Within 10 s | Mean time | Token F1 | Relevant doc cited | Claims lexically supported |
|---|---|---|---|---|---|---|
| qwen2.5-coder:3b baseline | 16 (+4 insufficient) | 0/20 | 29.2 s | 0.348 | 12 | 36/39 |
| qwen2.5-coder:3b fast | 14 (+3 insufficient, 3 cut) | 1/20 | 21.7 s | 0.384 | 7 | 29/38 |
| qwen2.5:1.5b fast | 11 (+1 insufficient, 8 cut) | 2/20 | 15.0 s | 0.354 | 2 | 9/18 |

## Findings

- **The 10-second target is not reached on this CPU.** Fast settings cut mean time by about a quarter
  (29 → 22 s); the smaller 1.5B model reaches 15 s but loses quality.
- Why: the 3B model generates about 8 tokens/s, and reading the prompt alone (≈430 tokens) takes
  6–13 s. Prompt reading already uses most of the 10 s.
- Quality trade-off: F1/ROUGE-L stay similar, but with passages the relevant document is cited less
  often (7 vs 12) and is in the evidence less often (13 vs 16 queries). The 160-token limit cut 3
  answers (3B) and 8 answers (1.5B).
- A first run alternated conditions; different `num_thread` values made Ollama reload the model, so
  its times were inflated (baseline 61 s). It is kept only as a design lesson; the script now runs
  conditions in blocks.

## Limitations

- 20 queries, one laptop, one run each. Generation speed of the 1.5B model varied (7.7–16.6 tokens/s),
  probably thermal throttling.
- Token F1, ROUGE-L and lexical citation support are automatic proxies, not a medical judgement.
  Manual labels (`manual_labels.csv`, correctness and faithfulness 0–2) are still to be filled in.
- Qwen3:4b (suggested by the professor) was not installed and was not tested.

## What could reach 10 s (future work, not tested)

GPU or a faster CPU; a much shorter prompt (one passage); streaming the first sentence as soon as it
is ready; or showing evidence first and the answer later (the existing deadline design).
