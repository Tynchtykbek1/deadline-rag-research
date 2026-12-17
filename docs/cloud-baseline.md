# Cloud reference row (Gemini), exploratory

Run 17 December 2026 from the student's laptop with `scripts/cloud_baseline.py --model gemini-3.5-flash-lite`
(`gemini-2.5-flash` answered HTTP 404: no longer available to new users). Same 20 dev queries, same
passage evidence (top 3 passages, ≈1,230 chars) and prompt as the local `fast` condition.
Summary: `results/fast_answers/cloud_summary.csv`. Raw answers stay on the laptop.

| | Local 3B fast (CPU) | Gemini 3.5 Flash-Lite (cloud) |
|---|---|---|
| Completed answers | 14 | 11 |
| Insufficient evidence | 3 | 6 |
| Failed | 3 cut by token limit | 3 (1 timeout at 60 s, 2 × HTTP 503 "high demand") |
| Within 10 s (answer or insufficient) | 1/20 | 17/20 |
| Median time | 22.0 s | 5.4 s |
| Token F1 (answered) | 0.38 | 0.52 |
| Relevant document cited | 7 of 14 | 8 of 11 |
| Claims lexically supported | 29/38 | 25/25 |

## Caveats

- Not comparable in time: cloud time includes network, server queues and rate limits (one request
  hit the 60 s timeout, two were refused for high demand).
- Different model size and hardware; the cloud model is not local and not reproducible later.
- External models were not approved by the supervisor; this row is exploratory only. The local result
  is the main result.
- Gemini answered "insufficient evidence" more often (6 vs 3), so it answered fewer questions.
