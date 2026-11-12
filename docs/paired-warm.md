# Paired warm experiment

The tracked local run completed 26 trials. Both baseline trials returned structurally accepted answers. All 24 timed trials published sources after the deadline. See the [audit](repository_audit.md) for the artifact check.

Run from the repository root in ordinary PowerShell with Ollama running and the
installed `qwen2.5-coder:3b` available:

```powershell
.\.venv\Scripts\python.exe scripts\paired_warm.py --output results\paired_warm_local
```

Choose a new output directory for each invocation. No downloads, retries, judging,
or modifications to the frozen final experiment are performed.

The plan is two baseline trials (A then B on q_0000001-1), followed by 24 trials
in query/deadline/mode order. Dev IDs are q_0000001-1, q_0000412-1,
q_0000756-1; deadlines are 1, 3, 5, 10 seconds. Baselines have no experimental
deadline, with a 600-second operational safety cap, explicitly recorded.

Both modes reuse BM25 plus dense top-50 RRF retrieval from compare_retrieval.py;
B adds the pinned cross-encoder over the same candidate pipeline. Every trial
computes retrieval afresh. Both use local_rag.generate, its prompt and JSON schema,
three maximum evidence items, 3000 context characters (1400 per item), and the
existing generation options: temperature 0, seed 42, num_predict 384, num_ctx 2048,
two CPU threads, num_gpu 0. Reference answers are loaded only by the supervisor
for saved manual-review records; workers receive corpus and query text only.

DeadlineService performs supervision, snapshot selection and bounded worker
termination. Neural indexes and both neural models are prepared and exercised
before each request, rebuilding outside timing after worker termination. A
successful one-token Ollama warmup immediately precedes each timed request.

Deadline measurement starts before DeadlineService.request and ends after atomic
JSON publication, fsync and flushed stdout. The existing service reserves up to
50 ms for publication/worker termination. Actual publication overshoots are
reported independently of output type and generation/worker errors. A deadline
timeout selecting sources is not itself counted as a backend error. B can fall
back to completed hybrid sources while reranking is unfinished.

An independent broker keeps the original Ollama stream alive after publication
timeout. It drains the response until done=true, without sending another model
request. The next trial waits for this terminal acknowledgement; a failed stream
with an unresolved repository quarantine stops the entire batch. This preserves
model residency but consumes compute after publication; server_completion and
ollama_settled_ms expose that cost. Late responses never replace the published
result. This tests deadline publication with background draining, not server-side
cancellation. No shared server is killed or restarted.

TTFT is the first nonempty response string in the Ollama stream, including JSON
syntax; its latency is measured from question start. It is not the first rendered
claim word. Baseline stage timings and answer-ready latency are saved separately.
If a timed-out worker dies during reranking, the unfinished rerank duration is
unknown rather than estimated.

Artifacts: details.json includes questions, reference answers, published results,
prompts, evidence text and IDs, stage timings, stream completion and an empty
manual_correctness field. trial-*.published.json preserves publication content;
summary.csv groups output types, errors, lateness and mean publication latency.
status.json distinguishes setup blocking, interrupted execution and completion.

The 2026-11-09 sandbox invocation stopped at the initial Ollama inventory request
with WinError 10013. It completed zero trials. Its empty summary is not experimental
evidence. Model/index preparation was not attempted after that prerequisite failed.
