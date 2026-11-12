# Manual citation-support observation

Source run: `results/rag_structured_31345_21638/items/request.json` (preserved).
Actual return: 64015.1787 ms; first evidence: 49.3570 ms.
Schema validation succeeded; faithfulness remains `not_assessed`.

Claim 1 cites only S1, but its description of development and male predominance
is supported by S3, not S1. Record this as a **citation-support error**.
S1 supports rarity only. Claim 2 preserves "some cases". This observation is
not a claim that the remaining answer has been comprehensively verified.
No prompt changes or question-specific answer rules were introduced for this
observation, and the original result was not edited.

# Deadline smoke execution

The existing real worker calls the current structured `generate()` path:
request-local schema in `/api/generate` format, 384 output tokens, 2048 context,
and local schema/source validation. This validates structure, not faithfulness.
The planned workload remains sorted dev positions 0/200/400 at 1/3/5/10 seconds.

The supervisor reserves up to 50 ms for cleanup. Worker spawn/index setup is
outside the request budget; each result records the setup history separately.
Return time, overshoot, first-evidence time and output type remain recorded.
`outcome_kind` distinguishes timeout, connection failure, other error and skipped
cases; evidence output may survive a timeout without becoming a completed answer.

An existing pending marker pauses the batch before the next worker request.
Remaining rows are `skipped_pending_recovery` in comparison.csv, with no completed
item checkpoint, so they remain resumable. No automatic cancellation claim or
retry is made. Quit Ollama, run `scripts/recover_ollama.py`, restart Ollama, then
repeat the same deadline-smoke command with the same output path and `--resume`.
Resume checks config, input/code/model identity and checkpoint hashes; changed
configuration/code requires a fresh directory. Setup logs have unique names
across invocations. Prior result directories are untouched.
