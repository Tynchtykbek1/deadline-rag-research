# Isolated cold-model deadline trials

Run `scripts/isolated_deadlines.py --output <fresh-directory>` in ordinary
Windows CMD. It runs only sorted dev positions 0, 200, 400 at 1/3/5/10 seconds.
The old `deadline_structured_2347_16316` experiment remains separate and incomplete.

Installed CLI verification: Ollama client 0.40.14, `ollama serve --help` lists
OLLAMA_HOST, OLLAMA_MODELS, OLLAMA_NO_CLOUD and OLLAMA_NOPRUNE. The runner uses
`serve` with these variables scoped to the child environment; the installed
model directory is reused, with no pull/download call and no blob pruning.
References: https://docs.ollama.com/faq and https://docs.ollama.com/api/tags.

Each trial reserves a free IPv4 loopback port (never 11434), creates the server
suspended, assigns it to a non-breakaway Windows Job with kill-on-close, then
resumes it. Listener PID/address are verified before any HTTP request. Descendant
runners inherit Job membership. Only that Job is terminated. No shared-server
generation, configuration changes, process-name kills, or user-server restarts
are performed. Concurrent shared-server work may still contend for machine RAM/
CPU/GPU, so isolation is process/model-residency isolation, not dedicated hardware.

Readiness is bounded to 30 seconds plus bounded ownership inspection overhead.
Only tags and loaded-model inventory are read; a nonempty inventory aborts.
There is no model preload. Retrieval worker preparation remains outside the
budget. The unchanged progressive retrieval/generation worker starts a real
structured generation when evidence and remaining work budget permit it.
Model loading remains inside the request budget. OS disk caches are not flushed:
"cold-model" means no resident model in a new server, not cold filesystem caches.

The response/evidence is atomically written and flushed, then printed and flushed
before server cleanup. `response_publication_ms` includes publication overhead;
`publication_overshoot_ms` reports any excess. No hard real-time guarantee is
made. Early evidence is saved separately. The original worker's return latency,
overshoot, first-evidence latency, attempted-generation flag and diagnostics are
retained. A separate transmission field distinguishes observed HTTP progress
from unknown transmission when the worker was terminated before diagnostics.

Cleanup terminates the owned Job and polls its active-process count for at most
10 seconds. Only a verified zero count allows the dedicated pending marker to
be archived and cleared, checkpoint completion, and the next trial. Job CPU
accounting (Windows 100-nanosecond units), process counts and cleanup duration
are recorded. Server/runner resources can remain in use after response publication
until this cleanup completes. `total_case_ms` includes startup, readiness, index
setup, response and cleanup; it is not constrained to the response deadline.

Ctrl+C triggers bounded cleanup; a second Ctrl+C is ignored during that cleanup.
If verification fails, the batch stops and retains `active-case.json` and pending
diagnostics. Kill-on-close is a fallback, never counted as verified exit. An
unclean crash also retains the guard; resume refuses it instead of guessing.

After a clean interruption, use the same output directory with `--resume`.
Completed cases are not repeated. Resume validates configuration, source hashes,
runner/ownership implementation hashes, installed executable hash, local model
identity, input hashes and checkpoint integrity. A sibling exclusive runner lock
prevents simultaneous invocation; stale locks/guards require investigation.
Interrupted trials without a published response remain incomplete and may be
rerun in a fresh dedicated server only after verified cleanup.

Upload `summary.csv`, `summary.json` and optionally `run.log`. Summary reports
N/12 and marks completion only at 12. Detailed response, startup, ownership,
failure and cleanup files are retained in uniquely named attempt directories.
The command prints the full selected response before cleanup, so run.log includes
evidence/prompt diagnostics; summary.csv is the compact report.

Validation inside Codex used fake HTTP plus a harmless native Windows test with
a Python parent/child tree to verify actual Job inheritance and zero-process
shutdown. No real Ollama trial was executed inside the sandbox.
