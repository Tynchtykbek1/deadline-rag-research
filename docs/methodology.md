# Milestone 2 methodology

This describes the historical milestone 2 protocol. Later test100, study3 and warm deadline experiments are described in the [internship report](internship_report.md).

This is an experimental local RAG prototype for the UniME internship supervised
by Francesco La Rosa. Current bounded results: `results/milestone2_verified/`.
Generation remains blocked by local socket permissions; no successful real model
answers are claimed. Milestone 1's 602-query evaluation was not repeated.

## Corpus and separation from evaluation

The frozen shared corpus and original document IDs are unchanged. Runtime modules
`local_rag.py` and `deadline_rag.py` accept corpus documents and query text only;
they never load qrels, query-topic metadata or gold-answer mappings. Corpus answer
text is evidence when retrieved, not a reference-answer lookup. The 30-query
comparison calls the existing evaluator separately after retrieval. No test
queries or rankings are evaluated. Input hashes are checked against the manifest.

## A genuine two-level hierarchy

The prototype is **topic -> document**, not a three-level passage hierarchy.
Documents are grouped using the corpus's own topic field. A topic representation
concatenates all original topic-plus-answer texts in that group, ordered by
original document ID. It does not use any evaluation question or qrel.

Stage 1 runs the existing BM25 implementation over 1060 topic representations,
using the actual query text. The top five positive-score topics are selected by
default. Stage 2 builds a BM25 index containing **only documents in those topics**
and retrieves up to 50 positive-score documents. Scores use scoped document
frequencies and average length; they are not the same calibration as flat BM25.
Ties use ascending IDs. Topic count, candidate budget and evidence count are CLI
settings. Selected topic IDs/names/scores, topic time, eligible and returned
candidate counts, final document IDs/scores and total retrieval time are saved.

Flat comparison uses the unchanged BM25 over all 3000 documents. The deterministic
subset sorts dev queries by ID, samples 30 with `Random(42)`, then sorts the sample
by ID. Shared evaluation computes macro P/R/NDCG at 1, 5 and 10. Qrels may contain
multiple positive documents; precision still divides by K for short lists.

The hierarchy reduced the average eligible pool to 14.57 documents but performed
worse on this subset: P@1 0.3333 versus 0.5333, NDCG@10 0.6502 versus 0.7631.
This is not evidence that hierarchical retrieval improves quality. Topic
representations, routing and restricted IDF are preliminary choices. Neural
retrievers/embedding caches remain available from milestone 1 but are not loaded
by this small lexical prototype, which avoids additional model memory pressure.

## Local generation and citations

Only loopback HTTP is accepted. A model must have verified-size local weight
layers in an Ollama disk manifest; cloud-only aliases are rejected. The selected
already-installed tag is `qwen2.5-coder:3b`, with 1,929,903,072 bytes of weight
data. The manifest SHA is recorded, distinctly from server-returned model identity.
This coding-specialized instruction model was chosen only for a protocol smoke;
its suitability for medical questions is unvalidated. No model was downloaded.

Generation requests CPU execution (`num_gpu=0`), two threads, temperature 0,
seed 42, context 2048 and at most 128 output tokens. Top-three evidence views use
at most 1400 characters each and 3000 text characters overall. These are prompt
views, not changes to corpus documents or passage hierarchy/chunking. Character
budgets do not guarantee a tokenizer-level fit; server token counts are recorded
when available. Prompt, evidence IDs/views, omitted characters, model identity,
settings, errors and measured times are saved.

The prompt asks for evidence-only answers and exact `[document_id]` citations,
or `INSUFFICIENT_EVIDENCE`. Every recognized bracket citation must be in the
supplied context, and a substantive answer must have at least one citation.
Only a terminal `done=true, done_reason=stop` response can become an answer.
Token-limit endings, interrupted streams and invalid citations keep evidence
as the output; diagnostic rejected/partial text is never labelled a completed
answer. Empty evidence returns a clear fixed insufficient-evidence response
without contacting Ollama. Citation validation is **structural**, not a check of
factual correctness, entailment, citation coverage of every claim or medical safety.
Prompt instructions also cannot guarantee the absence of model hallucination.

## Deadline semantics and cancellation

One persistent, owned worker builds its indexes and signals readiness **before**
request timing. This is explicitly a **warm indexed-service experiment**, not a
cold-start 1-second service guarantee. Spawn/index setup is measured separately;
Ollama is not preloaded by the code. `/api/ps` residency is recorded when available;
any model loading during generation is inside the request budget.

The documented deadline pipeline is flat BM25 -> hierarchical BM25 -> Ollama.
Ordinary RAG uses flat BM25 -> Ollama with a 30-second safety cap. The deadline
CLI accepts 1, 3, 5 or 10 seconds. One high-resolution **monotonic**
`time.perf_counter` timestamp defines the absolute end. On this Python 3.10 Windows
installation it uses QueryPerformanceCounter with reported 1e-7 s resolution.
An initial coarser `monotonic` experiment was retained, not mixed with final data.

Each fully completed stage publishes a separate immutable JSON snapshot by atomic
rename. The supervisor checks document IDs, duplicate IDs, finite scores, evidence
membership, citation structure and completion timestamp before promoting it.
The first evidence snapshot is published separately under `early/` (or
`early_evidence.json` in single-request CLI commands). The latest valid completed
snapshot is retained; a later hierarchy snapshot is a refinement attempt, not a
guarantee of better semantic quality. Partial generation is never promoted.

HTTP has explicit 2-second connect and 15-second read timeouts, each limited by
remaining request time. Streaming reads recheck the same absolute end. A 50 ms
cleanup reserve (at most one quarter for tiny test budgets) is inside the budget.
The parent supervises independently and **terminates** a blocked worker, joining
for at most 25 ms, then killing/joining for at most another 25 ms. It never uses
an executor whose shutdown waits for a blocking callable. A worker that cannot be
reaped prevents further jobs. At most one owned worker exists per service.

Commands are unique files per job, avoiding replacement/read sharing races on
Windows. Snapshots and command files are inside an owned ignored workspace cache.
The worker is reaped before reinitializing another after timeout; no old process
can publish into a later job. Setup/reinitialization remains outside the next
explicit warm-service request budget and is separately recorded.

Closing a request connection is not proof that a shared Ollama server stopped its
work. An exclusive persistent marker per local server/port is created before any
generation transmission. It is cleared only after a terminal response or a known
failure before transmission. If a process is killed or a stream times out without
acknowledgment, the marker remains: **all later generation attempts on that local
server, including other tags/host aliases, are quarantined**. Retrieval still
works. This also survives CLI restarts. Do not clear it until the indicated model
or server has actually stopped. This conservative policy avoids accumulating
unconfirmed server-side jobs; real Ollama cancellation behavior remains unverified
here because the socket cannot be reached.

Actual return latency includes request publication, retrieval, prompt preparation,
generation where attempted, snapshot validation/IPC publication and required
worker termination. It excludes service setup, batch preflight and writing the
final checkpoint after returning from the request. Overshoot is
`max(0, actual_return - requested_deadline)`. Time to first evidence is when the
supervisor observes the first structurally valid completed evidence snapshot;
it is **not** time to first useful result. General-purpose OS scheduling,
filesystem stalls and process termination can overshoot: this is best effort,
not hard real-time execution.

## Verification and bounded experiments

Eighteen new tests use deterministic fake workers or fake HTTP responses for
exhaustion, delayed work, bounded shutdown, no abandoned next-job process,
successful/invalid/late snapshots, empty evidence, Ollama errors, citations,
partial output, server quarantine and checkpoint validation. They do not represent
successful real model inference. Thirteen existing retrieval tests also pass.

Ordinary smoke fixes dev IDs `q_0000001-1`, `q_0000412-1`, `q_0000756-1` (sorted
positions 0/200/400). Deadline smoke uses exactly those three queries x four
deadlines, one pipeline. All final attempts retrieved evidence and then recorded
`PermissionError: [WinError 10013]` contacting `127.0.0.1:11434`. Three evidence
documents were retained per request; zero complete real model answers exist.
The deadline run therefore verifies real retrieval plus the fast **failure path**,
not successful deadline-constrained LLM generation. No overshoot in those fast
failures does not establish a timing guarantee for a working model.

One ordinary call taking over 15 seconds (or hitting its cap) stops further
unrestricted calls; skipped items are explicitly labelled not run. No large grid
or repeated 602-query evaluation is launched. Intermediate diagnostic runs are
preserved, including the Windows sharing failure; `milestone2_verified` is the
authoritative final bounded run. An additional cheap retrieval run was warranted
by the switch to high-resolution timing and IPC corrections; no expensive neural
retrieval or successful generation was repeated.

Each multi-query runner writes an atomic checkpoint after each job. Resume
requires identical config, input hashes, runtime source hashes, Python version,
clock and local model manifest identity, and validates each record's content hash.
A partial generation resume also checks server model identity when reachable.
Completed error records are preserved on resume; after fixing Ollama, choose a
**new output directory** to retry rather than overwriting them. Resume checks
confirmed checkpoint bytes unchanged, without further generation attempts.

## Limitations and next action

Hardware: 12.7 GB total RAM, roughly 0.75 GB free at initial inspection, MX230 2 GB
VRAM. Retrieval is serial CPU. Ollama client 0.40.14 is installed, but server
availability, server version, residency and actual inference device are unknown
because the sandbox denies local sockets. Run the documented commands in ordinary
PowerShell outside Codex. If `ollama list` cannot connect there, start
`ollama serve` in another terminal. Free memory first. If the installed 3B model
is unsuitable for the available headroom, one proposed alternative is the general
instruction tag **qwen2.5:0.5b, 398 MB Q4_K_M**; it was not downloaded or substituted.

Incomplete qrels, seven shared answer templates, topic-title matching, aliases,
prompt/document truncation, small nonrepresentative smoke queries and unknown
generation quality remain limitations. Not all leakage is eliminated. Retrieval
metrics are not medical correctness. No final report/full evaluation is started.

The previous 6261173.8736 ms timing outlier at `q_0000691-3` remains untouched in
`results/dev_restored`; its cause is unknown. It is not removed, reinterpreted as
a specific OS failure, or pooled with milestone 2 timings.

## Official sources checked before integration

- [Generate API](https://docs.ollama.com/api/generate): streamed completion,
  terminal fields, settings and timings.
- [Local models](https://docs.ollama.com/api/tags),
  [running models](https://docs.ollama.com/api/ps),
  [FAQ](https://docs.ollama.com/faq): model identity, residency and keep-alive.
- [Ollama server implementation](https://github.com/ollama/ollama/blob/main/server/routes.go):
  request-context cancellation exists in current source, but is not treated as
  verified cancellation of this installed server.
- [Proposed optional small model](https://ollama.com/library/qwen2.5:0.5b):
  published 398 MB size, distinct from total runtime memory.
