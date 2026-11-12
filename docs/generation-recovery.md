# Generation quarantine recovery (2026-11-06)

The marker `7714c9dbd051281fd7dee2d6c1e658c00e7cd145ceca6a245668a195fee6c267.json`
was created at 21:17:39 UTC, with this exact content:

```json
{"model": "qwen2.5-coder:3b", "pid": 11992, "reason": "Generation in flight; remove only after confirming Ollama stopped."}
```

`results/m2_repro_rag/items/q_0000001-1-30.json` records
`TimeoutError: timed out`, generation 15009.5972 ms, finishing at approximately
21:17:54 UTC. The later three `results/m2_rag_local_01/items` requests all failed
at the existing quarantine. These checkpoints were not changed.

PID 11992 was absent during inspection. This establishes that the client exited,
not that Ollama stopped the server-side request. The legacy marker does not
record whether the timeout occurred during connect or after transmission. It
cannot safely be classified as a connection-only failure. The current code
already clears a marker on an ordinary connect exception (`settled` remains
true until transmission); this behavior is now tested across repeated attempts,
with diagnostics preserved before clearing. Partial sends and missing terminal
acknowledgements retain quarantine.

Inside Codex, a fresh Python GET `/api/tags` failed at `socket.connect` with
`PermissionError: [WinError 10013]`. CIM TCP inspection was also unavailable.
No real generation was attempted and no process was stopped. The original
marker remains in place. The recovery utility also fails closed under this
access restriction.

## Outside Codex, ordinary Windows CMD

Quit the local Ollama server (for the desktop app, use Quit from its tray menu;
for a dedicated `ollama serve` terminal, use Ctrl+C). Finish any other wanted
Ollama work first. Do not kill unrelated processes. Then run:

```bat
cd /d D:\Portfolio\deadline-rag-research
.venv\Scripts\python.exe scripts\recover_ollama.py
```

Recovery requires recorded client/server/runner PIDs to have exited. On Windows,
it checks full native `netstat -ano -p tcp` and `tasklist /FO CSV /NH` inventories
twice: there must be no TCP activity on the port and no Ollama or llama server/
runner process. A socket timeout or access denial is explicitly inconclusive;
Windows recovery can proceed only with these independent shutdown checks.
Missing, malformed, failed or contradictory OS inventories retain quarantine,
as does a successful socket connection to either loopback address. Absence of
the client PID alone is never evidence of server request cancellation. Recorded
endpoint identities must match the local endpoint being recovered.
The exact marker and supporting PID/socket/OS observations are archived under
`.cache/ollama-pending/diagnostics/` before clearing. This command does not
generate text, stop processes, or infer cancellation from `/api/ps` or tags.

Restart Ollama (or run `ollama serve` in a separate terminal), then use a fresh
output folder. `%RANDOM%` below is expanded by CMD; do not use `--resume` for the
old failed checkpoints:

```bat
curl --fail http://127.0.0.1:11434/api/tags
.venv\Scripts\python.exe scripts\rag_cli.py rag-smoke --model qwen2.5-coder:3b --output results/m2_recovery_%RANDOM%_%RANDOM%
```

Focused verification: all 23 tests in `test_milestone2.py` and 12 recovery tests
in `test_recover_ollama.py` passed, using fake HTTP, OS inventories and workers.
During this follow-up, Codex's `tasklist /FO CSV /NH` returned an authentication
error. This sandbox observation does not override the user's ordinary-CMD
observations (no port entries and no Ollama processes). Run the recovery command
in that ordinary terminal so it can collect its own independent evidence.
No generation, retrieval evaluation or deadline experiment was run.
