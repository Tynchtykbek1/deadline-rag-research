# Incomplete deadline experiment: 1 of 12 cases

`results/deadline_structured_2347_16316` contains one executed case:
`q_0000001-1-1`, response 961.2179 ms, first evidence 42.8259 ms,
client worker termination 10.9947 ms. The remaining 11 cases were not run.
Server completion/cancellation is unconfirmed. The pending marker records
client PID 14492; its disappearance cannot establish server cancellation.

The supervisor ends the worker near the response deadline, closing the only
stream that could supply a terminal acknowledgement. The marker correctly
survives. HTTP `done=true` is evidence of completion only if received from that
request. Neither disconnect nor elapsed time proves remote cancellation.
The documented generate API has no request-ID cancellation/status query;
`/api/ps` reports loaded models, not per-request completion:
https://docs.ollama.com/api/generate and https://docs.ollama.com/api/ps.

For this existing experiment use isolated invocations, with manual server
shutdown and checked recovery between quarantined cases. No server is killed
or restarted by the scripts. Do not stop a shared server until other wanted
work has finished. Each next generation requires OS-confirmed shutdown of the
previous server and explicit user restart. This sacrifices warm model residency;
the original request/first-evidence measurements remain valid, but the complete
run must be described as manually isolated, not a continuous warm batch.

Recovery performs two independent TCP/process inventories, bounded subprocess
calls (10 seconds each), two socket checks (2 seconds each), and PID checks.
Unknown, active or contradictory observations retain quarantine. These checks
do not measure the actual instant of server cancellation. The optional
`--case-result` writes a separate immutable cleanup report: response return,
client termination, verification duration, shutdown confirmation timestamp and
lag since saving the response. That lag includes operator/idle time and must
not be presented as GPU/CPU time. Actual server cleanup duration/resource use
is unknown; RAM/CPU/GPU may remain occupied until confirmed shutdown.

The hashed experiment implementation/configuration is unchanged in this fix.
The first item and all earlier results remain untouched; existing strict
configuration/input/code/model checks still govern `--resume`. After each pause,
associate recovery with that invocation's last executed item, then resume the
same output directory. Never delete a marker just to continue. If identity
checks reject resume, investigate rather than bypass the manifest.

No real requests were run in Codex. This is an explicit operational resolution
of the API limitation, not a claimed automatic server cancellation fix.
