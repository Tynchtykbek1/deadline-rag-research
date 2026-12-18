# Research dashboard

**Architecture** opens on a connected map of the benchmark and live runtime.
Select a diagram node or use the component picker below it. **Data preparation**
contains the **Dataset Explorer**, which links original MedQuAD records to
their corpus documents, benchmark queries, and evaluation labels.

**Experiments** combines historical retrieval and deadline results with a
same-query comparison of flat and hierarchical BM25. **Live Demo** runs the
existing lexical and local RAG pipeline and shows the returned result,
execution timeline, source excerpts, and measured deadline outcome.

## Launch on Windows

For a fresh checkout, use `git clone --config core.autocrlf=false --branch ui-demo https://github.com/Tynchtykbek1/deadline-rag-research.git`.
The existing runtime checks the frozen benchmark files byte for byte.

From this `demo` folder, using the repository's existing virtual environment
(Streamlit reads `demo/.streamlit/config.toml` only when started from here):

```powershell
cd demo
..\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
..\.venv\Scripts\python.exe -m streamlit run ui_dashboard.py --server.address 127.0.0.1
```

Open [the local dashboard](http://127.0.0.1:8501). The same commands work with
the active virtual environment’s `python` executable. Streamlit and Plotly
are UI dependencies. Both lexical modes, the historical charts and
the architecture diagrams work without neural models or Ollama.

To try generation, start an existing local Ollama server on port 11434 with
`qwen2.5-coder:3b` installed. Open **Local generation setup** in Live Demo.
**Check Ollama** queries server inventory,
residency and local weight status. Run it again to refresh the observation.
If Ollama is unavailable or generation fails, the CLI can still return
completed evidence. For an unresolved cancellation marker, follow the
[generation recovery procedure](../docs/generation-recovery.md).

## Live experiment and timing

- **Flat BM25** searches the shared corpus. **Hierarchical BM25** ranks topic
  representations and then searches the selected topics’ documents. Expand a
  ranking entry to see its complete corpus text and original source file.
- **Standard local RAG** uses flat retrieval, builds evidence and attempts
  generation under the CLI’s 120-second operational budget.
  **Progressive deadline-aware RAG** can publish flat evidence, then scoped
  evidence, then a completed generation result under a 1, 3, 5 or 10 second
  request budget. A run can return an answer, evidence alone or a fallback.
- Pipeline cards distinguish accepted snapshots, attempted generation and
  the supervisor’s timeout status.
  Compare the first-evidence artifact with the returned snapshot in **Rankings
  and source text**. The first snapshot may precede the returned stage. The
  CLI exposes these two records, so intermediate durations or discarded
  snapshots can be unavailable. The context view shows exact saved evidence
  excerpts and indicates whether those excerpts can be linked to an Ollama
  response. When the CLI only exposes an earlier evidence snapshot, its prompt
  preview comes from that returned evidence.
- Retrieval latency in the pipeline cards belongs to the stage shown. The
  headline retrieval KPI uses the returned snapshot. The deadline timeline
  plots the requested budget and recorded request-clock events. First evidence is
  when the supervisor first observed
  accepted evidence. Internal return and overshoot are measured by
  `DeadlineService` against its request budget. The worker starts and builds
  indexes outside that budget. External benchmark publication timing is a
  different clock boundary. Browser publication time is outside the live
  request timer.
- The supervisor is best effort. Structural validation checks response form
  and citation membership. Factual faithfulness and clinical correctness
  require independent assessment.

## Implementation and historical data

`ui_dashboard.py` handles navigation. The live view uses the current Python
interpreter to launch `scripts/rag_cli.py` in a subprocess so the Windows
worker can spawn from the regular CLI entry point. The CLI continues to own
`LocalRetrieval`, `DeadlineService`, model calls and cancellation. The UI
reads the CLI’s checkpoint and first-evidence files after completion. Logs and
artifacts are kept in a fresh directory per action under `.cache/ui-runs/`.
Session state retains the last experiment and probe in the current browser
session. The CLI’s worker scratch space and shared quarantine marker use their
existing locations.

Experiments reads the saved 100-query test, 602-query dev and 30-query
hierarchy CSVs under `results/final/` and opens at held-out nDCG@10. Compare
all five methods on test100 and use the other splits for their recorded method
subsets. The quality versus latency chart uses historical p95 retrieval latency
on a logarithmic axis.
The cold isolated condition reads `results/final/deadlines.csv`. The paired
warm condition reads `results/paired_warm_local/summary.csv` for counts, and
`details.json` in the same folder for per-trial timing. Warm modes A and B have
their own protocol and keep the warm study’s original error or no-evidence
category. The two untimed warm baselines are outside the deadline charts.

## Tests

The research tests live in `scripts/`. The dashboard tests are in this folder;
run them from `demo`:

```powershell
..\.venv\Scripts\python.exe -m unittest test_ui_dashboard
```
