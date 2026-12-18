"""Live experiment controls and inspection of completed CLI artifacts."""

import streamlit as st

from research_ui import live
from research_ui.components import dataset_inputs, question_input, ranked_sources
from research_ui.timeline import timeline_figure

RAG_MODES = ("Standard local RAG", "Progressive deadline-aware RAG")
OUTPUT_LABELS = {"answer": "Generated answer", "evidence": "Evidence only", "fallback": "Fallback"}


def milliseconds(value):
    return f"{value:,.2f} ms"


def show_ollama():
    with st.expander("Local generation setup"):
        if st.button("Check Ollama", key="probe"):
            try:
                with st.spinner("Checking the local server and model inventory…"):
                    st.session_state.ollama_probe, _ = live.probe_ollama()
                st.session_state.pop("probe_error", None)
            except (OSError, ValueError, KeyError, live.LiveRunError) as exc:
                st.session_state.pop("ollama_probe", None)
                st.session_state.probe_error = str(exc)
        if error := st.session_state.get("probe_error"):
            st.warning("The probe could not complete.")
            if st.checkbox("Show probe diagnostics", key="probe_details"):
                st.text(error)
        info = st.session_state.get("ollama_probe")
        if info is None:
            st.caption(f"Ollama status unchecked · Requested model {live.MODEL}")
            return
        if info["server_available"]:
            st.success("Ollama reachable")
        else:
            st.warning("Ollama unavailable. Retrieval and saved benchmarks are available.")
        catalog = info.get("tags", {})
        installed = "Listed by server" if info.get("server_model_identity") else (
            "Missing from server inventory" if "models" in catalog else "Inventory not recorded")
        disk = "Weights verified on disk" if info["local_model"]["available"] else "Local weights unverified"
        st.caption(f'Last probe · {live.MODEL} · {installed} · {disk} · Residency {info["model_residency"]}')
        if st.checkbox("Show probe diagnostics", key="probe_details"):
            st.json(info, expanded=False)


def show_pipeline(run):
    result = run["result"]
    snapshots = live.retrieval_snapshots(run)
    if run["mode"] == "Hierarchical BM25":
        routes = ("hierarchical",)
    else:
        routes = ("flat", "hierarchical") if run["mode"] == RAG_MODES[1] else ("flat",)
    observed = {item["mode"]: item for item in snapshots.values()}
    stages = []
    for mode in routes:
        label = "Flat BM25" if mode == "flat" else "Hierarchical BM25"
        measured = observed.get(mode)
        if measured:
            stages.append((label, ":green[Completed]", milliseconds(measured["retrieval_ms"])))
        else:
            stages.append((label, "Not recorded", "No accepted snapshot exposed"))
    if run["mode"] in RAG_MODES:
        evidence = result.get("evidence", [])
        if snapshots:
            stages.append(("Evidence context", ":green[Completed]", f"{len(evidence)} excerpts retained"))
        else:
            stages.append(("Evidence context", "Not recorded", "No accepted snapshot exposed"))
        if result.get("completed_stage") == "generation":
            stages.append(("Ollama", ":green[Completed]", "Accepted generation snapshot"))
        elif result.get("generation_stage_attempted"):
            stages.append(("Ollama", ":orange[Attempted]", "No accepted generation snapshot"))
        else:
            stages.append(("Ollama", "No attempt recorded", "Uses evidence when available"))
        timeout = result.get("timed_out")
        outcome = ":orange[Work budget exhausted]" if timeout else (
            ":green[No supervisor timeout]" if timeout is False else "Timeout not recorded")
        stages.append(("Supervisor", outcome, OUTPUT_LABELS[result["output_type"]]))
    st.subheader("Pipeline")
    st.caption("Left to right through the configured route. Status comes from the saved CLI result.")
    for column, (label, state, detail) in zip(st.columns(len(stages)), stages):
        with column, st.container(border=True):
            st.markdown(f"**{label}**")
            st.markdown(state)
            st.caption(detail)


def show_ranking(run, docs):
    snapshots = live.retrieval_snapshots(run)
    if not snapshots:
        st.caption("No accepted retrieval snapshot was recorded.")
        return
    choices = tuple(snapshots)
    choice = st.selectbox("Retrieval snapshot", choices, index=len(choices) - 1, key=run["path"],
                         help="The CLI preserves the first evidence snapshot and the final returned ranking.")
    snapshot = snapshots[choice]
    cards = st.columns(3)
    cards[0].metric("Shared corpus", f"{len(docs):,}")
    cards[1].metric("Eligible documents", snapshot["eligible_document_count"],
                    help="Documents available to the scoring index after any topic filtering.")
    cards[2].metric("Ranked candidates", snapshot["candidate_count"],
                    help="Positive-score documents returned by this search, up to 50.")
    if snapshot["mode"] == "hierarchical":
        st.caption(f'Topic selection · {milliseconds(snapshot["topic_selection_ms"])}')
        with st.expander("Selected topics and within-index scores", expanded=True):
            if snapshot["selected_topics"]:
                st.dataframe([{"Topic": row["topic"], "Topic BM25 score": row["score"]}
                              for row in snapshot["selected_topics"]], hide_index=True)
            else:
                st.caption("No topics were selected.")
    if snapshot["candidate_count"] > 5 and st.checkbox("Show all ranked sources", key=f'{run["path"]}-all'):
        limit = snapshot["candidate_count"]
    else:
        limit = 5
    ranked_sources(snapshot, docs, limit=limit, scores=True)


def show_evidence(result, docs):
    diagnostic = result.get("ollama_diagnostics", {})
    phase = diagnostic.get("phase")
    reached_server = phase in ("response_headers", "response_stream") or bool(result.get("ollama_metrics"))
    if "generation_ms" in result and reached_server:
        st.caption("Evidence in the recorded generation prompt. Ollama returned HTTP headers or stream data.")
    elif reached_server:
        st.caption("This is the returned evidence snapshot. The exact prompt delivered to Ollama was unconfirmed.")
    elif result.get("generation_stage_attempted"):
        st.caption("Saved prompt evidence. Delivery to Ollama is unconfirmed.")
    else:
        st.caption("Prepared evidence. The runtime recorded no generation attempt.")
    for i, row in enumerate(result["evidence"], 1):
        doc_id = row["doc_id"]
        topic = docs[doc_id]["topic"].capitalize()
        with st.expander(f"[S{i}] {topic} · rank {row['rank']}"):
            st.write(row["text"])
            st.caption(f'{row["characters_omitted"]:,} corpus characters omitted from this excerpt.')
            st.code(doc_id, language=None)


def show_output(run):
    result = run["result"]
    kind = result.get("output_type")
    with st.container(border=True):
        st.subheader(OUTPUT_LABELS.get(kind, "Ranked sources"))
        st.caption(f'{run["mode"]} · {run["query"]}')
        if "requested_deadline_s" in result and result.get("overshoot_ms") is not None:
            budget = result["requested_deadline_s"]
            overshoot = result["overshoot_ms"]
            if overshoot > 0:
                st.caption(f"Deadline outcome · Internal return exceeded the {budget:g} s budget "
                           f"by {milliseconds(overshoot)}.")
            else:
                st.caption(f"Deadline outcome · Internal return within the {budget:g} s budget.")
        if answer := result.get("answer"):
            st.write(answer)
        if kind == "answer":
            labels = ", ".join(result.get("citation_labels", []))
            if labels:
                st.caption(f"Cited sources · {labels}")
            st.caption("Citations refer to the displayed evidence labels. The system checks answer structure "
                       "and citation membership. Factual correctness requires separate evaluation.")
        if kind == "evidence":
            st.write(f'{len(result["evidence"])} source excerpts returned.')
            if result.get("timed_out"):
                st.caption("The work cutoff was reached before an answer could be accepted.")
            elif result.get("generation_stage_attempted"):
                st.caption("Generation was attempted. The experiment returned evidence.")
        if not kind:
            st.caption(f'{result["candidate_count"]} documents ranked. Open the rankings below to inspect sources.')


def show_measurements(result):
    retrieval = result.get("retrieval", result)
    supervised = "requested_deadline_s" in result
    metrics = (
        ("Retrieval latency", retrieval.get("retrieval_ms"), "Search duration for the returned ranking."),
        ("First evidence", result.get("time_to_first_evidence_ms"),
         "Elapsed time until the supervisor first observed accepted evidence."),
        ("Internal return", result.get("actual_return_ms"),
         "Request start to supervisor return, including any in-request cleanup."),
        ("Internal overshoot", result.get("overshoot_ms"), "Time by which internal return exceeded the request budget."),
    )
    for column, (label, value, help_text) in zip(st.columns(4), metrics):
        with column, st.container(border=True):
            if value is not None:
                st.metric(label, milliseconds(value), help=help_text)
            else:
                st.markdown(f"**{label}**", help=help_text)
                st.caption("Not recorded" if supervised else "Not applicable")


def show_timeline(result):
    if "requested_deadline_s" not in result:
        st.caption("The CLI did not record a request clock for this result.")
        return
    st.plotly_chart(timeline_figure(result), key="deadline-timeline")
    if result.get("time_to_first_evidence_ms") is None:
        st.caption("First evidence time was not recorded.")
    overshoot = result.get("overshoot_ms")
    st.caption("Recorded internal overshoot · " + ("Not recorded" if overshoot is None else milliseconds(overshoot)))
    st.caption("Hover over a marker to see its time. Worker setup is measured separately before request start. "
               "Browser publication is outside the request timer and is not recorded here.")


def show_diagnostics(run):
    result = run["result"]
    with st.expander("Technical diagnostics and artifacts"):
        st.code(run["path"], language=None)
        st.caption(f'Runtime status · {result.get("status", "Retrieval only")}')
        if result.get("timed_out") and result.get("generation_stage_attempted"):
            st.caption("If generation remains quarantined, follow docs/generation-recovery.md before retrying.")
        for field in ("error", "worker_error", "supervisor_error", "validation_error"):
            if result.get(field):
                st.text(result[field])
        if result.get("worker_setup"):
            st.caption("Worker setup measurements")
            st.dataframe(result["worker_setup"], hide_index=True)
        if result.get("prompt"):
            st.caption("Recorded generation prompt" if "generation_ms" in result else
                       "Prompt built from returned evidence")
            st.text(result["prompt"])
        if result.get("ollama_diagnostics"):
            st.json(result["ollama_diagnostics"], expanded=False)


def show_result(run, docs):
    result = run["result"]
    show_output(run)
    show_measurements(result)
    tabs = ("Pipeline", "Rankings and source text")
    if run["mode"] in RAG_MODES:
        tabs = ("Deadline timeline", "Evidence excerpts", *tabs)
    sections = dict(zip(tabs, st.tabs(tabs)))
    if "Deadline timeline" in sections:
        with sections["Deadline timeline"]:
            show_timeline(result)
        with sections["Evidence excerpts"]:
            if result.get("evidence"):
                show_evidence(result, docs)
            else:
                st.caption("The returned result contained no evidence excerpts.")
    with sections["Pipeline"]:
        show_pipeline(run)
    with sections["Rankings and source text"]:
        show_ranking(run, docs)
    show_diagnostics(run)


def show():
    st.title("Live Demo")
    st.caption("LIVE EXPERIMENT · Try a MedQuAD question and inspect what the runtime returned.")
    try:
        questions, docs = dataset_inputs()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not load the frozen benchmark inputs. {exc}")
        return
    query_column, settings_column = st.columns([2, 1])
    with query_column:
        query = question_input(questions, "live")
    with settings_column:
        mode = st.selectbox("Runtime method", tuple(live.MODES), key="live_mode",
                            help="BM25 ranks keyword matches. Hierarchical BM25 selects topics before ranking "
                                 "documents. Local RAG can generate an answer from the retrieved evidence.")
        deadline = 5
        if mode == RAG_MODES[1]:
            deadline = st.radio("Request budget (seconds)", live.DEADLINES, index=2, horizontal=True,
                                help="Best-effort request budget. Worker setup occurs before this timer starts.")
        elif mode == RAG_MODES[0]:
            st.caption("Flat BM25 followed by generation, with a 120-second operational budget.")
        else:
            st.caption("Lexical ranking runs without Ollama.")
    if st.button("Run experiment", type="primary", key="run_live"):
        st.session_state.pop("last_run", None)
        try:
            with st.spinner("Running the local CLI experiment…"):
                st.session_state.last_run = live.run_experiment(mode, query, deadline)
        except (OSError, ValueError, KeyError, live.LiveRunError) as exc:
            st.error("The experiment could not complete.")
            with st.expander("Error details"):
                st.text(str(exc))
    if run := st.session_state.get("last_run"):
        show_result(run, docs)
    show_ollama()
