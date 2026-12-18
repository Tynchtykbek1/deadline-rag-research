"""Compare lexical retrieval on one query with measured outputs."""

import plotly.graph_objects as go
import streamlit as st

from research_ui import live
from research_ui.components import BLUE, TEAL, dataset_inputs, question_input, ranked_sources


def count_chart(runs):
    figure = go.Figure()
    for run, color in zip(runs, (BLUE, TEAL)):
        result = run["result"]
        counts = [result["eligible_document_count"], result["candidate_count"]]
        figure.add_bar(name=run["mode"], y=["Eligible document pool", "Ranked candidates"], x=counts,
                       orientation="h", marker_color=color, text=[f"{n:,}" for n in counts],
                       textposition="outside", cliponaxis=False,
                       hovertemplate="%{y}: %{x:,}<extra>%{fullData.name}</extra>")
    figure.update_layout(
        height=240, barmode="group", margin=dict(l=12, r=55, t=4, b=38),
        legend=dict(orientation="h", x=0, y=-0.26),
        yaxis=dict(autorange="reversed"), xaxis=dict(title="Documents", rangemode="tozero"),
    )
    return figure


def latency_chart(runs):
    observed = [run["result"]["retrieval_ms"] for run in runs]
    figure = go.Figure(go.Bar(
        y=["Flat", "Hierarchical"], x=observed, orientation="h", marker_color=[BLUE, TEAL],
        text=[f"{elapsed:.2f} ms" for elapsed in observed], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.2f} ms<extra></extra>",
    ))
    figure.update_layout(
        height=240, margin=dict(l=12, r=62, t=4, b=38), yaxis=dict(autorange="reversed"),
        xaxis=dict(title="Measured retrieval latency (ms)", rangemode="tozero"),
    )
    return figure


def show_results(runs, docs):
    flat, scoped = (run["result"] for run in runs)
    reduction = live.search_space_reduction(flat["eligible_document_count"], scoped["eligible_document_count"])
    st.subheader("What changed for this query?")
    st.caption(runs[0]["query"])
    summary, chart_area, latency_area = st.columns([1, 2, 1.65])
    with summary:
        if reduction is None:
            st.markdown("**Search space reduction**")
            st.caption("Not applicable. Flat BM25 had no eligible documents for this input.")
        else:
            st.metric("Search space reduction", f"{reduction:.1%}",
                      help="1 − hierarchical eligible documents ÷ flat eligible documents.")
            st.caption(f'{flat["eligible_document_count"]:,} → {scoped["eligible_document_count"]:,} eligible documents')
    with chart_area:
        st.plotly_chart(count_chart(runs), key="comparison-counts")
    with latency_area:
        st.plotly_chart(latency_chart(runs), key="comparison-latency")
    for column, run in zip(st.columns(2), runs):
        result = run["result"]
        with column, st.container(border=True):
            st.subheader(run["mode"])
            duration, count = st.columns(2)
            duration.metric("Retrieval latency", f'{result["retrieval_ms"]:.2f} ms',
                            help="The search timer reported by the CLI. Hierarchical timing includes topic selection "
                                 "and construction of the scoped document index. Process startup is separate.")
            count.metric("Ranked candidates", result["candidate_count"],
                         help="Documents with positive BM25 scores returned within the shared candidate cap.")
            if result["mode"] == "hierarchical":
                st.markdown("**Topics selected**")
                if result["selected_topics"]:
                    st.caption(" · ".join(topic["topic"].capitalize() for topic in result["selected_topics"]))
                else:
                    st.caption("No topics were selected.")
            else:
                st.markdown("**Topic filtering**")
                st.caption("Flat BM25 ranks documents across the shared corpus.")
            st.markdown("**Top documents**")
            ranked_sources(result, docs)
    st.caption("A smaller pool does not establish better relevance or faster retrieval. "
               "Latency is one observation per method. The BM25 indexes use different document statistics, "
               "so this view compares rankings and counts.")
    with st.expander("Run artifacts"):
        for run in runs:
            st.code(run["path"], language=None)


def show():
    st.caption("LIVE COMPARISON · Same question, up to 50 candidates per method, up to 5 routed topics.")
    try:
        questions, docs = dataset_inputs()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not load the frozen benchmark inputs. {exc}")
        return
    query = question_input(questions, "comparison")
    if st.button("Compare retrieval", key="compare", type="primary"):
        st.session_state.pop("comparison_runs", None)
        try:
            with st.spinner("Running flat and hierarchical BM25…"):
                st.session_state.comparison_runs = live.compare_retrieval(query)
        except (OSError, ValueError, KeyError, live.LiveRunError) as exc:
            st.error("The comparison could not complete.")
            with st.expander("Error details"):
                st.text(str(exc))
    if runs := st.session_state.get("comparison_runs"):
        show_results(runs, docs)
