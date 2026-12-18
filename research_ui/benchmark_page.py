"""Plots for historically measured retrieval quality and publication deadlines."""

from collections import Counter

import plotly.graph_objects as go
import streamlit as st

from research_ui import benchmarks as data, comparison_page, overview_page
from research_ui.components import AMBER, BLUE, SLATE, TEAL
from research_ui.live import DEADLINES

METHOD_COLORS = {
    "Flat BM25": BLUE, "Hierarchical BM25": TEAL, "Dense": "#4e8d92",
    "Hybrid RRF": "#7764a2", "Cross-encoder reranked": AMBER,
}
METHOD_NOTES = {
    "Flat BM25": "Ranks lexical matches across the full corpus.",
    "Hierarchical BM25": "Selects topics, then ranks documents in that pool.",
    "Dense": "Ranks documents by embedding similarity.",
    "Hybrid RRF": "Fuses lexical and dense rank positions.",
    "Cross-encoder reranked": "Rescores the fused top 50 using query–document pairs.",
}
METRIC_NOTES = {
    "nDCG": "Rewards relevant documents appearing near the top of the ranking.",
    "Precision": "Share of the top K positions filled by labelled relevant documents.",
    "Recall": "Share of a query’s labelled relevant documents found within the top K.",
}


def chart(figure, title, *, x=None, y=None, key):
    figure.update_layout(
        title=dict(text=title, x=0, font=dict(size=17)), xaxis_title=x, yaxis_title=y,
        colorway=[TEAL, AMBER, BLUE, SLATE], margin=dict(l=12, r=12, t=45, b=20), height=345,
        legend=dict(orientation="h", y=-0.22, font=dict(size=11)),
    )
    st.plotly_chart(figure, key=key)


def show_retrieval():
    split_control, metric_control, cutoff_control = st.columns([1.5, 1, 1])
    study = split_control.selectbox("Evaluation split", tuple(data.RETRIEVAL), key="benchmark_split")
    rows = data.load_retrieval(study)
    metric = metric_control.selectbox("Quality metric", tuple(METRIC_NOTES), key="benchmark_metric",
                                     help="Metrics are averaged over queries using saved relevance labels.")
    cutoff = cutoff_control.select_slider("Scatter plot cutoff", options=data.K_VALUES, value=10,
                                          help="K is the number of highest-ranked positions evaluated.")
    st.caption(f"{METRIC_NOTES[metric]} Scores range from 0 to 1.")
    field = data.METRICS[metric]
    comparison = go.Figure()
    tradeoff = go.Figure()
    for row in rows:
        color = METHOD_COLORS[row["method"]]
        comparison.add_bar(name=row["method"], x=[f"Top {k}" for k in data.K_VALUES],
                           y=[row[f"{field}@{k}"] for k in data.K_VALUES], marker_color=color,
                           hovertemplate="%{x}: %{y:.3f}")
        tradeoff.add_scatter(
            name=row["method"], x=[row["p95_ms"]], y=[row[f"{field}@{cutoff}"]],
            mode="markers", marker=dict(size=12, color=color), cliponaxis=False,
            hovertemplate=f"p95: %{{x:,.2f}} ms<br>{metric}@{cutoff}: %{{y:.3f}}",
        )
    comparison.update_layout(barmode="group", yaxis_range=[0, 1])
    tradeoff.update_xaxes(type="log")
    tradeoff.update_yaxes(range=[0, 1])
    quality_column, latency_column = st.columns(2)
    with quality_column:
        chart(comparison, "Retrieval quality by cutoff", y=metric, key="quality")
    with latency_column:
        chart(tradeoff, "Quality versus retrieval latency", x="p95 retrieval latency (ms, log scale)",
              y=f"{metric}@{cutoff}", key="tradeoff")
    if study == next(iter(data.RETRIEVAL)):
        by_method = {row["method"]: row for row in rows}
        reranked, flat, scoped = (by_method[name] for name in
                                  ("Cross-encoder reranked", "Flat BM25", "Hierarchical BM25"))
        st.markdown("**Held-out result**")
        st.write(f'Reranking had the highest saved nDCG@10 ({reranked["ndcg@10"]:.3f}) and a p95 latency of '
                 f'{reranked["p95_ms"] / 1000:.2f} s. Hierarchical BM25 scored {scoped["ndcg@10"]:.3f} '
                 f'with {scoped["p95_ms"]:.1f} ms p95, versus {flat["ndcg@10"]:.3f} and '
                 f'{flat["p95_ms"]:.1f} ms for flat BM25 on these same queries.')
    if "mean_eligible_documents" in rows[0]:
        flat, scoped = rows
        st.write(f'The mean eligible pool fell from {flat["mean_eligible_documents"]:,.0f} to '
                 f'{scoped["mean_eligible_documents"]:,.2f} documents. Saved nDCG@10 fell from '
                 f'{flat["ndcg@10"]:.3f} to {scoped["ndcg@10"]:.3f} on this subset.')
    st.caption(f"Source · {data.RETRIEVAL[study]}. p95 is the 95th-percentile latency measured on the historical host.")
    with st.expander("How the retrieval methods work"):
        for row in rows:
            method = row["method"]
            st.markdown(f"**{method}** · {METHOD_NOTES[method]}")
    with st.expander("Saved retrieval table"):
        st.dataframe(rows, hide_index=True)


def count_charts(groups, output_labels):
    deadlines = [f"{budget} s" for budget in DEADLINES]
    on_time = go.Figure()
    for status in ("On time", "Late"):
        on_time.add_bar(name=status, x=deadlines, y=[groups[k][status] for k in DEADLINES])
    on_time.update_layout(barmode="stack")
    outputs = go.Figure()
    for label in output_labels:
        outputs.add_bar(name=label, x=deadlines, y=[groups[k][label] for k in DEADLINES])
    outputs.update_layout(barmode="stack")
    satisfaction_column, output_column = st.columns(2)
    with satisfaction_column:
        chart(on_time, "Publication on time", x="Requested budget", y="Trials", key="satisfaction")
    with output_column:
        chart(outputs, "Published output types", x="Requested budget", y="Trials", key="output")


def timing_chart(rows):
    measurement = st.radio("Timing view", ("Elapsed time", "Overshoot"), horizontal=True)
    fields = ("internal_return_ms", "publication_ms") if measurement == "Elapsed time" else (
        "internal_overshoot_ms", "publication_overshoot_ms")
    figure = go.Figure()
    for field, label in zip(fields, ("Internal supervisor", "External benchmark publication")):
        measured = [row for row in rows if row[field] is not None]
        if measured:
            figure.add_box(name=label, x=[f'{row["deadline_s"]} s' for row in measured],
                           y=[row[field] for row in measured],
                           boxpoints="all", jitter=0.25, pointpos=0)
    if figure.data:
        figure.update_layout(boxmode="group")
        figure.update_xaxes(categoryorder="array", categoryarray=[f"{k} s" for k in DEADLINES])
        chart(figure, f"{measurement} by clock boundary", x="Requested budget", y="Milliseconds", key="timing")
    else:
        st.info("Per-trial timing fields are unavailable.")


def show_deadlines():
    condition = st.radio("Historical experimental condition", ("Cold isolated", "Paired warm"),
                         horizontal=True, key="deadline_condition")
    groups = {k: Counter() for k in DEADLINES}
    if condition == "Cold isolated":
        rows = data.load_cold()
        for row in rows:
            group = groups[row["deadline_s"]]
            group["On time" if row["deadline_met"] else "Late"] += 1
            group[row["output_type"]] += 1
        labels = list(data.OUTPUTS.values())
        timings = rows
        st.caption("An isolated Ollama process was used for each trial. Server readiness and index "
                   "setup have separate fields in the saved table.")
        source = data.COLD
    else:
        mode = st.selectbox("Paired warm method", tuple(data.WARM_MODES.values()))
        rows = [row for row in data.load_warm() if row["mode"] == mode]
        for row in rows:
            groups[row["deadline_s"]].update({
                "On time": row["n"] - row["late"], "Late": row["late"],
                "Generated answer": row["answer"], "Evidence only": row["sources_only"],
                "Error / no evidence": row["error"],
            })
        labels = ["Generated answer", "Evidence only", "Error / no evidence"]
        timings = [row for row in data.load_warm_timings() if row["mode"] == mode]
        st.caption("Ollama was explicitly warmed before each timed trial. The warm summary uses "
                   "an error category for runs with no evidence. The two untimed baselines are outside this view.")
        source = f"{data.WARM} · per-trial timing from {data.WARM_DETAILS}"
    on_time = sum(group["On time"] for group in groups.values())
    late = sum(group["Late"] for group in groups.values())
    cards = st.columns(3)
    cards[0].metric("Timed trials", on_time + late)
    cards[1].metric("Published on time", on_time)
    cards[2].metric("Published late", late)
    evidence = sum(group["Evidence only"] for group in groups.values())
    answers = sum(group["Generated answer"] for group in groups.values())
    st.write(f"These trials published {evidence} evidence-only results and {answers} generated answers. "
             "The cold and paired warm studies used different retrieval and execution protocols.")
    count_charts(groups, labels)
    timing_chart(timings)
    st.caption(f"Source · {source}. Internal return ends at the supervisor. External publication "
               "includes the historical runner’s output publication step.")
    with st.expander("Saved deadline table"):
        st.dataframe(rows, hide_index=True)
    if condition == "Paired warm" and timings:
        with st.expander("Saved per-trial timing fields"):
            st.dataframe(timings, hide_index=True)


def show():
    st.title("Experiments")
    views = {
        "Retrieval quality": show_retrieval,
        "Flat vs hierarchical": comparison_page.show,
        "Deadline studies": show_deadlines,
    }
    view = st.radio("Experiment view", tuple(views), horizontal=True, key="experiment_view")
    if view != "Flat vs hierarchical":
        st.caption("HISTORICAL RESULTS · Verified audit snapshot")
    try:
        views[view]()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not read the selected benchmark artifacts. {exc}")
    with st.expander("Research findings and limitations"):
        overview_page.show()
