"""Connected, selectable map of the offline benchmark and live runtime."""

import plotly.graph_objects as go
import streamlit as st

from research_ui import benchmarks, dataset, dataset_page, live
from research_ui.benchmark_page import METHOD_NOTES, METRIC_NOTES
from research_ui.components import BLUE, SLATE, TEAL

# key -> (label, x, y) using the center of each card.
NODES = {
    "prepare": ("Data Preparation", 3.13, 10.67),
    "medquad": ("MedQuAD", 1.12, 10.67),
    "corpus": ("Corpus", 5.15, 10.67),
    "queries": ("Queries", 7.17, 10.67),
    "split": ("Development / Test split", 9.18, 10.67),
    "qrels": ("Qrels", 11.19, 10.67),
    "benchmark": ("Benchmark runs", 1.12, 7.32),
    "bm25": ("BM25", 3.13, 8.04),
    "dense": ("Dense Retrieval", 3.13, 6.60),
    "hybrid": ("Hybrid RRF", 5.15, 7.32),
    "rerank": ("Cross-encoder Reranking", 7.17, 7.32),
    "hierarchy": ("Hierarchical BM25", 1.12, 5.77),
    "evaluation": ("Evaluation", 11.19, 7.32),
    "query": ("User Query", 1.12, 3.32),
    "search": ("Flat / Hierarchical BM25", 3.13, 3.32),
    "context": ("Context Construction", 5.15, 3.32),
    "ollama": ("Ollama / Qwen", 7.17, 3.32),
    "validation": ("Structural Validation", 9.18, 3.32),
    "output": ("Returned Output", 11.19, 3.32),
    "worker": ("Worker", 3.13, 1.48),
    "snapshots": ("Intermediate Snapshots", 5.15, 1.48),
    "supervisor": ("Supervisor", 7.17, 1.48),
    "alternative": ("Evidence only / fallback", 9.18, 1.48),
}
WRAPPED_LABELS = {
    "prepare": "Data<br>Preparation",
    "split": "Development /<br>Test split",
    "benchmark": "Benchmark<br>runs",
    "dense": "Dense<br>Retrieval",
    "rerank": "Cross-encoder<br>Reranking",
    "hierarchy": "Hierarchical<br>BM25",
    "search": "Flat / Hierarchical<br>BM25",
    "context": "Context<br>Construction",
    "validation": "Structural<br>Validation",
    "output": "Returned<br>Output",
    "snapshots": "Intermediate<br>Snapshots",
    "alternative": "Evidence only<br>or fallback",
}
LANES = (
    ("Benchmark Preparation", 9.60, 12.12, SLATE, "#f3f6f9", "#dce6ee", ""),
    ("Offline Retrieval Experiments", 4.57, 9.39, BLUE, "#eef5fc", "#d5e7f8",
     "Shared corpus · benchmark queries"),
    ("Live Deadline-Aware RAG", 0.10, 4.36, TEAL, "#edf8f6", "#d1ebe7",
     "Shared corpus · submitted query"),
)
CARD_WIDTH = 1.76
CARD_HEIGHT = 0.84
METHODS = {
    "bm25": "Flat BM25", "dense": "Dense", "hybrid": "Hybrid RRF",
    "rerank": "Cross-encoder reranked", "hierarchy": "Hierarchical BM25",
}
DEFINITIONS = {
    "qrels": "Relevance judgments link each benchmark query to its known source document. They are used for "
             "offline scoring. Other documents may also answer the question.",
    "benchmark": "The offline experiments run five retrieval methods over saved benchmark queries. Their rankings "
                 "and latency are compared with the same relevance judgments.",
    "query": "The submitted question is passed to the live runtime and searched against the shared corpus.",
    "worker": "A local worker loads the corpus and prepares its indexes before the request timer starts. "
              "It receives the submitted question and publishes completed snapshots.",
    "search": "Flat BM25 scores the full index. Hierarchical BM25 selects topics and then scores only their "
              "documents. Progressive mode attempts flat retrieval first and scoped retrieval second.",
    "context": "The runtime creates bounded evidence excerpts from the highest-ranked documents and assigns "
               "source labels for citation.",
    "ollama": f"The local runtime requests structured generation from {live.MODEL} through Ollama when "
              "evidence and time remain. Model loading falls inside the request budget.",
    "validation": "The runtime checks answer structure and citation membership. Factual accuracy and "
                  "clinical correctness require separate evaluation.",
    "supervisor": "The supervisor gives the worker a monotonic work cutoff, reserves time for cleanup, and "
                  "returns the latest accepted snapshot. Deadline handling is best effort.",
    "snapshots": "The worker writes completed evidence or generation snapshots atomically. The supervisor "
                 "accepts snapshots it can validate and observe before the work cutoff.",
    "output": "The runtime returns a generated answer with citations, evidence alone, or a fallback. "
              "Internal return time ends at the supervisor. Browser publication occurs separately.",
    "alternative": "When an answer cannot be returned, the supervisor can return accepted evidence. "
                   "If it has no usable snapshot, it returns the insufficient-evidence fallback.",
}
CHART_KEY = "architecture_graph"
INSPECTOR_KEY = "architecture_component"


def architecture_figure():
    figure = go.Figure()
    for title, bottom, top, color, background, _fill, detail in LANES:
        figure.add_shape(type="rect", x0=0, x1=12.32, y0=bottom, y1=top, line_width=0,
                         fillcolor=background, layer="below")
        figure.add_annotation(x=0.25, y=top - 0.30, text=f"<b>{title}</b>", showarrow=False,
                              xanchor="left", font=dict(color=color, size=18))
        if detail:
            figure.add_annotation(x=9.95, y=top - 0.30, text=detail, showarrow=False,
                                  xanchor="right", font=dict(color=color, size=12))

    def edge(key, side):
        _, x, y = NODES[key]
        dx, dy = {
            "left": (-CARD_WIDTH / 2, 0), "right": (CARD_WIDTH / 2, 0),
            "top": (0, CARD_HEIGHT / 2), "bottom": (0, -CARD_HEIGHT / 2),
        }[side]
        return x + dx, y + dy

    def link(source, target, color, *bends, start="right", end="left", dashed=False, arrow_y=None):
        first = edge(source, start)
        last_x, last_y = edge(target, end)
        last = (last_x, last_y if arrow_y is None else arrow_y)
        points = [first, *bends, last]
        path = "M " + " L ".join(f"{x:g},{y:g}" for x, y in points)
        figure.add_shape(type="path", name=f"{source} -> {target}", path=path, layer="below",
                         line=dict(color=color, width=1.6, dash="dot" if dashed else "solid"))
        (ax, ay), (x, y) = points[-2:]
        # Draw a short arrowhead segment so routed and dotted lines retain their style.
        scale = min(1, 21 / max(abs(ax - x) * 70, abs(ay - y) * 46))
        figure.add_annotation(x=x, y=y, ax=x + (ax - x) * scale, ay=y + (ay - y) * scale,
                              xref="x", yref="y", axref="x", ayref="y", text="", showarrow=True,
                              arrowhead=2, arrowwidth=1.6, arrowcolor=color, standoff=1)

    data_line, offline_line, live_line = "#61778b", "#4b78a8", "#3e827e"
    link("medquad", "prepare", data_line)
    link("prepare", "corpus", data_line)
    link("prepare", "queries", data_line, (3.13, 11.35), (7.17, 11.35), start="top", end="top")
    link("prepare", "qrels", data_line, (3.13, 11.35), (11.19, 11.35), start="top", end="top")
    link("queries", "split", data_line)
    link("qrels", "evaluation", offline_line, start="bottom", end="top")

    for method, y in (("bm25", 8.04), ("dense", 6.60)):
        link("benchmark", method, offline_line, (2.12, 7.32), (2.12, y))
        link(method, "hybrid", offline_line, (4.14, y), (4.14, 7.32))
    link("benchmark", "hierarchy", offline_line, start="bottom", end="top")
    link("hybrid", "rerank", offline_line)
    link("rerank", "evaluation", offline_line)
    # Evaluation receives all five ranking outputs. Shared routes keep the two
    # comparison paths separate from the candidate fusion and reranking flow.
    for method, x in (("bm25", 3.13), ("hybrid", 5.15)):
        link(method, "evaluation", offline_line, (x, 8.72), (9.74, 8.72), (9.74, 7.56),
             start="top", dashed=True, arrow_y=7.56)
    for method, x in (("dense", 3.13), ("hierarchy", 1.12)):
        link(method, "evaluation", offline_line, (x, 5.08), (9.74, 5.08), (9.74, 7.08),
             start="bottom", dashed=True, arrow_y=7.08)

    route = ("query", "search", "context", "ollama", "validation", "output")
    for start, finish in zip(route, route[1:]):
        link(start, finish, live_line)
    link("worker", "search", live_line, start="top", end="bottom")
    link("worker", "snapshots", live_line)
    link("snapshots", "supervisor", live_line)
    link("supervisor", "worker", live_line, (7.17, 0.56), (3.13, 0.56),
         start="bottom", end="bottom", dashed=True)
    link("supervisor", "alternative", live_line, dashed=True)
    link("alternative", "output", live_line, (11.19, 1.48), end="bottom", dashed=True)

    for title, bottom, top, color, _background, fill, _detail in LANES:
        nodes = [(key, label, x, y) for key, (label, x, y) in NODES.items() if bottom < y < top]
        figure.add_trace(go.Bar(
            name=title, x=[CARD_WIDTH] * len(nodes), y=[y for _, _, _, y in nodes],
            base=[x - CARD_WIDTH / 2 for _, _, x, _ in nodes], width=CARD_HEIGHT, orientation="h",
            customdata=[key for key, _, _, _ in nodes],
            text=[f"<b>{WRAPPED_LABELS.get(key, label)}</b>" for key, label, _, _ in nodes],
            textposition="inside", textangle=0, insidetextanchor="middle", constraintext="inside",
            textfont=dict(size=16, color="#18334d"),
            marker=dict(color=fill, line=dict(color=color, width=1.2), cornerradius=10),
            hovertemplate="Inspect %{text}<extra></extra>", showlegend=False,
            selected=dict(textfont=dict(color="#18334d")),
            unselected=dict(marker=dict(opacity=1), textfont=dict(color="#18334d")),
        ))
    for x, y, label, color in (
        (11.19, 6.43, "Precision · Recall<br>nDCG · latency", BLUE),
        (5.15, 0.31, "Work cutoff", TEAL),
        (9.18, 2.21, "When an answer is unavailable", TEAL),
    ):
        figure.add_annotation(x=x, y=y, text=label, showarrow=False, font=dict(color=color, size=12))

    figure.update_layout(
        height=566, margin=dict(l=4, r=4, t=4, b=4), barmode="overlay",
        clickmode="event+select", dragmode=False, hovermode="closest",
        paper_bgcolor="white", plot_bgcolor="white",
        xaxis=dict(visible=False, fixedrange=True, range=[0, 12.32]),
        yaxis=dict(visible=False, fixedrange=True, range=[0.1, 12.12]),
    )
    return figure


def select_graph_component():
    points = st.session_state[CHART_KEY]["selection"]["points"]
    component = points[-1].get("customdata") if points else None
    if isinstance(component, str) and component in NODES:
        st.session_state[INSPECTOR_KEY] = component


def show_component(component):
    st.subheader(NODES[component][0])
    if component in DEFINITIONS:
        st.write(DEFINITIONS[component])
        return
    try:
        if component in {"medquad", "prepare", "corpus", "queries", "split"}:
            counts = dataset.manifest_counts()
            descriptions = {
                "medquad": f'The benchmark uses {counts["records"]:,} question–answer pairs sampled from '
                           f'the MedQuAD genetics subset, across {counts["topics"]:,} topics.',
                "prepare": f'Data preparation builds {counts["documents"]:,} corpus documents and links each '
                           'original question to its source document for evaluation.',
                "corpus": f'The shared index contains {counts["documents"]:,} documents. Each contains a '
                          'topic and answer text and is available to offline and live retrieval.',
                "queries": f'The benchmark stores {counts["dev_queries"] + counts["test_queries"]:,} question '
                           'texts. They are assigned to a split by topic.',
                "split": f'Development contains {counts["dev_queries"]:,} questions across '
                         f'{counts["dev_topics"]:,} topics. Test contains {counts["test_queries"]:,} across '
                         f'{counts["test_topics"]:,}. Shared topics: {counts["topic_overlap"]}.',
            }
            st.write(descriptions[component])
            if component == "prepare":
                dataset_page.show()
        elif component == "evaluation":
            for metric, definition in METRIC_NOTES.items():
                st.markdown(f"**{metric}** · {definition}")
            st.markdown("**Latency** · Recorded retrieval time. The saved experiments report p50 and p95.")
            st.caption("Use Experiments to compare quality and latency across methods and splits.")
        elif component in METHODS:
            method = METHODS[component]
            st.write(METHOD_NOTES[method])
            study = next(iter(benchmarks.RETRIEVAL))
            row = next(item for item in benchmarks.load_retrieval(study) if item["method"] == method)
            score, latency = st.columns(2)
            score.metric("Held-out nDCG@10", f'{row["ndcg@10"]:.3f}')
            latency.metric("Held-out p95 retrieval", f'{row["p95_ms"]:,.2f} ms')
            st.caption(f"Saved results · {study}")
    except (OSError, KeyError, ValueError, StopIteration) as error:
        st.error(f"Could not load the saved project data. {error}")


def show():
    st.title("Architecture")
    st.caption("Can topic-based retrieval find useful evidence, and what can a local system return before its deadline?")
    st.caption("Select a node to inspect data, methods, or results below.")
    st.plotly_chart(architecture_figure(), key=CHART_KEY, on_select=select_graph_component,
                    selection_mode="points", theme=None, config={"displayModeBar": False})
    component = st.selectbox("Inspect a component", tuple(NODES), key=INSPECTOR_KEY,
                             format_func=lambda key: NODES[key][0],
                             help="Select a node in the diagram or choose a component here.")
    show_component(component)
