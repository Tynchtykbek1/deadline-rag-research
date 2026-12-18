"""Summarize the saved experiments and their limitations."""

import streamlit as st

from research_ui import benchmarks


def show():
    try:
        held_out = benchmarks.load_retrieval(next(iter(benchmarks.RETRIEVAL)))
        methods = {row["method"]: row for row in held_out}
        cold = benchmarks.load_cold()
        warm = benchmarks.load_warm()
    except (OSError, KeyError, ValueError) as exc:
        st.error(f"Could not read the audit snapshot. {exc}")
        return
    flat = methods["Flat BM25"]
    hierarchical = methods["Hierarchical BM25"]
    reranked = methods["Cross-encoder reranked"]
    retrieval, deadlines = st.columns(2)
    with retrieval, st.container(border=True):
        st.markdown("**Retrieval quality and latency**")
        st.write(f'Held-out nDCG@10 was **{flat["ndcg@10"]:.3f}** for flat BM25, '
                 f'**{hierarchical["ndcg@10"]:.3f}** for hierarchical BM25, and '
                 f'**{reranked["ndcg@10"]:.3f}** for cross-encoder reranking. '
                 f'The reranker’s saved p95 retrieval latency was **{reranked["p95_ms"]/1000:.2f} s**.')
    with deadlines, st.container(border=True):
        st.markdown("**Publication under a deadline**")
        cold_on_time = sum(row["deadline_met"] for row in cold)
        warm_count = sum(row["n"] for row in warm)
        warm_on_time = warm_count - sum(row["late"] for row in warm)
        st.write(f'**{cold_on_time} of {len(cold)}** cold isolated trials published on time. '
                 f'**{warm_on_time} of {warm_count}** paired warm trials did so. The studies used '
                 'different retrieval and execution protocols.')
    st.markdown("**Limitations**")
    st.write("The sample covers one MedQuAD subset. Relevance labels are incomplete, and related topics or "
             "answer templates can cross the split. Deadline findings come from a small number of trials. "
             "The live supervisor handles deadlines on a best-effort basis. Clinical correctness and "
             "factual faithfulness require separate evaluation.")
    st.markdown("**Proposed research**")
    st.write("Explore passage-level topic routing, independent assessment of claim support, "
             "and larger deadline studies under controlled load.")
