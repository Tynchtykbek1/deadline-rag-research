"""Shared controls and document presentation for live research views."""

import streamlit as st

from research_ui import live

BLUE = "#2563a6"
TEAL = "#007d82"
AMBER = "#a86119"
SLATE = "#52677b"


@st.cache_data(show_spinner=False)
def dataset_inputs():
    return live.examples(), live.corpus()


def question_input(questions, key):
    question_key = f"{key}_question"
    example_key = f"{key}_example"
    st.session_state.setdefault(question_key, next(iter(questions.values())))

    def choose_example():
        selected = st.session_state[example_key]
        if selected in questions:
            st.session_state[question_key] = questions[selected]

    st.selectbox("Dataset example", (*questions, "Custom"), key=example_key,
                 format_func=lambda value: questions.get(value, "Custom question"),
                 on_change=choose_example)
    return st.text_area("Research question", key=question_key, max_chars=4000, height=85)


def ranked_sources(snapshot, docs, *, limit=5, scores=False):
    if not snapshot["results"]:
        st.caption("No documents matched the query with a positive score.")
    for row in snapshot["results"][:limit]:
        doc = docs[row["doc_id"]]
        with st.expander(f'{row["rank"]}. {doc["topic"].capitalize()}'):
            st.write(doc["text"])
            if scores:
                st.caption(f'BM25 score within this index: {row["score"]:.4f}')
            st.caption("Source · " + ", ".join(doc["source_files"]))
            st.code(row["doc_id"], language=None)
