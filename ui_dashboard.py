"""Streamlit entry point for the deadline-aware RAG research testbed."""

import streamlit as st

from research_ui import architecture_page, benchmark_page, live_page

st.set_page_config(page_title="Deadline-Aware RAG Research", layout="wide")

PAGES = {
    "Architecture": architecture_page.show,
    "Experiments": benchmark_page.show,
    "Live Demo": live_page.show,
}

with st.sidebar:
    st.header("Deadline-Aware RAG")
    st.caption("University of Messina · MedQuAD research")
    page = st.radio("Pages", tuple(PAGES))

PAGES[page]()
