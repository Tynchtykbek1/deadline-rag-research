"""Browse dataset lineage while keeping qrels in an evaluation-only view."""

import streamlit as st

from research_ui.dataset import load_explorer

cached_explorer = st.cache_data(show_spinner=False)(load_explorer)


def show():
    st.markdown("**Dataset Explorer**")
    st.caption("Trace an original MedQuAD question and answer through the benchmark files.")
    try:
        dataset = cached_explorer()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not read dataset files. {exc}")
        return
    splits = dataset["splits"]
    topics = [set(split["topics"]) for split in splits.values()]
    summary = st.columns(3)
    summary[0].metric("Original QA pairs", f'{dataset["records"]:,}')
    summary[1].metric("Shared corpus documents", f'{dataset["documents"]:,}')
    summary[2].metric("Topics in both splits", len(topics[0] & topics[1]),
                      help="Topic-disjoint means each normalized topic belongs to one query split.")
    st.dataframe([{"Query split": label, "Topics": len(split["topics"]),
                   "Queries": split["queries"], "Qrel rows": split["qrels"]}
                  for label, split in splits.items()], hide_index=True)
    st.caption("Both query splits search the same corpus. The split assigns whole topics to development or test.")

    controls = st.columns([1, 2, 3])
    split = controls[0].selectbox("Query split", tuple(splits), key="dataset_split")
    choices = splits[split]["topics"]
    topic = controls[1].selectbox("Topic", tuple(choices), key=f"dataset_topic_{split}")
    records = {row["record"]["id"]: row for row in choices[topic]}
    selected = controls[2].selectbox("Original question", tuple(records),
                                     format_func=lambda key: records[key]["record"]["question"],
                                     key=f"dataset_record_{split}_{topic}")
    item = records[selected]
    original, document, query, evaluation = st.tabs(("Original QA", "Corpus document", "Benchmark query", "Qrel"))
    with original:
        st.markdown(f'**{item["record"]["question"]}**')
        st.write(item["record"]["answer"])
        st.caption(f'Source XML · {item["record"]["source_file"]}')
    with document:
        st.write(item["document"]["text"])
        st.caption("Corpus text contains the topic and answer. This is the text indexed for retrieval.")
    with query:
        st.write(item["query"]["text"])
        st.caption(f'{split} split · Topic {item["query"]["topic"]}')
    with evaluation:
        st.markdown("**Evaluation labels**")
        st.write("A qrel links a benchmark query to a document with a relevance grade. Grade 1 marks a "
                 "recorded relevant source. Other documents may also answer the question.")
        qrels = item["qrels"]
        if qrels:
            linked = [row for row in qrels if row["doc_id"] == item["document"]["id"]]
            st.caption(f"{len(qrels)} label rows for this query · {len(linked)} point to this QA pair’s corpus document.")
        else:
            st.caption("No label is recorded for this query.")
        st.info("Qrels are used for offline evaluation. Live retrieval receives the question text and searches the corpus.")
    with st.expander("Record identifiers and qrel rows"):
        st.code(f'QA pair: {selected}\nCorpus document: {item["document"]["id"]}\n'
                f'Benchmark query: {item["query"]["id"]}', language=None)
        if item["qrels"]:
            st.dataframe(item["qrels"], hide_index=True)
