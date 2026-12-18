"""Read-only links between the processed MedQuAD sample and benchmark files."""

import csv
from collections import defaultdict
from pathlib import Path

from research_ui.live import ROOT, read_json, read_jsonl

SPLITS = {"Development": "dev", "Held-out test": "test"}


def manifest_counts(root=ROOT):
    return read_json(Path(root) / "data/benchmark/benchmark_manifest.json")["counts"]


def load_explorer(root=ROOT):
    base = Path(root) / "data"
    records = {row["id"]: row for row in read_jsonl(base / "processed/ghr_3000_qa.jsonl")}
    benchmark = base / "benchmark"
    documents = {row["id"]: row for row in read_jsonl(benchmark / "corpus.jsonl")}
    by_source = {source: row for row in documents.values() for source in row["source_ids"]}
    views = {}
    for label, split in SPLITS.items():
        queries = read_jsonl(benchmark / f"queries_{split}.jsonl")
        with (benchmark / f"qrels_{split}.tsv").open(encoding="utf-8", newline="") as source:
            qrels = defaultdict(list)
            for row in csv.DictReader(source, delimiter="\t"):
                qrels[row["query_id"]].append({**row, "relevance": int(row["relevance"])})
        topics = defaultdict(list)
        for query in queries:
            source_id = query["id"].removeprefix("q_")
            topics[query["topic"]].append({
                "record": records[source_id], "document": by_source[source_id],
                "query": query, "qrels": qrels[query["id"]],
            })
        views[label] = {
            "topics": dict(sorted(topics.items())),
            "queries": len(queries),
            "qrels": sum(map(len, qrels.values())),
        }
    return {"records": len(records), "documents": len(documents), "splits": views}
