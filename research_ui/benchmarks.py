"""Read-only views of the audited benchmark tables."""

import csv
from pathlib import Path

from research_ui.live import ROOT, read_json

METRICS = {"Precision": "precision", "Recall": "recall", "nDCG": "ndcg"}
K_VALUES = (1, 5, 10)
METHODS = {
    "bm25": "Flat BM25", "flat": "Flat BM25", "dense": "Dense",
    "hybrid": "Hybrid RRF", "reranked": "Cross-encoder reranked",
    "hierarchical": "Hierarchical BM25",
}
RETRIEVAL = {
    "Held-out test · 100 queries": "results/final/retrieval_test100.csv",
    "Development · 602 queries": "results/final/retrieval_dev602.csv",
    "Hierarchy study · 30 dev queries": "results/final/hierarchy_dev30.csv",
}
COLD = "results/final/deadlines.csv"
WARM = "results/paired_warm_local/summary.csv"
WARM_DETAILS = "results/paired_warm_local/details.json"
OUTPUTS = {"answer": "Generated answer", "evidence": "Evidence only", "fallback": "Fallback"}
WARM_MODES = {"A": "A · Hybrid RRF", "B": "B · Hybrid RRF + reranking"}


def _read_csv(path, conversions):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = conversions.keys() - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}")
        rows = []
        for line, row in enumerate(reader, 2):
            try:
                rows.append({**row, **{key: convert(row[key]) for key, convert in conversions.items()}})
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"Invalid record in {path.name}, line {line}: {exc}") from exc
    if not rows:
        raise ValueError(f"{path.name} is empty")
    return rows


def _boolean(value):
    return {"true": True, "false": False}[value.lower()]


def _optional_float(value):
    return float(value) if value else None


def load_retrieval(study, root=ROOT):
    path = Path(root) / RETRIEVAL[study]
    metrics = {f"{metric}@{k}": float for metric in METRICS.values() for k in K_VALUES}
    extra = {"mean_eligible_documents": float} if study.startswith("Hierarchy") else {}
    return _read_csv(path, {"method": METHODS.__getitem__, "mean_ms": float, "p50_ms": float,
                            "p95_ms": float, **metrics, **extra})


def load_cold(root=ROOT):
    return _read_csv(Path(root) / COLD, {
        "query_id": str, "deadline_s": int, "deadline_met": _boolean,
        "output_type": OUTPUTS.__getitem__, "first_evidence_ms": _optional_float,
        "internal_return_ms": float, "internal_overshoot_ms": float,
        "publication_ms": float, "publication_overshoot_ms": float,
    })


def load_warm(root=ROOT):
    return _read_csv(Path(root) / WARM, {
        "mode": WARM_MODES.__getitem__, "deadline_s": int, "n": int, "late": int,
        "answer": int, "sources_only": int, "error": int, "mean_publication_ms": _optional_float,
    })


def load_warm_timings(root=ROOT):
    path = Path(root) / WARM_DETAILS
    if not path.exists():
        return []
    return [
        {"query_id": row["query_id"], "deadline_s": row["deadline_s"], "mode": WARM_MODES[row["mode"]],
         "publication_ms": row["publication_ms"], "publication_overshoot_ms": row["overshoot_ms"],
         "internal_return_ms": row["result"].get("actual_return_ms"),
         "internal_overshoot_ms": row["result"].get("overshoot_ms"),
         "first_evidence_ms": row["result"].get("time_to_first_evidence_ms")}
        for row in read_json(path)["trials"] if row["deadline_s"] is not None
    ]
