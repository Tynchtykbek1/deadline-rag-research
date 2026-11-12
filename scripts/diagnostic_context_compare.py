"""Compare two RAG context budgets on one local Ollama question."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

from local_rag import OllamaLocal, answer_schema, citation_map, generate, make_context
from run_bm25 import ROOT, read_jsonl
from local_rag import LocalRetrieval


MODEL = "qwen2.5:1.5b"
QUERY_ID = "q_0000001-1"
THREADS = 4
CONDITIONS = (3000, 1200)
REPETITIONS = 2
REQUEST_TIMEOUT_S = 600


def atomic_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_request():
    corpus = read_jsonl(ROOT / "data" / "benchmark" / "corpus.jsonl")
    queries = {q["id"]: q for q in read_jsonl(ROOT / "data" / "benchmark" / "queries_dev.jsonl")}
    query = queries[QUERY_ID]
    engine = LocalRetrieval(corpus)
    retrieval = engine.search(query["text"], mode="flat", candidate_k=50)
    return query, retrieval, engine.by_id


def warm(client):
    response = client.request(
        "/api/generate",
        {
            "model": client.model,
            "prompt": "Say OK.",
            "stream": True,
            "keep_alive": "5m",
            "options": {**client.options, "num_predict": 1},
        },
        end=time.perf_counter() + REQUEST_TIMEOUT_S,
    )
    if response.get("done") is not True:
        raise RuntimeError(f"Warmup did not complete: {response}")
    return {k: v for k, v in response.items() if k not in ("response", "context", "thinking")}


def limited_context(retrieval, by_id, context_limit):
    full = make_context(retrieval, by_id, evidence_k=3, context_chars=3000)
    if context_limit >= 3000:
        return full
    per_item = context_limit // len(full)
    remaining = context_limit
    evidence = []
    for index, item in enumerate(full):
        allowance = per_item if index < len(full) - 1 else remaining
        text = item["text"][:allowance]
        remaining -= len(text)
        document_length = len(by_id[item["doc_id"]]["text"])
        evidence.append({**item, "text": text, "characters_omitted": document_length - len(text)})
    return evidence


def run_condition(condition, repetition, sequence, query, retrieval, by_id, output):
    evidence = limited_context(retrieval, by_id, condition)
    client = OllamaLocal(
        model=MODEL,
        connect_timeout=2.0,
        read_timeout=REQUEST_TIMEOUT_S,
        num_predict=384,
        pending_dir=str(output / "pending"),
    )
    client.options["num_thread"] = THREADS
    if not client.model_identity.get("available"):
        raise RuntimeError(f"Local model weights are unavailable: {client.model_identity}")
    warm_metrics = warm(client)
    snapshot = {
        "retrieval": retrieval,
        "evidence": evidence,
        "evidence_ids": [item["doc_id"] for item in evidence],
    }
    result = generate(snapshot, query["text"], client, time.perf_counter() + REQUEST_TIMEOUT_S)
    prompt = result.get("prompt", "")
    schema = result.get("response_schema", answer_schema(citation_map(evidence)))
    metrics = result.get("ollama_metrics", {})
    record = {
        "repetition": repetition,
        "sequence": sequence,
        "context_limit": condition,
        "model": MODEL,
        "query_id": query["id"],
        "question": query["text"],
        "retrieval": retrieval,
        "evidence": evidence,
        "evidence_ids": [item["doc_id"] for item in evidence],
        "context_characters_used": sum(len(item["text"]) for item in evidence),
        "context_characters_omitted": sum(item["characters_omitted"] for item in evidence),
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "response_schema": schema,
        "response_schema_sha256": hashlib.sha256(
            json.dumps(schema, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "generation_settings": result.get("generation_settings"),
        "warm_metrics": warm_metrics,
        "status": result.get("status"),
        "output_type": result.get("output_type"),
        "structural_validation": {
            "valid": result.get("valid"),
            "status": result.get("status"),
            "validation_error": result.get("validation_error"),
        },
        "source_citations": result.get("citations", []),
        "answer": result.get("answer"),
        "raw_output": result.get("raw_output"),
        "ollama_metrics": {
            key: metrics.get(key)
            for key in (
                "prompt_eval_count",
                "prompt_eval_cached_count",
                "prompt_eval_duration",
                "eval_duration",
                "eval_count",
                "total_duration",
                "load_duration",
            )
        },
        "generation_ms": result.get("generation_ms"),
    }
    atomic_json(output / f"rep{repetition}_{condition}.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "context_compare_diagnostic",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    args.output.mkdir(parents=True)

    query, retrieval, by_id = load_request()
    records = []
    orders = ((3000, 1200), (1200, 3000))
    for repetition, order in enumerate(orders, 1):
        for sequence, condition in enumerate(order, 1):
            records.append(
                run_condition(
                    condition,
                    repetition,
                    sequence,
                    query,
                    retrieval,
                    by_id,
                    args.output,
                )
            )

    by_repetition = {r: [x for x in records if x["repetition"] == r] for r in (1, 2)}
    rows = []
    for record in records:
        metrics = record["ollama_metrics"]
        pair = by_repetition[record["repetition"]]
        reuse_classes = {x["ollama_metrics"]["prompt_eval_cached_count"] > 0 for x in pair}
        record["cache_state_unequal_in_pair"] = len(reuse_classes) > 1
        rows.append(
            {
                "repetition": record["repetition"],
                "sequence": record["sequence"],
                "context_limit": record["context_limit"],
                "prompt_sha256": record["prompt_sha256"],
                "prompt_eval_count": metrics["prompt_eval_count"],
                "prompt_eval_cached_count": metrics["prompt_eval_cached_count"],
                "prompt_eval_duration_ms": metrics["prompt_eval_duration"] / 1e6,
                "eval_duration_ms": metrics["eval_duration"] / 1e6,
                "total_duration_ms": metrics["total_duration"] / 1e6,
                "output_tokens": metrics["eval_count"],
                "structurally_valid": record["structural_validation"]["valid"],
                "source_citations": "|".join(record["source_citations"]),
                "context_omitted_chars": record["context_characters_omitted"],
                "cache_state_unequal_in_pair": record["cache_state_unequal_in_pair"],
            }
        )
    with (args.output / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(
        args.output / "manifest.json",
        {
            "model": MODEL,
            "query_id": QUERY_ID,
            "num_thread": THREADS,
            "context_limits": CONDITIONS,
            "orders": orders,
            "repetitions": REPETITIONS,
            "cache_flag_definition": "true when one condition reused prompt cache and the other did not",
        },
    )
    print("rep seq context prompt_ms cached eval_ms output valid cache_unequal")
    for row in rows:
        print(
            f"{row['repetition']:>3} {row['sequence']:>3} {row['context_limit']:>7} "
            f"{row['prompt_eval_duration_ms']:>9.1f} {row['prompt_eval_cached_count']:>6} "
            f"{row['eval_duration_ms']:>8.1f} {row['output_tokens']:>6} "
            f"{str(row['structurally_valid']):>5} {str(row['cache_state_unequal_in_pair']):>13}"
        )
    print(f"Saved diagnostic results to: {args.output}")


if __name__ == "__main__":
    main()
