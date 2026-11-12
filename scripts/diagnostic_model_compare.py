"""Compare two local Ollama models on one real MedQuAD RAG request."""
import argparse
import csv
import json
import time
from pathlib import Path

from local_rag import LocalRetrieval, OllamaLocal, generate, make_context
from run_bm25 import ROOT, read_jsonl


COMPARISONS = {
    "models": (("qwen2.5-coder:3b", 2), ("qwen2.5:1.5b", 2)),
    "threads": (("qwen2.5:1.5b", 2), ("qwen2.5:1.5b", 4)),
}
QUERY_ID = "q_0000001-1"
REQUEST_TIMEOUT_S = 600


def atomic_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_request():
    corpus = read_jsonl(ROOT / "data" / "benchmark" / "corpus.jsonl")
    queries = {q["id"]: q for q in read_jsonl(ROOT / "data" / "benchmark" / "queries_dev.jsonl")}
    query = queries[QUERY_ID]
    engine = LocalRetrieval(corpus)
    retrieval = engine.search(query["text"], mode="flat", candidate_k=50)
    evidence = make_context(retrieval, engine.by_id, evidence_k=3, context_chars=3000)
    return query, retrieval, evidence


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
        raise RuntimeError(f"Warmup did not complete for {client.model}: {response}")
    return {k: v for k, v in response.items() if k not in ("response", "context", "thinking")}


def run_model(model, num_thread, query, retrieval, evidence, output):
    client = OllamaLocal(
        model=model,
        connect_timeout=2.0,
        read_timeout=REQUEST_TIMEOUT_S,
        num_predict=384,
        pending_dir=str(output / "pending"),
    )
    client.options["num_thread"] = num_thread
    if not client.model_identity.get("available"):
        raise RuntimeError(f"Local model weights are unavailable for {model}: {client.model_identity}")

    warm_metrics = warm(client)
    snapshot = {
        "retrieval": retrieval,
        "evidence": evidence,
        "evidence_ids": [item["doc_id"] for item in evidence],
    }
    result = generate(
        snapshot,
        query["text"],
        client,
        end=time.perf_counter() + REQUEST_TIMEOUT_S,
    )
    metrics = result.get("ollama_metrics", {})
    record = {
        "model": model,
        "num_thread": num_thread,
        "query_id": query["id"],
        "question": query["text"],
        "retrieval": retrieval,
        "evidence": evidence,
        "prompt": result.get("prompt"),
        "response_schema": result.get("response_schema"),
        "generation_settings": result.get("generation_settings"),
        "warm_metrics": warm_metrics,
        "status": result.get("status"),
        "output_type": result.get("output_type"),
        "validation": {
            "valid": result.get("valid"),
            "status": result.get("status"),
            "validation_error": result.get("validation_error"),
            "citations": result.get("citations", []),
        },
        "answer": result.get("answer"),
        "raw_output": result.get("raw_output"),
        "generation_ms": result.get("generation_ms"),
        "ollama_metrics": {
            key: metrics.get(key)
            for key in (
                "load_duration",
                "prompt_eval_duration",
                "eval_duration",
                "total_duration",
                "prompt_eval_count",
                "prompt_eval_cached_count",
                "eval_count",
            )
        },
    }
    atomic_json(output / f"{model.replace(':', '_')}_threads{num_thread}.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "model_compare_diagnostic",
    )
    parser.add_argument("--comparison", choices=tuple(COMPARISONS), default="models")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    args.output.mkdir(parents=True)

    query, retrieval, evidence = load_request()
    records = [
        run_model(model, num_thread, query, retrieval, evidence, args.output)
        for model, num_thread in COMPARISONS[args.comparison]
    ]
    rows = []
    for record in records:
        metrics = record["ollama_metrics"]
        rows.append(
            {
                "model": record["model"],
                "num_thread": record["num_thread"],
                "status": record["status"],
                "valid": record["validation"]["valid"],
                "load_ms": metrics["load_duration"] / 1e6 if metrics["load_duration"] is not None else None,
                "prompt_eval_ms": metrics["prompt_eval_duration"] / 1e6
                if metrics["prompt_eval_duration"] is not None
                else None,
                "eval_ms": metrics["eval_duration"] / 1e6 if metrics["eval_duration"] is not None else None,
                "prompt_tokens": metrics["prompt_eval_count"],
                "output_tokens": metrics["eval_count"],
                "total_ms": metrics["total_duration"] / 1e6 if metrics["total_duration"] is not None else None,
            }
        )
    with (args.output / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("model                         threads  valid  load_ms  prompt_ms  eval_ms  prompt_tok  output_tok  total_ms")
    for row in rows:
        print(
            f"{row['model']:<29} {row['num_thread']:>7} {str(row['valid']):<6} "
            f"{row['load_ms']:>8.1f} {row['prompt_eval_ms']:>10.1f} "
            f"{row['eval_ms']:>8.1f} {row['prompt_tokens']:>11} "
            f"{row['output_tokens']:>11} {row['total_ms']:>9.1f}"
        )
    print(f"Saved diagnostic results to: {args.output}")


if __name__ == "__main__":
    main()
