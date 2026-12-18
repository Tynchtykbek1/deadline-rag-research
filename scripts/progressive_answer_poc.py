"""Progressive extractive-answer proof of concept for three MedQuAD questions."""
import argparse
import math
import re
import time
from pathlib import Path

from deadline_rag import DeadlineService
from local_rag import OllamaLocal, generate
from rag_cli import atomic_json
from run_bm25 import ROOT, read_jsonl, tokenize


QUESTION_POSITIONS = (0, 200, 400)
DEFAULT_MODEL = "qwen2.5:1.5b"
STOPWORDS = {
    "a", "an", "and", "are", "does", "how", "is", "of", "the", "what",
    "which", "with",
}
INTENT_CUES = {
    "definition": (
        "is a ", "is an ", "is the ", "refers to ", "defined as ",
        "characterized by ",
    ),
    "cause": (
        "caused by ", "cause ", "causes ", "due to ", "result from ",
        "mutation", "gene ", "defect ",
    ),
    "symptoms": (
        "symptoms", "signs ", "features ", "include ", "people with ",
        "patients with ", "may have ",
    ),
    "inheritance": (
        "inherited", "autosomal ", "x-linked", "dominant", "recessive",
        "passed down", "family history", "runs in families",
    ),
}
RESOURCE_MARKERS = (
    "for more information", "resources", "references", "see also",
    "clinical trials", "visit ", "http://", "https://",
)
PREVALENCE_MARKERS = ("prevalence", "incidence", "frequency", "rare disorder")


def sentence_candidates(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\r?\n+", text) if s.strip()]


def question_intent(query):
    terms = set(tokenize(query))
    if terms & {"inheritance", "inherited", "hereditary"}:
        return "inheritance"
    if terms & {"symptom", "symptoms", "sign", "signs", "feature", "features"}:
        return "symptoms"
    if terms & {"cause", "causes", "caused", "etiology", "why"}:
        return "cause"
    return "definition"


def _is_rejected_sentence(sentence, intent):
    lowered = sentence.casefold()
    words = tokenize(sentence)
    return (
        len(words) < 8
        or not re.search(r"[.!?]$", sentence)
        or sentence.endswith(":")
        or any(marker in lowered for marker in RESOURCE_MARKERS)
        or (intent == "definition" and any(marker in lowered for marker in PREVALENCE_MARKERS))
        or lowered.startswith(("references ", "resources ", "see also "))
        or sentence.count(",") >= 5
    )


def _cue_score(sentence, intent):
    lowered = sentence.casefold()
    return sum(marker in lowered for marker in INTENT_CUES[intent])


def extractive_candidate(query, evidence):
    intent = question_intent(query)
    query_terms = set(tokenize(query)) - STOPWORDS
    best = None
    for evidence_item in evidence:
        for sentence in sentence_candidates(evidence_item["text"]):
            if _is_rejected_sentence(sentence, intent):
                continue
            terms = set(tokenize(sentence))
            relevance = len(query_terms & terms)
            cue_score = _cue_score(sentence, intent)
            if relevance == 0 or cue_score == 0:
                continue
            score = (cue_score * 10 + relevance, cue_score, relevance, -len(sentence))
            if best is None or score > best[0]:
                best = (score, sentence, evidence_item["doc_id"])
    if best is None or best[0][0] < 12:
        return None
    return {
        "text": best[1],
        "source_id": best[2],
        "intent": intent,
        "score": best[0][0],
        "exact_evidence_match": True,
        "usefulness_review": None,
        "review_notes": None,
    }


def load_inputs():
    base = ROOT / "data" / "benchmark"
    documents = sorted(read_jsonl(base / "corpus.jsonl"), key=lambda item: item["id"])
    queries = sorted(read_jsonl(base / "queries_dev.jsonl"), key=lambda item: item["id"])
    selected = [queries[position] for position in QUESTION_POSITIONS]
    return documents, selected


def run_one(service, query, budget, with_ollama, model):
    started = time.perf_counter()
    retrieval_result = service.request(
        query["text"],
        budget,
        pipeline="flat",
        generate_answer=False,
    )
    evidence = retrieval_result.get("evidence", [])
    candidate = extractive_candidate(query["text"], evidence)
    candidate_at = time.perf_counter()
    publication = {
        "query_id": query["id"],
        "question": query["text"],
        "output_type": "extractive_candidate" if candidate else "sources_only",
        "candidate": candidate,
        "evidence_ids": [item["doc_id"] for item in evidence],
        "time_to_first_candidate_ms": (
            (candidate_at - started) * 1000 if candidate else None
        ),
        "candidate_stage_ready_ms": (candidate_at - started) * 1000,
        "manual_usefulness": None,
        "manual_citation_support": None,
        "manual_notes": None,
        "retrieval": retrieval_result,
    }

    if with_ollama and candidate and candidate_at < started + budget:
        client = OllamaLocal(model=model, num_predict=384, read_timeout=max(15.0, budget))
        snapshot = {
            "retrieval": retrieval_result["retrieval"],
            "evidence": evidence,
            "evidence_ids": [item["doc_id"] for item in evidence],
        }
        generated = generate(snapshot, query["text"], client, started + budget)
        publication["llm"] = {
            "status": generated.get("status"),
            "output_type": generated.get("output_type"),
            "answer": generated.get("answer"),
            "citations": generated.get("citations", []),
            "generation_ms": generated.get("generation_ms"),
            "ollama_metrics": generated.get("ollama_metrics"),
            "completed": generated.get("output_type") == "answer",
        }
        if publication["llm"]["completed"]:
            publication["output_type"] = "answer"
    else:
        publication["llm"] = {
            "status": "not_run",
            "output_type": "not_run",
            "completed": False,
        }
    return publication


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=float, default=10.0)
    parser.add_argument("--with-ollama", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    if not math.isfinite(args.budget) or args.budget < 0.02:
        parser.error("--budget must be finite and at least 0.02 seconds")
    args.output.mkdir(parents=True)

    documents, queries = load_inputs()
    settings = {
        "evidence_k": 3,
        "context_chars": 3000,
        "topic_k": 5,
        "candidate_k": 50,
        "ollama": {"model": args.model},
    }
    results = []
    with DeadlineService(documents, settings) as service:
        service.start()
        for query in queries:
            result = run_one(service, query, args.budget, args.with_ollama, args.model)
            results.append(result)
            atomic_json(args.output / f"{query['id']}.json", result)

    atomic_json(
        args.output / "manifest.json",
        {
            "questions": [query["id"] for query in queries],
            "question_positions": QUESTION_POSITIONS,
            "budget_s": args.budget,
            "ollama_enabled": args.with_ollama,
            "model": args.model,
            "extractive_policy": "exact sentence from supplied evidence; no paraphrase",
            "extractor": "intent-aware sentence scoring with conservative threshold",
            "manual_review_required": True,
        },
    )
    print("query_id output_type candidate_ms candidate_stage_ready_ms llm_completed")
    for result in results:
        print(
            f"{result['query_id']} {result['output_type']} "
            f"{result['time_to_first_candidate_ms']!s} "
            f"{result['candidate_stage_ready_ms']:.1f} "
            f"{result['llm']['completed']}"
        )
    print(f"Saved progressive-answer results to: {args.output}")


if __name__ == "__main__":
    main()
