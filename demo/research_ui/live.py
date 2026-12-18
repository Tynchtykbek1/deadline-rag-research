"""Read dashboard inputs and run the existing CLI in a separate interpreter."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "data" / "benchmark"
MODEL = "qwen2.5-coder:3b"
DEADLINES = (1, 3, 5, 10)
MODES = {
    "Flat BM25": ("retrieve", "flat"),
    "Hierarchical BM25": ("retrieve", "hierarchical"),
    "Standard local RAG": ("rag", "flat"),
    "Progressive deadline-aware RAG": ("deadline", "flat"),
}
EXAMPLE_IDS = ("q_0000001-1", "q_0000412-1", "q_0000756-1")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def examples():
    questions = {row["id"]: row["text"] for row in read_jsonl(BENCHMARK / "queries_dev.jsonl")}
    return {key: questions[key] for key in EXAMPLE_IDS}


def corpus():
    return {doc["id"]: doc for doc in read_jsonl(BENCHMARK / "corpus.jsonl")}


class LiveRunError(RuntimeError):
    pass


def _invoke(command, arguments):
    root = ROOT / ".cache" / "ui-runs"
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=f"{command}-", dir=root))
    output = folder / "cli"
    process = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "rag_cli.py"), command,
         "--model", MODEL, "--output", str(output), *arguments],
        cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    (folder / "stdout.txt").write_text(process.stdout, encoding="utf-8")
    (folder / "stderr.txt").write_text(process.stderr, encoding="utf-8")
    log_path = folder.relative_to(ROOT)
    if process.returncode:
        error = process.stderr.strip().splitlines()
        detail = error[-1] if error else f"CLI exit code {process.returncode}"
        raise LiveRunError(f"{detail} (logs in {log_path})")
    return output, log_path.as_posix()


def probe_ollama(base_url=None):
    arguments = ["--base-url", base_url] if base_url else []
    output, path = _invoke("probe", arguments)
    return read_json(output / "items" / "probe.json")["result"], path


def run_experiment(label, query, deadline=5, *, base_url=None):
    query = query.strip()
    if not query or len(query) > 4000:
        raise ValueError("Enter a question with 1–4000 characters.")
    command, mode = MODES[label]
    arguments = [f"--query={query}", "--mode", mode]
    if command == "deadline":
        if deadline not in DEADLINES:
            raise ValueError("Select a deadline of 1, 3, 5 or 10 seconds.")
        arguments.extend(["--deadline", str(deadline)])
    if base_url:
        arguments.extend(["--base-url", base_url])
    output, path = _invoke(command, arguments)
    early_file = output / "early_evidence.json"
    return {
        "mode": label,
        "query": query,
        "path": path,
        "result": read_json(output / "items" / "request.json")["result"],
        "early": read_json(early_file) if early_file.exists() else None,
    }


def retrieval_snapshots(run):
    """Return only rankings exposed by this CLI run."""
    result, early = run["result"], run["early"]
    if "retrieval" not in result:
        return {"Returned ranking": result}
    snapshots = {}
    if early:
        snapshots["First evidence snapshot"] = early["retrieval"]
    if "mode" in result["retrieval"]:
        snapshots["Returned snapshot"] = result["retrieval"]
    return snapshots


def compare_retrieval(query):
    """Run both lexical modes with the same CLI defaults and query text."""
    return [run_experiment(label, query) for label in ("Flat BM25", "Hierarchical BM25")]


def search_space_reduction(flat_eligible, hierarchical_eligible):
    return 1 - hierarchical_eligible / flat_eligible if flat_eligible else None
