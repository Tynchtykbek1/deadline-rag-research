
import json
import re
from pathlib import Path
from collections import Counter
from statistics import median

DATA_FILE = Path("data/processed/ghr_3000_qa.jsonl")

with DATA_FILE.open(encoding="utf-8") as f:
    records = [json.loads(line) for line in f]

def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()

ids = [r["id"] for r in records]
questions = [normalize(r["question"]) for r in records]
answers = [normalize(r["answer"]) for r in records]

question_counts = Counter(questions)
answer_counts = Counter(answers)
lengths = [len(a) for a in answers]

print("=== Dataset Quality Audit ===")
print("Total records:", len(records))
print("Unique IDs:", len(set(ids)))
print("Unique questions:", len(question_counts))
print("Unique answers:", len(answer_counts))
print("Unique topics:", len(set(r["topic"] for r in records)))

print("Repeated question groups:",
      sum(c > 1 for c in question_counts.values()))
print("Repeated answer groups:",
      sum(c > 1 for c in answer_counts.values()))

print("Median answer length:", median(lengths))
print("Min answer length:", min(lengths))
print("Max answer length:", max(lengths))

print("\n=== Sample ===")
sample = records[0]
print("ID:", sample["id"])
print("Topic:", sample["topic"])
print("Question:", sample["question"])
print("Answer preview:", sample["answer"][:200])
