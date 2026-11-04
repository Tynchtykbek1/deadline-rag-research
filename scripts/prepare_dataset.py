
from pathlib import Path
import xml.etree.ElementTree as ET
import json
import random

SOURCE_DIR = Path("data/MedQuAD/3_GHR_QA")
OUTPUT_FILE = Path("data/processed/ghr_3000_qa.jsonl")
SAMPLE_SIZE = 3000
SEED = 42

records = []
seen = set()

for xml_file in sorted(SOURCE_DIR.glob("*.xml")):
    root = ET.parse(xml_file).getroot()
    topic = (root.findtext("Focus") or "").strip()

    for index, qa in enumerate(
        root.findall("./QAPairs/QAPair"), start=1
    ):
        question = (qa.findtext("Question") or "").strip()
        answer = (qa.findtext("Answer") or "").strip()

        if not question or not answer:
            continue

        key = (question.casefold(), answer.casefold())

        if key in seen:
            continue

        seen.add(key)

        records.append({
            "id": f"{xml_file.stem}-{index}",
            "topic": topic,
            "question": question,
            "answer": answer,
            "source_file": xml_file.name,
        })

if len(records) < SAMPLE_SIZE:
    raise ValueError("Not enough valid QA pairs")

random.Random(SEED).shuffle(records)
selected = records[:SAMPLE_SIZE]

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_FILE.open("w", encoding="utf-8") as f:
    for record in selected:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Unique QA pairs: {len(records)}")
print(f"Selected QA pairs: {len(selected)}")
print(f"Saved to: {OUTPUT_FILE}")
print(f"First topic: {selected[0]['topic']}")
