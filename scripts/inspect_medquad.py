
from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET

DATA_DIR = Path("data/MedQuAD")

xml_files = list(DATA_DIR.rglob("*.xml"))

total_questions = 0
valid_pairs = 0
empty_answers = 0
topics = Counter()
parse_errors = 0

for file in xml_files:
    try:
        root = ET.parse(file).getroot()
    except ET.ParseError:
        parse_errors += 1
        continue

    for qa in root.findall(".//QAPair"):
        total_questions += 1

        question = (qa.findtext("Question") or "").strip()
        answer = (qa.findtext("Answer") or "").strip()

        if not answer:
            empty_answers += 1

        if question and answer:
            valid_pairs += 1
            topics[file.parent.name] += 1

print("\n=== MedQuAD Dataset Statistics ===")
print(f"XML files: {len(xml_files)}")
print(f"Total QA pairs: {total_questions}")
print(f"Valid QA pairs: {valid_pairs}")
print(f"Empty answers: {empty_answers}")
print(f"XML parsing errors: {parse_errors}")

print("\n=== Valid pairs by source folder ===")
for topic, count in topics.most_common():
    print(f"{topic}: {count}")
