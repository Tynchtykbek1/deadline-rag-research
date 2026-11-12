"""Build a deterministic, topic-disjoint retrieval benchmark (standard library)."""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def normalize(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def matches_text_sha256(data, expected):
    """Match exact bytes or the alternate uniform Git checkout line ending."""
    if sha256(data) == expected:
        return True
    lf = data.replace(b'\r\n', b'\n')
    crlf = lf.replace(b'\n', b'\r\n')
    return (data == lf and sha256(crlf) == expected) or (data == crlf and sha256(lf) == expected)


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def build(input_path, output_path):
    raw = input_path.read_bytes()
    records = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    require(len(records) == 3000, "Expected 3000 input records")
    for r in records:
        for field in ("id", "topic", "question", "answer", "source_file"):
            require(isinstance(r.get(field), str) and normalize(r[field]), f"Missing/empty field: {field}")
    require(len({r['id'] for r in records}) == len(records), "Duplicate input IDs")
    require(len({normalize(r['question']) for r in records}) == len(records), "Duplicate normalized questions")

    topics = sorted({normalize(r['topic']) for r in records})
    random.Random(SEED).shuffle(topics)
    dev_topics = set(topics[:len(topics) // 5])
    test_topics = set(topics[len(topics) // 5:])
    require(dev_topics and test_topics and not dev_topics & test_topics, "Invalid topic split")

    documents, keys = {}, {}
    queries = {"dev": [], "test": []}
    qrels = {"dev": [], "test": []}
    answers = {}
    for r in sorted(records, key=lambda row: row['id']):
        topic, answer = normalize(r['topic']), normalize(r['answer'])
        key = json.dumps([topic, answer], ensure_ascii=False)
        doc_id = "d_" + sha256(key.encode('utf-8'))
        require(doc_id not in keys or keys[doc_id] == key, "Document hash collision")
        keys[doc_id] = key
        if doc_id not in documents:
            documents[doc_id] = {
                "id": doc_id, "text": r['topic'].strip() + "\n\n" + r['answer'].strip(),
                "topic": topic, "source_ids": [], "source_files": [],
            }
        documents[doc_id]['source_ids'].append(r['id'])
        documents[doc_id]['source_files'].append(r['source_file'])
        split = 'dev' if topic in dev_topics else 'test'
        query_id = 'q_' + r['id']
        queries[split].append({'id': query_id, 'text': r['question'], 'topic': topic})
        qrels[split].append((query_id, doc_id, 1))
        answers.setdefault(answer, set()).add(split)

    corpus = sorted(documents.values(), key=lambda d: d['id'])
    for d in corpus:
        d['source_files'] = sorted(set(d['source_files']))
    require(len({normalize(d['text']) for d in corpus}) == len(corpus), 'Duplicate normalized documents')
    query_ids = {s: {q['id'] for q in queries[s]} for s in queries}
    require(not query_ids['dev'] & query_ids['test'], 'Query ID overlap')
    require(sum(map(len, queries.values())) == len(records), 'Query coverage mismatch')
    for split in queries:
        require(len(query_ids[split]) == len(queries[split]), 'Duplicate query IDs')
        require({qid for qid, _, _ in qrels[split]} == query_ids[split], 'Missing qrels')
        require(all(did in documents for _, did, _ in qrels[split]), 'Unknown document in qrels')

    files = {'corpus.jsonl': jsonl(corpus)}
    for split in queries:
        files[f'queries_{split}.jsonl'] = jsonl(queries[split])
        files[f'qrels_{split}.tsv'] = ('query_id\tdoc_id\trelevance\n' + ''.join(
            f'{qid}\t{did}\t{rel}\n' for qid, did, rel in qrels[split])).encode('utf-8')
    manifest = {
        'version': 1, 'seed': SEED, 'input_sha256': sha256(raw),
        'rules': {
            'normalization': 'collapse whitespace, strip, casefold',
            'document': 'topic + two newlines + answer; no question field',
            'deduplication': 'normalized (topic, answer)',
            'split': 'sorted normalized topics; Random(42).shuffle; floor(20%) dev, rest test',
            'qrels': 'binary relevance for original answer document only',
            'corpus': 'shared across dev and test',
        },
        'counts': {'records': len(records), 'documents': len(corpus), 'topics': len(topics),
                   'dev_topics': len(dev_topics), 'test_topics': len(test_topics),
                   'dev_queries': len(queries['dev']), 'test_queries': len(queries['test']),
                   'topic_overlap': len(dev_topics & test_topics),
                   'answer_templates_shared_across_splits': sum(len(s) > 1 for s in answers.values())},
        'output_sha256': {name: sha256(data) for name, data in sorted(files.items())},
        'limitations': [
            'Qrels are incomplete: other documents may also answer a question.',
            'Identical answer templates may occur across topic splits.',
            'Topic labels are not guaranteed to separate aliases or related diseases.',
            'Topic titles aid lexical matching; this is not a medical diagnosis evaluation.',
        ],
    }
    files['benchmark_manifest.json'] = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode('utf-8')
    output_path.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (output_path / name).write_bytes(data)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'data/processed/ghr_3000_qa.jsonl')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/benchmark')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('--output already exists; choose a new benchmark directory')
    result = build(args.input, args.output)
    print(json.dumps(result['counts'], indent=2))
    print('Saved to:', args.output)


if __name__ == '__main__':
    main()
