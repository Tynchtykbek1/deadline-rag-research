"""BM25 (positive Robertson IDF), fixed defaults, binary retrieval evaluation."""
import argparse
import collections
import csv
import hashlib
import json
import math
import platform
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KS = (1, 5, 10)


def tokenize(text):
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


class BM25:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.ids = [d['id'] for d in documents]
        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError('Corpus must be nonempty with unique IDs')
        self.lengths, self.postings = [], collections.defaultdict(list)
        for i, doc in enumerate(documents):
            counts = collections.Counter(tokenize(doc['text']))
            self.lengths.append(sum(counts.values()))
            for term, frequency in counts.items():
                self.postings[term].append((i, frequency))
        self.average_length = sum(self.lengths) / len(self.ids)
        if self.average_length == 0:
            raise ValueError('Corpus has no tokens')
        self.idf = {term: math.log(1 + (len(self.ids) - len(items) + 0.5) / (len(items) + 0.5))
                    for term, items in self.postings.items()}

    def search(self, question, k=10):
        scores = [0.0] * len(self.ids)
        # Query term frequency is deliberately ignored for this baseline.
        for term in sorted(set(tokenize(question))):
            for i, frequency in self.postings.get(term, ()):
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average_length)
                scores[i] += self.idf[term] * frequency * (self.k1 + 1) / (frequency + norm)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.ids[i]))[:k]
        return [(self.ids[i], scores[i]) for i in order]


def metrics(ranked_ids, relevant, k):
    if not relevant:
        raise ValueError('Each query must have a positive qrel')
    hits = [int(doc_id in relevant) for doc_id in ranked_ids[:k]]
    dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    return {'precision': sum(hits) / k, 'recall': sum(hits) / len(relevant), 'ndcg': dcg / ideal}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['dev', 'test'], default='dev')
    parser.add_argument('--output', type=Path, help='Separate experiment directory (must not exist)')
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error('--output already exists; choose a new experiment directory')
    base = ROOT / 'data/benchmark'
    paths = [base / 'corpus.jsonl', base / f'queries_{args.split}.jsonl', base / f'qrels_{args.split}.tsv']
    documents, queries = read_jsonl(paths[0]), read_jsonl(paths[1])
    if not queries or len({q['id'] for q in queries}) != len(queries):
        raise ValueError('Queries must be nonempty with unique IDs')
    relevant = collections.defaultdict(set)
    with paths[2].open(encoding='utf-8', newline='') as file:
        for row in csv.DictReader(file, delimiter='\t'):
            if int(row['relevance']) > 0:
                relevant[row['query_id']].add(row['doc_id'])
    if set(relevant) != {q['id'] for q in queries}:
        raise ValueError('Query IDs and positive qrel IDs must match')
    corpus_ids = {d['id'] for d in documents}
    if any(not ids <= corpus_ids for ids in relevant.values()):
        raise ValueError('Qrel references an unknown document')
    started = time.perf_counter()
    model = BM25(documents)
    index_seconds = time.perf_counter() - started
    totals = {k: collections.Counter() for k in KS}
    runs, per_query, latencies = [], [], []
    for q in queries:
        started = time.perf_counter()
        ranked = model.search(q['text'], max(KS))
        latencies.append((time.perf_counter() - started) * 1000)
        ids = [doc_id for doc_id, _ in ranked]
        result = {'query_id': q['id']}
        for k in KS:
            values = metrics(ids, relevant[q['id']], k)
            totals[k].update(values)
            result[str(k)] = values
        per_query.append(result)
        runs.append({'query_id': q['id'], 'results': [
            {'doc_id': did, 'rank': rank, 'score': score}
            for rank, (did, score) in enumerate(ranked, 1)]})
    report = {
        'split': args.split, 'queries': len(queries), 'documents': len(documents),
        'config': {'k1': 1.5, 'b': 0.75, 'idf': 'log(1 + (N-df+0.5)/(df+0.5))',
                   'tokenizer': 'Unicode word tokens; casefold; no stemming or stopword removal',
                   'query_tf': 'unique query terms', 'tie_break': 'ascending doc_id; zero scores included'},
        'metrics': {str(k): {name: total / len(queries) for name, total in totals[k].items()} for k in KS},
        'timing': {'index_seconds': index_seconds, 'mean_search_ms': sum(latencies) / len(latencies),
                   'p50_search_ms': sorted(latencies)[len(latencies) // 2],
                   'p95_search_ms': sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1],
                   'scope': 'search including tokenization and sorting; excludes file I/O and evaluation; no warmup'},
        'input_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'environment': {'python': platform.python_version(), 'platform': platform.platform()},
        'limitations': 'Incomplete reference-answer qrels; metrics do not measure full relevance or answer generation.',
    }
    output = args.output or ROOT / 'results' / f'bm25_{args.split}'
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [('rankings', runs), ('per_query', per_query)]:
        (output / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report['metrics'], indent=2))
    print('Saved to:', output)


if __name__ == '__main__':
    main()
