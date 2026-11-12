"""Shared binary, macro-averaged retrieval evaluation (no model dependencies)."""
import csv
import math
from collections import defaultdict
from run_bm25 import KS, metrics, read_jsonl


def load_dev(base):
    documents = read_jsonl(base / 'corpus.jsonl')
    queries = read_jsonl(base / 'queries_dev.jsonl')
    for rows in (documents, queries):
        ids = [r['id'] for r in rows]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError('Empty input or duplicate IDs')
    dids, qids = {d['id'] for d in documents}, {q['id'] for q in queries}
    relevant, seen = defaultdict(set), set()
    with (base / 'qrels_dev.tsv').open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            qid, did = row['query_id'], row['doc_id']
            if qid not in qids or did not in dids or (qid, did) in seen:
                raise ValueError('Unknown qrel ID or duplicate qrel')
            seen.add((qid, did))
            if int(row['relevance']) > 0:
                relevant[qid].add(did)
    if set(relevant) != qids:
        raise ValueError('Each query must have positive qrels')
    return documents, queries, relevant


def evaluate(rankings, queries, relevant, corpus_ids):
    if set(rankings) != {q['id'] for q in queries}:
        raise ValueError('Ranking query IDs do not match evaluated queries')
    rows = []
    for q in queries:
        if any(not math.isfinite(score) for _, score in rankings[q['id']]):
            raise ValueError('Nonfinite ranking score')
        ids = [did for did, _ in rankings[q['id']]]
        if len(set(ids)) != len(ids) or not set(ids) <= corpus_ids:
            raise ValueError('Duplicate ranking entry or unknown document ID')
        rows.append({'query_id': q['id'], **{str(k): metrics(ids, relevant[q['id']], k) for k in KS}})
    aggregate = {str(k): {m: sum(r[str(k)][m] for r in rows) / len(rows)
                          for m in ('precision', 'recall', 'ndcg')} for k in KS}
    return aggregate, rows
