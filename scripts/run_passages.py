"""Passage-level retrieval experiment (new results only; frozen results are read, never written).

Protocol, fixed before looking at test results:
1. Dev selection: every dev query (602) is ranked with passage sizes 40, 60 and 100 words,
   for both passage modes. The size with the best dev nDCG@10 of passage_hierarchical is chosen.
2. Test: the 100 frozen test IDs are ranked once with the chosen size and compared with the
   frozen bm25 and hierarchical rows of results/final/test100/comparison.csv.
Only BM25 is used here, so the run needs no models and no network.
"""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from evaluation import evaluate
from local_rag import make_context
from passage_retrieval import PassageRetrieval, make_passage_context
from run_bm25 import ROOT, read_jsonl

BASE = ROOT / 'data/benchmark'
FINAL = ROOT / 'results/final'
SIZES = (40, 60, 100)
MODES = ('passage_flat', 'passage_hierarchical')


def qrels(split):
    values = {}
    with (BASE / f'qrels_{split}.tsv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if int(r['relevance']) > 0:
                values.setdefault(r['query_id'], set()).add(r['doc_id'])
    return values


def run(retriever, mode, queries, relevant, corpus_ids, by_id):
    rankings, times, passage_chars, document_chars, best_in_relevant = {}, [], [], [], 0
    for q in queries:
        t = time.perf_counter()
        result = retriever.search(q['text'], mode)
        times.append((time.perf_counter() - t) * 1000)
        rankings[q['id']] = [(r['doc_id'], r['score']) for r in result['results']]
        passage_chars.append(sum(len(e['text']) for e in make_passage_context(result)))
        document_chars.append(sum(len(e['text']) for e in make_context(result, by_id)))
        top = result['passages'][:1]
        best_in_relevant += bool(top and top[0]['doc_id'] in relevant[q['id']])
    aggregate, per_query = evaluate(rankings, queries, relevant, corpus_ids)
    ordered = sorted(times)
    row = {'mode': mode, 'max_words': retriever.max_words, 'queries': len(queries),
           **{f'{m}@{k}': v for k, values in aggregate.items() for m, v in values.items()},
           'top_passage_from_relevant_doc': best_in_relevant / len(queries),
           'mean_context_chars_top3_passages': statistics.mean(passage_chars),
           'mean_context_chars_top3_documents': statistics.mean(document_chars),
           'mean_ms': statistics.mean(times), 'p50_ms': statistics.median(times),
           'p95_ms': ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]}
    return row, rankings, per_query


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, default=ROOT / 'results/passage_level')
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(FINAL.resolve()):
        raise SystemExit('Refusing to write inside frozen results/final')
    args.output.mkdir(parents=True, exist_ok=True)
    documents = read_jsonl(BASE / 'corpus.jsonl')
    by_id = {d['id']: d for d in documents}
    corpus_ids = set(by_id)
    retrievers = {size: PassageRetrieval(documents, size) for size in SIZES}

    dev = read_jsonl(BASE / 'queries_dev.jsonl')
    dev_rows = [run(retrievers[s], m, dev, qrels('dev'), corpus_ids, by_id)[0] for s in SIZES for m in MODES]
    write_csv(args.output / 'dev602_sizes.csv', dev_rows)
    chosen = max((r for r in dev_rows if r['mode'] == 'passage_hierarchical'),
                 key=lambda r: (r['ndcg@10'], -r['max_words']))['max_words']

    ids = json.loads((FINAL / 'test_selected_ids.json').read_text(encoding='utf-8'))['ids']
    test_by_id = {q['id']: q for q in read_jsonl(BASE / 'queries_test.jsonl')}
    test = [test_by_id[i] for i in ids]
    test_rows = []
    for mode in MODES:
        row, rankings, per_query = run(retrievers[chosen], mode, test, qrels('test'), corpus_ids, by_id)
        test_rows.append(row)
        with (args.output / f'test100_{mode}_rankings.json').open('w', encoding='utf-8') as f:
            json.dump({'max_words': chosen, 'rankings_top10': {k: v[:10] for k, v in rankings.items()},
                       'per_query': per_query}, f, indent=1)
    write_csv(args.output / 'test100_passages.csv', test_rows)
    (args.output / 'protocol.json').write_text(json.dumps({
        'sizes_tried_on_dev': SIZES, 'selection_rule': 'best dev602 nDCG@10 of passage_hierarchical',
        'chosen_max_words': chosen, 'topic_k': 5, 'candidate_k': 50, 'evidence_k': 3,
        'document_score': 'MaxP (score of best passage)', 'retriever': 'BM25 k1=1.5 b=0.75',
        'test_ids': 'results/final/test_selected_ids.json',
        'compare_with': 'results/final/test100/comparison.csv (bm25, hierarchical)',
        'timing_note': 'Latency measured on the machine that ran this script.'}, indent=2), encoding='utf-8')
    print('chosen max_words:', chosen)
    for r in dev_rows + test_rows:
        print(r['queries'], r['mode'], r['max_words'], 'R@1=%.3f R@5=%.3f nDCG@10=%.3f ctx=%d/%d ms=%.1f' % (
            r['recall@1'], r['recall@5'], r['ndcg@10'], r['mean_context_chars_top3_passages'],
            r['mean_context_chars_top3_documents'], r['mean_ms']))


if __name__ == '__main__':
    main()
