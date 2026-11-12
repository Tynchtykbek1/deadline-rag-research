"""Recompute saved test100 results and check benchmark integrity without models."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from build_benchmark import build, matches_text_sha256, require
from compare_retrieval import latency_summary
from evaluation import evaluate, load_dev
from final_eval import BASE, FINAL, METHODS, load, qrels, selected_ids
from local_rag import LocalRetrieval
from retrieval_utils import rrf
from run_bm25 import BM25, ROOT, read_jsonl


def verified_result(path, freeze_bytes):
    checkpoint = load(path)
    require(matches_text_sha256(freeze_bytes, checkpoint['freeze_sha256']),
            f'Freeze hash mismatch in {path.name}')
    payload = checkpoint['result']
    payload_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    require(payload_hash == checkpoint['result_sha256'], f'Payload hash mismatch in {path.name}')
    return payload


def verify(replay_lexical):
    freeze_bytes = (FINAL / 'freeze.json').read_bytes()
    frozen = json.loads(freeze_bytes)
    for name, expected in frozen['input_sha256'].items():
        path = ROOT / name.replace('\\', '/')
        require(matches_text_sha256(path.read_bytes(), expected), f'Input hash mismatch: {name}')
    require(tuple(frozen['methods']) == METHODS, 'Unexpected test100 method list')
    manifest = load(BASE / 'benchmark_manifest.json')
    with TemporaryDirectory() as folder:
        rebuilt = build(ROOT / 'data/processed/ghr_3000_qa.jsonl', Path(folder))
    for key in ('counts', 'rules', 'output_sha256'):
        require(rebuilt[key] == manifest[key], f'Benchmark reconstruction differs: {key}')

    documents, dev_queries, _ = load_dev(BASE)
    test_queries = read_jsonl(BASE / 'queries_test.jsonl')
    test_by_id = {q['id']: q for q in test_queries}
    for split, queries, count_key, seed_key in (
        ('test', test_queries, 'test_count', 'test_seed'),
        ('dev', dev_queries, 'study_count', 'study_seed'),
    ):
        selection = load(FINAL / f'{split}_selected_ids.json')
        require(matches_text_sha256(freeze_bytes, selection['freeze_sha256']),
                f'Selection freeze hash mismatch: {split}')
        require(selection['seed'] == frozen[seed_key], f'Selection seed mismatch: {split}')
        expected = selected_ids([q['id'] for q in queries], frozen[count_key], frozen[seed_key])
        require(selection['ids'] == expected, f'Selection differs: {split}')

    test_ids = load(FINAL / 'test_selected_ids.json')['ids']
    study_ids = load(FINAL / 'dev_selected_ids.json')['ids']
    selected_queries = [test_by_id[qid] for qid in test_ids]
    positives = qrels('test')
    corpus_ids = {d['id'] for d in documents}
    test_root = FINAL / 'test100'
    tables = []
    for path in (test_root / 'comparison.csv', FINAL / 'retrieval_test100.csv'):
        with path.open(newline='', encoding='utf-8') as file:
            rows = list(csv.DictReader(file))
        require(tuple(r['method'] for r in rows) == METHODS, f'Method list differs in {path.name}')
        tables.append({r['method']: r for r in rows})

    rankings = {}
    for method in METHODS:
        folder = test_root / method
        require({p.stem for p in folder.glob('q_*.json')} == set(test_ids), f'Query file set differs: {method}')
        rankings[method] = {}
        times = []
        for qid in test_ids:
            row = verified_result(folder / f'{qid}.json', freeze_bytes)
            require(row['query_id'] == qid, f'Unexpected query ID: {method}/{qid}')
            ranking = [tuple(item) for item in row['ranking']]
            require(ranking == sorted(ranking, key=lambda item: (-item[1], item[0])),
                    f'Ranking order differs: {method}/{qid}')
            require(math.isfinite(row['online_ms']) and row['online_ms'] >= 0,
                    f'Invalid latency: {method}/{qid}')
            rankings[method][qid] = ranking
            times.append(row['online_ms'])
        metrics, per_query = evaluate(rankings[method], selected_queries, positives, corpus_ids)
        saved = verified_result(folder / 'evaluation.json', freeze_bytes)
        require(saved['per_query'] == per_query, f'Per-query evaluation differs: {method}')
        require(all(math.isclose(saved['metrics'][k][metric], score, rel_tol=1e-12, abs_tol=1e-12)
                    for k, values in metrics.items() for metric, score in values.items()),
                f'Aggregate evaluation differs: {method}')
        summary = {f'{metric}@{k}': score for k, values in metrics.items() for metric, score in values.items()}
        summary.update(queries=len(test_ids), **latency_summary(times))
        for table in tables:
            require(all(math.isclose(float(table[method][key]), value, rel_tol=1e-12, abs_tol=1e-12)
                        for key, value in summary.items()), f'CSV summary differs: {method}')
        print(f"{method:12} R@1 {summary['recall@1']:.2f}  R@10 {summary['recall@10']:.2f}  "
              f"nDCG@10 {summary['ndcg@10']:.6f}  saved p95 {summary['p95_ms']:.3f} ms")

    for qid in test_ids:
        hybrid = rankings['hybrid'][qid]
        require(rrf(rankings['bm25'][qid], rankings['dense'][qid],
                    constant=frozen['rrf_constant'], k=frozen['candidate_k']) == hybrid,
                f'RRF reconstruction differs: {qid}')
        require({did for did, _ in hybrid} == {did for did, _ in rankings['reranked'][qid]},
                f'Reranked candidate set differs: {qid}')
    print('Verified 500 ranking checkpoints, five evaluations, both CSVs, and RRF replay.')

    if replay_lexical:
        bm25, hierarchy = BM25(documents, **frozen['bm25']), LocalRetrieval(documents)
        for query in selected_queries:
            qid, text = query['id'], query['text']
            k = frozen['candidate_k']
            require(bm25.search(text, k) == rankings['bm25'][qid], f'BM25 replay differs: {qid}')
            scoped = hierarchy.search(text, 'hierarchical', frozen['topic_k'], k)['results']
            saved = rankings['hierarchical'][qid]
            require([r['doc_id'] for r in scoped] == [did for did, _ in saved],
                    f'Hierarchical rank order differs: {qid}')
            require(all(math.isclose(row['score'], score, rel_tol=1e-12, abs_tol=1e-12)
                        for row, (_, score) in zip(scoped, saved)),
                    f'Hierarchical scores differ: {qid}')
        print('Reproduced both lexical rank orders for all 100 queries (score tolerance 1e-12).')

    for qid in study_ids:
        result = verified_result(FINAL / 'study3' / f'{qid}.generation.json', freeze_bytes)
        require(result['query'] == next(q['text'] for q in dev_queries if q['id'] == qid),
                f'Generation question differs: {qid}')
        print(f"study3 {qid}: {result['status']}, internal return {result['actual_return_ms']:.1f} ms")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-lexical', action='store_true', help='Also re-execute the two lexical test100 methods')
    verify(parser.parse_args().replay_lexical)
