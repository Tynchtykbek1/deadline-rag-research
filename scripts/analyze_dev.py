"""Write ten real dev disagreements, or explicitly labelled BM25 fallback cases."""
import argparse
import json
from pathlib import Path
from evaluation import load_dev
from run_bm25 import ROOT, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    docs, queries, qrels = load_dev(ROOT / 'data/benchmark')
    docs = {d['id']: d for d in docs}
    report = json.loads((args.run / 'experiment.json').read_text(encoding='utf-8'))
    methods = [m for m, r in report['methods'].items() if r['status'] == 'complete']
    runs = {m: {r['query_id']: [v['doc_id'] for v in r['results']]
                for r in read_jsonl(args.run / m / 'rankings.jsonl')} for m in methods}
    lines = ['# Dev retrieval error analysis', '',
             'Only dev queries and their existing binary qrels are used. Positions are 1-based; >50 means absent from saved candidates.', '']
    if len(methods) < 2:
        lines += ['**Blocked:** cross-method disagreement analysis requires at least two completed methods. '
                  'The following ten cases are BM25 observations only, not method disagreements. '
                  'Rerun this script after neural evaluation to replace this fallback with actual disagreements.', '']
    count = 0
    for q in queries:
        qid = q['id']
        if any(qid not in runs[m] for m in methods):
            continue
        positions = {m: min([runs[m][qid].index(d) + 1 for d in qrels[qid] if d in runs[m][qid]] or [51]) for m in methods}
        tops = {m: runs[m][qid][0] for m in methods}
        if len(methods) >= 2:
            if len(set(positions.values())) == 1 and len(set(tops.values())) == 1:
                continue
        elif not positions or next(iter(positions.values())) == 1:
            continue
        count += 1
        lines += [f'## {count}. {qid}', '', f'Query: {q["text"]}', '',
                  'Observation: first labelled relevant-document positions: ' + ', '.join(
                      f'{m}={pos if pos <= 50 else ">50"}' for m, pos in positions.items()) + '.', '',
                  'Labelled document(s): ' + ', '.join(sorted(qrels[qid])) + '.', '']
        for m, did in tops.items():
            topic = docs[did]['topic']
            text = docs[did]['text'].replace('\n', ' ')
            lines += [f'Observation: {m} rank 1 is `{did}` (topic: {topic}); excerpt: {text[:200]}', '']
        if all(docs[d]['topic'] == q['topic'] for d in tops.values()):
            hypothesis = 'Matching topic titles may make answer type harder to distinguish. This is a hypothesis, not a relevance judgement.'
        else:
            hypothesis = 'Similar disease names or answer vocabulary may attract another topic. Inspect complete answers before judging relevance.'
        lines += ['Hypothesis: ' + hypothesis, '']
        if count == 10:
            break
    lines += [f'Cases recorded: {count}. Qrels are incomplete; a rank-1 document lacking a label is not necessarily irrelevant. '
              'No retrieval result here establishes medical correctness.', '']
    output = args.run / 'error_analysis.md'
    if output.exists():
        parser.error('error_analysis.md already exists; preserve it or select a new run')
    output.write_text('\n'.join(lines), encoding='utf-8')
    print(f'Saved {count} cases to {output}')


if __name__ == '__main__':
    main()
