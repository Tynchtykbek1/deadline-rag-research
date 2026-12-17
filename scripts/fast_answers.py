"""Answer-latency and answer-quality experiment (professor's 10-second target and Task 6).

Two conditions run on the same dev queries, alternating per query, with a warm model:
- baseline: BM25 documents, cut document prefixes (up to 3,000 chars), 384 output tokens,
  2 CPU threads. These are the settings of the earlier deadline experiments.
- fast: BM25 passages (100 words), top 3 passages (about 1,300 chars), 160 output tokens,
  all physical CPU threads given with --threads.
Each answer runs to completion (no cancellation); end-to-end time = retrieval + generation, and
`within_10s` records whether that was <= 10 seconds.

Answer quality without a second LLM:
- token F1 and ROUGE-L against the MedQuAD reference answer (the relevant document);
- lexical citation support: share of content words of each claim found in its cited evidence;
- cited_relevant_doc: whether the answer cites the relevant document;
- manual_labels.csv for a human (the student) to score correctness and faithfulness 0-2.
These are proxies, not a medical judgement. Only dev queries are used; test is not touched.
"""
import argparse
import csv
import json
import os
import platform
import random
import re
import statistics
import time
from pathlib import Path

from local_rag import (LocalRetrieval, OllamaLocal, answer_schema, citation_map,
                       make_context, make_prompt, validate_structured)
from passage_retrieval import PassageRetrieval, make_passage_context
from run_bm25 import ROOT, read_jsonl, tokenize

BASE = ROOT / 'data/benchmark'
STOP = set('a an the of and or in on to for with is are was were be by as at it its this that these those from '
           'can may such which who what how many people affected also not other some more most have has their '
           'they them than about into most each one two'.split())


def qrels_dev():
    values = {}
    with (BASE / 'qrels_dev.tsv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if int(r['relevance']) > 0:
                values.setdefault(r['query_id'], set()).add(r['doc_id'])
    return values


def token_f1(answer, reference):
    a, r = tokenize(answer), tokenize(reference)
    if not a or not r:
        return 0.0
    common = sum(min(a.count(t), r.count(t)) for t in set(a))
    if not common:
        return 0.0
    p, rec = common / len(a), common / len(r)
    return 2 * p * rec / (p + rec)


def rouge_l(answer, reference):
    a, r = tokenize(answer), tokenize(reference)
    if not a or not r:
        return 0.0
    previous = [0] * (len(r) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(r, 1):
            current.append(previous[j - 1] + 1 if x == y else max(previous[j], current[-1]))
        previous = current
    lcs = previous[-1]
    if not lcs:
        return 0.0
    p, rec = lcs / len(a), lcs / len(r)
    return 2 * p * rec / (p + rec)


def content_words(text):
    return {t for t in tokenize(text) if len(t) > 2 and t not in STOP and not t.isdigit()} | \
           {t for t in tokenize(text) if t.isdigit()}


def citation_support(claims, evidence_by_label, threshold=0.6):
    """Share of claims whose content words mostly appear in the evidence they cite."""
    scores = []
    for claim in claims:
        words = content_words(claim['text'])
        cited = ' '.join(evidence_by_label.get(s, '') for s in claim['sources'])
        found = content_words(cited)
        scores.append(len(words & found) / len(words) if words else 0.0)
    return {'claim_overlap': scores, 'supported_claims': sum(s >= threshold for s in scores),
            'claims': len(scores)}


def ask(client, prompt, schema, think_off):
    body = {'model': client.model, 'prompt': prompt, 'stream': True, 'keep_alive': '30m',
            'options': client.options, 'format': schema}
    if think_off:
        body['think'] = False
    return client.request('/api/generate', body, end=time.perf_counter() + 180)


def run_one(name, query, retriever, client, think_off, by_id):
    start = time.perf_counter()
    if name == 'baseline':
        retrieval = retriever.search(query['text'], 'flat', 5, 50)
        evidence = make_context(retrieval, by_id, 3, 3000)
    else:
        retrieval = retriever.search(query['text'], 'passage_flat')
        evidence = make_passage_context(retrieval, 3)
    retrieval_ms = (time.perf_counter() - start) * 1000
    mapping = citation_map(evidence)
    row = {'condition': name, 'query_id': query['id'], 'question': query['text'],
           'context_chars': sum(len(e['text']) for e in evidence), 'retrieval_ms': retrieval_ms,
           'evidence': [{'label': f'S{i}', 'doc_id': e['doc_id'], 'text': e['text']} for i, e in enumerate(evidence, 1)]}
    try:
        response = ask(client, make_prompt(query['text'], evidence), answer_schema(mapping), think_off)
        checked = validate_structured(response['response'], mapping)
        row.update(status=checked['status'] if response.get('done_reason') == 'stop' else 'incomplete_generation',
                   answer=checked.get('answer'), claims=checked.get('claims', []),
                   raw_output=response['response'],
                   prompt_tokens=response.get('prompt_eval_count'), output_tokens=response.get('eval_count'),
                   prompt_eval_ms=(response.get('prompt_eval_duration') or 0) / 1e6,
                   eval_ms=(response.get('eval_duration') or 0) / 1e6)
    except Exception as exc:  # recorded, never hidden
        row.update(status='error', error=f'{type(exc).__name__}: {exc}', answer=None, claims=[])
    row['end_to_end_ms'] = (time.perf_counter() - start) * 1000
    row['within_10s'] = row['end_to_end_ms'] <= 10000 and row['status'] in ('completed', 'insufficient_evidence')
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--model', default='qwen2.5-coder:3b')
    parser.add_argument('--threads', type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help='CPU threads for the fast condition (default: half the logical cores)')
    parser.add_argument('--queries', type=int, default=20)
    parser.add_argument('--conditions', nargs='+', default=['baseline', 'fast'], choices=['baseline', 'fast'])
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    output = args.output or ROOT / 'results/fast_answers' / re.sub(r'[^\w.-]+', '_', args.model)
    if output.resolve().is_relative_to((ROOT / 'results/final').resolve()):
        raise SystemExit('Refusing to write inside frozen results/final')
    output.mkdir(parents=True, exist_ok=True)

    documents = read_jsonl(BASE / 'corpus.jsonl')
    by_id = {d['id']: d for d in documents}
    relevant = qrels_dev()
    dev = read_jsonl(BASE / 'queries_dev.jsonl')
    queries = sorted(random.Random(2026).sample(dev, args.queries), key=lambda q: q['id'])
    retrievers = {'baseline': LocalRetrieval(documents), 'fast': PassageRetrieval(documents, 100)}
    clients = {}
    for name in args.conditions:
        client = OllamaLocal(model=args.model, read_timeout=180, num_predict=384 if name == 'baseline' else 160)
        client.options['num_thread'] = 2 if name == 'baseline' else args.threads
        clients[name] = client
    think_off = args.model.lower().startswith('qwen3')

    # Warm-up: load the model once per thread setting so load time is not counted as answer time.
    for name, client in clients.items():
        warm = OllamaLocal(model=args.model, read_timeout=300, num_predict=1)
        warm.options['num_thread'] = client.options['num_thread']
        ask(warm, 'Say OK.', None, think_off)

    rows = []
    for i, q in enumerate(queries, 1):
        for name in (args.conditions if i % 2 else list(reversed(args.conditions))):
            row = run_one(name, q, retrievers[name], clients[name], think_off, by_id)
            reference = by_id[next(iter(relevant[q['id']]))]['text']
            answer = re.sub(r'\[S\d+\]', '', row.get('answer') or '')
            labels = {e['label']: e['text'] for e in row['evidence']}
            row.update(token_f1=token_f1(answer, reference) if answer.strip() and row['status'] == 'completed' else 0.0,
                       rouge_l=rouge_l(answer, reference) if answer.strip() and row['status'] == 'completed' else 0.0,
                       cited_relevant_doc=any(by_id_label in relevant[q['id']] for by_id_label in
                                              {e['doc_id'] for e in row['evidence']
                                               if any(e['label'] in c['sources'] for c in row['claims'])}),
                       relevant_in_evidence=any(e['doc_id'] in relevant[q['id']] for e in row['evidence']),
                       **citation_support(row['claims'], labels), reference=reference)
            rows.append(row)
            print(f"{i}/{len(queries)} {name}: {row['status']} {row['end_to_end_ms']/1000:.1f}s", flush=True)
            (output / 'answers.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')

    summary = []
    for name in args.conditions:
        part = [r for r in rows if r['condition'] == name]
        times = sorted(r['end_to_end_ms'] for r in part)
        answered = [r for r in part if r['status'] == 'completed']
        claims = sum(r['claims'] for r in part)
        summary.append({
            'condition': name, 'model': args.model, 'queries': len(part),
            'num_thread': clients[name].options['num_thread'], 'num_predict': clients[name].options['num_predict'],
            'completed_answers': len(answered),
            'insufficient_evidence': sum(r['status'] == 'insufficient_evidence' for r in part),
            'failed': sum(r['status'] not in ('completed', 'insufficient_evidence') for r in part),
            'within_10s': sum(r['within_10s'] for r in part),
            'mean_s': statistics.mean(times) / 1000, 'median_s': statistics.median(times) / 1000,
            'max_s': times[-1] / 1000, 'mean_context_chars': statistics.mean(r['context_chars'] for r in part),
            'mean_token_f1_answered': statistics.mean([r['token_f1'] for r in answered]) if answered else None,
            'mean_rouge_l_answered': statistics.mean([r['rouge_l'] for r in answered]) if answered else None,
            'cited_relevant_doc': sum(r['cited_relevant_doc'] for r in answered),
            'relevant_in_evidence': sum(r['relevant_in_evidence'] for r in part),
            'claims_lexically_supported': f"{sum(r['supported_claims'] for r in part)}/{claims}"})
    with (output / 'summary.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with (output / 'manual_labels.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['condition', 'query_id', 'question', 'answer', 'reference_answer_start',
                         'correctness_0_1_2', 'faithfulness_0_1_2', 'note'])
        for r in rows:
            writer.writerow([r['condition'], r['query_id'], r['question'], r.get('answer') or r['status'],
                             r['reference'][:700], '', '', ''])
    (output / 'protocol.json').write_text(json.dumps({
        'model': args.model, 'queries': [q['id'] for q in queries], 'sample': 'random.Random(2026).sample(dev, n)',
        'conditions': args.conditions, 'threads_fast': args.threads, 'host': platform.platform(),
        'cpu_count_logical': os.cpu_count(), 'warm_model': True, 'cancellation': 'none, answers run to completion',
        'quality': 'token F1 / ROUGE-L vs reference; lexical citation support threshold 0.6; manual labels pending'},
        indent=2), encoding='utf-8')
    for s in summary:
        print(s)


if __name__ == '__main__':
    main()
