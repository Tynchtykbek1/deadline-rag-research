"""Optional cloud baseline: the same 'fast' evidence and prompt answered by a Gemini API model.

This is a reference row only. The main results stay local (Ollama on CPU).
- Not comparable in time: cloud latency includes the network, server queues and rate limits.
- External models were not approved by the supervisor; report this row as exploratory.
- The API key is read only from the GEMINI_API_KEY environment variable. It is never written
  to files, logs or results.
- Only public MedQuAD dev questions and passages are sent to the API.
Same 20 dev queries (random.Random(2026)), same passage retrieval and prompt as fast_answers.py.
"""
import argparse
import csv
import json
import os
import random
import re
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

from fast_answers import BASE, citation_support, qrels_dev, rouge_l, token_f1
from local_rag import citation_map, make_prompt, validate_structured
from passage_retrieval import PassageRetrieval, make_passage_context
from run_bm25 import ROOT, read_jsonl

API = 'https://generativelanguage.googleapis.com/v1beta'


def response_schema(labels):
    """Gemini (OpenAPI subset) version of local_rag.answer_schema."""
    return {'type': 'OBJECT', 'required': ['status', 'claims'], 'properties': {
        'status': {'type': 'STRING', 'enum': ['answer', 'insufficient_evidence']},
        'claims': {'type': 'ARRAY', 'maxItems': 3, 'items': {
            'type': 'OBJECT', 'required': ['text', 'sources'], 'properties': {
                'text': {'type': 'STRING'},
                'sources': {'type': 'ARRAY', 'items': {'type': 'STRING', 'enum': list(labels)}}}}}}}


def call(url, key, body=None, timeout=60):
    request = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json', 'x-goog-api-key': key})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def generate(model, key, prompt, labels):
    body = {'contents': [{'role': 'user', 'parts': [{'text': prompt}]}],
            'generationConfig': {'temperature': 0, 'maxOutputTokens': 512,
                                 'responseMimeType': 'application/json',
                                 'responseSchema': response_schema(labels)}}
    value = call(f'{API}/models/{model}:generateContent', key, body)
    candidate = value['candidates'][0]
    text = ''.join(p.get('text', '') for p in candidate.get('content', {}).get('parts', []))
    return text, candidate.get('finishReason'), value.get('usageMetadata', {})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--model', default='gemini-2.5-flash')
    parser.add_argument('--queries', type=int, default=20)
    parser.add_argument('--pause', type=float, default=6.0, help='seconds between requests (free-tier limits)')
    parser.add_argument('--list-models', action='store_true', help='print models that support generateContent')
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not key:
        raise SystemExit('Set GEMINI_API_KEY in the environment first (never put it in the repository).')
    if args.list_models:
        for m in call(f'{API}/models?pageSize=200', key).get('models', []):
            if 'generateContent' in m.get('supportedGenerationMethods', []):
                print(m['name'].removeprefix('models/'))
        return
    output = args.output or ROOT / 'results/fast_answers' / ('cloud_' + re.sub(r'[^\w.-]+', '_', args.model))
    if output.resolve().is_relative_to((ROOT / 'results/final').resolve()):
        raise SystemExit('Refusing to write inside frozen results/final')
    output.mkdir(parents=True, exist_ok=True)

    documents = read_jsonl(BASE / 'corpus.jsonl')
    by_id = {d['id']: d for d in documents}
    relevant = qrels_dev()
    queries = sorted(random.Random(2026).sample(read_jsonl(BASE / 'queries_dev.jsonl'), args.queries),
                     key=lambda q: q['id'])
    retriever = PassageRetrieval(documents, 100)
    rows = []
    for i, q in enumerate(queries, 1):
        if i > 1:
            time.sleep(args.pause)
        start = time.perf_counter()
        evidence = make_passage_context(retriever.search(q['text'], 'passage_flat'), 3)
        mapping = citation_map(evidence)
        row = {'condition': 'cloud', 'model': args.model, 'query_id': q['id'], 'question': q['text'],
               'context_chars': sum(len(e['text']) for e in evidence),
               'evidence': [{'label': f'S{j}', 'doc_id': e['doc_id'], 'text': e['text']}
                            for j, e in enumerate(evidence, 1)]}
        try:
            raw, finish, usage = generate(args.model, key, make_prompt(q['text'], evidence), mapping)
            checked = validate_structured(raw, mapping)
            row.update(status=checked['status'] if finish == 'STOP' else f'incomplete_{finish}',
                       answer=checked.get('answer'), claims=checked.get('claims', []), raw_output=raw,
                       prompt_tokens=usage.get('promptTokenCount'), output_tokens=usage.get('candidatesTokenCount'))
        except (urllib.error.URLError, OSError, KeyError, IndexError, ValueError) as exc:
            detail = exc.read().decode(errors='replace')[:300] if isinstance(exc, urllib.error.HTTPError) else ''
            row.update(status='error', error=f'{type(exc).__name__}: {exc} {detail}'.replace(key, '***'),
                       answer=None, claims=[])
        row['end_to_end_ms'] = (time.perf_counter() - start) * 1000
        row['within_10s'] = row['end_to_end_ms'] <= 10000 and row['status'] in ('completed', 'insufficient_evidence')
        reference = by_id[next(iter(relevant[q['id']]))]['text']
        answer = re.sub(r'\[S\d+\]', '', row.get('answer') or '')
        scored = row['status'] == 'completed' and answer.strip()
        labels = {e['label']: e['text'] for e in row['evidence']}
        cited = {e['doc_id'] for e in row['evidence'] if any(e['label'] in c['sources'] for c in row['claims'])}
        row.update(token_f1=token_f1(answer, reference) if scored else 0.0,
                   rouge_l=rouge_l(answer, reference) if scored else 0.0,
                   cited_relevant_doc=bool(cited & relevant[q['id']]),
                   relevant_in_evidence=any(e['doc_id'] in relevant[q['id']] for e in row['evidence']),
                   **citation_support(row['claims'], labels), reference=reference)
        rows.append(row)
        print(f"{i}/{len(queries)} cloud: {row['status']} {row['end_to_end_ms'] / 1000:.1f}s", flush=True)
        (output / 'answers.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')

    times = sorted(r['end_to_end_ms'] for r in rows)
    answered = [r for r in rows if r['status'] == 'completed']
    summary = {'condition': 'cloud', 'model': args.model, 'queries': len(rows), 'num_thread': 'n/a (cloud)',
               'num_predict': 512, 'completed_answers': len(answered),
               'insufficient_evidence': sum(r['status'] == 'insufficient_evidence' for r in rows),
               'failed': sum(r['status'] not in ('completed', 'insufficient_evidence') for r in rows),
               'within_10s': sum(r['within_10s'] for r in rows),
               'mean_s': statistics.mean(times) / 1000, 'median_s': statistics.median(times) / 1000,
               'max_s': times[-1] / 1000, 'mean_context_chars': statistics.mean(r['context_chars'] for r in rows),
               'mean_token_f1_answered': statistics.mean([r['token_f1'] for r in answered]) if answered else None,
               'mean_rouge_l_answered': statistics.mean([r['rouge_l'] for r in answered]) if answered else None,
               'cited_relevant_doc': sum(r['cited_relevant_doc'] for r in answered),
               'relevant_in_evidence': sum(r['relevant_in_evidence'] for r in rows),
               'claims_lexically_supported': f"{sum(r['supported_claims'] for r in rows)}/{sum(r['claims'] for r in rows)}"}
    with (output / 'summary.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    (output / 'protocol.json').write_text(json.dumps({
        'model': args.model, 'api': 'Gemini API generateContent (v1beta)', 'queries': [q['id'] for q in queries],
        'evidence': 'passage_flat, 100 words, top 3 (same as fast_answers.py fast condition)',
        'temperature': 0, 'pause_s': args.pause,
        'caveats': ['cloud time includes network and rate limits; not comparable with local CPU time',
                    'external model not approved by the supervisor; exploratory reference row only']},
        indent=2), encoding='utf-8')
    print(summary)


if __name__ == '__main__':
    main()
