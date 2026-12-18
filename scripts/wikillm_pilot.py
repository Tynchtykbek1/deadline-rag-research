"""Minimal WikiLLM pilot (after Karpathy's "LLM Wiki" idea, April 2026).

Three steps, all with the same local Ollama model as the rest of the project:
  1. ingest: the model reads the documents of each topic once and writes one
     wiki page per topic (sections, each citing one source document), plus
     index.md (one line per page) and log.md (what happened).
  2. lint:   plain code checks the pages (valid citations, uncited documents).
  3. query:  the model reads index.md, picks a page, then ranks the page
             sections; the cited documents of those sections are the result.
Retrieval is scored with the project's qrels (Recall@1/@5) and compared with
BM25 on the same queries, both over the full corpus and over the pilot topics.

A run can be resumed: every finished page and answer is saved at once, and
with --resume the script skips what is already done. If the local Ollama guard
quarantines further calls (after a timeout), the script stops cleanly; run
recover_ollama.py with Ollama stopped, start Ollama again, and resume.

Small scale on purpose (default 10 dev topics). This is a pilot, not a thesis
result. The exact "WikiLLM" reference is not yet confirmed by the supervisor.
Frozen benchmark files are only read, never written.
"""
import argparse
import collections
import csv
import json
import re
import time
from pathlib import Path

from run_bm25 import BM25, ROOT, metrics, read_jsonl

SOURCE_CHARS = 1500   # each source is cut to this length before ingest
KS = (1, 5)


def load_pilot(topic_count):
    base = ROOT / 'data/benchmark'
    documents = read_jsonl(base / 'corpus.jsonl')
    queries = read_jsonl(base / 'queries_dev.jsonl')
    relevant = collections.defaultdict(set)
    with (base / 'qrels_dev.tsv').open(encoding='utf-8', newline='') as file:
        for row in csv.DictReader(file, delimiter='\t'):
            if int(row['relevance']) > 0:
                relevant[row['query_id']].add(row['doc_id'])
    topics = sorted({q['topic'] for q in queries})[:topic_count]
    chosen = set(topics)
    pilot_docs = [d for d in documents if d['topic'] in chosen]
    pilot_queries = [q for q in queries if q['topic'] in chosen]
    return documents, pilot_docs, pilot_queries, relevant, topics


def slug(topic):
    return re.sub(r'[^a-z0-9]+', '_', topic.lower()).strip('_') or 'page'


def ask_json(client, prompt, schema, seconds):
    """One bounded call to the model; returns the parsed JSON answer."""
    response = client.request('/api/generate', {
        'model': client.model, 'prompt': prompt, 'stream': True, 'keep_alive': '5m',
        'options': client.options, 'format': schema}, end=time.perf_counter() + seconds)
    if response.get('done') is not True or response.get('done_reason') != 'stop':
        raise ValueError(f"Incomplete generation (done_reason={response.get('done_reason')!r}, "
                         f"{len(response.get('response', ''))} chars)")
    return json.loads(response['response'])


# ---------- 1. ingest ----------

def page_prompt(topic, sources):
    lines = [f'Write a short encyclopedia page about "{topic}".',
             'Use ONLY the sources below. Do not add outside knowledge.',
             'Give a one-sentence summary and 2-6 sections. Each section has a short title',
             '(for example: Description, Frequency, Genetic changes, Inheritance, Treatment),',
             '1-3 sentences of text, and the label of the ONE source it is based on.', '']
    for label, doc in sources.items():
        lines.append(f'[{label}] {doc["text"][:SOURCE_CHARS]}')
    return '\n'.join(lines)


def page_schema(labels):
    section = {'type': 'object', 'required': ['title', 'text', 'source'], 'properties': {
        'title': {'type': 'string'}, 'text': {'type': 'string'},
        'source': {'type': 'string', 'enum': labels}}}
    return {'type': 'object', 'required': ['summary', 'sections'], 'properties': {
        'summary': {'type': 'string'},
        'sections': {'type': 'array', 'minItems': 1, 'maxItems': 6, 'items': section}}}


def compile_page(client, topic, docs, seconds):
    sources = {f'S{i}': doc for i, doc in enumerate(docs, 1)}
    raw = ask_json(client, page_prompt(topic, sources), page_schema(list(sources)), seconds)
    sections = [{'title': s['title'].strip(), 'text': s['text'].strip(),
                 'doc_id': sources[s['source']]['id'] if s.get('source') in sources else None}
                for s in raw['sections']]
    return {'topic': topic, 'summary': raw['summary'].strip(), 'sections': sections}


def render_page(page):
    lines = [f'# {page["topic"]}', '', page['summary'], '']
    for s in page['sections']:
        lines += [f'## {s["title"]}', '', f'{s["text"]} [{s["doc_id"]}]', '']
    return '\n'.join(lines)


def render_index(pages):
    lines = ['# Index', '']
    lines += [f'- [{p["topic"]}](pages/{slug(p["topic"])}.md): {p["summary"]}' for p in pages]
    return '\n'.join(lines) + '\n'


# ---------- 2. lint (plain code, no model) ----------

def lint(pages, docs_by_topic):
    report = []
    for page in pages:
        own = {d['id'] for d in docs_by_topic[page['topic']]}
        cited = {s['doc_id'] for s in page['sections']}
        report.append({'topic': page['topic'],
                       'invalid_citations': sum(1 for s in page['sections'] if s['doc_id'] not in own),
                       'empty_sections': sum(1 for s in page['sections'] if not s['text']),
                       'uncited_documents': sorted(own - cited)})
    return report


# ---------- 3. query ----------

def choose_page(client, question, pages, seconds):
    labels = {f'P{i}': p for i, p in enumerate(pages, 1)}
    prompt = '\n'.join(['Which wiki page should be read to answer the question?',
                        f'Question: {question}', 'Index:'] +
                       [f'[{label}] {p["topic"]}: {p["summary"]}' for label, p in labels.items()])
    schema = {'type': 'object', 'required': ['page'],
              'properties': {'page': {'type': 'string', 'enum': list(labels)}}}
    return labels[ask_json(client, prompt, schema, seconds)['page']]


def rank_sections(client, question, page, seconds):
    labels = {f'A{i}': s for i, s in enumerate(page['sections'], 1)}
    prompt = '\n'.join(['Rank the sections of this wiki page from most to least useful',
                        'for answering the question.', f'Question: {question}',
                        f'Page: {page["topic"]}'] +
                       [f'[{label}] {s["title"]}: {s["text"]}' for label, s in labels.items()])
    schema = {'type': 'object', 'required': ['ranking'], 'properties': {'ranking': {
        'type': 'array', 'minItems': 1, 'items': {'type': 'string', 'enum': list(labels)}}}}
    ranked = []
    for label in ask_json(client, prompt, schema, seconds)['ranking']:
        doc_id = labels[label]['doc_id']
        if doc_id and doc_id not in ranked:
            ranked.append(doc_id)
    return ranked


class Quarantined(RuntimeError):
    """Raised to stop the run when the local Ollama guard blocks further calls."""


def check_quarantine(exc):
    if 'quarantined' in str(exc):
        raise Quarantined('Ollama calls are quarantined after an unfinished generation. '
                          'Stop Ollama, run recover_ollama.py, start Ollama, then rerun with --resume.') from exc


def read_rows(path):
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()] if path.exists() else []


def score(ranked, relevant_ids):
    return {str(k): metrics(ranked, relevant_ids, k)['recall'] for k in KS}


def average(rows, key):
    return {str(k): sum(r[key][str(k)] for r in rows) / len(rows) for k in KS} if rows else {}


def run(client, out, topic_count=10, seconds=180, resume=False):
    out = Path(out)
    if out.exists() and not resume:
        raise FileExistsError(f'{out} already exists; choose a new output directory or use --resume')
    documents, pilot_docs, queries, relevant, topics = load_pilot(topic_count)
    docs_by_topic = collections.defaultdict(list)
    for d in pilot_docs:
        docs_by_topic[d['topic']].append(d)
    (out / 'wiki/pages').mkdir(parents=True, exist_ok=True)
    log_path = out / 'wiki/log.md'
    if not log_path.exists():
        log_path.write_text(f'# Log\n\nmodel: {client.model}\ntopics: {len(topics)}\n\n', encoding='utf-8')

    def log(line):
        with log_path.open('a', encoding='utf-8') as file:
            file.write(line + '\n')

    # 1. ingest (pages already saved as JSON are reused)
    pages = []
    for topic in topics:
        saved = out / 'wiki/pages' / f'{slug(topic)}.json'
        if saved.exists():
            pages.append(json.loads(saved.read_text(encoding='utf-8')))
            continue
        started = time.perf_counter()
        try:
            page = compile_page(client, topic, docs_by_topic[topic], seconds)
        except Exception as exc:  # a failed page is logged; its queries will miss
            log(f'- ingest FAILED {topic}: {type(exc).__name__}: {exc}')
            check_quarantine(exc)
            continue
        page['ingest_seconds'] = time.perf_counter() - started
        saved.write_text(json.dumps(page, indent=2), encoding='utf-8')
        (out / 'wiki/pages' / f'{slug(topic)}.md').write_text(render_page(page), encoding='utf-8')
        pages.append(page)
        log(f'- ingest {topic}: {len(page["sections"])} sections, {page["ingest_seconds"]:.1f} s')
    (out / 'wiki/index.md').write_text(render_index(pages), encoding='utf-8')
    lint_report = lint(pages, docs_by_topic)
    (out / 'lint.json').write_text(json.dumps(lint_report, indent=2), encoding='utf-8')

    # 2-3. query (answers already saved in per_query.jsonl are reused)
    rows_path = out / 'per_query.jsonl'
    done = {r['query_id']: r for r in read_rows(rows_path)}
    bm25_full, bm25_pilot = BM25(documents), BM25(pilot_docs)
    for q in queries:
        if q['id'] in done:
            continue
        row = {'query_id': q['id'], 'question': q['text'], 'topic': q['topic']}
        started = time.perf_counter()
        try:
            if not pages:
                raise RuntimeError('No wiki pages were built')
            page = choose_page(client, q['text'], pages, seconds)
            row['chosen_page'] = page['topic']
            ranked = rank_sections(client, q['text'], page, seconds)
        except Exception as exc:
            check_quarantine(exc)  # not saved: the query is retried after --resume
            row['error'], ranked = f'{type(exc).__name__}: {exc}', []
        row['wiki_ms'] = (time.perf_counter() - started) * 1000
        row['wiki_ranked'] = ranked
        row['wiki'] = score(ranked, relevant[q['id']])
        row['bm25_full'] = score([i for i, _ in bm25_full.search(q['text'], max(KS))], relevant[q['id']])
        row['bm25_pilot'] = score([i for i, _ in bm25_pilot.search(q['text'], max(KS))], relevant[q['id']])
        with rows_path.open('a', encoding='utf-8') as file:
            file.write(json.dumps(row) + '\n')
        done[q['id']] = row
        if 'error' in row:
            log(f'- query FAILED {q["id"]}: {row["error"]}')

    rows = [done[q['id']] for q in queries]
    ok = [r for r in rows if 'error' not in r]
    times = sorted(r['wiki_ms'] for r in ok)
    ingest = [p['ingest_seconds'] for p in pages if 'ingest_seconds' in p]
    report = {
        'note': 'Pilot only: small dev subset; WikiLLM-inspired (Karpathy LLM Wiki).',
        'model': client.model, 'topics': topics, 'pages_built': len(pages),
        'documents_in_pilot': len(pilot_docs), 'queries': len(rows),
        'query_errors': len(rows) - len(ok),
        'page_choice_accuracy': sum(r.get('chosen_page') == r['topic'] for r in rows) / len(rows),
        'recall': {name: average(rows, name) for name in ('wiki', 'bm25_full', 'bm25_pilot')},
        'wiki_query_ms': {'p50': times[len(times) // 2], 'max': times[-1]} if times else {},
        'ingest_seconds_per_page': sum(ingest) / len(ingest) if ingest else None,
        'lint': {'invalid_citations': sum(r['invalid_citations'] for r in lint_report),
                 'uncited_documents': sum(len(r['uncited_documents']) for r in lint_report)},
    }
    (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    log(f'- finished: {len(pages)} pages, {len(rows)} queries, {len(rows) - len(ok)} errors')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--topics', type=int, default=10, help='number of dev topics (default 10)')
    parser.add_argument('--model', default='qwen2.5-coder:3b')
    parser.add_argument('--seconds', type=float, default=180, help='time limit per model call')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/wikillm_pilot')
    parser.add_argument('--resume', action='store_true', help='continue a stopped run in --output')
    args = parser.parse_args()
    from local_rag import OllamaLocal  # imported here so tests need no Ollama
    client = OllamaLocal(model=args.model, read_timeout=args.seconds, num_predict=1536)
    client.options['num_ctx'] = 4096  # pages need room for several sources
    try:
        report = run(client, args.output, args.topics, args.seconds, args.resume)
    except Quarantined as exc:
        raise SystemExit(f'STOPPED: {exc}')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
