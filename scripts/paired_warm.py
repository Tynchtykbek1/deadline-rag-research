"""Sequential paired warm experiment; run in ordinary PowerShell with local Ollama.

The supervisor may kill its retrieval worker, but a separate broker thread keeps
the original Ollama stream open until done=true. No next trial starts before that
acknowledgement. Late text is diagnostic only, never the published answer.
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import threading
import time
from types import SimpleNamespace

from compare_retrieval import Neural
from deadline_rag import DeadlineService, atomic_json, evidence_snapshot
from local_rag import OllamaLocal, generate
from rag_cli import inputs, write_table
from retrieval_utils import digest, rrf
from run_bm25 import BM25, ROOT, read_jsonl

IDS = ['q_0000001-1', 'q_0000412-1', 'q_0000756-1']
REVISIONS = dict(dense_revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41',
                 cross_revision='233902d25c440f23af6f7d6e94d2946bac0bee0a')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


class Bridge(OllamaLocal):
    def __init__(self, job, **kwargs):
        super().__init__(**kwargs)
        self.job = job

    def request(self, path, body=None, end=None):
        atomic_json(self.job / 'generation_request.json', {'path': path, 'body': body})
        while time.perf_counter() < end:
            result = self.job / 'generation_response.json'
            if result.exists():
                value = load(result)
                if 'error' in value:
                    raise RuntimeError(value['error'])
                return value['response']
            time.sleep(.002)
        raise TimeoutError('Publication work budget exhausted; broker continues draining')


def worker(folder, documents, settings):
    folder = Path(folder)
    t = time.perf_counter()
    engine = SimpleNamespace(by_id={d['id']: d for d in documents})
    bm25 = BM25(documents)
    args = SimpleNamespace(device='cpu', threads=2, batch_size=8,
                           rerank_batch_size=4, local_files_only=True, **REVISIONS)
    neural = Neural(args, documents, digest(ROOT/'data/benchmark/corpus.jsonl'), True)
    if neural.cross is None:
        raise RuntimeError(neural.cross_error)

    def search(query):
        return rrf(bm25.search(query, 50), neural.dense(query, documents))

    warm = search('What is Aarskog-Scott syndrome?')
    neural.rerank('What is Aarskog-Scott syndrome?', warm, engine.by_id)
    neural.sync()
    seen = {p.name for p in folder.glob('job-*')}
    atomic_json(folder/'ready.json', {'index_and_warmup_ms': (time.perf_counter()-t)*1000,
                                     'neural': neural.info})
    while not (folder/'stop').exists():
        jobs = sorted(p for p in folder.glob('job-*/request.json') if p.parent.name not in seen)
        if not jobs:
            time.sleep(.002)
            continue
        request = load(jobs[0])
        job = jobs[0].parent
        seen.add(job.name)
        number = 0

        def publish(value):
            nonlocal number
            atomic_json(job/f'{number}.json', {**value, 'completed_at': time.perf_counter()})
            number += 1

        try:
            t = time.perf_counter()
            ranked = search(request['query'])
            neural.sync()
            timing = {'retrieval_ms': (time.perf_counter()-t)*1000, 'rerank_ms': 0.0}

            def snapshot(ranking, mode):
                retrieval = {'mode': mode, **timing, 'results': [
                    {'doc_id': did, 'score': score, 'rank': i}
                    for i, (did, score) in enumerate(ranking, 1)]}
                return evidence_snapshot(retrieval, engine, settings)

            latest = snapshot(ranked, 'hybrid')
            publish(latest)  # B can publish hybrid sources while reranking runs.
            atomic_json(job/'stages.json', timing)
            if request['pipeline'] == 'B':
                t = time.perf_counter()
                ranked = neural.rerank(request['query'], ranked, engine.by_id)
                neural.sync()
                timing['rerank_ms'] = (time.perf_counter()-t)*1000
                latest = snapshot(ranked, 'hybrid_reranked')
                publish(latest)
                atomic_json(job/'stages.json', timing)
            if time.perf_counter() < request['work_end']:
                atomic_json(job/'generation_started.json', {'at': time.perf_counter()})
                latest = generate(latest, request['query'], Bridge(job, **settings['ollama']), request['work_end'])
                publish(latest)
        except Exception as exc:
            atomic_json(job/'error.json', {'error': f'{type(exc).__name__}: {exc}'})
        atomic_json(job/'done.json', {'at': time.perf_counter()})


class WarmService(DeadlineService):
    def start(self):
        # Neural loading/audits may exceed the original runner's 15-second setup cap.
        if self.process is not None and self.process.is_alive():
            return
        for name in ('ready.json', 'stop'):
            (self.folder/name).unlink(missing_ok=True)
        t = time.perf_counter()
        self.process = mp.get_context('spawn').Process(
            target=worker, args=(str(self.folder), self.documents, self.settings), daemon=True)
        self.process.start()
        while not (self.folder/'ready.json').exists():
            if not self.process.is_alive() or time.perf_counter()-t > 300:
                self.stop_worker()
                raise RuntimeError('Neural worker setup failed or exceeded 300s')
            time.sleep(.02)
        self.setup_history.append({**load(self.folder/'ready.json'),
                                   'spawn_and_setup_ms': (time.perf_counter()-t)*1000})


class Broker:
    def __init__(self, folder, client):
        self.folder, self.client = folder, client
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        seen = set()
        while not self.stop.is_set():
            for path in sorted(self.folder.glob('job-*/generation_request.json')):
                if path.parent.name in seen:
                    continue
                seen.add(path.parent.name)
                t = time.perf_counter()
                timing = {'generation_start': t, 'first_text_at': None}

                def diagnostic(value):
                    if value.get('raw_output') and timing['first_text_at'] is None:
                        timing['first_text_at'] = time.perf_counter()

                self.client.diagnostic_callback = diagnostic
                try:
                    req = load(path)
                    response = self.client.request(req['path'], req['body'], end=t+600)
                    value = {'response': response, 'settled': response.get('done') is True}
                except Exception as exc:
                    value = {'error': f'{type(exc).__name__}: {exc}',
                             'diagnostics': getattr(self.client, 'request_diagnostics', {}),
                             'settled': not self.client.pending_file.exists()}
                timing['finished_at'] = time.perf_counter()
                value.update(timing)
                atomic_json(path.parent/'generation_response.json', value)
            self.stop.wait(.002)

    def settle(self, job):
        # Call only after the supervisor has finished/killed its worker, so no
        # new submission can race this check.
        if not (job/'generation_request.json').exists():
            return {'settled': True, 'method': 'no generation submitted'}
        end = time.perf_counter()+605
        while not (job/'generation_response.json').exists():
            if not self.thread.is_alive() or time.perf_counter() > end:
                raise RuntimeError('Stream drain unconfirmed; refusing next trial')
            time.sleep(.01)
        value = load(job/'generation_response.json')
        if not value['settled']:
            raise RuntimeError('Ollama completion unconfirmed; refusing next trial')
        return value


def summarize(folder, records):
    rows = []
    for mode in ('A', 'B'):
        for budget in (1, 3, 5, 10):
            subset = [r for r in records if r['mode'] == mode and r['deadline_s'] == budget]
            rows.append({'mode': mode, 'deadline_s': budget, 'n': len(subset),
                         **{k: sum(r['result_type'] == k for r in subset)
                            for k in ('answer', 'sources_only', 'error')},
                         'errors': sum(bool(r['errors']) for r in subset),
                         'late': sum(r['late'] for r in subset),
                         'mean_publication_ms': statistics.mean(r['publication_ms'] for r in subset) if subset else None})
    write_table(folder/'summary.csv', rows)
    atomic_json(folder/'details.json', {'planned_trials': 26, 'completed_trials': len(records),
                'correctness': 'manual annotation pending', 'trials': records})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    service = broker = None
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '2'
    os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    try:
        hashes = inputs(True)
        # Share the existing per-server quarantine with all repository runners.
        client = OllamaLocal(read_timeout=600)
        if not client.model_identity['available']:
            raise RuntimeError('Installed local generator weights missing')
        tags = client.request('/api/tags', end=time.perf_counter()+3)
        matches = [m for m in tags.get('models', []) if m.get('name') == client.model]
        if not matches or any(m.get('remote_host') for m in matches):
            raise RuntimeError('Installed local Ollama model unavailable')
        atomic_json(args.output/'protocol.json', {'ids': IDS, 'options': client.options,
            'revisions': REVISIONS, 'input_sha256': hashes, 'generator': client.model_identity,
            'evidence_k': 3, 'context_chars': 3000, 'candidate_k': 50, 'rrf_constant': 60,
            'baseline_safety_cap_s': 600, 'order': 'baseline A,B then query/deadline/A,B',
            'publication': 'atomic flushed JSON plus flushed stdout; cleanup excluded',
            'fallback_B': 'latest completed sources (hybrid while rerank incomplete)',
            'code_sha256': {p.name: digest(p) for p in (ROOT/'scripts').glob('*.py')
                            if not p.name.startswith('test_')}})
        docs = sorted(read_jsonl(ROOT/'data/benchmark/corpus.jsonl'), key=lambda d: d['id'])
        queries = {q['id']: q['text'] for q in read_jsonl(ROOT/'data/benchmark/queries_dev.jsonl')}
        refs = {r['id']: r['answer'] for r in read_jsonl(ROOT/'data/processed/ghr_3000_qa.jsonl')}
        settings = dict(evidence_k=3, context_chars=3000, topic_k=5, candidate_k=50,
                        ollama=dict(pending_dir=str(args.output/'bridge-unused')))
        service = WarmService(docs, settings, worker=worker)
        broker = Broker(service.folder, client)
        plan = [(IDS[0], None, m) for m in ('A', 'B')]
        plan += [(qid, b, m) for qid in IDS for b in (1, 3, 5, 10) for m in ('A', 'B')]
        for index, (qid, budget, mode) in enumerate(plan):
            service.start()
            # Explicit successful inference immediately before starting the clock.
            warm = client.request('/api/generate', {'model': client.model, 'prompt': 'Say OK.',
                'stream': True, 'keep_alive': '5m', 'options': {**client.options, 'num_predict': 1}},
                end=time.perf_counter()+600)
            if warm.get('done') is not True:
                raise RuntimeError('Generator warmup did not complete')
            started = time.perf_counter()
            result = service.request(queries[qid], budget or 600, mode)
            row = {'trial': index+1, 'query_id': qid, 'question': queries[qid],
                   'mode': mode, 'deadline_s': budget, 'reference_answer': refs[qid[2:]],
                   'manual_correctness': None, 'result': result}
            row['result_type'] = ('answer' if result['output_type'] == 'answer' else
                                  'sources_only' if result.get('evidence') else 'error')
            row['errors'] = [result[k] for k in ('error', 'worker_error') if result.get(k)]
            if result.get('status') in ('invalid_structure', 'invalid_citations', 'incomplete_generation'):
                row['errors'].append(result['status'])
            path = args.output/f'trial-{index+1:02d}.published.json'
            atomic_json(path, row)
            with path.open('r+b') as f:
                f.flush()
                os.fsync(f.fileno())
            print(json.dumps({'event': 'publication', **row}, ensure_ascii=False), flush=True)
            row['publication_ms'] = (time.perf_counter()-started)*1000
            row['late'] = budget is not None and row['publication_ms'] > budget*1000
            row['overshoot_ms'] = max(0, row['publication_ms']-budget*1000) if budget else None
            records.append(row)
            summarize(args.output, records)
            job = service.folder/f'job-{service.counter:05d}'
            row['stages'] = load(job/'stages.json') if (job/'stages.json').exists() else None
            settled = broker.settle(job)
            row['server_completion'] = settled
            first = settled.get('first_text_at')
            row['ttft_ms'] = (first-started)*1000 if first else None
            row['ollama_settled_ms'] = (settled['finished_at']-started)*1000 if 'finished_at' in settled else None
            row['answer_ready_ms'] = result['actual_return_ms'] if row['result_type'] == 'answer' else None
            summarize(args.output, records)
        atomic_json(args.output/'status.json', {'status': 'complete', 'completed': len(records)})
    except Exception as exc:
        atomic_json(args.output/'status.json', {'status': 'blocked' if not records else 'stopped',
                    'error': f'{type(exc).__name__}: {exc}', 'completed': len(records)})
        raise
    finally:
        summarize(args.output, records)
        if broker:
            broker.stop.set()
            broker.thread.join(timeout=1)
        if service:
            service.close()


if __name__ == '__main__':
    main()
