"""One warm indexed worker, atomic completed snapshots, bounded cancellation."""
import json
import math
import multiprocessing as mp
import os
import tempfile
import threading
import time
from pathlib import Path
from run_bm25 import ROOT

from local_rag import INSUFFICIENT, LocalRetrieval, OllamaLocal, generate, make_context, make_prompt, valid_snapshot


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False) + '\n', encoding='utf-8')
    retry_end = time.perf_counter() + .02
    while True:
        try:
            os.replace(temp, path)
            break
        except PermissionError:
            if time.perf_counter() >= retry_end:
                raise
            time.sleep(.001)


def evidence_snapshot(retrieval, engine, settings):
    evidence = make_context(retrieval, engine.by_id, settings['evidence_k'], settings['context_chars'])
    return {'retrieval': retrieval, 'evidence': evidence, 'evidence_ids': [e['doc_id'] for e in evidence],
            'output_type': 'evidence' if evidence else 'fallback',
            'completed_stage': retrieval['mode'], 'status': 'retrieved' if evidence else 'insufficient_evidence',
            'answer': None if evidence else INSUFFICIENT}


def real_worker(folder, documents, settings):
    """Runtime sees only corpus and query text, never qrels/query-topic metadata."""
    folder = Path(folder)
    start = time.perf_counter()
    engine = LocalRetrieval(documents)
    client = OllamaLocal(**settings['ollama'])
    seen = {p.name for p in folder.glob('job-*')}
    atomic_json(folder / 'ready.json', {'index_setup_ms': (time.perf_counter()-start)*1000,
                                      'documents': len(documents), 'topics': len(engine.topics)})
    while not (folder / 'stop').exists():
        pending = sorted(p for p in folder.glob('job-*/request.json') if p.parent.name not in seen)
        if not pending:
            time.sleep(.005)
            continue
        try:
            request = json.loads(pending[0].read_text(encoding='utf-8'))
        except (PermissionError, FileNotFoundError):
            time.sleep(.005)
            continue
        seen.add(request['job'])
        job = folder / request['job']
        client.diagnostic_callback = lambda value: atomic_json(job / 'ollama_diagnostics.json', value)
        number = 0
        def publish(snapshot):
            nonlocal number
            snapshot['completed_at'] = time.perf_counter()
            atomic_json(job / f'{number}.json', snapshot)
            number += 1
        try:
            modes = ['flat', 'hierarchical'] if request['pipeline'] == 'progressive' else [request['pipeline']]
            latest = None
            for mode in modes:
                if time.perf_counter() >= request['work_end']:
                    break
                retrieved = engine.search(request['query'], mode, settings['topic_k'], settings['candidate_k'])
                latest = evidence_snapshot(retrieved, engine, settings)
                publish(latest)
            if latest is not None and latest['evidence'] and request['generate'] and time.perf_counter() < request['work_end']:
                atomic_json(job / 'generation_started.json', {'at': time.perf_counter()})
                latest = generate(latest, request['query'], client, request['work_end'])
                publish(latest)
        except Exception as exc:
            atomic_json(job / 'error.json', {'error': f'{type(exc).__name__}: {exc}'})
        atomic_json(job / 'done.json', {'at': time.perf_counter()})


class DeadlineService:
    """At most one owned process; killed jobs are reaped before another can start.

    Index warmup is explicit and outside request budgets. No executor shutdown
    ever waits indefinitely for a blocked callable. File publication is atomic;
    the supervisor never blocks on a partially written IPC frame.
    """
    def __init__(self, documents, settings, worker=real_worker, worker_data=None):
        self.documents, self.settings = documents, settings
        self.corpus_ids = {d['id'] for d in documents}
        self.worker, self.worker_data = worker, worker_data
        client = OllamaLocal(**settings['ollama'])
        self.generation_settings, self.model_identity = client.options, client.model_identity
        cache = ROOT / '.cache/rag-workers'
        cache.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='worker-', dir=cache)
        self.folder = Path(self.temp.name)
        self.process, self.counter = None, 0
        self.setup_history = []
        self._request_lock = threading.Lock()

    def start(self):
        if self.process is not None and self.process.is_alive():
            return
        for name in ('ready.json', 'stop'):
            (self.folder / name).unlink(missing_ok=True)
        start = time.perf_counter()
        args = (str(self.folder), self.documents, self.settings) if self.worker_data is None else (str(self.folder), self.worker_data)
        self.process = mp.get_context('spawn').Process(target=self.worker, args=args, daemon=True)
        self.process.start()
        while not (self.folder / 'ready.json').exists():
            if not self.process.is_alive() or time.perf_counter()-start > 15:
                self.stop_worker()
                raise RuntimeError('Worker failed to initialize within 15 seconds')
            time.sleep(.005)
        ready = json.loads((self.folder / 'ready.json').read_text(encoding='utf-8'))
        self.setup_history.append({**ready, 'spawn_and_setup_ms': (time.perf_counter()-start)*1000})

    def stop_worker(self):
        start = time.perf_counter()
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=.025)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=.025)
            if self.process.is_alive():
                raise RuntimeError('Worker termination unconfirmed; refusing further jobs')
            self.process.close()
            self.process = None
        return (time.perf_counter()-start)*1000

    def request(self, query, budget, pipeline='progressive', generate_answer=True, on_evidence=None):
        """Run one request. Callers own the lifecycle and any evidence callback."""
        if not isinstance(query, str) or len(query) > 4000 or not math.isfinite(budget) or budget < .02:
            raise ValueError('Query must be <=4000 characters and budget finite and >=0.02 seconds')
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError('DeadlineService supports one request at a time')
        try:
            return self._request(query, budget, pipeline, generate_answer, on_evidence)
        finally:
            self._request_lock.release()

    def _request(self, query, budget, pipeline, generate_answer, on_evidence):
        if self.process is None or not self.process.is_alive():
            raise RuntimeError('Call start() to explicitly warm the indexed worker first')
        start = time.perf_counter()
        self.counter += 1
        job_id = f'job-{self.counter:05d}'
        job = self.folder / job_id
        job.mkdir()
        end = start + budget
        work_end = end - min(.05, budget/4)
        atomic_json(job / 'request.json', {'job': job_id, 'query': query,
                    'work_end': work_end, 'pipeline': pipeline, 'generate': generate_answer})
        latest, first, number, timed_out = None, None, 0, False
        while True:
            while time.perf_counter() < work_end and (job / f'{number}.json').exists():
                try:
                    candidate = json.loads((job / f'{number}.json').read_text(encoding='utf-8'))
                except (PermissionError, FileNotFoundError):
                    break
                number += 1
                if candidate['completed_at'] <= work_end and valid_snapshot(candidate, self.corpus_ids):
                    observed_at = time.perf_counter()
                    if observed_at >= work_end:
                        break
                    latest = candidate
                    if first is None and candidate['evidence']:
                        first = (observed_at-start)*1000
                        if on_evidence:
                            on_evidence(candidate)
            if time.perf_counter() >= work_end:
                timed_out = True
                break
            if (job / 'done.json').exists():
                if (job / f'{number}.json').exists():
                    time.sleep(.001)
                    continue
                break
            if not self.process.is_alive():
                break
            time.sleep(min(.005, max(0, work_end-time.perf_counter())))
        cleanup_ms = self.stop_worker() if timed_out or not self.process.is_alive() else 0.0
        if latest is None:
            latest = {'retrieval': {'results': []}, 'evidence': [], 'evidence_ids': [],
                      'answer': INSUFFICIENT, 'status': 'budget_exhausted_no_evidence' if timed_out else 'no_completed_evidence',
                      'completed_stage': 'none', 'output_type': 'fallback'}
        error = job / 'error.json'
        if error.exists():
            latest['worker_error'] = json.loads(error.read_text(encoding='utf-8'))['error']
            latest['status'] = 'worker_error'
        diagnostics = job / 'ollama_diagnostics.json'
        if diagnostics.exists():
            latest['ollama_diagnostics'] = json.loads(diagnostics.read_text(encoding='utf-8'))
        if timed_out:
            latest['supervisor_error'] = 'TimeoutError: overall request work budget exhausted'
        result = {**latest, 'query': query, 'requested_deadline_s': budget, 'time_to_first_evidence_ms': first,
                'timed_out': timed_out, 'cleanup_ms': cleanup_ms, 'worker_terminated': self.process is None,
                'condition': 'warm indexed worker; Ollama model residency not assumed',
                'pipeline': pipeline, 'snapshots_received': number,
                'generation_stage_attempted': (job / 'generation_started.json').exists(),
                'model_requested': self.settings.get('ollama', {}).get('model'),
                'generation_settings': self.generation_settings, 'model_identity': self.model_identity,
                'prompt': latest['prompt'] if 'prompt' in latest else make_prompt(query, latest.get('evidence', []))}
        elapsed = (time.perf_counter()-start)*1000
        return {**result, 'actual_return_ms': elapsed, 'overshoot_ms': max(0, elapsed-budget*1000)}

    def close(self):
        self.stop_worker()
        if not self.folder.resolve().is_relative_to((ROOT / '.cache/rag-workers').resolve()):
            raise RuntimeError('Refusing cleanup outside the owned worker directory')
        self.temp.cleanup()

    def __enter__(self):
        try:
            self.start()
        except Exception:
            self.close()
            raise
        return self

    def __exit__(self, *args):
        self.close()
