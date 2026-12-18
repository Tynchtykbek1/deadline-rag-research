"""Twelve isolated cold-model trials. Windows CMD only; no shared-server calls."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time
import uuid

from deadline_rag import DeadlineService, atomic_json
from local_rag import OllamaLocal, archive_pending
from rag_cli import Checkpoints, outcome_kind, write_table
from retrieval_utils import digest
from run_bm25 import ROOT, read_jsonl
from windows_job import OwnedJob

DEFAULT_MODEL = 'qwen2.5-coder:3b'


def child_environment(port):
    if port == 11434 or not 1024 <= port <= 65535:
        raise ValueError('Dedicated non-default port required')
    env = os.environ.copy()
    env.update(OLLAMA_HOST=f'127.0.0.1:{port}', OLLAMA_NO_CLOUD='1', OLLAMA_NOPRUNE='1',
               OLLAMA_MODELS=os.environ.get('OLLAMA_MODELS', str(Path.home() / '.ollama/models')))
    return env


def reserve_port():
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    if port == 11434:
        sock.close()
        raise RuntimeError('Refusing default server port')
    return sock, port


def owns_listener(port, pid):
    """Do not send even a readiness request until the listener PID is ours."""
    if port == 11434 or not pid:
        raise RuntimeError('Invalid ownership identity')
    executable = str(Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32/netstat.exe')
    output = subprocess.run([executable, '-ano', '-p', 'tcp'], capture_output=True,
                            text=True, timeout=2, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if output.returncode or output.stderr or 'Proto' not in output.stdout:
        raise RuntimeError('TCP ownership check unavailable')
    found = False
    for line in output.stdout.splitlines():
        fields = line.split()
        if fields and fields[0] == 'TCP':
            if len(fields) != 5:
                raise RuntimeError('Unrecognized TCP ownership row')
            if fields[1].rsplit(':', 1)[-1] == str(port) and fields[3] == 'LISTENING':
                if fields[1] != f'127.0.0.1:{port}' or int(fields[4]) != pid:
                    raise RuntimeError('Dedicated port belongs to another process; abort')
                found = True
    return found


def ready(job, client, timeout=30):
    started = time.perf_counter()
    end = started + timeout
    while time.perf_counter() < end:
        if job.accounting()['ActiveProcesses'] == 0:
            raise RuntimeError('Dedicated server exited before readiness')
        if owns_listener(client.port, job.pid):
            try:
                tags = client.request('/api/tags', end=min(end, time.perf_counter()+1))
            except (OSError, ValueError):
                time.sleep(.05)
                continue
            matches = [m for m in tags.get('models', []) if m.get('name') == client.model]
            if not matches or any(m.get('remote_host') for m in matches):
                raise RuntimeError('Installed local model missing; no downloads permitted')
            running = client.request('/api/ps', end=min(end, time.perf_counter()+1))
            if running.get('models') != []:
                raise RuntimeError('Dedicated server is not cold; abort')
            return {'server_readiness_ms': (time.perf_counter()-started)*1000,
                    'server_model_identity': matches[0], 'model_residency': 'cold'}
        time.sleep(.05)
    raise TimeoutError('Dedicated server readiness exceeded 30 seconds')


def flush_json(path, value):
    atomic_json(path, value)
    with path.open('r+b') as f:
        f.flush()
        os.fsync(f.fileno())


def cleanup_owned(job, service, client):
    # A second Ctrl+C must not interrupt the bounded ownership cleanup.
    prior = signal.signal(signal.SIGINT, signal.SIG_IGN)
    started = time.perf_counter()
    try:
        tree = job.shutdown(timeout=10)
        if service is not None:
            service.close()
        if client.pending_file.exists():
            archive_pending(client.pending_file, recovery='dedicated Job verified empty', tree=tree)
            client.pending_file.unlink()
        return {**tree, 'cleanup_ms': (time.perf_counter()-started)*1000}
    finally:
        job.close()
        signal.signal(signal.SIGINT, prior)


def run_case(checkpoints, query, budget, documents, executable, emit, model=DEFAULT_MODEL):
    key = f"{query['id']}-{budget}"
    attempt = checkpoints.folder / 'attempts' / (key + '-' + uuid.uuid4().hex)
    attempt.mkdir(parents=True)
    active = checkpoints.folder / 'active-case.json'
    started = time.perf_counter()
    reservation, port = reserve_port()
    client = OllamaLocal(model=model, base_url=f'http://127.0.0.1:{port}', pending_dir=attempt / 'pending')
    job, service, result, failure = None, None, None, None
    flush_json(active, {'key': key, 'attempt': str(attempt), 'port': port,
                        'state': 'ownership/cleanup must be confirmed before resume'})
    try:
        job = OwnedJob()
        reservation.close()
        spawn_start = time.perf_counter()
        job.start(executable, child_environment(port))
        spawn_ms = (time.perf_counter()-spawn_start)*1000
        atomic_json(attempt / 'owner.json', {'server_pid': job.pid, 'port': port,
                    'ownership': 'suspended process assigned to non-breakaway kill-on-close Job'})
        readiness = ready(job, client)
        readiness['server_spawn_ms'] = spawn_ms
        settings = {'topic_k': 5, 'candidate_k': 50, 'evidence_k': 3, 'context_chars': 3000,
                    'ollama': {'model': client.model, 'base_url': f'http://127.0.0.1:{port}',
                               'pending_dir': str(client.pending_dir)}}
        service = DeadlineService(documents, settings)
        service.start()
        if not owns_listener(port, job.pid):
            raise RuntimeError('Lost listener ownership before request')
        request_start = time.perf_counter()
        result = service.request(query['text'], budget, 'progressive',
            on_evidence=lambda value: flush_json(attempt / 'early_evidence.json', value))
        result.update(query_id=query['id'], isolation='isolated cold-model', **readiness,
                      setup_excluded_from_budget=service.setup_history)
        attempted = result['generation_stage_attempted']
        result['generation_attempt_reason'] = ('worker entered structured generation' if attempted else
            'worker failed before generation' if result.get('worker_error') else
            'no retrieved evidence' if not result.get('evidence_ids') else 'work budget exhausted before generation')
        phase = result.get('ollama_diagnostics', {}).get('phase')
        result['http_request_transmission'] = ('confirmed' if phase in ('response_headers', 'response_stream')
            else 'not_sent' if phase in ('before_connect', 'connecting', 'before_transmission')
            else 'unknown' if attempted else 'not_attempted')
        result['outcome_kind'] = outcome_kind(result)
        flush_json(attempt / 'response.json', result)
        # Publish selected response before any dedicated-server cleanup.
        emit(json.dumps({'case': key, 'event': 'response', 'result': result}, ensure_ascii=False))
        result['response_publication_ms'] = (time.perf_counter()-request_start)*1000
        result['publication_overshoot_ms'] = max(0, result['response_publication_ms']-budget*1000)
        atomic_json(attempt / 'publication.json', {'response_publication_ms': result['response_publication_ms']})
    except BaseException as exc:
        failure = exc
        atomic_json(attempt / 'failure.json', {'error': f'{type(exc).__name__}: {exc}'})
    finally:
        reservation.close()
        if job is not None:
            try:
                cleanup = cleanup_owned(job, service, client)
                atomic_json(attempt / 'cleanup.json', cleanup)
            except BaseException as exc:
                atomic_json(attempt / 'cleanup_failure.json', {'error': f'{type(exc).__name__}: {exc}'})
                raise RuntimeError('Cleanup unconfirmed: batch stopped; active-case guard retained') from exc
        else:
            cleanup = {'verified': True, 'cleanup_ms': 0, 'method': 'no child created'}
        if result is not None:
            result.update(server_cleanup=cleanup, total_case_ms=(time.perf_counter()-started)*1000,
                          response_publication_ms=result.get('response_publication_ms'), attempt=str(attempt))
            checkpoints.save(key, result)
        active.unlink()
    if failure is not None:
        raise failure
    emit(f"{key}: response={result['response_publication_ms']:.1f} ms, cleanup={cleanup['cleanup_ms']:.1f} ms, total={result['total_case_ms']:.1f} ms")


def summary(checkpoints):
    rows = [{'case': key, 'status': r['status'], 'outcome': r['outcome_kind'],
             'output_type': r['output_type'], 'generation_attempted': r['generation_stage_attempted'],
             'reason': r['generation_attempt_reason'], 'return_ms': r['actual_return_ms'],
             'publication_ms': r.get('response_publication_ms'), 'overshoot_ms': r['overshoot_ms'],
             'publication_overshoot_ms': r.get('publication_overshoot_ms'),
             'first_evidence_ms': r['time_to_first_evidence_ms'],
             'readiness_ms': r['server_readiness_ms'],
             'index_setup_ms': sum(s['spawn_and_setup_ms'] for s in r['setup_excluded_from_budget']),
             'cleanup_ms': r['server_cleanup']['cleanup_ms'], 'total_case_ms': r['total_case_ms']}
            for key, r in sorted(checkpoints.records.items())]
    if rows:
        write_table(checkpoints.folder / 'summary.csv', rows)
    atomic_json(checkpoints.folder / 'summary.json', {'protocol': 'isolated cold-model',
                'completed_cases': len(rows), 'planned_cases': 12, 'complete': len(rows) == 12, 'cases': rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--model', default=DEFAULT_MODEL,
                        help='Installed local Ollama tag (default: %(default)s)')
    args = parser.parse_args()
    if os.name != 'nt':
        parser.error('Windows Job Objects required')
    executable = shutil.which('ollama')
    if not executable:
        parser.error('Installed ollama executable required')
    lock = args.output.with_name(args.output.name + '.runner-lock')
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('x', encoding='utf-8') as f:
        f.write(str(os.getpid()))
    try:
        run_experiment(args, executable)
    finally:
        lock.unlink()


def run_experiment(args, executable):
    config = {'command': 'isolated-deadline-smoke', 'model': args.model,
              'protocol': 'isolated cold-model v1', 'positions': [0, 200, 400], 'budgets': [1, 3, 5, 10],
              'runner_sha256': digest(Path(__file__)), 'ownership_sha256': digest(ROOT / 'scripts/windows_job.py'),
              'ollama_executable_sha256': digest(Path(executable)), 'ollama_executable': executable,
              'models_directory': child_environment(20000)['OLLAMA_MODELS']}
    checkpoints = Checkpoints(args.output, config, args.resume)
    if (args.output / 'active-case.json').exists():
        raise RuntimeError('Unconfirmed prior lifecycle: active-case guard requires investigation; refusing resume')
    client = OllamaLocal(model=args.model)
    if not client.model_identity['available']:
        raise RuntimeError('Verified installed model required; no download')
    documents = read_jsonl(ROOT / 'data/benchmark/corpus.jsonl')
    queries = sorted(read_jsonl(ROOT / 'data/benchmark/queries_dev.jsonl'), key=lambda q: q['id'])
    with (args.output / 'run.log').open('a', encoding='utf-8') as log:
        def emit(text):
            log.write(text + '\n')
            log.flush()
            print(text, flush=True)
        try:
            for position in (0, 200, 400):
                for budget in (1, 3, 5, 10):
                    query = queries[position]
                    if f"{query['id']}-{budget}" not in checkpoints.records:
                        run_case(checkpoints, query, budget, documents, executable, emit, args.model)
                        summary(checkpoints)
        except BaseException as exc:
            emit(f'STOPPED: {type(exc).__name__}: {exc}')
            raise
        finally:
            summary(checkpoints)
        emit(f'Completed {len(checkpoints.records)}/12 isolated cold-model trials; summary.csv ready')


if __name__ == '__main__':
    main()
