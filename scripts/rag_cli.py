"""Milestone 2 CLI and small, checkpointed dev experiments."""
import argparse
import csv
import hashlib
import http.client
import json
import math
import platform
import random
import sys
import time
import uuid
from pathlib import Path

from compare_retrieval import environment, latency_summary
from deadline_rag import DeadlineService, atomic_json
from local_rag import LocalRetrieval, OllamaLocal, local_model_identity
from retrieval_utils import digest
from run_bm25 import ROOT, read_jsonl


def inputs(evaluate=False):
    names = ['corpus.jsonl', 'queries_dev.jsonl']
    if evaluate:
        names.append('qrels_dev.tsv')
    base = ROOT / 'data/benchmark'
    manifest = json.loads((base / 'benchmark_manifest.json').read_text(encoding='utf-8'))
    hashes = {name: digest(base / name) for name in names}
    if any(value != manifest['output_sha256'][name] for name, value in hashes.items()):
        raise ValueError('Frozen benchmark hash mismatch')
    return hashes


def probe(client):
    info = {'local_model': client.model_identity, 'options': client.options,
            'model_residency': 'unknown', 'server_available': False}
    for path, key in [('/api/version', 'version'), ('/api/tags', 'tags'), ('/api/ps', 'running')]:
        start = time.perf_counter()
        try:
            info[key] = client.request(path, end=start+3)
            info['server_available'] = True
        except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
            info[key] = {'error': f'{type(exc).__name__}: {exc}'}
        info[key + '_ms'] = (time.perf_counter()-start)*1000
    matches = [m for m in info.get('tags', {}).get('models', []) if m.get('name') == client.model]
    info['server_model_identity'] = matches[0] if matches else None
    if any(m.get('remote_host') for m in matches):
        raise ValueError('Cloud-hosted model alias rejected')
    if 'models' in info.get('running', {}):
        info['model_residency'] = 'warm' if any(m.get('name') == client.model for m in info['running']['models']) else 'cold'
    return info


class Checkpoints:
    def __init__(self, folder, config, resume):
        self.folder = folder
        code = {p: digest(ROOT / 'scripts' / p) for p in
                ('rag_cli.py', 'local_rag.py', 'deadline_rag.py', 'run_bm25.py', 'retrieval_utils.py', 'evaluation.py')}
        self.manifest = {'config': config, 'input_sha256': inputs(config['command'] == 'compare'),
                         'code_sha256': code, 'model_identity': local_model_identity(config['model']),
                         'python': platform.python_version(), 'clock': vars(time.get_clock_info('perf_counter'))}
        self.key = hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()
        if folder.exists():
            if not resume:
                raise ValueError('Output exists; use --resume with identical configuration or choose a new directory')
            old = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
            if old != self.manifest:
                raise ValueError('Resume rejected: configuration/input/code/model identity mismatch')
        else:
            folder.mkdir(parents=True)
            (folder / 'items').mkdir()
            atomic_json(folder / 'manifest.json', self.manifest)
            atomic_json(folder / 'environment.json', environment())
        self.records = {}
        for path in (folder / 'items').glob('*.json'):
            record = json.loads(path.read_text(encoding='utf-8'))
            payload = json.dumps(record['result'], sort_keys=True).encode()
            if record['fingerprint'] != self.key or record['result_sha256'] != hashlib.sha256(payload).hexdigest():
                raise ValueError('Invalid checkpoint identity or content hash')
            self.records[path.stem] = record['result']

    def save(self, key, result):
        if key in self.records:
            raise ValueError('Refusing to overwrite a completed checkpoint')
        atomic_json(self.folder / 'items' / (key + '.json'),
                    {'fingerprint': self.key, 'result': result,
                     'result_sha256': hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()})
        self.records[key] = result


def write_table(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(checkpoints, documents, queries, settings):
    from evaluation import evaluate, load_dev
    chosen = sorted(random.Random(42).sample(sorted(queries, key=lambda q: q['id']), 30), key=lambda q: q['id'])
    start = time.perf_counter()
    engine = LocalRetrieval(documents)
    setup_ms = (time.perf_counter()-start)*1000
    for mode in ('flat', 'hierarchical'):
        # Explicit warm indexed service; no generation or neural inference.
        engine.search(chosen[0]['text'], mode, settings['topic_k'], settings['candidate_k'])
        for q in chosen:
            key = mode + '-' + q['id']
            if key not in checkpoints.records:
                found = engine.search(q['text'], mode, settings['topic_k'], settings['candidate_k'])
                checkpoints.save(key, {'query_id': q['id'], 'query': q['text'], **found})
    # Only the evaluator sees qrels, after retrieval. No qrels enter the engine.
    _, _, relevant = load_dev(ROOT / 'data/benchmark')
    rows = []
    for mode in ('flat', 'hierarchical'):
        records = [checkpoints.records[mode + '-' + q['id']] for q in chosen]
        ranking = {r['query_id']: [(v['doc_id'], v['score']) for v in r['results']] for r in records}
        metrics, per_query = evaluate(ranking, chosen, relevant, set(engine.by_id))
        atomic_json(checkpoints.folder / (mode + '_evaluation.json'),
                    {'metrics': metrics, 'per_query': per_query, 'query_ids': [q['id'] for q in chosen],
                     'index_setup_ms_this_invocation': setup_ms,
                     'condition': 'warm indexed service; topic-scoped document index construction included in hierarchical query time'})
        rows.append({'method': mode, 'queries': 30, **{f'{m}@{k}': v for k, ms in metrics.items() for m, v in ms.items()},
                     **latency_summary([r['retrieval_ms'] for r in records]),
                     'mean_eligible_documents': sum(r['eligible_document_count'] for r in records)/30})
    write_table(checkpoints.folder / 'comparison.csv', rows)
    print(json.dumps(rows, indent=2))


def outcome_kind(result):
    if result.get('output_type') == 'not_run':
        return 'skipped'
    diagnostic = result.get('ollama_diagnostics', {})
    error = result.get('error', diagnostic.get('error', ''))
    if diagnostic.get('phase') in ('before_connect', 'connecting', 'before_transmission') and error:
        return 'connection_failure'
    if result.get('timed_out') or error.startswith('TimeoutError:'):
        return 'timeout'
    return 'error' if error or result.get('worker_error') else 'completed'


def smoke(checkpoints, documents, queries, settings, deadline_mode):
    chosen = [sorted(queries, key=lambda q: q['id'])[i] for i in (0, 200, 400)]
    tasks = [(q, deadline) for q in chosen for deadline in ((1, 3, 5, 10) if deadline_mode else (30,))]
    missing = [(q, b) for q, b in tasks if f"{q['id']}-{b}" not in checkpoints.records]
    blocked = None
    if missing:
        client = OllamaLocal(**settings['ollama'])
        identity = probe(client)
        # Do not overwrite the original preflight if resuming after completed calls.
        preflight = checkpoints.folder / 'ollama_preflight.json'
        if preflight.exists():
            original = json.loads(preflight.read_text(encoding='utf-8'))
            if original.get('server_model_identity') != identity.get('server_model_identity'):
                raise ValueError('Resume rejected: server model identity changed')
        else:
            atomic_json(preflight, identity)
        service = DeadlineService(documents, settings)
        try:
            slow = any(r.get('actual_return_ms', 0) > 15000 or r.get('timed_out') for r in checkpoints.records.values())
            for q, budget in missing:
                key = f"{q['id']}-{budget}"
                if client.pending_file.exists():
                    blocked = str(client.pending_file)
                    print('Batch paused: unconfirmed server request; recover before --resume:', blocked, flush=True)
                    break
                if slow and not deadline_mode:
                    checkpoints.save(key, {'query_id': q['id'], 'status': 'skipped_after_slow_unrestricted_call',
                                           'output_type': 'not_run', 'requested_deadline_s': budget})
                    continue
                service.start()  # reinitialize only if a prior timed-out worker was reaped
                early_dir = checkpoints.folder / 'early'
                early_dir.mkdir(exist_ok=True)
                result = service.request(q['text'], budget, 'progressive' if deadline_mode else 'flat',
                    on_evidence=lambda snapshot: atomic_json(early_dir / (key + '.json'), snapshot))
                result['query_id'] = q['id']
                result['generation_model_condition_before_batch'] = identity['model_residency']
                result['outcome_kind'] = outcome_kind(result)
                result['worker_setup_excluded_from_budget'] = list(service.setup_history)
                checkpoints.save(key, result)
                print(f"{key}: {result['status']}, {result['output_type']}, {result['actual_return_ms']:.1f} ms", flush=True)
                slow = result['actual_return_ms'] > 15000 or result['timed_out']
            atomic_json(checkpoints.folder / ('worker_setup-' + uuid.uuid4().hex + '.json'),
                        {'setups_this_invocation': service.setup_history, 'blocked_by_pending': blocked,
                        'scope': 'spawn and retrieval index setup before request budgets; no Ollama preload/warmup'})
        finally:
            service.close()
    rows = []
    for q, budget in tasks:
        r = checkpoints.records.get(f"{q['id']}-{budget}",
            {'status': 'skipped_pending_recovery', 'output_type': 'not_run'})
        rows.append({'query_id': q['id'], 'deadline_s': budget, 'status': r['status'],
                     'outcome_kind': outcome_kind(r),
                     'completed_stage': r.get('completed_stage'), 'output_type': r['output_type'],
                     'return_ms': r.get('actual_return_ms'), 'overshoot_ms': r.get('overshoot_ms'),
                     'time_to_first_evidence_ms': r.get('time_to_first_evidence_ms'),
                     'evidence_count': len(r.get('evidence_ids', []))})
    write_table(checkpoints.folder / 'comparison.csv', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['probe', 'retrieve', 'rag', 'deadline', 'compare', 'rag-smoke', 'deadline-smoke'])
    parser.add_argument('--query', default='')
    parser.add_argument('--mode', choices=['flat', 'hierarchical'], default='flat')
    parser.add_argument('--deadline', type=int, choices=[1, 3, 5, 10], default=5)
    parser.add_argument('--budget', type=float, default=None,
                        help='Overall seconds for one ordinary rag query (default 120); rag only')
    parser.add_argument('--topic-k', type=int, default=5)
    parser.add_argument('--candidate-k', type=int, default=50)
    parser.add_argument('--evidence-k', type=int, default=3)
    parser.add_argument('--context-chars', type=int, default=3000)
    parser.add_argument('--model', default='qwen2.5-coder:3b')
    parser.add_argument('--base-url', default='http://127.0.0.1:11434')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.budget is not None and (args.command != 'rag' or not math.isfinite(args.budget) or args.budget < .02):
        parser.error('--budget requires rag and a finite value >= 0.02')
    if args.command == 'rag' and args.budget is None:
        args.budget = 120.0
    if min(args.topic_k, args.candidate_k, args.evidence_k, args.context_chars) < 1:
        parser.error('Budgets must be positive')
    if args.command in ('rag', 'deadline', 'retrieve') and not args.query.strip():
        parser.error('--query is required')
    config = {k: v for k, v in vars(args).items() if k not in ('output', 'resume')}
    config['protocol'] = {'comparison_queries': 30, 'selection_seed': 42,
                          'smoke_dev_sorted_positions': [0, 200, 400], 'deadlines_s': [1, 3, 5, 10],
                          'ordinary_call_cap_s': 30, 'stop_unrestricted_after_s': 15,
                          'clock': 'monotonic high-resolution perf_counter'}
    checkpoints = Checkpoints(args.output, config, args.resume)
    settings = {'topic_k': args.topic_k, 'candidate_k': args.candidate_k,
                'evidence_k': args.evidence_k, 'context_chars': args.context_chars,
                'ollama': {'model': args.model, 'base_url': args.base_url}}
    if args.command == 'rag':
        settings['ollama'].update(connect_timeout=args.budget, read_timeout=args.budget)
    if args.command == 'probe':
        if 'probe' not in checkpoints.records:
            checkpoints.save('probe', probe(OllamaLocal(**settings['ollama'])))
        print(json.dumps(checkpoints.records['probe'], indent=2))
        return
    documents = read_jsonl(ROOT / 'data/benchmark/corpus.jsonl')
    if args.command in ('compare', 'rag-smoke', 'deadline-smoke'):
        queries = read_jsonl(ROOT / 'data/benchmark/queries_dev.jsonl')
        if args.command == 'compare':
            compare(checkpoints, documents, queries, settings)
        else:
            smoke(checkpoints, documents, queries, settings, args.command == 'deadline-smoke')
    elif 'request' not in checkpoints.records:
        if args.command == 'retrieve':
            checkpoints.save('request', LocalRetrieval(documents).search(args.query, args.mode, args.topic_k, args.candidate_k))
        else:
            with DeadlineService(documents, settings) as service:
                def early(snapshot):
                    atomic_json(checkpoints.folder / 'early_evidence.json', snapshot)
                    print('Published completed evidence:', checkpoints.folder / 'early_evidence.json', flush=True)
                result = service.request(args.query, args.deadline if args.command == 'deadline' else args.budget,
                                         'progressive' if args.command == 'deadline' else args.mode,
                                         on_evidence=early)
                result['worker_setup'] = service.setup_history
                checkpoints.save('request', result)
        print(json.dumps(checkpoints.records['request'], indent=2))


if __name__ == '__main__':
    main()
