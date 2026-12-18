"""Dev-only BM25, dense cosine, RRF, and cross-encoder comparison."""
import argparse
import csv
import importlib.metadata
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

from evaluation import evaluate, load_dev
from retrieval_utils import cache_identity, cache_key, cache_valid, digest, rrf
from run_bm25 import BM25, ROOT, read_jsonl

DENSE = 'sentence-transformers/all-MiniLM-L6-v2'
CROSS = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
METHODS = ('bm25', 'dense', 'hybrid', 'reranked')
LIMITATIONS = [
    'Incomplete qrels: unlabelled documents can also answer a query.',
    'Seven normalized answer templates are shared across topic splits (manifest).',
    'Topic-disjoint labels do not guarantee separation of aliases or related diseases; not all leakage is eliminated.',
    'Topic titles aid matching. Retrieval metrics are not medical correctness.',
    'Neural truncation loses document content; corpus is unchanged and not chunked.',
]


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def environment():
    versions = {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}
    info = {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
            'dependencies': versions, 'cpu_count': os.cpu_count(),
            'thread_environment': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'TOKENIZERS_PARALLELISM')}}
    try:
        import psutil
        mem = psutil.virtual_memory()
        info['ram'] = {'total_bytes': mem.total, 'available_bytes': mem.available}
    except ImportError:
        if os.name == 'nt':
            import ctypes
            from ctypes import wintypes
            class Memory(ctypes.Structure):
                _fields_ = [('length', wintypes.DWORD), ('load', wintypes.DWORD)] + [
                    (n, ctypes.c_ulonglong) for n in ('total', 'available', 'page_total',
                    'page_available', 'virtual_total', 'virtual_available', 'extended')]
            m = Memory()
            m.length = ctypes.sizeof(m)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                info['ram'] = {'total_bytes': m.total, 'available_bytes': m.available}
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv'],
                           capture_output=True, text=True, timeout=10)
        info['nvidia_smi'] = r.stdout.strip() or r.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        info['nvidia_smi'] = str(exc)
    return info


def audit(base, documents, queries):
    """Hash existing inputs; never load test queries or test rankings."""
    manifest = json.loads((base / 'benchmark_manifest.json').read_text(encoding='utf-8'))
    hashes = {}
    for name in ('corpus.jsonl', 'queries_dev.jsonl', 'qrels_dev.tsv', 'queries_test.jsonl', 'qrels_test.tsv'):
        hashes[name] = digest(base / name)
        if hashes[name] != manifest['output_sha256'][name]:
            raise ValueError(f'Manifest hash mismatch: {name}')
    source = ROOT / 'data/processed/ghr_3000_qa.jsonl'
    from build_benchmark import matches_text_sha256, normalize
    if not matches_text_sha256(source.read_bytes(), manifest['input_sha256']):
        raise ValueError('Processed source hash mismatch')
    hashes[source.name] = manifest['input_sha256']
    records = read_jsonl(source)
    by_id = {r['id']: r for r in records}
    if len(documents) != 3000 or len(queries) != 602 or len(records) != 3000:
        raise ValueError('Unexpected benchmark counts')
    if len({q['topic'] for q in queries}) != 212 or manifest['seed'] != 42:
        raise ValueError('Unexpected dev topics or seed')
    topics = sorted({normalize(r['topic']) for r in records})
    random.Random(42).shuffle(topics)
    if len(topics) != 1060 or {q['topic'] for q in queries} != set(topics[:212]):
        raise ValueError('Dev topics differ from seed-42 split')
    expected_dev = {f"q_{r['id']}" for r in records if normalize(r['topic']) in set(topics[:212])}
    if expected_dev != {q['id'] for q in queries}:
        raise ValueError('Dev query membership differs from source split')
    for d in documents:
        if 'question' in d:
            raise ValueError('Question field present in corpus')
        for sid in d['source_ids']:
            r = by_id[sid]
            if d['text'] != r['topic'].strip() + '\n\n' + r['answer'].strip():
                raise ValueError('Corpus differs from topic + answer')
            if not r['source_file'].endswith('.xml'):
                raise ValueError('Unexpected source file')
    hashes['benchmark_manifest.json'] = digest(base / 'benchmark_manifest.json')
    return hashes


def latency_summary(values):
    ordered = sorted(values)
    import math
    return {'mean_ms': statistics.mean(values), 'p50_ms': statistics.median(values),
            'p95_ms': ordered[math.ceil(.95 * len(ordered)) - 1]}


def load_snapshot(model_id, revision, local_files_only=False):
    from huggingface_hub import HfApi, snapshot_download
    ignores = ['onnx/*', 'openvino/*', '*.h5', '*.msgpack', '*.ot']
    # Hub 2.x validates cached snapshot completeness against the same file filters.
    cached = ROOT / '.cache/models' / ('models--' + model_id.replace('/', '--')) / 'snapshots' / revision
    if (cached / 'model.safetensors').is_file():
        ignores.append('pytorch_model.bin')
    # Prefer the exact cached snapshot, without an online model_info request.
    try:
        path = snapshot_download(model_id, revision=revision, cache_dir=str(ROOT / '.cache/models'),
                                 local_files_only=True, ignore_patterns=ignores)
    except OSError:
        if local_files_only:
            raise
    else:
        import re
        actual = Path(path).name
        if not re.fullmatch(r'[0-9a-f]{40}', actual):
            raise ValueError(f'Cached model has no actual commit revision: {path}')
        return path, actual
    info = HfApi().model_info(model_id, revision=revision)
    actual = info.sha
    if any(s.rfilename == 'model.safetensors' for s in info.siblings):
        ignores.append('pytorch_model.bin')
    path = snapshot_download(model_id, revision=actual, cache_dir=str(ROOT / '.cache/models'),
                             ignore_patterns=ignores)
    return path, actual


class Neural:
    def __init__(self, args, documents, corpus_hash, need_cross):
        import numpy as np
        import torch
        from sentence_transformers import SentenceTransformer, CrossEncoder
        self.np, self.torch, self.args = np, torch, args
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        self.device = 'cpu'
        reason = 'CPU requested or CUDA unavailable/unsupported/less than 4 GiB VRAM'
        if args.device == 'auto' and torch.cuda.is_available():
            cap = torch.cuda.get_device_capability()
            supported = f'sm_{cap[0]}{cap[1]}' in torch.cuda.get_arch_list()
            if supported and torch.cuda.get_device_properties(0).total_memory >= 4 * 1024**3:
                self.device, reason = 'cuda', 'Supported CUDA architecture and >=4 GiB VRAM'
        self.info = {'device': self.device, 'device_reason': reason,
                     'torch_threads': torch.get_num_threads(), 'torch_interop_threads': torch.get_num_interop_threads(),
                     'deterministic_algorithms': True, 'seed': 42,
                     'encoding_batch_size': args.batch_size, 'query_batch_size': 1,
                     'rerank_batch_size': args.rerank_batch_size, 'models': {}}
        t = time.perf_counter()
        path, revision = load_snapshot(DENSE, args.dense_revision, args.local_files_only)
        self.encoder = SentenceTransformer(path, device=self.device, local_files_only=True)
        self.encoder.eval()
        self.info['dense_load_download_seconds'] = time.perf_counter() - t
        limit = self.encoder.max_seq_length
        dense_guard = self.guard(self.encoder.transformers_model, limit)
        settings = {'max_seq_length': limit, 'normalize_embeddings': True, 'precision': 'float32',
                    'batch_size': args.batch_size, 'device': self.device, 'prompt': '',
                    'model_dtype': str(next(self.encoder.parameters()).dtype),
                    'tokenizer_model_max_length': self.encoder.tokenizer.model_max_length,
                    'sentence_transformers': importlib.metadata.version('sentence-transformers'),
                    'torch': torch.__version__, 'numpy': np.__version__}
        identity = cache_identity(corpus_hash, DENSE, revision, settings)
        folder = ROOT / '.cache/embeddings' / cache_key(identity)
        t = time.perf_counter()
        cache_hit = False
        if cache_valid(folder, identity):
            self.embeddings = np.load(folder / 'embeddings.npy', allow_pickle=False)
            cache_hit = True
        if not cache_hit:
            self.embeddings = self.encoder.encode([d['text'] for d in documents],
                batch_size=args.batch_size, normalize_embeddings=True, convert_to_numpy=True,
                prompt='', show_progress_bar=False).astype('float32')
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder / 'embeddings.npy', self.embeddings, allow_pickle=False)
            write_json(folder / 'metadata.json', {'identity': identity,
                       'array_sha256': digest(folder / 'embeddings.npy')})
        if self.embeddings.shape != (len(documents), self.encoder.get_embedding_dimension()):
            raise ValueError('Invalid cached embedding shape')
        if not np.isfinite(self.embeddings).all() or not np.allclose(np.linalg.norm(self.embeddings, axis=1), 1, atol=1e-5):
            raise ValueError('Invalid cached embeddings: nonfinite or not normalized')
        self.info['corpus_index_or_cache_load_seconds'] = time.perf_counter() - t
        self.info['embedding_cache_hit'] = cache_hit
        self.info['embedding_cache_identity'] = identity
        t = time.perf_counter()
        print('Dense length audit: untruncated token counts only (not model inference).', flush=True)
        lengths = [len(self.encoder.tokenizer(d['text'], truncation=False)['input_ids']) for d in documents]
        self.info['dense_truncation_audit_seconds'] = time.perf_counter() - t
        self.info['models']['dense'] = {'id': DENSE, 'revision': revision, 'effective_token_limit': limit,
            'document_token_counts_include_special_tokens': True,
            'documents_truncated': sum(n > limit for n in lengths),
            'document_truncation_rate': sum(n > limit for n in lengths) / len(lengths),
            'max_untruncated_document_tokens': max(lengths), 'forward_length_guard': dense_guard}
        # Exercise the real encode path on an over-limit corpus document, not just its tokenizer.
        long_doc = documents[max(range(len(documents)), key=lambda i: lengths[i])]
        self.encoder.encode([long_doc['text']], normalize_embeddings=True, prompt='', show_progress_bar=False)
        if dense_guard['last_sequence_length'] != min(max(lengths), limit):
            raise ValueError(f'Dense inference length mismatch: observed={dense_guard}, raw={max(lengths)}')
        self.info['models']['dense']['inference_probe'] = {
            'document_id': long_doc['id'], 'raw_tokens': max(lengths),
            'actual_forward_tokens': dense_guard['last_sequence_length']}
        self.cross = None
        self.cross_error = None
        if need_cross:
            try:
                t = time.perf_counter()
                path, revision = load_snapshot(CROSS, args.cross_revision, args.local_files_only)
                self.cross = CrossEncoder(path, device=self.device, local_files_only=True)
                self.cross.model.eval()
                tokenizer_limit = self.cross.tokenizer.model_max_length
                self.cross_limit = min(tokenizer_limit, self.cross.model.config.max_position_embeddings)
                if self.cross.max_seq_length is not None:
                    self.cross_limit = min(self.cross_limit, self.cross.max_seq_length)
                self.cross.max_seq_length = self.cross_limit
                cross_guard = self.guard(self.cross.transformers_model, self.cross_limit)
                self.info['cross_load_download_seconds'] = time.perf_counter() - t
                t = time.perf_counter()
                print('Cross-encoder length audit: untruncated token counts only (not model inference).', flush=True)
                lengths = [len(self.cross.tokenizer(d['text'], add_special_tokens=False,
                           truncation=False)['input_ids']) for d in documents]
                special = self.cross.tokenizer.num_special_tokens_to_add(pair=True)
                self.info['cross_truncation_audit_seconds'] = time.perf_counter() - t
                self.info['models']['cross'] = {'id': CROSS, 'revision': revision,
                    'effective_pair_token_limit': self.cross_limit, 'pair_special_tokens': special,
                    'document_only_truncation_rate_with_empty_query':
                        sum(n + special > self.cross_limit for n in lengths) / len(lengths),
                    'note': 'Actual query-document pair truncation measured separately for all reranked candidates; longest_first.',
                    'activation': 'CrossEncoder default; monotonic for this one-label model',
                    'forward_length_guard': cross_guard}
                long_doc = documents[max(range(len(documents)), key=lambda i: lengths[i])]
                probe_query = 'What is this condition?'
                raw = len(self.cross.tokenizer(probe_query, long_doc['text'], truncation=False)['input_ids'])
                self.cross.predict([(probe_query, long_doc['text'])], show_progress_bar=False)
                if cross_guard['last_sequence_length'] != min(raw, self.cross_limit):
                    raise ValueError('Cross-encoder inference did not apply the expected token limit')
                self.info['models']['cross']['inference_probe'] = {
                    'document_id': long_doc['id'], 'query': probe_query, 'raw_pair_tokens': raw,
                    'actual_forward_tokens': cross_guard['last_sequence_length']}
            except Exception as exc:
                self.cross = None
                self.cross_error = f'{type(exc).__name__}: {exc}'
                self.info['cross_error'] = self.cross_error
        self.sync()

    @staticmethod
    def guard(model, limit):
        """Check actual token-embedding inputs, including warmup and timed inference.

        ST 5.7 calls the HF model's forward directly, bypassing its __call__ hooks.
        The token embedding layer is called normally, so its hook sees real IDs.
        """
        stats = {'limit': limit, 'forward_batches': 0, 'max_sequence_length': 0,
                 'last_sequence_length': None, 'scope': 'actual token embedding forward, including probes/warmup/indexing/online queries'}
        def before_forward(module, args, kwargs):
            ids = kwargs.get('input_ids')
            if ids is None and args:
                ids = args[0]
            if ids is None:
                raise ValueError('Cannot verify model token limit: input_ids missing')
            length = ids.shape[-1]
            if length > limit:
                raise ValueError(f'Inference sequence length {length} exceeds effective limit {limit}')
            stats['forward_batches'] += 1
            stats['last_sequence_length'] = length
            stats['max_sequence_length'] = max(stats['max_sequence_length'], length)
        if hasattr(model, 'get_input_embeddings'):
            model = model.get_input_embeddings()
        model.register_forward_pre_hook(before_forward, with_kwargs=True)
        return stats

    def sync(self):
        if self.device == 'cuda':
            self.torch.cuda.synchronize()

    def dense(self, text, documents):
        vector = self.encoder.encode([text], batch_size=1, normalize_embeddings=True,
                                     convert_to_numpy=True, prompt='', show_progress_bar=False)[0]
        scores = self.embeddings @ vector
        order = sorted(range(len(documents)), key=lambda i: (-float(scores[i]), documents[i]['id']))[:50]
        return [(documents[i]['id'], float(scores[i])) for i in order]

    def rerank(self, text, fused, by_id):
        pairs = [(text, by_id[did]['text']) for did, _ in fused]
        scores = self.cross.predict(pairs, batch_size=self.args.rerank_batch_size, show_progress_bar=False)
        return sorted([(did, float(score)) for (did, _), score in zip(fused, scores)],
                      key=lambda x: (-x[1], x[0]))


def verify_saved(output, documents, queries, relevant, hashes):
    report = json.loads((output / 'experiment.json').read_text(encoding='utf-8'))
    if report['input_sha256'] != hashes:
        raise ValueError('Replay input hashes differ')
    checked = {}
    for method, summary in report['methods'].items():
        if summary['status'] != 'complete':
            continue
        rows = read_jsonl(output / method / 'rankings.jsonl')
        if len({r['query_id'] for r in rows}) != len(rows):
            raise ValueError('Duplicate ranking query ID')
        rankings = {r['query_id']: [(v['doc_id'], v['score']) for v in r['results']] for r in rows}
        for qid, rank in rankings.items():
            if len(rank) != 50:
                raise ValueError(f'Expected 50 candidates: {method}/{qid}')
            if rank != sorted(rank, key=lambda x: (-x[1], x[0])):
                raise ValueError(f'Non-deterministic score ordering: {method}/{qid}')
        aggregate, per_query = evaluate(rankings, queries, relevant, {d['id'] for d in documents})
        if aggregate != summary['metrics'] or per_query != read_jsonl(output / method / 'per_query.jsonl'):
            raise ValueError('Replayed metrics differ')
        if method == 'hybrid':
            b = read_jsonl(output / 'bm25/rankings.jsonl')
            d = read_jsonl(output / 'dense/rankings.jsonl')
            for br, dr in zip(b, d):
                if br['query_id'] != dr['query_id']:
                    raise ValueError('Component query order differs')
                fused = rrf(*[[(v['doc_id'], v['score']) for v in r['results']] for r in (br, dr)])
                if fused != rankings[br['query_id']]:
                    raise ValueError('RRF replay differs')
        if method == 'reranked':
            fused = {r['query_id']: {v['doc_id'] for v in r['results']}
                     for r in read_jsonl(output / 'hybrid/rankings.jsonl')}
            if any({did for did, _ in rank} != fused[qid] for qid, rank in rankings.items()):
                raise ValueError('Reranker candidates differ from top-50 RRF candidates')
        checked[method] = {'ranking_order_valid': True, 'metrics_max_absolute_difference': 0.0}
    return {'mode': 'offline saved-score replay; no model inference and no online timing', 'methods': checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--limit', type=int, help='Dev smoke test only; omit for all 602 queries')
    parser.add_argument('--device', choices=['cpu', 'auto'], default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--rerank-batch-size', type=int, default=4)
    parser.add_argument('--dense-revision', default='main', help='Resolved to actual commit before loading')
    parser.add_argument('--cross-revision', default='main')
    parser.add_argument('--local-files-only', action='store_true', help='Require cached snapshots; use actual commit revisions')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if min(args.threads, args.batch_size, args.rerank_batch_size) < 1 or (args.limit is not None and args.limit < 1):
        parser.error('Counts must be positive')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = str(args.threads)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    documents, queries, relevant = load_dev(ROOT / 'data/benchmark')
    hashes = audit(ROOT / 'data/benchmark', documents, queries)
    if args.limit:
        queries = queries[:args.limit]
    if args.verify_only:
        print(json.dumps(verify_saved(args.output, documents, queries, relevant, hashes), indent=2))
        return 0
    args.output.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config['output'] = str(args.output)
    config.update({'split': 'dev', 'rrf_constant': 60, 'retrieve_k': 50, 'rerank_k': 50,
                   'tie_break': 'ascending document ID', 'neural_query_batch_size': 1})
    report = {'config': config, 'input_sha256': hashes, 'environment': environment(),
              'code_sha256': {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')},
              'queries': len(queries), 'documents': len(documents), 'limitations': LIMITATIONS,
              'methods': {}}
    write_json(args.output / 'experiment.json', report)
    by_id = {d['id']: d for d in documents}
    t = time.perf_counter()
    bm25 = BM25(documents)
    report['bm25_index_seconds'] = time.perf_counter() - t
    neural = None
    neural_error = None
    if any(m != 'bm25' for m in args.methods):
        try:
            neural = Neural(args, documents, hashes['corpus.jsonl'], 'reranked' in args.methods)
            report['neural'] = neural.info
        except Exception as exc:
            neural_error = f'{type(exc).__name__}: {exc}'
            (args.output / 'neural_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
            print('Neural methods blocked:', neural_error, flush=True)
    # Save component runs too when fusion is requested, for offline verification.
    selected = set(args.methods)
    if 'hybrid' in selected or 'reranked' in selected:
        selected.update(('bm25', 'dense', 'hybrid'))
    for method in METHODS:
        if method not in selected:
            continue
        if method != 'bm25' and neural is None:
            report['methods'][method] = {'status': 'blocked', 'error': neural_error}
            continue
        if method == 'reranked' and neural.cross is None:
            report['methods'][method] = {'status': 'blocked', 'error': neural.cross_error}
            continue
        print(f'Running {method}: {len(queries)} dev queries', flush=True)
        def search(text):
            if method == 'bm25':
                return bm25.search(text, 50)
            dense = neural.dense(text, documents)
            if method == 'dense':
                return dense
            fused = rrf(bm25.search(text, 50), dense)
            return neural.rerank(text, fused, by_id) if method == 'reranked' else fused
        # Warm up each complete pipeline, outside online timing.
        t = time.perf_counter()
        search(queries[0]['text'])
        if neural is not None:
            neural.sync()
        warmup_seconds = time.perf_counter() - t
        rankings, latencies = {}, []
        for i, q in enumerate(queries):
            if neural is not None:
                neural.sync()
            t = time.perf_counter()
            ranked = search(q['text'])
            if neural is not None:
                neural.sync()
            latencies.append((time.perf_counter() - t) * 1000)
            rankings[q['id']] = ranked
            if (i + 1) % 10 == 0:
                print(f'  {i + 1}/{len(queries)}', flush=True)
        aggregate, per_query = evaluate(rankings, queries, relevant, set(by_id))
        folder = args.output / method
        folder.mkdir()
        write_jsonl(folder / 'rankings.jsonl', [{'query_id': qid, 'results': [
            {'doc_id': did, 'rank': i, 'score': score} for i, (did, score) in enumerate(rank, 1)]}
            for qid, rank in rankings.items()])
        write_jsonl(folder / 'per_query.jsonl', per_query)
        write_jsonl(folder / 'latencies.jsonl', [{'query_id': q['id'], 'online_ms': ms}
                    for q, ms in zip(queries, latencies)])
        timing = {**latency_summary(latencies), 'warmup_seconds': warmup_seconds,
                  'scope': 'Online batch-one query: tokenization/encoding, retrieval, sorting, fusion and reranking as applicable; includes device synchronization and forward-length guard; excludes loading/indexing, corpus embeddings, probes, warmup, file I/O, evaluation and truncation audit.',
                  'device': 'cpu' if method == 'bm25' else neural.device,
                  'query_batch_size': 1, 'threads': 1 if method == 'bm25' else args.threads,
                  'rerank_batch_size': args.rerank_batch_size if method == 'reranked' else None}
        report['methods'][method] = {'status': 'complete', 'metrics': aggregate, 'timing': timing}
        if method == 'bm25' and not args.limit:
            control = json.loads((ROOT / 'results/bm25_dev/metrics.json').read_text(encoding='utf-8'))
            delta = max(abs(aggregate[k][m] - control['metrics'][k][m]) for k in aggregate for m in aggregate[k])
            if delta > 1e-12:
                raise ValueError(f'BM25 control mismatch: {delta}')
            old = {r['query_id']: r for r in read_jsonl(ROOT / 'results/bm25_dev/rankings.jsonl')}
            same = all([did for did, _ in rankings[qid][:10]] == [r['doc_id'] for r in row['results']]
                       for qid, row in old.items())
            if not same:
                raise ValueError('BM25 control top-10 ranking mismatch')
            report['bm25_control'] = {'metrics_max_absolute_difference': delta,
                                      'all_602_top10_rankings_identical': same,
                                      'top10_max_absolute_score_difference': max(
                                          abs(rankings[qid][i][1] - item['score'])
                                          for qid, row in old.items() for i, item in enumerate(row['results']))}
        if method == 'reranked':
            # Offline, after timing: pair budgets depend on the actual query.
            components = read_jsonl(args.output / 'hybrid/rankings.jsonl')
            qtext = {q['id']: q['text'] for q in queries}
            truncated = total = 0
            affected = set()
            for row in components:
                for item in row['results']:
                    pair = neural.cross.tokenizer(qtext[row['query_id']], by_id[item['doc_id']]['text'], truncation=False)
                    total += 1
                    if len(pair['input_ids']) > neural.cross_limit:
                        truncated += 1
                        affected.add(item['doc_id'])
            report['neural']['models']['cross']['evaluated_pair_truncation'] = {
                'pairs': total, 'truncated_pairs': truncated, 'rate': truncated / total,
                'unique_documents_truncated': len(affected)}
        write_json(args.output / 'experiment.json', report)
    write_json(args.output / 'experiment.json', report)
    columns = ['method', 'status'] + [f'{m}@{k}' for k in (1, 5, 10) for m in ('precision', 'recall', 'ndcg')] + ['mean_ms', 'p50_ms', 'p95_ms']
    with (args.output / 'comparison.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for method, r in report['methods'].items():
            row = {'method': method, 'status': r['status']}
            if r['status'] == 'complete':
                row.update({f'{m}@{k}': v for k, values in r['metrics'].items() for m, v in values.items()})
                row.update({key: r['timing'][key] for key in ('mean_ms', 'p50_ms', 'p95_ms')})
            writer.writerow(row)
    write_json(args.output / 'verification.json', verify_saved(args.output, documents, queries, relevant, hashes))
    print('Saved:', args.output)
    return 1 if any(r['status'] == 'blocked' for r in report['methods'].values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
