"""Small, manually calculated correctness checks; standard library only."""
import math
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
from build_benchmark import matches_text_sha256, sha256
from evaluation import evaluate
from run_bm25 import metrics
from retrieval_utils import rrf, cache_identity, cache_key, cache_valid, digest
from compare_retrieval import Neural, load_snapshot


class RetrievalTests(unittest.TestCase):
    def test_processed_source_digest_accepts_only_uniform_checkout_line_endings(self):
        original = b'one\r\ntwo\r\n'
        expected = sha256(original)
        self.assertTrue(matches_text_sha256(b'one\ntwo\n', expected))
        self.assertFalse(matches_text_sha256(b'one\ntwo\r\n', expected))
        self.assertFalse(matches_text_sha256(b'one\nchanged\n', expected))

    def test_rank_one(self):
        self.assertEqual(metrics(['a', 'b', 'c'], {'a'}, 1),
                         {'precision': 1, 'recall': 1, 'ndcg': 1})

    def test_rank_three(self):
        self.assertEqual(metrics(['b', 'c', 'a'], {'a'}, 5),
                         {'precision': .2, 'recall': 1, 'ndcg': .5})

    def test_miss(self):
        self.assertEqual(metrics(['b', 'c', 'a'], {'a'}, 1),
                         {'precision': 0, 'recall': 0, 'ndcg': 0})

    def test_multiple(self):
        v = metrics(['a', 'x', 'b'], {'a', 'b', 'c'}, 3)
        self.assertAlmostEqual(v['precision'], 2/3)
        self.assertAlmostEqual(v['recall'], 2/3)
        self.assertAlmostEqual(v['ndcg'], 1.5 / (1 + 1/math.log2(3) + .5))

    def test_validation(self):
        for ranking in ([('a', 1), ('a', 0)], [('unknown', 1)]):
            with self.assertRaises(ValueError):
                evaluate({'q': ranking}, [{'id': 'q'}], {'q': {'a'}}, {'a'})
        with self.assertRaises(ValueError):
            evaluate({'other': []}, [{'id': 'q'}], {'q': {'a'}}, {'a'})

    def test_nonfinite_scores(self):
        for score in (float('nan'), float('inf'), -float('inf')):
            with self.assertRaises(ValueError):
                evaluate({'q': [('a', score)]}, [{'id': 'q'}], {'q': {'a'}}, {'a'})

    def test_rrf(self):
        result = rrf([('a', 9), ('b', 8)], [('b', 7), ('c', 6)])
        self.assertEqual([d for d, _ in result], ['b', 'a', 'c'])
        self.assertAlmostEqual(result[0][1], 1/62 + 1/61)
        self.assertEqual(rrf([('b', 0)], [('a', 0)])[0][0], 'a')

    def test_cache_invalidation(self):
        base = cache_identity('hash', 'model', 'commit', {'max_length': 256, 'normalize': True})
        for field, value in [('corpus_sha256', 'changed'), ('model_id', 'other'),
                             ('revision', 'newcommit'), ('encoding', {'max_length': 128})]:
            self.assertNotEqual(cache_key(base), cache_key({**base, field: value}))
        self.assertEqual(cache_key(base), cache_key(dict(base)))

    def test_cache_files(self):
        identity = cache_identity('h', 'm', 'commit', {'normalize': True})
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            self.assertFalse(cache_valid(folder, identity))
            (folder / 'embeddings.npy').write_bytes(b'array-integrity-test')
            (folder / 'metadata.json').write_text(json.dumps({'identity': identity,
                'array_sha256': digest(folder / 'embeddings.npy')}), encoding='utf-8')
            self.assertTrue(cache_valid(folder, identity))
            for field, value in [('corpus_sha256', 'other'), ('model_id', 'other'),
                                 ('revision', 'other'), ('encoding', {'normalize': False})]:
                self.assertFalse(cache_valid(folder, {**identity, field: value}))
            (folder / 'embeddings.npy').write_bytes(b'corrupt')
            self.assertFalse(cache_valid(folder, identity))

    def test_macro(self):
        values, _ = evaluate({'q1': [('a', 1)], 'q2': [('b', 1)]},
            [{'id': 'q1'}, {'id': 'q2'}], {'q1': {'a'}, 'q2': {'a', 'b'}}, {'a', 'b'})
        self.assertEqual(values['1']['precision'], 1)
        self.assertEqual(values['1']['recall'], .75)

    def test_empty_relevance(self):
        with self.assertRaises(ValueError):
            metrics(['a'], set(), 1)

    def test_forward_length_guard(self):
        class Model:
            def register_forward_pre_hook(self, hook, with_kwargs):
                self.hook = hook
                assert with_kwargs
        model = Model()
        stats = Neural.guard(model, 256)
        model.hook(model, (), {'input_ids': SimpleNamespace(shape=(1, 256))})
        self.assertEqual(stats['max_sequence_length'], 256)
        with self.assertRaises(ValueError):
            model.hook(model, (), {'input_ids': SimpleNamespace(shape=(1, 257))})

    def test_cached_snapshot_filters(self):
        commit = 'a' * 40
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / '.cache/models/models--owner--model/snapshots' / commit
            folder.mkdir(parents=True)
            (folder / 'model.safetensors').touch()
            def snapshot(model_id, **kwargs):
                self.assertTrue(kwargs['local_files_only'])
                self.assertIn('onnx/*', kwargs['ignore_patterns'])
                self.assertIn('pytorch_model.bin', kwargs['ignore_patterns'])
                return str(folder)
            hub = SimpleNamespace(snapshot_download=snapshot, HfApi=lambda: self.fail('Network API called'))
            with patch('compare_retrieval.ROOT', root), patch.dict('sys.modules', {'huggingface_hub': hub}):
                self.assertEqual(load_snapshot('owner/model', commit, True), (str(folder), commit))


if __name__ == '__main__':
    unittest.main()
