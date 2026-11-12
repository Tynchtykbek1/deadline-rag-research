"""Deterministic fake-worker/control tests. No real model generation here."""
import json
import multiprocessing as mp
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from deadline_rag import DeadlineService, atomic_json, evidence_snapshot
from local_rag import INSUFFICIENT, LocalRetrieval, OllamaLocal, generate, validate_answer, valid_snapshot
from rag_cli import Checkpoints
from recover_ollama import owner_alive, recover
from run_bm25 import ROOT


def test_temp():
    cache = ROOT / '.cache/test-milestone2'
    cache.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=cache)

DOCS = [{'id': 'd_a', 'topic': 'alpha', 'text': 'alpha syndrome symptoms'},
        {'id': 'd_b', 'topic': 'alpha', 'text': 'alpha syndrome inheritance'},
        {'id': 'd_c', 'topic': 'beta', 'text': 'beta syndrome symptoms'}]
SETTINGS = {'topic_k': 1, 'candidate_k': 50, 'evidence_k': 2, 'context_chars': 1000,
            'ollama': {'model': 'qwen2.5-coder:3b'}}


def snapshot():
    engine = LocalRetrieval(DOCS)
    return evidence_snapshot(engine.search('alpha'), engine, SETTINGS)


def fake_worker(folder, scenario):
    folder = Path(folder)
    seen = {p.name for p in folder.glob('job-*')}
    atomic_json(folder / 'ready.json', {'fake': True})
    while not (folder / 'stop').exists():
        pending = sorted(p for p in folder.glob('job-*/request.json') if p.parent.name not in seen)
        if not pending:
            time.sleep(.001)
            continue
        try:
            req = json.loads(pending[0].read_text())
        except (PermissionError, FileNotFoundError):
            time.sleep(.001)
            continue
        seen.add(req['job'])
        job = folder / req['job']
        for index, event in enumerate(scenario['events']):
            time.sleep(event['delay'])
            value = dict(event['snapshot'])
            value['completed_at'] = req['work_end']+1 if event.get('late') else time.perf_counter()
            atomic_json(job / f'{index}.json', value)
        atomic_json(job / 'done.json', {})


class FakeClient:
    model = 'FAKE-NOT-A-REAL-MODEL:test'
    options = {'test_only': True}

    def __init__(self, response=None, error=None):
        self.response, self.error = response, error

    def request(self, *args, **kwargs):
        if self.error:
            raise self.error
        return self.response


class MilestoneTests(unittest.TestCase):
    def test_topic_gate(self):
        engine = LocalRetrieval(DOCS)
        r = engine.search('alpha', 'hierarchical', 1)
        self.assertEqual([s['topic'] for s in r['selected_topics']], ['alpha'])
        self.assertEqual({r['doc_id'] for r in r['results']}, {'d_a', 'd_b'})
        self.assertEqual(r['eligible_document_count'], 2)

    def test_no_lexical_evidence(self):
        self.assertEqual(LocalRetrieval(DOCS).search('unseen-token')['results'], [])
        self.assertEqual(LocalRetrieval(DOCS).search('', 'hierarchical')['results'], [])

    def test_invalid_citations(self):
        self.assertFalse(validate_answer('claim [d_unknown]', ['d_a'])['valid'])
        self.assertFalse(validate_answer('claim without citation', ['d_a'])['valid'])
        self.assertFalse(validate_answer('claim [d_a] and [1]', ['d_a'])['valid'])

    def test_empty_evidence(self):
        empty = {'evidence': [], 'retrieval': {'results': []}, 'output_type': 'fallback'}
        result = generate(empty, 'question', FakeClient(error=AssertionError('Must not call')), time.perf_counter()+1)
        self.assertEqual(result['answer'], INSUFFICIENT)

    def test_ollama_failure_preserves_evidence(self):
        s = snapshot()
        r = generate(s, 'alpha', FakeClient(error=ConnectionError('FAKE refusal')), time.perf_counter()+1)
        self.assertEqual(r['evidence'], s['evidence'])
        self.assertEqual(r['status'], 'ollama_error')
        self.assertIsNone(r['answer'])

    def test_success_and_insufficient(self):
        for text, kind in [(json.dumps({'status': 'answer', 'claims': [{'text': 'Supported', 'sources': ['S1']}]}), 'answer'), (json.dumps({'status': 'insufficient_evidence', 'claims': []}), 'fallback')]:
            r = generate(snapshot(), 'alpha', FakeClient({'done': True, 'done_reason': 'stop', 'response': text}), time.perf_counter()+1)
            self.assertEqual(r['output_type'], kind)
            self.assertTrue(valid_snapshot(r, {'d_a', 'd_b', 'd_c'}))

    def test_partial_never_completed_answer(self):
        r = generate(snapshot(), 'alpha', FakeClient({'done': True, 'done_reason': 'length', 'response': 'Partial [d_a]'}), time.perf_counter()+1)
        self.assertEqual(r['output_type'], 'evidence')
        self.assertEqual(r['status'], 'incomplete_generation')
        self.assertIsNone(r['answer'])

    def run_fake(self, events, budget=.15):
        with DeadlineService(DOCS, SETTINGS, worker=fake_worker, worker_data={'events': events}) as service:
            return service.request('alpha', budget)

    def test_budget_exhaustion_and_bounded_shutdown(self):
        before = {p.pid for p in mp.active_children()}
        r = self.run_fake([{'delay': 3, 'snapshot': snapshot()}], .08)
        self.assertEqual(r['completed_stage'], 'none')
        self.assertTrue(r['worker_terminated'])
        self.assertLess(r['actual_return_ms'], 400)
        self.assertEqual({p.pid for p in mp.active_children()}, before)

    def test_delayed_worker_keeps_early_evidence(self):
        r = self.run_fake([{'delay': 0, 'snapshot': snapshot()}, {'delay': 3, 'snapshot': snapshot()}])
        self.assertEqual(r['output_type'], 'evidence')
        self.assertTrue(r['timed_out'])
        self.assertIsNotNone(r['time_to_first_evidence_ms'])

    def test_invalid_and_late_snapshots_not_promoted(self):
        bad = {**snapshot(), 'output_type': 'answer', 'answer': 'Fabrication [not_allowed]'}
        good = {**snapshot(), 'output_type': 'answer', 'answer': 'Supported [d_a]'}
        r = self.run_fake([{'delay': 0, 'snapshot': snapshot()}, {'delay': .01, 'snapshot': bad},
                           {'delay': .01, 'snapshot': good, 'late': True}])
        self.assertEqual(r['output_type'], 'evidence')

    def test_snapshot_validated_after_cutoff_is_not_promoted(self):
        good = {**snapshot(), 'output_type': 'answer', 'answer': 'Supported [d_a]'}
        clock = [1000.0]

        def submit(path, request):
            atomic_json(path, request)
            atomic_json(path.parent / '0.json', {**good, 'completed_at': clock[0]})
            atomic_json(path.parent / 'done.json', {})

        def validate(*args):
            clock[0] += 2
            return True

        with DeadlineService(DOCS, SETTINGS, worker=fake_worker, worker_data={'events': []}) as service:
            with patch('deadline_rag.time.perf_counter', side_effect=lambda: clock[0]), \
                 patch('deadline_rag.atomic_json', side_effect=submit), \
                 patch('deadline_rag.valid_snapshot', side_effect=validate):
                result = service.request('alpha', 1)
        self.assertEqual(result['output_type'], 'fallback')
        self.assertTrue(result['timed_out'])
        self.assertEqual(result['overshoot_ms'], 1000)

    def test_rejects_nonfinite_budgets_and_overlapping_requests(self):
        with DeadlineService(DOCS, SETTINGS, worker=fake_worker, worker_data={'events': []}) as service:
            for budget in (float('nan'), float('inf')):
                with self.assertRaisesRegex(ValueError, 'finite'):
                    service.request('alpha', budget)
            with service._request_lock, self.assertRaisesRegex(RuntimeError, 'one request'):
                service.request('alpha', 1)
            self.assertEqual(service.counter, 0)

    def test_completed_answer_published(self):
        good = {**snapshot(), 'output_type': 'answer', 'answer': 'Supported [d_a]', 'completed_stage': 'generation'}
        r = self.run_fake([{'delay': 0, 'snapshot': snapshot()}, {'delay': .01, 'snapshot': good}])
        self.assertEqual(r['output_type'], 'answer')
        self.assertFalse(r['timed_out'])

    def test_next_request_has_no_abandoned_worker(self):
        service = DeadlineService(DOCS, SETTINGS, worker=fake_worker,
            worker_data={'events': [{'delay': 3, 'snapshot': snapshot()}]})
        try:
            service.start()
            old_pid = service.process.pid
            service.request('alpha', .08)
            self.assertIsNone(service.process)
            self.assertNotIn(old_pid, {p.pid for p in mp.active_children()})
            service.worker_data = {'events': [{'delay': 0, 'snapshot': snapshot()}]}
            service.start()
            self.assertNotEqual(service.process.pid, old_pid)
            result = service.request('alpha', .3)
            self.assertFalse(result['timed_out'])
            self.assertEqual(result['snapshots_received'], 1)
        finally:
            service.close()

    def test_repeated_requests_use_immutable_commands(self):
        with DeadlineService(DOCS, SETTINGS, worker=fake_worker,
            worker_data={'events': [{'delay': 0, 'snapshot': snapshot()}]}) as service:
            pid = service.process.pid
            for _ in range(12):
                result = service.request('alpha', .3)
                self.assertEqual(result['output_type'], 'evidence')
                self.assertFalse(result['timed_out'])
                self.assertEqual(service.process.pid, pid)
            self.assertEqual(len(list(service.folder.glob('job-*/request.json'))), 12)

    def test_connect_failure_clears_pending_marker(self):
        with test_temp() as temp, patch('local_rag.http.client.HTTPConnection') as conn:
            client = OllamaLocal(pending_dir=temp)
            client.model_identity = {'available': True}
            conn.return_value.connect.side_effect = PermissionError('FAKE permission failure')
            with self.assertRaises(PermissionError):
                client.request('/api/generate', {})
            self.assertFalse(client.pending_file.exists())
            record = json.loads(next((Path(temp) / 'diagnostics').glob('*.json')).read_text())
            self.assertEqual(record['phase'], 'connecting')
            self.assertIn('PermissionError', record['error'])
            self.assertTrue(record['settled'])
            # A subsequent call reaches connect rather than stale quarantine.
            conn.return_value.connect.side_effect = ConnectionRefusedError('FAKE refusal')
            with self.assertRaises(ConnectionRefusedError):
                client.request('/api/generate', {})
            self.assertEqual(conn.return_value.connect.call_count, 2)
            self.assertFalse(client.pending_file.exists())

    def test_send_failure_retains_quarantine(self):
        with test_temp() as temp, patch('local_rag.http.client.HTTPConnection') as conn:
            client = OllamaLocal(pending_dir=temp)
            client.model_identity = {'available': True}
            conn.return_value.request.side_effect = ConnectionError('FAKE partial send')
            with self.assertRaises(ConnectionError):
                client.request('/api/generate', {})
            self.assertTrue(client.pending_file.exists())
            record = json.loads(next((Path(temp) / 'diagnostics').glob('*.json')).read_text())
            self.assertFalse(record['settled'])

    @patch('recover_ollama.WINDOWS', False)
    def test_recovery_requires_dead_owner_and_closed_server(self):
        cases = [(True, ConnectionRefusedError(), RuntimeError),
                 (False, None, RuntimeError),
                 (False, PermissionError('FAKE blocked'), RuntimeError),
                 (False, TimeoutError(), RuntimeError),
                 (False, ConnectionRefusedError(), None)]
        for alive, error, expected in cases:
            with self.subTest(alive=alive, error=error), test_temp() as temp:
                client = OllamaLocal(pending_dir=temp)
                original = '{"pid": 123, "reason": "legacy marker"}'
                client.pending_file.write_text(original)
                with patch('recover_ollama.owner_alive', return_value=alive), \
                     patch('recover_ollama.socket.create_connection', side_effect=error) as connect:
                    if expected:
                        with self.assertRaises(expected):
                            recover(client)
                        self.assertEqual(client.pending_file.read_text(), original)
                    else:
                        archived = recover(client)
                        self.assertFalse(client.pending_file.exists())
                        self.assertEqual(json.loads(archived.read_text())['marker_text'], original)
                        self.assertEqual(connect.call_count, 2)
                    if alive:
                        connect.assert_not_called()

    @patch('recover_ollama.WINDOWS', False)
    def test_recovery_checks_ipv6_alias(self):
        with test_temp() as temp:
            client = OllamaLocal(pending_dir=temp)
            client.pending_file.write_text('{"pid": 123}')
            with patch('recover_ollama.owner_alive', return_value=False), \
                 patch('recover_ollama.socket.create_connection', side_effect=[ConnectionRefusedError(), Mock()]):
                # A live IPv6 socket must also retain the shared quarantine.
                with self.assertRaisesRegex(RuntimeError, 'port is open'):
                    recover(client)
            self.assertTrue(client.pending_file.exists())

    def test_recovery_owner_probe_detects_current_process(self):
        import os
        self.assertTrue(owner_alive(os.getpid()))

    def test_terminal_acknowledgement_clears_quarantine(self):
        with test_temp() as temp, patch('local_rag.http.client.HTTPConnection') as conn:
            client = OllamaLocal(pending_dir=temp)
            client.model_identity = {'available': True}
            response = conn.return_value.getresponse.return_value
            response.status = 200
            response.readline.return_value = b'{"done": true, "response": "ok"}\n'
            self.assertTrue(client.request('/api/generate', {})['done'])
            self.assertFalse(client.pending_file.exists())

    def test_pending_marker_covers_aliases_and_other_models(self):
        with test_temp() as temp:
            a = OllamaLocal(pending_dir=temp)
            b = OllamaLocal(model='another:tag', base_url='http://localhost:11434', pending_dir=temp)
            self.assertEqual(a.pending_file, b.pending_file)

    def test_no_connection_after_budget_exhaustion(self):
        with test_temp() as temp, patch('local_rag.http.client.HTTPConnection') as conn:
            client = OllamaLocal(pending_dir=temp)
            with self.assertRaises(TimeoutError):
                client.request('/api/generate', {}, end=time.perf_counter()-1)
            conn.return_value.connect.assert_not_called()
            self.assertFalse(client.pending_file.exists())

    def test_uncertain_remote_cancellation_quarantines_next_call(self):
        with test_temp() as temp, patch('local_rag.http.client.HTTPConnection') as conn:
            client = OllamaLocal(pending_dir=temp)
            client.model_identity = {'available': True}
            response = conn.return_value.getresponse.return_value
            response.status = 200
            response.readline.return_value = b''
            with self.assertRaises(TimeoutError):
                client.request('/api/generate', {})
            self.assertTrue(client.pending_file.exists())
            conn.return_value.connect.reset_mock()
            with self.assertRaisesRegex(RuntimeError, 'quarantined'):
                client.request('/api/generate', {})
            conn.return_value.connect.assert_not_called()

    def test_checkpoints_resume_and_reject_changes(self):
        config = {'command': 'compare', 'model': 'qwen2.5-coder:3b'}
        with test_temp() as temp, patch('rag_cli.inputs', return_value={'corpus': 'original'}):
            folder = Path(temp) / 'run'
            checkpoints = Checkpoints(folder, config, False)
            checkpoints.save('q1', {'actual': 'FAKE test checkpoint'})
            resumed = Checkpoints(folder, config, True)
            self.assertEqual(resumed.records, checkpoints.records)
            with self.assertRaises(ValueError):
                Checkpoints(folder, {**config, 'model': 'different:tag'}, True)
            with patch('rag_cli.inputs', return_value={'corpus': 'changed'}), self.assertRaises(ValueError):
                Checkpoints(folder, config, True)
            item = json.loads((folder / 'items/q1.json').read_text())
            item['result']['actual'] = 'tampered'
            atomic_json(folder / 'items/q1.json', item)
            with self.assertRaises(ValueError):
                Checkpoints(folder, config, True)


if __name__ == '__main__':
    unittest.main()
