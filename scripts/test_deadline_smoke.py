import csv
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rag_cli import outcome_kind, smoke
from test_milestone2 import test_temp


class SmokeTests(unittest.TestCase):
    def test_pause_and_resume_without_poisoning_remaining_checkpoints(self):
        with test_temp() as temp:
            folder = Path(temp)
            pending = folder / 'pending.json'
            checkpoints = Mock(folder=folder, records={})
            checkpoints.save.side_effect = lambda key, value: checkpoints.records.update({key: value})
            queries = [{'id': f'q{i:04}', 'text': 'test'} for i in range(401)]
            service = Mock(setup_history=[{'spawn_and_setup_ms': 20}])
            def request(*args, **kwargs):
                pending.write_text('{"pid":123}')
                return {'status': 'retrieved', 'output_type': 'evidence', 'timed_out': True,
                        'actual_return_ms': 1001, 'overshoot_ms': 1, 'time_to_first_evidence_ms': 10}
            service.request.side_effect = request
            with patch('rag_cli.OllamaLocal') as client, patch('rag_cli.probe', return_value={
                    'model_residency': 'unknown', 'server_model_identity': None}), \
                 patch('rag_cli.DeadlineService', return_value=service), patch('builtins.print'):
                client.return_value.pending_file = pending
                smoke(checkpoints, [], queries, {'ollama': {}}, True)
                self.assertEqual(service.request.call_count, 1)
                self.assertEqual(len(checkpoints.records), 1)
                with (folder / 'comparison.csv').open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 12)
                self.assertEqual(rows[0]['outcome_kind'], 'timeout')
                self.assertTrue(all(r['status'] == 'skipped_pending_recovery' for r in rows[1:]))
                # Still blocked on resume: no additional worker requests.
                smoke(checkpoints, [], queries, {'ollama': {}}, True)
                self.assertEqual(service.request.call_count, 1)
                pending.unlink()  # test fixture simulates successful external recovery
                service.request.side_effect = None
                service.request.return_value = {'status': 'retrieved', 'output_type': 'evidence',
                                                'actual_return_ms': 10, 'timed_out': False}
                smoke(checkpoints, [], queries, {'ollama': {}}, True)
                self.assertEqual(service.request.call_count, 12)
                self.assertEqual(len(checkpoints.records), 12)
                self.assertEqual({c.args[1] for c in service.request.call_args_list}, {1, 3, 5, 10})
                self.assertEqual({c.args[0] for c in service.request.call_args_list}, {'test'})
                self.assertEqual(len(list(folder.glob('worker_setup-*.json'))), 3)

    def test_connection_failure_is_not_generation_timeout(self):
        self.assertEqual(outcome_kind({'error': 'TimeoutError: connect timed out',
                         'ollama_diagnostics': {'phase': 'connecting'}}), 'connection_failure')
        self.assertEqual(outcome_kind({'error': 'PermissionError: denied',
                         'ollama_diagnostics': {'phase': 'connecting'}}), 'connection_failure')
        self.assertEqual(outcome_kind({'error': 'TimeoutError: read timed out',
                         'ollama_diagnostics': {'phase': 'response_stream'}}), 'timeout')
        self.assertEqual(outcome_kind({'output_type': 'not_run'}), 'skipped')


if __name__ == '__main__':
    unittest.main()
