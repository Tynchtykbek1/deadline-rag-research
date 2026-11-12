import time
import unittest
from unittest.mock import Mock, patch

from local_rag import OllamaLocal
from rag_cli import main
from test_milestone2 import test_temp


class DiagnosticTests(unittest.TestCase):
    def test_single_rag_budget_and_deadline_settings(self):
        for command, flags, budget in [('rag', [], 120), ('rag', ['--budget', '90'], 90),
                                        ('deadline', ['--deadline', '3'], 3)]:
            with self.subTest(command=command, flags=flags), \
                 patch('sys.argv', ['rag_cli.py', command, '--query', 'alpha', '--output', 'unused', *flags]), \
                 patch('rag_cli.Checkpoints') as checkpoints, \
                 patch('rag_cli.read_jsonl', return_value=[]), \
                 patch('rag_cli.DeadlineService') as service, patch('builtins.print'):
                checkpoints.return_value.records = {}
                worker = service.return_value.__enter__.return_value
                worker.request.return_value = {}
                worker.setup_history = []
                # The CLI prints the saved record after save().
                checkpoints.return_value.save.side_effect = lambda key, value: checkpoints.return_value.records.update({key: value})
                main()
                self.assertEqual(worker.request.call_count, 1)
                self.assertEqual(worker.request.call_args.args[1], budget)
                options = service.call_args.args[1]['ollama']
                if command == 'rag':
                    self.assertEqual(options['read_timeout'], budget)
                else:
                    self.assertNotIn('read_timeout', options)

    def test_remaining_http_budget_and_metrics_survive_timeout(self):
        with test_temp() as temp, patch('local_rag.http.client.HTTPConnection') as conn:
            client = OllamaLocal(pending_dir=temp, connect_timeout=120, read_timeout=120)
            client.model_identity = {'available': True}
            client.diagnostic_callback = Mock()
            response = conn.return_value.getresponse.return_value
            response.status = 200
            response.readline.side_effect = [b'{"done": false, "eval_count": 2}\n', TimeoutError('exact read failure')]
            with self.assertRaisesRegex(TimeoutError, 'exact read failure'):
                client.request('/api/generate', {}, end=time.perf_counter()+80)
            self.assertLessEqual(conn.call_args.kwargs['timeout'], 80)
            for call in conn.return_value.sock.settimeout.call_args_list:
                self.assertGreater(call.args[0], 15)
                self.assertLessEqual(call.args[0], 80)
            self.assertEqual(client.request_diagnostics['error'], 'TimeoutError: exact read failure')
            self.assertEqual(client.request_diagnostics['ollama_metrics']['eval_count'], 2)
            self.assertFalse(client.request_diagnostics['ollama_metrics']['done'])
            self.assertTrue(client.pending_file.exists())


if __name__ == '__main__':
    unittest.main()
