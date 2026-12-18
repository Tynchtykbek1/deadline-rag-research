"""Recovery tests with fake sockets and independent fake Windows inventories."""
import json
import subprocess
import unittest
from unittest.mock import Mock, patch

from local_rag import OllamaLocal
from recover_ollama import recover, windows_inventory
from test_milestone2 import test_temp


STOPPED = {'tcp_endpoints': [], 'processes': [{'name': 'System', 'pid': 4}]}


class RecoveryTests(unittest.TestCase):
    def run_case(self, inventory=STOPPED, socket_error=TimeoutError('FAKE timeout'),
                 marker=None, alive=False, expected=None):
        with test_temp() as temp:
            client = OllamaLocal(pending_dir=temp)
            original = json.dumps(marker or {'pid': 123, 'model': 'qwen2.5-coder:3b'})
            client.pending_file.write_text(original)
            with patch('recover_ollama.WINDOWS', True), \
                 patch('recover_ollama.owner_alive', side_effect=alive if callable(alive) else None,
                       return_value=alive), \
                 patch('recover_ollama.socket.create_connection', side_effect=socket_error), \
                 patch('recover_ollama.windows_inventory') as checks:
                if isinstance(inventory, Exception):
                    checks.side_effect = inventory
                else:
                    checks.return_value = inventory
                if expected:
                    with self.assertRaisesRegex((RuntimeError, OSError), expected):
                        recover(client)
                    self.assertEqual(client.pending_file.read_text(), original)
                    return
                target = recover(client)
                self.assertFalse(client.pending_file.exists())
                record = json.loads(target.read_text())
                self.assertEqual(record['marker_text'], original)
                self.assertEqual(len(record['diagnostics']['os_checks']), 2)
                return record

    def test_timeout_with_stopped_server_archives_evidence(self):
        record = self.run_case()
        self.assertIn('TimeoutError', record['diagnostics']['socket_checks'][0]['result'])
        self.assertFalse(record['diagnostics']['pid_checks'][0]['alive'])
        self.assertGreater(record['diagnostics']['shutdown_confirmed_at_unix'], 0)
        self.assertGreaterEqual(record['diagnostics']['shutdown_verification_ms'], 0)
        self.assertIn('unknown', record['diagnostics']['actual_server_stop_time'])

    def test_timeout_without_os_checks_retains_quarantine(self):
        self.run_case(inventory=RuntimeError('tasklist unavailable'), expected='tasklist unavailable')

    def test_refusal_without_os_checks_also_retains_quarantine(self):
        self.run_case(inventory=RuntimeError('netstat unavailable'),
                      socket_error=ConnectionRefusedError(), expected='netstat unavailable')

    def test_timeout_with_active_listener_retains_quarantine(self):
        inventory = {**STOPPED, 'tcp_endpoints': [{'local': '[::]:11434', 'state': 'LISTENING', 'pid': 88}]}
        self.run_case(inventory=inventory, expected='TCP activity')

    def test_timeout_with_ollama_or_runner_retains_quarantine(self):
        for name in ('ollama.exe', 'ollama_llama_server.exe', 'llama-server.exe'):
            with self.subTest(name=name):
                self.run_case(inventory={**STOPPED, 'processes': [*STOPPED['processes'],
                              {'name': name, 'pid': 88}]}, expected='server/runner')

    def test_active_marker_owner_retains_quarantine(self):
        self.run_case(alive=True, expected='PID 123 is still active')

    def test_contradictory_pid_inventory_retains_quarantine(self):
        self.run_case(inventory={**STOPPED, 'processes': [{'name': 'python.exe', 'pid': 123}]},
                      expected='contradict')

    def test_recorded_server_pid_is_checked(self):
        self.run_case(marker={'pid': 123, 'server': {'pid': 88, 'port': 11434}},
                      alive=lambda pid: pid == 88, expected='PID 88 is still active')
        self.run_case(marker={'pid': 123, 'server': {'base_url': 'http://127.0.0.1:9999'}},
                      expected='endpoint differs')

    def test_recorded_request_identity_is_archived(self):
        marker = {'pid': 123, 'server_pid': 88, 'request_id': 'uncancelled-request'}
        record = self.run_case(marker=marker)
        self.assertEqual(record['diagnostics']['recorded_identity'], marker)
        self.assertEqual([p['pid'] for p in record['diagnostics']['pid_checks']], [123, 88])

    def test_socket_connected_contradicts_stopped_inventory(self):
        with test_temp() as temp:
            client = OllamaLocal(pending_dir=temp)
            client.pending_file.write_text('{"pid": 123}')
            with patch('recover_ollama.WINDOWS', True), \
                 patch('recover_ollama.owner_alive', return_value=False), \
                 patch('recover_ollama.socket.create_connection', return_value=Mock()):
                with self.assertRaisesRegex(RuntimeError, 'port is open'):
                    recover(client)
            self.assertTrue(client.pending_file.exists())

    def test_windows_inventory_parses_unfiltered_outputs(self):
        tcp = '  Proto  Local Address  Foreign Address  State  PID\n  TCP  [::]:11434  [::]:0  LISTENING  88\n'
        tasks = '"System","4","Services","0","100 K"\n"ollama.exe","88","Console","1","100 K"\n'
        with patch('recover_ollama.subprocess.run', side_effect=[
                subprocess.CompletedProcess([], 0, tcp, ''),
                subprocess.CompletedProcess([], 0, tasks, '')]):
            result = windows_inventory(11434)
        self.assertEqual(result['tcp_endpoints'][0]['pid'], 88)
        self.assertEqual(result['processes'][1]['name'], 'ollama.exe')

    def test_windows_inventory_rejects_inconclusive_outputs(self):
        header = '  Proto  Local Address  Foreign Address  State  PID\n'
        for tcp, tasks in [('', ''), (header, ''), (header, 'ERROR: access denied'),
                           (header, '"python.exe","123","Console","1","100 K"')]:
            with self.subTest(tcp=tcp, tasks=tasks), patch('recover_ollama.subprocess.run', side_effect=[
                    subprocess.CompletedProcess([], 0, tcp, ''),
                    subprocess.CompletedProcess([], 0, tasks, '')]):
                with self.assertRaisesRegex(RuntimeError, 'incomplete|inconclusive'):
                    windows_inventory(11434)


if __name__ == '__main__':
    unittest.main()
