import json
import os
from pathlib import Path
import subprocess
import unittest
import sys
from unittest.mock import Mock, patch

from isolated_deadlines import child_environment, owns_listener, run_case, summary
from rag_cli import Checkpoints
from test_milestone2 import test_temp
from windows_job import OwnedJob


class IsolationTests(unittest.TestCase):
    def test_model_tag_reaches_ollama_client(self):
        # Stop right after the client is built: no server, no generation.
        with test_temp() as temp:
            checkpoints = Mock(folder=Path(temp))
            with patch('isolated_deadlines.reserve_port', return_value=(Mock(), 23001)), \
                 patch('isolated_deadlines.OllamaLocal', side_effect=KeyboardInterrupt) as local:
                with self.assertRaises(KeyboardInterrupt):
                    run_case(checkpoints, {'id': 'q1', 'text': 'test'}, 1, [], 'ollama.exe', print,
                             model='qwen2.5:1.5b')
            self.assertEqual(local.call_args.kwargs['model'], 'qwen2.5:1.5b')

    @unittest.skipUnless(os.name == 'nt', 'Windows native ownership test')
    def test_native_job_tracks_and_reaps_benign_child_tree(self):
        # No Ollama, sockets, or generation. Exercise real Windows Job APIs.
        job = OwnedJob()
        script = ('import subprocess,sys,time; '
                  'subprocess.Popen([sys.executable,"-c","import time; time.sleep(30)"]); '
                  'time.sleep(30)')
        try:
            with patch('windows_job.subprocess.list2cmdline', return_value=
                       subprocess.list2cmdline([sys.executable, '-c', script])):
                job.start(sys.executable, os.environ.copy())
            import time
            end = time.perf_counter()+5
            while job.accounting()['TotalProcesses'] < 2 and time.perf_counter() < end:
                time.sleep(.02)
            self.assertGreaterEqual(job.accounting()['TotalProcesses'], 2)
            result = job.shutdown(timeout=5)
            self.assertTrue(result['verified'])
            self.assertEqual(result['after']['ActiveProcesses'], 0)
        finally:
            job.close()

    def test_child_environment_does_not_modify_parent(self):
        with patch.dict(os.environ, {'OLLAMA_HOST': '127.0.0.1:11434'}):
            env = child_environment(23001)
            self.assertEqual(os.environ['OLLAMA_HOST'], '127.0.0.1:11434')
            self.assertEqual(env['OLLAMA_HOST'], '127.0.0.1:23001')
            self.assertEqual(env['OLLAMA_NOPRUNE'], '1')
            with self.assertRaises(ValueError):
                child_environment(11434)

    def test_listener_ownership_rejects_unrelated_process(self):
        output = 'Proto Local Address Foreign Address State PID\n TCP 127.0.0.1:23001 0.0.0.0:0 LISTENING 99\n'
        with patch('isolated_deadlines.subprocess.run', return_value=subprocess.CompletedProcess([], 0, output, '')):
            with self.assertRaisesRegex(RuntimeError, 'another process'):
                owns_listener(23001, 88)
            self.assertTrue(owns_listener(23001, 99))

    def test_suspended_child_assigned_before_resume(self):
        job = OwnedJob.__new__(OwnedJob)
        job.k, job.handle, job.pid = Mock(), 7, None
        job.k.AssignProcessToJobObject.return_value = True
        job.k.ResumeThread.return_value = 1
        winapi = Mock()
        winapi.CreateProcess.return_value = (11, 12, 99, 100)
        with patch.dict(sys.modules, {'_winapi': winapi}), patch('windows_job.subprocess.STARTUPINFO', create=True):
            job.start('ollama.exe', child_environment(23001))
        self.assertTrue(winapi.CreateProcess.call_args.args[5] & 4)
        self.assertEqual([c[0] for c in job.k.mock_calls], ['AssignProcessToJobObject', 'ResumeThread'])
        self.assertEqual(job.pid, 99)

    def test_assignment_failure_never_resumes_child(self):
        job = OwnedJob.__new__(OwnedJob)
        job.k, job.handle, job.pid = Mock(), 7, None
        job.k.AssignProcessToJobObject.return_value = False
        job.k.WaitForSingleObject.return_value = 0
        winapi = Mock()
        winapi.CreateProcess.return_value = (11, 12, 99, 100)
        with patch.dict(sys.modules, {'_winapi': winapi}), patch('windows_job.subprocess.STARTUPINFO', create=True):
            with self.assertRaisesRegex(RuntimeError, 'ownership'):
                job.start('ollama.exe', child_environment(23001))
        job.k.ResumeThread.assert_not_called()
        job.k.TerminateProcess.assert_called_once_with(11, 1)

    def test_shutdown_requires_zero_active_processes(self):
        job = OwnedJob.__new__(OwnedJob)
        job.k, job.handle = Mock(), 7
        job.accounting = Mock(return_value={'ActiveProcesses': 1})
        with self.assertRaisesRegex(RuntimeError, 'unconfirmed'):
            job.shutdown(timeout=0)
        job.k.CloseHandle.assert_not_called()

    def exercise(self, request_error=None, cleanup_error=None):
        with test_temp() as temp:
            folder = Path(temp)
            checkpoints = Mock(folder=folder, records={})
            checkpoints.save.side_effect = lambda key, value: checkpoints.records.update({key: value})
            job = Mock(pid=88)
            job.shutdown.return_value = {'verified': True, 'cleanup_ms': 1}
            job.shutdown.side_effect = cleanup_error
            service = Mock(setup_history=[{'spawn_and_setup_ms': 5}])
            service.request.side_effect = request_error
            service.request.return_value = {'status': 'retrieved', 'output_type': 'evidence',
                'generation_stage_attempted': True, 'actual_return_ms': 950, 'overshoot_ms': 0,
                'time_to_first_evidence_ms': 10, 'timed_out': True}
            events = []
            def emit(value):
                events.append(value)
                if '"event": "response"' in value:
                    job.shutdown.assert_not_called()
            with patch('isolated_deadlines.reserve_port', return_value=(Mock(), 23001)), \
                 patch('isolated_deadlines.OwnedJob', return_value=job), \
                 patch('isolated_deadlines.ready', return_value={'server_readiness_ms': 5}), \
                 patch('isolated_deadlines.owns_listener', return_value=True), \
                 patch('isolated_deadlines.DeadlineService', return_value=service):
                if request_error or cleanup_error:
                    with self.assertRaises(RuntimeError if cleanup_error else KeyboardInterrupt):
                        run_case(checkpoints, {'id': 'q1', 'text': 'test'}, 1, [], 'ollama.exe', emit)
                else:
                    run_case(checkpoints, {'id': 'q1', 'text': 'test'}, 1, [], 'ollama.exe', emit)
                    self.assertEqual(len(checkpoints.records), 1)
                    summary(checkpoints)
                    self.assertFalse(json.loads((folder/'summary.json').read_text())['complete'])
            job.shutdown.assert_called_once_with(timeout=10)
            self.assertEqual((folder/'active-case.json').exists(), bool(cleanup_error))
            if cleanup_error:
                checkpoints.save.assert_not_called()
            if request_error:
                self.assertEqual(len(checkpoints.records), 0)

    def test_publish_before_cleanup(self):
        self.exercise()

    def test_cleanup_failure_stops_and_preserves_guard(self):
        self.exercise(cleanup_error=RuntimeError('unconfirmed'))

    def test_interruption_cleans_owned_tree(self):
        self.exercise(request_error=KeyboardInterrupt())

    def test_resume_rejects_protocol_or_runner_change(self):
        with test_temp() as temp, patch('rag_cli.inputs', return_value={'corpus': 'frozen'}):
            folder = Path(temp)/'experiment'
            config = {'command': 'isolated-deadline-smoke', 'model': 'qwen2.5-coder:3b',
                      'protocol': 'cold', 'runner_sha256': 'original'}
            saved = Checkpoints(folder, config, False)
            saved.save('q1-1', {'test': 'completed isolated case'})
            self.assertEqual(Checkpoints(folder, config, True).records, saved.records)
            for changed in ({**config, 'protocol': 'warm'}, {**config, 'runner_sha256': 'changed'}):
                with self.assertRaises(ValueError):
                    Checkpoints(folder, changed, True)


if __name__ == '__main__':
    unittest.main()
