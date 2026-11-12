"""Control tests only: no real model inference or benchmark observations."""
import tempfile
import threading
import time
import unittest
from pathlib import Path

from deadline_rag import atomic_json
from paired_warm import Broker, load, summarize, ROOT


class FakeClient:
    def __init__(self, folder):
        self.pending_file = folder/'pending.json'
        self.started = threading.Event()
        self.release = threading.Event()

    def request(self, path, body, end):
        self.pending_file.touch()
        self.started.set()
        self.diagnostic_callback({'raw_output': 'first token'})
        if not self.release.wait(3):
            raise RuntimeError('Test did not release stream')
        self.pending_file.unlink()
        return {'done': True, 'response': 'late text'}


class Tests(unittest.TestCase):
    def test_broker_keeps_stream_until_terminal_ack(self):
        with tempfile.TemporaryDirectory(dir=ROOT/".cache") as name:
            folder = Path(name)
            job = folder/'job-00001'
            job.mkdir()
            client = FakeClient(folder)
            broker = Broker(folder, client)
            try:
                atomic_json(job/'generation_request.json', {'path': '/api/generate', 'body': {}})
                self.assertTrue(client.started.wait(2))
                # Simulate the publication deadline passing while HTTP is alive.
                self.assertFalse((job/'generation_response.json').exists())
                self.assertTrue(client.pending_file.exists())
                client.release.set()
                settled = broker.settle(job)
                self.assertTrue(settled['settled'])
                self.assertIsNotNone(settled['first_text_at'])
                self.assertFalse(client.pending_file.exists())
            finally:
                client.release.set()
                broker.stop.set()
                broker.thread.join(3)

    def test_unconfirmed_stream_stops_batch(self):
        with tempfile.TemporaryDirectory(dir=ROOT/".cache") as name:
            folder = Path(name)
            job = folder/'job-00001'
            job.mkdir()
            atomic_json(job/'generation_request.json', {})
            atomic_json(job/'generation_response.json', {'settled': False})
            broker = Broker.__new__(Broker)
            with self.assertRaisesRegex(RuntimeError, 'completion unconfirmed'):
                broker.settle(job)

    def test_errors_and_lateness_are_independent(self):
        with tempfile.TemporaryDirectory(dir=ROOT/".cache") as name:
            folder = Path(name)
            records = [dict(mode='B', deadline_s=1, result_type='sources_only',
                            errors=['backend error'], late=True, publication_ms=1001)]
            row = next(r for r in summarize(folder, records) if r['mode'] == 'B' and r['deadline_s'] == 1)
            self.assertEqual((row['sources_only'], row['errors'], row['late']), (1, 1, 1))
            self.assertEqual(load(folder/'details.json')['completed_trials'], 1)


if __name__ == '__main__':
    unittest.main()

