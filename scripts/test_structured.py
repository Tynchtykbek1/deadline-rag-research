import json
import time
import unittest
from unittest.mock import patch

from local_rag import OllamaLocal, generate, validate_structured
from test_milestone2 import snapshot, test_temp


class StructuredTests(unittest.TestCase):
    def test_reject_invalid_structures(self):
        for raw in ('not JSON', '{}', '{"status":"answer","claims":[]}',
                    '{"status":"insufficient_evidence","claims":[{}]}',
                    '{"status":"answer","claims":[{"text":"x","sources":[]}]}',
                    '{"status":"answer","claims":[{"text":"x","sources":["S9"]}]}',
                    '{"status":"answer","claims":[{"text":"x","sources":"S1"}]}'):
            with self.subTest(raw=raw):
                self.assertFalse(validate_structured(raw, {'S1': 'd_a'})['valid'])

    def test_wire_request_and_rendering(self):
        raw = json.dumps({'status': 'answer', 'claims': [
            {'text': 'Some cases may qualify.', 'sources': ['S1']}]})
        with test_temp() as temp, patch('local_rag.http.client.HTTPConnection') as conn:
            client = OllamaLocal(pending_dir=temp)
            client.model_identity = {'available': True}
            response = conn.return_value.getresponse.return_value
            response.status = 200
            response.readline.return_value = json.dumps({'response': raw, 'done': True,
                'done_reason': 'stop', 'eval_count': 42}).encode() + b'\n'
            result = generate(snapshot(), 'alpha', client, time.perf_counter()+120)
            args = conn.return_value.request.call_args.args
            self.assertEqual(args[:2], ('POST', '/api/generate'))
            body = json.loads(args[2])
            self.assertEqual(body['prompt'], result['prompt'])
            self.assertEqual(body['model'], client.model)
            self.assertEqual(body['options'], client.options)
            self.assertEqual(body['options']['num_ctx'], 2048)
            self.assertEqual(body['options']['num_predict'], 384)
            labels = body['format']['oneOf'][0]['properties']['claims']['items']['properties']['sources']['items']['enum']
            self.assertEqual(labels, list(result['citation_map']))
            self.assertEqual(result['answer'], 'Some cases may qualify. [S1]')
            self.assertEqual(result['raw_output'], raw)
            self.assertEqual(result['faithfulness'], 'not_assessed')
            self.assertEqual(result['citations'], [result['citation_map']['S1']])
            self.assertEqual(conn.return_value.request.call_count, 1)


if __name__ == '__main__':
    unittest.main()
