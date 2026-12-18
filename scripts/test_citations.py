import json
import time
import unittest

from local_rag import citation_map, generate, make_prompt, validate_answer, valid_snapshot
from test_milestone2 import FakeClient, snapshot


class CitationTests(unittest.TestCase):
    def test_local_order_and_prompt_qualifiers(self):
        evidence = [{'doc_id': 'd_b', 'text': 'Some cases; about 20 percent may qualify.'},
                    {'doc_id': 'd_a', 'text': 'Other cases.'}]
        self.assertEqual(citation_map(evidence), {'S1': 'd_b', 'S2': 'd_a'})
        prompt = make_prompt('question', evidence)
        self.assertIn('[S1]\nSome cases; about 20 percent may qualify.', prompt)
        self.assertNotIn('d_b', prompt)
        for requirement in ('1-3 concise claims', 'some cases', 'may', 'percentages', 'universal claims'):
            self.assertIn(requirement, prompt)

    def test_labels_map_to_original_ids(self):
        result = validate_answer('Some cases may qualify [S2]. About 20 percent do [S1][S2].',
                                 {'S1': 'd_b', 'S2': 'd_a'})
        self.assertTrue(result['valid'])
        self.assertEqual(result['citations'], ['d_a', 'd_b'])
        self.assertEqual(result['citation_labels'], ['S1', 'S2'])
        self.assertEqual(result['faithfulness'], 'not_assessed')

    def test_missing_unknown_and_malformed_citations_rejected(self):
        for text in ('No citations.', 'Claim [S4].', 'Claim [d_a].', 'Claim [S1, S2].',
                     'Claim [S1] and [S2', 'Claim [[S1]].'):
            with self.subTest(text=text):
                result = validate_answer(text, {'S1': 'd_a', 'S2': 'd_b'})
                self.assertFalse(result['valid'])
                self.assertIsNone(result['answer'])

    def test_rejection_preserves_text_and_metrics(self):
        text = 'Uncited generated text.'
        result = generate(snapshot(), 'alpha', FakeClient({'done': True, 'done_reason': 'stop',
                          'response': text, 'eval_duration': 123}), time.perf_counter()+1)
        self.assertEqual(result['rejected_text'], text)
        self.assertIsNone(result['answer'])
        self.assertEqual(result['ollama_metrics']['eval_duration'], 123)
        self.assertEqual(result['status'], 'invalid_structure')

    def test_snapshot_mapping_cannot_be_reassigned(self):
        result = generate(snapshot(), 'alpha', FakeClient({'done': True, 'done_reason': 'stop',
                          'response': json.dumps({'status': 'answer', 'claims': [{'text': 'Claim.', 'sources': ['S1']}]})}), time.perf_counter()+1)
        self.assertTrue(valid_snapshot(result, {'d_a', 'd_b', 'd_c'}))
        result['citation_map']['S1'] = 'd_c'
        self.assertFalse(valid_snapshot(result, {'d_a', 'd_b', 'd_c'}))

    def test_truncated_output_with_valid_label_is_not_answer(self):
        result = generate(snapshot(), 'alpha', FakeClient({'done': True, 'done_reason': 'length',
                          'response': 'Partial [S1].'}), time.perf_counter()+1)
        self.assertEqual(result['status'], 'incomplete_generation')
        self.assertIsNone(result['answer'])
        self.assertEqual(result['discarded_partial_text'], 'Partial [S1].')


if __name__ == '__main__':
    unittest.main()
