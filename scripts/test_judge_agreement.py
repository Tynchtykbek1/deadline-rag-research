import csv
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import judge_agreement as ja
from test_milestone2 import test_temp


def answer(qid, f1, status='completed'):
    return {'condition': 'fast', 'query_id': qid, 'question': 'q?', 'status': status, 'answer': 'a [S1]',
            'reference': 'ref', 'token_f1': f1, 'evidence': [{'label': 'S1', 'doc_id': 'd1', 'text': 'ev'}]}


def scores(c, f):
    return {d: {'score': v, 'explanation': 'x'} for d, v in
            (('correctness', c), ('completeness', 1), ('faithfulness', f), ('citation_support', 1))}


class JudgeAgreementTests(unittest.TestCase):
    def test_weighted_kappa(self):
        self.assertAlmostEqual(ja.weighted_kappa([(0, 0), (1, 1), (2, 2)]), 1.0)
        self.assertIsNone(ja.weighted_kappa([]))
        self.assertIsNone(ja.weighted_kappa([(1, 1), (1, 1)]))  # no variation: kappa undefined
        self.assertLess(ja.weighted_kappa([(0, 2), (2, 0), (1, 1)]), 0)

    def test_spearman_with_ties(self):
        self.assertAlmostEqual(ja.spearman([.1, .2, .3, .4], [0, 1, 1, 2]), 0.9486832980505138)
        self.assertIsNone(ja.spearman([.1, .2], [0, 1]))

    def run_folder(self, temp):
        run = Path(temp)
        rows = [answer('q1', .1), answer('q2', .5), answer('q3', .9), answer('q4', 0, 'insufficient_evidence')]
        (run / 'answers.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
        with (run / 'manual_labels.csv').open('w', encoding='utf-8', newline='') as f:
            w = csv.writer(f)
            w.writerow(['condition', 'query_id', 'question', 'answer', 'reference_answer_start',
                        'correctness_0_1_2', 'faithfulness_0_1_2', 'note'])
            for qid, c, fa in (('q1', '0', '1'), ('q2', '1', '2'), ('q3', '2', ''), ('q4', '0', '0')):
                w.writerow(['fast', qid, '', '', '', c, fa, ''])
        return run

    def test_agreement_uses_completed_answers_and_filled_labels(self):
        with test_temp() as temp:
            run = self.run_folder(temp)
            records = [{'query_id': 'q1', 'scores': scores(0, 1)}, {'query_id': 'q2', 'scores': scores(2, 2)},
                       {'query_id': 'q3', 'error': 'TimeoutError'}]
            ja.judge_file(run, 'm:1').write_text('\n'.join(json.dumps(r) for r in records), encoding='utf-8')
            with patch('builtins.print'):
                report = ja.agreement(run, 'fast', 'm:1')
            self.assertEqual(report['answers_completed'], 3)
            self.assertEqual(report['correctness']['n'], 2)
            self.assertEqual(report['correctness']['exact_agreement'], .5)
            self.assertEqual(report['faithfulness']['exact_agreement'], 1.0)
            self.assertEqual(report['token_f1_vs_manual_correctness']['n'], 3)
            self.assertAlmostEqual(report['token_f1_vs_manual_correctness']['spearman'], 1.0)
            self.assertTrue((run / 'agreement_m_1_manual_labels.json').exists())
            self.assertEqual(report['annotator'], 'human')

    def test_ai_annotator_is_reported_as_such(self):
        with test_temp() as temp:
            run = self.run_folder(temp)
            (run / 'claude_labels.csv').write_text((run / 'manual_labels.csv').read_text(encoding='utf-8'), encoding='utf-8')
            ja.judge_file(run, 'm:1').write_text(json.dumps({'query_id': 'q1', 'scores': scores(0, 1)}) + '\n')
            with patch('builtins.print'):
                report = ja.agreement(run, 'fast', 'm:1', 'claude_labels.csv', 'Claude (AI)')
            self.assertEqual(report['annotator'], 'Claude (AI)')
            self.assertIn('two models', report['caveat'])
            self.assertTrue((run / 'agreement_m_1_claude_labels.json').exists())

    def test_invalid_manual_score_is_rejected(self):
        with test_temp() as temp:
            run = self.run_folder(temp)
            text = (run / 'manual_labels.csv').read_text(encoding='utf-8').replace('fast,q1,,,,0,1', 'fast,q1,,,,3,1')
            (run / 'manual_labels.csv').write_text(text, encoding='utf-8')
            with self.assertRaises(ValueError):
                ja.read_manual(run, 'fast')

    def test_sheet_escapes_and_skips_unanswered(self):
        with test_temp() as temp:
            run = self.run_folder(temp)
            with patch('builtins.print'):
                ja.write_sheet(run, 'fast')
            page = (run / 'review.html').read_text(encoding='utf-8')
            self.assertEqual(page.count('<section>'), 3)

    def test_interactive_selection_limits_all_steps(self):
        with test_temp() as temp:
            run = self.run_folder(temp)
            rows = [json.loads(l) for l in (run / 'answers.jsonl').read_text().splitlines()]
            rows[0]['answer'] = 'x </script><b>y'
            (run / 'answers.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
            with patch('builtins.print'):
                ja.write_interactive(run, 'fast', 2)
            chosen = json.loads((run / 'selection.json').read_text())['ids']
            self.assertEqual(len(chosen), 2)
            self.assertEqual([r['query_id'] for r in ja.read_answers(run, 'fast')], chosen)
            page = (run / 'review_interactive.html').read_text()
            self.assertNotIn('__DATA__', page)
            self.assertEqual(page.count('</script>'), 1)  # answer text cannot close the script tag

    def test_judge_prompt_keeps_reference_out_of_instructions(self):
        prompt = ja.judge_prompt(answer('q1', .1))
        self.assertIn('DATA_JSON', prompt)
        self.assertIn('"reference_answer": "ref"', prompt)


    def test_judge_is_resumable_and_records_errors(self):
        class Fake:
            def __init__(self, **kw):
                self.options, self.pending_file = {}, Path(temp) / 'none'
            def request(self, path, body, end):
                calls.append(1)
                if len(calls) > 1:
                    raise TimeoutError('slow')
                return {'done': True, 'done_reason': 'stop', 'response': json.dumps(scores(2, 2))}
        with test_temp() as temp:
            run = self.run_folder(temp)
            ja.judge_file(run, 'm:1').write_text(json.dumps({'query_id': 'q1', 'scores': scores(1, 1)}) + '\n')
            calls = []
            with patch('judge_agreement.OllamaLocal', Fake), patch('builtins.print'):
                ja.run_judge(run, 'fast', 'm:1')
            records = [json.loads(l) for l in ja.judge_file(run, 'm:1').read_text().splitlines()]
            self.assertEqual([r['query_id'] for r in records], ['q1', 'q2', 'q3'])
            self.assertIn('scores', records[1])
            self.assertIn('error', records[2])


if __name__ == '__main__':
    unittest.main()
