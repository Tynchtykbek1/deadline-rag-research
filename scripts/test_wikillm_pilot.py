"""WikiLLM pilot checks with a fake model; no Ollama needed."""
import json
import tempfile
import unittest
from pathlib import Path

import wikillm_pilot as pilot


class FakeModel:
    """Always cites the first source, picks the right page, keeps section order."""
    model = 'fake:1'
    options = {}

    def request(self, path, body, end=None):
        props = body['format']['properties']
        if 'sections' in props:
            labels = props['sections']['items']['properties']['source']['enum']
            answer = {'summary': 'A short summary.',
                      'sections': [{'title': f'Part {i}', 'text': 'Some text.', 'source': label}
                                   for i, label in enumerate(labels, 1)]}
        elif 'page' in props:
            question = body['prompt'].split('Question: ')[1].split('\n')[0].lower()
            lines = [l for l in body['prompt'].splitlines() if l.startswith('[P')]
            match = [l for l in lines if l.split('] ')[1].split(':')[0] in question]
            answer = {'page': (match or lines)[0][1:].split(']')[0]}
        else:
            answer = {'ranking': props['ranking']['items']['enum']}
        return {'done': True, 'done_reason': 'stop', 'response': json.dumps(answer)}


class WikiPilotTests(unittest.TestCase):
    def test_lint_finds_bad_and_missing_citations(self):
        docs = {'x': [{'id': 'd1'}, {'id': 'd2'}]}
        page = {'topic': 'x', 'sections': [{'text': 'a', 'doc_id': 'd1'}, {'text': '', 'doc_id': 'zz'}]}
        self.assertEqual(pilot.lint([page], docs), [{'topic': 'x', 'invalid_citations': 1,
                                                     'empty_sections': 1, 'uncited_documents': ['d2']}])

    def test_full_run_with_fake_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            report = pilot.run(FakeModel(), out, topic_count=2)
            self.assertEqual(report['pages_built'], 2)
            self.assertEqual(report['query_errors'], 0)
            self.assertEqual(report['page_choice_accuracy'], 1.0)
            # every section cites a real document, so recall@5 must be perfect
            self.assertEqual(report['recall']['wiki']['5'], 1.0)
            self.assertTrue((out / 'wiki/index.md').read_text(encoding='utf-8').startswith('# Index'))
            self.assertTrue((out / 'wiki/log.md').exists())
            with self.assertRaises(FileExistsError):
                pilot.run(FakeModel(), out, topic_count=2)

    def test_quarantine_stops_run_and_resume_finishes_it(self):
        class Breaks(FakeModel):
            calls = 0

            def request(self, path, body, end=None):
                Breaks.calls += 1
                if Breaks.calls == 4:  # 2 pages, 1 page choice, then the section ranking is blocked
                    raise RuntimeError('Prior cancellation not acknowledged; generation quarantined: x')
                return super().request(path, body, end)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            with self.assertRaises(pilot.Quarantined):
                pilot.run(Breaks(), out, topic_count=2)
            # the two pages were saved; the blocked query was not recorded as an error
            self.assertEqual(len(list((out / 'wiki/pages').glob('*.json'))), 2)
            self.assertEqual(pilot.read_rows(out / 'per_query.jsonl'), [])
            report = pilot.run(FakeModel(), out, topic_count=2, resume=True)
            self.assertEqual(report['pages_built'], 2)
            self.assertEqual(report['query_errors'], 0)
            self.assertEqual(report['recall']['wiki']['5'], 1.0)

    def test_incomplete_generation_reports_done_reason(self):
        class Cut(FakeModel):
            def request(self, path, body, end=None):
                return {'done': True, 'done_reason': 'length', 'response': '{"summ'}

        with self.assertRaisesRegex(ValueError, "done_reason='length'"):
            pilot.ask_json(Cut(), 'p', {}, 1)


if __name__ == '__main__':
    unittest.main()
