import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import Mock, patch

import final_eval as f
from test_milestone2 import test_temp


class FinalTests(unittest.TestCase):
    def test_selection_exact_seed_and_independent_order(self):
        ids = [f'q{i:04}' for i in range(2398)]
        expected = sorted(random.Random(2026).sample(sorted(ids),100))
        self.assertEqual(f.selected_ids(list(reversed(ids)),100),expected)
        self.assertEqual(len(set(expected)),100)
        self.assertEqual(len(set(f.selected_ids(ids,3))),3)
        with self.assertRaises(ValueError): f.selected_ids(['x','x'],1)

    def test_judge_requires_all_dimensions_valid_scores(self):
        obj = {d:{'score':1,'explanation':'Partial coverage.'} for d in f.DIMENSIONS}
        self.assertEqual(f.validate_judge(json.dumps(obj)),obj)
        for score in (True,3,'2',None):
            bad = {**obj,'correctness':{'score':score,'explanation':'x'}}
            with self.assertRaises(ValueError): f.validate_judge(json.dumps(bad))
        with self.assertRaises(ValueError): f.validate_judge('{}')

    def test_checkpoint_checks_freeze_and_payload(self):
        with test_temp() as temp, patch.object(f,'FINAL',Path(temp)):
            (Path(temp)/'freeze.json').write_text('{}')
            path = Path(temp)/'record.json'
            f.save_record(path,{'ranking':[['d',1.0]]})
            self.assertEqual(f.record(path)['ranking'],[['d',1.0]])
            value = json.loads(path.read_text()); value['result']['ranking']=[]
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError): f.record(path)

    def test_judge_rejects_token_limit_preserves_raw(self):
        with test_temp() as temp, patch.object(f,'OllamaLocal') as factory:
            client = factory.return_value
            client.model='fake:test';client.options={}
            client.request.return_value={'done':True,'done_reason':'length','response':'partial'}
            path=Path(temp)/'judge.json'
            f.judge_worker(str(path),'untrusted DATA_JSON')
            result=json.loads(path.read_text())
            self.assertEqual(result['response']['response'],'partial')
            self.assertIn('Incomplete',result['error'])
            self.assertNotIn('scores',result)
            client.request.assert_called_once()

    def test_study_attempt_sentinel_prevents_retry(self):
        with test_temp() as temp, patch.object(f,'FINAL',Path(temp)), patch.object(f,'verify_freeze'), \
             patch.object(f,'read_jsonl',return_value=[]), patch.object(f,'OllamaLocal') as factory, \
             patch.object(f,'DeadlineService') as service:
            folder=Path(temp)/'study3';folder.mkdir()
            (Path(temp)/'dev_selected_ids.json').write_text(json.dumps({'ids':['q1','q2','q3']}))
            for qid in ('q1','q2','q3'):
                (folder/(qid+'.generation.attempt.json')).write_text('{}')
            f.study3()
            service.assert_not_called()
            factory.return_value.request.assert_not_called()


if __name__=='__main__': unittest.main()
