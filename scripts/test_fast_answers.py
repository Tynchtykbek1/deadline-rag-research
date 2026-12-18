import unittest

from fast_answers import citation_support, rouge_l, token_f1


class FastAnswerMetricTests(unittest.TestCase):
    def test_token_f1(self):
        self.assertAlmostEqual(token_f1('a b c', 'a b d'), 2 / 3)
        self.assertEqual(token_f1('', 'a'), 0.0)

    def test_rouge_l(self):
        self.assertAlmostEqual(rouge_l('a b c', 'a x b c'), 6 / 7)
        self.assertEqual(rouge_l('x', 'y'), 0.0)

    def test_citation_support(self):
        claims = [{'text': 'Alpha affects the liver', 'sources': ['S1']},
                  {'text': 'Alpha causes blindness', 'sources': ['S1']}]
        result = citation_support(claims, {'S1': 'Alpha disease affects liver cells'})
        self.assertEqual((result['supported_claims'], result['claims']), (1, 2))


if __name__ == '__main__':
    unittest.main()
