import unittest

from passage_retrieval import PassageRetrieval, make_passage_context, split_document

DOCS = [
    {'id': 'd1', 'topic': 'alpha disease', 'text': 'alpha disease\n\nAlpha disease is rare. It affects the liver. '
     'Treatment uses diet changes.'},
    {'id': 'd2', 'topic': 'alpha disease', 'text': 'alpha disease\n\nAlpha disease is inherited in an autosomal recessive pattern.'},
    {'id': 'd3', 'topic': 'beta syndrome', 'text': 'beta syndrome\n\nBeta syndrome causes short stature and heart defects.'},
]


class PassageTests(unittest.TestCase):
    def test_split_keeps_whole_sentences_and_title(self):
        passages = split_document(DOCS[0], max_words=8)
        self.assertEqual([p['text'] for p in passages],
                         ['Alpha disease is rare. It affects the liver.', 'Treatment uses diet changes.'])
        self.assertTrue(all(p['index_text'].startswith('alpha disease\n\n') for p in passages))
        self.assertEqual([p['id'] for p in passages], ['d1#p1', 'd1#p2'])

    def test_long_list_without_sentence_end_is_cut(self):
        doc = {'id': 'd', 'topic': 't', 'text': 't\n\n' + ' '.join(['word'] * 25)}
        self.assertEqual([len(p['text'].split()) for p in split_document(doc, 10)], [10, 10, 5])

    def test_document_ranked_by_best_passage(self):
        retriever = PassageRetrieval(DOCS, max_words=8)
        for mode in ('passage_flat', 'passage_hierarchical'):
            result = retriever.search('How is alpha disease treated with diet?', mode)
            self.assertEqual(result['results'][0]['doc_id'], 'd1')
            self.assertEqual(result['results'][0]['best_passage_id'], 'd1#p2')
            ids = [r['doc_id'] for r in result['results']]
            self.assertEqual(len(ids), len(set(ids)))

    def test_hierarchy_never_returns_unselected_topic(self):
        result = PassageRetrieval(DOCS).search('alpha liver', 'passage_hierarchical', topic_k=1)
        self.assertEqual({r['doc_id'] for r in result['results']} - {'d1', 'd2'}, set())

    def test_context_uses_passages(self):
        result = PassageRetrieval(DOCS, max_words=8).search('diet changes', 'passage_flat')
        context = make_passage_context(result, evidence_k=1)
        self.assertEqual(context[0]['text'], 'Treatment uses diet changes.')

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            PassageRetrieval(DOCS).search('alpha', 'flat')


if __name__ == '__main__':
    unittest.main()
