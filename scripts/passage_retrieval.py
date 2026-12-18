"""Passage level for the retrieval hierarchy: topic -> document -> passage.

Each benchmark document is split into short passages of whole sentences.
Passages are only a search view: benchmark documents and qrels never change.
A document is ranked by the score of its best passage (MaxP), so the
document-level metrics stay comparable with the frozen test100 table.
"""
import re
import time
from collections import defaultdict

from local_rag import LocalRetrieval
from run_bm25 import BM25, tokenize

SENTENCE_END = re.compile(r'(?<=[.!?])\s+|\n+')


def split_document(doc, max_words=60):
    """Split one document into passages of whole sentences, about max_words words each.

    The first text block of every document is its topic title. It is kept as a
    separate field and is added to each passage only for indexing, so that a
    passage taken out of its document still says which condition it is about.
    """
    if max_words < 1:
        raise ValueError('max_words must be positive')
    title, _, body = doc['text'].partition('\n\n')
    if not body.strip():
        title, body = '', doc['text']
    sentences = []
    for sentence in (s.strip() for s in SENTENCE_END.split(body)):
        words = sentence.split()
        # Long bullet lists have no sentence end, so they are cut into word windows.
        sentences += [' '.join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
    groups, current, words = [], [], 0
    for sentence in sentences:
        size = len(sentence.split())
        if current and words + size > max_words:
            groups.append(current)
            current, words = [], 0
        current.append(sentence)
        words += size
    if current:
        groups.append(current)
    passages = []
    for i, group in enumerate(groups, 1):
        text = ' '.join(group)
        passages.append({'id': f"{doc['id']}#p{i}", 'doc_id': doc['id'], 'topic': doc['topic'],
                         'position': i, 'title': title, 'text': text,
                         'index_text': f'{title}\n\n{text}' if title else text})
    return passages


class PassageRetrieval:
    """BM25 over passages, flat or inside the topics chosen by the first stage."""

    def __init__(self, documents, max_words=60):
        self.max_words = max_words
        self.documents = LocalRetrieval(documents)
        self.passages = [p for d in self.documents.documents for p in split_document(d, max_words)]
        self.passage_by_id = {p['id']: p for p in self.passages}
        self.by_topic = defaultdict(list)
        for p in self.passages:
            self.by_topic[p['topic']].append(p)
        self.flat = BM25([{'id': p['id'], 'text': p['index_text']} for p in self.passages])

    def search(self, query, mode='passage_hierarchical', topic_k=5, candidate_k=50, passage_k=10):
        if mode not in ('passage_flat', 'passage_hierarchical') or min(topic_k, candidate_k, passage_k) < 1:
            raise ValueError('Invalid retrieval settings')
        start = time.perf_counter()
        selected, topic_ms, eligible = [], 0.0, len(self.passages)
        if not tokenize(query):
            ranked, eligible = [], 0
        elif mode == 'passage_flat':
            ranked = self.flat.search(query, len(self.passages))
        else:
            t = time.perf_counter()
            topics = self.documents.topic_index.search(query, topic_k)
            selected = [{'topic_id': tid, 'topic': self.documents.topic_by_id[tid]['name'], 'score': score}
                        for tid, score in topics if score > 0]
            topic_ms = (time.perf_counter() - t) * 1000
            scoped = [p for s in selected for p in self.by_topic[s['topic']]]
            eligible = len(scoped)
            # Passages outside the selected topics never enter this second-stage index.
            ranked = BM25([{'id': p['id'], 'text': p['index_text']} for p in scoped]).search(
                query, len(scoped)) if scoped else []
        ranked = [(pid, score) for pid, score in ranked if score > 0]
        best = {}
        for pid, score in ranked:  # ranked is sorted, so the first passage seen is the best one
            best.setdefault(self.passage_by_id[pid]['doc_id'], (pid, score))
        documents = sorted(best.items(), key=lambda item: (-item[1][1], item[0]))[:candidate_k]
        return {'mode': mode, 'max_words': self.max_words, 'selected_topics': selected,
                'topic_selection_ms': topic_ms, 'eligible_passage_count': eligible,
                'results': [{'doc_id': did, 'score': score, 'best_passage_id': pid, 'rank': i}
                            for i, (did, (pid, score)) in enumerate(documents, 1)],
                'passages': [{'passage_id': pid, 'doc_id': self.passage_by_id[pid]['doc_id'], 'score': score,
                              'text': self.passage_by_id[pid]['text'], 'rank': i}
                             for i, (pid, score) in enumerate(ranked[:passage_k], 1)],
                'retrieval_ms': (time.perf_counter() - start) * 1000}


def make_passage_context(retrieval, evidence_k=3):
    """Prompt evidence made of the top passages instead of cut document prefixes."""
    return [{'doc_id': p['doc_id'], 'passage_id': p['passage_id'], 'score': p['score'],
             'rank': p['rank'], 'text': p['text'], 'characters_omitted': 0}
            for p in retrieval['passages'][:evidence_k]]
