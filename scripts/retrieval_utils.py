"""Deterministic fusion and versioned embedding-cache identities."""
import hashlib
import json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rrf(*rankings, constant=60, k=50):
    scores = {}
    for ranking in rankings:
        ids = [did for did, _ in ranking]
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate RRF input')
        for rank, did in enumerate(ids, 1):
            scores[did] = scores.get(did, 0.0) + 1 / (constant + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]


def cache_identity(corpus_hash, model_id, revision, settings):
    if not revision:
        raise ValueError('An actual model revision is required')
    return {'format': 1, 'corpus_sha256': corpus_hash, 'model_id': model_id,
            'revision': revision, 'encoding': settings}


def cache_key(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def cache_valid(folder, identity):
    """Reject stale identities, missing files, malformed metadata and changed arrays."""
    try:
        meta = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
        return (meta['identity'] == identity and
                meta['array_sha256'] == digest(folder / 'embeddings.npy'))
    except (OSError, ValueError, KeyError):
        return False
