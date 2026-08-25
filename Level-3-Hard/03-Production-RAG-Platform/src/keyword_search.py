"""Keyword Search — BM25 over the same chunks, giving exact-term matching
that dense/semantic search alone can miss (e.g. exact error codes, API
endpoint names, product SKUs)."""
from rank_bm25 import BM25Okapi


class KeywordIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        tokenized = [c["text"].lower().split() for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

    def search(self, query, k=10):
        scores = self.bm25.get_scores(query.lower().split())
        ranked = sorted(zip(self.chunks, scores), key=lambda t: t[1], reverse=True)
        return [(c, float(s)) for c, s in ranked[:k] if s > 0]
