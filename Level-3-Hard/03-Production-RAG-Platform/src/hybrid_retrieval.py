"""Hybrid Retrieval — combines BM25 (keyword) and vector (semantic) search
via Reciprocal Rank Fusion (RRF), a simple, robust way to merge two ranked
lists without needing to normalize incomparable raw scores."""
RRF_K = 60


def reciprocal_rank_fusion(*ranked_lists, k=RRF_K, top_k=10):
    scores = {}
    chunk_lookup = {}
    for ranked in ranked_lists:
        for rank, (chunk, _score) in enumerate(ranked):
            cid = chunk["chunk_id"]
            chunk_lookup[cid] = chunk
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    ranked_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [(chunk_lookup[cid], scores[cid]) for cid in ranked_ids]


def hybrid_search(query, vector_store, keyword_index, top_k=10):
    vector_results = vector_store.search(query, k=top_k * 2)
    keyword_results = keyword_index.search(query, k=top_k * 2)
    return reciprocal_rank_fusion(vector_results, keyword_results, top_k=top_k)
