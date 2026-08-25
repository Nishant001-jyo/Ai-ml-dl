"""Reranker — reorders retrieved candidates by relevance to the query.
Default: keep the retriever's own similarity order (already a reasonable
signal). With an API key, does an LLM-based relevance rescoring pass, which
often catches semantic relevance the lexical retriever's score misses."""
MODEL = "claude-haiku-4-5-20251001"


def heuristic_rerank(query, candidates):
    return sorted(candidates, key=lambda c: c.get("score") or 0, reverse=True)


def llm_rerank(client, query, candidates, top_k=5):
    scored = []
    for c in candidates:
        prompt = (f"Query: {query}\nPassage: {c['text']}\n"
                  f"Rate this passage's relevance to the query from 0 to 10. Reply with ONLY the number.")
        resp = client.messages.create(model=MODEL, max_tokens=5,
                                       messages=[{"role": "user", "content": prompt}])
        try:
            llm_score = float(resp.content[0].text.strip())
        except ValueError:
            llm_score = 0.0
        scored.append(dict(c, rerank_score=llm_score))
    return sorted(scored, key=lambda c: c["rerank_score"], reverse=True)[:top_k]


def rerank(query, candidates, client=None, top_k=5):
    if not candidates:
        return []
    if client is not None:
        try:
            return llm_rerank(client, query, candidates, top_k=top_k)
        except Exception:
            pass
    return heuristic_rerank(query, candidates)[:top_k]
