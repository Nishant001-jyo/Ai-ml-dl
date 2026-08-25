"""Reranker — reorders hybrid-retrieval candidates by relevance. Heuristic
default (keep the RRF order); LLM rescoring pass when an API key is
available."""
MODEL = "claude-haiku-4-5-20251001"


def heuristic_rerank(candidates, top_k):
    return candidates[:top_k]


def llm_rerank(client, query, candidates, top_k):
    scored = []
    for chunk, _score in candidates:
        prompt = (f"Query: {query}\nPassage: {chunk['text'][:400]}\n"
                  f"Rate relevance 0-10. Reply with ONLY the number.")
        resp = client.messages.create(model=MODEL, max_tokens=5,
                                       messages=[{"role": "user", "content": prompt}])
        try:
            score = float(resp.content[0].text.strip())
        except ValueError:
            score = 0.0
        scored.append((chunk, score))
    return sorted(scored, key=lambda t: t[1], reverse=True)[:top_k]


def rerank(query, candidates, client=None, top_k=5):
    if not candidates:
        return []
    if client is not None:
        try:
            return llm_rerank(client, query, candidates, top_k)
        except Exception:
            pass
    return heuristic_rerank(candidates, top_k)
