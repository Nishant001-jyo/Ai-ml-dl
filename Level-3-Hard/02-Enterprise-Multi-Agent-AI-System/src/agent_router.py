"""Agent Router — decides which specialist agent should handle a request.
Heuristic keyword routing by default; LLM classification when an API key
is available (more robust to phrasing the keyword list doesn't anticipate)."""
MODEL = "claude-haiku-4-5-20251001"

KEYWORDS = {
    "coding": ["function", "code", "python", "bug", "script", "algorithm", "class ", "debug"],
    "data": ["revenue", "sales", "average", "total", "region", "how many", "top", "sum of"],
    "research": ["what is", "explain", "who", "recent", "latest", "compare", "history of"],
}


def heuristic_route(request: str) -> str:
    r_lower = request.lower()
    scores = {agent: sum(1 for kw in kws if kw in r_lower) for agent, kws in KEYWORDS.items()}
    best_agent = max(scores, key=scores.get)
    return best_agent if scores[best_agent] > 0 else "research"   # default fallback


def llm_route(client, request: str) -> str:
    prompt = f"""Route this request to exactly one specialist agent. Reply with
ONLY one word: "research", "coding", or "data".

- research: general knowledge questions, explanations, current events
- coding: writing/debugging/explaining code
- data: questions about the company sales dataset (revenue, units, regions, products)

Request: "{request}" """
    resp = client.messages.create(model=MODEL, max_tokens=10,
                                   messages=[{"role": "user", "content": prompt}])
    answer = resp.content[0].text.strip().lower()
    return answer if answer in ("research", "coding", "data") else heuristic_route(request)


def route(request: str, client=None) -> str:
    if client is not None:
        try:
            return llm_route(client, request)
        except Exception:
            pass
    return heuristic_route(request)
