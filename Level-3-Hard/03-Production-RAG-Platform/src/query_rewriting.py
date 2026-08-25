"""Query Rewriting — expands short/ambiguous user queries into a more
complete search query before retrieval, using an LLM when available. Falls
back to returning the query unchanged (identity) offline."""
MODEL = "claude-haiku-4-5-20251001"


def rewrite_query(query, client=None):
    if client is None:
        return query
    prompt = f"""Rewrite this search query to be more explicit and complete
for a document search engine, expanding abbreviations and vague references.
Reply with ONLY the rewritten query, nothing else.

Original query: "{query}" """
    try:
        resp = client.messages.create(model=MODEL, max_tokens=60,
                                       messages=[{"role": "user", "content": prompt}])
        rewritten = resp.content[0].text.strip().strip('"')
        return rewritten or query
    except Exception:
        return query
