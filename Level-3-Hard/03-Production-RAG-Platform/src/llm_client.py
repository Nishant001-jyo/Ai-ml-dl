"""LLM answer generation from cited evidence, with an offline fallback."""
import os

from src.citation import format_context

MODEL = "claude-sonnet-5"


def get_client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    import anthropic
    return anthropic.Anthropic()


def generate_answer(client, query, evidence):
    if client is None:
        top_chunk = evidence[0][0]["text"] if evidence else "No evidence retrieved."
        return f"[offline mode, no LLM call] Most relevant passage: {top_chunk}"

    context = format_context(evidence)
    prompt = f"""Answer the question using ONLY the numbered context below.
Cite passages inline like [1], [2]. If the answer isn't in the context, say so.

CONTEXT:
{context}

QUESTION: {query}"""
    resp = client.messages.create(model=MODEL, max_tokens=500,
                                   messages=[{"role": "user", "content": prompt}])
    return resp.content[0].text
