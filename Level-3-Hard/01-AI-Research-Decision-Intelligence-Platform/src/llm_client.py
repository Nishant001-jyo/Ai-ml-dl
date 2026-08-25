"""Thin wrapper around the Anthropic client so the rest of the pipeline
doesn't need to import anthropic directly or handle the no-key case itself."""
import os

MODEL = "claude-sonnet-5"


def get_client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    import anthropic
    return anthropic.Anthropic()


def generate_answer(client, question, evidence):
    context = "\n".join(f"- ({e['source']}) {e['text']}" for e in evidence)
    if client is None:
        # Offline fallback: extractive "answer" from the top passage
        top = evidence[0]["text"] if evidence else "No evidence retrieved."
        return f"[offline mode, no LLM call] Most relevant evidence: {top}"
    prompt = f"""Answer the question using the evidence below. Be concise and
cite which source(s) informed your answer.

EVIDENCE:
{context}

QUESTION: {question}"""
    resp = client.messages.create(model=MODEL, max_tokens=500,
                                   messages=[{"role": "user", "content": prompt}])
    return resp.content[0].text
