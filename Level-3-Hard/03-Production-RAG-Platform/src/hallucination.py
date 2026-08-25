"""Hallucination Detection — flags claims in the answer that aren't
supported by the retrieved evidence. Offline: lexical overlap heuristic.
With an API key: LLM-as-judge, which catches semantic (not just lexical)
unsupported claims."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL = "claude-haiku-4-5-20251001"


def _lexical_overlap(answer, context_text):
    if not context_text.strip():
        return 0.0
    vec = TfidfVectorizer(stop_words="english").fit([answer, context_text])
    m = vec.transform([answer, context_text])
    return float(cosine_similarity(m[0], m[1])[0][0])


def check(answer, evidence, client=None):
    context_text = "\n".join(c["text"] for c, _ in evidence)

    if client is None:
        overlap = _lexical_overlap(answer, context_text)
        return {"method": "offline_lexical_overlap", "score": round(overlap, 3),
                "flag": "possible_hallucination" if overlap < 0.1 else "ok"}

    prompt = f"""CONTEXT:
{context_text}

ANSWER:
{answer}

Does the ANSWER contain any claims NOT supported by the CONTEXT? Reply with
ONLY one word: "clean" or "hallucination_detected"."""
    try:
        resp = client.messages.create(model=MODEL, max_tokens=10,
                                       messages=[{"role": "user", "content": prompt}])
        verdict = resp.content[0].text.strip().lower()
        return {"method": "llm_judge", "score": None, "flag": verdict}
    except Exception as e:
        return {"method": "error", "score": None, "flag": f"check_failed: {e}"}
