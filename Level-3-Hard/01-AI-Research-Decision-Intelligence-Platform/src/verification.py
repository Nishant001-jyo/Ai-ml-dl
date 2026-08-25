"""Fact Verification — checks whether the generated answer is actually
supported by the retrieved evidence, catching unsupported/hallucinated
claims before they reach the user."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL = "claude-haiku-4-5-20251001"


def _lexical_support(answer, evidence_text):
    if not evidence_text.strip():
        return 0.0
    vec = TfidfVectorizer(stop_words="english").fit([answer, evidence_text])
    m = vec.transform([answer, evidence_text])
    return float(cosine_similarity(m[0], m[1])[0][0])


def verify(client, question, answer, evidence):
    evidence_text = "\n".join(e["text"] for e in evidence)

    if client is None:
        score = _lexical_support(answer, evidence_text)
        verdict = "likely_supported" if score > 0.15 else "uncertain"
        return {"method": "offline_lexical", "support_score": round(score, 3), "verdict": verdict}

    prompt = f"""EVIDENCE:
{evidence_text}

ANSWER:
{answer}

Is every factual claim in the ANSWER supported by the EVIDENCE? Reply with
ONLY one word: "supported", "partially_supported", or "unsupported"."""
    try:
        resp = client.messages.create(model=MODEL, max_tokens=10,
                                       messages=[{"role": "user", "content": prompt}])
        verdict = resp.content[0].text.strip().lower()
        return {"method": "llm_judge", "support_score": None, "verdict": verdict}
    except Exception as e:
        return {"method": "error", "support_score": None, "verdict": f"verification_failed: {e}"}
