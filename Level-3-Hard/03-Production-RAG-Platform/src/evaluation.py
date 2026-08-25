"""Lightweight RAGAS-style evaluation: context precision (fraction of
retrieved chunks whose category matches the query's filter, when one is
given) and answer relevancy (does the answer address the question)."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def answer_relevancy(query, answer):
    if not answer.strip():
        return 0.0
    vec = TfidfVectorizer(stop_words="english").fit([query, answer])
    m = vec.transform([query, answer])
    return round(float(cosine_similarity(m[0], m[1])[0][0]), 3)


def context_precision(evidence, expected_category=None):
    if not evidence:
        return 0.0
    if not expected_category:
        return None   # no ground truth to check precision against
    hits = sum(1 for c, _ in evidence if c["category"] == expected_category)
    return round(hits / len(evidence), 3)
