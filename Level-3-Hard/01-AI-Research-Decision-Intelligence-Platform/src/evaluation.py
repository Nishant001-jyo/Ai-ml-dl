"""Lightweight automatic evaluation logged for every query — the seed of an
LLM evaluation harness (roadmap section 14). Tracks answer relevancy so
pipeline quality can be monitored over time, not just spot-checked."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def answer_relevancy(question, answer):
    if not answer.strip():
        return 0.0
    vec = TfidfVectorizer(stop_words="english").fit([question, answer])
    m = vec.transform([question, answer])
    return round(float(cosine_similarity(m[0], m[1])[0][0]), 3)
