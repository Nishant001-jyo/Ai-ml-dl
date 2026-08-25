"""Semantic Cache — reuses a prior answer for a near-duplicate prompt
instead of calling the LLM again, using TF-IDF cosine similarity. A real
deployment would use embeddings + a vector DB with TTL eviction; the
lookup(prompt) -> cached_response_or_None interface stays the same."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SIMILARITY_THRESHOLD = 0.92


class SemanticCache:
    def __init__(self):
        self.prompts = []
        self.responses = []

    def lookup(self, prompt: str):
        if not self.prompts:
            return None
        vec = TfidfVectorizer(stop_words="english").fit(self.prompts + [prompt])
        matrix = vec.transform(self.prompts + [prompt])
        sims = cosine_similarity(matrix[-1], matrix[:-1])[0]
        best_idx = sims.argmax() if len(sims) else -1
        if best_idx >= 0 and sims[best_idx] >= SIMILARITY_THRESHOLD:
            return self.responses[best_idx]
        return None

    def store(self, prompt: str, response: str):
        self.prompts.append(prompt)
        self.responses.append(response)
