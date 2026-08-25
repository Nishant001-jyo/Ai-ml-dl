"""Retriever — TF-IDF vector search over the local knowledge base.
(Swap for a real embeddings + vector DB backend in production; see
Level-3-Hard/03-Production-RAG-Platform for that upgrade.)"""
import json
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base.json")


class Retriever:
    def __init__(self, kb_path=KB_PATH):
        with open(kb_path) as f:
            self.docs = json.load(f)
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([d["text"] for d in self.docs])

    def retrieve(self, query, k=5):
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        top_idx = np.argsort(sims)[::-1][:k]
        return [dict(self.docs[i], score=float(sims[i])) for i in top_idx if sims[i] > 0]


def web_retrieve(query, max_results=4):
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        return [{"id": f"web{i}", "source": r.get("href", "web"), "text": r["body"], "score": None}
                for i, r in enumerate(results)]
    except Exception as e:
        return [{"id": "web_error", "source": "web_search",
                  "text": f"[web search unavailable here: {e}]", "score": None}]
