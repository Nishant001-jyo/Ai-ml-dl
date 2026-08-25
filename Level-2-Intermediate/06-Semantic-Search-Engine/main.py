"""
Semantic Search Engine — Level 2 (Intermediate)
Topic   : Embeddings -> Semantic / Document Search
Corpus  : data/corpus.json — 50 original short "did you know" facts

Approach: TF-IDF -> Truncated SVD (Latent Semantic Analysis) to get dense
          "semantic" embeddings that capture topic similarity beyond exact
          keyword overlap, then cosine similarity for ranking.
          (In production, swap LSA for real embeddings — e.g. Voyage AI's
          embedding API or sentence-transformers — the retrieval/ranking
          logic below stays identical either way.)
Run     : python main.py
"""
import json
import os

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "corpus.json")
N_COMPONENTS = 40


class SemanticSearchEngine:
    def __init__(self, documents):
        self.documents = documents
        self.vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = self.vectorizer.fit_transform(documents)

        n_components = min(N_COMPONENTS, tfidf_matrix.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.doc_embeddings = self.svd.fit_transform(tfidf_matrix)
        explained = self.svd.explained_variance_ratio_.sum()
        print(f"Built {n_components}-dim semantic embeddings "
              f"(explain {explained:.1%} of term variance)")

    def embed_query(self, query):
        tfidf_vec = self.vectorizer.transform([query])
        return self.svd.transform(tfidf_vec)

    def search(self, query, top_k=3):
        query_vec = self.embed_query(query)
        sims = cosine_similarity(query_vec, self.doc_embeddings)[0]
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [(self.documents[i], float(sims[i])) for i in top_idx]


def main():
    with open(DATA_PATH) as f:
        documents = json.load(f)
    print(f"Indexed {len(documents)} documents\n")

    engine = SemanticSearchEngine(documents)

    demo_queries = [
        "planets and outer space",
        "how do computers learn from data",
        "animals in the ocean",
        "ancient history and old civilizations",
        "keeping healthy and fighting disease",
    ]

    for query in demo_queries:
        print(f"\nQuery: '{query}'")
        for rank, (doc, score) in enumerate(engine.search(query, top_k=3), 1):
            print(f"  {rank}. (score={score:.3f}) {doc}")

    print("\n--- Interactive mode: type a query (empty line to quit) ---")
    while True:
        try:
            q = input("\nSearch> ").strip()
        except EOFError:
            break
        if not q:
            break
        for rank, (doc, score) in enumerate(engine.search(q, top_k=3), 1):
            print(f"  {rank}. (score={score:.3f}) {doc}")


if __name__ == "__main__":
    main()
