"""Vector Store — an in-memory dense-embedding index (TF-IDF -> Truncated
SVD, i.e. Latent Semantic Analysis) with a Pinecone/Chroma-shaped interface
(add / search), so swapping in a real vector DB later means changing only
this file, not the pipeline around it."""
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

N_COMPONENTS = 60


class VectorStore:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english")
        tfidf = self.vectorizer.fit_transform([c["text"] for c in chunks])
        n_comp = min(N_COMPONENTS, tfidf.shape[1] - 1, tfidf.shape[0] - 1)
        self.svd = TruncatedSVD(n_components=max(n_comp, 2), random_state=42)
        self.embeddings = self.svd.fit_transform(tfidf)

    def search(self, query, k=10):
        q_tfidf = self.vectorizer.transform([query])
        q_vec = self.svd.transform(q_tfidf)
        sims = cosine_similarity(q_vec, self.embeddings)[0]
        top_idx = np.argsort(sims)[::-1][:k]
        return [(self.chunks[i], float(sims[i])) for i in top_idx if sims[i] > 0]
