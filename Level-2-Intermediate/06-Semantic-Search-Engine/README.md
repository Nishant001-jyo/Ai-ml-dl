# 🔎 Semantic Search Engine

**Level:** 🟡 Intermediate | **Topic:** Embeddings → Semantic Search | **Roadmap section:** 10. LLM/GenAI Fundamentals → Embeddings

## What it does
Searches a 50-fact knowledge base by **meaning**, not just keyword overlap,
using TF-IDF → **Latent Semantic Analysis (Truncated SVD)** to build dense
embeddings, then ranks by cosine similarity. LSA is a genuinely classic
semantic-search technique (pre-dates neural embeddings) and runs fully
offline with no model download.

## Concepts practiced
- Dense vs sparse text representations
- Dimensionality reduction for semantic embeddings (LSA/LSI)
- Cosine similarity ranking
- Why exact keyword search misses relevant results that use different words

## How to run
```bash
pip install -r requirements.txt
python main.py
```

## Sample output
```
Query: 'keeping healthy and fighting disease'
  1. (score=0.989) Vaccines work by training the immune system to recognize a pathogen...
  2. (score=0.380) Antibiotics work by disrupting bacterial cell processes...
```
Notice the query shares almost no exact words with the top result — that's
the point of *semantic* search.

## Production upgrade path
Swap `TfidfVectorizer + TruncatedSVD` for a real embedding model (e.g. an
embeddings API, or `sentence-transformers` if you have internet access to
download a model) — `SemanticSearchEngine.search()`'s interface stays
identical either way. See `Level-3-Hard/03-Production-RAG-Platform` for the
fuller production retrieval stack (hybrid search, reranking, filtering).

## Next steps to extend it
- Add hybrid search: combine this with plain TF-IDF/BM25 keyword scores
- Add your own corpus — just replace `data/corpus.json`
