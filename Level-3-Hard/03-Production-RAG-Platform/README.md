# 📚 Production RAG Platform

**Level:** 🔴 Hard / Production-style | **Roadmap section:** 17 → Level 3 Project #3

## What it does
Implements every stage listed under the roadmap's "Production RAG Platform"
project as an independent, swappable module:

`ingestion → chunking → embeddings/vector store → hybrid retrieval (BM25 +
vector) → metadata filtering → query rewriting → reranking → citation
generation → hallucination detection → RAG evaluation → monitoring`

## Project structure
```
03-Production-RAG-Platform/
├── sample_docs/            # 9 docs across categories: general, hr, engineering, finance
├── src/
│   ├── ingestion.py         # loads .txt/.pdf, parses CATEGORY/TITLE metadata headers
│   ├── chunking.py           # overlapping word-window chunking with metadata
│   ├── vector_store.py        # TF-IDF+SVD (LSA) embeddings — Pinecone/Chroma-shaped interface
│   ├── keyword_search.py       # BM25 exact-term search
│   ├── hybrid_retrieval.py     # merges BM25 + vector via Reciprocal Rank Fusion
│   ├── metadata_filter.py      # narrow search to a category before retrieving
│   ├── query_rewriting.py       # LLM query expansion (heuristic: identity)
│   ├── reranker.py              # heuristic or LLM-based relevance rescoring
│   ├── citation.py               # numbered source citations
│   ├── hallucination.py          # flags answer claims unsupported by evidence
│   ├── evaluation.py             # answer relevancy + context precision
│   ├── llm_client.py              # answer generation (+ offline fallback)
│   └── monitoring.py              # per-query latency/stats logged to query_log.jsonl
└── main.py                        # orchestrates all 8 pipeline stages, stage-by-stage logging
```

## How to run
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...     # optional — offline mode works throughout
python main.py "What's the rate limit on the Pro tier?"
python main.py "How much leave do employees get?" --category hr
```
The `--category` flag demonstrates metadata filtering: try the leave-policy
question with and without `--category hr` and compare `context_precision`
in the evaluation log.

## Concepts practiced
- **Hybrid search**: BM25 catches exact terms (API endpoints, error codes)
  that semantic/vector search can miss; Reciprocal Rank Fusion merges the
  two ranked lists without needing to normalize incomparable raw scores
- **Metadata filtering** as a pre-retrieval narrowing step, not a post-filter
- **Hallucination detection** as a distinct post-generation check from
  faithfulness/relevancy evaluation
- **Monitoring** — every query's latency and quality metrics logged for
  later analysis, not just eyeballed

## Next steps to extend it
- Swap `vector_store.py`'s LSA embeddings for a real embeddings API + Pinecone/Chroma
- Add `src/ingestion.py` support for web pages (`load_web(url)`)
- Feed `query_log.jsonl` into a dashboard like `Level-2-Intermediate/10-RAG-Evaluation-Dashboard`
