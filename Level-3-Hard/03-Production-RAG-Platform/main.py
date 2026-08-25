"""
Production RAG Platform — Level 3 (Hard / Production-style)
Roadmap section 17, Project #3. Implements every stage listed under
"Production RAG Platform": ingestion, chunking, embeddings, vector DB
(swappable), hybrid retrieval, reranking, query rewriting, metadata
filtering, citation generation, RAG evaluation, hallucination detection,
and monitoring.

Setup   : export ANTHROPIC_API_KEY=sk-ant-...   (optional — offline mode works)
Run     : python main.py "What's the rate limit on the Pro tier?"
          python main.py "How much leave do employees get?" --category hr
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from src import (chunking, citation, evaluation, hallucination, ingestion,
                  llm_client, metadata_filter, monitoring, query_rewriting, reranker)
from src.hybrid_retrieval import hybrid_search
from src.keyword_search import KeywordIndex
from src.vector_store import VectorStore

DOCS_DIR = os.path.join(os.path.dirname(__file__), "sample_docs")


def build_index():
    docs = ingestion.load_documents(DOCS_DIR)
    chunks = chunking.chunk_documents(docs)
    vector_store = VectorStore(chunks)
    keyword_index = KeywordIndex(chunks)
    return docs, chunks, vector_store, keyword_index


def run_query(query, chunks, vector_store, keyword_index, client, category=None, verbose=True):
    def log(msg):
        if verbose:
            print(msg)

    with monitoring.Timer() as t:
        # 1. Metadata filtering (optional, narrows the search space up front)
        search_chunks = metadata_filter.filter_chunks(chunks, category=category)
        log(f"[Metadata Filter] category={category!r} -> {len(search_chunks)}/{len(chunks)} chunks in scope")

        # 2. Query rewriting
        rewritten = query_rewriting.rewrite_query(query, client=client)
        if rewritten != query:
            log(f"[Query Rewrite] '{query}' -> '{rewritten}'")

        # 3. Hybrid retrieval (BM25 + vector via reciprocal rank fusion)
        local_vs = VectorStore(search_chunks) if category else vector_store
        local_kw = KeywordIndex(search_chunks) if category else keyword_index
        candidates = hybrid_search(rewritten, local_vs, local_kw, top_k=10)
        log(f"[Hybrid Retrieval] {len(candidates)} candidates (BM25 + vector, RRF-merged)")

        # 4. Reranking
        evidence = reranker.rerank(rewritten, candidates, client=client, top_k=4)
        log(f"[Reranker] kept top {len(evidence)}")
        log(citation.format_sources_list(evidence))

        # 5. Generation with citations
        answer = llm_client.generate_answer(client, query, evidence)

        # 6. Hallucination detection
        halluc = hallucination.check(answer, evidence, client=client)
        log(f"[Hallucination Check] {halluc}")

        # 7. Evaluation
        relevancy = evaluation.answer_relevancy(query, answer)
        precision = evaluation.context_precision(evidence, expected_category=category)
        log(f"[Evaluation] answer_relevancy={relevancy}  context_precision={precision}")

    # 8. Monitoring
    monitoring.log_query({
        "query": query, "category_filter": category, "latency_ms": t.elapsed_ms,
        "num_evidence": len(evidence), "hallucination_flag": halluc["flag"],
        "answer_relevancy": relevancy,
    })
    log(f"[Monitoring] logged query, latency={t.elapsed_ms}ms")

    return answer, evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="*", default=["What's the rate limit on the Pro tier?"])
    parser.add_argument("--category", default=None,
                         choices=[None, "general", "hr", "engineering", "finance"])
    args = parser.parse_args()
    query = " ".join(args.query)

    print(f"QUERY: {query}" + (f"  (category filter: {args.category})" if args.category else ""))
    print("=" * 70)

    client = llm_client.get_client()
    if client is None:
        print("[No ANTHROPIC_API_KEY set -> offline/heuristic mode throughout]\n")

    docs, chunks, vector_store, keyword_index = build_index()
    print(f"Indexed {len(docs)} documents -> {len(chunks)} chunks "
          f"(categories: {sorted(set(c['category'] for c in chunks))})\n")

    answer, evidence = run_query(query, chunks, vector_store, keyword_index, client, category=args.category)

    print(f"\n{'='*70}\nFINAL ANSWER:\n{answer}")
    print(f"\nMonitoring summary so far: {monitoring.summarize_logs()}")


if __name__ == "__main__":
    main()
