"""
AI Research & Decision Intelligence Platform — Level 3 (Hard / Production-style)
Roadmap section 17, Project #1. Implements the full pipeline diagram:

  User Question -> Query Router -> Search/RAG/Web -> Retriever -> Reranker
  -> LLM -> Fact Verification -> LLM Evaluation -> Guardrails -> Final Answer

Every stage is a separate, independently-testable module in src/:
  router.py       - decides RAG vs web vs both
  retriever.py     - TF-IDF retrieval over local KB + optional live web search
  reranker.py      - reorders candidates by relevance (heuristic or LLM)
  llm_client.py    - generates the answer from retrieved evidence
  verification.py  - checks the answer is actually supported by evidence
  evaluation.py     - logs an automatic relevancy score per query
  guardrails.py     - input/output safety checks

Setup   : export ANTHROPIC_API_KEY=sk-ant-...   (optional — pipeline runs in
          offline/heuristic mode without it, just with lower answer quality)
Run     : python main.py "What's a good framework for reversible decisions?"
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from src import evaluation, guardrails, llm_client, reranker, router, verification
from src.retriever import Retriever, web_retrieve

LOG_PATH = os.path.join(os.path.dirname(__file__), "query_log.jsonl")


def log_query(record):
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def run_pipeline(question, retriever, client, verbose=True):
    def log(msg):
        if verbose:
            print(msg)

    # 1. Guardrail: input
    ok, reason = guardrails.input_guardrail(question)
    if not ok:
        log(f"[Guardrail] BLOCKED: {reason}")
        return {"answer": "This request was blocked by input guardrails.", "blocked": True}

    # 2. Query Router
    routes = router.route_query(question, client=client)
    log(f"[Router] routes selected: {routes}")

    # 3. Retrieval (RAG and/or web, per router decision)
    candidates = []
    if "rag" in routes:
        candidates += retriever.retrieve(question, k=6)
    if "web" in routes:
        candidates += web_retrieve(question)
    log(f"[Retriever] {len(candidates)} candidate passages gathered")

    # 4. Reranker
    top_evidence = reranker.rerank(question, candidates, client=client, top_k=4)
    log(f"[Reranker] kept top {len(top_evidence)} passages")
    for e in top_evidence:
        log(f"    - ({e['source']}) {e['text'][:80]}...")

    # 5. LLM answer generation
    answer = llm_client.generate_answer(client, question, top_evidence)
    log(f"[LLM] generated answer ({len(answer)} chars)")

    # 6. Fact Verification
    verification_result = verification.verify(client, question, answer, top_evidence)
    log(f"[Verification] {verification_result}")

    # 7. LLM Evaluation (logged, not blocking)
    relevancy = evaluation.answer_relevancy(question, answer)
    log(f"[Evaluation] answer_relevancy={relevancy}")

    # 8. Guardrail: output
    ok, final_answer = guardrails.output_guardrail(answer)
    log(f"[Guardrail] output check passed={ok}")

    result = {
        "question": question, "routes": routes, "answer": final_answer,
        "num_evidence": len(top_evidence), "verification": verification_result,
        "relevancy": relevancy, "blocked": False,
    }
    log_query({**result, "timestamp": time.time()})
    return result


def main():
    question = " ".join(sys.argv[1:]) or "What's a good framework for making easily-reversible decisions quickly?"
    print(f"QUESTION: {question}\n{'='*70}")

    client = llm_client.get_client()
    if client is None:
        print("[No ANTHROPIC_API_KEY set -> running in offline/heuristic mode throughout]\n")

    retriever = Retriever()
    result = run_pipeline(question, retriever, client)

    print(f"\n{'='*70}\nFINAL ANSWER:\n{result['answer']}")


if __name__ == "__main__":
    main()
