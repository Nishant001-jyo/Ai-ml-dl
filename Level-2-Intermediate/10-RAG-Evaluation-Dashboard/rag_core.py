"""
RAG Evaluation Dashboard — core logic (no UI dependency, testable standalone)
Topic: LLM Evaluation -> Context Precision, Context Recall, Faithfulness, Answer Relevancy
       (a simplified, dependency-light version of the RAGAS metric suite)

Run standalone: python rag_core.py
"""
import json
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(__file__)
KB_PATH = os.path.join(BASE_DIR, "data", "knowledge_base.json")
EVAL_PATH = os.path.join(BASE_DIR, "data", "eval_questions.json")
MODEL = "claude-sonnet-5"
TOP_K = 3


def load_kb():
    with open(KB_PATH) as f:
        return json.load(f)


def load_eval_set():
    with open(EVAL_PATH) as f:
        return json.load(f)


class Retriever:
    def __init__(self, docs):
        self.docs = docs
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([d["text"] for d in docs])

    def retrieve(self, query, k=TOP_K):
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        top_idx = np.argsort(sims)[::-1][:k]
        return [self.docs[i] for i in top_idx if sims[i] > 0]


def _text_sim(a, b):
    """Cheap offline semantic-ish similarity, used when no LLM judge is available."""
    vec = TfidfVectorizer(stop_words="english").fit([a, b])
    m = vec.transform([a, b])
    return float(cosine_similarity(m[0], m[1])[0][0])


def context_precision(retrieved, relevant_sources):
    if not retrieved:
        return 0.0
    hits = sum(1 for d in retrieved if d["source"] in relevant_sources)
    return hits / len(retrieved)


def context_recall(retrieved, relevant_sources):
    if not relevant_sources:
        return 1.0
    retrieved_sources = {d["source"] for d in retrieved}
    hits = sum(1 for s in relevant_sources if s in retrieved_sources)
    return hits / len(relevant_sources)


def generate_answer(client, question, retrieved):
    context = "\n".join(f"- {d['text']}" for d in retrieved)
    prompt = f"Answer using ONLY this context:\n{context}\n\nQuestion: {question}\nAnswer concisely."
    if client is None:
        # Offline fallback: naive extractive "answer" = most relevant retrieved sentence
        return retrieved[0]["text"] if retrieved else "No context retrieved."
    resp = client.messages.create(model=MODEL, max_tokens=200,
                                   messages=[{"role": "user", "content": prompt}])
    return resp.content[0].text


def llm_judge_score(client, prompt, scale_hint="0.0 to 1.0"):
    judge_prompt = f"{prompt}\n\nRespond with ONLY a single number from {scale_hint}, nothing else."
    resp = client.messages.create(model=MODEL, max_tokens=10,
                                   messages=[{"role": "user", "content": judge_prompt}])
    try:
        return max(0.0, min(1.0, float(resp.content[0].text.strip())))
    except ValueError:
        return 0.5


def faithfulness(client, answer, retrieved):
    context = "\n".join(d["text"] for d in retrieved)
    if client is None:
        return _text_sim(answer, context)
    prompt = f"CONTEXT:\n{context}\n\nANSWER:\n{answer}\n\nScore how well the ANSWER is fully supported by the CONTEXT (1.0 = every claim is supported, 0.0 = unsupported/hallucinated)."
    return llm_judge_score(client, prompt)


def answer_relevancy(client, question, answer):
    if client is None:
        return _text_sim(question, answer)
    prompt = f"QUESTION:\n{question}\n\nANSWER:\n{answer}\n\nScore how directly the ANSWER addresses the QUESTION (1.0 = fully addresses it, 0.0 = irrelevant)."
    return llm_judge_score(client, prompt)


def run_evaluation(use_llm=True):
    docs = load_kb()
    eval_set = load_eval_set()
    retriever = Retriever(docs)

    client = None
    if use_llm and os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic
        client = anthropic.Anthropic()

    rows = []
    for item in eval_set:
        q, gt, relevant = item["question"], item["ground_truth"], item["relevant_sources"]
        retrieved = retriever.retrieve(q)
        answer = generate_answer(client, q, retrieved)

        rows.append({
            "question": q,
            "answer": answer,
            "retrieved_sources": [d["source"] for d in retrieved],
            "context_precision": round(context_precision(retrieved, relevant), 3),
            "context_recall": round(context_recall(retrieved, relevant), 3),
            "faithfulness": round(faithfulness(client, answer, retrieved), 3),
            "answer_relevancy": round(answer_relevancy(client, q, answer), 3),
            "judge_mode": "LLM-as-judge" if client else "offline TF-IDF heuristic",
        })
    return rows


if __name__ == "__main__":
    rows = run_evaluation()
    metric_keys = ["context_precision", "context_recall", "faithfulness", "answer_relevancy"]
    for r in rows:
        print(f"\nQ: {r['question']}")
        print(f"A: {r['answer'][:150]}")
        print(f"Retrieved: {r['retrieved_sources']}")
        for m in metric_keys:
            print(f"  {m:18s}: {r[m]}")

    print(f"\n=== Averages ({rows[0]['judge_mode']}) ===")
    for m in metric_keys:
        avg = sum(r[m] for r in rows) / len(rows)
        print(f"  {m:18s}: {avg:.3f}")
