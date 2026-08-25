# 📊 RAG Evaluation Dashboard

**Level:** 🟡 Intermediate | **Topic:** LLM Evaluation → RAGAS-style metrics | **Roadmap section:** 14. LLM Evaluation

## What it does
Runs a small RAG pipeline (retrieve → generate) over 5 evaluation questions
against a sample HR-policy knowledge base, then scores each answer on four
metrics — a simplified version of the **RAGAS** metric suite:
- **Context Precision** — were the retrieved chunks actually relevant?
- **Context Recall** — was everything relevant actually retrieved?
- **Faithfulness** — is the answer supported by the retrieved context (not hallucinated)?
- **Answer Relevancy** — does the answer address the question?

With an API key, Faithfulness/Relevancy use Claude as an **LLM-as-judge**.
Without one, it falls back to offline TF-IDF similarity heuristics — the
dashboard runs either way.

## Project structure
```
10-RAG-Evaluation-Dashboard/
├── data/knowledge_base.json    # sample docs to retrieve from
├── data/eval_questions.json    # questions + ground truth + expected sources
├── rag_core.py                  # retrieval + generation + metrics (no UI, testable standalone)
├── app.py                       # Streamlit dashboard over rag_core
└── requirements.txt
```

## How to run
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...   # optional but recommended
python rag_core.py                     # quick CLI check of the metrics
streamlit run app.py                   # full visual dashboard
```

## Concepts practiced
- Building an evaluation *set* (question + ground truth + expected sources),
  not just eyeballing outputs
- LLM-as-judge scoring
- Separating evaluation logic from the UI so it's independently testable
- Reading precision vs recall together (a system can retrieve everything —
  perfect recall — while still being noisy — low precision)

## Next steps to extend it
- Swap the TF-IDF retriever for the one in `Level-3-Hard/03-Production-RAG-Platform`
  and compare metric scores before/after adding reranking
- Add a "regression tracking" view that stores scores over time as you tune the pipeline
