"""
RAG Evaluation Dashboard — Level 2 (Intermediate)
Topic: LLM Evaluation -> visual dashboard over RAGAS-style metrics

Run: streamlit run app.py
"""
import os

import pandas as pd
import streamlit as st

from rag_core import run_evaluation

st.set_page_config(page_title="RAG Evaluation Dashboard", layout="wide")
st.title("📊 RAG Evaluation Dashboard")
st.caption(
    "Context Precision / Recall, Faithfulness, and Answer Relevancy — "
    "a simplified RAGAS-style metric suite (roadmap section 14: LLM Evaluation)."
)

has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
if has_key:
    st.success("ANTHROPIC_API_KEY detected — using Claude as an LLM-as-judge for faithfulness/relevancy.")
else:
    st.warning(
        "No ANTHROPIC_API_KEY set — running with offline TF-IDF heuristic scoring instead of an LLM judge. "
        "Set the key and rerun for real LLM-as-judge evaluation."
    )

if st.button("Run evaluation", type="primary") or "results" not in st.session_state:
    with st.spinner("Retrieving contexts, generating answers, and scoring..."):
        st.session_state["results"] = run_evaluation()

rows = st.session_state["results"]
df = pd.DataFrame(rows)

metric_cols = ["context_precision", "context_recall", "faithfulness", "answer_relevancy"]

st.subheader("Average scores")
avg_cols = st.columns(len(metric_cols))
for col, metric in zip(avg_cols, metric_cols):
    col.metric(metric.replace("_", " ").title(), f"{df[metric].mean():.2f}")

st.bar_chart(df.set_index("question")[metric_cols])

st.subheader("Per-question detail")
st.dataframe(
    df[["question", "answer", "retrieved_sources"] + metric_cols],
    use_container_width=True,
)

with st.expander("What each metric means"):
    st.markdown("""
- **Context Precision** — of the chunks retrieved, what fraction were actually
  relevant to the question? Low precision = noisy retrieval.
- **Context Recall** — of the chunks that *should* have been retrieved, how
  many were? Low recall = missing relevant information entirely.
- **Faithfulness** — is the generated answer fully supported by the retrieved
  context, or did the model add unsupported claims (hallucination)?
- **Answer Relevancy** — does the answer actually address the question asked?
""")
