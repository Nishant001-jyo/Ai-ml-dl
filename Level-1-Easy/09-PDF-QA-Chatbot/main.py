"""
PDF Q&A Chatbot — Level 1 (Easy)
Topic   : RAG Fundamentals -> Document Loading + Retrieval + LLM Answering
Docs    : sample_docs/*.txt (+ any .pdf you drop in) — original sample company docs

Pipeline: load docs -> chunk -> TF-IDF retriever -> retrieve top-k chunks for a
          question -> ask Claude to answer ONLY from those chunks (with source)

Setup   : export ANTHROPIC_API_KEY=sk-ant-...
Run     : python main.py                  (interactive Q&A loop)
          python main.py "your question"  (single question)
"""
import glob
import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

DOCS_DIR = os.path.join(os.path.dirname(__file__), "sample_docs")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
TOP_K = 3
MODEL = "claude-sonnet-5"   # swap to claude-haiku-4-5-20251001 for a cheaper/faster demo


def load_documents(folder):
    docs = []
    for path in glob.glob(os.path.join(folder, "*")):
        if path.lower().endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                docs.append({"source": os.path.basename(path), "text": f.read()})
        elif path.lower().endswith(".pdf") and PdfReader is not None:
            reader = PdfReader(path)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            docs.append({"source": os.path.basename(path), "text": text})
    return docs


def chunk_text(text, source, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append({"source": source, "text": " ".join(chunk_words)})
        start += chunk_size - overlap
    return chunks


class TfidfRetriever:
    """Lightweight, dependency-free vector retriever. Swap this class for
    chromadb / Pinecone + real embeddings in production (see the RAG projects
    in Level-2 and Level-3 for that upgrade path)."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])

    def retrieve(self, query, k=TOP_K):
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        top_idx = np.argsort(sims)[::-1][:k]
        return [(self.chunks[i], float(sims[i])) for i in top_idx if sims[i] > 0]


def build_prompt(question, retrieved):
    context = "\n\n".join(
        f"[Source: {chunk['source']}]\n{chunk['text']}" for chunk, _ in retrieved
    )
    return f"""Answer the question using ONLY the context below. If the answer
isn't in the context, say you don't know. Cite the source file in your answer.

CONTEXT:
{context}

QUESTION: {question}"""


def ask_claude(prompt):
    import anthropic
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    resp = client.messages.create(
        model=MODEL,
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text


def answer(question, retriever):
    retrieved = retriever.retrieve(question)
    if not retrieved:
        print("No relevant passages found in the documents.")
        return
    print(f"\nRetrieved {len(retrieved)} chunk(s):")
    for chunk, score in retrieved:
        print(f"  - {chunk['source']}  (similarity={score:.3f})")

    if os.environ.get("ANTHROPIC_API_KEY"):
        prompt = build_prompt(question, retrieved)
        try:
            reply = ask_claude(prompt)
            print(f"\nAnswer:\n{reply}")
        except Exception as e:
            print(f"[LLM call failed: {e}]")
    else:
        print("\n[No ANTHROPIC_API_KEY set — showing retrieved context only.]")
        print("Set your key with: export ANTHROPIC_API_KEY=sk-ant-...")
        print("\nTop matching passage:\n" + retrieved[0][0]["text"][:400] + "...")


def main():
    docs = load_documents(DOCS_DIR)
    if not docs:
        print(f"No documents found in {DOCS_DIR}")
        return
    print(f"Loaded {len(docs)} document(s): {[d['source'] for d in docs]}")

    all_chunks = []
    for d in docs:
        all_chunks.extend(chunk_text(d["text"], d["source"]))
    print(f"Split into {len(all_chunks)} chunks (chunk_size={CHUNK_SIZE} words)")

    retriever = TfidfRetriever(all_chunks)

    if len(sys.argv) > 1:
        answer(" ".join(sys.argv[1:]), retriever)
        return

    print("\nAsk a question about the sample docs (empty line to quit).")
    print("Try: 'How much leave do employees get?' or 'What is the battery life?'")
    while True:
        try:
            q = input("\n> ").strip()
        except EOFError:
            break
        if not q:
            break
        answer(q, retriever)


if __name__ == "__main__":
    main()
