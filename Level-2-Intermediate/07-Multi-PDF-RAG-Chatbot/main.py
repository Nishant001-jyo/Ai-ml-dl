"""
Multi-PDF RAG Chatbot — Level 2 (Intermediate)
Topic   : RAG Fundamentals -> Multi-document retrieval + conversational memory
Docs    : sample_docs/*.txt (+ any .pdf you drop in) — original sample policy docs

Improvements over the Level-1 PDF Q&A Chatbot:
  - Retrieves across MULTIPLE documents and reports which file each answer
    chunk came from with numbered citations [1], [2], ...
  - Keeps conversation history so follow-up questions ("what about vendors?")
    work without repeating context.
  - Per-source top-1 boost: guarantees at least a chance for every document
    to contribute, not just whichever doc dominates the corpus.

Setup   : export ANTHROPIC_API_KEY=sk-ant-...
Run     : python main.py
"""
import glob
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

DOCS_DIR = os.path.join(os.path.dirname(__file__), "sample_docs")
CHUNK_SIZE = 180
CHUNK_OVERLAP = 40
TOP_K = 4
MODEL = "claude-sonnet-5"


def load_documents(folder):
    docs = []
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        if path.lower().endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                docs.append({"source": os.path.basename(path), "text": f.read()})
        elif path.lower().endswith(".pdf") and PdfReader is not None:
            reader = PdfReader(path)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            docs.append({"source": os.path.basename(path), "text": text})
    return docs


def chunk_documents(docs):
    chunks = []
    for doc in docs:
        words = doc["text"].split()
        start = 0
        section_idx = 0
        while start < len(words):
            end = start + CHUNK_SIZE
            chunk_words = words[start:end]
            chunks.append({
                "source": doc["source"],
                "section": section_idx,
                "text": " ".join(chunk_words),
            })
            start += CHUNK_SIZE - CHUNK_OVERLAP
            section_idx += 1
    return chunks


class MultiDocRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])

    def retrieve(self, query, k=TOP_K):
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        order = np.argsort(sims)[::-1]
        results, seen_sources = [], set()

        # First pass: best chunk from each distinct source (diversity)
        for i in order:
            if sims[i] <= 0:
                break
            src = self.chunks[i]["source"]
            if src not in seen_sources:
                results.append((self.chunks[i], float(sims[i])))
                seen_sources.add(src)
            if len(results) >= k:
                break

        # Second pass: fill remaining slots with next-best overall
        for i in order:
            if len(results) >= k or sims[i] <= 0:
                break
            if self.chunks[i] not in [r[0] for r in results]:
                results.append((self.chunks[i], float(sims[i])))
        return results[:k]


def build_prompt(question, retrieved, history):
    context_blocks = []
    for idx, (chunk, score) in enumerate(retrieved, 1):
        context_blocks.append(f"[{idx}] (source: {chunk['source']})\n{chunk['text']}")
    context = "\n\n".join(context_blocks)

    history_text = ""
    if history:
        history_text = "\n\nPrevious conversation:\n" + "\n".join(
            f"{turn['role']}: {turn['content']}" for turn in history[-4:]
        )

    return f"""Answer the question using ONLY the numbered context passages below.
Cite passages inline like [1] or [2]. If the answer isn't in the context, say so.
{history_text}

CONTEXT PASSAGES:
{context}

QUESTION: {question}"""


def ask_claude(client, prompt):
    resp = client.messages.create(
        model=MODEL, max_tokens=600,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text


def main():
    docs = load_documents(DOCS_DIR)
    if not docs:
        print(f"No documents found in {DOCS_DIR}")
        return
    print(f"Loaded {len(docs)} document(s): {[d['source'] for d in docs]}")

    chunks = chunk_documents(docs)
    print(f"Split into {len(chunks)} chunks across all documents")
    retriever = MultiDocRetriever(chunks)

    client = None
    if os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic
        client = anthropic.Anthropic()
    else:
        print("[No ANTHROPIC_API_KEY set -> demo mode, showing retrieval only]")

    history = []
    print("\nAsk about the engineering playbook or security policy (empty line to quit).")
    print("Try: 'How many approvals does a PR need?' then follow up with 'what about payment code?'")
    while True:
        try:
            q = input("\n> ").strip()
        except EOFError:
            break
        if not q:
            break

        retrieved = retriever.retrieve(q)
        print(f"Retrieved from: {[f'{c['source']}#{c['section']}' for c, _ in retrieved]}")

        if client:
            prompt = build_prompt(q, retrieved, history)
            try:
                reply = ask_claude(client, prompt)
                print(f"\nAnswer:\n{reply}")
                history.append({"role": "user", "content": q})
                history.append({"role": "assistant", "content": reply})
            except Exception as e:
                print(f"[LLM call failed: {e}]")
        else:
            for idx, (chunk, score) in enumerate(retrieved, 1):
                print(f"  [{idx}] ({chunk['source']}, score={score:.3f}) {chunk['text'][:150]}...")


if __name__ == "__main__":
    main()
