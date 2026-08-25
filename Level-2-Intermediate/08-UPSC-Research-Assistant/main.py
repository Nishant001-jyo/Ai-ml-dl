"""
UPSC Research Assistant — Level 2 (Intermediate)
Topic   : LLM Agents -> ReAct-style tool-using agent for exam research
KB      : knowledge_base/*.txt — original polity/economy/geography study notes

The agent has two tools:
  1. search_notes  - searches the local static study-notes knowledge base
  2. web_search     - searches the live web for current affairs (needs
                       internet access at runtime; gracefully reports if
                       unavailable, e.g. in a network-restricted sandbox)

Claude decides which tool(s) to call, we execute them, feed results back,
and Claude produces a final answer citing which tool supplied which fact —
this is the "Agentic RAG" / "ReAct" pattern from the roadmap.

Setup   : export ANTHROPIC_API_KEY=sk-ant-...
Run     : python main.py "What were the effects of the 1991 economic reforms?"
"""
import glob
import json
import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB_DIR = os.path.join(os.path.dirname(__file__), "knowledge_base")
MODEL = "claude-sonnet-5"
MAX_TURNS = 5


def _load_kb():
    chunks = []
    for path in glob.glob(os.path.join(KB_DIR, "*.txt")):
        with open(path) as f:
            text = f.read()
        for para in [p.strip() for p in text.split("\n\n") if p.strip()]:
            chunks.append({"source": os.path.basename(path), "text": para})
    return chunks


_KB_CHUNKS = _load_kb()
_VECTORIZER = TfidfVectorizer(stop_words="english")
_KB_MATRIX = _VECTORIZER.fit_transform([c["text"] for c in _KB_CHUNKS]) if _KB_CHUNKS else None


def search_notes(query: str, top_k: int = 3) -> str:
    if _KB_MATRIX is None:
        return "Knowledge base is empty."
    q_vec = _VECTORIZER.transform([query])
    sims = cosine_similarity(q_vec, _KB_MATRIX)[0]
    top_idx = np.argsort(sims)[::-1][:top_k]
    results = [f"({_KB_CHUNKS[i]['source']}) {_KB_CHUNKS[i]['text']}" for i in top_idx if sims[i] > 0]
    return "\n---\n".join(results) if results else "No relevant notes found."


def web_search(query: str, max_results: int = 4) -> str:
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if not results:
            return "No web results found."
        return "\n---\n".join(f"{r['title']}: {r['body']}" for r in results)
    except Exception as e:
        return (f"[Web search unavailable in this environment: {e}. "
                f"This works normally on a machine with internet access.]")


TOOLS = [
    {
        "name": "search_notes",
        "description": "Search the offline UPSC study-notes knowledge base (Indian polity, economy, geography). Use for static syllabus facts.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "web_search",
        "description": "Search the live web. Use for current affairs / recent events the static knowledge base wouldn't contain.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
]

TOOL_FUNCS = {"search_notes": search_notes, "web_search": web_search}

SYSTEM_PROMPT = (
    "You are a research assistant helping a student prepare for the UPSC Civil "
    "Services Examination. Use the search_notes tool for static syllabus topics "
    "(polity, economy, geography basics) and web_search for anything involving "
    "recent/current events. Always mention which tool(s) informed each part of "
    "your answer. Keep answers well-structured and exam-relevant."
)


def run_agent(question):
    import anthropic
    client = anthropic.Anthropic()

    messages = [{"role": "user", "content": question}]
    for turn in range(MAX_TURNS):
        response = client.messages.create(
            model=MODEL, max_tokens=1000, system=SYSTEM_PROMPT,
            tools=TOOLS, messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text")

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"  [agent turn {turn+1}] calling {block.name}({block.input.get('query', '')!r})")
            result = TOOL_FUNCS[block.name](**block.input)
            tool_results.append({
                "type": "tool_result", "tool_use_id": block.id, "content": result,
            })
        messages.append({"role": "user", "content": tool_results})

    return "[Max agent turns reached without a final answer.]"


def demo_mode(question):
    print("[No ANTHROPIC_API_KEY set -> demo mode: running the tools directly, no LLM reasoning]\n")
    print("search_notes result:")
    print(search_notes(question))
    print("\nweb_search result:")
    print(web_search(question))


def main():
    question = " ".join(sys.argv[1:]) or "What were the effects of the 1991 economic reforms in India?"
    print(f"Question: {question}\n")

    if os.environ.get("ANTHROPIC_API_KEY"):
        answer = run_agent(question)
        print(f"\nFinal answer:\n{answer}")
    else:
        demo_mode(question)


if __name__ == "__main__":
    main()
