"""Query Router — decides whether a question needs the local knowledge base
(RAG), the live web, or both. Uses simple keyword heuristics by default and
an LLM classification pass when an API key is available (more robust)."""
import re

TEMPORAL_KEYWORDS = [
    "today", "this week", "this year", "latest", "current", "currently",
    "recent", "recently", "now", "2025", "2026", "breaking", "just announced",
]

MODEL = "claude-haiku-4-5-20251001"   # cheap/fast model, good for routing


def heuristic_route(question: str) -> list:
    q_lower = question.lower()
    needs_web = any(kw in q_lower for kw in TEMPORAL_KEYWORDS)
    routes = ["rag"]
    if needs_web:
        routes.append("web")
    return routes


def llm_route(client, question: str) -> list:
    prompt = f"""Classify what information sources this question needs.
Question: "{question}"
Reply with ONLY a comma-separated subset of: rag, web
- "rag" = general/timeless knowledge (decision-making frameworks, risk concepts, etc.)
- "web" = needs current/recent/real-time information
Reply with just the labels, e.g. "rag" or "rag,web" or "web"."""
    resp = client.messages.create(model=MODEL, max_tokens=20,
                                   messages=[{"role": "user", "content": prompt}])
    text = resp.content[0].text.strip().lower()
    routes = [r.strip() for r in text.split(",") if r.strip() in ("rag", "web")]
    return routes or ["rag"]


def route_query(question: str, client=None) -> list:
    if client is not None:
        try:
            return llm_route(client, question)
        except Exception:
            pass   # fall back to heuristic on any API issue
    return heuristic_route(question)
