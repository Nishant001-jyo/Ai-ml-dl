# 📚 Multi-PDF RAG Chatbot

**Level:** 🟡 Intermediate | **Topic:** RAG Fundamentals → Multi-document retrieval, conversational memory | **Roadmap section:** 11. RAG Fundamentals

## What it does
The multi-document, conversational upgrade of the Level-1 PDF Q&A Chatbot:
- Retrieves across **multiple documents** and guarantees source diversity
  (won't let one big doc drown out a smaller one)
- Numbered inline citations `[1]`, `[2]` traceable to a specific file/chunk
- Keeps **conversation history** so follow-ups like "what about vendors?"
  work without repeating context

## Setup
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
```

## How to run
```bash
python main.py
```
Try: `How many approvals does a PR need?` then follow up with
`what about payment code?` — the second question relies on conversation
history to know "payment code" relates to PR approvals.

Drop your own `.pdf`/`.txt` files into `sample_docs/` to query your own docs.

## Concepts practiced
- Multi-document chunking with per-chunk source + section metadata
- Diversity-aware retrieval (round-robin across sources)
- Conversational RAG (passing recent turns into the prompt)
- Inline numbered citations

## Next steps to extend it
- Add metadata filtering (e.g. "only search security_policy.txt")
- See `Level-2-Intermediate/10-RAG-Evaluation-Dashboard` to measure this
  chatbot's retrieval quality
- See `Level-3-Hard/03-Production-RAG-Platform` for hybrid search + reranking
