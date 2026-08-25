# 🤝 Multi-Agent AI Assistant

**Level:** 🟡 Intermediate | **Topic:** LLM Agents → Multi-Agent (Research + Writer) | **Roadmap section:** 13. LLM Agents → Multi-Agent

## What it does
Two specialist agents hand off work in a fixed pipeline:
1. **ResearcherAgent** — has the `web_search` tool, gathers raw bulleted findings on a topic
2. **WriterAgent** — no tools, takes those findings and writes a polished
   ~250-word article using *only* what the researcher found (no invented facts)

This is the simplest multi-agent pattern (a linear pipeline of specialists)
vs. one agent trying to research and write at once.

## Setup
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
```

## How to run
```bash
python main.py "the rise of small, efficient language models"
```

## Concepts practiced
- Splitting a task across agents with **narrow, single responsibilities**
- Passing structured output from one agent as input to the next
- Constraining the Writer to only use provided findings (reduces hallucination)

## Next steps to extend it
- Add a third **Editor/Critic agent** that reviews the Writer's draft against
  the findings and requests revisions (see roadmap section 13 → Reflection)
- See `Level-3-Hard/02-Enterprise-Multi-Agent-AI-System` for a router that
  picks *which* specialist agents to invoke, rather than a fixed pipeline
