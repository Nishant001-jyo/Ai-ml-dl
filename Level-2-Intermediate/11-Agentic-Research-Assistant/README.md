# 🔬 Agentic Research Assistant

**Level:** 🟡 Intermediate | **Topic:** LLM Agents → Planning + Memory | **Roadmap section:** 13. LLM Agents → Planning, Memory

## What it does
A general-purpose research agent that:
1. Breaks a question into sub-questions and `web_search`es each
2. Uses `save_finding` to build a running **scratchpad** (simple agent memory)
3. Uses `calculator` for any numeric reasoning
4. Writes a final structured report: Summary, Key Findings, Open Questions, Sources

This demonstrates **planning** (decomposing the task) and **memory**
(the scratchpad persists across tool calls within the run) on top of the
ReAct loop.

## Setup
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
```

## How to run
```bash
python main.py "How is agentic AI being used in customer support in 2026?"
```
Without a key, it runs each tool directly in demo mode so you can see they work.

## Concepts practiced
- Multi-step ReAct agent loop with a turn budget (`MAX_TURNS`)
- A safe, sandboxed calculator (AST-based, not `eval()`) — a small but
  important security practice for agent tools
- Agent memory via an explicit scratchpad tool
- Producing a structured final artifact, not just a chat reply

## Next steps to extend it
- Persist the scratchpad to disk between runs for long-running research
- See `Level-2-Intermediate/12-Multi-Agent-AI-Assistant` for splitting this
  single agent into a Researcher + Writer pair
- See `Level-3-Hard/02-Enterprise-Multi-Agent-AI-System` for a router +
  specialist-agents architecture
