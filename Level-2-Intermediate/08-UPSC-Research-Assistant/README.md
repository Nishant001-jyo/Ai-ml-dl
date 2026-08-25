# 🎓 UPSC Research Assistant

**Level:** 🟡 Intermediate | **Topic:** LLM Agents → ReAct / Tool Calling | **Roadmap section:** 13. LLM Agents → ReAct

## What it does
A research-assistant agent for UPSC Civil Services exam prep. Claude decides,
turn by turn, whether to call:
- **`search_notes`** — an offline knowledge base of original polity/economy/
  geography study notes, or
- **`web_search`** — live web search (via `ddgs`) for current affairs

...then synthesizes a final, cited answer. This is the **ReAct** pattern:
Reason → Act (call a tool) → Observe (tool result) → repeat until done.

## Setup
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
```

## How to run
```bash
python main.py "What were the effects of the 1991 economic reforms?"
python main.py "What is India's stance on a recent international summit?"  # triggers web_search
```
Without an API key, it runs in demo mode calling both tools directly so you
can inspect their raw output.

> Note: `web_search` needs outbound internet access at runtime. In
> network-restricted environments it reports that gracefully instead of
> crashing — it works normally on a regular machine.

## Concepts practiced
- Claude's native tool-use / function-calling API
- ReAct-style multi-turn agent loop (`run_agent`)
- Combining a static knowledge base with live web search in one agent
- Graceful degradation when a tool is unavailable

## Next steps to extend it
- Add a `save_note` tool so the agent can build up its own study notes over time
- See `Level-2-Intermediate/11-Agentic-Research-Assistant` for a more general-purpose version
- See `Level-2-Intermediate/12-Multi-Agent-AI-Assistant` for splitting research vs writing into separate agents
