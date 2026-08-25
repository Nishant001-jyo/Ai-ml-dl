# 🏢 Enterprise Multi-Agent AI System

**Level:** 🔴 Hard / Production-style | **Roadmap section:** 17 → Level 3 Project #2

## What it does
Implements the roadmap's router + specialist-agents architecture:
```
User -> Agent Router -> {Research Agent | Coding Agent | Data Agent} -> Verification -> Guardrail -> Final Answer
```
The router picks **one** specialist per request (extend to fan-out to
multiple agents for cross-domain questions — see "Next steps" below).

## Project structure
```
02-Enterprise-Multi-Agent-AI-System/
├── data/sales_data.csv          # synthetic company sales dataset (178 rows)
├── src/
│   ├── agent_router.py          # picks research/coding/data (heuristic + LLM)
│   ├── agents/
│   │   ├── research_agent.py    # web_search tool
│   │   ├── coding_agent.py      # writes code, self-verifies syntax (Reflection)
│   │   └── data_agent.py        # SAFE whitelisted queries over sales_data.csv
│   ├── verification.py           # per-agent-type output checks
│   └── guardrail.py              # input/output safety checks
└── main.py                       # orchestrator
```

## How to run
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...     # optional — offline mode exercises real tool logic
python main.py "What were total sales by region?"
python main.py "Write a function that checks if a number is prime"
python main.py "What is retrieval-augmented generation?"
```

## Concepts practiced
- **Agent routing** to specialists with non-overlapping responsibilities
- **Grounding numeric answers in real computation** — the Data Agent can
  only report numbers that came from an actual pandas aggregation, via a
  whitelisted tool schema (never arbitrary code execution)
- **Reflection** — the Coding Agent checks its own code's syntax before
  answering and fixes it if invalid
- Per-agent-type verification (syntax check vs "has numbers" vs "non-empty")

## Next steps to extend it
- Let the router dispatch to **multiple** agents for cross-domain requests
  (e.g. "chart the sales data" -> data agent + coding agent) and merge results
- Give the Data Agent a `plot` tool (matplotlib) to generate real charts
- Add per-agent rate limiting / cost tracking (see `Level-3-Hard/04-LLM-Gateway`)
