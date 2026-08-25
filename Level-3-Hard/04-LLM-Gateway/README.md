# 🚪 LLM Gateway

**Level:** 🔴 Hard / Production-style | **Roadmap section:** 17 → Level 3 Project #4

## What it does
A FastAPI gateway sitting in front of Claude that implements every feature
listed in the roadmap's "LLM Gateway" project:
```
Application -> Gateway -> {model routing + fallback chain} -> Guardrails
            -> Cost/Token Tracking -> Semantic Cache -> Observability -> Response
```

## Project structure
```
04-LLM-Gateway/
├── src/
│   ├── router.py           # tier-based model routing + fallback chain
│   ├── rate_limiter.py      # per-API-key sliding-window rate limiting
│   ├── cache.py               # TF-IDF semantic cache (near-duplicate prompt reuse)
│   ├── cost_tracker.py        # token estimation + illustrative cost calculation
│   ├── prompt_manager.py       # versioned system prompt templates
│   ├── guardrails.py            # input/output safety checks
│   └── observability.py          # structured JSONL request logging + /metrics summary
└── app.py                         # FastAPI gateway tying it all together
```

## How to run
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...     # optional — offline mode returns stubbed responses
uvicorn app:app --reload --port 8000
```
Then, at **http://localhost:8000/docs**, or via curl:
```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" -H "x-api-key: test123" \
  -d '{"prompt":"Summarize the benefits of retrieval-augmented generation.","tier":"balanced"}'

curl http://localhost:8000/metrics
```
Sending a *near-duplicate* prompt right after gets served from the semantic
cache (`"model_used":"cache"`, cost `0.0`) instead of calling the model again.

## Concepts practiced
- **Tiered model routing with a fallback chain** — if `claude-opus-4-8` fails,
  automatically retries with `claude-sonnet-5`, then the fast tier, before
  giving up
- **Rate limiting per API key** (sliding window, in-memory — swap for Redis
  in a real multi-process deployment)
- **Semantic caching** to avoid paying for near-duplicate requests
- **Prompt versioning** so system prompts can change without redeploying callers
- **Observability**: every request logged with latency, cost, cache hit,
  and fallback status, rolled up via `/metrics`

## ⚠️ Note on the cost figures
The per-token rates in `cost_tracker.py` are **illustrative placeholders**
for demonstrating the tracking mechanism — not current official Anthropic
pricing. Check https://docs.claude.com for real, up-to-date rates before
using this for actual budgeting.

## Next steps to extend it
- Swap the in-memory rate limiter/cache for Redis for multi-process deployments
- Add real multi-provider routing (OpenAI/Gemini) alongside Claude
- Add per-API-key budgets that hard-stop requests once a cost ceiling is hit
