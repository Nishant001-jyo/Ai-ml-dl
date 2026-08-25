"""
LLM Gateway — Level 3 (Hard / Production-style)
Roadmap section 17, Project #4. Implements:

Application -> Gateway -> {model router + fallback chain} -> Evaluation
            -> Guardrails -> Logging -> Response

Features: model routing, fallback models, rate limiting, token/cost
tracking, semantic caching, prompt versioning, guardrails, observability.

Setup   : export ANTHROPIC_API_KEY=sk-ant-...   (optional — offline mode
          returns stubbed responses so you can exercise the gateway logic)
Run     : uvicorn app:app --reload --port 8000
Docs    : http://localhost:8000/docs
"""
import os
import time

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from src import cache, cost_tracker, guardrails, observability, prompt_manager, rate_limiter, router

app = FastAPI(title="LLM Gateway", version="1.0")
_cache = cache.SemanticCache()


class ChatRequest(BaseModel):
    prompt: str = Field(examples=["Summarize the benefits of retrieval-augmented generation."])
    tier: str = Field(default=None, examples=["balanced"],
                       description="fast | balanced | powerful. Omit to auto-select by prompt length.")
    prompt_template: str = Field(default="default_assistant")


class ChatResponse(BaseModel):
    response: str
    model_used: str
    fallback_used: bool
    cache_hit: bool
    latency_ms: float
    estimated_cost: float
    input_tokens: int
    output_tokens: int


def _call_model(client, model: str, system: str, prompt: str) -> str:
    if client is None:
        return f"[offline mode, model={model}] This is a stubbed response to: {prompt[:80]}"
    resp = client.messages.create(model=model, max_tokens=500, system=system,
                                   messages=[{"role": "user", "content": prompt}])
    return resp.content[0].text


def get_client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    import anthropic
    return anthropic.Anthropic()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return observability.summarize()


@app.post("/v1/chat/completions", response_model=ChatResponse)
def chat_completions(req: ChatRequest, x_api_key: str = Header(default="anonymous")):
    start = time.time()

    # 1. Guardrail (input) — checked before spending any rate-limit budget or cache lookup
    ok, reason = guardrails.input_guardrail(req.prompt)
    if not ok:
        raise HTTPException(status_code=400, detail=reason)

    # 2. Rate limiting (per API key)
    allowed, retry_after = rate_limiter.allow(x_api_key)
    if not allowed:
        raise HTTPException(status_code=429, detail=f"Rate limit exceeded. Retry after {retry_after}s")

    # 3. Semantic cache lookup
    cached = _cache.lookup(req.prompt)
    if cached is not None:
        latency_ms = round((time.time() - start) * 1000, 1)
        observability.log_request({
            "api_key": x_api_key, "model_used": None, "fallback_used": False,
            "cache_hit": True, "latency_ms": latency_ms, "estimated_cost": 0.0,
        })
        return ChatResponse(response=cached, model_used="cache", fallback_used=False,
                             cache_hit=True, latency_ms=latency_ms, estimated_cost=0.0,
                             input_tokens=0, output_tokens=0)

    # 4. Model routing + fallback chain
    chain = router.get_fallback_chain(req.tier, req.prompt)
    system_prompt = prompt_manager.get_prompt(req.prompt_template)
    client = get_client()

    fallback_used = False
    last_error = None
    response_text, model_used = None, None
    for i, model in enumerate(chain):
        try:
            response_text = _call_model(client, model, system_prompt, req.prompt)
            model_used = model
            fallback_used = i > 0
            break
        except Exception as e:
            last_error = e
            continue
    if response_text is None:
        raise HTTPException(status_code=502, detail=f"All models in fallback chain failed: {last_error}")

    # 5. Guardrail (output)
    response_text = guardrails.output_guardrail(response_text)

    # 6. Cost/token tracking
    input_tokens = cost_tracker.estimate_tokens(req.prompt)
    output_tokens = cost_tracker.estimate_tokens(response_text)
    estimated_cost = cost_tracker.estimate_cost(model_used, input_tokens, output_tokens)

    # 7. Cache store for future near-duplicate prompts
    _cache.store(req.prompt, response_text)

    # 8. Observability logging
    latency_ms = round((time.time() - start) * 1000, 1)
    observability.log_request({
        "api_key": x_api_key, "model_used": model_used, "fallback_used": fallback_used,
        "cache_hit": False, "latency_ms": latency_ms, "estimated_cost": estimated_cost,
        "input_tokens": input_tokens, "output_tokens": output_tokens,
    })

    return ChatResponse(
        response=response_text, model_used=model_used, fallback_used=fallback_used,
        cache_hit=False, latency_ms=latency_ms, estimated_cost=estimated_cost,
        input_tokens=input_tokens, output_tokens=output_tokens,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
