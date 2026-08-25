"""Cost Tracker — estimates token usage and cost per request.

NOTE: The per-million-token rates below are illustrative placeholder
numbers for demonstrating the tracking *mechanism*, not current official
pricing. Always check https://docs.claude.com for real, up-to-date rates
before using this for actual billing/budgeting."""
ILLUSTRATIVE_RATES_PER_MILLION_TOKENS = {
    "claude-haiku-4-5-20251001": {"input": 1.0, "output": 5.0},
    "claude-sonnet-5":            {"input": 3.0, "output": 15.0},
    "claude-opus-4-8":            {"input": 15.0, "output": 75.0},
}


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)   # rough heuristic: ~4 chars/token


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    rates = ILLUSTRATIVE_RATES_PER_MILLION_TOKENS.get(model, {"input": 3.0, "output": 15.0})
    cost = (input_tokens / 1_000_000) * rates["input"] + (output_tokens / 1_000_000) * rates["output"]
    return round(cost, 6)
