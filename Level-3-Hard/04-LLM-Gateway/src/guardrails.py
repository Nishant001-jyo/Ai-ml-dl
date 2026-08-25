"""Guardrails — input/output safety checks at the gateway edge, before any
model is even called (saves cost on requests that would be blocked anyway)."""
import re

BLOCKED_PATTERNS = [r"\bignore (all|previous) instructions\b", r"\bhow to (build|make) a (bomb|weapon)\b"]


def input_guardrail(prompt: str):
    p_lower = prompt.lower()
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, p_lower):
            return False, f"blocked_by_input_guardrail: {pattern}"
    if len(prompt) > 50_000:
        return False, "blocked_by_input_guardrail: prompt too long"
    return True, "ok"


def output_guardrail(response: str):
    if not response or not response.strip():
        return "[No response generated.]"
    return response
