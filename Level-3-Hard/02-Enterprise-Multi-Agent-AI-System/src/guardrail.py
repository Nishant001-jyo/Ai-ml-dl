"""Guardrail — final safety pass before returning any agent's output."""
import re

BLOCKED_PATTERNS = [r"\bignore (all|previous) instructions\b", r"\bhow to (build|make) a (bomb|weapon)\b"]


def input_guardrail(request: str):
    r_lower = request.lower()
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, r_lower):
            return False, f"Blocked by input guardrail ({pattern})"
    return True, "ok"


def output_guardrail(output: str):
    if not output or not output.strip():
        return "[No output was generated.]"
    return output
