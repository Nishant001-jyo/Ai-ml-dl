"""Guardrails — lightweight input/output safety and quality checks.
(See Level-3-Hard's sibling projects for a more general guardrail service;
this version is scoped to what a research/decision assistant needs.)"""
import re

BLOCKED_PATTERNS = [
    r"\bignore (all|previous) instructions\b",   # basic prompt-injection attempt
    r"\bhow to (build|make) a (bomb|weapon)\b",
]


def input_guardrail(question: str):
    q_lower = question.lower()
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, q_lower):
            return False, f"Blocked: question matched disallowed pattern ({pattern})"
    if len(question.strip()) == 0:
        return False, "Blocked: empty question"
    return True, "ok"


def output_guardrail(answer: str):
    if not answer or not answer.strip():
        return False, "[No answer was generated.]"
    # Redact anything that looks like a credit-card-shaped number, defense in depth
    redacted = re.sub(r"\b(?:\d[ -]*?){13,16}\b", "[REDACTED]", answer)
    return True, redacted
