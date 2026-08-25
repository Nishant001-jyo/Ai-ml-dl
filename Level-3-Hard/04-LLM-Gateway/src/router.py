"""Model Router — picks a model tier for each request, with a fallback
chain so the gateway degrades gracefully instead of failing outright.

NOTE: model strings below are illustrative of the *pattern* (route by
tier, fall back on failure) — always check current model names/pricing at
https://docs.claude.com before using this in production."""

TIER_CHAINS = {
    "fast":     ["claude-haiku-4-5-20251001"],
    "balanced": ["claude-sonnet-5", "claude-haiku-4-5-20251001"],
    "powerful": ["claude-opus-4-8", "claude-sonnet-5", "claude-haiku-4-5-20251001"],
}


def heuristic_tier(prompt: str) -> str:
    """If the caller doesn't specify a tier, guess a reasonable default
    from prompt length/complexity — short prompts -> fast, long/complex -> powerful."""
    length = len(prompt)
    if length < 100:
        return "fast"
    if length < 600:
        return "balanced"
    return "powerful"


def get_fallback_chain(tier: str, prompt: str = "") -> list:
    tier = tier if tier in TIER_CHAINS else heuristic_tier(prompt)
    return TIER_CHAINS[tier]
