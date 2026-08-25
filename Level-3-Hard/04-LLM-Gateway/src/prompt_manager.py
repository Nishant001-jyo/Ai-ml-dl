"""Prompt Manager — versioned prompt templates, so system prompts can be
iterated on and rolled back without redeploying calling code."""

_PROMPTS = {
    "default_assistant": {
        1: "You are a helpful assistant. Be concise.",
        2: "You are a helpful, concise assistant. Prefer bullet points for lists of 3+ items.",
    },
    "customer_support": {
        1: "You are a customer support agent. Be empathetic, clear, and solution-focused.",
    },
}

_ACTIVE_VERSION = {"default_assistant": 2, "customer_support": 1}


def get_prompt(name: str, version: int = None) -> str:
    versions = _PROMPTS.get(name)
    if not versions:
        raise KeyError(f"Unknown prompt '{name}'")
    version = version or _ACTIVE_VERSION[name]
    return versions[version]


def list_versions(name: str) -> list:
    return sorted(_PROMPTS.get(name, {}).keys())
