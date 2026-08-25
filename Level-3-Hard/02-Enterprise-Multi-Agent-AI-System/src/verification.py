"""Verification — a cross-agent check that runs after any specialist agent
produces output, before it reaches guardrails / the user."""
import ast


def verify(agent_type: str, output: str) -> dict:
    if agent_type == "coding":
        # Pull the first fenced code block, if any, and check it parses.
        if "```" in output:
            code = output.split("```")[1]
            code = code[code.find("\n") + 1:] if code.startswith("python") else code
            try:
                ast.parse(code)
                return {"check": "syntax", "passed": True}
            except SyntaxError as e:
                return {"check": "syntax", "passed": False, "detail": str(e)}
        return {"check": "syntax", "passed": True, "detail": "no fenced code block to check"}

    if agent_type == "data":
        has_number = any(ch.isdigit() for ch in output)
        return {"check": "grounded_in_numbers", "passed": has_number}

    if agent_type == "research":
        return {"check": "non_empty", "passed": bool(output.strip())}

    return {"check": "none", "passed": True}
