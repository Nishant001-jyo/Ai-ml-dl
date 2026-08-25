"""Coding Agent — writes Python code and self-verifies it with a real
syntax-check tool (ast.parse) before returning it, a simple form of
Reflection (roadmap section 13 -> Reflection)."""
import ast

MODEL = "claude-sonnet-5"
SYSTEM = ("You are a Coding Agent. Write a Python solution to the request, "
          "then ALWAYS call check_python_syntax on your code to verify it "
          "before giving your final answer. If it's invalid, fix it and check again.")


def check_python_syntax(code: str) -> str:
    try:
        ast.parse(code)
        return "valid"
    except SyntaxError as e:
        return f"invalid: {e}"


TOOLS = [{"name": "check_python_syntax", "description": "Check if a Python code string parses without syntax errors.",
          "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}]


def run(client, request, max_turns=4):
    if client is None:
        stub = "def solve():\n    pass  # offline mode: no LLM call\n"
        return f"[offline mode] Example syntax check on a stub:\n{check_python_syntax(stub)}"

    messages = [{"role": "user", "content": request}]
    for _ in range(max_turns):
        resp = client.messages.create(model=MODEL, max_tokens=800, system=SYSTEM,
                                       tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if b.type == "text")
        results = []
        for block in resp.content:
            if block.type == "tool_use":
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                 "content": check_python_syntax(**block.input)})
        messages.append({"role": "user", "content": results})
    return "[Coding agent ran out of turns]"
