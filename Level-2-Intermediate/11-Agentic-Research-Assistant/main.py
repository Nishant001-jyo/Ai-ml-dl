"""
Agentic Research Assistant — Level 2 (Intermediate)
Topic   : LLM Agents -> ReAct + Planning + Memory (scratchpad)
Tools   : web_search, calculator, save_finding

The agent researches a topic across multiple turns, keeping a running
"scratchpad" of findings (a simple form of agent memory), and produces a
structured final report with sources.

Setup   : export ANTHROPIC_API_KEY=sk-ant-...
Run     : python main.py "How is agentic AI being used in customer support in 2026?"
"""
import ast
import operator
import os
import sys

MODEL = "claude-sonnet-5"
MAX_TURNS = 8

_SCRATCHPAD = []   # simple in-memory list = the agent's working memory


def web_search(query: str, max_results: int = 5) -> str:
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if not results:
            return "No results found."
        return "\n---\n".join(f"{r['title']}: {r['body']} ({r['href']})" for r in results)
    except Exception as e:
        return f"[web_search unavailable here: {e}. Works normally with internet access.]"


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


def _safe_eval(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression")


def calculator(expression: str) -> str:
    try:
        result = _safe_eval(ast.parse(expression, mode="eval").body)
        return str(result)
    except Exception as e:
        return f"Could not evaluate '{expression}': {e}"


def save_finding(finding: str) -> str:
    _SCRATCHPAD.append(finding)
    return f"Saved. Scratchpad now has {len(_SCRATCHPAD)} finding(s)."


TOOLS = [
    {"name": "web_search", "description": "Search the live web for information.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "calculator", "description": "Evaluate a numeric expression, e.g. for stats or estimates.",
     "input_schema": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}},
    {"name": "save_finding", "description": "Save a key finding to the research scratchpad/memory for the final report.",
     "input_schema": {"type": "object", "properties": {"finding": {"type": "string"}}, "required": ["finding"]}},
]
TOOL_FUNCS = {"web_search": web_search, "calculator": calculator, "save_finding": save_finding}

SYSTEM_PROMPT = """You are a research assistant. Given a research question:
1. Break it into 2-4 sub-questions and search for each.
2. Use save_finding to record each key fact you learn (with its source if known).
3. Use calculator for any numeric reasoning (rough estimates, comparisons).
4. Once you have enough findings, write a final structured report with:
   ## Summary, ## Key Findings (bulleted), ## Open Questions, ## Sources
Do not call more than 6 tools total. Be efficient."""


def run_agent(question):
    import anthropic
    client = anthropic.Anthropic()
    messages = [{"role": "user", "content": question}]

    for turn in range(MAX_TURNS):
        response = client.messages.create(
            model=MODEL, max_tokens=1500, system=SYSTEM_PROMPT,
            tools=TOOLS, messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text")

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"  [turn {turn+1}] {block.name}({list(block.input.values())[0]!r:.80})")
            result = TOOL_FUNCS[block.name](**block.input)
            tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})
        messages.append({"role": "user", "content": tool_results})

    return "[Max turns reached — returning partial scratchpad]\n" + "\n".join(_SCRATCHPAD)


def demo_mode(question):
    print("[No ANTHROPIC_API_KEY set -> demo mode: exercising tools directly, no agent reasoning]\n")
    print("web_search result:")
    print(web_search(question))
    print("\ncalculator('12 * (30 + 4)') ->", calculator("12 * (30 + 4)"))
    print(save_finding("Example finding saved to scratchpad."))


def main():
    question = " ".join(sys.argv[1:]) or "How is agentic AI being used in customer support in 2026?"
    print(f"Research question: {question}\n")
    if os.environ.get("ANTHROPIC_API_KEY"):
        report = run_agent(question)
        print(f"\n{'='*60}\nFINAL REPORT\n{'='*60}\n{report}")
    else:
        demo_mode(question)


if __name__ == "__main__":
    main()
