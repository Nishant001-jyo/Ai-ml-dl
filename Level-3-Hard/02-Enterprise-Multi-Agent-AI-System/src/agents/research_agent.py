"""Research Agent — answers general-knowledge / current-events questions
using the web_search tool."""
MODEL = "claude-sonnet-5"
SYSTEM = ("You are a Research Agent. Use web_search as needed, then give a "
          "concise, well-sourced answer (2-4 sentences).")


def web_search(query: str, max_results: int = 4) -> str:
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if not results:
            return "No results found."
        return "\n---\n".join(f"{r['title']}: {r['body']}" for r in results)
    except Exception as e:
        return f"[web_search unavailable here: {e}. Works normally with internet access.]"


TOOLS = [{"name": "web_search", "description": "Search the live web.",
          "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}]


def run(client, request, max_turns=4):
    if client is None:
        return f"[offline mode] web_search result:\n{web_search(request)}"

    messages = [{"role": "user", "content": request}]
    for _ in range(max_turns):
        resp = client.messages.create(model=MODEL, max_tokens=600, system=SYSTEM,
                                       tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if b.type == "text")
        results = []
        for block in resp.content:
            if block.type == "tool_use":
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                 "content": web_search(**block.input)})
        messages.append({"role": "user", "content": results})
    return "[Research agent ran out of turns]"
