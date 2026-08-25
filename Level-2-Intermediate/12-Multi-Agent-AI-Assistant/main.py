"""
Multi-Agent AI Assistant — Level 2 (Intermediate)
Topic   : LLM Agents -> Multi-Agent (Research + Writer)

Two specialized agents hand off work sequentially:
  1. ResearcherAgent - has web_search, gathers raw findings on a topic
  2. WriterAgent     - takes the raw findings (no tools) and writes a
                        polished, well-structured article from them

This is the simplest multi-agent pattern: a fixed pipeline of specialists,
each with a narrow job, rather than one agent trying to do everything.

Setup   : export ANTHROPIC_API_KEY=sk-ant-...
Run     : python main.py "the rise of small, efficient language models"
"""
import os
import sys

MODEL = "claude-sonnet-5"

RESEARCHER_SYSTEM = """You are a Research Agent. Your ONLY job is to gather
factual findings on a topic using the web_search tool. Search from a few
different angles (definitions, recent developments, examples, numbers/stats).
Do not write prose paragraphs — output a bulleted list of raw findings, each
with its source if available. Call web_search 2-4 times, then stop and output
your bulleted findings list."""

WRITER_SYSTEM = """You are a Writer Agent. You will be given a topic and a
bulleted list of research findings gathered by a separate Research Agent.
Write a clear, well-structured ~250-word article using ONLY those findings
(do not invent facts). Use a title, a short intro, 2-3 body sections, and a
brief conclusion. Do not use tools — just write."""


def web_search(query: str, max_results: int = 4) -> str:
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if not results:
            return "No results found."
        return "\n---\n".join(f"{r['title']}: {r['body']} ({r['href']})" for r in results)
    except Exception as e:
        return f"[web_search unavailable here: {e}. Works normally with internet access.]"


TOOLS = [{
    "name": "web_search",
    "description": "Search the live web for information on a topic.",
    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
}]


def researcher_agent(client, topic, max_turns=5):
    print(f"[ResearcherAgent] researching: {topic}")
    messages = [{"role": "user", "content": f"Research this topic: {topic}"}]
    for turn in range(max_turns):
        response = client.messages.create(
            model=MODEL, max_tokens=800, system=RESEARCHER_SYSTEM,
            tools=TOOLS, messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text")

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"  [ResearcherAgent] web_search({block.input['query']!r})")
            result = web_search(**block.input)
            tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})
        messages.append({"role": "user", "content": tool_results})
    return "[Researcher ran out of turns]"


def writer_agent(client, topic, findings):
    print("[WriterAgent] drafting article from researcher's findings...")
    prompt = f"Topic: {topic}\n\nResearch findings:\n{findings}\n\nWrite the article now."
    response = client.messages.create(
        model=MODEL, max_tokens=800, system=WRITER_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def run_pipeline(topic):
    import anthropic
    client = anthropic.Anthropic()
    findings = researcher_agent(client, topic)
    print(f"\n--- Researcher's findings ---\n{findings}\n")
    article = writer_agent(client, topic, findings)
    return article


def demo_mode(topic):
    print("[No ANTHROPIC_API_KEY set -> demo mode: showing the tool the ResearcherAgent would use]\n")
    print(f"web_search({topic!r}):")
    print(web_search(topic))
    print("\n(With an API key, ResearcherAgent would loop over several searches,\n"
          " then WriterAgent would turn those findings into a polished article.)")


def main():
    topic = " ".join(sys.argv[1:]) or "the rise of small, efficient language models"
    print(f"Topic: {topic}\n")
    if os.environ.get("ANTHROPIC_API_KEY"):
        article = run_pipeline(topic)
        print(f"\n{'='*60}\nFINAL ARTICLE (WriterAgent output)\n{'='*60}\n{article}")
    else:
        demo_mode(topic)


if __name__ == "__main__":
    main()
