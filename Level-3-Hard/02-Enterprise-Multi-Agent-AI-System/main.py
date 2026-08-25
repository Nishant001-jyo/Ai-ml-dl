"""
Enterprise Multi-Agent AI System — Level 3 (Hard / Production-style)
Roadmap section 17, Project #2. Implements:

                 User
                   |
             Agent Router
                   |
      +------------+------------+
      |            |            |
 Research       Coding       Data Agent
   Agent          Agent    (sales dataset)
      |            |            |
      +------------+------------+
                   |
              Verification
                   |
                Guardrail
                   |
               Final Answer

Setup   : export ANTHROPIC_API_KEY=sk-ant-...   (optional — offline mode works too)
Run     : python main.py "What were total sales by region?"
          python main.py "Write a function that checks if a number is prime"
          python main.py "What is retrieval-augmented generation?"
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from src import agent_router, guardrail, verification
from src.agents import coding_agent, data_agent, research_agent

AGENTS = {"research": research_agent, "coding": coding_agent, "data": data_agent}


def get_client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    import anthropic
    return anthropic.Anthropic()


def main():
    request = " ".join(sys.argv[1:]) or "What were total sales by region?"
    print(f"REQUEST: {request}\n{'='*70}")

    client = get_client()
    if client is None:
        print("[No ANTHROPIC_API_KEY set -> agents run their tools directly, no LLM reasoning]\n")

    ok, reason = guardrail.input_guardrail(request)
    if not ok:
        print(f"[Guardrail] BLOCKED: {reason}")
        return

    agent_name = agent_router.route(request, client=client)
    print(f"[Agent Router] -> dispatching to '{agent_name}' agent\n")

    agent_module = AGENTS[agent_name]
    output = agent_module.run(client, request)
    print(f"[{agent_name.title()} Agent output]\n{output}\n")

    check = verification.verify(agent_name, output)
    print(f"[Verification] {check}")

    final = guardrail.output_guardrail(output)
    print(f"\n{'='*70}\nFINAL ANSWER ({agent_name} agent):\n{final}")


if __name__ == "__main__":
    main()
