"""
Simple LLM Chatbot — Level 1 (Easy)
Topic   : LLM / GenAI Fundamentals -> LLM API + System Prompts
Setup   : export ANTHROPIC_API_KEY=sk-ant-...
Run     : python main.py
          python main.py --system "You are a pirate. Answer in pirate speak."
"""
import os
import sys

MODEL = "claude-sonnet-5"          # swap to claude-haiku-4-5-20251001 for speed/cost
DEFAULT_SYSTEM_PROMPT = (
    "You are a friendly, concise assistant. Keep answers under 4 sentences "
    "unless the user asks for more detail."
)


def parse_args():
    system_prompt = DEFAULT_SYSTEM_PROMPT
    args = sys.argv[1:]
    if "--system" in args:
        idx = args.index("--system")
        system_prompt = args[idx + 1]
    return system_prompt


def main():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Set your API key first:  export ANTHROPIC_API_KEY=sk-ant-...")
        print("Get one at https://console.anthropic.com")
        return

    import anthropic
    client = anthropic.Anthropic()

    system_prompt = parse_args()
    history = []   # [{"role": "user"/"assistant", "content": "..."}]

    print("Simple LLM Chatbot — type 'quit' to exit, 'reset' to clear history.")
    print(f"System prompt: {system_prompt}\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except EOFError:
            break
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            break
        if user_input.lower() == "reset":
            history = []
            print("[history cleared]")
            continue

        history.append({"role": "user", "content": user_input})

        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=1024,
                system=system_prompt,
                messages=history,
            )
        except Exception as e:
            print(f"[Error calling Claude: {e}]")
            history.pop()
            continue

        reply = response.content[0].text
        print(f"Claude: {reply}\n")
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
