# 💬 Simple LLM Chatbot

**Level:** 🟢 Easy | **Topic:** LLM API + System Prompts | **Roadmap section:** 10. LLM / GenAI Fundamentals → LLM API, System Prompts

## What it does
A minimal terminal chatbot with multi-turn memory and a customizable system
prompt, built directly on the Anthropic `messages` API (no framework needed).

## Setup
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
```

## How to run
```bash
python main.py
python main.py --system "You are a pirate. Answer in pirate speak."
```
Type `reset` to clear history, `quit` to exit.

## Concepts practiced
- `anthropic.Anthropic().messages.create(...)`
- Maintaining conversation history as a list of role/content turns
- System prompts to set persona/behavior

## Next steps to extend it
- Add streaming (`client.messages.stream(...)`)
- Add few-shot examples to the system prompt
- See `Level-1-Easy/09-PDF-QA-Chatbot` for grounding answers in documents
