# 📋 AI Resume Analyzer

**Level:** 🟡 Intermediate | **Topic:** Structured Output | **Roadmap section:** 10. LLM/GenAI Fundamentals → Structured Output

## What it does
For each resume in `sample_resumes/` (original fictional samples):
1. Computes an **offline** TF-IDF keyword match score against `job_description.txt`
2. Asks Claude to extract a **structured JSON profile** (skills, years of
   experience, education, achievements) — the "Structured Output" pattern
3. Asks Claude for a recruiter-style **fit summary** (Strong/Moderate/Weak +
   top strengths/gaps)

## Setup
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
```

## How to run
```bash
python main.py
```
Drop your own resumes (as `.txt`) into `sample_resumes/` and edit
`job_description.txt` to analyze real candidates against a real role.

## Concepts practiced
- Prompting an LLM for strict JSON output and parsing it reliably
- Combining a cheap offline heuristic (TF-IDF) with an LLM qualitative pass
  — a common production pattern: filter cheaply, then use the LLM on what's left
- Ranking multiple candidates consistently

## Next steps to extend it
- Add real PDF resume parsing with `pypdf` (see `Level-1-Easy/09-PDF-QA-Chatbot`)
- Use Claude's structured outputs / tool-use `input_schema` for guaranteed
  valid JSON instead of regex-extracting a JSON block from free text
- Build a small ranking dashboard for multiple job postings at once
