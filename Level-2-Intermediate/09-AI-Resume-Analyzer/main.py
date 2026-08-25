"""
AI Resume Analyzer — Level 2 (Intermediate)
Topic   : Structured Output -> Resume Parsing + JD matching
Data    : sample_resumes/*.txt, job_description.txt — original fictional samples

Pipeline: for each resume -> ask Claude to extract structured JSON (skills,
          years of experience, education, notable achievements) -> compute
          an offline TF-IDF match score against the job description ->
          ask Claude for a qualitative fit summary + gaps
Setup   : export ANTHROPIC_API_KEY=sk-ant-...
Run     : python main.py
"""
import glob
import json
import os
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(__file__)
RESUME_DIR = os.path.join(BASE_DIR, "sample_resumes")
JD_PATH = os.path.join(BASE_DIR, "job_description.txt")
MODEL = "claude-sonnet-5"

EXTRACTION_SCHEMA = {
    "name": "string",
    "total_years_experience": "number (estimate from work history)",
    "skills": ["string"],
    "education": "string (highest degree + institution)",
    "notable_achievements": ["string (max 3, quantified where possible)"],
}


def tfidf_match_score(resume_text, jd_text):
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([resume_text, jd_text])
    return float(cosine_similarity(matrix[0], matrix[1])[0][0])


def extract_json_block(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group()) if match else None


def extract_resume_fields(client, resume_text):
    prompt = f"""Extract structured information from this resume as JSON matching
exactly this schema (respond with ONLY the JSON, no other text):
{json.dumps(EXTRACTION_SCHEMA, indent=2)}

RESUME:
{resume_text}"""
    resp = client.messages.create(
        model=MODEL, max_tokens=600,
        messages=[{"role": "user", "content": prompt}],
    )
    return extract_json_block(resp.content[0].text)


def qualitative_fit_summary(client, resume_text, jd_text):
    prompt = f"""You are a technical recruiter. Compare this resume against the
job description. Respond in under 120 words with: (1) a Strong/Moderate/Weak
fit rating, (2) the top 2 matching strengths, (3) the top 2 gaps.

JOB DESCRIPTION:
{jd_text}

RESUME:
{resume_text}"""
    resp = client.messages.create(
        model=MODEL, max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text


def main():
    with open(JD_PATH) as f:
        jd_text = f.read()

    resume_paths = sorted(glob.glob(os.path.join(RESUME_DIR, "*.txt")))
    print(f"Found {len(resume_paths)} resume(s) to analyze against job_description.txt\n")

    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    client = None
    if has_key:
        import anthropic
        client = anthropic.Anthropic()
    else:
        print("[No ANTHROPIC_API_KEY set -> only the offline TF-IDF match score will run]\n")

    scored = []
    for path in resume_paths:
        with open(path) as f:
            resume_text = f.read()
        name = os.path.basename(path)
        score = tfidf_match_score(resume_text, jd_text)
        scored.append((name, score))

        print(f"=== {name} ===")
        print(f"TF-IDF keyword match score: {score:.3f}")

        if client:
            fields = extract_resume_fields(client, resume_text)
            print(f"Extracted profile:\n{json.dumps(fields, indent=2)}")
            summary = qualitative_fit_summary(client, resume_text, jd_text)
            print(f"\nRecruiter-style fit summary:\n{summary}")
        print()

    ranking = sorted(scored, key=lambda t: t[1], reverse=True)
    print("=== Ranking by offline keyword match score ===")
    for rank, (name, score) in enumerate(ranking, 1):
        print(f"{rank}. {name}  (score={score:.3f})")


if __name__ == "__main__":
    main()
