"""Ingestion — loads documents from disk (.txt/.pdf), parsing lightweight
CATEGORY/TITLE metadata headers when present (used later for metadata
filtering). In production, add a load_web(url) using web_fetch/requests +
an HTML-to-text extractor alongside these."""
import glob
import os
import re

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


def _parse_metadata(text):
    category = "general"
    title = None
    cat_match = re.match(r"CATEGORY:\s*(\w+)", text)
    if cat_match:
        category = cat_match.group(1)
        text = text[cat_match.end():].lstrip()
    title_match = re.match(r"TITLE:\s*(.+)", text)
    if title_match:
        title = title_match.group(1).strip()
        text = text[title_match.end():].lstrip()
    return category, title, text


def load_documents(folder):
    docs = []
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        source = os.path.basename(path)
        if path.lower().endswith(".txt"):
            with open(path, encoding="utf-8") as f:
                raw = f.read()
        elif path.lower().endswith(".pdf") and PdfReader is not None:
            reader = PdfReader(path)
            raw = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            continue
        category, title, text = _parse_metadata(raw)
        docs.append({
            "source": source, "category": category,
            "title": title or source, "text": text,
        })
    return docs
