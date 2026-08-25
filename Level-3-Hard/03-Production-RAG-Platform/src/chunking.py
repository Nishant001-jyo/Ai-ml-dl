"""Chunking — splits ingested documents into overlapping word-window chunks,
carrying source/category/title metadata onto every chunk so later stages
(citation, metadata filtering) can use it."""
CHUNK_SIZE = 120
CHUNK_OVERLAP = 30


def chunk_documents(docs, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    for doc in docs:
        words = doc["text"].split()
        start, section = 0, 0
        while start < len(words):
            end = start + chunk_size
            chunks.append({
                "chunk_id": f"{doc['source']}::{section}",
                "source": doc["source"], "category": doc["category"],
                "title": doc["title"], "text": " ".join(words[start:end]),
            })
            start += chunk_size - overlap
            section += 1
    return chunks
