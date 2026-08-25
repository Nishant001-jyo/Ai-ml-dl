"""Metadata Filtering — narrows the search space to chunks matching a
category/source before retrieval runs, e.g. "only search HR docs"."""


def filter_chunks(chunks, category=None, source=None):
    result = chunks
    if category:
        result = [c for c in result if c["category"] == category]
    if source:
        result = [c for c in result if c["source"] == source]
    return result
