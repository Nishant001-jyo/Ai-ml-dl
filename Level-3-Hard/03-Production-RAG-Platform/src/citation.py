"""Citation — formats retrieved evidence into numbered source references
that get attached to the final generated answer."""


def format_context(evidence):
    blocks = []
    for idx, (chunk, _score) in enumerate(evidence, 1):
        blocks.append(f"[{idx}] (source: {chunk['source']}, category: {chunk['category']})\n{chunk['text']}")
    return "\n\n".join(blocks)


def format_sources_list(evidence):
    lines = []
    for idx, (chunk, score) in enumerate(evidence, 1):
        lines.append(f"  [{idx}] {chunk['source']} (category={chunk['category']}, score={score:.3f})")
    return "\n".join(lines)
