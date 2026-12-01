"""
chunker.py - Step 2: cut long page text into small pieces ("chunks").

Why? A question is usually answered by one or two sentences, not a whole
page. Small chunks make search more precise. We let chunks overlap a little
so a sentence cut in half still appears whole in one of them.
"""


def split_into_chunks(pages: list[dict], chunk_size: int = 500, overlap: int = 100) -> list[dict]:
    """Return a list like: [{"id": 0, "page": 1, "text": "..."}, ...]"""
    chunks = []
    step = chunk_size - overlap              # how far we move forward each time
    for page in pages:                       # loop over every page
        text = page["text"]
        for start in range(0, len(text), step):   # loop over positions in the text
            piece = text[start:start + chunk_size]
            if len(piece.strip()) < 30:      # skip tiny leftovers at the end
                continue
            chunks.append({"id": len(chunks), "page": page["page"], "text": piece})
    return chunks
