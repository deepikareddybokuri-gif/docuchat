"""
pdf_reader.py - Step 1 of DocuChat: get the text out of a PDF.

We use the `pypdf` library. A PDF has pages; we read each page's text
and remember which page it came from (so answers can say "see page 3").
"""

from io import BytesIO
from pypdf import PdfReader


def read_pdf(file_bytes: bytes) -> list[dict]:
    """Return a list like: [{"page": 1, "text": "..."}, {"page": 2, "text": "..."}]"""
    reader = PdfReader(BytesIO(file_bytes))   # open the PDF from memory
    pages = []
    for number, page in enumerate(reader.pages, start=1):   # a loop over every page
        text = page.extract_text() or ""     # some pages (e.g. images) have no text
        text = " ".join(text.split())        # clean up extra spaces and line breaks
        if text:                             # only keep pages that have text
            pages.append({"page": number, "text": text})
    return pages
