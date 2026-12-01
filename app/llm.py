"""
llm.py - Step 4: turn the found chunks into a written answer.
This is the "G" (Generation) in RAG.

- If you set an API key in the .env file, we send the question + the found
  chunks to a large language model (LLM) and ask it to answer ONLY from them.
  Works with OpenAI or any OpenAI-compatible provider (e.g. Groq, which has
  a free tier) - just change LLM_BASE_URL and LLM_MODEL.
- With no key, DocuChat still works: it returns the best matching passages.
"""

import os

from dotenv import load_dotenv

load_dotenv()   # reads settings from the .env file

API_KEY = os.getenv("LLM_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL") or None          # None = OpenAI default
MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in chunks)
    return (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say you don't know. "
        "Mention the page numbers you used.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def generate_answer(question: str, chunks: list[dict]) -> dict:
    if not chunks:
        return {"answer": "I couldn't find anything about that in the document.", "mode": "none"}

    if not API_KEY:   # no LLM configured -> return the best passages
        best = chunks[0]
        return {
            "answer": f"Most relevant passage (page {best['page']}): {best['text']}",
            "mode": "retrieval-only",
        }

    from openai import OpenAI   # imported here so the app runs even without an API key

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": build_prompt(question, chunks)}],
        temperature=0.2,   # low = more factual, less creative
    )
    return {"answer": response.choices[0].message.content.strip(), "mode": "llm"}
