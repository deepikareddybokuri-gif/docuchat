"""
Tests for the core RAG steps (no web server, no API key needed).
Run with:  python -m pytest
"""

from app.chunker import split_into_chunks
from app.llm import generate_answer
from app.retriever import Retriever

PAGES = [
    {"page": 1, "text": "Ingolstadt is a city in Bavaria, Germany. It is home to the Audi headquarters."},
    {"page": 2, "text": "Retrieval-augmented generation (RAG) finds relevant text and gives it to a language model."},
    {"page": 3, "text": "FastAPI is a modern Python framework for building web APIs quickly."},
]


def test_chunks_keep_page_numbers():
    chunks = split_into_chunks(PAGES, chunk_size=200, overlap=50)
    assert len(chunks) == 3
    assert chunks[1]["page"] == 2


def test_retriever_finds_right_page():
    retriever = Retriever(split_into_chunks(PAGES))
    results = retriever.search("What is RAG retrieval?")
    assert results[0]["page"] == 2


def test_answer_without_api_key():
    retriever = Retriever(split_into_chunks(PAGES))
    sources = retriever.search("Which framework builds APIs?")
    result = generate_answer("Which framework builds APIs?", sources)
    assert "page 3" in result["answer"].lower()
