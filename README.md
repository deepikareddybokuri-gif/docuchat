# DocuChat 📄💬

![tests](https://github.com/deepikareddybokuri-gif/docuchat/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

**Chat with your PDF documents.** Upload a PDF, ask a question in plain English, and get an answer with the page numbers it came from.

DocuChat is a **Retrieval-Augmented Generation (RAG)** backend built with **Python** and **FastAPI**.

---

## How it works

```
PDF ──► 1. Read text (pypdf) ──► 2. Split into chunks ──► 3. Index (TF-IDF)
                                                              │
Question ─────────────────────────────► 4. Find best chunks ◄─┘
                                                │
                              5. LLM writes answer from those chunks ──► Answer + page sources
```

| Step | File | What it does |
|---|---|---|
| 1 | `app/pdf_reader.py` | Extracts text from every page of the PDF |
| 2 | `app/chunker.py` | Splits text into overlapping chunks of ~500 characters, keeping page numbers |
| 3–4 | `app/retriever.py` | Turns chunks into TF-IDF vectors and finds the most similar ones with cosine similarity |
| 5 | `app/llm.py` | Sends the question + best chunks to an LLM (OpenAI or Groq). Without an API key it returns the best passage |
| API | `app/main.py` | FastAPI endpoints: `/upload`, `/ask`, `/health` |

**Why RAG?** An LLM alone doesn't know what's inside *your* document and may invent answers. RAG first *retrieves* the relevant text, then the LLM *generates* an answer only from that text, with page numbers as proof.

---

## Run it on Windows

```bash
# 1. Go into the project folder
cd docuchat

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Install the libraries
pip install -r requirements.txt

# 4. (Optional) for AI-written answers: copy .env.example to .env and add your API key
copy .env.example .env

# 5. Start the server
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000/docs** in your browser. FastAPI gives you a test page:

1. **POST /upload**: click *Try it out*, choose a PDF, click *Execute*. Copy the `document_id`.
2. **POST /ask**: paste this and click *Execute*:
   ```json
   { "document_id": "PASTE_ID_HERE", "question": "What is this document about?" }
   ```

### Run the tests
```bash
python -m pytest
```

---

## Example response

```json
{
  "question": "Which AWS certifications are mentioned?",
  "answer": "The document mentions AWS Certified Cloud Practitioner, AWS re/Start and AWS Cloud Quest (page 1).",
  "mode": "llm",
  "sources": [{ "page": 1, "score": 0.332, "text": "AWS Certified Cloud Practitioner · AWS re/Start Graduate ..." }]
}
```

---

## Tech stack
Python · FastAPI · pypdf · scikit-learn (TF-IDF, cosine similarity) · OpenAI-compatible LLM API · pytest

## Roadmap
- [x] v1: PDF upload, chunking, TF-IDF retrieval, LLM answers with page sources, tests
- [ ] v2: semantic search with embeddings + a vector database (ChromaDB/FAISS)
- [ ] v3: an AI agent that decides when to search, summarise or compare documents
- [ ] v4: Docker container and cloud deployment (AWS)

## Author
**Deepika Bokuri**, M.Sc. Data Science student, KU Eichstätt-Ingolstadt · [GitHub](https://github.com/deepikareddybokuri-gif)
