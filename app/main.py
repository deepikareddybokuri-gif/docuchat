"""
main.py - the web API (built with FastAPI). This connects all the steps:

  POST /upload  -> send a PDF  -> read -> chunk -> index   -> returns a document_id
  POST /ask     -> send a question + document_id -> retrieve -> generate answer
  GET  /health  -> quick check that the server is running

Run it with:  uvicorn app.main:app --reload
Then open:    http://127.0.0.1:8000/docs   (a free test page FastAPI makes for you)
"""

import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.chunker import split_into_chunks
from app.llm import generate_answer
from app.pdf_reader import read_pdf
from app.retriever import Retriever

app = FastAPI(title="DocuChat", description="Chat with your PDF documents (RAG backend)", version="1.0")

documents: dict[str, dict] = {}   # simple in-memory storage: document_id -> data


class Question(BaseModel):        # what the /ask endpoint expects as input
    document_id: str
    question: str
    top_k: int = 3


@app.get("/health")
def health():
    return {"status": "ok", "documents_loaded": len(documents)}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    pages = read_pdf(await file.read())
    if not pages:
        raise HTTPException(status_code=422, detail="No text found in this PDF (is it a scanned image?).")

    chunks = split_into_chunks(pages)
    doc_id = str(uuid.uuid4())[:8]                 # short random id
    documents[doc_id] = {"name": file.filename, "retriever": Retriever(chunks)}

    return {"document_id": doc_id, "filename": file.filename, "pages": len(pages), "chunks": len(chunks)}


@app.post("/ask")
def ask(q: Question):
    doc = documents.get(q.document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Unknown document_id. Upload the PDF first.")

    sources = doc["retriever"].search(q.question, top_k=q.top_k)
    result = generate_answer(q.question, sources)

    return {
        "question": q.question,
        "answer": result["answer"],
        "mode": result["mode"],
        "sources": [{"page": s["page"], "score": s["score"], "text": s["text"][:200]} for s in sources],
    }
