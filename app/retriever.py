"""
retriever.py - Step 3: find the chunks that best match a question.
This is the "R" (Retrieval) in RAG.

Version 1 uses TF-IDF from scikit-learn: it turns text into numbers based on
which words appear and how rare they are, then compares the question with
every chunk using cosine similarity (1.0 = very similar, 0.0 = unrelated).
It runs locally and is free. Version 2 can swap this for AI embeddings.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class Retriever:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english")   # ignore words like "the", "is"
        texts = [c["text"] for c in chunks]
        self.matrix = self.vectorizer.fit_transform(texts)          # one number-row per chunk

    def search(self, question: str, top_k: int = 3) -> list[dict]:
        """Return the top_k most similar chunks, each with a score."""
        q_vector = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vector, self.matrix)[0]        # similarity with every chunk
        best = scores.argsort()[::-1][:top_k]                       # positions of the highest scores
        results = []
        for i in best:
            if scores[i] > 0:                                       # skip chunks with no shared words
                results.append({**self.chunks[i], "score": round(float(scores[i]), 3)})
        return results
