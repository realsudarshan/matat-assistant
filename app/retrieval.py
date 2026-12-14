import json

import numpy as np

from app.config import EMBED_MODEL, INDEX_DIR


class Retriever:
    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        vec_path, chunk_path = INDEX_DIR / "vectors.npy", INDEX_DIR / "chunks.json"
        if not vec_path.exists() or not chunk_path.exists():
            raise RuntimeError("Index not found. Run: python -m app.ingest")
        self.vectors = np.load(vec_path)
        self.chunks = json.loads(chunk_path.read_text(encoding="utf-8"))
        self.model = SentenceTransformer(EMBED_MODEL)

    def search(self, query: str, k: int) -> list[dict]:
        # e5 models expect the "query: " prefix on questions.
        q = self.model.encode([f"query: {query}"], normalize_embeddings=True)[0]
        scores = self.vectors @ q  # cosine similarity (vectors are normalized)
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]
