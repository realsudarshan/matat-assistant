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
        return self.search_many([query], k)

    def search_many(self, queries: list[str], k: int) -> list[dict]:
        # e5 models expect the "query: " prefix. Taking the maximum score for each
        # chunk lets one original-language query and its English translation compete
        # without letting either one crowd out the other's best evidence.
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        for query in queries:
            q = self.model.encode([f"query: {query}"], normalize_embeddings=True)[0]
            scores = np.maximum(scores, self.vectors @ q)
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]
