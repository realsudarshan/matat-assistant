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
        # e5 models expect the "query: " prefix. A Hebrew query and its English
        # translation are averaged into one query vector, so the search cannot be
        # dominated by chunks written only in the question's language.
        vectors = self.model.encode(
            [f"query: {query}" for query in queries],
            normalize_embeddings=True,
        )
        q = np.mean(vectors, axis=0)
        q = q / np.linalg.norm(q)
        scores = self.vectors @ q
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]
