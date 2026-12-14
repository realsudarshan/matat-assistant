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
        # e5 models expect the "query: " prefix. The original question and its
        # translation are searched as separate lanes. Taking candidates alternately
        # from each lane prevents a short question's language from crowding all
        # relevant cross-language passages out of the top k.
        unique_queries: list[str] = []
        for query in queries:
            if query and query not in unique_queries:
                unique_queries.append(query)
        if not unique_queries:
            return []

        vectors = self.model.encode(
            [f"query: {query}" for query in unique_queries],
            normalize_embeddings=True,
        )
        scores = self.vectors @ vectors.T
        ranked = [np.argsort(-scores[:, lane]) for lane in range(len(unique_queries))]

        hits: list[dict] = []
        seen: set[int] = set()
        for rank in range(k):
            for lane, indices in enumerate(ranked):
                if rank >= len(indices):
                    continue
                index = int(indices[rank])
                if index in seen:
                    continue
                seen.add(index)
                hits.append({**self.chunks[index], "score": float(scores[index, lane])})
                if len(hits) == k:
                    return hits
        return hits
