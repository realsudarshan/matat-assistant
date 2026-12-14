"""Needs the real index (python -m app.ingest). Checks the expected doc is in the top-k."""
import json

import pytest

from app.config import INDEX_DIR, ROOT, TOP_K

QUESTIONS = [
    q
    for q in json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    if q["answerable"]
]

pytestmark = pytest.mark.skipif(
    not (INDEX_DIR / "vectors.npy").exists(), reason="run python -m app.ingest first"
)


@pytest.fixture(scope="module")
def retriever():
    from app.retrieval import Retriever

    return Retriever()


@pytest.mark.parametrize("q", QUESTIONS, ids=[q["id"] for q in QUESTIONS])
def test_expected_doc_retrieved(retriever, q):
    docs = [h["document"] for h in retriever.search(q["question"], TOP_K)]
    assert q["source_document"] in docs
