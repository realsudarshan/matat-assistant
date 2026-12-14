"""API contract tests with a fake retriever and fake LLM (no models, no network)."""
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.schemas import LLMAnswer

HITS = [
    {"document": "a.md", "section": "A", "text": "A\nstandard costs 25 NIS", "score": 0.9},
    {"document": "b.md", "section": "B", "text": "B\nother", "score": 0.8},
]


class FakeRetriever:
    chunks = HITS

    def search(self, query, k):
        return HITS[:k]

    def search_many(self, queries, k):
        return HITS[:k]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "Retriever", FakeRetriever)
    with TestClient(main.app) as c:
        yield c


def test_answerable_returns_cited_sources_only(client, monkeypatch):
    monkeypatch.setattr(
        main, "answer_question", lambda q, p: LLMAnswer(answerable=True, answer="25 NIS", source_ids=[1])
    )
    body = client.post("/ask", json={"question": "price?"}).json()
    assert body["answerable"] is True
    assert [s["document"] for s in body["sources"]] == ["a.md"]
    assert set(body) == {"answer", "answerable", "sources"}


def test_unanswerable_has_no_sources(client, monkeypatch):
    monkeypatch.setattr(
        main, "answer_question", lambda q, p: LLMAnswer(answerable=False, answer="Not in docs", source_ids=[])
    )
    body = client.post("/ask", json={"question": "tent price?"}).json()
    assert body["answerable"] is False and body["sources"] == []


def test_invalid_citation_ids_fall_back_to_top_hits(client, monkeypatch):
    monkeypatch.setattr(
        main, "answer_question", lambda q, p: LLMAnswer(answerable=True, answer="x", source_ids=[99])
    )
    body = client.post("/ask", json={"question": "q"}).json()
    assert body["sources"][0]["document"] == "a.md"


def test_empty_question_rejected(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_whitespace_question_rejected(client):
    assert client.post("/ask", json={"question": "   \n  "}).status_code == 422


def test_translation_failure_falls_back_to_original_query(client, monkeypatch):
    def fail_translation(*args, **kwargs):
        raise RuntimeError("translation unavailable")

    monkeypatch.setattr(main, "translate_to_language", fail_translation)
    monkeypatch.setattr(
        main,
        "answer_question",
        lambda q, p: LLMAnswer(answerable=True, answer="25 NIS", source_ids=[1]),
    )
    response = client.post("/ask", json={"question": "כמה עולה משלוח?"})
    assert response.status_code == 200
    assert response.json()["answer"] == "25 NIS"
