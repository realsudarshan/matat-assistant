"""Provider failure tests with no network and no embedding model."""
import io
import json
import urllib.error

import pytest

import app.llm as llm


def test_missing_api_key(monkeypatch):
    monkeypatch.setattr(llm, "LLM_API_KEY", "")
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        llm._chat([{"role": "user", "content": "hi"}], json_mode=True)


def test_answer_retries_malformed_json(monkeypatch):
    responses = iter(["not json", '{"answerable": true, "answer": "25 NIS"}'])
    monkeypatch.setattr(llm, "_chat", lambda messages, json_mode: next(responses))
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)

    result = llm.answer_question("price?", [])
    assert result.answer == "25 NIS"
    assert result.source_ids == []


def test_rate_limit_is_retried(monkeypatch):
    calls = 0

    def fake_urlopen(request, timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise urllib.error.HTTPError(
                "https://example.test", 429, "Too Many Requests", None, io.BytesIO(b"rate limited")
            )
        payload = {"choices": [{"message": {"content": "ok"}}]}
        return FakeResponse(payload)

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return json.dumps(self.payload).encode("utf-8")

    monkeypatch.setattr(llm, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)

    assert llm._chat([{"role": "user", "content": "hi"}], json_mode=False) == "ok"
    assert calls == 2


def test_rate_limit_eventually_reports_failure(monkeypatch):
    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            "https://example.test", 429, "Too Many Requests", None, io.BytesIO(b"rate limited")
        )

    monkeypatch.setattr(llm, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)

    with pytest.raises(RuntimeError, match="HTTP 429"):
        llm._chat([{"role": "user", "content": "hi"}], json_mode=False)
