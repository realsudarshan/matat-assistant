"""Call the configured OpenAI-compatible chat API."""

import json
import time
import urllib.error
import urllib.request

from app.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_TIMEOUT_SECONDS
from app.prompts import SYSTEM_PROMPT, TRANSLATION_SYSTEM_PROMPTS, build_user_prompt
from app.schemas import LLMAnswer


def _chat(messages: list[dict], json_mode: bool) -> str:
    """Send one chat request and return the assistant's message text."""
    if not LLM_API_KEY:
        raise RuntimeError("LLM_API_KEY is not set")

    endpoint = LLM_BASE_URL.rstrip("/") + "/chat/completions"
    payload = {"model": LLM_MODEL, "messages": messages}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_error: Exception | None = None

    for attempt in range(3):
        request = urllib.request.Request(
            endpoint,
            data=body,
            headers={
                "Authorization": f"Bearer {LLM_API_KEY}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=LLM_TIMEOUT_SECONDS) as response:
                return json.load(response)["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            last_error = RuntimeError(f"LLM request failed with HTTP {exc.code}: {detail}")
            if exc.code not in {408, 429, 500, 502, 503, 504}:
                raise last_error from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            last_error = exc

        if attempt < 2:
            time.sleep(2**attempt)

    raise last_error or RuntimeError("LLM request failed")


def answer_question(question: str, passages: list[dict]) -> LLMAnswer:
    """Ask for a structured answer; only this module depends on the provider."""
    last_error: Exception | None = None
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, passages)},
    ]

    for attempt in range(3):
        try:
            content = _chat(messages, json_mode=True)
            return LLMAnswer(**json.loads(content))
        except ValueError as exc:  # malformed JSON or schema mismatch
            last_error = exc
            if attempt < 2:
                time.sleep(2**attempt)

    raise last_error or RuntimeError("LLM returned an invalid answer")


def translate_to_language(text: str, language: str) -> str:
    """Translate a query between English and Hebrew to improve cross-language retrieval."""
    system_prompt = TRANSLATION_SYSTEM_PROMPTS.get(language)
    if not system_prompt:
        return ""
    content = _chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        json_mode=False,
    )
    return content.strip().splitlines()[0].strip() if content.strip() else ""
