import json
import time

from app.config import GEMINI_API_KEY, GEMINI_MODEL
from app.prompts import SYSTEM_PROMPT, build_user_prompt
from app.schemas import LLMAnswer


def answer_question(question: str, passages: list[dict]) -> LLMAnswer:
    """Swap this function to change LLM provider; nothing else depends on it."""
    from google import genai
    from google.genai import types

    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set")
    client = genai.Client(api_key=GEMINI_API_KEY)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0,
        response_mime_type="application/json",
        response_schema=LLMAnswer,
    )
    prompt = build_user_prompt(question, passages)

    for attempt in range(3):  # free tiers rate-limit; retry briefly
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL, contents=prompt, config=config
            )
            return LLMAnswer(**json.loads(response.text))
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
