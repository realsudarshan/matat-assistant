import re

_HEBREW = re.compile(r"[\u0590-\u05FF]")
_LETTER = re.compile(r"[A-Za-z\u0590-\u05FF]")


def detect_language(text: str) -> str:
    """Return 'he' if most letters are Hebrew, else 'en'."""
    letters = _LETTER.findall(text)
    if not letters:
        return "en"
    hebrew = len(_HEBREW.findall(text))
    return "he" if hebrew / len(letters) > 0.5 else "en"
