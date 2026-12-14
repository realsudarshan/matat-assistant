from pydantic import BaseModel, ConfigDict, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(max_length=1000)

    @field_validator("question")
    @classmethod
    def question_must_have_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must contain text")
        return stripped


class Source(BaseModel):
    document: str
    passage: str


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    sources: list[Source]


class LLMAnswer(BaseModel):
    """Structured output we ask the LLM for."""

    # Ignore harmless extra keys returned by an OpenAI-compatible provider.
    model_config = ConfigDict(extra="ignore")

    answerable: bool
    answer: str = Field(min_length=1)
    source_ids: list[int] = []
