from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class Source(BaseModel):
    document: str
    passage: str


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    sources: list[Source]


class LLMAnswer(BaseModel):
    """Structured output we ask the LLM for."""

    answerable: bool
    answer: str
    source_ids: list[int]
