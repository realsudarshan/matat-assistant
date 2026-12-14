import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from app.config import MIN_SCORE, TOP_K
from app.llm import answer_question, translate_to_language
from app.prompts import NO_ANSWER
from app.retrieval import Retriever
from app.schemas import AskRequest, AskResponse, Source
from app.text_utils import detect_language

log = logging.getLogger("assistant")
state: dict = {}
STATIC_DIR = Path(__file__).parent / "static"
MAX_SOURCES = 5


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["retriever"] = Retriever()
    yield


app = FastAPI(title="Ask the Documents", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(state["retriever"].chunks)}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    question = req.question.strip()
    lang = detect_language(question)
    queries = [question]
    target_language = "en" if lang == "he" else "he"

    # The store's facts may be documented in the other language. Adding a translation
    # gives both language versions a chance to contribute retrieval candidates.
    try:
        translated = translate_to_language(question, target_language)
        if translated and translated != question:
            queries.append(translated)
    except Exception:
        log.exception("Query translation failed; searching the original query only")

    hits = state["retriever"].search_many(queries, TOP_K)

    # Nothing relevant retrieved: refuse without calling the LLM.
    if not hits or hits[0]["score"] < MIN_SCORE:
        return AskResponse(answer=NO_ANSWER[lang], answerable=False, sources=[])

    try:
        result = answer_question(question, hits)
    except Exception:
        log.exception("LLM call failed")
        raise HTTPException(status_code=502, detail="Language model unavailable")

    if not result.answerable:
        return AskResponse(
            answer=result.answer.strip() or NO_ANSWER[lang], answerable=False, sources=[]
        )

    # Sources = passages the model says it used, best-ranked first.
    # `hits` is already ordered by similarity, so sorting the ids keeps best first.
    cited = sorted({i for i in result.source_ids if 1 <= i <= len(hits)})
    used = [hits[i - 1] for i in cited] or hits[:3]  # fall back if no valid citation
    return AskResponse(
        answer=result.answer.strip(),
        answerable=True,
        sources=[Source(document=h["document"], passage=h["text"]) for h in used[:MAX_SOURCES]],
    )
