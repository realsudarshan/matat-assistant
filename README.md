# Ask the Documents: Tavor Trail Gear help-centre assistant

A small FastAPI service that answers shoppers' questions in **English or Hebrew**
using only the store's 12 help-centre documents (6 EN, 6 HE), and shows the
passages the answer came from. If the documents don't contain the answer it says
so instead of guessing.

## Setup and run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then put your free Gemini key in .env
python -m app.ingest            # chunk + embed the documents (first run downloads the embedding model)
uvicorn app.main:app            # chat UI at http://localhost:8000
```
```bash
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How much does standard delivery cost?"}'
```
Response: `{"answer": "...", "answerable": true, "sources": [{"document": "...", "passage": "..."}]}`

Tests: `pytest` (API and chunking tests need no model or key).
Evaluation: `python -m scripts.eval` (needs the index and a key).

## Design
- **Embeddings:** `intfloat/multilingual-e5-base`, run locally. TODO: why (multilingual, one shared vector space for EN/HE, free, CPU-friendly).
- **Vector store:** TODO (plain numpy cosine search over ~90 chunks; why a vector DB isn't needed).
- **LLM:** Gemini free tier, structured JSON output (`answerable`, `answer`, `source_ids`). TODO: why.
- **Chunking:** split by heading hierarchy, keeping a section whole when it fits (800 chars) and splitting on the next heading level otherwise. Every chunk starts with its heading path (e.g. `Shipping Policy > Delivery inside Israel > Standard delivery`). TODO: why.
- **Not-in-the-documents handling:** TODO (prompt rule + `MIN_SCORE`).

## Results
TODO: fill from `python -m scripts.eval`.

| # | Question | Expected | System answer | Correct? |
|---|---|---|---|---|

## Decision log
TODO (write in your own words): three decisions, and one thing you tried that did not work.

## Limitations
TODO

## Time spent
TODO hours
