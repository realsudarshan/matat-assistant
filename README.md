# Ask the Documents: Tavor Trail Gear help-centre assistant

A small FastAPI service that answers shoppers' questions in **English or Hebrew**
using only the store's 12 help-centre documents (6 EN, 6 HE), and shows the
passages the answer came from. If the documents don't contain the answer it says
so instead of guessing.

## Setup and run

Python 3.10+ is required; the project was tested with Python 3.12. The embedding
model runs locally on CPU. The answer model is called through a free MixRoute
API key.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env                 # paste your MixRoute key into LLM_API_KEY
python -m app.ingest         # first run downloads the embedding model
uvicorn app.main:app --port 8000
```

With the server running, open <http://localhost:8000> for the chat UI, or test
the API from another PowerShell window:

```powershell
$body = @{question = 'How much does standard delivery cost?'} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/ask -Method Post `
  -ContentType 'application/json; charset=utf-8' `
  -Body ([System.Text.Encoding]::UTF8.GetBytes($body))
```

### Linux and macOS bash

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # paste your MixRoute key into LLM_API_KEY
python -m app.ingest          # first run downloads the embedding model
uvicorn app.main:app --port 8000
```

```bash
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How much does standard delivery cost?"}'
```

Response shape:

```json
{
  "answer": "...",
  "answerable": true,
  "sources": [{"document": "...", "passage": "..."}]
}
```

Tests that need no embedding model or API key:

```bash
pytest tests/test_api.py tests/test_chunking.py tests/test_llm.py
```

Full test suite (needs the index):

```bash
pytest
```

Evaluation (needs the index and `LLM_API_KEY`):

```bash
python -m scripts.eval
python -m scripts.eval eval/extra_questions.json
```

## Design

- **Embeddings:** `intfloat/multilingual-e5-base`, run locally. The model places
  English and Hebrew text in one vector space, is free to run on CPU, and avoids
  sending customer documents to a second external service.
- **Vector store:** plain NumPy cosine search over 90 chunks. A vector database
  would add installation and configuration work without improving search at this
  corpus size.
- **LLM:** MixRoute `gpt-5-mini` through an OpenAI-compatible chat endpoint. The
  model returns JSON containing `answerable`, `answer`, and `source_ids`, and
  Pydantic validates the result. Provider details are confined to `app/llm.py`.
- **Chunking:** split by heading hierarchy, keeping a section whole when it fits
  (800 characters) and splitting on the next heading level otherwise. Every chunk
  starts with its heading path, for example `Shipping Policy > Delivery inside
  Israel > Standard delivery`. The breadcrumb keeps a short section such as
  "Standard delivery" tied to its parent context.
- **Retrieval:** the original question is translated into the store's other
  language with the same LLM. Both query versions are searched in separate lanes
  and candidates are taken alternately, preventing Hebrew chunks from
  crowding out English facts (and vice versa). Eight candidates are shown to the
  answer model; no more than five cited passages are returned.
- **Not-in-the-documents handling:** `MIN_SCORE` is 0 because a similarity score
  cannot reliably distinguish a topic mention from the requested fact. The
  answer model must set `answerable=false` when the retrieved passages do not
  explicitly state the fact; invalid or negative citation IDs are discarded.

## Results

The table below is the real output from `python -m scripts.eval`.

| # | Question | Expected | System answer | Correct? |
|---|---|---|---|---|
| q1 | How much does standard delivery cost, and from what order value is it free? | 25 NIS; free above 349 NIS | Standard delivery costs 25 NIS and is free for orders above 349 NIS. | Yes |
| q2 | I am a Summit Club member. How many days do I have to return an item? | 30 days from delivery | As a Summit Club member you have 30 days from the delivery date to return an item. | Yes |
| q3 | What are the opening hours of the Be'er Sheva branch on a Tuesday? | 9:30 to 19:00 | ביום שלישי הסניף בבאר שבע פתוח 9:30 עד 19:00. | Yes |
| q4 | How much does it cost to rent a two-person tent per day, and what is the minimum rental period? | 60 NIS per day; minimum 2 days | אוהל זוגי עולה 60 ₪ ליום; תקופת ההשכרה המינימלית היא 2 ימים. | Yes |
| q5 | How much does it cost to replace a zipper at the repair lab? | 90 NIS from the Hebrew repair-lab document | Replacing a zipper costs 90 NIS. | Yes |
| q6 | What is the purchase price of the Ridgeline Aravah 2 tent? | Not in the documents; refuse | The help-centre documents do not state the purchase price of the Ridgeline Aravah 2 tent. | Yes |

Base score: **6/6**.

`python -m scripts.eval eval/extra_questions.json` scores **15/16**. All
unanswerable, prompt-injection, conditional, and cross-language checks pass. The
single failure is the deliberately ambiguous single-word question `deposit?`:
its English→Hebrew translation sometimes selects a word that does not retrieve
the `פיקדון` rental-deposit section.

## Limitations

- Cross-language retrieval depends on an LLM translation call, so every request
  currently makes two model calls: translation plus answer. If translation fails,
  retrieval falls back to the original query instead of failing the request.
- Very short, ambiguous queries can retrieve the wrong synonym. The extended
  evaluation records one such failure (`deposit?`); the system refuses rather than
  guessing, but the expected source is not surfaced.
- A single answer-model request can cite multiple chunks from the same document.
  The five-source limit is enforced, but passages are not deduplicated by
  document.
- `MIN_SCORE=0` intentionally lets every retrieved passage through to the model,
  so answer refusal is handled by the prompt and response schema rather than by a
  similarity threshold.
- The index is local and must be rebuilt after changing `data/`, chunk size, or
  the embedding model: `python -m app.ingest`.

## Decision log
TODO (write in your own words): three decisions, and one thing you tried that did not work.

## Time spent
TODO hours
