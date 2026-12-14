# Ask the Documents: Tavor Trail Gear help-centre assistant

A small FastAPI service that answers shoppers' questions in **English or Hebrew**
using only the store's 12 help-centre documents (6 EN, 6 HE), and shows the
passages the answer came from. If the documents don't contain the answer it says
so instead of guessing.

## Setup and run

Python 3.10+ is required; the project was tested with Python 3.12. The embedding
model runs locally on CPU. The answer model is called through any OpenAI-compatible
chat API.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env                 # add your OpenAI-compatible API key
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
cp .env.example .env          # add your OpenAI-compatible API key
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
- **LLM:** An OpenAI-compatible chat API, configurable through environment
  variables. The model returns JSON containing `answerable`, `answer`, and
  `source_ids`, and Pydantic validates the result. Provider details are confined
  to `app/llm.py`.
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

- Cross-language retrieval depends on the answer LLM, so each request currently
  makes two model calls: query translation and grounded answer generation. If
  translation fails, retrieval falls back to the original query rather than
  returning an error.
- Very short or vague questions can retrieve the wrong synonym. In the extended
  evaluation, `deposit?` sometimes translates to `הפקדה` instead of the document's
  `פיקדון`, so the expected rental section is missed. The system refuses instead
  of guessing, but it does not answer that case correctly.
- A response can cite multiple chunks from the same document. The API enforces the
  five-source limit, but does not deduplicate sources by document name.
- `MIN_SCORE=0` deliberately leaves answerability to the LLM. The near-miss product
  questions prove that a cosine threshold cannot reliably distinguish "mentions the
  product" from "states the requested price."
- Local models are configurable through an OpenAI-compatible endpoint, but smaller
  models are less reliable at preserving the JSON schema and refusing unsupported
  questions.
- Hosted APIs add availability and usage limits. The project therefore keeps the
  document embeddings, chunking, and vector search entirely local.
- The index is stored on disk and must be rebuilt after changing `data/`, chunk size,
  or the embedding model with `python -m app.ingest`.

## Decision log

1. **Separate retrieval lanes for English and Hebrew.** A single multilingual query did not consistently retrieve relevant documents across both languages. After experimenting with translated queries and vector averaging, I settled on two independent retrieval lanes with alternating results to prevent one language from dominating the candidate pool.

2. **LLM-based answerability instead of similarity thresholds.** Similarity scores measure relevance, not whether a passage contains the requested fact. I chose to let the LLM verify the retrieved evidence before answering, allowing the assistant to refuse unsupported questions rather than guess.

3. **Provider-independent LLM integration.** I replaced the provider-specific Gemini SDK with a standard OpenAI-compatible HTTP client. Model, API URL, and credentials are configurable through environment variables, making the application easier to switch between compatible providers.

4. **Heading-aware chunking.** Instead of arbitrary fixed-size text splitting, I followed the Markdown heading hierarchy and preserved parent headings in each chunk. This keeps facts connected to their relevant policies, categories, and conditions.

5. **Local embeddings and lightweight vector search.** I chose `intfloat/multilingual-e5-base` for local English–Hebrew semantic search. For retrieval, I used NumPy cosine similarity instead of FAISS, Chroma, Qdrant, or LlamaIndex. With only 90 chunks, exhaustive vector comparison is sufficient without additional infrastructure or dependencies.

6. **Layered evaluation.** I separated API, chunking, retrieval, and end-to-end tests to identify problems at different stages. An additional evaluation set covers cross-language questions, conditional facts, unsupported answers, vague queries, and prompt injection.

**What I tried that did not work.**

- **Multilingual retrieval:** Initially, I relied on a single query vector, assuming the multilingual embedding model would retrieve relevant English and Hebrew passages equally well. However, Hebrew questions sometimes failed to retrieve answers stored in English documents. I experimented with translated queries, combining query vectors, and increasing the candidate pool. These approaches improved retrieval but did not fully solve the ranking imbalance. Eventually, I implemented two separate retrieval lanes that alternate between the original and translated queries, ensuring both languages get a fair chance to contribute relevant passages.

- **LLM provider integration:** I initially used Google's Gemini SDK, but encountered a model retirement issue and later free-tier API quota exhaustion during extended evaluation. I replaced the provider-specific integration with a standard OpenAI-compatible HTTP client. This made the LLM configuration independent of a particular provider and easier to switch in the future.

- **Windows encoding:** During evaluation, Hebrew answers caused a Unicode encoding error in Windows PowerShell, even though the API response itself was correct. I fixed this by explicitly configuring UTF-8 output and file reading in the evaluation script.


## Time spent

About 5 hours in 1 day, including environment setup, chunking and retrieval debugging,
evaluation, hardening, documentation, etc.
