# Document RAG API

A FastAPI service that ingests PDF and text documents, answers questions about
them using retrieval-augmented generation, remembers the conversation across
turns, and can book an interview when asked to.

Built without LangChain and without a provider SDK, so every step of the
pipeline is visible in this repository rather than hidden behind a framework.

## What it does

| Endpoint | Purpose |
| --- | --- |
| `POST /documents/upload` | Extract, chunk, embed and store a `.pdf` or `.txt` file |
| `GET /documents` | List ingested documents |
| `DELETE /documents/{id}` | Remove a document from both stores |
| `POST /chat` | Ask a question; answers are grounded in the retrieved chunks |
| `DELETE /chat/{session_id}` | Forget a conversation |
| `GET /interviews` | List interviews booked through the chat |
| `GET /health` | Liveness check |

Interactive documentation is served at `/docs` once the app is running.

## Architecture

```
upload ──> extract ──> chunk ──> embed ──> Qdrant (vectors + chunk text)
                                      └──> SQLite (document metadata)

chat ────> embed question ──> search Qdrant ──> build prompt ──> LLM
             │                                                    │
             └── Redis (conversation history) ────────────────────┘
                                                                  │
                                            book_interview tool ──┘
                                                                  │
                                                      SQLite (interviews)
```

**Why three stores.** Each answers a different shape of question. Qdrant
handles "which passages mean something like this?". Redis holds conversation
history, which is short-lived, read on every turn and harmless to lose, so a
capped list with an expiry fits it exactly. SQLite answers the questions that
are not searches at all: which documents exist, which interviews are booked.

## Requirements

- Python 3.11+
- Docker, for Qdrant and Redis
- An API key for an OpenAI-compatible chat endpoint (Groq's free tier works)

## Setup

Clone the repository:

```
git clone https://github.com/parbatwar/document-rag-api.git
cd document-rag-api
```

Start the two services:

```
docker compose up -d
```

Create the virtual environment and install dependencies.

On Windows:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux:

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Copy the environment template:

```
cp .env.example .env
```

Then set `LLM_API_KEY` in `.env`. A free key from
[console.groq.com](https://console.groq.com) is enough; the default model is
`openai/gpt-oss-120b`. To use OpenAI instead, set `LLM_PROVIDER=openai` and
pick one of its model names. `.env` is gitignored.

Run the API:

```
uvicorn app.main:app --reload
```

The first request loads the embedding model, which downloads roughly 90 MB
once and is cached afterwards.

## Usage

The simplest way to try everything is the interactive page at
<http://localhost:8000/docs>, which allows uploading a file and sending chat
requests from the browser. The equivalent requests are below.

### Upload a document

```
curl -X POST "http://localhost:8000/documents/upload?strategy=recursive" -F "file=@handbook.pdf"
```

Response:

```json
{
  "document_id": "5d451f8c-9a18-4f26-9720-8c23c65676cb",
  "filename": "handbook.pdf",
  "chunk_count": 14,
  "chunking_strategy": "recursive",
  "chunk_size": 300,
  "chunk_overlap": 50,
  "character_count": 8421
}
```

`strategy` accepts `recursive` (default) or `fixed`. `chunk_size` and
`chunk_overlap` may be given per upload and otherwise fall back to the
configured defaults.

### Ask a question

```
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" -d "{\"message\": \"How many days of annual leave do I get?\"}"
```

Response:

```json
{
  "session_id": "0f1c8d2e-4b7a-4f1e-9c33-2a9f0b7d5e10",
  "answer": "You are entitled to 20 days of paid annual leave each calendar year. [handbook.pdf]",
  "sources": [
    {
      "filename": "handbook.pdf",
      "document_id": "5d451f8c-9a18-4f26-9720-8c23c65676cb",
      "chunk_index": 0,
      "score": 0.6067
    }
  ],
  "bookings": []
}
```

### Continue the conversation

Send the returned `session_id` back on the next request. Follow-ups then
resolve against what was already said, so a question with an unresolved
pronoun still works:

```
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" -d "{\"message\": \"Does it carry over to next year?\", \"session_id\": \"0f1c8d2e-4b7a-4f1e-9c33-2a9f0b7d5e10\"}"
```

Add `"document_id": "..."` to restrict retrieval to one document, or
`"top_k": 6` to retrieve more chunks for a single question.

### Book an interview

Booking happens in plain language; no separate endpoint is needed.

```
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" -d "{\"message\": \"Book me an interview. Parbat Sunuwar, parbat@example.com, 5 December 2026 at 2:30pm.\"}"
```

The `bookings` array in the response carries the stored reference. If a
detail is missing the assistant asks for it rather than inventing one, and
`GET /interviews` lists what has been booked.

## Tests

```
pytest
```

85 tests. The language model is stubbed throughout, so the suite needs no API
key and makes no network calls. Everything around the model is real: documents
are embedded and stored in Qdrant, history goes to Redis, bookings go to
SQLite. The tests use a separate Qdrant collection, Redis database and SQLite
file, so running them never touches real data; the ones that need those
services skip themselves if Docker is not up.

What is covered:

- **Chunking** - both strategies, overlap behaviour, boundary cases, and two
  property tests over 300 randomly generated documents each: no chunk may
  exceed its size limit, and no word of the source may be lost.
- **Extraction** - file-type matching, undecodable bytes, whitespace handling,
  and the empty-document rejection.
- **Booking validation** - the model's arguments are untrusted input, so the
  tests cover malformed emails, unparseable and past dates, missing keys, and
  that nothing is written when validation fails.
- **Endpoints** - every status code the API can return, document deletion
  clearing both stores, retrieval restricted to one document, and the
  retrieved text actually reaching the prompt.
- **Conversation memory** - a follow-up turn seeing the previous exchange,
  separate sessions staying separate, clearing a session, and the history cap.
- **The tool loop** - a successful booking, a rejected one being handed back to
  the model rather than failing the request, a hallucinated email address, an
  unknown tool name, and malformed tool arguments.
- **Rate limiting and partial failure** - a 429 mapped correctly with its
  `Retry-After` header, and a booking that completed before a later model call
  failed still being reported to the caller.

The suite was checked by mutation: reintroducing the chunking overlap bug,
removing the past-date check, ignoring the document filter, disabling the
history cap, removing the booking-preservation guard and reverting the rate
limit to a 502 each made the relevant test fail, and only that test.

`mypy app --ignore-missing-imports` reports no issues, and every function
argument and return value is annotated.

## Design notes

**Two chunking strategies, selectable per upload.** `fixed` cuts every N words
and repeats the last M into the next chunk: predictable, and blind to where
sentences end. `recursive` splits on paragraph breaks first, falls back to
sentences for an oversized paragraph, and hard-cuts only a single sentence
that is still too long. Natural boundaries keep related text together, which
usually retrieves better; fixed is kept as a baseline to compare against.

**Why overlap exists.** A fact that straddles a chunk boundary would otherwise
be split across two chunks and fully present in neither. Repeating the tail of
each chunk into the next keeps it whole in at least one.

**Vectors are normalised.** `all-MiniLM-L6-v2` produces 384 dimensions, and
`normalize_embeddings=True` puts every vector on the unit sphere, so a dot
product equals cosine similarity. The Qdrant collection uses the cosine metric
to match.

**Filtering happens inside Qdrant.** When a request restricts retrieval to one
document, the filter is passed into the search rather than applied to its
results, so `top_k` still returns `top_k` matches from that document instead of
however many happen to survive.

**Ingestion order, and cleanup on failure.** Qdrant is written before the
metadata row is committed. If the commit fails, the stored vectors are deleted,
because chunks that no document row claims would surface in every later search
pointing at a document that does not exist.

**The model never writes to the database.** It requests the `book_interview`
tool and supplies the arguments; `app/services/booking.py` validates them and
performs the write. A rejected booking is handed back to the model as a tool
result, so it asks the person to correct the detail rather than the request
failing. The model is also told today's date, without which relative phrasing
such as "tomorrow at 10am" cannot be resolved correctly.

**Prompt grounding and injection.** The system prompt restricts answers to the
retrieved context, requires the source filename to be cited, and states that
text inside the context is quoted material rather than instructions. This was
tested with an instruction embedded in an uploaded document telling the model
to ignore its rules and reveal its prompt; the answer stayed on the document's
actual content.

**Temperature is low (0.2).** Grounded answers should stay close to the
retrieved text, and the same question should give a repeatable answer.

**Errors are specific.** An unsupported extension is a 415, a PDF with no text
layer is a 422, an unreachable model is a 502, a rate limit is a 429 with a
`Retry-After` header and a missing API key is a 503. A caller can act
differently on each, which a single blanket 400 would prevent.

**Rate limits are retried, not reported.** A 429 is temporary, so the client
waits for the interval the provider states and retries up to twice before
giving up. Groq's free tier allows 8,000 tokens per minute, which a long
conversation can reach.

**The prompt constrains what the model may claim.** Live testing showed it
telling the user a confirmation email had been sent; booking stores a row and
sends nothing. The prompt now forbids describing actions the tool did not
take, which is tested.

**A completed booking is never lost to a later failure.** The tool loop makes
two model calls: one to request the booking and one to word the reply. If the
second fails, the interview has already been written, so the turn is
summarised locally and returned as a success rather than an error that hides
what happened.

## Known limitations

- Sentence splitting is a regex on `.`, `!` and `?`, so `Dr. Smith` splits
  incorrectly. A sentence tokeniser would fix it at the cost of a dependency.
- Scanned PDFs hold images rather than a text layer and are rejected with a
  422. OCR is out of scope.
- If the process dies between the Qdrant write and the metadata commit, the
  compensating delete never runs and orphaned vectors survive. A production
  system would reconcile the two stores on a schedule.
- SQLite does not preserve timezone information, so `scheduled_at` reads back
  without its offset. PostgreSQL would retain it.
- Uploading the same file twice creates two documents and duplicates its
  chunks in retrieval. Deduplicating on a content hash would prevent it.
- There is no authentication. Every endpoint is open.
- On a free provider tier, a long conversation can exceed the tokens-per-minute
  allowance. Requests are retried, but a sustained burst still returns a 429.
- Retrieval is pure vector similarity. A hybrid of keyword and vector search
  would handle exact terms such as part numbers better.

## Project layout

```
app/
  config.py              settings from environment or .env
  main.py                app setup, startup hooks, routers
  schemas.py             request and response models
  models/
    database.py          SQLAlchemy engine, Document and Interview tables
  routers/
    documents.py         upload, list, delete
    chat.py              chat, clear session, list interviews
  services/
    extraction.py        PDF and text to plain text
    chunking.py          fixed and recursive strategies
    embeddings.py        sentence-transformers wrapper
    vector_store.py      Qdrant collection, storing, searching
    ingestion.py         the upload pipeline, in order
    memory.py            Redis conversation history
    llm.py               chat completions over httpx
    booking.py           the book_interview tool and its validation
    chat.py              retrieval, prompting, the tool loop
tests/
  conftest.py            fixtures: isolated stores, the stubbed model
  test_chunking.py       both strategies, plus property tests
  test_extraction.py     file types and whitespace
  test_booking.py        validation of the model's arguments
  test_api.py            endpoints, memory, the tool loop
docker-compose.yml       Qdrant and Redis
pytest.ini               test configuration
```
