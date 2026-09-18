# AI Developer Documentation Assistant

A Retrieval-Augmented Generation (RAG) app that lets you ask natural-language
questions about your own PDF documentation. It retrieves the most relevant
chunks with semantic search (FAISS + Sentence Transformers) and generates a
grounded, source-cited answer with Google Gemini.

Three ways to use it: a **terminal CLI**, a **FastAPI REST API**, or a
**Streamlit web chat UI** — all built on the same core engine.

---

## What's in this version

**Retrieval quality**
- **Hybrid search**: BM25 (lexical) + FAISS (semantic), fused with
  Reciprocal Rank Fusion — catches both exact matches (error codes, config
  keys, acronyms) and paraphrases/synonyms that pure vector search misses.
- **Cross-encoder reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) on
  the fused candidates, scoring the actual query-document pair instead of
  comparing independently embedded vectors.
- Per-document filtering — restrict retrieval to specific PDFs.
- `eval/evaluate.py` — a retrieval-quality harness (Hit Rate@k, MRR) against
  a small labeled question set, so you can measure the effect of changing
  chunk size, `k`, or the reranker instead of guessing.

**Production readiness**
- **Streaming** responses (SSE from the API, token-by-token in the CLI and
  Streamlit UI) instead of waiting for the full generation.
- **Response caching** (TTL cache, keyed on question + history + doc filter)
  so repeated questions don't re-hit the LLM.
- **Optional API-key auth** on the FastAPI endpoints (`API_KEY` env var).
- **Monitoring**: structured request logging + a Prometheus `/metrics`
  endpoint (request counts, latency histograms).
- `docker-compose.yml` running the API and Streamlit UI together.

**Architecture / cleanup**
- Removed `rebuild_faiss.py` — it was a second, disconnected ingestion path
  (manual pickle + hardcoded filename) that didn't match the FAISS index
  the query script actually loaded. `src/ingest.py` is the single source of
  truth for building the index, and now also persists the BM25 corpus and a
  manifest of ingested filenames.
- Reusable core (`src/rag.py`, `src/retrieval.py`) shared by the CLI, API,
  Streamlit app, and eval harness, instead of duplicating chain setup.
- Answers return **source citations** (filename + page + snippet).
- Centralized config in `src/config.py`; ingestion no longer requires a
  Gemini API key (only querying does).
- Removed the blanket `safety_settings: BLOCK_NONE` override across every
  Gemini safety category — see `src/rag.py` for the reasoning.
- `Dockerfile`, pinned `requirements.txt`, `.env.example`, smoke tests.

---

## Project Structure

```
rag-pdf/
├── data/                   # put your PDFs here
├── index/                  # generated FAISS + BM25 index (not committed)
├── src/
│   ├── config.py           # env vars, defaults, validation
│   ├── ingest.py           # builds the FAISS + BM25 index from data/
│   ├── retrieval.py        # hybrid search (BM25+FAISS, RRF) + reranking
│   ├── rag.py               # prompt + Gemini call + streaming + caching
│   ├── cli.py                # terminal chat (streaming)
│   └── api.py                # FastAPI app (streaming, auth, metrics)
├── streamlit_app.py        # web chat UI (streaming, doc filtering)
├── eval/
│   ├── evaluate.py         # retrieval quality harness (Hit Rate@k, MRR)
│   └── qa_set.example.json
├── tests/
│   ├── test_ingest.py
│   └── test_retrieval.py
├── requirements.txt
├── .env.example
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## Architecture

```
                         PDF Documents
                               │
                               ▼
                    PyPDFDirectoryLoader
                               │
                               ▼
                RecursiveCharacterTextSplitter
                               │
                 ┌─────────────┴─────────────┐
                 ▼                           ▼
     Sentence-Transformer Embeds        Chunk corpus
                 │                           │
                 ▼                           ▼
         FAISS Vector Store            BM25 Index
                 │                           │
                 └─────────────┬─────────────┘
                                ▼
                  Reciprocal Rank Fusion (top fetch_k)
                                │
                                ▼
                  Cross-Encoder Reranker (top k)
                                │
                                ▼
                    Prompt + Chat History
                                │
                                ▼
                        Google Gemini (streaming)
                                │
                                ▼
                  Answer + Source Citations
                     (cached by question+history+filter)
```

---

## Setup

```bash
git clone https://github.com/parikshithgithub/rag-pdf.git
cd rag-pdf
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt

cp .env.example .env         # then edit .env and add your GOOGLE_API_KEY
```

## 1. Add your PDFs

Drop them into `data/`.

## 2. Build the index

```bash
python -m src.ingest
# optional flags: --chunk-size 1000 --chunk-overlap 150 --data-dir data --index-dir index
```

## 3. Ask questions — pick one

**Terminal:**
```bash
python -m src.cli
```

**REST API:**
```bash
uvicorn src.api:app --reload
# then:
curl -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "What is Docker Compose?"}'
```

**Web chat UI:**
```bash
streamlit run streamlit_app.py
```

---

## Configuration

All settings are read from `.env` (see `.env.example`) with sensible
defaults if omitted:

| Variable          | Default              | Purpose                          |
| ----------------- | -------------------- | --------------------------------- |
| `GOOGLE_API_KEY`  | *(required to query)* | Gemini API key                   |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2`   | Sentence-Transformers model        |
| `LLM_MODEL`       | `gemini-2.5-flash`   | Gemini model                       |
| `CHUNK_SIZE`      | `800`                | Characters per chunk               |
| `CHUNK_OVERLAP`   | `120`                | Overlap between chunks             |
| `RETRIEVER_K`     | `4`                  | Chunks retrieved per query         |
| `MIN_CHUNK_CHARS` | `150`                | Drop chunks shorter than this      |
| `API_KEY`         | *(unset = no auth)*  | Require `X-API-Key` header on the API |

---

## Evaluating retrieval quality

Copy `eval/qa_set.example.json`, fill in real questions and the filename
each answer should come from, then:

```bash
python -m eval.evaluate eval/qa_set.json
```

It reports **Hit Rate@k** (how often the right document shows up in the
top-k retrieved chunks) and **MRR** (how highly it ranks when it does).
Use this to check whether a change to chunk size, `RETRIEVER_K`, or turning
the reranker on/off actually helps, instead of eyeballing a few queries.

---

## Tests

```bash
pip install pytest
pytest
```

---

## Docker

Single container:
```bash
docker build -t rag-pdf .
docker run -p 8000:8000 --env-file .env -v $(pwd)/index:/app/index rag-pdf
```

API + Streamlit UI together:
```bash
docker compose up --build
# API:       http://localhost:8000
# Streamlit: http://localhost:8501
```

Build the index locally first (`python -m src.ingest`) so `index/` exists
before mounting it into the container(s).

---

## Tech Stack

| Category            | Technology                        |
| -------------------- | ---------------------------------- |
| Language             | Python                             |
| Framework            | LangChain                          |
| LLM                  | Google Gemini                      |
| Embeddings           | Sentence Transformers               |
| Vector Database      | FAISS                               |
| Document Processing  | PyPDF                               |
| API                  | FastAPI                             |
| UI                   | Streamlit                           |

---

## Possible next steps

- Swap FAISS for a hosted vector DB (Qdrant, pgvector) for multi-user/
  production scale and incremental (non-rebuild) ingestion
- LLM-judge evaluation of final answer quality, not just retrieval
  (`ragas` or a custom rubric), to complement `eval/evaluate.py`
- Parent-document / small-to-big retrieval: embed small chunks for
  precision, return the surrounding larger chunk for context
- Rate limiting per API key
- Async FastAPI handlers + connection pooling for concurrent load

---

## Author

**Parikshith S**

LinkedIn: <https://linkedin.com/in/parikshith-s-864808266>

GitHub: <https://github.com/parikshithgithub>
