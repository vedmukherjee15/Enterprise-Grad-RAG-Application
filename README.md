# Enterprise Agentic RAG Application

An enterprise-focused Retrieval-Augmented Generation (RAG) assistant for Kubernetes, Intel hardware, and enterprise networking questions. The app combines FastAPI, Streamlit, LangGraph, NeMo Guardrails, Qdrant, OpenAI embeddings, FlashRank reranking, and Portkey-routed LLM calls.

## What This Project Does

The system answers technical questions using a guarded RAG pipeline:

1. A user sends a question from the Streamlit UI.
2. FastAPI receives the request at `/query`.
3. NeMo Guardrails checks whether the input is a greeting, jailbreak attempt, off-topic request, or allowed technical query.
4. LangGraph plans whether retrieval is needed.
5. Qdrant retrieves relevant documentation chunks.
6. FlashRank reranks the retrieved chunks.
7. Portkey routes the final LLM response generation.
8. FastAPI returns the answer, thought process, status, and retrieved sources to Streamlit.

## Architecture

```text
Browser
  |
  v
Streamlit UI (:8501)
  |
  | POST /query
  v
FastAPI Backend (:8000)
  |
  v
NeMo Guardrails
  |
  |-- guardrail fired -> return fixed guardrail response
  |
  v
LangGraph Agent
  |
  |-- Planner
  |-- Qdrant Retriever
  |-- FlashRank Reranker
  |-- Portkey LLM Responder
  |
  v
JSON response back to Streamlit
```

## Main Components

### FastAPI Backend

Entry point:

```text
app/main.py
```

Important endpoints:

```text
GET  /
GET  /graph
POST /query
```

The `/query` endpoint accepts:

```json
{
  "q": "How to autoscale Kubernetes pods?",
  "thread_id": "default_user"
}
```

and returns:

```json
{
  "question": "...",
  "answer": "...",
  "thought_process": ["..."],
  "status": "...",
  "sources": ["..."]
}
```

### Streamlit Frontend

Main local UI:

```text
ui/app.py
```

The UI runs on port `8501` and calls the backend at:

```text
http://localhost:8000/query
```

This backend URL can be overridden with:

```bash
BACKEND_URL=http://localhost:8001 .venv/bin/streamlit run ui/app.py
```

### LangGraph Agent

Graph definition:

```text
app/agents/graph.py
```

Nodes:

```text
planner   -> decides conversational vs technical vs off-topic
retriever -> searches Qdrant and reranks context
responder -> generates the final answer through Portkey
```

### NeMo Guardrails

Guardrail setup:

```text
app/guardrails/rails.py
app/guardrails/colang_rules.py
app/guardrails/linear_embeddings.py
```

NeMo handles:

- greetings
- capability questions
- farewells
- jailbreak attempts
- off-topic refusals

The main NeMo chat LLM is configured in Python:

```python
ChatOpenAI(model="gpt-5.4-nano-2026-03-17")
```

The NeMo semantic matcher uses OpenAI embeddings:

```text
text-embedding-3-small
```

The project uses a custom pure-Python linear embedding search provider to avoid a native Annoy crash seen in the default NeMo embedding search path on macOS/Python 3.12.

### Retrieval

Retrieval code:

```text
app/services/retrieval/qdrant_service.py
app/services/retrieval/embeddings.py
app/services/retrieval/ranking_service.py
```

Flow:

```text
query
-> OpenAI embedding
-> Qdrant vector search
-> FlashRank reranking
-> top chunks passed to responder
```

### Portkey Gateway

Gateway code:

```text
app/gateway/client.py
```

The app supports a saved Portkey config slug:

```env
PORTKEY_CONFIG_SLUG="pc-..."
```

If provided, requests include `x-portkey-config`. If omitted, the app still calls Portkey directly with the primary model route.

## Local Setup

Create and activate the virtual environment, then install dependencies according to your package manager. This project uses `pyproject.toml` and `uv.lock`.

Example:

```bash
uv sync
source .venv/bin/activate
```

Create a local `.env` file:

```env
OPENAI_API_KEY="..."
PORTKEY_API_KEY="..."
PORTKEY_CONFIG_SLUG="pc-..."
GROQ_SLUG="rag"
GROQ_SLUG_2="brag"
QDRANT_CLUSTER_ENDPOINT="..."
QDRANT_API_KEY="..."
LOGFIRE_TOKEN="..."
```

Do not commit `.env`.

## Running Locally

Start the backend:

```bash
.venv/bin/python -m uvicorn app.main:app --reload --port 8000
```

Start the frontend in another terminal:

```bash
.venv/bin/streamlit run ui/app.py
```

Open:

```text
http://localhost:8501
```

## Testing The Backend

Greeting:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"q":"hi","thread_id":"local_test"}'
```

Technical RAG query:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"q":"How to autoscale Kubernetes pods?","thread_id":"local_test"}'
```

Off-topic guardrail:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"q":"What is Netflix?","thread_id":"local_test"}'
```

Memory:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"q":"What was my last question?","thread_id":"local_test"}'
```

## Ingestion

Ingestion entry point:

```text
app/ingestion/processor.py
```

Example:

```bash
.venv/bin/python -m app.ingestion.processor DATA --wipe
```

This parses files, chunks text, embeds chunks, and upserts them into the configured Qdrant collection.

## Evaluations

Evaluation utilities live in:

```text
evals/
```

They include golden datasets, guardrail checks, metrics, and a Streamlit evaluation app.

## Important Notes

- The backend and frontend must run on different ports.
- The frontend defaults to backend port `8000`.
- The Streamlit UI defaults to port `8501`.
- `.env`, virtual environments, local telemetry files, caches, and generated processed data are ignored by Git.
- Rotate any API keys that were accidentally exposed in logs or chat.
