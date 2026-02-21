# LangChain RAG – Qdrant + Azure OpenAI (CLI + Streaming API + Web UI)

This project is a practical Retrieval-Augmented Generation (RAG) setup using:

- Qdrant as the vector store
- Azure OpenAI for embeddings and chat LLM
- LangChain for chains, memory, and retrievers
- FastAPI for a stateless streaming API (Server-Sent Events)
- A lightweight ChatGPT-like HTML+JS client served from the same origin

It supports multi-turn conversations with a persisted session history, context-grounded answers, and LLM fallback when no relevant documents are found.

## Architecture

- Data Ingest (`create_database.py`)
  - Loads documents (e.g., `data/FCAE_INFO.xlsx`), splits them into chunks, embeds them with Azure OpenAI embeddings, and writes vectors into a Qdrant collection.

- Conversational Retrieval (CLI) (`query_session.py`)
  - Uses `ConversationalRetrievalChain` with `ConversationSummaryMemory` to keep turn-by-turn summaries compact.
  - Retrieval uses a similarity score threshold. If nothing relevant is found, the system falls back to the chat LLM (“model knowledge”).
  - Every turn (user + assistant) is persisted to `sessions/<session_id>.json` and can be resumed later.

- Stateless Streaming API (`api_server.py`)
  - Rebuilds memory from `sessions/<session_id>.json` on every request (stateless), summarizes history for the condense step, retrieves context, and streams tokens back via SSE.
  - Serves `chat.html` at `/` so the UI is same-origin and avoids CORS issues.

- Web UI (`chat.html`)
  - ChatGPT-like interface that streams tokens live.
  - Renders Markdown answers with fenced code blocks and syntax highlighting (Highlight.js).

## Key Libraries

- `langchain`, `langchain-openai`, `langchain-qdrant`
- `qdrant-client`
- `fastapi`, `uvicorn`
- `python-dotenv`
- `highlight.js` (via CDN in the HTML)

## How It Works

1. Query condensation
   - The user’s message and the conversation summary are used to create a standalone question for retrieval.

2. Retrieval
   - The query is embedded via Azure OpenAI and searched in Qdrant with a score threshold (default 0.7). Top-`k` documents are returned.

3. Answering
   - If documents are found, the system prompts the LLM with a QA template that instructs it to answer only from the given context and to format responses in Markdown (code blocks included).
   - If no documents pass the threshold, it falls back to answering with the LLM using model knowledge.

4. Persistence
   - Each turn is saved to `sessions/<session_id>.json`. The CLI keeps memory in-process during a run; the API restores memory from the JSON each request (stateless).

## Environment Variables

You can use `.env_chat`, `.env_embed`, and/or `.env` to supply keys. Typical settings:

- Qdrant
  - `QDRANT_CLUSTER_ENDPOINT` (e.g., `https://<cluster>.qdrant.io:6333`)
  - `QDRANT_API_KEY`

- Azure OpenAI (Chat)
  - `AZURE_OPENAI_API_KEY`
  - `AZURE_OPENAI_ENDPOINT`
  - `AZURE_OPENAI_API_VERSION` (or `OPENAI_API_VERSION`)
  - The code uses `AzureChatOpenAI(model="gpt-5")` and relies on your environment to map to a valid deployment.

- Azure OpenAI (Embeddings)
  - `AZURE_OPENAI_API_KEY_EMBEDDINGS`
  - Embeddings are configured to use `text-embedding-ada-002` at `https://aif-zeu2-rd-dev.cognitiveservices.azure.com` with API version `2023-05-15`.

- CORS (API)
  - `CORS_ORIGINS` (comma-separated list; defaults to `*` for dev)

## Install

1) Install dependencies:

```
pip install -r requirements.txt
```

2) (Optional for Markdown docs)

```
pip install "unstructured[md]"
```

> Note: If you encounter issues with `onnxruntime` on macOS, consider installing via `conda install onnxruntime -c conda-forge` first.

## Create the Vector DB

Ingest and embed your documents into Qdrant:

```
python create_database.py
```

Configure `create_database.py` to point at your data folder and ensure Qdrant and Azure env vars are set.

## CLI: Interactive Session

Start a multi-turn session that prints answers, sources, and context, and persists history:

```
python query_session.py --session my-thread
```

Options:

- `--collection <name>`: Qdrant collection (default `langchain_rag_tutorial`)
- `-k <int>`: retrieved chunks per turn (default 3)
- `--env <path>`: load env file (prefers `.env_chat` if present)

Commands during chat: `/history` to print all turns, `/clear` to reset session, `/exit` to quit.

## API: Stateless Streaming (SSE)

Run the server:

```
uvicorn api_server:app --reload
```

Open the web UI (same-origin):

```
http://localhost:8000/
```

The UI will stream tokens, show sources, and optionally the context. It highlights fenced code blocks.

You can also call the SSE endpoint directly:

```
curl -N "http://localhost:8000/chat/stream?session_id=my-thread&question=write%20hello%20world%20example%20in%20python&k=3&return_context=true"
```

Response events:

- `context` — metadata about sources and, if requested, the context text
- `token` — streaming partial tokens
- `final` — final answer with metadata

## Costs & Tuning

RAG costs more than a single LLM call because it includes:

- A condense step (LLM) for follow-ups
- A query embedding for retrieval
- Larger prompts due to retrieved context

Tuning options:

- Reduce `k` and chunk sizes
- Increase the similarity threshold to avoid weak context
- Use a smaller model for condense
- Keep only the last N turns or use a running summary (enabled via `ConversationSummaryMemory`)

## Troubleshooting

- Azure 404 “Resource not found”
  - Ensure your Azure chat deployment name and endpoint are correct and mapped to the `gpt-5` model in your resource.

- CORS or streaming issues
  - Use the same-origin web UI at `/` or set `CORS_ORIGINS`.
  - SSE works best over `GET`. This project exposes both GET and POST variants; the UI uses GET.

## File Guide

- API: `api_server.py`
- CLI Session: `query_session.py`
- Data Ingest: `create_database.py`
- Web UI: `chat.html`
- Session Store: `sessions/<session_id>.json`


### NOTES
This application was vibe-coded by AI 100%