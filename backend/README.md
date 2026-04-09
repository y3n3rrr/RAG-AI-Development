# rag-app backend

This backend now runs as a local-document RAG API.

## What makes it RAG

- Files are loaded from `backend/docs/`
- Files are split into chunks
- Chunks are embedded with OpenAI embeddings
- A local FAISS vector index retrieves relevant chunks
- The chat model answers using only the retrieved context

## Setup

Copy `.env.example` to `.env` and set:

- `OPENAI_API_KEY`

The old web-search tool keys are no longer required for the main `/search` flow.

## Add your knowledge base

Place your local documents inside `backend/docs/`.

Supported file types:

- `.md`
- `.txt`
- `.rst`

## Docker

Build and run:

```bash
docker build -t ragimage .
docker run --name ragcontainer -p 80:80 ragimage
```

If you run in detached mode and it fails, inspect logs:

```bash
docker ps -a
docker logs [container-id]
```

## Interactive Documentation

With the instance running, navigate to:

- http://127.0.0.1/docs
- http://127.0.0.1/redoc
