# A chatbot powered by OpenAI & RAG 

A local-document Retrieval-Augmented Generation (RAG) application made with FastAPI, React, LangChain, FAISS, and OpenAI.

## How it works

1. Put your documents in `backend/docs/`
2. The backend loads and chunks those files
3. Chunks are embedded and indexed in a local FAISS vector store
4. On each query, the backend retrieves the most relevant chunks
5. The LLM answers from those retrieved chunks and returns cited sources

## Supported document types

- `.md`
- `.txt`
- `.rst`

## Setup

Copy `backend/.env.example` to `backend/.env` and set:

- `OPENAI_API_KEY`

## Usage

Run from the repo root:

```bash
docker compose up --build
```

Then open http://localhost:5173 and ask questions about the files in `backend/docs/`.
