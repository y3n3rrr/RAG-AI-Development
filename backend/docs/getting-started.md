# Local RAG Starter Document

This repository now supports local document retrieval-augmented generation.

How it works:

1. Files inside `backend/docs/` are loaded at query time.
2. The backend splits each document into chunks.
3. OpenAI embeddings are created for those chunks.
4. A local FAISS vector index retrieves the most relevant chunks for the user query.
5. The LLM answers using only the retrieved chunks and cites the source files.

You can replace this file with your own knowledge base documents.

Recommended file types:

- Markdown (`.md`)
- Plain text (`.txt`)
- reStructuredText (`.rst`)

Example questions:

- "How does the local RAG flow work?"
- "Where should I add my documents?"
- "What file types are supported?"
