import asyncio
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

RAG_PROMPT = """You are a grounded research assistant answering questions about a local document collection.

Use only the retrieved context below. If the answer is not present in the context, say that the local documents do not provide enough information.
Always cite the sources you used in a short `Sources` section using the provided source labels.
Format the answer in Markdown.
"""

SUPPORTED_SUFFIXES = {".md", ".txt", ".rst"}


def _load_env() -> None:
    app_dir = Path(__file__).resolve().parent
    env_candidates = [app_dir / ".env", app_dir.parent / ".env"]
    for env_path in env_candidates:
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)


def _docs_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "docs"


def _load_local_documents() -> list[Document]:
    docs_dir = _docs_dir()
    if not docs_dir.exists():
        raise ValueError(
            f"Local docs directory was not found at `{docs_dir}`. Add files under `backend/docs`."
        )

    documents: list[Document] = []
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue

        text = path.read_text(encoding="utf-8")
        if not text.strip():
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(path.relative_to(docs_dir)).replace("\\", "/"),
                },
            )
        )

    if not documents:
        supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise ValueError(
            f"No local documents found in `{docs_dir}`. Add one or more {supported} files."
        )

    return documents


@lru_cache(maxsize=1)
def get_vector_store() -> FAISS:
    _load_env()
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY is not set or empty")

    documents = _load_local_documents()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documents)
    embeddings = OpenAIEmbeddings(api_key=openai_api_key)
    return FAISS.from_documents(chunks, embeddings)


@lru_cache(maxsize=1)
def get_chat_model() -> ChatOpenAI:
    _load_env()
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY is not set or empty")
    return ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=openai_api_key)


def _format_context(documents: list[Document]) -> str:
    formatted_chunks = []
    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "unknown")
        formatted_chunks.append(
            f"[Source {index}: {source}]\n{document.page_content}"
        )
    return "\n\n".join(formatted_chunks)


def _serialize_sources(documents: list[Document]) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for document in documents:
        source = str(document.metadata.get("source", "unknown"))
        snippet = document.page_content.strip().replace("\n", " ")[:240]
        key = (source, snippet)
        if key in seen:
            continue
        seen.add(key)
        sources.append({"source": source, "snippet": snippet})
    return sources


def _run_rag(query: str) -> dict[str, Any]:
    vector_store = get_vector_store()
    model = get_chat_model()
    retrieved_docs = vector_store.similarity_search(query, k=4)

    if not retrieved_docs:
        return {
            "answer": "I couldn't find any relevant content in the local documents.",
            "sources": [],
        }

    context = _format_context(retrieved_docs)
    response = model.invoke(
        [
            SystemMessage(content=RAG_PROMPT),
            HumanMessage(
                content=(
                    f"Question:\n{query}\n\n"
                    f"Retrieved context:\n{context}"
                )
            ),
        ]
    )

    return {
        "answer": response.content,
        "sources": _serialize_sources(retrieved_docs),
    }


async def perform_search(query: str) -> dict[str, Any]:
    return await asyncio.to_thread(_run_rag, query)
