"""
Core RAG engine: hybrid retrieval (BM25 + vector, RRF-fused, cross-encoder
reranked) -> grounded prompt -> Gemini, with streaming, source citations,
per-document filtering, and response caching.

Both the CLI (src/cli.py) and the API (src/api.py) import `RagEngine` from
here instead of duplicating this logic.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from cachetools import TTLCache
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import require_api_key, settings
from src.retrieval import HybridRetriever, load_bm25_corpus

logger = logging.getLogger("rag")

SYSTEM_PROMPT = (
    "You are a documentation assistant. Answer the question using ONLY the "
    "context below. If the answer isn't in the context, say clearly that you "
    "don't have enough information in the indexed documents -- do not guess "
    "or use outside knowledge.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer concisely, and mention which source(s) you used if relevant:"
)


@dataclass
class Source:
    file: str
    page: int | None
    snippet: str


@dataclass
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)
    cached: bool = False
    latency_s: float = 0.0


def _format_context(docs: list[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, start=1):
        name = Path(d.metadata.get("source", "unknown")).name
        page = d.metadata.get("page")
        page_str = f", page {page + 1}" if isinstance(page, int) else ""
        parts.append(f"[{i}] ({name}{page_str})\n{d.page_content}")
    return "\n\n".join(parts)


def _to_sources(docs: list[Document]) -> list[Source]:
    sources = []
    for d in docs:
        page = d.metadata.get("page")
        sources.append(
            Source(
                file=Path(d.metadata.get("source", "unknown")).name,
                page=(page + 1) if isinstance(page, int) else None,
                snippet=d.page_content[:220].strip() + ("..." if len(d.page_content) > 220 else ""),
            )
        )
    return sources


def _cache_key(question: str, history: list[tuple[str, str]] | None, sources: list[str] | None) -> str:
    payload = json.dumps({"q": question, "h": history or [], "s": sorted(sources or [])}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


class RagEngine:
    """Loads the index and models once; reuse the instance across requests
    instead of reconstructing it per query."""

    def __init__(self, index_dir: Path | None = None, cache_ttl_s: int = 600, cache_size: int = 256):
        index_dir = index_dir or settings.index_dir
        if not index_dir.exists():
            raise FileNotFoundError(
                f"No index found at {index_dir}. Run `python -m src.ingest` first."
            )

        require_api_key()  # fail fast with a clear message, before doing any work

        logger.info("Loading embeddings (%s)...", settings.embedding_model)
        self.embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)

        logger.info("Loading FAISS index from %s...", index_dir)
        self.vectorstore = FAISS.load_local(
            str(index_dir),
            self.embeddings,
            # Safe here: the index is built and loaded locally by this same
            # project's ingest.py, it never comes from an untrusted source.
            allow_dangerous_deserialization=True,
        )

        logger.info("Loading BM25 corpus for hybrid retrieval...")
        chunks = load_bm25_corpus(index_dir)
        self.hybrid_retriever = HybridRetriever(self.vectorstore, chunks, k=settings.retriever_k)

        sources_path = index_dir / "sources.json"
        self.available_sources: list[str] = (
            json.loads(sources_path.read_text()) if sources_path.exists() else []
        )

        self.llm = ChatGoogleGenerativeAI(
            model=settings.llm_model,
            max_output_tokens=1024,
            timeout=30,
            max_retries=2,
            # Deliberately NOT overriding safety_settings to BLOCK_NONE across
            # every category. Technical docs rarely trip these filters; if
            # you hit false positives on your own corpus, relax individual
            # categories here instead of disabling all of them by default.
        )

        self._cache: TTLCache = TTLCache(maxsize=cache_size, ttl=cache_ttl_s)
        logger.info("RAG engine ready (hybrid retrieval + reranking, cache TTL=%ds).", cache_ttl_s)

    def retrieve(self, question: str, sources: list[str] | None = None) -> list[Document]:
        return self.hybrid_retriever.retrieve(question, sources=sources)

    def _build_prompt(self, question: str, docs: list[Document], history: list[tuple[str, str]] | None) -> str:
        context = _format_context(docs)
        history_str = ""
        if history:
            history_str = "\n".join(f"User: {u}\nAssistant: {a}" for u, a in history)
            history_str = f"Previous conversation:\n{history_str}\n\n"
        return history_str + SYSTEM_PROMPT.format(context=context, question=question)

    def ask(
        self,
        question: str,
        chat_history: list[tuple[str, str]] | None = None,
        sources: list[str] | None = None,
    ) -> Answer:
        """Non-streaming call, with response caching keyed on
        (question, history, source filter)."""
        key = _cache_key(question, chat_history, sources)
        if key in self._cache:
            cached = self._cache[key]
            return Answer(text=cached.text, sources=cached.sources, cached=True, latency_s=0.0)

        start = time.monotonic()
        docs = self.retrieve(question, sources=sources)
        if not docs:
            return Answer(text="I couldn't find anything relevant in the indexed documents.")

        prompt = self._build_prompt(question, docs, chat_history)
        try:
            response = self.llm.invoke(prompt)
            text = response.content
        except Exception as e:
            logger.error("LLM call failed: %s", e)
            return Answer(text=f"Sorry, the request to the model failed: {e}")

        result = Answer(text=text, sources=_to_sources(docs), latency_s=time.monotonic() - start)
        self._cache[key] = result
        logger.info("ask() done in %.2fs, %d sources", result.latency_s, len(result.sources))
        return result

    def ask_stream(
        self,
        question: str,
        chat_history: list[tuple[str, str]] | None = None,
        sources: list[str] | None = None,
    ) -> Iterator[str | list[Source]]:
        """Streaming variant: yields text chunks as they arrive, then yields
        the final list[Source] as the last item so the caller can render
        citations once generation finishes. Not cached -- caching a stream
        adds complexity for little benefit versus caching `ask()`."""
        docs = self.retrieve(question, sources=sources)
        if not docs:
            yield "I couldn't find anything relevant in the indexed documents."
            yield []
            return

        prompt = self._build_prompt(question, docs, chat_history)
        try:
            for chunk in self.llm.stream(prompt):
                if chunk.content:
                    yield chunk.content
        except Exception as e:
            logger.error("LLM stream failed: %s", e)
            yield f"\n\nSorry, the request to the model failed: {e}"
        yield _to_sources(docs)
