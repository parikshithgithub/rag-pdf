"""
Hybrid retrieval: combines BM25 (lexical) and FAISS (semantic) search via
Reciprocal Rank Fusion, then optionally reranks the fused candidates with a
cross-encoder for a final relevance-sorted list.

Why hybrid: vector search alone misses exact matches on things like error
codes, config keys, or acronyms that don't embed distinctively (e.g. a
query for "ECONNREFUSED" or "max_tokens=4096"). BM25 catches those; vector
search catches paraphrases and synonyms. Fusing both, then reranking with a
cross-encoder (which scores the actual query-document pair instead of
comparing independently-embedded vectors), consistently beats either alone
on real-world doc QA benchmarks.
"""

from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

logger = logging.getLogger("retrieval")

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def save_bm25_corpus(chunks: list[Document], index_dir: Path) -> None:
    """Persist the raw chunk list so BM25 can be rebuilt at load time.
    (BM25Okapi itself isn't reliably picklable across versions, so we
    store the corpus and rebuild the index in-process on load -- it's
    fast, this isn't the bottleneck.)"""
    with open(index_dir / "chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)


def load_bm25_corpus(index_dir: Path) -> list[Document]:
    path = index_dir / "chunks.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Re-run `python -m src.ingest` to rebuild the index "
            "with the current version (it now saves the BM25 corpus alongside FAISS)."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


class HybridRetriever:
    def __init__(self, vectorstore, chunks: list[Document], k: int = 4, fetch_k: int = 20):
        self.vectorstore = vectorstore
        self.chunks = chunks
        self.k = k
        self.fetch_k = fetch_k  # candidates pulled from each method before fusion/reranking
        self._bm25 = BM25Okapi([_tokenize(c.page_content) for c in chunks])
        self._reranker = None  # loaded lazily, only if used -- it's a real model download

    def _reranker_model(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading cross-encoder reranker (first use only)...")
            self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        return self._reranker

    def _filter_indices(self, sources: list[str] | None) -> set[int] | None:
        if not sources:
            return None
        wanted = set(sources)
        return {i for i, c in enumerate(self.chunks) if Path(c.metadata.get("source", "")).name in wanted}

    def _bm25_ranked(self, query: str, allowed: set[int] | None) -> list[int]:
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        if allowed is not None:
            ranked = [i for i in ranked if i in allowed]
        return ranked[: self.fetch_k]

    def _vector_ranked(self, query: str, allowed: set[int] | None) -> list[int]:
        # Over-fetch from FAISS, then map back to chunk indices by content+source
        # identity (LangChain's FAISS wrapper doesn't expose raw indices directly).
        docs = self.vectorstore.similarity_search(query, k=self.fetch_k * 3 if allowed else self.fetch_k)
        lookup = {(c.page_content, c.metadata.get("source"), c.metadata.get("page")): i for i, c in enumerate(self.chunks)}
        ranked = []
        for d in docs:
            key = (d.page_content, d.metadata.get("source"), d.metadata.get("page"))
            i = lookup.get(key)
            if i is not None and (allowed is None or i in allowed):
                ranked.append(i)
            if len(ranked) >= self.fetch_k:
                break
        return ranked

    @staticmethod
    def _reciprocal_rank_fusion(rank_lists: list[list[int]], k_const: int = 60) -> list[int]:
        scores: dict[int, float] = {}
        for ranked in rank_lists:
            for rank, idx in enumerate(ranked):
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (k_const + rank + 1)
        return sorted(scores, key=lambda i: scores[i], reverse=True)

    def retrieve(
        self,
        query: str,
        sources: list[str] | None = None,
        use_reranker: bool = True,
    ) -> list[Document]:
        allowed = self._filter_indices(sources)
        bm25_ranked = self._bm25_ranked(query, allowed)
        vector_ranked = self._vector_ranked(query, allowed)
        fused = self._reciprocal_rank_fusion([bm25_ranked, vector_ranked])[: self.fetch_k]
        candidates = [self.chunks[i] for i in fused]

        if not candidates:
            return []

        if use_reranker and len(candidates) > self.k:
            model = self._reranker_model()
            pairs = [[query, c.page_content] for c in candidates]
            scores = model.predict(pairs)
            candidates = [c for _, c in sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)]

        return candidates[: self.k]
