"""
Build the FAISS index from PDFs in the data directory.

This is the single source of truth for index-building. (The old repo
had a second, disconnected script -- rebuild_faiss.py -- that built an
index by hand with pickle and a hardcoded filename. It's gone; this is
the only ingestion path now.)

Usage:
    python -m src.ingest
    python -m src.ingest --data-dir data --chunk-size 1000 --chunk-overlap 150
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import settings
from src.retrieval import save_bm25_corpus

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ingest")


def load_documents(data_dir: Path):
    """Load all PDFs in data_dir as LangChain Documents (one per page,
    with source/page metadata attached automatically)."""
    if not data_dir.exists() or not any(data_dir.glob("*.pdf")):
        raise FileNotFoundError(
            f"No PDF files found in {data_dir}. Add at least one .pdf file before ingesting."
        )
    loader = PyPDFDirectoryLoader(str(data_dir))
    return loader.load()


def split_documents(documents, chunk_size: int, chunk_overlap: int, min_chars: int):
    """Split into overlapping chunks, preferring paragraph/sentence
    boundaries before falling back to raw character splits."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    # Drop very short chunks (headers/footers/page numbers) -- they add
    # noise to retrieval without adding useful context.
    chunks = [c for c in chunks if len(c.page_content.strip()) > min_chars]
    return chunks


def build_and_save_index(chunks, index_dir: Path, model_name: str):
    """Embed chunks and persist a FAISS index to disk."""
    if not chunks:
        raise ValueError(
            "No chunks survived splitting/filtering -- check that your PDFs "
            "contain extractable text (scanned/image-only PDFs need OCR first)."
        )
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    index_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))

    # Persist the raw chunk list (for BM25 at query time) and a manifest of
    # ingested source files (so the UI/API can offer per-document filtering).
    save_bm25_corpus(chunks, index_dir)
    sources = sorted({Path(c.metadata.get("source", "")).name for c in chunks})
    with open(index_dir / "sources.json", "w") as f:
        json.dump(sources, f, indent=2)

    return vectorstore


def parse_args():
    p = argparse.ArgumentParser(description="Build the FAISS index from PDFs.")
    p.add_argument("--data-dir", type=Path, default=settings.data_dir)
    p.add_argument("--index-dir", type=Path, default=settings.index_dir)
    p.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    p.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap)
    p.add_argument("--model", type=str, default=settings.embedding_model)
    return p.parse_args()


def main():
    args = parse_args()
    try:
        logger.info("Loading PDFs from %s", args.data_dir)
        documents = load_documents(args.data_dir)
        logger.info("Loaded %d pages", len(documents))

        chunks = split_documents(
            documents, args.chunk_size, args.chunk_overlap, settings.min_chunk_chars
        )
        logger.info("Split into %d chunks (chunk_size=%d, overlap=%d)",
                     len(chunks), args.chunk_size, args.chunk_overlap)

        build_and_save_index(chunks, args.index_dir, args.model)
        logger.info("Index saved to %s", args.index_dir)
    except (FileNotFoundError, ValueError) as e:
        logger.error(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
