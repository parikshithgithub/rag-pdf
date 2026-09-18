"""
Minimal smoke tests for the chunking logic -- no PDFs or API key needed.
Run with: pytest
"""

from langchain_core.documents import Document

from src.ingest import split_documents


def test_split_documents_respects_min_length():
    long_text = "This is a reasonably long sentence about documentation. " * 5
    short_text = "Too short."
    docs = [
        Document(page_content=long_text, metadata={"source": "a.pdf", "page": 0}),
        Document(page_content=short_text, metadata={"source": "a.pdf", "page": 1}),
    ]
    chunks = split_documents(docs, chunk_size=200, chunk_overlap=20, min_chars=50)
    assert all(len(c.page_content.strip()) > 50 for c in chunks)
    assert len(chunks) >= 1


def test_split_documents_preserves_metadata():
    text = "Docker Compose lets you define multi-container applications. " * 5
    docs = [Document(page_content=text, metadata={"source": "docker.pdf", "page": 2})]
    chunks = split_documents(docs, chunk_size=100, chunk_overlap=10, min_chars=10)
    assert chunks
    assert chunks[0].metadata["source"] == "docker.pdf"
    assert chunks[0].metadata["page"] == 2
