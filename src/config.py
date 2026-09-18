"""
Centralized configuration.

Every other module imports `settings` from here instead of reading
os.environ directly, so env vars are parsed once with sane defaults.
The Google API key is validated lazily (via `require_api_key()`) rather
than at import time, because ingestion (building the index) doesn't
need an LLM key at all -- only querying does. Failing fast at the wrong
step is more confusing than helpful.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    data_dir: Path = BASE_DIR / "data"
    index_dir: Path = BASE_DIR / "index"
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    llm_model: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    retriever_k: int = int(os.getenv("RETRIEVER_K", "4"))
    min_chunk_chars: int = int(os.getenv("MIN_CHUNK_CHARS", "150"))
    google_api_key: str | None = os.getenv("GOOGLE_API_KEY")


settings = Settings()


def require_api_key() -> str:
    """Call this only where an LLM call is actually about to happen."""
    if not settings.google_api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add "
            "your key, or export GOOGLE_API_KEY in your shell."
        )
    return settings.google_api_key
