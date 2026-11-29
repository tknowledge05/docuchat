"""Settings, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "anthropic"  # anthropic | openai | none
    llm_model: str = "claude-sonnet-5-5"
    embedder: str = "fastembed"  # fastembed | hashing
    embed_model: str = "BAAI/bge-small-en-v1.5"
    data_dir: Path = Path("data")
    chunk_size: int = 800  # characters per chunk
    chunk_overlap: int = 150
    top_k: int = 4
    max_upload_mb: int = 20

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ.get
        return cls(
            llm_provider=env("LLM_PROVIDER", cls.llm_provider).lower(),
            llm_model=env("LLM_MODEL", cls.llm_model),
            embedder=env("EMBEDDER", cls.embedder).lower(),
            embed_model=env("EMBED_MODEL", cls.embed_model),
            data_dir=Path(env("DATA_DIR", str(cls.data_dir))),
            chunk_size=int(env("CHUNK_SIZE", cls.chunk_size)),
            chunk_overlap=int(env("CHUNK_OVERLAP", cls.chunk_overlap)),
            top_k=int(env("TOP_K", cls.top_k)),
            max_upload_mb=int(env("MAX_UPLOAD_MB", cls.max_upload_mb)),
        )
