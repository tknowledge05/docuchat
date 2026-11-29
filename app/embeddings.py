"""Embedders turn text into vectors; similar meaning -> nearby vectors.

Step 2 of RAG. Two implementations share one tiny interface:
- FastEmbedEmbedder: a real local model (BAAI/bge-small-en-v1.5, ONNX, no GPU,
  no API key). Downloads once on first use.
- HashingEmbedder: deterministic bag-of-words hashing. No download, keyword-level
  only. Used in tests/CI and as an offline fallback.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalised vectors."""
        ...


def _l2_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashingEmbedder:
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                h = int.from_bytes(hashlib.md5(token.encode()).digest()[:4], "little")
                out[row, h % self.dim] += 1.0
        return _l2_normalize(out)


class FastEmbedEmbedder:
    def __init__(self, model: str) -> None:
        from fastembed import TextEmbedding  # imported lazily: heavy

        self._model = TextEmbedding(model)
        self.name = model

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return _l2_normalize(np.array(list(self._model.embed(texts)), dtype=np.float32))


def make_embedder(kind: str, model: str) -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "fastembed":
        return FastEmbedEmbedder(model)
    raise ValueError(f"Unknown EMBEDDER '{kind}' (use fastembed or hashing)")
