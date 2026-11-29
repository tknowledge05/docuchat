"""A small, dependency-free vector store persisted to disk.

Vectors live in one numpy matrix; search is a single matrix-vector product
(cosine similarity, since vectors are normalised). This is plenty fast for
tens of thousands of chunks. Swap in pgvector/Qdrant when you need more.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from app.embeddings import Embedder
from app.ingest import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self, embedder: Embedder, data_dir: Path) -> None:
        self.embedder = embedder
        self.data_dir = data_dir
        self._lock = threading.Lock()
        self._chunks: list[Chunk] = []
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        self._load()

    # ---- persistence -------------------------------------------------
    @property
    def _meta_path(self) -> Path:
        return self.data_dir / "chunks.json"

    @property
    def _vec_path(self) -> Path:
        return self.data_dir / "vectors.npy"

    def _load(self) -> None:
        if not (self._meta_path.exists() and self._vec_path.exists()):
            return
        meta = json.loads(self._meta_path.read_text())
        if meta.get("embedder") != self.embedder.name:
            # Vectors from a different model are not comparable: start fresh.
            return
        self._chunks = [Chunk(**c) for c in meta["chunks"]]
        self._vectors = np.load(self._vec_path)

    def _save(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        meta = {"embedder": self.embedder.name, "chunks": [asdict(c) for c in self._chunks]}
        tmp_meta, tmp_vec = self._meta_path.with_suffix(".tmp"), self.data_dir / "vectors.tmp.npy"
        tmp_meta.write_text(json.dumps(meta))
        np.save(tmp_vec, self._vectors)
        # Atomic rename: readers never see a half-written store.
        tmp_meta.replace(self._meta_path)
        tmp_vec.replace(self._vec_path)

    # ---- operations --------------------------------------------------
    def add(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        vecs = self.embedder.embed([c.text for c in chunks])
        with self._lock:
            self._vectors = vecs if self._vectors.size == 0 else np.vstack([self._vectors, vecs])
            self._chunks.extend(chunks)
            self._save()
        return len(chunks)

    def remove_document(self, doc_name: str) -> int:
        with self._lock:
            keep = [i for i, c in enumerate(self._chunks) if c.doc_name != doc_name]
            removed = len(self._chunks) - len(keep)
            if removed:
                self._chunks = [self._chunks[i] for i in keep]
                self._vectors = self._vectors[keep] if keep else np.zeros((0, 0), dtype=np.float32)
                self._save()
            return removed

    def search(self, query: str, k: int) -> list[Hit]:
        with self._lock:
            if not self._chunks:
                return []
            q = self.embedder.embed([query])[0]
            scores = self._vectors @ q
            top = np.argsort(-scores)[:k]
            return [Hit(self._chunks[i], float(scores[i])) for i in top]

    def documents(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self._chunks:
            counts[c.doc_name] = counts.get(c.doc_name, 0) + 1
        return counts
