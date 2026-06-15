"""Semantic Memory — unstructured organizational knowledge (chunks + embeddings).

Purpose: what the org *knows*. Write path: seed time only. Read path: exposes the
chunk matrix + lookups for the retrieval layer to run cosine over. Read-only at query.
"""
from __future__ import annotations

import json
from typing import Optional

import numpy as np

from ..platform.database import Database, now_ts
from ..platform.embedding import Embedder


class SemanticMemory:
    def __init__(self, db: Database, embedder: Embedder):
        self.db = db
        self.embedder = embedder
        self._matrix: Optional[np.ndarray] = None
        self._chunks: list[dict] = []

    # --- write (seed only) ----------------------------------------------
    def add_source(self, id: str, source_type: str, title: str, body: str, uri: str = "") -> None:
        self.db.x("INSERT OR REPLACE INTO knowledge_sources(id, source_type, title, body, uri, ts)"
                  " VALUES (?,?,?,?,?,?)", (id, source_type, title, body, uri, now_ts()))

    def add_chunk(self, id: str, source_id: str, text: str, embedding: bytes, entity_refs: list[str]) -> None:
        self.db.x("INSERT OR REPLACE INTO chunks(id, source_id, text, embedding, entity_refs)"
                  " VALUES (?,?,?,?,?)", (id, source_id, text, embedding, json.dumps(entity_refs)))

    def invalidate(self) -> None:
        self._matrix = None

    # --- read ------------------------------------------------------------
    def _load(self) -> None:
        if self._matrix is not None:
            return
        rows = self.db.q("SELECT c.id, c.source_id, c.text, c.embedding, s.source_type"
                         " FROM chunks c JOIN knowledge_sources s ON c.source_id=s.id")
        self._chunks = [{"id": r["id"], "source_id": r["source_id"], "source_type": r["source_type"],
                         "text": r["text"], "embedding": r["embedding"]} for r in rows]
        self._matrix = (np.vstack([Embedder.from_blob(c["embedding"], self.embedder.dim)
                                   for c in self._chunks])
                        if self._chunks else np.zeros((0, self.embedder.dim), dtype=np.float32))

    def chunks(self) -> list[dict]:
        self._load(); return self._chunks

    def matrix(self) -> np.ndarray:
        self._load(); return self._matrix

    def get_chunk(self, chunk_id: str) -> Optional[dict]:
        r = self.db.one("SELECT c.id, c.source_id, c.text, s.source_type FROM chunks c"
                        " JOIN knowledge_sources s ON c.source_id=s.id WHERE c.id=?", (chunk_id,))
        return dict(r) if r else None
