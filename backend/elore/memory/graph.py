"""Structured-knowledge graph store — the authored typed causal graph.

Purpose: the evidence-grounded structure root cause is traced over. The reasoner
DRIVES traversal step by step (this store only exposes neighbours), so reasoning —
not retrieval — owns 'continue to the next cause'.
"""
from __future__ import annotations

import json
from typing import Optional

from ..platform.database import Database, now_ts


class GraphStore:
    def __init__(self, db: Database):
        self.db = db

    def add_entity(self, id: str, type: str, name: str, attrs: dict | None = None) -> None:
        self.db.x("INSERT OR REPLACE INTO entities(id, type, name, attrs, valid_ts) VALUES (?,?,?,?,?)",
                  (id, type, name, json.dumps(attrs or {}), now_ts()))

    def add_edge(self, id: str, src_id: str, dst_id: str, rel_type: str, evidence_chunk_id: str = "") -> None:
        self.db.x("INSERT OR REPLACE INTO edges(id, src_id, dst_id, rel_type, ts, evidence_chunk_id)"
                  " VALUES (?,?,?,?,?,?)", (id, src_id, dst_id, rel_type, now_ts(), evidence_chunk_id))

    def get_entity(self, entity_id: str) -> Optional[dict]:
        r = self.db.one("SELECT id, type, name, attrs FROM entities WHERE id=?", (entity_id,))
        return dict(r) if r else None

    def all_entities(self) -> list[dict]:
        return [dict(r) for r in self.db.q("SELECT id, type, name FROM entities")]

    def all_edges(self) -> list[dict]:
        return [dict(r) for r in self.db.q(
            "SELECT id, src_id, dst_id, rel_type, evidence_chunk_id FROM edges")]

    def outgoing(self, src_id: str, rel_types: list[str] | None = None) -> list[dict]:
        if rel_types:
            ph = ",".join("?" * len(rel_types))
            rows = self.db.q(f"SELECT id, src_id, dst_id, rel_type, evidence_chunk_id FROM edges"
                             f" WHERE src_id=? AND rel_type IN ({ph})", (src_id, *rel_types))
        else:
            rows = self.db.q("SELECT id, src_id, dst_id, rel_type, evidence_chunk_id FROM edges"
                             " WHERE src_id=?", (src_id,))
        return [dict(r) for r in rows]
