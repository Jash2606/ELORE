"""Deterministic seeding: build elore.db from the authored data/ files."""
from __future__ import annotations

import json

from .memory.episodic import EpisodicMemory
from .memory.graph import GraphStore
from .memory.semantic import SemanticMemory
from .platform.config import GRAPH_FILE, QUESTIONS_FILE, SOURCES_FILE
from .platform.database import Database
from .platform.embedding import Embedder, default_embedder


def seed_database(db: Database, embedder: Embedder | None = None) -> dict:
    embedder = embedder or default_embedder()
    db.reset()

    semantic = SemanticMemory(db, embedder)
    n_chunks = 0
    for src in json.loads(SOURCES_FILE.read_text(encoding="utf-8")):
        semantic.add_source(src["id"], src["source_type"], src["title"],
                            body=" ".join(c["text"] for c in src["chunks"]))
        for ch in src["chunks"]:
            semantic.add_chunk(ch["id"], src["id"], ch["text"],
                               Embedder.to_blob(embedder.embed_one(ch["text"])),
                               ch.get("entity_refs", []))
            n_chunks += 1

    graph = GraphStore(db)
    g = json.loads(GRAPH_FILE.read_text(encoding="utf-8"))
    for e in g["entities"]:
        graph.add_entity(e["id"], e["type"], e["name"], e.get("attrs", {}))
    for ed in g["edges"]:
        graph.add_edge(ed["id"], ed["src_id"], ed["dst_id"], ed["rel_type"],
                       ed.get("evidence_chunk_id", ""))

    episodic = EpisodicMemory(db)
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    for it in questions:
        episodic.add_question(it["text"], it.get("channel", "#general"), it.get("asker", "user"),
                              bool(it.get("is_held_out", False)), id=it.get("id"))

    return {"chunks": n_chunks, "entities": len(g["entities"]),
            "edges": len(g["edges"]), "questions": len(questions)}
