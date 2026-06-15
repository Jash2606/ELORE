"""Retrieval — pure capability invoked BY the reasoner. No lesson awareness.

Exposes: entity resolution, semantic cosine retrieval, causal-step primitives
(one hop at a time, so reasoning owns 'continue'), and category lookup. It never
expands scope on its own — the reasoner asks for exactly the next thing it needs.
"""
from __future__ import annotations

import re
from typing import Optional

from ..memory.graph import GraphStore
from ..memory.semantic import SemanticMemory
from ..platform.config import BASE_TOP_K
from ..platform.embedding import Embedder, cosine_topk
from ..schemas import Evidence, RetrievalTrace

_CAUSAL = ["caused_by", "blocks"]


def _word_in(term: str, text: str) -> bool:
    """True if term appears as a whole word (case-insensitive) in text."""
    if not term:
        return False
    return bool(re.search(r"\b" + re.escape(term) + r"\b", text, re.IGNORECASE))


class Retrieval:
    def __init__(self, semantic: SemanticMemory, graph: GraphStore, embedder: Embedder):
        self.semantic = semantic
        self.graph = graph
        self.embedder = embedder

    # --- entity resolution (classifier text/hints -> graph node ids) ----
    def resolve_entities(self, question: str, hints: list[str] | None = None) -> list[str]:
        q = question.lower()
        hint_blob = " ".join(hints or []).lower()
        out, seen = [], set()
        for ent in self.graph.all_entities():
            name_l = (ent["name"] or "").lower()
            suffix = ent["id"].split(":", 1)[-1].lower()
            # Use word-boundary matching to avoid false positives on short suffixes
            # (e.g. "fin" matching "final", "payment" matching "payments").
            name_match = bool(name_l) and _word_in(name_l, q)
            suffix_match = bool(suffix) and (
                _word_in(suffix, q) or _word_in(suffix, hint_blob))
            if name_match or suffix_match:
                if ent["id"] not in seen:
                    seen.add(ent["id"]); out.append(ent["id"])
        return out

    # --- semantic retrieval ---------------------------------------------
    def retrieve_chunks(self, query: str, k: int = BASE_TOP_K) -> tuple[list[Evidence], RetrievalTrace]:
        chunks = self.semantic.chunks()
        trace = RetrievalTrace(query=query, embed_backend=self.embedder.backend, top_k=k)
        if not chunks:
            return [], trace
        qv = self.embedder.embed_one(query)
        ranked = cosine_topk(qv, self.semantic.matrix(), k)
        evidence = []
        for idx, score in ranked:
            c = chunks[idx]
            evidence.append(Evidence(chunk_id=c["id"], source_id=c["source_id"],
                                     source_type=c["source_type"], text=c["text"],
                                     score=round(score, 4), via="cosine"))
        trace.candidates = [{"chunk_id": chunks[i]["id"], "score": round(s, 4)} for i, s in ranked]
        trace.selected = [e.chunk_id for e in evidence]
        return evidence, trace

    # --- graph primitives (one hop at a time) ---------------------------
    def causal_edges(self, node: str, follow_edges: list[str] | None = None) -> list[dict]:
        follow = follow_edges or _CAUSAL
        return sorted(self.graph.outgoing(node, follow),
                      key=lambda e: (follow.index(e["rel_type"]), e["id"]))

    def has_upstream_cause(self, node: str, follow_edges: list[str] | None = None) -> bool:
        return bool(self.causal_edges(node, follow_edges))

    def evidence_from_chunk(self, chunk_id: str, via: str, score: float = 0.5) -> Optional[Evidence]:
        c = self.semantic.get_chunk(chunk_id)
        if not c:
            return None
        return Evidence(chunk_id=c["id"], source_id=c["source_id"], source_type=c["source_type"],
                        text=c["text"], score=round(score, 4), via=via)

    def best_chunk_of_category(self, query: str, category: str) -> Optional[Evidence]:
        chunks, mat = self.semantic.chunks(), self.semantic.matrix()
        if not chunks:
            return None
        qv = self.embedder.embed_one(query)
        best, best_score = None, -1.0
        for i, c in enumerate(chunks):
            if c["source_type"] != category:
                continue
            s = float(mat[i] @ qv)
            if s > best_score:
                best, best_score = c, s
        if best is None:
            return None
        return Evidence(chunk_id=best["id"], source_id=best["source_id"], source_type=best["source_type"],
                        text=best["text"], score=round(max(best_score, 0.3), 4), via="procedure_inspection")
