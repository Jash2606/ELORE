"""Procedural Memory — lessons-as-PROCEDURES + composition/conflict + attribution.

Read path: compose(qclass, ...) returns ONE merged procedure built from the base
procedure + all applicable lessons (union of fragments; scalar conflicts resolved by
priority; per-lesson provenance preserved). Write path: the distiller (supersession
on same signature). Also owns the AttributionChain.
"""
from __future__ import annotations

import json
from typing import Optional

from ..platform.config import LESSON_SIM_THRESHOLD, LOW_CONF_THRESHOLD
from ..platform.database import Database, now_ts
from ..platform.embedding import Embedder
from ..schemas import AttributionChain, Lesson, Procedure


class ProceduralMemory:
    def __init__(self, db: Database, embedder: Embedder):
        self.db = db
        self.embedder = embedder

    # --- write (distiller only) -----------------------------------------
    def save_lesson(self, lesson: Lesson, embedding: bytes) -> None:
        # supersession: a NEW lesson with the same signature deactivates the prior one
        sig = self._signature(lesson)
        for row in self.all_active():
            if self._signature(row["lesson"]) == sig and row["lesson"].trigger_class == lesson.trigger_class:
                self.db.x("UPDATE lessons SET active=0 WHERE id=?", (row["lesson"].id,))
                lesson.supersedes_lesson_id = row["lesson"].id
        self.db.x("INSERT OR REPLACE INTO lessons(id, source_learning_event_id, trigger_class,"
                  " trigger_entity_types, trigger_embedding, procedure, directive_text, rationale,"
                  " injection_mode, entity_free, applicability_guard, priority, supersedes_lesson_id,"
                  " times_applied, times_helpful, active, created_ts)"
                  " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (lesson.id, lesson.source_learning_event_id, lesson.trigger_class,
                   json.dumps(lesson.trigger_entity_types), embedding, lesson.procedure.model_dump_json(),
                   lesson.directive_text, lesson.rationale, lesson.injection_mode, int(lesson.entity_free),
                   json.dumps(lesson.applicability_guard), lesson.priority, lesson.supersedes_lesson_id,
                   lesson.times_applied, lesson.times_helpful, lesson.active, now_ts()))

    def increment_applied(self, lesson_id: str) -> None:
        self.db.x("UPDATE lessons SET times_applied = times_applied + 1 WHERE id=?", (lesson_id,))

    def increment_helpful(self, lesson_id: str) -> None:
        self.db.x("UPDATE lessons SET times_helpful = times_helpful + 1 WHERE id=?", (lesson_id,))

    # --- read ------------------------------------------------------------
    def all_active(self) -> list[dict]:
        return [self._row(r) for r in self.db.q("SELECT * FROM lessons WHERE active=1")]

    def _retrieve(self, qclass, query, confidence) -> list[tuple[Lesson, str]]:
        rows = self.all_active()
        if not rows:
            return []
        qv = self.embedder.embed_one(query)
        threshold = LESSON_SIM_THRESHOLD - (0.1 if confidence < LOW_CONF_THRESHOLD else 0.0)
        out: dict[str, tuple[Lesson, str]] = {}
        for row in rows:
            lesson: Lesson = row["lesson"]
            if lesson.trigger_class == qclass:
                out[lesson.id] = (lesson, "class")
            elif row["embedding"] and float(Embedder.from_blob(row["embedding"], self.embedder.dim) @ qv) >= threshold:
                out[lesson.id] = (lesson, "semantic")
        return list(out.values())

    def compose(self, qclass, query, confidence, target_types, base: Procedure):
        """Merge base + applicable lessons into ONE procedure.

        Composition: union of checks/directives/edge_types (advisory, additive).
        Selection: applicability_guard must be satisfied by the question's entity types.
        Ordering: (priority desc, specificity desc, recency asc) — decides scalar winners.
        Conflict: scalar fields (goal_type, selection_rule) resolved by priority; recorded.
        """
        candidates = self._retrieve(qclass, query, confidence)
        applicable = [(l, m) for (l, m) in candidates
                      if all(t in target_types for t in l.applicability_guard)]
        # deterministic order
        applicable.sort(key=lambda lm: (-lm[0].priority,
                                        -(len(lm[0].procedure.validation_checks) +
                                          len(lm[0].procedure.investigation_directives)),
                                        lm[0].id))
        merged = base.model_copy(deep=True)
        conflicts: list[dict] = []
        scalar_owner: dict[str, str] = {}     # field -> lesson_id that set it
        for lesson, _m in applicable:
            p = lesson.procedure
            merged.validation_checks = list(dict.fromkeys(merged.validation_checks + p.validation_checks))
            merged.investigation_directives = merged.investigation_directives + p.investigation_directives
            merged.traversal_spec.edge_types = list(dict.fromkeys(
                merged.traversal_spec.edge_types + p.traversal_spec.edge_types))
            for field in ("goal_type", "selection_rule"):
                val = getattr(p, field)
                cur = getattr(merged, field)
                if field not in scalar_owner:
                    setattr(merged, field, val); scalar_owner[field] = lesson.id
                elif val != cur:
                    conflicts.append({"field": field, "winner": scalar_owner[field],
                                      "loser": lesson.id, "kept": cur, "rejected": val})
        return merged, applicable, conflicts

    # --- attribution chain ----------------------------------------------
    def save_attribution_chain(self, chain: AttributionChain) -> None:
        self.db.x("INSERT INTO attribution_chains(id, case_id, question_id, lesson_id, helpful,"
                  " lesson_necessary, counterfactual_id, ts) VALUES (?,?,?,?,?,?,?,?)",
                  (chain.id, chain.case_id, chain.question_id, chain.lesson_id, int(chain.helpful),
                   int(chain.lesson_necessary), chain.counterfactual_id, now_ts()))
        for ln in chain.links:
            self.db.x("INSERT INTO attribution_links(id, chain_id, step, link_type, payload,"
                      " source_event_ids, ts) VALUES (?,?,?,?,?,?,?)",
                      (f"{chain.id}_{ln.step}", chain.id, ln.step, ln.link_type,
                       json.dumps(ln.payload, default=str), json.dumps(ln.source_event_ids), now_ts()))
        if chain.helpful and chain.lesson_id:
            self.increment_helpful(chain.lesson_id)

    def chains_for_lesson(self, lesson_id: str) -> list[dict]:
        return [dict(r) for r in self.db.q("SELECT * FROM attribution_chains WHERE lesson_id=?", (lesson_id,))]

    def chain_links(self, chain_id: str) -> list[dict]:
        rows = self.db.q("SELECT step, link_type, payload, source_event_ids FROM attribution_links"
                         " WHERE chain_id=? ORDER BY step", (chain_id,))
        out = []
        for r in rows:
            d = dict(r); d["payload"] = json.loads(d["payload"] or "{}")
            d["source_event_ids"] = json.loads(d["source_event_ids"] or "[]"); out.append(d)
        return out

    # --- helpers ---------------------------------------------------------
    @staticmethod
    def _signature(lesson: Lesson) -> tuple:
        cats = sorted({c for d in lesson.procedure.investigation_directives
                       for c in d.inspect_evidence_categories})
        return (lesson.procedure.goal_type, tuple(cats))

    def _row(self, r) -> dict:
        return {
            "lesson": Lesson(
                id=r["id"], source_learning_event_id=r["source_learning_event_id"],
                trigger_class=r["trigger_class"],
                trigger_entity_types=json.loads(r["trigger_entity_types"] or "[]"),
                procedure=Procedure(**json.loads(r["procedure"])),
                directive_text=r["directive_text"] or "", rationale=r["rationale"] or "",
                entity_free=bool(r["entity_free"]),
                applicability_guard=json.loads(r["applicability_guard"] or "[]"),
                priority=r["priority"] if r["priority"] is not None else 100,
                supersedes_lesson_id=r["supersedes_lesson_id"],
                times_applied=r["times_applied"], times_helpful=r["times_helpful"], active=r["active"]),
            "embedding": r["trigger_embedding"], "created_ts": r["created_ts"],
        }
