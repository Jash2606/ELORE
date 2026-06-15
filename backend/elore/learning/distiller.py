"""Procedure Distiller — turns one Learning Event into a reusable, generalized PROCEDURE.

The procedure's shape follows the question class's goal_type (causal trace / owner
lookup / dependency enumeration / decision rationale). The REASONING gap becomes
validation checks + a reasoning rule; the EVIDENCE gap becomes a *conditional*
directive. Entity-guard + self-critique keep it general.
"""
from __future__ import annotations

import re

from ..memory.episodic import EpisodicMemory
from ..memory.graph import GraphStore
from ..memory.procedural import ProceduralMemory
from ..platform.database import Database, new_id
from ..platform.embedding import Embedder, default_embedder
from ..platform.llm import BaseLLM, get_llm
from ..reasoning.strategy import base_procedure
from ..schemas import (
    CHECK_CHAIN_GROUNDED,
    CHECK_CLOSURE_COMPLETE,
    CHECK_DECISION_CURRENT,
    CHECK_NOT_STATUS_LABEL_ONLY,
    CHECK_SINGLE_OWNER,
    CHECK_TERMINAL_IS_EARLIEST,
    InvestigationDirective,
    Lesson,
    Procedure,
)

_ENTITY_PATTERNS = [re.compile(p) for p in (r"[A-Za-z]{2,}-\d+", r"\b\d+\.\d+\b")]

# primary completeness check + the directive action, per goal type
_GOAL_PRIMARY = {
    "causal_root_cause": (CHECK_TERMINAL_IS_EARLIEST, "continue_traversal"),
    "entity_lookup": (CHECK_SINGLE_OWNER, "inspect_category"),
    "subgraph_enumeration": (CHECK_CLOSURE_COMPLETE, "enumerate_neighbors"),
    "rationale_retrieval": (CHECK_DECISION_CURRENT, "fetch_rationale"),
}


def is_entity_free(directive: str, banned: list[str]) -> bool:
    for pat in _ENTITY_PATTERNS:
        if pat.search(directive):
            return False
    low = directive.lower()
    # word-boundary match so a short name like "fin" does not match inside "find"
    for b in banned:
        if b and len(b) > 2 and re.search(r"\b" + re.escape(b.lower()) + r"\b", low):
            return False
    return True


class ProcedureDistiller:
    def __init__(self, db: Database, episodic: EpisodicMemory, procedural: ProceduralMemory,
                 graph: GraphStore, embedder: Embedder | None = None, llm: BaseLLM | None = None):
        self.db = db
        self.episodic = episodic
        self.procedural = procedural
        self.graph = graph
        self.embedder = embedder or default_embedder()
        self.llm = llm or get_llm()

    def distill(self, learning_event_id: str) -> Lesson:
        event = self.episodic.get_learning_event(learning_event_id)
        if not event:
            raise ValueError(f"unknown learning event {learning_event_id}")
        q = self.episodic.get_question(event["question_id"])
        qclass = q.get("qclass") or "unknown"
        stopped = bool(event["stopped_at_symptom"])
        missing_categories = event["missing_evidence_categories"]

        base = base_procedure(qclass)
        goal_type = base.goal_type
        primary_check, action = _GOAL_PRIMARY.get(goal_type, _GOAL_PRIMARY["causal_root_cause"])

        banned = self._banned_names()
        directive_text, rationale = self._gated_text(qclass, goal_type, missing_categories, stopped, banned)

        checks = [primary_check, CHECK_CHAIN_GROUNDED]
        if goal_type == "causal_root_cause" and stopped:
            checks.append(CHECK_NOT_STATUS_LABEL_ONLY)
        procedure = Procedure(
            goal_type=goal_type, traversal_spec=base.traversal_spec, selection_rule=base.selection_rule,
            validation_checks=list(dict.fromkeys(checks)),
            investigation_directives=[InvestigationDirective(
                when_check_fails=primary_check, action=action,
                follow_edges=base.traversal_spec.edge_types,
                inspect_evidence_categories=missing_categories)],
        )
        entity_types = sorted({(self.graph.get_entity(e) or {}).get("type", "")
                               for e in q.get("target_entities", [])} - {""})
        lesson = Lesson(
            id=new_id("L"), source_learning_event_id=learning_event_id, trigger_class=qclass,
            trigger_entity_types=entity_types, procedure=procedure, directive_text=directive_text,
            rationale=rationale, entity_free=is_entity_free(directive_text, banned),
            applicability_guard=entity_types, priority=100)
        blob = Embedder.to_blob(self.embedder.embed_one(q["text"]))
        self.procedural.save_lesson(lesson, blob)
        return lesson

    def _gated_text(self, qclass, goal_type, missing_categories, stopped, banned, max_retries=1):
        attempt = 0
        while True:
            out = self.llm.distill_directive_text(qclass, missing_categories, stopped)
            directive = out["directive"]
            if is_entity_free(directive, banned) and self.llm.critique_entity_free(directive, banned):
                return directive, out["rationale"]
            attempt += 1
            if attempt > max_retries:
                for pat in _ENTITY_PATTERNS:
                    directive = pat.sub("[entity]", directive)
                return directive, out["rationale"]

    def _banned_names(self) -> list[str]:
        banned: list[str] = []
        for ent in self.graph.all_entities():
            if ent.get("name"):
                banned.append(ent["name"])
            suffix = ent["id"].split(":", 1)[-1]
            if suffix:
                banned.append(suffix)
        return banned
