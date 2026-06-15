"""Gap analysis — compares the immutable V1 session against the expert answer and
records a Learning Event with BOTH dimensions the distiller needs:
  * reasoning dimension  -> stopped_at_symptom (V1 concluded before the earliest cause)
  * evidence dimension   -> missing evidence + missing evidence CATEGORIES

Idempotent: if a learning event already exists for (question_id, v1_session_id),
the existing event is returned instead of creating a duplicate.
"""
from __future__ import annotations

from ..memory.episodic import EpisodicMemory
from ..platform.database import Database
from ..platform.llm import BaseLLM, get_llm
from ..schemas import GapAnalysis


class GapAnalyzer:
    def __init__(self, db: Database, episodic: EpisodicMemory, llm: BaseLLM | None = None):
        self.db = db
        self.episodic = episodic
        self.llm = llm or get_llm()

    def analyze(self, question_id: str) -> tuple[str, GapAnalysis]:
        v1 = self.episodic.session_by_question_kind(question_id, "v1")
        expert = self.episodic.expert_by_question(question_id)
        if not v1 or not expert:
            raise ValueError("gap analysis needs a committed V1 and an expert answer")

        # Idempotency: return existing learning event for this (question_id, v1_session_id).
        existing = self.db.one(
            "SELECT id, missing_evidence, missing_evidence_categories, missing_reasoning, "
            "root_cause_gap, stopped_at_symptom, severity "
            "FROM learning_events WHERE question_id=? AND v1_session_id=? "
            "ORDER BY created_ts DESC LIMIT 1",
            (question_id, v1.id))
        if existing:
            import json
            gap = GapAnalysis(
                missing_evidence=json.loads(existing["missing_evidence"] or "[]"),
                missing_evidence_categories=json.loads(
                    existing["missing_evidence_categories"] or "[]"),
                missing_reasoning=existing["missing_reasoning"] or "",
                root_cause_gap=existing["root_cause_gap"] or "",
                stopped_at_symptom=bool(existing["stopped_at_symptom"]),
                severity=existing["severity"] or "med",
            )
            return existing["id"], gap

        ai_sources = set(v1.evidence_sources())
        missing = sorted(set(expert.expert_evidence_set) - ai_sources)
        missing_categories = self._categories(missing)

        rc_matched = (v1.root_cause.terminal_entity_id == expert.true_root_cause)
        stopped_at_symptom = (not rc_matched) and (not v1.root_cause.answer_complete)

        reasoning = self.llm.gap_reasoning(
            self.episodic.get_question(question_id)["text"], v1.answer_text, expert.text,
            missing_categories, stopped_at_symptom)
        gap = GapAnalysis(
            missing_evidence=missing, missing_evidence_categories=missing_categories,
            missing_reasoning=reasoning["missing_reasoning"], root_cause_gap=reasoning["root_cause_gap"],
            stopped_at_symptom=stopped_at_symptom, severity=reasoning["severity"])
        leid = self.episodic.save_learning_event(question_id, v1.id, expert.id, gap)
        return leid, gap

    def _categories(self, source_ids: list[str]) -> list[str]:
        out, seen = [], set()
        for sid in source_ids:
            r = self.db.one("SELECT source_type FROM knowledge_sources WHERE id=?", (sid,))
            if r and r["source_type"] and r["source_type"] not in seen:
                seen.add(r["source_type"]); out.append(r["source_type"])
        return out
