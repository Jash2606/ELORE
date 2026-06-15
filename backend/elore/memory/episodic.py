"""Episodic Memory — history: questions, InvestigationCase (root), Sessions (runs),
the unified InvestigationEvent stream, expert answers, learning events.

The event stream is the append-only audit/replay spine; reasoning_steps and
lesson_application_traces are projections materialized during save_session.
"""
from __future__ import annotations

import json
from typing import Optional

from ..platform.database import Database, new_id, now_ts
from ..schemas import (
    ClassifyResult,
    ConfidenceSignals,
    Evidence,
    ExpertAnswer,
    GapAnalysis,
    GraphTraversalTrace,
    Hypothesis,
    InvestigationSession,
    LessonApplicationTrace,
    ReasoningStep,
    RetrievalTrace,
    RootCause,
)


class EpisodicMemory:
    def __init__(self, db: Database):
        self.db = db

    # --- questions -------------------------------------------------------
    def add_question(self, text, channel, asker, is_held_out=False, id=None) -> str:
        qid = id or new_id("q")
        self.db.x("INSERT INTO questions(id, text, channel, asker, ts, is_held_out) VALUES (?,?,?,?,?,?)",
                  (qid, text, channel, asker, now_ts(), int(is_held_out)))
        return qid

    def set_classification(self, qid, qclass, confidence, targets) -> None:
        self.db.x("UPDATE questions SET qclass=?, qclass_confidence=?, target_entities=? WHERE id=?",
                  (qclass, confidence, json.dumps(targets), qid))

    def get_question(self, qid) -> Optional[dict]:
        r = self.db.one("SELECT * FROM questions WHERE id=?", (qid,))
        if not r:
            return None
        d = dict(r); d["target_entities"] = json.loads(d.get("target_entities") or "[]"); return d

    def list_questions(self) -> list[dict]:
        return [dict(r) for r in self.db.q("SELECT * FROM questions ORDER BY ts")]

    # --- cases (PRIMARY object) -----------------------------------------
    def ensure_case(self, question_id: str) -> str:
        r = self.db.one("SELECT id FROM investigation_cases WHERE question_id=?", (question_id,))
        if r:
            return r["id"]
        cid = new_id("case")
        self.db.x("INSERT INTO investigation_cases(id, question_id, status, created_ts) VALUES (?,?,?,?)",
                  (cid, question_id, "open", now_ts()))
        return cid

    def get_case(self, case_id: str) -> Optional[dict]:
        r = self.db.one("SELECT * FROM investigation_cases WHERE id=?", (case_id,))
        return dict(r) if r else None

    def case_for_question(self, question_id: str) -> Optional[str]:
        r = self.db.one("SELECT id FROM investigation_cases WHERE question_id=?", (question_id,))
        return r["id"] if r else None

    # --- event stream ----------------------------------------------------
    def append_event(self, case_id: str, session_id: Optional[str], event_type: str, payload: dict) -> str:
        row = self.db.one("SELECT COALESCE(MAX(seq), 0) m FROM investigation_events WHERE case_id=?", (case_id,))
        seq = (row["m"] or 0) + 1
        eid = new_id("ev")
        self.db.x("INSERT INTO investigation_events(id, case_id, session_id, seq, event_type, payload, ts)"
                  " VALUES (?,?,?,?,?,?,?)",
                  (eid, case_id, session_id, seq, event_type, json.dumps(payload, default=str), now_ts()))
        return eid

    def events_for_case(self, case_id: str, event_type: str | None = None) -> list[dict]:
        if event_type:
            rows = self.db.q("SELECT * FROM investigation_events WHERE case_id=? AND event_type=? ORDER BY seq",
                             (case_id, event_type))
        else:
            rows = self.db.q("SELECT * FROM investigation_events WHERE case_id=? ORDER BY seq", (case_id,))
        out = []
        for r in rows:
            d = dict(r); d["payload"] = json.loads(d["payload"] or "{}"); out.append(d)
        return out

    # --- sessions --------------------------------------------------------
    def save_session(self, s: InvestigationSession) -> None:
        if s.run_kind == "v1":
            self.db.assert_v1_writable(s.question_id)
        payload = {
            "classification": s.classification.model_dump(),
            "retrieval_trace": s.retrieval_trace.model_dump(),
            "graph_traversal_trace": s.graph_traversal_trace.model_dump(),
            "retrieved_chunks": [e.model_dump() for e in s.retrieved_chunks],
            "visited_nodes": s.visited_nodes, "visited_edges": s.visited_edges,
            "root_cause": s.root_cause.model_dump(),
            "hypotheses": [h.model_dump() for h in s.hypotheses],
            "lessons_used": s.lessons_used,
            "confidence_signals": s.confidence_signals.model_dump(),
        }
        self.db.x("INSERT INTO investigation_sessions(id, case_id, question_id, run_kind, goal_type, payload,"
                  " confidence_tier, confidence_score, abstained, answer_text, elapsed_ms, created_ts)"
                  " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                  (s.id, s.case_id, s.question_id, s.run_kind, s.goal_type, json.dumps(payload),
                   s.confidence_tier, s.confidence_score, int(s.abstained), s.answer_text,
                   s.elapsed_ms, now_ts()))
        for st in s.reasoning_steps:
            self.db.x("INSERT INTO reasoning_steps(id, session_id, step_no, stage, input, output,"
                      " evidence_ids, checks_run, check_results, ts) VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (new_id("rs"), s.id, st.step_no, st.stage, st.input, st.output,
                       json.dumps(st.evidence_ids), json.dumps(st.checks_run),
                       json.dumps(st.check_results), now_ts()))
        for la in s.lesson_applications:
            self.db.x("INSERT INTO lesson_application_traces(id, session_id, lesson_id, trigger_match,"
                      " checks_injected, checks_fired, directives_executed, behavior_changes,"
                      " conclusion_before, conclusion_after, ts) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                      (new_id("lat"), s.id, la.lesson_id, la.trigger_match,
                       json.dumps(la.checks_injected), json.dumps(la.checks_fired),
                       json.dumps(la.directives_executed), json.dumps(la.behavior_changes),
                       la.conclusion_before, la.conclusion_after, now_ts()))

    def get_session(self, session_id) -> Optional[InvestigationSession]:
        r = self.db.one("SELECT * FROM investigation_sessions WHERE id=?", (session_id,))
        return self._row_to_session(r) if r else None

    def session_by_question_kind(self, question_id, run_kind) -> Optional[InvestigationSession]:
        r = self.db.one("SELECT * FROM investigation_sessions WHERE question_id=? AND run_kind=?"
                        " ORDER BY created_ts DESC LIMIT 1", (question_id, run_kind))
        return self._row_to_session(r) if r else None

    def sessions_for_case(self, case_id) -> list[InvestigationSession]:
        rows = self.db.q("SELECT * FROM investigation_sessions WHERE case_id=? ORDER BY created_ts", (case_id,))
        return [self._row_to_session(r) for r in rows]

    def reasoning_steps(self, session_id) -> list[dict]:
        rows = self.db.q("SELECT step_no, stage, input, output, evidence_ids, checks_run, check_results"
                         " FROM reasoning_steps WHERE session_id=? ORDER BY step_no", (session_id,))
        out = []
        for r in rows:
            d = dict(r)
            d["evidence_ids"] = json.loads(d["evidence_ids"] or "[]")
            d["checks_run"] = json.loads(d["checks_run"] or "[]")
            d["check_results"] = json.loads(d["check_results"] or "{}")
            out.append(d)
        return out

    def _row_to_session(self, r) -> InvestigationSession:
        p = json.loads(r["payload"])
        steps = [ReasoningStep(**s) for s in
                 [{"step_no": x["step_no"], "stage": x["stage"], "input": x["input"], "output": x["output"],
                   "evidence_ids": x["evidence_ids"], "checks_run": x["checks_run"],
                   "check_results": x["check_results"]} for x in self.reasoning_steps(r["id"])]]
        lats = self.db.q("SELECT * FROM lesson_application_traces WHERE session_id=?", (r["id"],))
        lapps = [LessonApplicationTrace(
            lesson_id=l["lesson_id"], trigger_match=l["trigger_match"],
            checks_injected=json.loads(l["checks_injected"] or "[]"),
            checks_fired=json.loads(l["checks_fired"] or "[]"),
            directives_executed=json.loads(l["directives_executed"] or "[]"),
            behavior_changes=json.loads(l["behavior_changes"] or "[]"),
            conclusion_before=l["conclusion_before"], conclusion_after=l["conclusion_after"])
            for l in lats]
        return InvestigationSession(
            id=r["id"], case_id=r["case_id"], question_id=r["question_id"], run_kind=r["run_kind"],
            goal_type=r["goal_type"], classification=ClassifyResult(**p["classification"]),
            retrieval_trace=RetrievalTrace(**p["retrieval_trace"]),
            graph_traversal_trace=GraphTraversalTrace(**p["graph_traversal_trace"]),
            retrieved_chunks=[Evidence(**e) for e in p["retrieved_chunks"]],
            visited_nodes=p["visited_nodes"], visited_edges=p["visited_edges"], reasoning_steps=steps,
            hypotheses=[Hypothesis(**h) for h in p["hypotheses"]], root_cause=RootCause(**p["root_cause"]),
            lessons_used=p["lessons_used"], lesson_applications=lapps,
            confidence_signals=ConfidenceSignals(**p.get("confidence_signals", {})),
            confidence_tier=r["confidence_tier"], confidence_score=r["confidence_score"],
            abstained=bool(r["abstained"]), answer_text=r["answer_text"], elapsed_ms=r["elapsed_ms"])

    # --- expert answers --------------------------------------------------
    def save_expert(self, ea: ExpertAnswer) -> str:
        self.db.x("INSERT OR REPLACE INTO expert_answers(id, question_id, text, expert_evidence_set,"
                  " true_root_cause, expert_reasoning, ground_truth_source, ts) VALUES (?,?,?,?,?,?,?,?)",
                  (ea.id, ea.question_id, ea.text, json.dumps(ea.expert_evidence_set),
                   ea.true_root_cause, ea.expert_reasoning, ea.ground_truth_source, now_ts()))
        return ea.id

    def expert_by_question(self, question_id) -> Optional[ExpertAnswer]:
        r = self.db.one("SELECT * FROM expert_answers WHERE question_id=?", (question_id,))
        if not r:
            return None
        return ExpertAnswer(id=r["id"], question_id=r["question_id"], text=r["text"],
                            expert_evidence_set=json.loads(r["expert_evidence_set"] or "[]"),
                            true_root_cause=r["true_root_cause"] or "",
                            expert_reasoning=r["expert_reasoning"] or "",
                            ground_truth_source=r["ground_truth_source"] or "")

    # --- learning events -------------------------------------------------
    def save_learning_event(self, question_id, v1_session_id, expert_answer_id,
                            gap: GapAnalysis, expert_validated=True) -> str:
        leid = new_id("le")
        self.db.x("INSERT INTO learning_events(id, question_id, v1_session_id, expert_answer_id,"
                  " missing_evidence, missing_evidence_categories, missing_reasoning, root_cause_gap,"
                  " stopped_at_symptom, severity, expert_validated, created_ts)"
                  " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                  (leid, question_id, v1_session_id, expert_answer_id, json.dumps(gap.missing_evidence),
                   json.dumps(gap.missing_evidence_categories), gap.missing_reasoning, gap.root_cause_gap,
                   int(gap.stopped_at_symptom), gap.severity, int(expert_validated), now_ts()))
        return leid

    def get_learning_event(self, leid) -> Optional[dict]:
        r = self.db.one("SELECT * FROM learning_events WHERE id=?", (leid,))
        if not r:
            return None
        d = dict(r)
        d["missing_evidence"] = json.loads(d["missing_evidence"] or "[]")
        d["missing_evidence_categories"] = json.loads(d["missing_evidence_categories"] or "[]")
        return d
