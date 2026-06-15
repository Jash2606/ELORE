"""Evaluator — scores sessions, persists the counterfactual, and builds the
AttributionChain: Lesson -> Behavior -> Evidence -> Reasoning -> Root cause ->
Outcome -> Ablation, each link citing the InvestigationEvents that evidence it.
"""
from __future__ import annotations

from . import metrics as M
from ..memory.episodic import EpisodicMemory
from ..memory.procedural import ProceduralMemory
from ..platform.database import Database, new_id, now_ts
from ..platform.llm import BaseLLM, get_llm
from ..schemas import (
    EV_ANSWER_GENERATED,
    EV_GRAPH_TRAVERSAL_COMPLETE,
    EV_LESSON_APPLIED,
    AttributionChain,
    AttributionLink,
    CounterfactualTrace,
    ExpertAnswer,
    InvestigationSession,
)


class Evaluator:
    def __init__(self, db: Database, episodic: EpisodicMemory, procedural: ProceduralMemory,
                 llm: BaseLLM | None = None):
        self.db = db
        self.episodic = episodic
        self.procedural = procedural
        self.llm = llm or get_llm()

    def evaluate_session(self, session: InvestigationSession, expert: ExpertAnswer, record=True) -> dict:
        cov = round(M.coverage(session, expert), 4)
        rc = round(M.rc_match(session, expert), 4)
        sim = round(M.similarity(self.llm, session, expert), 4)
        scores = {
            "coverage": cov,
            # Only report root_cause for question types that actually have one.
            # For enumeration questions (true_root_cause="") this is explicitly None
            # so dashboards don't average zeros in with causal questions.
            "root_cause": rc if M.rc_match_applicable(expert) else None,
            "similarity": sim,
            "similarity_available": sim > 0.0,  # False when stub backend is in use
            "response_time_s": round(session.elapsed_ms / 1000.0, 4),
        }
        if record:
            for name, value in scores.items():
                if value is None or isinstance(value, bool):
                    continue
                self.db.x("INSERT INTO metrics(id, question_id, run_kind, name, value, ts)"
                          " VALUES (?,?,?,?,?,?)",
                          (new_id("m"), session.question_id, session.run_kind, name, value, now_ts()))
        return scores

    def build_counterfactual(self, question_id, kind, with_lesson: InvestigationSession,
                             without_lesson: InvestigationSession, expert: ExpertAnswer) -> CounterfactualTrace:
        import json
        cf = CounterfactualTrace(
            id=new_id("cf"), question_id=question_id, kind=kind,
            with_lesson_session=with_lesson.id, without_lesson_session=without_lesson.id,
            metric_deltas={
                "coverage": round(M.coverage(with_lesson, expert) - M.coverage(without_lesson, expert), 4),
                "root_cause": round(M.rc_match(with_lesson, expert) - M.rc_match(without_lesson, expert), 4)},
            conclusion_changed=(with_lesson.root_cause.terminal_entity_id
                                != without_lesson.root_cause.terminal_entity_id))
        self.db.x("INSERT INTO counterfactual_traces(id, question_id, kind, with_lesson_session,"
                  " without_lesson_session, metric_deltas, conclusion_changed, ts) VALUES (?,?,?,?,?,?,?,?)",
                  (cf.id, cf.question_id, cf.kind, cf.with_lesson_session, cf.without_lesson_session,
                   json.dumps(cf.metric_deltas), int(cf.conclusion_changed), now_ts()))
        return cf

    def build_attribution_chain(self, case_id, question_id, v1: InvestigationSession,
                                v2: InvestigationSession, expert: ExpertAnswer,
                                cf: CounterfactualTrace) -> AttributionChain:
        lesson_id = v2.lessons_used[0] if v2.lessons_used else ""
        ev = lambda t: [e["id"] for e in self.episodic.events_for_case(case_id, t)
                        if e["session_id"] == v2.id]
        la_events = ev(EV_LESSON_APPLIED)
        gt_events = ev(EV_GRAPH_TRAVERSAL_COMPLETE)
        ans_events = ev(EV_ANSWER_GENERATED)

        behavior = [b for app in v2.lesson_applications for b in app.behavior_changes]
        fired = [c for app in v2.lesson_applications for c in app.checks_fired]
        directives = [d for app in v2.lesson_applications for d in app.directives_executed]
        before = {"coverage": M.coverage(v1, expert), "root_cause": M.rc_match(v1, expert)}
        after = {"coverage": M.coverage(v2, expert), "root_cause": M.rc_match(v2, expert)}
        new_sources = sorted(set(v2.evidence_sources()) - set(v1.evidence_sources()))
        match = v2.lesson_applications[0].trigger_match if v2.lesson_applications else "class"

        lesson_necessary = cf.metric_deltas.get("coverage", 0) > 0 or cf.metric_deltas.get("root_cause", 0) > 0
        helpful = (after["coverage"] > before["coverage"] or after["root_cause"] > before["root_cause"]) \
            and lesson_necessary

        links = [
            AttributionLink(step=1, link_type="LESSON_APPLIED",
                            payload={"lesson_id": lesson_id, "trigger_match": match}, source_event_ids=la_events),
            AttributionLink(step=2, link_type="PROCEDURE_STEP_EXECUTED",
                            payload={"checks_fired": fired, "directives_executed": directives},
                            source_event_ids=la_events),
            AttributionLink(step=3, link_type="BEHAVIOR_CHANGED",
                            payload={"behavior_changes": behavior}, source_event_ids=la_events),
            AttributionLink(step=4, link_type="EVIDENCE_CHANGED",
                            payload={"evidence_newly_discovered": new_sources}, source_event_ids=gt_events),
            AttributionLink(step=5, link_type="REASONING_CHANGED",
                            payload={"v1_terminal": v1.root_cause.terminal_entity_id,
                                     "v2_terminal": v2.root_cause.terminal_entity_id,
                                     "v1_earliest": v1.root_cause.answer_complete,
                                     "v2_earliest": v2.root_cause.answer_complete},
                            source_event_ids=ans_events),
            AttributionLink(step=6, link_type="ROOT_CAUSE_CHANGED",
                            payload={"from": v1.root_cause.terminal_entity_id,
                                     "to": v2.root_cause.terminal_entity_id}, source_event_ids=ans_events),
            AttributionLink(step=7, link_type="OUTCOME_CHANGED",
                            payload={"before": {k: round(x, 4) for k, x in before.items()},
                                     "after": {k: round(x, 4) for k, x in after.items()}}),
            AttributionLink(step=8, link_type="ABLATION_CONFIRMED",
                            payload={"metric_deltas": cf.metric_deltas, "lesson_necessary": lesson_necessary,
                                     "counterfactual_id": cf.id}),
        ]
        chain = AttributionChain(id=new_id("chain"), case_id=case_id, question_id=question_id,
                                 lesson_id=lesson_id, helpful=helpful, lesson_necessary=lesson_necessary,
                                 counterfactual_id=cf.id, links=links)
        self.procedural.save_attribution_chain(chain)
        return chain
