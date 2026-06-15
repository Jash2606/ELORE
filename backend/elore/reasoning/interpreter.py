"""Reasoner — a PROCEDURE INTERPRETER (generalized across goal types).

Base procedure (per class): the innate answer shape + traversal, NO checks -> humble
(MEDIUM at best). Composed lesson procedure: checks + reasoning rule + conditional
directives. The GoalAssembler builds the candidate answer; the same check loop runs
over it. Deeper/wider traversal is a CONSEQUENCE of a failed check, not the lesson.
"""
from __future__ import annotations

import time

from ..memory.episodic import EpisodicMemory
from ..memory.graph import GraphStore
from ..memory.procedural import ProceduralMemory
from ..platform.config import BASE_TOP_K
from ..platform.database import Database, new_id
from ..platform.llm import BaseLLM, get_llm
from ..retrieval import Retrieval
from ..schemas import (
    EV_ANSWER_GENERATED,
    EV_CLASSIFICATION_COMPLETE,
    EV_CONFLICT_RESOLVED,
    EV_GRAPH_TRAVERSAL_COMPLETE,
    EV_HYPOTHESIS_GENERATED,
    EV_LESSON_APPLIED,
    EV_RETRIEVAL_COMPLETE,
    ClassifyResult,
    ConfidenceSignals,
    Evidence,
    GraphTraversalTrace,
    InvestigationSession,
    LessonApplicationTrace,
    ReasoningStep,
    RootCause,
)
from .strategy import GoalAssembler, base_procedure, decide_confidence
from .validation import ValidationEngine

_TIER_SCORE = {"HIGH": 0.9, "MEDIUM": 0.6, "LOW": 0.35, "ABSTAIN": 0.1}


class Reasoner:
    def __init__(self, db: Database, retrieval: Retrieval, procedural: ProceduralMemory,
                 episodic: EpisodicMemory, graph: GraphStore, llm: BaseLLM | None = None):
        self.db = db
        self.retrieval = retrieval
        self.procedural = procedural
        self.episodic = episodic
        self.graph = graph
        self.llm = llm or get_llm()
        self.validator = ValidationEngine(retrieval, graph)
        self.assembler = GoalAssembler(retrieval, graph, self.validator)

    def investigate(self, question_id: str, run_kind: str = "v1", apply_lessons: bool = False,
                    case_id: str | None = None) -> InvestigationSession:
        t0 = time.perf_counter()
        session_id = new_id("sess")
        q = self.episodic.get_question(question_id)
        if not q:
            raise ValueError(f"unknown question {question_id}")
        if case_id is None:
            case_id = self.episodic.ensure_case(question_id)
        text = q["text"]

        # -- S1 Classify --------------------------------------------------
        qclass, confidence, hints = self.llm.classify(text)
        targets = self.retrieval.resolve_entities(text, hints)
        if not q.get("qclass"):
            self.episodic.set_classification(question_id, qclass, confidence, targets)
        classification = ClassifyResult(qclass=qclass, confidence=confidence, target_entities=targets)
        self.episodic.append_event(case_id, session_id, EV_CLASSIFICATION_COMPLETE,
                                   {"qclass": qclass, "confidence": confidence, "targets": targets})
        steps = [ReasoningStep(step_no=0, stage="classify", input=text,
                               output=f"qclass={qclass} conf={confidence} targets={targets}")]

        # -- S2 Plan: base procedure (+ composed lessons) -----------------
        target_types = sorted({(self.graph.get_entity(t) or {}).get("type", "") for t in targets} - {""})
        merged = base_procedure(qclass)
        applied: list[tuple] = []
        conflicts: list[dict] = []
        if apply_lessons:
            merged, applied, conflicts = self.procedural.compose(qclass, text, confidence,
                                                                 target_types, merged)
        for c in conflicts:
            self.episodic.append_event(case_id, session_id, EV_CONFLICT_RESOLVED, c)
        steps.append(ReasoningStep(step_no=1, stage="plan", input=f"apply_lessons={apply_lessons}",
                                   output=f"goal_type={merged.goal_type} "
                                          f"checks={merged.validation_checks} "
                                          f"lessons={[l.id for l, _ in applied]}",
                                   checks_run=merged.validation_checks))

        # -- S3 Retrieve (semantic) ---------------------------------------
        cosine_ev, rtrace = self.retrieval.retrieve_chunks(text, k=BASE_TOP_K)
        evidence: dict[str, Evidence] = {e.chunk_id: e for e in cosine_ev}
        self.episodic.append_event(case_id, session_id, EV_RETRIEVAL_COMPLETE,
                                   {"candidates": rtrace.candidates, "selected": rtrace.selected})
        steps.append(ReasoningStep(step_no=2, stage="retrieve", input=f"top_k={BASE_TOP_K}",
                                   output=f"cosine={list(evidence)}", evidence_ids=list(evidence)))

        # -- S4 Investigate: assemble candidate for the goal_type ---------
        cand = self.assembler.assemble(merged.goal_type, targets, merged, text, evidence,
                                       have_proc=bool(applied))
        for e in cand["evidence"]:
            evidence.setdefault(e.chunk_id, e)
        gtrace = GraphTraversalTrace(seeds=targets,
                                     follow_edges=merged.traversal_spec.edge_types,
                                     visited_nodes=cand["ordered_path"] or cand["members"],
                                     traversed_edges=cand["edges"], stop_reason=cand["stop_reason"])
        self.episodic.append_event(case_id, session_id, EV_GRAPH_TRAVERSAL_COMPLETE,
                                   {"goal_type": merged.goal_type, "terminal": cand["terminal"],
                                    "members": cand["members"], "stop_reason": cand["stop_reason"],
                                    "checks_fired": cand["checks_fired"]})
        steps.append(ReasoningStep(step_no=3, stage="investigate", input=f"seeds={targets}",
                                   output=f"goal={merged.goal_type} terminal={cand['terminal']} "
                                          f"members={cand['members']} fired={cand['checks_fired']}",
                                   evidence_ids=list(evidence), checks_run=merged.validation_checks))

        # -- root cause + confidence --------------------------------------
        root = RootCause(goal_type=merged.goal_type, terminal_entity_id=cand["terminal"],
                         ordered_path=cand["ordered_path"], members=cand["members"],
                         grounded=cand["grounded"], answer_complete=cand["answer_complete"],
                         validated=cand["validation_passed"])
        signals = ConfidenceSignals(grounded=cand["grounded"],
                                    validation_attempted=cand["validation_attempted"],
                                    validation_passed=cand["validation_passed"],
                                    answer_complete=cand["answer_complete"],
                                    no_contradiction=cand["no_contradiction"])
        tier = decide_confidence(signals)
        ev_list = sorted(evidence.values(), key=lambda e: -e.score)

        # -- S5 Synthesize + Validate -------------------------------------
        terminal_name = None
        if root.terminal_entity_id and tier != "ABSTAIN":
            ent = self.graph.get_entity(root.terminal_entity_id)
            terminal_name = ent["name"] if ent else root.terminal_entity_id
        synth = self.llm.synthesize(text, ev_list, terminal_name, [l.directive_text for l, _ in applied])
        ev_ids = {e.chunk_id for e in ev_list}
        hyps = [h for h in synth["hypotheses"] if all(eid in ev_ids for eid in h.evidence_ids)]
        self.episodic.append_event(case_id, session_id, EV_HYPOTHESIS_GENERATED,
                                   {"n": len(hyps), "evidence_ids": list(ev_ids)})
        steps.append(ReasoningStep(step_no=4, stage="synthesize_validate",
                                   input=f"signals={signals.model_dump()}",
                                   output=f"confidence={tier} validated={root.validated}",
                                   evidence_ids=list(ev_ids), checks_run=merged.validation_checks,
                                   check_results=signals.model_dump()))

        # -- lesson application traces + events ---------------------------
        lesson_apps = []
        for lesson, match in applied:
            la = LessonApplicationTrace(
                lesson_id=lesson.id, trigger_match=match,
                checks_injected=lesson.procedure.validation_checks, checks_fired=cand["checks_fired"],
                directives_executed=cand["directives_executed"], behavior_changes=cand["behavior_changes"],
                conclusion_before=cand["conclusion_before"], conclusion_after=cand["terminal"])
            lesson_apps.append(la)
            self.procedural.increment_applied(lesson.id)
            self.episodic.append_event(case_id, session_id, EV_LESSON_APPLIED,
                                       {"lesson_id": lesson.id, "trigger_match": match,
                                        "checks_fired": cand["checks_fired"],
                                        "behavior_changes": cand["behavior_changes"],
                                        "conclusion_before": cand["conclusion_before"],
                                        "conclusion_after": cand["terminal"]})

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        self.episodic.append_event(case_id, session_id, EV_ANSWER_GENERATED,
                                   {"terminal": root.terminal_entity_id, "tier": tier,
                                    "validated": root.validated, "run_kind": run_kind})
        session = InvestigationSession(
            id=session_id, case_id=case_id, question_id=question_id, run_kind=run_kind,
            goal_type=merged.goal_type, classification=classification, retrieval_trace=rtrace,
            graph_traversal_trace=gtrace, retrieved_chunks=ev_list, visited_nodes=cand["ordered_path"],
            visited_edges=cand["edges"], reasoning_steps=steps, hypotheses=hyps, root_cause=root,
            lessons_used=[l.id for l, _ in applied], lesson_applications=lesson_apps,
            confidence_tier=tier, confidence_score=_TIER_SCORE[tier], confidence_signals=signals,
            abstained=(tier == "ABSTAIN"), answer_text=synth["answer_text"], elapsed_ms=elapsed_ms)
        self.episodic.save_session(session)
        return session
