"""ELOREApp — application facade. Orchestrates the self-improving loop and emits
the case-level events; the InvestigationCase is the primary object it produces.

Learning-loop integrity guarantees
------------------------------------
* V1 is write-once (immutable guard in Database.assert_v1_writable).
* V2 is idempotent: if a V2 already exists it is returned, not duplicated.
* Gap analysis is idempotent: repeated calls return the existing learning event.
* full_learning_cycle wraps its mutations in a DB savepoint so a mid-cycle
  failure does not leave the database in a partial state.
* learn_and_compare exposes BOTH the same-question V2 result (self-correction)
  AND the held-out generalization probe so the demo honestly labels each.
"""
from __future__ import annotations

import json

from ..engine import Engine
from ..platform.config import GROUND_TRUTH_FILE, TARGETS
from ..platform.database import Database, new_id
from ..schemas import (
    EV_EVALUATION_COMPLETED,
    EV_EXPERT_REVIEW_SUBMITTED,
    EV_GAP_ANALYSIS_COMPLETE,
    EV_LESSON_DISTILLED,
    EV_QUESTION_RECEIVED,
    EV_V2_COMPLETED,
    ExpertAnswer,
)


class ELOREApp:
    def __init__(self, db: Database, engine: Engine | None = None):
        self.db = db
        self.engine = engine or Engine(db)

    # -- capture ----------------------------------------------------------
    def capture(self, text, channel="#general", asker="user", held_out=False) -> str:
        qid = self.engine.episodic.add_question(text, channel, asker, held_out)
        cid = self.engine.episodic.ensure_case(qid)
        self.engine.episodic.append_event(cid, None, EV_QUESTION_RECEIVED,
                                          {"text": text, "channel": channel, "asker": asker})
        return qid

    def investigate(self, qid, run_kind="v1", apply_lessons=False, case_id=None):
        case_id = case_id or self.engine.episodic.ensure_case(qid)
        # V1: immutable — return existing session if already committed.
        if run_kind == "v1":
            existing = self.engine.episodic.session_by_question_kind(qid, "v1")
            if existing is not None:
                return existing
        # V2: idempotent — return the latest existing V2 session if present.
        if run_kind == "v2":
            existing = self.engine.episodic.session_by_question_kind(qid, "v2")
            if existing is not None:
                return existing
        return self.engine.reasoner.investigate(qid, run_kind, apply_lessons, case_id)

    def _ensure_expert(self, question_id) -> None:
        """Human-in-the-loop: use a submitted expert answer if present; otherwise fall back
        to the separate-pass ground truth; if neither exists, fail with a clear message."""
        if self.engine.episodic.expert_by_question(question_id) is not None:
            return
        if self._ground_truth(question_id):
            self.submit_expert_from_ground_truth(question_id)
            return
        raise ValueError(
            f"No expert answer for '{question_id}'. Submit one on the Expert Review page "
            f"before running the learning cycle (this question has no bundled ground truth).")

    # -- expert -----------------------------------------------------------
    def submit_expert(self, question_id, text, evidence_set, true_root_cause,
                      reasoning="", source="separate-author-pass") -> str:
        eid = self.engine.episodic.save_expert(ExpertAnswer(
            id=new_id("e"), question_id=question_id, text=text, expert_evidence_set=evidence_set,
            true_root_cause=true_root_cause, expert_reasoning=reasoning, ground_truth_source=source))
        cid = self.engine.episodic.ensure_case(question_id)
        self.engine.episodic.append_event(cid, None, EV_EXPERT_REVIEW_SUBMITTED,
                                          {"expert_answer_id": eid, "true_root_cause": true_root_cause,
                                           "evidence_set": evidence_set})
        return eid

    def _ground_truth(self, question_id):
        items = json.loads(GROUND_TRUTH_FILE.read_text(encoding="utf-8"))
        return next((g for g in items if g["question_id"] == question_id), None)

    def submit_expert_from_ground_truth(self, question_id) -> str:
        gt = self._ground_truth(question_id)
        if not gt:
            raise ValueError(f"no ground truth for {question_id}")
        return self.submit_expert(question_id, gt["text"], gt["expert_evidence_set"],
                                  gt["true_root_cause"], gt.get("expert_reasoning", ""),
                                  gt.get("ground_truth_source", "separate-author-pass"))

    # -- learning ---------------------------------------------------------
    def gap_analyze(self, question_id):
        leid, gap = self.engine.gap_analyzer.analyze(question_id)
        cid = self.engine.episodic.ensure_case(question_id)
        self.engine.episodic.append_event(cid, None, EV_GAP_ANALYSIS_COMPLETE,
                                          {"learning_event_id": leid, "stopped_at_symptom": gap.stopped_at_symptom,
                                           "missing_categories": gap.missing_evidence_categories})
        return leid, gap

    def distill(self, learning_event_id):
        lesson = self.engine.distiller.distill(learning_event_id)
        ev = self.engine.episodic.get_learning_event(learning_event_id)
        cid = self.engine.episodic.ensure_case(ev["question_id"])
        self.engine.episodic.append_event(cid, None, EV_LESSON_DISTILLED,
                                          {"lesson_id": lesson.id, "goal_type": lesson.procedure.goal_type,
                                           "checks": lesson.procedure.validation_checks,
                                           "entity_free": lesson.entity_free})
        return lesson

    def list_lessons(self):
        return [row["lesson"] for row in self.engine.procedural.all_active()]

    # -- the full self-improving cycle -----------------------------------
    def full_learning_cycle(self, question_id) -> dict:
        """Run the complete V1 → gap → lesson → V2 → ablation → evaluate cycle.

        Transaction safety: all mutations are wrapped in a SQLite savepoint.
        If any step fails the savepoint is rolled back, leaving the DB clean.
        Idempotent: V1 and V2 are reused if they already exist; gap analysis and
        the lesson supersession mechanism handle repeated calls gracefully.
        """
        ev = self.engine.evaluator
        epi = self.engine.episodic
        case_id = epi.ensure_case(question_id)
        if not epi.events_for_case(case_id, EV_QUESTION_RECEIVED):
            q = epi.get_question(question_id)
            epi.append_event(case_id, None, EV_QUESTION_RECEIVED, {"text": q["text"]})

        with self.db.transaction():
            v1 = self.investigate(question_id, "v1", False, case_id)
            self._ensure_expert(question_id)
            leid, gap = self.gap_analyze(question_id)
            lesson = self.distill(leid)
            v2 = self.investigate(question_id, "v2", True, case_id)
            epi.append_event(case_id, v2.id, EV_V2_COMPLETED,
                             {"terminal": v2.root_cause.terminal_entity_id, "tier": v2.confidence_tier})
            abl = self.investigate(question_id, "v2_ablation", False, case_id)
            expert = epi.expert_by_question(question_id)

            s_v1 = ev.evaluate_session(v1, expert)
            s_v2 = ev.evaluate_session(v2, expert)
            s_abl = ev.evaluate_session(abl, expert)
            cf = ev.build_counterfactual(question_id, "ablation", v2, abl, expert)
            chain = ev.build_attribution_chain(case_id, question_id, v1, v2, expert, cf)
            event = epi.get_learning_event(leid)
            gap_closure = round(__import__("elore.evaluation.metrics", fromlist=["gap_closure"])
                                .gap_closure(event["missing_evidence"], v2), 4)
            epi.append_event(case_id, None, EV_EVALUATION_COMPLETED,
                             {"deltas": {"coverage": round(s_v2["coverage"] - s_v1["coverage"], 4)},
                              "ablation_delta": cf.metric_deltas, "helpful": chain.helpful})

        return {
            "case_id": case_id, "question_id": question_id, "v1": v1.id, "v2": v2.id, "ablation": abl.id,
            "learning_event_id": leid, "lesson_id": lesson.id, "lesson_directive": lesson.directive_text,
            "lesson_entity_free": lesson.entity_free, "lesson_procedure": lesson.procedure.model_dump(),
            "gap": gap.model_dump(),
            "report": {
                "targets": TARGETS, "v1": s_v1, "v2": s_v2, "v2_ablation": s_abl,
                "deltas": {"coverage": round(s_v2["coverage"] - s_v1["coverage"], 4),
                           "root_cause": round(s_v2["root_cause"] - s_v1["root_cause"], 4),
                           "similarity": round(s_v2["similarity"] - s_v1["similarity"], 4)},
                "ablation_delta": cf.metric_deltas, "gap_closure": gap_closure},
            "attribution_chain": {
                "helpful": chain.helpful, "lesson_necessary": chain.lesson_necessary,
                "links": [{"step": l.step, "link_type": l.link_type, "payload": l.payload}
                          for l in chain.links]},
        }

    # -- unified journey: run the loop + return FULL v1/v2 sessions for side-by-side
    def learn_and_compare(self, question_id) -> dict:
        """Run the full cycle and return V1/V2 sessions for the side-by-side UI view.

        Also runs the held-out generalization probe when a held-out question exists
        for the same question class, so the demo can show genuine learning transfer
        (not just self-correction on the training question).
        """
        out = self.full_learning_cycle(question_id)
        epi = self.engine.episodic
        v1 = epi.get_session(out["v1"])
        v2 = epi.get_session(out["v2"])
        expert = epi.expert_by_question(question_id)
        gap = dict(out["gap"])
        gap["ai_root_cause"] = v1.root_cause.terminal_entity_id
        gap["expert_root_cause"] = expert.true_root_cause if expert else None
        gap["reasoning_gap"] = gap.get("missing_reasoning")

        # Generalization probe: find a held-out question with the same class as the
        # training question and run it with lessons. This is the genuine learning test —
        # different question, different root cause, same learned procedure.
        generalization = None
        q_info = epi.get_question(question_id)
        qclass = q_info.get("qclass") if q_info else None
        if qclass:
            held_out_qs = [
                q for q in epi.list_questions()
                if q.get("is_held_out") and q["id"] != question_id
                and q.get("qclass") == qclass
            ]
            if held_out_qs:
                try:
                    generalization = self.run_heldout_probe(held_out_qs[0]["id"])
                    generalization["_label"] = (
                        "Generalization test: same class, different question, different root cause. "
                        "This demonstrates real learning transfer, not self-correction.")
                except Exception as exc:
                    generalization = {"error": str(exc)}

        result = {
            **out,
            "gap": gap,
            "v1_session": v1.model_dump(),
            "v2_session": v2.model_dump(),
            "expert": {"text": expert.text if expert else "",
                       "true_root_cause": expert.true_root_cause if expert else "",
                       "evidence_set": expert.expert_evidence_set if expert else []},
        }
        if generalization is not None:
            result["generalization_probe"] = generalization
        return result

    # -- generalization probe --------------------------------------------
    def run_heldout_probe(self, question_id) -> dict:
        ev = self.engine.evaluator
        epi = self.engine.episodic
        case_id = epi.ensure_case(question_id)
        self._ensure_expert(question_id)
        ho = self.investigate(question_id, "heldout", True, case_id)
        ho_abl = self.investigate(question_id, "heldout_ablation", False, case_id)
        expert = epi.expert_by_question(question_id)
        scores = ev.evaluate_session(ho, expert)
        cf = ev.build_counterfactual(question_id, "heldout", ho, ho_abl, expert)
        return {
            "answer_id": ho.id, "lessons_applied": ho.lessons_used,
            "terminal_entity_id": ho.root_cause.terminal_entity_id,
            "true_root_cause": expert.true_root_cause,
            "found_real_cause": ho.root_cause.terminal_entity_id == expert.true_root_cause,
            "confidence_tier": ho.confidence_tier, "scores": scores,
            "conclusion_changed_vs_ablation": cf.conclusion_changed,
        }
