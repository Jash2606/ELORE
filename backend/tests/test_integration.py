"""Integration + learning-loop + generalization + goal-type coverage tests."""
import pytest

from elore.platform.config import RESPONSE_TIME_BUDGET_S
from elore.schemas import CHECK_TERMINAL_IS_EARLIEST


def test_v1_immutable_and_symptom_level(app):
    v1 = app.investigate("q_rel23", run_kind="v1", apply_lessons=False)
    assert app.engine.episodic.expert_by_question("q_rel23") is None
    assert v1.confidence_tier == "MEDIUM"
    assert v1.root_cause.terminal_entity_id == "ticket:MER-088"
    assert v1.root_cause.answer_complete is False


def test_full_cycle_v2_beats_v1(app):
    r = app.full_learning_cycle("q_rel23")["report"]
    assert r["v1"]["coverage"] == pytest.approx(0.5)
    assert r["v2"]["coverage"] == pytest.approx(1.0)
    assert r["v1"]["root_cause"] == 0.0 and r["v2"]["root_cause"] == 1.0
    assert r["deltas"]["coverage"] >= 0.20


def test_lesson_is_generalized_procedure(app):
    out = app.full_learning_cycle("q_rel23")
    proc = out["lesson_procedure"]
    assert proc["goal_type"] == "causal_root_cause"
    assert CHECK_TERMINAL_IS_EARLIEST in proc["validation_checks"]
    assert "bfs_depth" not in proc and "boost_source_types" not in proc
    assert out["lesson_entity_free"] is True


def test_attribution_chain_eight_links(app):
    out = app.full_learning_cycle("q_rel23")
    chain = out["attribution_chain"]
    assert chain["helpful"] is True and chain["lesson_necessary"] is True
    types = [l["link_type"] for l in chain["links"]]
    assert types == ["LESSON_APPLIED", "PROCEDURE_STEP_EXECUTED", "BEHAVIOR_CHANGED", "EVIDENCE_CHANGED",
                     "REASONING_CHANGED", "ROOT_CAUSE_CHANGED", "OUTCOME_CHANGED", "ABLATION_CONFIRMED"]
    rc = next(l for l in chain["links"] if l["link_type"] == "REASONING_CHANGED")
    assert rc["payload"]["v1_terminal"] == "ticket:MER-088"
    assert rc["payload"]["v2_terminal"] == "freeze:FC-22"


def test_ablation_isolates_lesson(app):
    r = app.full_learning_cycle("q_rel23")["report"]
    assert r["v2_ablation"]["coverage"] == pytest.approx(0.5)
    assert r["ablation_delta"]["coverage"] >= 0.20


def test_generalization_transfer_not_conclusion(app):
    app.full_learning_cycle("q_rel23")
    ho = app.run_heldout_probe("q_rel31")
    assert ho["lessons_applied"]
    assert ho["terminal_entity_id"] == "person:carol" != "freeze:FC-22"
    assert ho["found_real_cause"] is True
    assert ho["conclusion_changed_vs_ablation"] is True


def test_goal_type_coverage(app):
    cases = {
        "q_inc101": ("causal_root_cause", "ticket:MER-101"),     # V1 stops at the symptom ticket
        "q_own_ranking": ("entity_lookup", "person:gita"),
        "q_dep_checkout": ("subgraph_enumeration", None),
        "q_dec_backoff": ("rationale_retrieval", "decision:adr-003"),
    }
    sessions = {}
    for qid, (goal, terminal) in cases.items():
        s = app.investigate(qid, run_kind="v1", apply_lessons=False)
        sessions[qid] = s
        assert s.goal_type == goal
        if terminal:
            assert s.root_cause.terminal_entity_id == terminal
    # enumeration returns a set of members
    assert {"service:payments-api", "service:ledger-service", "service:postgres-primary"} \
        <= set(sessions["q_dep_checkout"].root_cause.members)


def test_scenario_coverage_all_six(app):
    qids = [q["id"] for q in app.engine.episodic.list_questions()]
    assert len(qids) == 13
    for qid in qids:
        s = app.investigate(qid, run_kind="v1", apply_lessons=False)
        assert s.answer_text and s.confidence_tier in {"HIGH", "MEDIUM", "LOW", "ABSTAIN"}


def test_response_time_budget(app):
    s = app.investigate("q_rel23", run_kind="v1", apply_lessons=False)
    assert s.elapsed_ms / 1000.0 < RESPONSE_TIME_BUDGET_S


def test_session_aggregate_and_trace(app):
    s = app.investigate("q_rel23", run_kind="v1", apply_lessons=False)
    fetched = app.engine.episodic.get_session(s.id)
    assert fetched is not None and fetched.case_id == s.case_id
    stages = [t["stage"] for t in app.engine.episodic.reasoning_steps(s.id)]
    assert stages == ["classify", "plan", "retrieve", "investigate", "synthesize_validate"]
