"""Unit tests for the hardened engine pieces."""
import numpy as np
import pytest

from elore.evaluation import metrics as M
from elore.learning import is_entity_free
from elore.memory.episodic import EpisodicMemory
from elore.platform.database import ImmutableSessionError
from elore.platform.embedding import Embedder, cosine_topk
from elore.reasoning.strategy import base_procedure, decide_confidence
from elore.reasoning.validation import ValidationEngine
from elore.schemas import (
    CHECK_SINGLE_OWNER,
    CHECK_TERMINAL_IS_EARLIEST,
    ClassifyResult,
    ConfidenceSignals,
    Evidence,
    ExpertAnswer,
    GraphTraversalTrace,
    InvestigationSession,
    RetrievalTrace,
    RootCause,
)


def test_embedding_roundtrip_and_rank():
    emb = Embedder(backend="hashing")
    v = emb.embed_one("release delayed by a freeze")
    assert np.allclose(v, Embedder.from_blob(Embedder.to_blob(v), emb.dim))
    mat = emb.embed(["payments owned by bob", "release delayed", "freeze blocked deploy"])
    assert cosine_topk(emb.embed_one("who owns payments"), mat, 3)[0][0] == 0


def test_entity_guard():
    banned = ["Release 2.3", "FC-22", "carol"]
    assert is_entity_free("trace to the earliest evidenced cause", banned)
    assert not is_entity_free("blame FC-22", banned)
    assert not is_entity_free("usually release 2.3", banned)


def test_base_procedure_goal_types():
    assert base_procedure("release_delay").goal_type == "causal_root_cause"
    assert base_procedure("ownership").goal_type == "entity_lookup"
    assert base_procedure("dependency_mapping").goal_type == "subgraph_enumeration"
    assert base_procedure("design_decision").goal_type == "rationale_retrieval"


def test_confidence_table():
    # base (no validation attempted) caps at MEDIUM even if complete
    assert decide_confidence(ConfidenceSignals(grounded=True, answer_complete=True)) == "MEDIUM"
    # validated + complete + no contradiction -> HIGH
    assert decide_confidence(ConfidenceSignals(grounded=True, validation_attempted=True,
                                               validation_passed=True, answer_complete=True)) == "HIGH"
    # contradiction caps at LOW
    assert decide_confidence(ConfidenceSignals(grounded=True, no_contradiction=False)) == "LOW"
    # failed validation -> LOW
    assert decide_confidence(ConfidenceSignals(grounded=True, validation_attempted=True,
                                               validation_passed=False)) == "LOW"
    # no evidence -> ABSTAIN
    assert decide_confidence(ConfidenceSignals(grounded=False)) == "ABSTAIN"


def test_validation_checks(app):
    ve = ValidationEngine(app.engine.retrieval, app.engine.graph)
    assert ve.run(CHECK_TERMINAL_IS_EARLIEST, {"terminal": "ticket:MER-088"}) is False
    assert ve.run(CHECK_TERMINAL_IS_EARLIEST, {"terminal": "freeze:FC-22"}) is True
    assert ve.run(CHECK_SINGLE_OWNER, {"owner_persons": ["person:bob"]}) is True
    assert ve.run(CHECK_SINGLE_OWNER, {"owner_persons": ["person:bob", "person:carol"]}) is False


def test_entity_resolve(app):
    assert "release:2.3" in app.engine.retrieval.resolve_entities("Why was release 2.3 delayed?")
    assert app.engine.retrieval.resolve_entities("nothing here") == []


def _session(case_id, run_kind="v1"):
    return InvestigationSession(
        id="s1", case_id=case_id, question_id="q_rel23", run_kind=run_kind,
        classification=ClassifyResult(qclass="release_delay", confidence=0.9),
        retrieval_trace=RetrievalTrace(query="x", embed_backend="hashing", top_k=2),
        graph_traversal_trace=GraphTraversalTrace(),
        retrieved_chunks=[Evidence(chunk_id="c", source_id="src_jira_mer088", source_type="jira",
                                   text="", score=1.0, via="cosine")],
        root_cause=RootCause(terminal_entity_id="ticket:MER-088"), confidence_tier="MEDIUM", answer_text="x")


def test_immutable_v1_guard(db):
    epi = EpisodicMemory(db)
    cid = epi.ensure_case("q_rel23")
    epi.save_session(_session(cid, "v1"))
    s2 = _session(cid, "v1"); s2.id = "s2"
    with pytest.raises(ImmutableSessionError):
        epi.save_session(s2)


def test_metric_math():
    s = InvestigationSession(
        id="sx", case_id="c", question_id="q_rel23", run_kind="v2",
        classification=ClassifyResult(qclass="release_delay", confidence=0.9),
        retrieval_trace=RetrievalTrace(query="x", embed_backend="hashing", top_k=2),
        graph_traversal_trace=GraphTraversalTrace(),
        retrieved_chunks=[
            Evidence(chunk_id="a", source_id="src_jira_mer088", source_type="jira", text="", score=1, via="cosine"),
            Evidence(chunk_id="b", source_id="src_freeze_fc22", source_type="freeze_calendar", text="", score=1, via="cosine")],
        root_cause=RootCause(terminal_entity_id="freeze:FC-22",
                             ordered_path=["release:2.3", "ticket:MER-088", "freeze:FC-22"]),
        confidence_tier="HIGH", answer_text="x")
    exp = ExpertAnswer(id="e", question_id="q_rel23", text="x",
                       expert_evidence_set=["src_jira_mer088", "src_freeze_fc22", "src_ci_23", "src_slack_rel23"],
                       true_root_cause="freeze:FC-22")
    assert M.coverage(s, exp) == pytest.approx(0.5)
    assert M.rc_match(s, exp) == 1.0
