"""Tests for the hardening features: composition, conflict, events, attribution."""
from elore.platform.embedding import Embedder, default_embedder
from elore.reasoning.strategy import base_procedure
from elore.schemas import (
    EV_LESSON_APPLIED,
    EV_LESSON_DISTILLED,
    EV_QUESTION_RECEIVED,
    EV_V2_COMPLETED,
    InvestigationDirective,
    Lesson,
    Procedure,
    TraversalSpec,
)


def _blob():
    return Embedder.to_blob(default_embedder().embed_one("why was a release delayed"))


def _lesson(lid, checks, cats, selection="earliest_blocking_cause_in_time", priority=100, guard=None):
    return Lesson(
        id=lid, source_learning_event_id="le", trigger_class="release_delay",
        trigger_entity_types=["release"], applicability_guard=guard if guard is not None else ["release"],
        priority=priority, directive_text="entity-free directive",
        procedure=Procedure(goal_type="causal_root_cause",
                            traversal_spec=TraversalSpec(edge_types=["caused_by", "blocks"]),
                            validation_checks=checks, selection_rule=selection,
                            investigation_directives=[InvestigationDirective(
                                when_check_fails="terminal_cause_is_earliest",
                                inspect_evidence_categories=cats)]))


def test_lesson_composition_unions_fragments(app):
    pm = app.engine.procedural
    pm.save_lesson(_lesson("LA", ["terminal_cause_is_earliest"], ["freeze_calendar"]), _blob())
    pm.save_lesson(_lesson("LB", ["chain_is_grounded"], ["approval_logs"]), _blob())
    merged, applied, conflicts = pm.compose("release_delay", "why was release x delayed", 0.9,
                                            ["release"], base_procedure("release_delay"))
    assert len(applied) == 2
    assert {"terminal_cause_is_earliest", "chain_is_grounded"} <= set(merged.validation_checks)
    cats = {c for d in merged.investigation_directives for c in d.inspect_evidence_categories}
    assert {"freeze_calendar", "approval_logs"} <= cats
    assert conflicts == []


def test_lesson_conflict_resolved_by_priority(app):
    pm = app.engine.procedural
    pm.save_lesson(_lesson("LC", ["terminal_cause_is_earliest"], ["x"], selection="most_recent", priority=200), _blob())
    pm.save_lesson(_lesson("LD", ["terminal_cause_is_earliest"], ["y"], selection="earliest_blocking_cause_in_time", priority=100), _blob())
    merged, applied, conflicts = pm.compose("release_delay", "why was release x delayed", 0.9,
                                            ["release"], base_procedure("release_delay"))
    assert len(applied) == 2
    assert merged.selection_rule == "most_recent"          # higher priority wins
    assert any(c["field"] == "selection_rule" and c["winner"] == "LC" for c in conflicts)


def test_applicability_guard_excludes_irrelevant(app):
    pm = app.engine.procedural
    pm.save_lesson(_lesson("LE", ["terminal_cause_is_earliest"], ["z"], guard=["incident"]), _blob())
    merged, applied, conflicts = pm.compose("release_delay", "why was release x delayed", 0.9,
                                            ["release"], base_procedure("release_delay"))
    assert applied == []     # guard requires an 'incident' entity type, not present


def test_supersession_deactivates_same_signature(app):
    pm = app.engine.procedural
    pm.save_lesson(_lesson("L1", ["terminal_cause_is_earliest"], ["freeze_calendar"]), _blob())
    pm.save_lesson(_lesson("L2", ["terminal_cause_is_earliest"], ["freeze_calendar"]), _blob())
    active = [r["lesson"].id for r in pm.all_active()]
    assert "L2" in active and "L1" not in active     # same signature -> L2 supersedes L1


def test_event_stream_records_lifecycle(app):
    out = app.full_learning_cycle("q_rel23")
    case_id = out["case_id"]
    types = {e["event_type"] for e in app.engine.episodic.events_for_case(case_id)}
    assert {EV_QUESTION_RECEIVED, EV_LESSON_DISTILLED, EV_LESSON_APPLIED, EV_V2_COMPLETED} <= types
    # events are ordered by seq for replay
    seqs = [e["seq"] for e in app.engine.episodic.events_for_case(case_id)]
    assert seqs == sorted(seqs)


def test_attribution_chain_persisted(app):
    out = app.full_learning_cycle("q_rel23")
    chains = app.engine.procedural.chains_for_lesson(out["lesson_id"])
    assert len(chains) == 1 and chains[0]["helpful"] == 1
    assert len(app.engine.procedural.chain_links(chains[0]["id"])) == 8
