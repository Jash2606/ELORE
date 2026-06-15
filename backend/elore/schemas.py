"""Shared domain contracts (Pydantic v2).

Centerpiece: the **Procedure** — procedural investigation knowledge, generalized
across answer shapes via `goal_type` (causal trace / owner lookup / dependency
enumeration / decision-rationale retrieval). A lesson is a Procedure, never
retrieval knobs.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

QClass = Literal["release_delay", "incident", "ownership", "dependency_mapping",
                 "design_decision", "project_blocker", "unknown"]
ConfidenceTier = Literal["HIGH", "MEDIUM", "LOW", "ABSTAIN"]
RunKind = Literal["v1", "v2", "v2_ablation", "heldout", "heldout_ablation"]
RelType = Literal["caused_by", "blocks", "depends_on", "owns"]
GoalType = Literal["causal_root_cause", "entity_lookup", "subgraph_enumeration",
                   "rationale_retrieval"]

# Named validation predicates / reasoning rules.
CHECK_TERMINAL_IS_EARLIEST = "terminal_cause_is_earliest"
CHECK_CHAIN_GROUNDED = "chain_is_grounded"
CHECK_NOT_STATUS_LABEL_ONLY = "conclusion_is_not_status_label_only"
CHECK_SINGLE_OWNER = "single_authoritative_owner"
CHECK_CLOSURE_COMPLETE = "closure_complete"
CHECK_DECISION_CURRENT = "decision_is_current"
CHECK_NO_CONTRADICTION = "no_contradictory_branch"

RULE_EARLIEST_BLOCKING_CAUSE = "earliest_blocking_cause_in_time"
RULE_MOST_AUTHORITATIVE = "most_authoritative"
RULE_MOST_RECENT = "most_recent"
RULE_NONE = "none"

# Event types (unified InvestigationEvent stream)
EV_QUESTION_RECEIVED = "QUESTION_RECEIVED"
EV_CLASSIFICATION_COMPLETE = "CLASSIFICATION_COMPLETE"
EV_RETRIEVAL_COMPLETE = "RETRIEVAL_COMPLETE"
EV_GRAPH_TRAVERSAL_COMPLETE = "GRAPH_TRAVERSAL_COMPLETE"
EV_HYPOTHESIS_GENERATED = "HYPOTHESIS_GENERATED"
EV_ANSWER_GENERATED = "ANSWER_GENERATED"
EV_EXPERT_REVIEW_SUBMITTED = "EXPERT_REVIEW_SUBMITTED"
EV_GAP_ANALYSIS_COMPLETE = "GAP_ANALYSIS_COMPLETE"
EV_LESSON_DISTILLED = "LESSON_DISTILLED"
EV_LESSON_APPLIED = "LESSON_APPLIED"
EV_CONFLICT_RESOLVED = "CONFLICT_RESOLVED"
EV_V2_COMPLETED = "V2_COMPLETED"
EV_EVALUATION_COMPLETED = "EVALUATION_COMPLETED"


# --------------------------------------------------------------------------
# Retrieval / reasoning primitives
# --------------------------------------------------------------------------
class ClassifyResult(BaseModel):
    qclass: QClass
    confidence: float = Field(ge=0.0, le=1.0)
    target_entities: list[str] = Field(default_factory=list)


class Evidence(BaseModel):
    chunk_id: str
    source_id: str
    source_type: str
    text: str
    score: float
    via: Literal["cosine", "graph_edge", "procedure_inspection"]


class Hypothesis(BaseModel):
    statement: str
    evidence_ids: list[str] = Field(default_factory=list)
    supports: bool = True


class RootCause(BaseModel):
    goal_type: GoalType = "causal_root_cause"
    terminal_entity_id: Optional[str] = None         # single-answer goal types
    ordered_path: list[str] = Field(default_factory=list)
    members: list[str] = Field(default_factory=list)  # subgraph_enumeration answer
    grounded: bool = False
    answer_complete: bool = False                     # goal-type completeness predicate
    validated: bool = False                           # a lesson's checks passed


class ConfidenceSignals(BaseModel):
    grounded: bool = False
    validation_attempted: bool = False
    validation_passed: bool = False
    answer_complete: bool = False
    no_contradiction: bool = True


# --------------------------------------------------------------------------
# PROCEDURAL MEMORY — generalized Procedure
# --------------------------------------------------------------------------
class TraversalSpec(BaseModel):
    edge_types: list[RelType] = Field(default_factory=lambda: ["caused_by", "blocks"])
    direction: Literal["forward", "backward"] = "backward"
    max_steps: int = 3
    stop_condition: str = "no_further_upstream"


class InvestigationDirective(BaseModel):
    when_check_fails: str
    action: Literal["continue_traversal", "inspect_category",
                    "enumerate_neighbors", "fetch_rationale"] = "continue_traversal"
    follow_edges: list[RelType] = Field(default_factory=list)
    inspect_evidence_categories: list[str] = Field(default_factory=list)


class Procedure(BaseModel):
    goal_type: GoalType = "causal_root_cause"
    traversal_spec: TraversalSpec = Field(default_factory=TraversalSpec)
    validation_checks: list[str] = Field(default_factory=list)
    selection_rule: str = RULE_EARLIEST_BLOCKING_CAUSE
    investigation_directives: list[InvestigationDirective] = Field(default_factory=list)
    on_unsatisfied: list[str] = Field(default_factory=lambda: ["continue_investigation",
                                                               "lower_confidence", "abstain"])


class Lesson(BaseModel):
    id: str
    source_learning_event_id: str
    trigger_class: QClass
    trigger_entity_types: list[str] = Field(default_factory=list)
    procedure: Procedure
    directive_text: str = ""
    rationale: str = ""
    injection_mode: Literal["advisory"] = "advisory"
    entity_free: bool = True
    # composition / conflict metadata
    applicability_guard: list[str] = Field(default_factory=list)  # required entity types
    priority: int = 100
    supersedes_lesson_id: Optional[str] = None
    times_applied: int = 0
    times_helpful: int = 0
    active: int = 1


# --------------------------------------------------------------------------
# EPISODIC MEMORY — Case (root) / Session (run) / Events / Traces
# --------------------------------------------------------------------------
class InvestigationEvent(BaseModel):
    id: str
    case_id: str
    session_id: Optional[str] = None
    seq: int
    event_type: str
    payload: dict = Field(default_factory=dict)


class RetrievalTrace(BaseModel):
    query: str
    embed_backend: str
    top_k: int
    candidates: list[dict] = Field(default_factory=list)
    selected: list[str] = Field(default_factory=list)


class GraphTraversalTrace(BaseModel):
    seeds: list[str] = Field(default_factory=list)
    follow_edges: list[str] = Field(default_factory=list)
    visited_nodes: list[str] = Field(default_factory=list)
    traversed_edges: list[dict] = Field(default_factory=list)
    stop_reason: str = ""


class ReasoningStep(BaseModel):
    step_no: int
    stage: str
    input: str
    output: str
    evidence_ids: list[str] = Field(default_factory=list)
    checks_run: list[str] = Field(default_factory=list)
    check_results: dict = Field(default_factory=dict)


class LessonApplicationTrace(BaseModel):
    lesson_id: str
    trigger_match: Literal["class", "semantic"]
    checks_injected: list[str] = Field(default_factory=list)
    checks_fired: list[str] = Field(default_factory=list)
    directives_executed: list[str] = Field(default_factory=list)
    behavior_changes: list[str] = Field(default_factory=list)
    conclusion_before: Optional[str] = None
    conclusion_after: Optional[str] = None


class InvestigationSession(BaseModel):
    """One PASS of an investigation (v1 / v2 / ablation / heldout)."""
    id: str
    case_id: str
    question_id: str
    run_kind: RunKind
    goal_type: GoalType = "causal_root_cause"
    classification: ClassifyResult
    retrieval_trace: RetrievalTrace
    graph_traversal_trace: GraphTraversalTrace
    retrieved_chunks: list[Evidence] = Field(default_factory=list)
    visited_nodes: list[str] = Field(default_factory=list)
    visited_edges: list[dict] = Field(default_factory=list)
    reasoning_steps: list[ReasoningStep] = Field(default_factory=list)
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    root_cause: RootCause = Field(default_factory=RootCause)
    lessons_used: list[str] = Field(default_factory=list)
    lesson_applications: list[LessonApplicationTrace] = Field(default_factory=list)
    confidence_tier: ConfidenceTier = "ABSTAIN"
    confidence_score: float = 0.0
    confidence_signals: ConfidenceSignals = Field(default_factory=ConfidenceSignals)
    abstained: bool = False
    answer_text: str = ""
    elapsed_ms: int = 0

    def evidence_sources(self) -> list[str]:
        seen, out = set(), []
        for e in self.retrieved_chunks:
            if e.source_id not in seen:
                seen.add(e.source_id); out.append(e.source_id)
        return out


class InvestigationCase(BaseModel):
    """The PRIMARY domain object: the complete lifecycle of one question."""
    id: str
    question_id: str
    status: str = "open"


class ExpertAnswer(BaseModel):
    id: str
    question_id: str
    text: str
    expert_evidence_set: list[str] = Field(default_factory=list)
    true_root_cause: str = ""
    expert_reasoning: str = ""
    ground_truth_source: str = "separate-author-pass"


# --------------------------------------------------------------------------
# LEARNING
# --------------------------------------------------------------------------
class GapAnalysis(BaseModel):
    missing_evidence: list[str] = Field(default_factory=list)
    missing_evidence_categories: list[str] = Field(default_factory=list)
    missing_reasoning: str = ""
    root_cause_gap: str = ""
    stopped_at_symptom: bool = False
    missing_context: Optional[str] = None
    decision_gap: Optional[str] = None
    severity: Literal["low", "med", "high"] = "med"


# --------------------------------------------------------------------------
# ATTRIBUTION
# --------------------------------------------------------------------------
class CounterfactualTrace(BaseModel):
    id: str
    question_id: str
    kind: Literal["ablation", "heldout"]
    with_lesson_session: str
    without_lesson_session: str
    metric_deltas: dict = Field(default_factory=dict)
    conclusion_changed: bool = False


class AttributionLink(BaseModel):
    step: int
    link_type: str
    payload: dict = Field(default_factory=dict)
    source_event_ids: list[str] = Field(default_factory=list)


class AttributionChain(BaseModel):
    id: str
    case_id: str
    lesson_id: str
    question_id: str
    helpful: bool = False
    lesson_necessary: bool = False
    counterfactual_id: Optional[str] = None
    links: list[AttributionLink] = Field(default_factory=list)


class JudgeScore(BaseModel):
    similarity: float = Field(ge=0.0, le=1.0)
    justification: str = ""
