"""Pure metric functions over an InvestigationSession + ExpertAnswer.

Evidence coverage is measured at SOURCE level (canonical unit). Similarity uses a
BLIND judge (only the two texts, never the version). Root-cause match is only
meaningful for goal types that have a single terminal answer (causal, ownership,
design decision, project blocker); enumeration questions (true_root_cause == "")
report rc_match as None so aggregates are not polluted with forced zeros.
"""
from __future__ import annotations

from typing import Optional

from ..platform.llm import BaseLLM
from ..schemas import ExpertAnswer, InvestigationSession


def coverage(session: InvestigationSession, expert: ExpertAnswer) -> float:
    ai = set(session.evidence_sources())
    exp = set(expert.expert_evidence_set)
    return len(ai & exp) / len(exp) if exp else 0.0


def rc_match(session: InvestigationSession, expert: ExpertAnswer) -> float:
    """Return 1.0 / 0.5 / 0.0 for questions that have a root cause.
    Returns 0.0 for enumeration questions (true_root_cause is empty) — callers
    should exclude these from aggregate root_cause reporting."""
    if not expert.true_root_cause:
        # Enumeration / dependency questions have no single root cause.
        return 0.0
    if session.root_cause.terminal_entity_id == expert.true_root_cause:
        return 1.0
    return 0.5 if expert.true_root_cause in session.root_cause.ordered_path else 0.0


def rc_match_applicable(expert: ExpertAnswer) -> bool:
    """True when this question type actually has a root cause to measure."""
    return bool(expert.true_root_cause)


def similarity(llm: BaseLLM, session: InvestigationSession, expert: ExpertAnswer) -> float:
    return llm.judge_similarity(session.answer_text, expert.text).similarity


def gap_closure(missing_sources: list[str], session: InvestigationSession) -> float:
    gaps = set(missing_sources)
    if not gaps:
        return 1.0
    return len(gaps & set(session.evidence_sources())) / len(gaps)
