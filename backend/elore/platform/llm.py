"""Tiered LLM adapter: StubLLM (offline, deterministic, default) or ClaudeLLM.

The procedural logic (which checks/directives a lesson contains) is built
structurally by the learning layer — NOT by the LLM — so it is transparent and
testable. The LLM contributes narrative text, the entity-free critique, and the
blind similarity judgement.
"""
from __future__ import annotations

import re
from typing import Optional

from ..schemas import Evidence, Hypothesis, JudgeScore
from .config import CLAUDE_API_KEY, HAIKU_MODEL, OPUS_MODEL, resolve_llm_backend

_CLASS_RULES: list[tuple[str, list[str]]] = [
    ("release_delay", ["delay", "delayed", "release", "ship", "late"]),
    ("incident", ["incident", "outage", "down", "broke", "failure", "postmortem"]),
    ("ownership", ["who owns", "owner", "owns", "responsible", "maintainer"]),
    ("dependency_mapping", ["depend", "depends", "dependency", "relies", "upstream"]),
    ("design_decision", ["why did we", "decision", "design", "chose", "choose", "rationale", "policy"]),
    ("project_blocker", ["blocking", "blocked", "blocker", "stalled", "milestone", "project"]),
]

# Strict 0.0-1.0 float pattern for LLM judge output
_SCORE_RE = re.compile(r"\b(0(?:\.\d+)?|1(?:\.0+)?)\b")


class BaseLLM:
    name = "base"

    def classify(self, question: str) -> tuple[str, float, list[str]]: raise NotImplementedError
    def synthesize(self, question, evidence, terminal_name, lesson_directives) -> dict: raise NotImplementedError
    def gap_reasoning(self, question, v1_text, expert_text, missing_categories, stopped_at_symptom) -> dict: raise NotImplementedError
    def distill_directive_text(self, qclass, missing_categories, stopped_at_symptom) -> dict: raise NotImplementedError
    def critique_entity_free(self, directive: str, banned: list[str]) -> bool: raise NotImplementedError
    def judge_similarity(self, a: str, b: str) -> JudgeScore: raise NotImplementedError


class StubLLM(BaseLLM):
    name = "stub"

    def classify(self, question: str):
        q = question.lower()
        best, score = "unknown", 0
        for qclass, kws in _CLASS_RULES:
            hits = sum(1 for kw in kws if kw in q)
            if hits > score:
                best, score = qclass, hits
        confidence = 0.9 if score >= 2 else (0.65 if score == 1 else 0.4)
        hints = re.findall(r"\b(?:release|service|incident|inc|jira|build)[\s\-]?[a-z0-9.\-]+", q)
        hints += re.findall(r"\b\d+\.\d+\b", q)
        return best, confidence, hints

    def synthesize(self, question, evidence, terminal_name, lesson_directives):
        cited = evidence[:5]
        hyps = [Hypothesis(statement=f"{e.source_type}: {e.text[:90]}",
                           evidence_ids=[e.chunk_id]) for e in cited]
        if terminal_name:
            answer = (f"Investigating: {question}\nThe evidenced root cause is **{terminal_name}**, "
                      f"reached by tracing the causal chain over cited evidence "
                      f"({', '.join(e.chunk_id for e in cited)}).")
        else:
            answer = (f"Investigating: {question}\nNo evidenced causal chain was found; the system "
                      f"declines to assert a confident root cause.")
        if lesson_directives:
            answer += f"\n[Applied a learned investigation procedure ({len(lesson_directives)} directive(s)).]"
        return {"answer_text": answer, "hypotheses": hyps}

    def gap_reasoning(self, question, v1_text, expert_text, missing_categories, stopped_at_symptom):
        mr = ("V1 stopped at a surface symptom and never verified whether an upstream cause existed."
              if stopped_at_symptom else "V1's reasoning path largely matched the expert.")
        if missing_categories:
            mr += f" It also never consulted: {', '.join(missing_categories)}."
        rcg = ("V1 concluded a symptom; the earliest evidenced cause was not reached."
               if stopped_at_symptom else "Root cause identified correctly.")
        severity = "high" if (stopped_at_symptom and missing_categories) else \
                   ("med" if (stopped_at_symptom or missing_categories) else "low")
        return {"missing_reasoning": mr, "root_cause_gap": rcg, "severity": severity}

    def distill_directive_text(self, qclass, missing_categories, stopped_at_symptom):
        cats = " and ".join(missing_categories) if missing_categories else "the relevant evidence categories"
        directive = (
            f"When investigating a '{qclass}' question, do not accept the first or most obvious "
            f"cause as the conclusion. Verify whether that cause is itself caused by something "
            f"upstream; if it is, keep tracing the causal chain to the earliest evidenced cause "
            f"before concluding. When a cause looks like a surface status, consult {cats} to find "
            f"the underlying reason, and abstain rather than assert if no earliest cause is grounded."
        )
        return {"directive": directive,
                "rationale": "Expert reached an upstream cause the AI missed by stopping at a symptom."}

    def critique_entity_free(self, directive: str, banned: list[str]) -> bool:
        low = directive.lower()
        return not any(re.search(r"\b" + re.escape(b.lower()) + r"\b", low)
                       for b in banned if b and len(b) > 2)

    def judge_similarity(self, a: str, b: str) -> JudgeScore:
        # Stub cannot compute semantic similarity reliably (hashing embedder ≠ semantics).
        # Return a sentinel value so callers know this is not a trusted score.
        return JudgeScore(
            similarity=0.0,
            justification="stub-mode: semantic similarity unavailable (no LLM backend configured). "
                          "Set ELORE_LLM=claude and provide CLAUDE_API key for a real score.")


class ClaudeLLM(BaseLLM):
    name = "claude"

    def __init__(self):
        try:
            import anthropic
        except ImportError as e:
            raise RuntimeError(
                "ELORE_LLM=claude (or a CLAUDE_API key) is set but the 'anthropic' package "
                "is not installed. Run: pip install anthropic") from e
        if not CLAUDE_API_KEY:
            raise RuntimeError("Claude backend selected but no CLAUDE_API / ANTHROPIC_API_KEY found in .env or env.")
        self._client = anthropic.Anthropic(api_key=CLAUDE_API_KEY)
        self._stub = StubLLM()

    def _complete(self, model: str, system: str, user: str) -> str:
        msg = self._client.messages.create(
            model=model, max_tokens=1024,
            system=system, messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

    def classify(self, question: str):
        out = self._complete(HAIKU_MODEL,
            "Classify the organizational question into exactly one of: release_delay, incident, "
            "ownership, dependency_mapping, design_decision, project_blocker, unknown. "
            "Reply with only the label.", question).strip().lower()
        qclass = next((c for c, _ in _CLASS_RULES if c in out), "unknown")
        _, _, hints = self._stub.classify(question)
        return qclass, (0.9 if qclass != "unknown" else 0.4), hints

    def synthesize(self, question, evidence, terminal_name, lesson_directives):
        ev = "\n".join(f"[{e.chunk_id} | {e.source_type}] {e.text}" for e in evidence[:8])
        directives = "\n".join(f"- {d}" for d in lesson_directives) or "(none)"
        system = ("Answer ONLY from cited evidence; every claim cites a [chunk_id]; abstain if thin.")
        user = (f"Question: {question}\nLearned procedure:\n{directives}\nEvidence:\n{ev}\n"
                f"Grounded root cause (graph traversal): {terminal_name or 'NONE'}. Answer concisely.")
        return {"answer_text": self._complete(OPUS_MODEL, system, user),
                "hypotheses": [Hypothesis(statement=f"{e.source_type}: {e.text[:90]}",
                                          evidence_ids=[e.chunk_id]) for e in evidence[:3]]}

    def gap_reasoning(self, question, v1_text, expert_text, missing_categories, stopped_at_symptom):
        """Use Claude to semantically compare V1 answer against expert answer and identify gaps."""
        system = (
            "You are an expert reviewer comparing an AI-generated answer to a human expert answer "
            "for an organizational question. Identify exactly what reasoning the AI missed. "
            "Be concise and specific. Do not repeat the question."
        )
        user = (
            f"Question: {question}\n\n"
            f"AI Answer (V1):\n{v1_text}\n\n"
            f"Expert Answer:\n{expert_text}\n\n"
            f"Missing evidence categories: {missing_categories or 'none identified'}\n"
            f"AI stopped at symptom without tracing to root cause: {stopped_at_symptom}\n\n"
            f"In 2-3 sentences, describe: (1) what reasoning the AI missed, "
            f"(2) whether the root cause gap was the main failure. "
            f"Then rate severity as 'low', 'med', or 'high' on a new line starting with 'SEVERITY:'."
        )
        try:
            raw = self._complete(HAIKU_MODEL, system, user).strip()
            # Extract severity from response
            sev_match = re.search(r"SEVERITY:\s*(low|med|high)", raw, re.IGNORECASE)
            severity = sev_match.group(1).lower() if sev_match else (
                "high" if (stopped_at_symptom and missing_categories) else
                ("med" if (stopped_at_symptom or missing_categories) else "low"))
            # Strip the severity line from reasoning text
            reasoning_text = re.sub(r"\nSEVERITY:.*$", "", raw, flags=re.IGNORECASE).strip()
            rcg = ("V1 concluded a symptom; the earliest evidenced cause was not reached."
                   if stopped_at_symptom else "Root cause identified correctly.")
            return {"missing_reasoning": reasoning_text, "root_cause_gap": rcg, "severity": severity}
        except Exception:
            # Fallback to stub if Claude call fails
            return self._stub.gap_reasoning(question, v1_text, expert_text,
                                            missing_categories, stopped_at_symptom)

    def distill_directive_text(self, qclass, missing_categories, stopped):
        system = ("Distill a REUSABLE, ENTITY-FREE investigation procedure for a class of question. "
                  "Name NO specific entities. One short paragraph describing how to decide and verify.")
        user = f"Class: {qclass}. Missed evidence categories: {missing_categories}. Stopped at symptom: {stopped}."
        try:
            return {"directive": self._complete(OPUS_MODEL, system, user).strip(),
                    "rationale": "Distilled from an expert correction."}
        except Exception:
            return self._stub.distill_directive_text(qclass, missing_categories, stopped)

    def critique_entity_free(self, directive, banned):
        return self._stub.critique_entity_free(directive, banned)

    def judge_similarity(self, a: str, b: str) -> JudgeScore:
        # Blind LLM judge (Haiku): sees only the two answer texts, not which is V1/V2.
        system = (
            "You are a blind grader. Rate how semantically similar the two answers are on a "
            "0.0-1.0 scale (1.0 = same conclusion and key supporting evidence; 0.0 = unrelated "
            "or contradictory). Reply with ONLY a decimal number between 0.0 and 1.0, "
            "for example: 0.82"
        )
        try:
            out = self._complete(HAIKU_MODEL, system, f"ANSWER A:\n{a}\n\nANSWER B:\n{b}").strip()
            m = _SCORE_RE.search(out)
            val = float(m.group()) if m else 0.0
            return JudgeScore(similarity=max(0.0, min(1.0, val)),
                              justification="blind LLM judge (0-1 strict float)")
        except Exception:
            return JudgeScore(similarity=0.0, justification="judge call failed")


def get_llm(backend: str | None = None) -> BaseLLM:
    return ClaudeLLM() if (backend or resolve_llm_backend()) == "claude" else StubLLM()
