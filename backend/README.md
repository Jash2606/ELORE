# ELORE — Backend (Expert-Learning Organizational Reasoning Engine)

A single-process engine that investigates a hybrid knowledge base and **learns
expert investigation *procedures*** from corrections. When an expert corrects a V1
answer, ELORE distills a reusable, entity-free, class-keyed **Procedure** (validation
checks + a reasoning rule + conditional directives). On the next question the reasoner
*interprets* that procedure and reaches a better answer — and the same procedure
transfers to unseen, different-cause questions. No retraining. One SQLite file. **Runs
offline with no API key.**

> Source of truth: `../ELORE_V1.md`. Correction applied: `../ELORE_BACKEND_CORRECTION.md`.

---

## Learning is a reasoning change, not "search harder"

The lesson is **not** a retrieval-knob bag (`bfs_depth`, `boost_source_types`). It is a
generalized **Procedure**:

- **goal_type** — the answer shape: `causal_root_cause` | `entity_lookup` |
  `subgraph_enumeration` | `rationale_retrieval`.
- **traversal_spec** — which edge types/direction to follow + a stop condition.
- **validation_checks** — e.g. `terminal_cause_is_earliest` (a conclusion is acceptable
  only if its terminal cause has no further upstream cause).
- **selection_rule** — `earliest_blocking_cause_in_time` | `most_authoritative` | ...
- **investigation_directives** — *conditional*: only when a check fails, continue/inspect.

The reasoner is a **procedure interpreter** that dispatches on `goal_type`. Base procedure
(no lesson): accept the first grounded answer → MEDIUM. Lesson procedure: run the checks;
when one fails, *continue investigating* → HIGH. **Deeper traversal is a consequence of a
failed check, not the lesson's content.** Remove the lesson (ablation) and it never fires.

The same model covers all five classes (demo'd live): a *why-delayed* question is a causal
trace, *who-owns* is a lookup, *what-depends-on* is an enumeration, *why-did-we-choose* is
a rationale retrieval.

**Multiple lessons / conflicts:** `compose()` unions all applicable lessons' fragments
(filtered by `applicability_guard`, ordered by priority/specificity); scalar conflicts go
to the higher-priority lesson and emit a `CONFLICT_RESOLVED` event; a re-distilled lesson
with the same signature **supersedes** the prior (kept for history).

**Confidence** is a deterministic 4-signal table (grounded · validated · complete ·
no-contradiction) — no probabilities; the base always caps at MEDIUM.

**Proof it's learning, not caching:** the held-out, different-cause question fires the
*same* procedure but reaches a *different* cause; an 8-link **AttributionChain**
(Lesson→Behavior→Evidence→Reasoning→RootCause→Outcome→Ablation), each link citing
**InvestigationEvents**, plus a persisted counterfactual, show the lesson was necessary.

---

## Package structure (mirrors the architecture)

```
elore/
├── platform/     shared infra: config · database (DDL by memory, immutable-V1 guard) · embedding · llm
├── memory/       THE MEMORIES (first-class)
│   ├── semantic.py     unstructured knowledge (chunks + embeddings)
│   ├── graph.py        structured knowledge (typed causal graph)
│   ├── episodic.py     history: InvestigationSession aggregate + traces + experts + events
│   └── procedural.py   lessons-as-PROCEDURES + lesson attributions
├── retrieval/    pure capability (cosine + graph primitives + entity resolution); lesson-agnostic
├── reasoning/    procedure INTERPRETER + validation engine
├── learning/     gap analysis + procedure distiller (entity-guard + self-critique)
├── evaluation/   metrics + counterfactual ablation + lesson attribution
├── controllers/  thin orchestration (ELOREApp facade)
└── views/        thin FastAPI shell
```

A reviewer asking "where does learning live?" gets one answer: `learning/` writes
`memory/procedural/`, `reasoning/` interprets it.

---

## Run

```bash
cd backend
pip install -r requirements.txt
python scripts/seed_db.py        # build elore.db from data/
python scripts/run_demo.py       # the full self-improving cycle + generalization + attribution
python -m pytest -q              # 22 tests (unit + integration + generalization + API)
uvicorn elore.views.api:app      # REST API for the future frontend
```

Real backend is automatic: put `CLAUDE_API=sk-ant-...` in `backend/.env` and ELORE uses
Claude (Haiku classify + Opus synthesis + a blind LLM similarity judge). To force it
explicitly use `ELORE_LLM=claude` (`ANTHROPIC_API_KEY` is also accepted),
`ELORE_EMBED=sbert`.

---

## Results (offline stub backend — reproducible via `run_demo.py`)

| Metric | V1 | V2 | V2 w/o lesson (ablation) | Target |
|---|---|---|---|---|
| Evidence coverage | 50% | **100%** | 50% | ≥80% |
| Root-cause accuracy | 0.0 | **1.0** | 0.0 | ≥70% |
| Confidence | MEDIUM (symptom) | HIGH (validated earliest cause) | MEDIUM | — |
| Gap-closure | — | 100% | — | — |
| Generalization (held-out 3.1) | — | concludes `person:carol` (≠ trained `freeze:FC-22`) | — | — |
| Response time | <0.05s | <0.05s | — | <15s |

**Attribution recorded for the V2 gain:** behavior change = *"continued past
ticket:JIRA-88 to freeze:FC-22 (rejected as symptom)"*; reasoning_delta = terminal
`JIRA-88 → FC-22`; evidence newly discovered = `ci_logs`, `freeze_calendar`;
`lesson_necessary=True`, `helpful=True`.

**Honest caveat:** answer-similarity is the one metric under target under the offline
stub (its judge is bag-of-words cosine, not a semantic judge); it rises with
`ELORE_LLM=claude`. The learning signal (coverage, root cause, ablation, attribution)
is backend-independent and clears its targets.

---

## How learning happens (interview answer)

V1 runs the **base procedure**, accepts the immediate cause (a symptom) and stays
MEDIUM — committed immutably *before* the expert answer exists. The expert corrects it;
`learning/` finds a **reasoning** gap (stopped at a symptom) and an **evidence** gap
(categories never consulted) and distills a **Procedure** into procedural memory:
*verify the terminal cause is earliest; if not, keep tracing and consult those
categories.* The next release-delay question retrieves the procedure by class; the
reasoner runs the check, detects the symptom, continues to the earliest cause → HIGH.
The held-out question runs the **same check** and reaches a **different** cause —
procedure transferred, conclusion did not. The persisted counterfactual + attribution
prove the lesson, not the re-run, caused the gain.
