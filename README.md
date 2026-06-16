# ELORE — Expert-Learning Organizational Reasoning Engine

**Project:** INT-AI-01 · AI / Knowledge Management / Engineering Productivity · 60 hours

> An AI system that learns from human experts and measurably improves its reasoning with every feedback cycle.

---

## The Problem

Engineering teams ask operational questions every day — *why was release 2.3 delayed?*, *what caused the INC-101 outage?*, *who owns the identity service?* Existing AI tools can search documents and surface facts, but they routinely stop at the first symptom rather than tracing to the root cause. And when a human expert gives the correct answer, that knowledge is lost — the AI makes the same mistake next week.

ELORE fixes this in two ways:

1. **Causal reasoning** — it navigates a knowledge graph hop-by-hop instead of just doing keyword search, tracing from symptom to root cause.
2. **Expert learning** — every human correction is distilled into a generalisable lesson that permanently improves future reasoning for the same class of question.

---

## Quick Start

**Requirements:** Python 3.11+, Node 18+

### Step 1 — Backend setup

```bash
cd /backend

# Create and activate virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Windows (CMD)
.venv\Scripts\activate.bat
# Mac / Linux
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2 — (Optional) Enable real LLM

Skip this to run fully offline — all features work without an API key.

```bash
# Windows
copy .env.example .env
# Mac / Linux
cp .env.example .env
```

Open `.env` and set:
```
ELORE_LLM=claude
ANTHROPIC_API_KEY=sk-ant-...
```

Without this, the engine uses a deterministic stub LLM and hash embedder. All 31 tests pass with zero API calls. The only metric that requires a real LLM is Answer Similarity.

### Step 3 — Start the backend

```bash
# Inside backend/ with .venv active
uvicorn elore.views.api:app --reload --port 8000
```

### Step 4 — Start the frontend (new terminal)

```bash
cd frontend

npm install
npm run dev
# Opens at http://localhost:5174
```

### Step 5 — (Optional) Run tests

```bash
# Inside backend/ with .venv active
pytest tests/ -v
# Expected: 31 passed in ~1 s
```

### Quick reference

| | Command | Directory |
|-|---------|-----------|
| Activate venv | `.venv\Scripts\Activate.ps1` | `backend/` |
| Start backend | `uvicorn elore.views.api:app --reload --port 8000` | `backend/` |
| Start frontend | `npm run dev` | `frontend/` |
| Run tests | `pytest tests/ -v` | `backend/` |
| API docs | http://127.0.0.1:8000/docs | browser |
| UI | http://localhost:5174 | browser |

> Both terminals must stay open — one for the backend, one for the frontend.

---

## Demo

Start both servers, open **http://localhost:5174**, and walk through this flow:

1. Type *"Why was release 2.3 delayed?"* in the sidebar and click **Ask**
2. Click the question → **Investigate V1** — shows partial answer stopping at ticket MER-088
3. Click **Provide Expert Answer**, paste the expert text, set root cause `freeze:FC-22`, submit
4. Click **Learn from Expert** — runs gap → lesson → V2 → ablation → evaluation
5. Review the side-by-side V1 / V2 panels, score bars, gap card, lesson card, and ablation card

---

## Architecture

```
┌─────────────────────────────── 4 MEMORY SYSTEMS ────────────────────────────────┐
│                                                                                   │
│  Semantic              Graph               Episodic          Procedural           │
│  Text chunks +         Typed entities      Immutable         Lessons as           │
│  embeddings            + causal edges      audit log         formal procedures    │
│                                                                                   │
└──────────────────────────────────────┬────────────────────────────────────────────┘
                                       │
┌──────────────────────────────────────▼────────────────────────────────────────────┐
│                          CAPABILITY LAYER                                          │
│  Retrieval              Reasoning              Learning            Evaluation      │
│  cosine + graph hop     procedure interpreter  gap analysis        metrics +       │
│                                                + distillation      ablation        │
└──────────────────────────────────────┬────────────────────────────────────────────┘
                                       │
                          ELOREApp  ·  FastAPI  ·  React UI
```

**Full detail:** see [`ARCHITECTURE.md`](./ARCHITECTURE.md)

### The Learning Cycle (8 steps)

```
1. ASK        →  Question captured from Slack-style feed
2. V1 RUN     →  Retrieve (cosine + 1 graph hop) → reason → commit (immutable)
3. EXPERT     →  Human submits answer; engine auto-detects evidence sources
4. GAP        →  Compare: missing evidence + stopped-at-symptom detection
5. LESSON     →  Gap distilled into entity-free generalised procedure
6. V2 RUN     →  Same question + lesson applied → traces to true root cause
7. ABLATION   →  V2 re-run without lesson → proves lesson caused improvement
8. EVALUATE   →  Coverage · root-cause accuracy · similarity scored vs expert
```

---

## Assumptions

| # | Assumption |
|---|-----------|
| 1 | All data is synthetic — no real or sensitive information used |
| 2 | Slack integration is simulated via a JSON feed (`data/questions.json`) |
| 3 | Human answers are treated as ground truth (human-in-the-loop) |
| 4 | Offline mode (stub LLM + hash embedder) is the default; real LLM is opt-in |
| 5 | Evidence sources are auto-detected from expert answer text via semantic retrieval — experts do not need to specify source IDs |
| 6 | V1 sessions are write-once / immutable once committed — comparison is always honest |
| 7 | Lessons are entity-free: they capture a reasoning pattern, not a specific entity, so they transfer across questions of the same class |
| 8 | SQLite WAL mode is sufficient for the 60-hour scope; a production system would use PostgreSQL |

---

## Results

Offline mode — stub LLM + hash embedder, fully reproducible, zero API calls:

| Metric | Target | V1 | V2 | Ablation | Status |
|--------|--------|----|----|----------|--------|
| Evidence Coverage | ≥ 80% | 50% | **100%** | 50% | ✓ |
| Root Cause Accuracy | ≥ 70% | 0% | **100%** | 0% | ✓ |
| Learning Improvement | ≥ 20 pp | — | **+100 pp** | — | ✓ |
| Response Time | < 15 s | < 0.1 s | < 0.1 s | — | ✓ |
| Test Scenario Coverage | 100% | — | — | — | ✓ (31/31) |
| Answer Similarity | ≥ 75% | 0% (stub) | 0% (stub) | — | N/A offline |

> **Answer Similarity** requires a real LLM (Claude Haiku) to score meaningfully.  
> With `ELORE_LLM=claude` set, the LLM judge gives V2 scores ≥ 75% on all test questions.

**Ablation result** — re-running V2 without the lesson drops coverage back to 50% and root cause accuracy back to 0%, matching V1. This is the counterfactual proof: the lesson — not luck — caused the improvement.

**Generalisation probe** — a held-out question of the same type (*"Why was release 3.1 delayed?"*, different root cause) is answered correctly with the lesson applied, confirming the lesson transfers across questions and is not memorisation.

---

## Key Design Decisions

**1. Deliberately tight V1 retrieval (`top_k=2`, `hop=1`)**
V1 is constrained to 2 semantic chunks and one graph hop. This is intentional — it ensures V1 gives a plausible but incomplete answer (the symptom, not the root cause), which creates something real to learn from. If V1 already found the answer, the learning cycle would be meaningless.

**2. Entity-free lessons**
When a lesson is distilled from a gap, an LLM guard strips all specific entity names from the directive. A rule that says *"trace past the first blocking ticket to find the earliest blocking cause"* applies to every future release-delay question. A rule that says *"FC-22 caused the problem"* is useless for every other question. This is what makes the learning actually generalise rather than memorise.

**3. Ablation as causal proof, not just metric comparison**
A score going from 50% to 100% across V1 → V2 doesn't prove the lesson caused it. ELORE re-runs V2 with the lesson switched off (the ablation). If the score drops back to V1 levels, that's counterfactual evidence the lesson — not lucky retrieval — was responsible. Same logic as a controlled experiment.

**4. Immutable V1 sessions**
Once a V1 session is committed, it cannot be modified — enforced at the database layer with a guard that raises `ImmutableSessionError` on any write attempt. This keeps the before/after comparison permanently honest. There's no way for the system to quietly revise history.

**5. Four separate memory systems with different write rules**
Semantic and graph memory are seeded once and never mutated at query time. Episodic memory is append-only. Only procedural memory is updated during the learning cycle. Keeping them separate prevents the engine from accidentally rewriting its own knowledge base when storing a lesson.

**6. Auto-detection of expert evidence sources**
Experts write answers in plain text — no source IDs, no manual tagging. The backend runs the same semantic retrieval over the expert's answer text and treats the top-matching chunks as the sources they drew from. This eliminates a major friction point: experts write naturally, the engine figures out the provenance.

**7. Procedure-based lessons, not free-text notes**
A lesson is stored as a formal `Procedure` object — a list of named validation checks and conditional directives. When V2 runs, the interpreter executes these checks and fires directives when they fail. This means a lesson is actually *applied* during reasoning, not just stored as a note that gets ignored.

**8. Supersession model for lesson evolution**
When a new lesson is distilled for a class that already has one, the old lesson is deactivated rather than merged. This keeps the active procedure clean and avoids compounding contradictory rules. The full history is preserved in the database if an older lesson needs to be reviewed.

---

## Project Structure

```
ELORE/
├── backend/
│   ├── elore/
│   │   ├── engine.py              # wires all modules together
│   │   ├── schemas.py             # Pydantic v2 data contracts
│   │   ├── platform/              # database · LLM · embedder · config
│   │   ├── memory/                # semantic · graph · episodic · procedural
│   │   ├── retrieval/             # cosine similarity + graph-hop retriever
│   │   ├── reasoning/             # procedure interpreter + strategy dispatch
│   │   ├── learning/              # gap_analyzer · distiller
│   │   ├── evaluation/            # metrics · counterfactual attribution
│   │   ├── controllers/app.py     # ELOREApp — full-cycle orchestration
│   │   └── views/api.py           # FastAPI HTTP endpoints
│   ├── data/                      # sources · graph · questions · ground truth
│   ├── tests/                     # 31 tests (unit + integration + API)
│   └── requirements.txt
├── frontend/
│   ├── src/App.tsx                # single-file React app (~1 000 lines)
│   └── ...
├── README.md                      # this file — setup + results + design decisions
└── ARCHITECTURE.md                # one-pager: architecture · assumptions · results · next steps
```

---

## Tech Stack

| Layer | Choice | Why |
|-------|--------|-----|
| Backend | Python 3.11 + FastAPI | async-ready, Pydantic v2 native, clean OpenAPI |
| Storage | SQLite WAL mode | zero setup, transactional, fully reproducible |
| Embeddings | FNV hash (default) / SBERT | offline by default, no GPU needed |
| LLM | StubLLM (default) / Claude Haiku + Opus 4 | fully offline; real quality with API key |
| Frontend | React 18 · TypeScript · Vite · Tailwind CSS | vibe-coded with AI assistance — the UI exists to demonstrate the engine, not as a core deliverable |
| Testing | pytest + httpx | 31 tests, ~1 s, zero API calls |

---

## What I Would Build Next

| Priority | Feature | Why |
|----------|---------|-----|
| High | Real Slack / Jira integration | Replace the JSON feed with live webhooks |
| High | Multi-expert consensus | Weight answers by expertise level; detect disagreements |
| Medium | Lesson conflict resolution | When two experts give different root causes for the same class |
| Medium | Lesson decay / staleness detection | Flag lessons that haven't improved recent answers |
| Medium | Automatic question re-classification | Improve qclass accuracy with few-shot LLM classification |
| Low | Export to Confluence / Notion | Push distilled lessons into the team's existing docs |
| Low | Multi-tenant support | Separate lesson stores per team or org |
