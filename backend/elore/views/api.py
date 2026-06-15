"""FastAPI view layer — thin HTTP shell over ELOREApp. Primary read models are the
InvestigationCase, its sessions, the event stream, and the attribution chain."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ..controllers import ELOREApp
from ..platform.config import DB_PATH
from ..platform.database import Database


class AskBody(BaseModel):
    text: str
    channel: str = "#general"
    asker: str = "user"
    held_out: bool = False


class InvestigateBody(BaseModel):
    question_id: str
    run_kind: str = "v1"
    apply_lessons: bool = False


class ExpertBody(BaseModel):
    question_id: str
    text: str
    expert_evidence_set: list[str] = []  # if empty, auto-detected from expert text
    true_root_cause: str = ""
    expert_reasoning: str = ""


def create_app(db: Database | None = None) -> FastAPI:
    db = db or Database(DB_PATH)
    db.init_schema()
    app = ELOREApp(db)
    eng = app.engine
    api = FastAPI(title="ELORE", version="3.0.0")

    from fastapi.middleware.cors import CORSMiddleware
    api.add_middleware(CORSMiddleware, allow_origins=["*"],
                       allow_methods=["*"], allow_headers=["*"])

    # Map domain errors to clean 4xx instead of opaque 500s, so the UI shows a useful message.
    from fastapi.responses import JSONResponse
    from ..platform.database import ImmutableSessionError

    @api.exception_handler(ValueError)
    async def _value_error(_req, exc):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @api.exception_handler(ImmutableSessionError)
    async def _immutable(_req, exc):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @api.get("/api/questions")
    def list_questions():
        return eng.episodic.list_questions()

    @api.post("/api/questions")
    def ask(body: AskBody):
        return {"id": app.capture(body.text, body.channel, body.asker, body.held_out)}

    @api.post("/api/investigations")
    def investigate(body: InvestigateBody):
        return app.investigate(body.question_id, body.run_kind, body.apply_lessons).model_dump()

    @api.get("/api/investigations/{session_id}")
    def get_session(session_id: str):
        s = eng.episodic.get_session(session_id)
        if not s:
            raise HTTPException(404, "session not found")
        return s.model_dump()

    @api.get("/api/investigations/{session_id}/trace")
    def get_trace(session_id: str):
        return eng.episodic.reasoning_steps(session_id)

    @api.get("/api/cases/{case_id}/events")
    def case_events(case_id: str):
        return eng.episodic.events_for_case(case_id)

    @api.post("/api/expert-reviews")
    def expert_review(body: ExpertBody):
        evidence_set = body.expert_evidence_set
        if not evidence_set:
            # Auto-detect: run semantic retrieval against the expert answer text.
            # The chunks most similar to the expert's wording are the sources they drew from.
            try:
                chunks, _ = eng.retriever.retrieve_chunks(body.text, k=8)
                evidence_set = list(dict.fromkeys(c.source_id for c in chunks if c.score > 0.0))
            except Exception:
                evidence_set = []
        return {"expert_answer_id": app.submit_expert(
            body.question_id, body.text, evidence_set, body.true_root_cause,
            body.expert_reasoning)}

    @api.post("/api/learning-events")
    def learning_event(body: dict):
        qid = body["question_id"]
        leid, gap = app.gap_analyze(qid)
        v1 = eng.episodic.session_by_question_kind(qid, "v1")
        expert = eng.episodic.expert_by_question(qid)
        d = gap.model_dump()
        d["reasoning_gap"] = d.get("missing_reasoning")
        d["ai_root_cause"] = v1.root_cause.terminal_entity_id if v1 else None
        d["expert_root_cause"] = expert.true_root_cause if expert else None
        return {"learning_event_id": leid, **d}

    @api.get("/api/ground-truth/{question_id}")
    def ground_truth(question_id: str):
        gt = app._ground_truth(question_id)
        if not gt:
            return {"available": False}
        return {"available": True, "text": gt["text"],
                "true_root_cause": gt["true_root_cause"],
                "expert_evidence_set": gt["expert_evidence_set"]}

    @api.post("/api/learn/{question_id}")
    def learn(question_id: str):
        # Runs gap -> distill -> V2 -> ablation -> evaluate using the SUBMITTED expert,
        # and returns the full V1 and V2 sessions for the side-by-side comparison.
        return app.learn_and_compare(question_id)

    @api.post("/api/lessons/distill")
    def distill(body: dict):
        return app.distill(body["learning_event_id"]).model_dump()

    @api.get("/api/lessons")
    def list_lessons():
        out = []
        for l in app.list_lessons():
            d = l.model_dump()
            d["directive"] = d.get("directive_text", "")  # frontend reads `directive`
            out.append(d)
        return out

    @api.get("/api/metrics")
    def metrics(question_id: str | None = None):
        if question_id:
            return [dict(r) for r in db.q(
                "SELECT run_kind, name, value FROM metrics WHERE question_id=? ORDER BY ts", (question_id,))]
        return [dict(r) for r in db.q("SELECT question_id, run_kind, name, value FROM metrics")]

    @api.get("/api/attributions/{lesson_id}")
    def attributions(lesson_id: str):
        chains = eng.procedural.chains_for_lesson(lesson_id)
        for c in chains:
            c["helpful"] = bool(c.get("helpful"))            # SQLite stores 0/1; frontend wants bool
            c["lesson_necessary"] = bool(c.get("lesson_necessary"))
            c["links"] = eng.procedural.chain_links(c["id"])
        return chains

    @api.get("/api/graph/full")
    def graph_full():
        edges = [{"id": e["id"], "source": e["src_id"], "target": e["dst_id"],
                  "rel_type": e["rel_type"], "evidence_chunk_id": e.get("evidence_chunk_id")}
                 for e in eng.graph.all_edges()]
        return {"nodes": eng.graph.all_entities(), "edges": edges}

    @api.post("/api/cycle/{question_id}")
    def cycle(question_id: str):
        return app.full_learning_cycle(question_id)

    @api.post("/api/heldout/{question_id}")
    def heldout(question_id: str):
        return app.run_heldout_probe(question_id)

    return api


app = create_app()
