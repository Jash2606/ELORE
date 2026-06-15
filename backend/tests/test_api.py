"""Smoke tests for the FastAPI view layer."""
from fastapi.testclient import TestClient

from elore.platform.database import Database
from elore.seed import seed_database
from elore.views.api import create_app


def _client() -> TestClient:
    db = Database(":memory:")
    db.init_schema()
    seed_database(db)
    return TestClient(create_app(db))


def test_list_questions():
    assert len(_client().get("/api/questions").json()) == 13


def test_full_cycle_endpoint():
    body = _client().post("/api/cycle/q_rel23").json()
    assert body["report"]["v2"]["coverage"] == 1.0
    assert body["report"]["v1"]["coverage"] == 0.5
    assert body["lesson_procedure"]["goal_type"] == "causal_root_cause"
    assert len(body["attribution_chain"]["links"]) == 8


def test_investigate_and_trace():
    c = _client()
    s = c.post("/api/investigations",
               json={"question_id": "q_rel23", "run_kind": "v1", "apply_lessons": False}).json()
    assert s["confidence_tier"] == "MEDIUM"
    assert len(c.get(f"/api/investigations/{s['id']}/trace").json()) == 5
    events = c.get(f"/api/cases/{s['case_id']}/events").json()
    assert any(e["event_type"] == "ANSWER_GENERATED" for e in events)


def test_graph_and_attribution_endpoints():
    c = _client()
    full = c.get("/api/graph/full").json()
    assert len(full["nodes"]) == 84 and len(full["edges"]) == 40
    # frontend contract: edges expose source/target/rel_type
    assert {"source", "target", "rel_type"} <= set(full["edges"][0].keys())
    body = c.post("/api/cycle/q_rel23").json()
    chains = c.get(f"/api/attributions/{body['lesson_id']}").json()
    assert len(chains) == 1 and len(chains[0]["links"]) == 8
    assert isinstance(chains[0]["helpful"], bool)


def test_lessons_have_directive():
    c = _client()
    c.post("/api/cycle/q_rel23")
    lessons = c.get("/api/lessons").json()
    assert lessons and "directive" in lessons[0] and lessons[0]["directive"]


def test_idempotent_v1_and_clean_errors():
    c = _client()
    # re-investigating the same V1 must not 500 (immutable -> returns existing)
    a = c.post("/api/investigations", json={"question_id": "q_rel23", "run_kind": "v1"})
    b = c.post("/api/investigations", json={"question_id": "q_rel23", "run_kind": "v1"})
    assert a.status_code == 200 and b.status_code == 200 and a.json()["id"] == b.json()["id"]
    # /cycle on a custom question with no ground truth -> clean 400, not 500
    qid = c.post("/api/questions", json={"text": "totally novel question", "asker": "t"}).json()["id"]
    assert c.post(f"/api/cycle/{qid}").status_code == 400


def test_manual_journey_learn_endpoint():
    """The UI flow: ask -> V1 -> human expert -> /learn returns full V1+V2 for side-by-side."""
    c = _client()
    qid = c.post("/api/questions",
                 json={"text": "Why was release 2.3 delayed?", "channel": "#releases", "asker": "me"}).json()["id"]
    c.post("/api/investigations", json={"question_id": qid, "run_kind": "v1"})
    gt = c.get("/api/ground-truth/q_rel23").json()
    assert gt["available"]
    c.post("/api/expert-reviews", json={
        "question_id": qid, "text": "freeze blocked it",
        "expert_evidence_set": ["src_freeze_fc22", "src_ci_23", "src_jira_mer088", "src_slack_rel23"],
        "true_root_cause": "freeze:FC-22"})
    d = c.post(f"/api/learn/{qid}").json()
    assert d["v1_session"]["root_cause"]["terminal_entity_id"] == "ticket:MER-088"
    assert d["v2_session"]["root_cause"]["terminal_entity_id"] == "freeze:FC-22"
    assert d["v2_session"]["confidence_tier"] == "HIGH"
    assert d["report"]["v1"]["coverage"] == 0.5 and d["report"]["v2"]["coverage"] == 1.0
    assert d["gap"]["ai_root_cause"] == "ticket:MER-088" and d["gap"]["expert_root_cause"] == "freeze:FC-22"
    # V2 discovers evidence V1 missed
    v1s = {x["source_id"] for x in d["v1_session"]["retrieved_chunks"]}
    v2s = {x["source_id"] for x in d["v2_session"]["retrieved_chunks"]}
    assert "src_freeze_fc22" in (v2s - v1s)
