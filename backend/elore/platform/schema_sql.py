"""DDL grouped BY MEMORY MODULE so the schema itself shows the three memories."""

DDL = """
PRAGMA foreign_keys = ON;

-- ============================ SEMANTIC MEMORY ============================
CREATE TABLE IF NOT EXISTS knowledge_sources(
    id TEXT PRIMARY KEY, source_type TEXT, title TEXT, body TEXT, uri TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS chunks(
    id TEXT PRIMARY KEY, source_id TEXT, text TEXT, embedding BLOB, entity_refs TEXT,
    FOREIGN KEY(source_id) REFERENCES knowledge_sources(id));

-- ===================== SEMANTIC MEMORY (structured graph) ===============
CREATE TABLE IF NOT EXISTS entities(
    id TEXT PRIMARY KEY, type TEXT, name TEXT, attrs TEXT, valid_ts TEXT);
CREATE TABLE IF NOT EXISTS edges(
    id TEXT PRIMARY KEY, src_id TEXT, dst_id TEXT, rel_type TEXT, ts TEXT, evidence_chunk_id TEXT,
    CHECK (rel_type IN ('caused_by','blocks','depends_on','owns')));

-- ============================ EPISODIC MEMORY ===========================
CREATE TABLE IF NOT EXISTS questions(
    id TEXT PRIMARY KEY, text TEXT, channel TEXT, asker TEXT, ts TEXT,
    qclass TEXT, qclass_confidence REAL, target_entities TEXT, is_held_out INT DEFAULT 0);

-- the PRIMARY object: complete lifecycle of one question
CREATE TABLE IF NOT EXISTS investigation_cases(
    id TEXT PRIMARY KEY, question_id TEXT, status TEXT DEFAULT 'open', created_ts TEXT,
    FOREIGN KEY(question_id) REFERENCES questions(id));

-- one PASS of an investigation
CREATE TABLE IF NOT EXISTS investigation_sessions(
    id TEXT PRIMARY KEY, case_id TEXT, question_id TEXT, run_kind TEXT, goal_type TEXT, payload TEXT,
    confidence_tier TEXT, confidence_score REAL, abstained INT, answer_text TEXT,
    elapsed_ms INT, created_ts TEXT,
    CHECK (run_kind IN ('v1','v2','v2_ablation','heldout','heldout_ablation')),
    CHECK (confidence_tier IN ('HIGH','MEDIUM','LOW','ABSTAIN')),
    FOREIGN KEY(case_id) REFERENCES investigation_cases(id),
    FOREIGN KEY(question_id) REFERENCES questions(id));

-- unified append-only EVENT STREAM (the audit/replay spine)
CREATE TABLE IF NOT EXISTS investigation_events(
    id TEXT PRIMARY KEY, case_id TEXT, session_id TEXT, seq INT, event_type TEXT, payload TEXT, ts TEXT);

-- projections derived from the event stream / session (materialized for fast query)
CREATE TABLE IF NOT EXISTS reasoning_steps(
    id TEXT PRIMARY KEY, session_id TEXT, step_no INT, stage TEXT, input TEXT, output TEXT,
    evidence_ids TEXT, checks_run TEXT, check_results TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS lesson_application_traces(
    id TEXT PRIMARY KEY, session_id TEXT, lesson_id TEXT, trigger_match TEXT,
    checks_injected TEXT, checks_fired TEXT, directives_executed TEXT, behavior_changes TEXT,
    conclusion_before TEXT, conclusion_after TEXT, ts TEXT);

CREATE TABLE IF NOT EXISTS expert_answers(
    id TEXT PRIMARY KEY, question_id TEXT, text TEXT, expert_evidence_set TEXT,
    true_root_cause TEXT, expert_reasoning TEXT, ground_truth_source TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS learning_events(
    id TEXT PRIMARY KEY, question_id TEXT, v1_session_id TEXT, expert_answer_id TEXT,
    missing_evidence TEXT, missing_evidence_categories TEXT, missing_reasoning TEXT,
    root_cause_gap TEXT, stopped_at_symptom INT, severity TEXT, expert_validated INT, created_ts TEXT);

-- =========================== PROCEDURAL MEMORY ==========================
CREATE TABLE IF NOT EXISTS lessons(
    id TEXT PRIMARY KEY, source_learning_event_id TEXT, trigger_class TEXT,
    trigger_entity_types TEXT, trigger_embedding BLOB, procedure TEXT, directive_text TEXT,
    rationale TEXT, injection_mode TEXT DEFAULT 'advisory', entity_free INT DEFAULT 1,
    applicability_guard TEXT, priority INT DEFAULT 100, supersedes_lesson_id TEXT,
    times_applied INT DEFAULT 0, times_helpful INT DEFAULT 0, active INT DEFAULT 1, created_ts TEXT,
    CHECK (injection_mode IN ('advisory')));

-- attribution CHAIN (header + ordered typed links over events)
CREATE TABLE IF NOT EXISTS attribution_chains(
    id TEXT PRIMARY KEY, case_id TEXT, question_id TEXT, lesson_id TEXT,
    helpful INT, lesson_necessary INT, counterfactual_id TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS attribution_links(
    id TEXT PRIMARY KEY, chain_id TEXT, step INT, link_type TEXT, payload TEXT, source_event_ids TEXT, ts TEXT);

-- ======================= MEASUREMENT & COUNTERFACTUAL ===================
CREATE TABLE IF NOT EXISTS metrics(
    id TEXT PRIMARY KEY, question_id TEXT, run_kind TEXT, name TEXT, value REAL, ts TEXT);
CREATE TABLE IF NOT EXISTS counterfactual_traces(
    id TEXT PRIMARY KEY, question_id TEXT, kind TEXT, with_lesson_session TEXT,
    without_lesson_session TEXT, metric_deltas TEXT, conclusion_changed INT, ts TEXT);

-- ================================ INDEXES ===============================
CREATE INDEX IF NOT EXISTS ix_chunks_source ON chunks(source_id);
CREATE INDEX IF NOT EXISTS ix_edges_src ON edges(src_id);
CREATE INDEX IF NOT EXISTS ix_edges_rel ON edges(rel_type);
CREATE INDEX IF NOT EXISTS ix_cases_q ON investigation_cases(question_id);
CREATE INDEX IF NOT EXISTS ix_sessions_case ON investigation_sessions(case_id, run_kind);
CREATE INDEX IF NOT EXISTS ix_sessions_q ON investigation_sessions(question_id, run_kind);
CREATE INDEX IF NOT EXISTS ix_events_case ON investigation_events(case_id, seq);
CREATE INDEX IF NOT EXISTS ix_steps_session ON reasoning_steps(session_id, step_no);
CREATE INDEX IF NOT EXISTS ix_lat_session ON lesson_application_traces(session_id);
CREATE INDEX IF NOT EXISTS ix_metrics_q ON metrics(question_id, name);
CREATE INDEX IF NOT EXISTS ix_lessons_class ON lessons(trigger_class, active);
CREATE INDEX IF NOT EXISTS ix_chain_lesson ON attribution_chains(lesson_id);
CREATE INDEX IF NOT EXISTS ix_links_chain ON attribution_links(chain_id, step);
CREATE INDEX IF NOT EXISTS ix_cf_q ON counterfactual_traces(question_id);
"""
