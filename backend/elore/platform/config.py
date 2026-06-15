"""Central configuration — every tunable in one place."""
from __future__ import annotations

import os
from pathlib import Path

# --- paths -----------------------------------------------------------------
BACKEND_ROOT = Path(__file__).resolve().parents[2]          # .../backend
DATA_DIR = BACKEND_ROOT / "data"
SOURCES_FILE = DATA_DIR / "sources.json"
GRAPH_FILE = DATA_DIR / "graph.json"
QUESTIONS_FILE = DATA_DIR / "questions.json"
GROUND_TRUTH_FILE = DATA_DIR / "ground_truth.json"
DB_PATH = Path(os.environ.get("ELORE_DB", str(BACKEND_ROOT / "elore.db")))

# --- load .env (best-effort, no hard dependency) ---------------------------
try:
    from dotenv import load_dotenv
    for _p in (BACKEND_ROOT / ".env", BACKEND_ROOT.parent / ".env"):
        if _p.exists():
            load_dotenv(_p)
except Exception:
    pass

# The user's key may be named CLAUDE_API (their .env) or the SDK-standard ANTHROPIC_API_KEY.
CLAUDE_API_KEY = os.environ.get("CLAUDE_API") or os.environ.get("ANTHROPIC_API_KEY")


def resolve_llm_backend() -> str:
    """Explicit ELORE_LLM wins; else use Claude when a key is present; else the offline stub.
    Tests pin ELORE_LLM=stub for deterministic, offline, free runs."""
    explicit = os.environ.get("ELORE_LLM")
    if explicit:
        return explicit
    return "claude" if CLAUDE_API_KEY else "stub"


# --- providers (Claude when a key is configured; offline stub otherwise) ---
LLM_BACKEND = resolve_llm_backend()                          # "stub" | "claude"
EMBED_BACKEND = os.environ.get("ELORE_EMBED", "hashing")    # "hashing" | "sbert"
HAIKU_MODEL = os.environ.get("ELORE_HAIKU", "claude-haiku-4-5")
OPUS_MODEL = os.environ.get("ELORE_OPUS", "claude-opus-4-8")
EMBED_DIM = 256
SBERT_MODEL = os.environ.get("ELORE_SBERT", "BAAI/bge-small-en-v1.5")

# --- retrieval / reasoning knobs -------------------------------------------
BASE_TOP_K = 2                  # tight base semantic budget
BASE_HOP = 1                    # base reasoner takes ONE causal hop (accepts the symptom)
MAX_INVESTIGATION_STEPS = 3     # bound on procedure-driven continuation (architecture: <=3)
LESSON_SIM_THRESHOLD = 0.55     # semantic-fallback procedure retrieval (untuned at small N)
LOW_CONF_THRESHOLD = 0.6

RESPONSE_TIME_BUDGET_S = 15.0
TARGETS = {
    "similarity": 0.75, "root_cause": 0.70, "coverage": 0.80,
    "improvement": 0.20, "response_time_s": 15.0,
}
