import os
import sys
from pathlib import Path

import pytest

# Pin tests to the deterministic offline stub BEFORE importing elore, so the suite
# stays reproducible and free even when a CLAUDE_API key is present in .env.
os.environ["ELORE_LLM"] = "stub"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from elore.controllers import ELOREApp
from elore.platform.database import Database
from elore.seed import seed_database


@pytest.fixture
def db():
    database = Database(":memory:")
    database.init_schema()
    seed_database(database)
    yield database
    database.close()


@pytest.fixture
def app(db):
    return ELOREApp(db)
