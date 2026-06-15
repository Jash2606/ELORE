"""SQLite connection + ids/clock + append-only run_log + immutable-session guard."""
from __future__ import annotations

import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Optional

from .config import DB_PATH
from .schema_sql import DDL


class ImmutableSessionError(RuntimeError):
    """Raised on any attempt to overwrite a committed V1 investigation session."""


def now_ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class Database:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else DB_PATH
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self._in_transaction = False

    def init_schema(self) -> None:
        self.conn.executescript(DDL)
        self.conn.commit()

    def reset(self) -> None:
        self.conn.execute("PRAGMA foreign_keys = OFF")
        for (name,) in self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            self.conn.execute(f"DROP TABLE IF EXISTS {name}")
        self.conn.commit()
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.init_schema()

    def close(self) -> None:
        self.conn.close()

    def q(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        return list(self.conn.execute(sql, tuple(params)).fetchall())

    def one(self, sql: str, params: Iterable[Any] = ()) -> Optional[sqlite3.Row]:
        return self.conn.execute(sql, tuple(params)).fetchone()

    def x(self, sql: str, params: Iterable[Any] = ()) -> None:
        self.conn.execute(sql, tuple(params))
        # Only auto-commit when not inside an explicit transaction block.
        if not self._in_transaction:
            self.conn.commit()

    @contextmanager
    def transaction(self):
        """Atomic multi-statement block. Commits on success, rolls back on any exception.

        Reentrant-safe: nested calls are no-ops (the outer transaction owns commit/rollback).
        """
        if self._in_transaction:
            # Already inside a transaction — let the outer block own it.
            yield
            return
        self._in_transaction = True
        self.conn.execute("BEGIN")
        try:
            yield
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        finally:
            self._in_transaction = False

    def assert_v1_writable(self, question_id: str) -> None:
        """V1 sessions are write-once and committed before the expert answer exists,
        so the V1->V2 improvement cannot be leakage. Enforced here, in one place."""
        if self.one("SELECT 1 FROM investigation_sessions WHERE question_id=? AND run_kind='v1'",
                    (question_id,)) is not None:
            raise ImmutableSessionError(f"V1 already committed for {question_id}; it is immutable.")
