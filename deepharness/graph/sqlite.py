"""A Checkpointer on SQLite, from the standard library."""

from __future__ import annotations

import pickle
import sqlite3
import threading
from pathlib import Path

from .checkpoint import Checkpoint, Checkpointer


class SqliteCheckpointer(Checkpointer):
    """Keeps the latest checkpoint of each run in one SQLite file.

    Checkpoints are pickled, so any picklable state works, including one that
    holds an AgentState - but unpickling runs code, so only open a database
    this application wrote. The state's class must be importable when a run
    is loaded, which rules out one defined inside a function.

    One connection, shared across threads behind a lock: an executor may be
    driven from a different thread than the one that built this.
    """

    def __init__(self, path: str | Path):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        with self._lock, self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS deepharness_checkpoints "
                "(run_id TEXT PRIMARY KEY, checkpoint BLOB NOT NULL)"
            )

    def save(self, run_id: str, checkpoint: Checkpoint) -> None:
        data = pickle.dumps(checkpoint)
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO deepharness_checkpoints VALUES (?, ?)",
                (run_id, data),
            )

    def load(self, run_id: str) -> Checkpoint | None:
        with self._lock:
            row = self._db.execute(
                "SELECT checkpoint FROM deepharness_checkpoints WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return None if row is None else pickle.loads(row[0])

    def close(self) -> None:
        with self._lock:
            self._db.close()
