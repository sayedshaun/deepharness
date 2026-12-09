"""Long-term memory: facts kept across conversations, apart per namespace."""

from __future__ import annotations

import sqlite3
import threading
from abc import ABC, abstractmethod
from pathlib import Path


class Memory(ABC):
    """Where an agent's lasting facts are kept, one namespace per user or tenant.

    Only storage: which facts are saved, and how they reach the model, through
    tools or the system prompt, are left to the application.
    """

    @abstractmethod
    def add(self, namespace: str, fact: str) -> None: ...

    @abstractmethod
    def search(self, namespace: str, query: str, limit: int = 5) -> list[str]:
        """The facts that best match the query, best first."""

    @abstractmethod
    def recent(self, namespace: str, limit: int = 20) -> list[str]:
        """The latest facts, newest first."""


class SqliteMemory(Memory):
    """Keeps facts in one SQLite file, searched by SQLite's FTS5 full-text index.

    One connection, shared across threads behind a lock: sync tools run in
    worker threads, and a connection is otherwise bound to the thread that
    opened it.
    """

    def __init__(self, path: str | Path):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        with self._lock, self._db:
            self._db.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS deepharness_memories "
                "USING fts5(namespace UNINDEXED, fact)"
            )

    def add(self, namespace: str, fact: str) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO deepharness_memories VALUES (?, ?)", (namespace, fact)
            )

    def search(self, namespace: str, query: str, limit: int = 5) -> list[str]:
        # Each word is quoted, so a model's text is never read as FTS5 syntax,
        # and a fact matching any one word counts.
        words = " OR ".join(f'"{word}"' for word in query.replace('"', " ").split())
        if not words:
            return []
        with self._lock:
            rows = self._db.execute(
                "SELECT fact FROM deepharness_memories "
                "WHERE deepharness_memories MATCH ? AND namespace = ? "
                "ORDER BY rank LIMIT ?",
                (words, namespace, limit),
            ).fetchall()
        return [fact for (fact,) in rows]

    def recent(self, namespace: str, limit: int = 20) -> list[str]:
        with self._lock:
            rows = self._db.execute(
                "SELECT fact FROM deepharness_memories WHERE namespace = ? "
                "ORDER BY rowid DESC LIMIT ?",
                (namespace, limit),
            ).fetchall()
        return [fact for (fact,) in rows]

    def close(self) -> None:
        with self._lock:
            self._db.close()
