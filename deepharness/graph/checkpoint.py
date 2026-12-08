"""Saving where a graph run stands, so it can carry on after a crash or a pause.

A run's state holds its data but not its place: which nodes have run, which a
false condition ruled out, what runs next. A Checkpoint is both, taken after
every wave and handed to a Checkpointer, so a run picks up where it stopped
instead of starting over.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from ..errors import ConfigurationError


@dataclass(slots=True)
class Checkpoint:
    """Where a run stands after a wave: what a Checkpointer stores.

    `state` is the graph's state after the wave. The other fields are the
    executor's position, kept here because the state cannot hold them; nothing
    but a Checkpointer needs to read them. `interrupted` names the node waiting
    on an answer, and `answers` holds those already given, per node, since a
    node that calls interrupt() twice runs again from the top on each resume.
    """

    state: Any
    finished: frozenset[str]
    skipped: frozenset[str]
    ready: tuple[str, ...]
    steps: int
    interrupted: str | None = None
    answers: dict[str, tuple[Any, ...]] = field(default_factory=dict)


class Checkpointer(ABC):
    """Stores the latest checkpoint of each run, under a run id the caller picks.

    Two methods, so a store of your own - Postgres, Redis, a file - is a small
    subclass. The executor calls them between waves, never concurrently.
    """

    @abstractmethod
    def save(self, run_id: str, checkpoint: Checkpoint) -> None: ...

    @abstractmethod
    def load(self, run_id: str) -> Checkpoint | None: ...


class _Interrupted(Exception):
    """How interrupt() stops a node; the executor turns it into GraphInterrupted."""

    def __init__(self, value: Any):
        self.value = value
        super().__init__(value)


@dataclass(slots=True)
class _Answers:
    given: tuple[Any, ...]
    used: int = 0


_answers: ContextVar[_Answers | None] = ContextVar("deepharness_answers", default=None)


def interrupt(value: Any = None) -> Any:
    """Stop the run until someone answers `value`, then return their answer.

    Call it from inside a graph node. The first time, the run stops with
    GraphInterrupted carrying `value`; `executor.run(run_id=..., resume=answer)`
    then runs the node again from the top, and this call returns `answer`. Code
    before the call therefore runs again too, so keep it free of side effects.
    """
    answers = _answers.get()
    if answers is None:
        raise ConfigurationError("interrupt() can only be called inside a graph node")
    if answers.used < len(answers.given):
        answers.used += 1
        return answers.given[answers.used - 1]
    raise _Interrupted(value)
