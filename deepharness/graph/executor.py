from __future__ import annotations

import asyncio
import copy
import dataclasses
import inspect
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from ..errors import (
    ConcurrentUpdateError,
    ConfigurationError,
    ExecutionError,
    GraphInterrupted,
    StepLimitExceeded,
)
from .builder import Condition, NodeSpec
from .checkpoint import Checkpoint, Checkpointer, _Answers, _answers, _Interrupted
from .diagram import to_text
from .events import GraphEvent, GraphFinished, NodeFinished, NodeStarted
from .mermaid import to_mermaid

Loop = tuple[str, str, Condition | None, frozenset[str]]
"""(source, target, condition, body) - see Graph.connect(loop=True)."""

GraphEventHook = Callable[[GraphEvent], Awaitable[None] | None]
"""Called with every event a run emits, so run() can be observed without
iterating astream_events(). May be async."""

_UNSET: Any = object()


class Executor:
    """Runs a built Graph to completion, merging concurrent branches' state.

    Nodes with no unmet dependencies run concurrently in each wave. After a
    wave completes, each branch's resulting state is merged back by field: a
    field is applied only if it changed relative to the state the wave started
    from. Two branches changing the same field need a reducer on it, otherwise
    the merge raises rather than silently drop one branch's work.

    A loop edge whose condition holds re-runs the nodes between its two ends,
    so the graph can iterate. max_steps bounds that.

    With a checkpointer, a run given a run_id is saved after every wave, so it
    can carry on after a crash, or after a node's interrupt() is answered.
    """

    __slots__ = (
        "_checkpointer",
        "_loops",
        "_nodes",
        "_on_event",
        "_predecessors",
        "_state_type",
    )

    def __init__(
        self,
        nodes: dict[str, NodeSpec],
        predecessors: dict[str, list[tuple[str, Condition | None]]],
        loops: list[Loop] | None = None,
        state_type: type | None = None,
        on_event: GraphEventHook | None = None,
        checkpointer: Checkpointer | None = None,
    ):
        self._nodes = nodes
        self._predecessors = predecessors
        self._loops = loops or []
        self._state_type = state_type
        self._on_event = on_event
        self._checkpointer = checkpointer

    def diagram(self) -> str:
        """A box-drawing picture of the graph, laid out top to bottom by wave.

        Returns the text rather than printing it: where the drawing goes is the
        caller's business, not this object's.
        """
        return to_text(self._nodes, self._predecessors, self._loops)

    def mermaid(self) -> str:
        """The graph as a Mermaid flowchart, which GitHub and many docs tools draw.

        Returns the text alone, without a ```mermaid fence, so it can also go
        into a .mmd file or a Mermaid editor as it is.
        """
        return to_mermaid(self._nodes, self._predecessors, self._loops)

    async def run(
        self,
        state: Any = None,
        *,
        run_id: str | None = None,
        resume: Any = _UNSET,
        max_steps: int = 50,
    ) -> Any:
        """Run the graph over one state object, returning it once no node is ready.

        Omitting the state builds one from the type the Graph was declared with,
        so a graph whose fields all have defaults needs no argument at all. The
        state is checked against that type before anything runs: the wrong shape
        otherwise surfaces as an AttributeError from whichever node happened to
        touch a missing field first.

        With a checkpointer, `run_id` names the run it is saved under. Given a
        state, it starts that run afresh; without one, it carries on from the
        run's last checkpoint, and `resume` is the answer a waiting interrupt()
        returns. max_steps counts every wave of the run, before and after.
        """
        async for event in self.astream_events(
            state, run_id=run_id, resume=resume, max_steps=max_steps
        ):
            if isinstance(event, GraphFinished):
                return event.state
        raise AssertionError("unreachable: astream_events always ends finished")

    async def astream_events(
        self,
        state: Any = None,
        *,
        run_id: str | None = None,
        resume: Any = _UNSET,
        max_steps: int = 50,
    ) -> AsyncIterator[GraphEvent]:
        """Run the graph like run(), reporting each node as it starts and ends.

        The only driver: run() consumes this and keeps the final state, so the
        scheduling exists once. Ends with one GraphFinished carrying the state,
        or raises what run() would. Each event goes to on_event, when one was
        given, before the caller sees it.
        """
        async for event in self._events(state, run_id, resume, max_steps):
            if self._on_event is not None:
                notified = self._on_event(event)
                if inspect.isawaitable(notified):
                    await notified
            yield event

    async def _events(
        self, state: Any, run_id: str | None, resume: Any, max_steps: int
    ) -> AsyncIterator[GraphEvent]:
        start = self._start(state, run_id, resume)
        if start is not None:
            state = start.state
        if state is None:
            if self._state_type is None:
                raise ConfigurationError(
                    "this graph has no declared state type, so run() needs a state"
                )
            state = self._state_type()
        if self._state_type is not None and not isinstance(state, self._state_type):
            raise ConfigurationError(
                f"this graph runs on {self._state_type.__name__}, got "
                f"{type(state).__name__}"
            )
        current = copy.deepcopy(state)
        if start is None:
            finished: set[str] = set()
            skipped: set[str] = set()
            ready = [name for name, spec in self._nodes.items() if spec.start]
            used, answers = 0, {}
            # Saved before anything runs, so a crash in the first wave can
            # resume, and a reused run_id never resumes the run it held before.
            self._save(
                run_id,
                Checkpoint(
                    copy.deepcopy(current), frozenset(), frozenset(), tuple(ready), 0
                ),
            )
        else:
            finished, skipped = set(start.finished), set(start.skipped)
            ready, used, answers = list(start.ready), start.steps, start.answers

        for step in range(used, max_steps):
            if not ready:
                yield GraphFinished(current)
                return

            snapshot = copy.deepcopy(current)
            for name in ready:
                yield NodeStarted(name)
            # Merged in wave order, so a reducer sees branches in a stable order,
            # but reported in completion order, as each node actually ends.
            results: list[Any] = [None] * len(ready)
            try:
                async for index, result, took in self._run_wave(
                    ready, snapshot, answers
                ):
                    results[index] = result
                    yield NodeFinished(ready[index], took)
            except GraphInterrupted as stop:
                # The whole wave runs again on resume: its other nodes were
                # cancelled, and the waiting one starts over to get its answer.
                self._save(
                    run_id,
                    Checkpoint(
                        snapshot,
                        frozenset(finished),
                        frozenset(skipped),
                        tuple(ready),
                        step,
                        interrupted=stop.node_name,
                        answers=answers,
                    ),
                )
                raise

            _merge(current, snapshot, results)
            answers = {}
            finished.update(ready)

            reentered = self._reenter_loops(set(ready), finished, current)
            skipped &= finished  # a re-entered loop body may run this time
            ready = self._next_ready(finished, skipped, current)
            # A re-entered loop head has no unfinished predecessors to wait on,
            # so schedule it directly rather than through dependency readiness.
            ready += [name for name in reentered if name not in ready]
            self._save(
                run_id,
                Checkpoint(
                    copy.deepcopy(current),
                    frozenset(finished),
                    frozenset(skipped),
                    tuple(ready),
                    step + 1,
                ),
            )

        raise StepLimitExceeded(max_steps, state=current)

    def _start(self, state: Any, run_id: str | None, resume: Any) -> Checkpoint | None:
        """The checkpoint a run carries on from, or None for a fresh run."""
        if run_id is not None and self._checkpointer is None:
            raise ConfigurationError("run_id needs a checkpointer; pass one to build()")
        if run_id is None or state is not None:
            if resume is not _UNSET:
                raise ConfigurationError(
                    "resume= carries on a saved run: pass run_id= and no state"
                )
            return None

        assert self._checkpointer is not None
        checkpoint = self._checkpointer.load(run_id)
        if checkpoint is None:
            raise ConfigurationError(f"no saved run with run_id {run_id!r}")
        unknown = sorted(
            {*checkpoint.finished, *checkpoint.skipped, *checkpoint.ready}
            - self._nodes.keys()
        )
        if unknown:
            raise ConfigurationError(
                f"run {run_id!r} was saved by a graph with other nodes: "
                f"{', '.join(unknown)}"
            )
        if resume is _UNSET:
            return checkpoint
        waiting = checkpoint.interrupted
        if waiting is None:
            raise ConfigurationError(f"run {run_id!r} is not waiting on an interrupt")
        given = checkpoint.answers.get(waiting, ())
        return dataclasses.replace(
            checkpoint, answers={**checkpoint.answers, waiting: (*given, resume)}
        )

    def _save(self, run_id: str | None, checkpoint: Checkpoint) -> None:
        if run_id is not None and self._checkpointer is not None:
            self._checkpointer.save(run_id, checkpoint)

    async def _run_wave(
        self, names: list[str], snapshot: Any, answers: dict[str, tuple[Any, ...]]
    ) -> AsyncIterator[tuple[int, Any, float]]:
        """Run one wave's nodes concurrently, yielding (position, state, seconds)."""
        tasks = [
            asyncio.create_task(
                _timed_node(
                    name,
                    self._nodes[name].func,
                    copy.deepcopy(snapshot),
                    answers.get(name, ()),
                )
            )
            for name in names
        ]
        position = {task: index for index, task in enumerate(tasks)}
        try:
            pending = set(tasks)
            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for task in sorted(done, key=position.__getitem__):
                    result, took = task.result()
                    yield position[task], result, took
        finally:
            # A failed node ends the run, so its siblings' work has no reader.
            for task in tasks:
                task.cancel()

    def _reenter_loops(
        self, just_ran: set[str], finished: set[str], state: Any
    ) -> list[str]:
        """Clear the bodies of any loop edges taken this wave, returning heads."""
        heads: list[str] = []
        for source, target, condition, body in self._loops:
            if source not in just_ran:
                continue
            if condition is not None and not condition(state):
                continue
            finished.difference_update(body)
            if target not in heads:
                heads.append(target)
        return heads

    def _next_ready(
        self, finished: set[str], skipped: set[str], state: Any
    ) -> list[str]:
        """The nodes to run next, marking the ones no active edge reaches skipped.

        An edge is active only when its source actually ran, so a skip carries
        on downstream instead of a skipped branch's successors running anyway.
        Repeated until nothing new is skipped, since a skip can settle a node
        this pass already looked at.
        """
        ready: list[str] = []
        changed = True
        while changed:
            changed = False
            for name in self._nodes:
                if name in finished or name in ready:
                    continue

                preds = self._predecessors[name]
                if not preds or not all(source in finished for source, _ in preds):
                    continue

                if any(
                    source not in skipped and (condition is None or condition(state))
                    for source, condition in preds
                ):
                    ready.append(name)
                else:
                    finished.add(name)
                    skipped.add(name)
                    changed = True

        return ready


async def _timed_node(
    name: str, func: Any, state: Any, answers: tuple[Any, ...]
) -> tuple[Any, float]:
    started = time.monotonic()
    result = await _run_node(name, func, state, answers)
    return result, time.monotonic() - started


async def _run_node(name: str, func: Any, state: Any, answers: tuple[Any, ...]) -> Any:
    # Each node runs in its own task, and to_thread copies the context, so
    # interrupt() inside it sees this node's answers and no other's.
    _answers.set(_Answers(answers))
    try:
        if inspect.iscoroutinefunction(func):
            return await func(state)
        return await asyncio.to_thread(func, state)
    except _Interrupted as stop:
        raise GraphInterrupted(name, stop.value) from stop
    except Exception as exc:
        raise ExecutionError(name, exc) from exc


def _merge(current: Any, before: Any, branch_results: list[Any]) -> None:
    for field in dataclasses.fields(current):
        original = getattr(before, field.name)
        written = [
            getattr(result, field.name)
            for result in branch_results
            if getattr(result, field.name) != original
        ]
        if not written:
            continue
        if len(written) == 1:
            setattr(current, field.name, written[0])
            continue

        reducer = field.metadata.get("reducer")
        if reducer is None:
            raise ConcurrentUpdateError(field.name, len(written))
        setattr(current, field.name, reducer(original, written))
