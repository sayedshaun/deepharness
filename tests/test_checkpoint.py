"""Checkpoints: a run carries on where it stopped, not from the start."""

from dataclasses import dataclass, field

import pytest

from deepharness.errors import ConfigurationError, ExecutionError, StepLimitExceeded
from deepharness.graph import (
    Checkpoint,
    Checkpointer,
    Graph,
    GraphInterrupted,
    SqliteCheckpointer,
    concat,
    interrupt,
)


class Memory(Checkpointer):
    def __init__(self):
        self.runs: dict[str, Checkpoint] = {}

    def save(self, run_id, checkpoint):
        self.runs[run_id] = checkpoint

    def load(self, run_id):
        return self.runs.get(run_id)


@dataclass
class State:
    ran: list = field(default_factory=list, metadata={"reducer": concat})
    approved: bool | None = None
    note: str = ""
    rounds: int = 0


def _pipeline(failing: list[bool]) -> Graph:
    """research -> write -> publish, where write fails while failing[0] holds."""
    graph = Graph(State)

    @graph.add(start=True)
    def research(state: State) -> State:
        state.ran.append("research")
        return state

    @graph.add()
    def write(state: State) -> State:
        if failing[0]:
            raise RuntimeError("model timed out")
        state.ran.append("write")
        return state

    @graph.add(end=True)
    def publish(state: State) -> State:
        state.ran.append("publish")
        return state

    graph.connect(research, write)
    graph.connect(write, publish)
    return graph


def _review() -> Graph:
    graph = Graph(State)

    @graph.add(start=True)
    def write(state: State) -> State:
        state.ran.append("write")
        return state

    @graph.add(end=True)
    def review(state: State) -> State:
        state.approved = interrupt("Approve the draft?")
        state.ran.append(f"review:{state.approved}")
        return state

    graph.connect(write, review)
    return graph


async def test_a_crashed_run_carries_on_from_its_last_wave():
    failing = [True]
    executor = _pipeline(failing).build(checkpointer=Memory())

    with pytest.raises(ExecutionError):
        await executor.run(State(), run_id="r1")
    failing[0] = False
    final = await executor.run(run_id="r1")

    assert final.ran == ["research", "write", "publish"]


async def test_a_crash_in_the_first_wave_can_resume():
    graph = Graph(State)
    failing = [True]

    @graph.add(start=True, end=True)
    def only(state: State) -> State:
        if failing[0]:
            raise RuntimeError("boom")
        state.ran.append("only")
        return state

    executor = graph.build(checkpointer=Memory())
    with pytest.raises(ExecutionError):
        await executor.run(State(note="kept"), run_id="r1")
    failing[0] = False
    final = await executor.run(run_id="r1")

    assert (final.ran, final.note) == (["only"], "kept")


async def test_an_interrupt_returns_the_answer_on_resume():
    executor = _review().build(checkpointer=Memory())

    with pytest.raises(GraphInterrupted) as stopped:
        await executor.run(State(), run_id="r1")
    final = await executor.run(run_id="r1", resume=True)

    assert (stopped.value.node_name, stopped.value.value) == (
        "review",
        "Approve the draft?",
    )
    assert final.ran == ["write", "review:True"]


async def test_each_interrupt_in_a_node_gets_its_own_answer():
    graph = Graph(State)

    @graph.add(start=True, end=True)
    def ask_twice(state: State) -> State:
        first = interrupt("first?")
        second = interrupt("second?")
        state.note = f"{first},{second}"
        return state

    executor = graph.build(checkpointer=Memory())
    with pytest.raises(GraphInterrupted):
        await executor.run(State(), run_id="r1")
    with pytest.raises(GraphInterrupted) as again:
        await executor.run(run_id="r1", resume="a")
    final = await executor.run(run_id="r1", resume="b")

    assert again.value.value == "second?"
    assert final.note == "a,b"


async def test_an_interrupt_reruns_its_whole_wave():
    graph = Graph(State)

    @graph.add(start=True)
    def sibling(state: State) -> State:
        state.ran.append("sibling")
        return state

    @graph.add(start=True)
    def ask(state: State) -> State:
        state.approved = interrupt("ok?")
        return state

    executor = graph.build(checkpointer=Memory())
    with pytest.raises(GraphInterrupted):
        await executor.run(State(), run_id="r1")
    final = await executor.run(run_id="r1", resume=True)

    assert final.ran == ["sibling"]  # once: the interrupted wave was never merged
    assert final.approved is True


async def test_a_branch_skipped_before_a_crash_stays_skipped():
    graph = Graph(State)
    failing = [True]

    @graph.add(start=True)
    def decide(state: State) -> State:
        return state

    @graph.add()
    def revise(state: State) -> State:
        state.ran.append("revise")
        return state

    @graph.add()
    def publish(state: State) -> State:
        if failing[0]:
            raise RuntimeError("boom")
        state.approved = False  # would now route to revise, if re-checked
        return state

    graph.connect(decide, revise, condition=lambda s: s.approved is False)
    graph.connect(decide, publish)
    executor = graph.build(checkpointer=Memory())

    with pytest.raises(ExecutionError):
        await executor.run(State(), run_id="r1")
    failing[0] = False
    final = await executor.run(run_id="r1")

    assert final.ran == []


async def test_a_resumed_loop_keeps_counting_toward_max_steps():
    graph = Graph(State)

    @graph.add(start=True, end=True)
    def again(state: State) -> State:
        state.rounds += 1
        if state.rounds == 2:
            state.approved = interrupt("keep going?")
        return state

    graph.connect(again, again, loop=True)
    executor = graph.build(checkpointer=Memory())

    with pytest.raises(GraphInterrupted):
        await executor.run(State(), run_id="r1", max_steps=5)
    with pytest.raises(StepLimitExceeded) as stopped:
        await executor.run(run_id="r1", resume=True, max_steps=5)

    assert stopped.value.state.rounds == 5


async def test_a_new_run_under_an_old_id_starts_fresh():
    memory = Memory()
    executor = _review().build(checkpointer=memory)
    with pytest.raises(GraphInterrupted):
        await executor.run(State(note="old"), run_id="r1")

    with pytest.raises(GraphInterrupted):
        await executor.run(State(note="new"), run_id="r1")

    assert memory.runs["r1"].state.note == "new"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"run_id": "missing"}, "no saved run"),
        ({"resume": True}, "pass run_id"),
        ({"state": State(), "run_id": "r1", "resume": True}, "pass run_id"),
    ],
)
async def test_misuse_is_refused(kwargs, message):
    executor = _review().build(checkpointer=Memory())

    with pytest.raises(ConfigurationError, match=message):
        await executor.run(**kwargs)


async def test_resuming_a_run_that_is_not_waiting_is_refused():
    executor = _pipeline([False]).build(checkpointer=Memory())
    await executor.run(State(), run_id="r1")

    with pytest.raises(ConfigurationError, match="not waiting"):
        await executor.run(run_id="r1", resume=True)


async def test_run_id_needs_a_checkpointer():
    with pytest.raises(ConfigurationError, match="checkpointer"):
        await _review().build().run(State(), run_id="r1")


async def test_a_run_saved_by_another_graph_is_refused():
    memory = Memory()
    await _pipeline([False]).build(checkpointer=memory).run(State(), run_id="r1")

    with pytest.raises(ConfigurationError, match="other nodes"):
        await _review().build(checkpointer=memory).run(run_id="r1")


def test_interrupt_outside_a_node_is_refused():
    with pytest.raises(ConfigurationError, match="inside a graph node"):
        interrupt("hello?")


async def test_an_interrupt_without_a_checkpointer_still_stops_the_run():
    with pytest.raises(GraphInterrupted):
        await _review().build().run(State())


async def test_sqlite_keeps_a_run_across_checkpointer_instances(tmp_path):
    path = tmp_path / "runs.db"
    first = SqliteCheckpointer(path)
    with pytest.raises(GraphInterrupted):
        await _review().build(checkpointer=first).run(State(), run_id="post-42")
    first.close()

    later = SqliteCheckpointer(path)
    final = (
        await _review().build(checkpointer=later).run(run_id="post-42", resume=False)
    )
    later.close()

    assert final.ran == ["write", "review:False"]
    assert SqliteCheckpointer(path).load("other") is None


async def test_an_async_node_can_interrupt():
    graph = Graph(State)

    @graph.add(start=True, end=True)
    async def ask(state: State) -> State:
        state.note = interrupt("name?")
        return state

    executor = graph.build(checkpointer=Memory())
    with pytest.raises(GraphInterrupted):
        await executor.run(State(), run_id="r1")
    final = await executor.run(run_id="r1", resume="Ada")

    assert final.note == "Ada"
