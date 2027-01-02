# Graphs

`Graph` wires plain functions into a graph that runs independent branches concurrently and
threads one typed state object through the whole run. It has no idea what an LLM is — use it
for plain orchestration, or put an [`Agent`](agents.md) inside a node.

## State

One dataclass, threaded through every node. A node receives it, mutates it, returns it.

```python
from dataclasses import dataclass
from deepharness import Graph


@dataclass
class State:
    topic: str = ""
    output: str = ""


graph = Graph(State)
```

`executor = graph.build()` checks the wiring and returns the `Executor` that runs it.
`await executor.run(state)` deep-copies the state you hand it, so your original object is never
mutated. Snippets on this page that `await` belong inside an `async def` run with
`asyncio.run(...)`, or paste them into `python -m asyncio`.

## Nodes

`@graph.add()` registers a function as a node. The node name defaults to the function's name.

```python
@graph.add(start=True, name="research")  # explicit name
def research_node(state: State) -> State:
    return state
```

| Flag        | Meaning                                                                                     |
| ----------- | -------------------------------------------------------------------------------------------- |
| `start=True` | Runs in the first wave, with no upstream dependency. At least one node needs it.             |
| `end=True`   | Marks a terminal node. Documentation only today — execution stops when nothing is left to run. |
| `name=...`   | Overrides the node name (defaults to the function name).                                     |

Both `def` and `async def` work. Sync functions run in a worker thread, so a blocking HTTP
call or an `input()` prompt won't block the event loop.

## Edges and conditional routing

`graph.connect(source, target)` declares "target runs after source." Pass either the function
object or its name.

Add a `condition` to branch — the edge is only followed if it returns truthy against the
current state. Here `State` has an `approved: bool` field:

```python
graph.connect(review, publish, condition=lambda s: s.approved)
graph.connect(review, revise, condition=lambda s: not s.approved)
```

After `review` finishes, exactly one of `publish` / `revise` runs. A node is skipped when no
incoming edge is active once its predecessors are done, and an edge from a skipped node is never
active — so a skip carries on to everything only that branch leads to. A node that another,
active edge also reaches still runs, so branches can rejoin.

A condition must be a plain function; `connect()` refuses an `async def` one. Do any awaiting in a
node, store the result on the state, and have the condition read it.

## Parallel execution and state merging

Each wave runs its ready nodes concurrently, then merges results back field by field:

- A field is written back only if the branch **changed** it relative to the state the wave
  started from.
- If **one** branch changed a field, its value is written.
- If **two or more** branches changed the same field, the field's *reducer* decides how to
  combine them. With no reducer declared, the merge raises `ConcurrentUpdateError` rather
  than silently dropping a branch's work.

### Reducers

Declare a reducer in the field's `metadata`, so the merge policy lives with the data:

```python
from dataclasses import dataclass, field

from deepharness.graph import concat


@dataclass
class State:
    findings: list[str] = field(default_factory=list, metadata={"reducer": concat})
```

Now two parallel branches that both append to `findings` combine instead of clobbering.
Built-ins: `concat` for sequences and `merge_dicts` for dicts. A reducer is any
`Callable[[Any, list[Any]], Any]` — it receives the field's value at the start of the wave
plus each branch's value, and returns the merged result.

!!! note "Reducers are only consulted for genuine conflicts"
    A field written by a single branch is assigned directly, so declaring a reducer costs
    nothing on the common path. Fields with no reducer are still perfectly fine — as long as
    only one parallel branch writes each of them.

## Loops

Ordinary edges must form a DAG. To iterate, mark the back-edge with `loop=True`:

```python
graph.connect(think, act, condition=lambda s: bool(s.pending_calls))
graph.connect(act, think, loop=True)
```

When a loop edge is taken, the loop's **head** and everything downstream of it re-run.
Anything *upstream* of the head keeps its result and runs exactly once, so setup work stays
outside the iteration:

```python
graph.connect(load_rubric, critique)  # runs once
graph.connect(draft, critique)
graph.connect(critique, draft, loop=True, condition=lambda s: s.score < 0.8)
```

Requiring the flag is deliberate: it keeps loops visible in the wiring, and it means the
scheduler still only ever sees a DAG. An *undeclared* cycle is a build error.

`run()` builds the state from the type the graph was declared with when you omit it, so a
state whose fields all have defaults needs no argument; pass an instance when a run starts
with real input. It also takes `max_steps` (default 50) as the termination guard. Exceeding
it raises `StepLimitExceeded`, with the partial state on `.state` so a runaway loop is still
inspectable:

```python
from deepharness.graph import StepLimitExceeded

try:
    result = await executor.run(max_steps=20)
except StepLimitExceeded as exc:
    print(exc.state)
```

## Seeing the shape

`executor.diagram()` returns a picture of the wiring, laid out top to bottom by wave, so
nodes drawn side by side are the ones that actually run concurrently:

```python
graph.connect(load_rubric, critique)
graph.connect(draft, critique)
graph.connect(critique, publish, condition=lambda s: s.score >= 0.8)
graph.connect(critique, draft, loop=True, condition=needs_work)

print(graph.build().diagram())
```

```text
╭═════════════╮   ╭═══════╮
│ load_rubric │   │ draft │◀─╮
╰═════════════╯   ╰═══════╯  │
       ╰─────╮        │      │
             ├────────╯      │
             ▼               │
       ╭──────────╮          │
       │ critique │──────────╯
       ╰──────────╯
             │
             ▽
        ╭═════════╮
        │ publish │
        ╰═════════╯

  ↺ critique → draft when needs_work
  ▽ critique → publish (conditional)
```

A double rule (`═`) marks a `start` or `end` node, `▼` an unconditional edge and `▽` a
conditional one. A back-edge is routed up the right margin and named after its condition,
which is why giving the condition a `def` rather than a `lambda` reads better here.

It returns the text rather than printing it, so it is yours to route — a terminal, a log
line, or a test asserting on the shape of a graph you built dynamically.

Two limits worth knowing. A back-edge whose source or target has a sibling to its right
would have to cross that node's box, which would read as an edge that does not exist; rather
than draw a lie it falls back to `(not drawn: no clear margin)` in the notes. And a wide wave
produces a wide drawing — there is no wrapping or truncation to fit a terminal.

### Mermaid

`executor.mermaid()` returns the same graph as [Mermaid](https://mermaid.js.org) text, which
GitHub draws as a picture. It has neither of those limits, so use it for a large graph, or to
put one in a README or a pull request:

```python
print(graph.build().mermaid())
```

```text
flowchart TD
    n0(["load_rubric"])
    n1(["draft"])
    n2["critique"]
    n3(["publish"])
    n0 --> n2
    n1 --> n2
    n2 -->|"conditional"| n3
    n2 -.->|"needs_work"| n1
```

Paste it into a fenced block marked `mermaid`. Rounded nodes are `start` or `end` nodes, a
labelled arrow is a conditional edge, and a dotted arrow is a loop.

## Watching a run

`executor.run()` is silent until it returns. `astream_events()` runs the graph the same way and
reports each node as it starts and ends:

```python
from deepharness.graph import GraphFinished, NodeFinished, NodeStarted

async for event in executor.astream_events():
    match event:
        case NodeStarted(name):
            print(f"▶ {name}")
        case NodeFinished(name, duration):
            print(f"✓ {name} ({duration:.1f}s)")
        case GraphFinished(state):
            result = state
```

Every node in a wave starts before any finishes, and each `NodeFinished` arrives when that
node ends, so a slow branch is visible as the one still running. If a node raises, the others
in its wave are cancelled and the stream raises what `run()` would. To observe a plain
`run()` instead, pass a callable to `graph.build(on_event=...)`; it receives the same events.
See [observability](observability.md) for turning these into traces.

## Validation

`graph.build()` fails fast on structural mistakes, before anything runs:

- no node marked `start=True`
- a node that is unreachable (no `start` flag, no incoming edges)
- a cycle whose back-edge is not marked `loop=True`

## Human in the loop

A pause for human input is just a node. Because sync nodes run in a worker thread, a blocking
prompt is fine. Here `State` has `draft: str` and `approved: bool` fields:

```python
@graph.add(name="review")
def review(state: State) -> State:
    print(f"\nDraft:\n  {state.draft}\n")
    state.approved = input("Approve? [y/n]: ").strip().lower() == "y"
    return state


graph.connect(write, review)
graph.connect(review, publish, condition=lambda s: s.approved)
graph.connect(review, revise, condition=lambda s: not s.approved)
```

This covers "block until a human responds while the process runs." To stop the run itself
and pick it up later, even days later in another process, use
[`interrupt()`](#pausing-for-an-answer) with a checkpointer.

## Checkpoints and resuming

Build the graph with a checkpointer and give each run an id. The run is saved after every
wave, so it can carry on after a crash instead of starting over:

```python
from deepharness.graph import SqliteCheckpointer

executor = graph.build(checkpointer=SqliteCheckpointer("runs.db"))

final = await executor.run(State(topic="..."), run_id="post-42")  # a new run
final = await executor.run(
    run_id="post-42"
)  # after a crash: carry on from the last wave
```

A run given a state starts afresh under that id; one given only a `run_id` carries on from
where it was saved. What's saved is your state plus the run's place in the graph: which nodes
have run, which branches a condition ruled out, and what runs next. So a resumed run doesn't
repeat work, re-check old conditions, or reset a loop's count toward `max_steps`. A crash loses
at most the wave that was running, and that wave runs again, so a node with side effects, such
as sending an email, should be safe to run twice.

### Pausing for an answer

`interrupt(value)` stops the run until someone answers `value`. Resume with the answer, and the
node runs again from the top, this time getting the answer back from `interrupt()`:

```python
from deepharness.graph import GraphInterrupted, interrupt


@graph.add()
def review(state: State) -> State:
    state.approved = interrupt("Approve the draft?")
    return state


try:
    final = await executor.run(State(topic="..."), run_id="post-42")
except GraphInterrupted as stop:
    print(stop.node_name, "asks:", stop.value)  # review asks: Approve the draft?

# later, in any process with the same checkpointer
final = await executor.run(run_id="post-42", resume=True)
```

Because the node starts over, code before `interrupt()` runs again on resume: keep it free of
side effects. A node may call `interrupt()` more than once; each call stops the run in turn,
and each resume answers the next one. Other nodes in the interrupted wave run again too, since
their results were never merged.

### `SqliteCheckpointer`

`SqliteCheckpointer(path)` keeps the latest checkpoint of each run in one SQLite file, using
only the standard library. It pickles the state, so any state works, including one that holds
an `AgentState`, but unpickling runs code: only open a database your application wrote. The
state's class must be importable at module level so a later process can load it.

For other storage, subclass `Checkpointer` and implement its two methods:

```python
from deepharness.graph import Checkpoint, Checkpointer


class RedisCheckpointer(Checkpointer):
    def __init__(self, client):
        self._client = client

    def save(self, run_id: str, checkpoint: Checkpoint) -> None:
        self._client.set(f"run:{run_id}", pickle.dumps(checkpoint))

    def load(self, run_id: str) -> Checkpoint | None:
        data = self._client.get(f"run:{run_id}")
        return None if data is None else pickle.loads(data)
```

## Errors

A node that raises is wrapped in `ExecutionError`, carrying the node name and the original
exception:

```python
from deepharness.graph import ExecutionError

try:
    await executor.run()
except ExecutionError as exc:
    print(exc.node_name, exc.original)
```

## Agents as nodes

The graph engine is agent-agnostic: `Agent.arun()` takes a prompt and returns an `AgentState`,
the graph carries your dataclass, so a node is the adapter between them. One agent per node is
the natural way to build a multi-agent system:

```python
from dataclasses import dataclass

from deepharness import Agent, Graph, OpenAI


@dataclass
class State:
    topic: str = ""
    research: str = ""
    draft: str = ""


graph = Graph(State)
llm = OpenAI("gpt-4o-mini")
researcher = Agent(llm, name="researcher", system="You research topics.")
writer = Agent(llm, name="writer", system="You write short reports.")


@graph.add(start=True)
async def research(state: State) -> State:
    out = await researcher.arun(state.topic)
    state.research = out.output
    return state


@graph.add(end=True)
async def write(state: State) -> State:
    out = await writer.arun(state.research)
    state.draft = out.output
    return state


graph.connect(research, write)
```

Each agent keeps its own prompt, tools, and model; the graph handles sequencing, branching,
and fan-out between them.

## Running nodes in a sandbox

The graph knows nothing about sandboxes: define one beside your tools, run the graph inside its
`with` block, and every node that uses it — through an agent's command tool or by calling
`box.run()` itself — shares it. Whatever one
node installs, the next can use, and all of it is discarded when the block ends.

```python
from deepharness.tools import Permissions

# the example tools (guide/example-tools.md), with the sandboxed run_command
# and box = Bubblewrap(workspace)
from tools import box, edit_file, read_file, run_command


@dataclass
class State:
    task: str = ""
    test_output: str = ""
    passed: bool = False


# Contained, so the loop may run commands without pausing for approval.
coder = Agent(
    llm,
    tools=[read_file, edit_file, run_command],
    permissions=Permissions(allow=[run_command, edit_file]),
)
graph = Graph(State)


@graph.add(start=True)
def install(state: State) -> State:
    box.run("pip install -r requirements.txt", timeout=300)
    return state


@graph.add()
async def fix(state: State) -> State:
    await coder.arun(f"{state.task}\n\nLast test run:\n{state.test_output}")
    return state


@graph.add(end=True)
def test(state: State) -> State:
    result = box.run("pytest -q", timeout=120)
    state.test_output = result.stdout + result.stderr
    state.passed = result.returncode == 0
    return state


graph.connect(install, fix)
graph.connect(fix, test)
graph.connect(test, fix, loop=True, condition=lambda s: not s.passed)

async with box:
    result = await graph.build().run(State(task="Fix the failing tests"), max_steps=10)
```

`install` and `test` call the sandbox directly — deterministic, no model call — and are as
contained as the agent's commands. Sync nodes run in a thread, so a blocking `box.run()` does
not stall parallel branches. Nodes that should be trusted differently can hold different
sandboxes, such as a `Bubblewrap(root, writable=False)` for a reviewer; parallel branches that
share one sandbox also share its workspace.
