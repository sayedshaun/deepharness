# Coming from LangGraph

The ideas carry over: a typed state, nodes that are functions, edges, conditions, loops and
checkpoints. This page shows each pattern in both libraries. Every example is a complete
program, and switching a tab shows the same program in the other library.

## At a glance

| LangGraph | deepharness |
| --- | --- |
| `StateGraph(State)` with a `TypedDict` | `Graph(State)` with a `@dataclass` |
| `add_node("name", fn)` | `@graph.add()` above the function |
| `add_edge(START, "a")` | `@graph.add(start=True)` |
| `add_edge("a", END)` | Nothing needed; `@graph.add(end=True)` labels it in diagrams |
| `add_edge("a", "b")` | `graph.connect(a, b)` |
| `add_conditional_edges("a", router)` | `graph.connect(a, b, condition=...)`, once per target |
| An edge back to an earlier node | `graph.connect(b, a, loop=True, condition=...)` |
| `Annotated[list, operator.add]` | `field(metadata={"reducer": concat})` |
| `Send("worker", item)` | `asyncio.gather` inside one node |
| `compile()` | `build()` |
| `app.invoke(state)` | `asyncio.run(executor.run(state))` |
| `recursion_limit` | `run(max_steps=...)` |
| `compile(checkpointer=...)` and `thread_id` | `build(checkpointer=...)` and `run_id` |
| `interrupt()` and `Command(resume=...)` | `interrupt()` and `run(run_id=..., resume=...)` |
| `ToolNode` with `tools_condition` | `Agent(llm, tools=[...])` |
| `llm.with_structured_output(Model)` | `Agent(llm, output=Model)` |

## Three differences to know first

- **A node returns the whole state.** LangGraph nodes return a dict of changes. Here a node
  changes the state it was given and returns it.
- **State is an object.** Write `state.topic`, not `state["topic"]`.
- **The model loop is already written.** A model that calls tools until it is done is one
  `Agent`, not a graph. Use a `Graph` for the steps around it.

## Nodes and edges

=== "LangGraph"

    ```python
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph


    class State(TypedDict):
        topic: str
        draft: str
        final: str


    def write(state: State) -> dict:
        return {"draft": f"A post about {state['topic']}"}


    def polish(state: State) -> dict:
        return {"final": state["draft"] + "!"}


    graph = StateGraph(State)
    graph.add_node("write", write)
    graph.add_node("polish", polish)
    graph.add_edge(START, "write")
    graph.add_edge("write", "polish")
    graph.add_edge("polish", END)

    app = graph.compile()
    result = app.invoke({"topic": "rivers"})
    print(result["final"])  # A post about rivers!
    ```

=== "deepharness"

    ```python
    import asyncio
    from dataclasses import dataclass

    from deepharness import Graph


    @dataclass
    class State:
        topic: str
        draft: str = ""
        final: str = ""


    graph = Graph(State)


    @graph.add(start=True)
    def write(state: State) -> State:
        state.draft = f"A post about {state.topic}"
        return state


    @graph.add(end=True)
    def polish(state: State) -> State:
        state.final = state.draft + "!"
        return state


    graph.connect(write, polish)

    executor = graph.build()
    result = asyncio.run(executor.run(State(topic="rivers")))
    print(result.final)  # A post about rivers!
    ```

Give fields a default so a run only needs the values it starts with. Nodes can be `def` or
`async def`.

## If / else

A LangGraph router returns the name of the next node. Here each edge has its own condition, and
the edge is followed when it returns true:

=== "LangGraph"

    ```python
    from typing import Literal, TypedDict

    from langgraph.graph import END, START, StateGraph


    class State(TypedDict):
        score: int
        result: str


    def review(state: State) -> dict:
        return {"score": 9}


    def publish(state: State) -> dict:
        return {"result": "published"}


    def reject(state: State) -> dict:
        return {"result": "rejected"}


    def route(state: State) -> Literal["publish", "reject"]:
        return "publish" if state["score"] >= 8 else "reject"


    graph = StateGraph(State)
    graph.add_node("review", review)
    graph.add_node("publish", publish)
    graph.add_node("reject", reject)
    graph.add_edge(START, "review")
    graph.add_conditional_edges("review", route)
    graph.add_edge("publish", END)
    graph.add_edge("reject", END)

    result = graph.compile().invoke({"score": 0})
    print(result["result"])  # published
    ```

=== "deepharness"

    ```python
    import asyncio
    from dataclasses import dataclass

    from deepharness import Graph


    @dataclass
    class State:
        score: int = 0
        result: str = ""


    graph = Graph(State)


    @graph.add(start=True)
    def review(state: State) -> State:
        state.score = 9
        return state


    @graph.add(end=True)
    def publish(state: State) -> State:
        state.result = "published"
        return state


    @graph.add(end=True)
    def reject(state: State) -> State:
        state.result = "rejected"
        return state


    graph.connect(review, publish, condition=lambda s: s.score >= 8)
    graph.connect(review, reject, condition=lambda s: s.score < 8)

    result = asyncio.run(graph.build().run())
    print(result.result)  # published
    ```

There is no `else`: write the opposite condition. If several conditions are true, all of those
nodes run in parallel. If none is, that path ends.

## Retry until it is good enough

Mark the edge that goes back with `loop=True`. Without it, `build()` reports a cycle:

=== "LangGraph"

    ```python
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph


    class State(TypedDict):
        attempts: int
        score: int


    def write(state: State) -> dict:
        return {"attempts": state["attempts"] + 1}


    def review(state: State) -> dict:
        return {"score": state["attempts"] * 4}


    def route(state: State) -> str:
        if state["score"] >= 8 or state["attempts"] >= 3:
            return END
        return "write"


    graph = StateGraph(State)
    graph.add_node("write", write)
    graph.add_node("review", review)
    graph.add_edge(START, "write")
    graph.add_edge("write", "review")
    graph.add_conditional_edges("review", route, ["write", END])

    result = graph.compile().invoke({"attempts": 0, "score": 0})
    print(result["attempts"], result["score"])  # 2 8
    ```

=== "deepharness"

    ```python
    import asyncio
    from dataclasses import dataclass

    from deepharness import Graph


    @dataclass
    class State:
        attempts: int = 0
        score: int = 0


    graph = Graph(State)


    @graph.add(start=True)
    def write(state: State) -> State:
        state.attempts += 1
        return state


    @graph.add(end=True)
    def review(state: State) -> State:
        state.score = state.attempts * 4
        return state


    def should_retry(state: State) -> bool:
        return state.score < 8 and state.attempts < 3


    graph.connect(write, review)
    graph.connect(review, write, loop=True, condition=should_retry)

    result = asyncio.run(graph.build().run())
    print(result.attempts, result.score)  # 2 8
    ```

The retry runs the node you return to and everything after it again.

## Parallel nodes and reducers

In LangGraph a node returns only the new items and the reducer adds them. Here the node appends
to the list it was given, and `concat` combines the branches:

=== "LangGraph"

    ```python
    import operator
    from typing import Annotated, TypedDict

    from langgraph.graph import END, START, StateGraph


    class State(TypedDict):
        findings: Annotated[list[str], operator.add]


    def check_sales(state: State) -> dict:
        return {"findings": ["sales up 12%"]}


    def check_churn(state: State) -> dict:
        return {"findings": ["churn down to 4%"]}


    def report(state: State) -> dict:
        print(sorted(state["findings"]))  # ['churn down to 4%', 'sales up 12%']
        return {}


    graph = StateGraph(State)
    graph.add_node("check_sales", check_sales)
    graph.add_node("check_churn", check_churn)
    graph.add_node("report", report)
    graph.add_edge(START, "check_sales")
    graph.add_edge(START, "check_churn")
    graph.add_edge("check_sales", "report")
    graph.add_edge("check_churn", "report")
    graph.add_edge("report", END)

    graph.compile().invoke({"findings": []})
    ```

=== "deepharness"

    ```python
    import asyncio
    from dataclasses import dataclass, field

    from deepharness import Graph
    from deepharness.graph import concat


    @dataclass
    class State:
        findings: list[str] = field(default_factory=list, metadata={"reducer": concat})


    graph = Graph(State)


    @graph.add(start=True)
    def check_sales(state: State) -> State:
        state.findings.append("sales up 12%")
        return state


    @graph.add(start=True)
    def check_churn(state: State) -> State:
        state.findings.append("churn down to 4%")
        return state


    @graph.add(end=True)
    def report(state: State) -> State:
        print(sorted(state.findings))  # ['churn down to 4%', 'sales up 12%']
        return state


    graph.connect(check_sales, report)
    graph.connect(check_churn, report)

    asyncio.run(graph.build().run())
    ```

A reducer is only needed when parallel nodes write the **same** field. It is called once with
every branch's value, `reducer(before, [value, value])`, not once per update.

## One worker per item

LangGraph starts a worker for each item with `Send`. Here one node runs the workers with
`asyncio.gather`:

=== "LangGraph"

    ```python
    import operator
    from typing import Annotated, TypedDict

    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Send


    class State(TypedDict):
        sections: list[str]
        completed: Annotated[list[str], operator.add]


    class WorkerState(TypedDict):
        section: str


    def plan(state: State) -> dict:
        return {"sections": ["Intro", "Methods", "Results"]}


    def assign(state: State) -> list[Send]:
        return [Send("write_section", {"section": s}) for s in state["sections"]]


    def write_section(state: WorkerState) -> dict:
        return {"completed": [f"## {state['section']}"]}


    graph = StateGraph(State)
    graph.add_node("plan", plan)
    graph.add_node("write_section", write_section)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", assign, ["write_section"])
    graph.add_edge("write_section", END)

    result = graph.compile().invoke({"completed": []})
    print(result["completed"])  # ['## Intro', '## Methods', '## Results']
    ```

=== "deepharness"

    ```python
    import asyncio
    from dataclasses import dataclass, field

    from deepharness import Graph


    @dataclass
    class State:
        sections: list[str] = field(default_factory=list)
        completed: list[str] = field(default_factory=list)


    graph = Graph(State)


    @graph.add(start=True)
    def plan(state: State) -> State:
        state.sections = ["Intro", "Methods", "Results"]
        return state


    async def write_section(section: str) -> str:
        return f"## {section}"


    @graph.add(end=True)
    async def write_sections(state: State) -> State:
        state.completed = await asyncio.gather(*map(write_section, state.sections))
        return state


    graph.connect(plan, write_sections)

    result = asyncio.run(graph.build().run())
    print(result.completed)  # ['## Intro', '## Methods', '## Results']
    ```

The workers count as one node, so a checkpoint is saved once all of them finish, not after each.

## An agent with tools

The model node, the tool node and the loop between them become one `Agent`:

=== "LangGraph"

    ```python
    from langchain_openai import ChatOpenAI
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition


    def get_weather(city: str) -> str:
        """Look up the current weather for a city."""
        return f"It is 22°C and sunny in {city}."


    tools = [get_weather]
    llm = ChatOpenAI(model="gpt-4o-mini").bind_tools(tools)


    def call_model(state: MessagesState) -> dict:
        return {"messages": [llm.invoke(state["messages"])]}


    graph = StateGraph(MessagesState)
    graph.add_node("call_model", call_model)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "call_model")
    graph.add_conditional_edges("call_model", tools_condition)
    graph.add_edge("tools", "call_model")

    app = graph.compile()
    result = app.invoke({"messages": [("user", "Weather in Oslo?")]})
    print(result["messages"][-1].content)
    print(result["messages"][-1].usage_metadata)  # tokens of the last call only
    ```

=== "deepharness"

    ```python
    from deepharness import Agent, OpenAI, tool


    @tool
    def get_weather(city: str) -> str:
        """Look up the current weather for a city."""
        return f"It is 22°C and sunny in {city}."


    agent = Agent(OpenAI("gpt-4o-mini"), tools=[get_weather])

    result = agent.run("Weather in Oslo?")
    print(result.output)
    print(result.usage)  # tokens of every call this agent has made
    ```

To use an agent in a graph, call `await agent.arun(...)` inside an `async def` node and copy
what you need into the state.

## Structured output

=== "LangGraph"

    ```python
    from typing import Literal

    from langchain_openai import ChatOpenAI
    from pydantic import BaseModel


    class Route(BaseModel):
        step: Literal["story", "joke", "poem"]


    router = ChatOpenAI(model="gpt-4o-mini").with_structured_output(Route)

    route = router.invoke("Write me a joke about cats")
    print(route.step)  # joke
    ```

=== "deepharness"

    ```python
    from dataclasses import dataclass
    from typing import Literal

    from deepharness import Agent, OpenAI


    @dataclass
    class Route:
        step: Literal["story", "joke", "poem"]


    router = Agent(
        OpenAI("gpt-4o-mini"), system="Choose what the user wants.", output=Route
    )

    result = router.run("Write me a joke about cats")
    print(result.output.step)  # joke
    ```

## Continuing a conversation

LangGraph keeps the messages for each `thread_id` in the checkpointer. An `Agent` keeps nothing
between runs: pass the earlier messages back in, and store them wherever you like:

=== "LangGraph"

    ```python
    from langchain_openai import ChatOpenAI
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import START, MessagesState, StateGraph

    llm = ChatOpenAI(model="gpt-4o-mini")


    def chat(state: MessagesState) -> dict:
        return {"messages": [llm.invoke(state["messages"])]}


    graph = StateGraph(MessagesState)
    graph.add_node("chat", chat)
    graph.add_edge(START, "chat")
    app = graph.compile(checkpointer=InMemorySaver())

    config = {"configurable": {"thread_id": "sam"}}
    app.invoke({"messages": [("user", "My name is Sam.")]}, config)
    result = app.invoke({"messages": [("user", "What is my name?")]}, config)
    print(result["messages"][-1].content)
    ```

=== "deepharness"

    ```python
    from deepharness import Agent, Message, OpenAI

    agent = Agent(OpenAI("gpt-4o-mini"))

    first = agent.run("My name is Sam.")
    result = agent.run([*first.messages, Message.human("What is my name?")])
    print(result.output)
    ```

## Pausing for a human

`interrupt()` works the same way inside a node. The difference is outside it: the run raises
`GraphInterrupted`, and you answer with `resume=`:

=== "LangGraph"

    ```python
    from typing import TypedDict

    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt


    class State(TypedDict):
        draft: str
        approved: bool


    def review(state: State) -> dict:
        return {"approved": interrupt(f"Publish '{state['draft']}'?")}


    graph = StateGraph(State)
    graph.add_node("review", review)
    graph.add_edge(START, "review")
    graph.add_edge("review", END)
    app = graph.compile(checkpointer=InMemorySaver())

    config = {"configurable": {"thread_id": "post-42"}}
    paused = app.invoke({"draft": "Hello"}, config)
    print(paused["__interrupt__"][0].value)  # Publish 'Hello'?

    result = app.invoke(Command(resume=True), config)
    print(result["approved"])  # True
    ```

=== "deepharness"

    ```python
    import asyncio
    from dataclasses import dataclass

    from deepharness import Graph
    from deepharness.graph import GraphInterrupted, SqliteCheckpointer, interrupt


    @dataclass
    class State:
        draft: str = ""
        approved: bool = False


    graph = Graph(State)


    @graph.add(start=True, end=True)
    def review(state: State) -> State:
        state.approved = interrupt(f"Publish '{state.draft}'?")
        return state


    executor = graph.build(checkpointer=SqliteCheckpointer("runs.db"))

    try:
        asyncio.run(executor.run(State(draft="Hello"), run_id="post-42"))
    except GraphInterrupted as paused:
        print(paused.value)  # Publish 'Hello'?

    result = asyncio.run(executor.run(run_id="post-42", resume=True))
    print(result.approved)  # True
    ```

In both, the node starts again from the top when the run resumes. To approve a single tool call
rather than a step, mark the tool [`requires_approval=True`](agents.md#human-in-the-loop).

## Watching the run

=== "LangGraph"

    ```python
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph


    class State(TypedDict):
        total: int


    def set_total(state: State) -> dict:
        return {"total": 21}


    def double(state: State) -> dict:
        return {"total": state["total"] * 2}


    graph = StateGraph(State)
    graph.add_node("set_total", set_total)
    graph.add_node("double", double)
    graph.add_edge(START, "set_total")
    graph.add_edge("set_total", "double")
    graph.add_edge("double", END)

    for update in graph.compile().stream({"total": 0}, stream_mode="updates"):
        print(update)  # {'set_total': {'total': 21}}, then {'double': {'total': 42}}
    ```

=== "deepharness"

    ```python
    import asyncio
    from dataclasses import dataclass

    from deepharness import Graph
    from deepharness.graph import GraphFinished, NodeFinished


    @dataclass
    class State:
        total: int = 0


    graph = Graph(State)


    @graph.add(start=True)
    def set_total(state: State) -> State:
        state.total = 21
        return state


    @graph.add(end=True)
    def double(state: State) -> State:
        state.total *= 2
        return state


    graph.connect(set_total, double)


    async def main() -> None:
        async for event in graph.build().astream_events():
            if isinstance(event, NodeFinished):
                print(event.name, "finished")  # set_total, then double
            elif isinstance(event, GraphFinished):
                print(event.state)  # State(total=42)


    asyncio.run(main())
    ```

Graph events say which node ran and for how long, not what it changed. For text as the model
writes it, use [`agent.stream()`](agents.md#streaming).

## What works differently

- **Graphs run async only.** There is no sync `invoke()`; wrap the call in `asyncio.run(...)`.
- **Only the latest checkpoint of a run is kept.** There is no history to go back to or branch
  from.
- **A new state starts the run over.** Calling `run(state, run_id=...)` again does not add to
  the earlier run, as invoking a LangGraph thread does. Pass only `run_id` to carry on.
- **There is no subgraph node.** Build the inner graph and call `await inner.run(...)` inside an
  `async def` node. It is one step to the outer graph, so its checkpoints are its own.
- **Model clients are deepharness's own.** LangChain chat models and tools do not plug in
  directly. Plain functions do: pass them in `tools=`. See [providers](providers.md) for the
  models available.
