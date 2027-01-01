# Getting started

## Install

```bash
pip install deepharness
```

Requires Python 3.11+. The only runtime dependency is `httpx`.

## Your first agent

Write a function, mark it `@tool`, and hand it to an `Agent`:

```python
from deepharness import Agent, OpenAI, tool


@tool
def get_weather(city: str) -> str:
    """Look up the current weather for a city."""
    return f"It is 22°C and sunny in {city}."


agent = Agent(OpenAI("gpt-4o-mini"), tools=[get_weather])  # reads OPENAI_API_KEY

result = agent.run("Weather in Oslo?")
print(result.output)
```

The type hints and docstring become the tool's schema, so there is nothing else to declare. In
async code, call `await agent.arun(...)` instead. To print the reply as it arrives, loop over
`agent.stream(...)`.

## Your first graph

When you know the steps ahead of time, wire plain functions into a `Graph`. Nodes marked
`start=True` run at the same time, and a node with two incoming edges waits for both:

```python
import asyncio
from dataclasses import dataclass

from deepharness import Graph


@dataclass
class State:
    sales: str = ""
    churn: str = ""
    summary: str = ""


graph = Graph(State)


@graph.add(start=True)
def fetch_sales(state: State) -> State:
    state.sales = "Sales up 12%."
    return state


@graph.add(start=True)
def fetch_churn(state: State) -> State:
    state.churn = "Churn down to 4%."
    return state


@graph.add(end=True)
def summarize(state: State) -> State:
    state.summary = f"{state.sales} {state.churn}"
    return state


graph.connect(fetch_sales, summarize)
graph.connect(fetch_churn, summarize)

result = asyncio.run(graph.build().run())
print(result.summary)  # Sales up 12%. Churn down to 4%.
```

A node is just a function, so it can call an agent:

```python
import asyncio
from dataclasses import dataclass

from deepharness import Agent, Graph, OpenAI


@dataclass
class State:
    notes: str = "Sales up 12%. Churn down to 4%."
    summary: str = ""


writer = Agent(OpenAI("gpt-4o-mini"), system="Reply in one sentence.")
graph = Graph(State)


@graph.add(start=True, end=True)
async def summarize(state: State) -> State:
    result = await writer.arun(f"Summarize: {state.notes}")
    state.summary = result.output
    return state


result = asyncio.run(graph.build().run())
print(result.summary)
```

## Next steps

- [Examples](examples.md): a short, complete program for each feature
- [Agents](guide/agents.md): streaming, budgets, approvals, saving a run
- [Tools](guide/tools.md): writing tools, permissions, workspaces, MCP servers
- [Graphs](guide/graph.md): routing, loops, merging parallel branches
- [Providers](guide/providers.md): Anthropic, Gemini, local models, fallbacks
- [Coming from LangGraph](guide/langgraph.md): the same programs in both libraries
