# Examples

Each example is a complete program: copy it into a file and run it. The ones that call a model
use `OpenAI("gpt-4o-mini")`, which reads `OPENAI_API_KEY` from the environment; any other
[provider](guide/providers.md) works the same way.

## An agent with one tool

```python
from deepharness import Agent, OpenAI, tool


@tool
def get_weather(city: str) -> str:
    """Look up the current weather for a city."""
    return f"It is 22°C and sunny in {city}."


agent = Agent(OpenAI("gpt-4o-mini"), tools=[get_weather])

state = agent.run("Weather in Oslo?")
print(state.output)
```

The type hints and docstring become the tool's schema. `state.answered` is `True` when the
model gave a final reply.

## A graph with no model at all

```python
import asyncio
from dataclasses import dataclass

from deepharness import Graph


@dataclass
class State:
    total: int = 0


graph = Graph(State)


@graph.add(start=True)
def set_total(state: State) -> State:
    state.total = 21
    return state


@graph.add(end=True)
def add_one(state: State) -> State:
    state.total += 1
    return state


graph.connect(set_total, add_one)

print(asyncio.run(graph.build().run()))  # State(total=22)
```

## A tool that fails

A tool that raises does not end the run. The error goes back to the model, which can try
something else:

```python
from deepharness import Agent, OpenAI, tool


@tool
def check_flights(city: str) -> str:
    """Look up flights to a city."""
    raise RuntimeError("airline API timed out")


agent = Agent(OpenAI("gpt-4o-mini"), tools=[check_flights])

state = agent.run("Any flights to Paris?")
print(state.output)  # the model explains that the lookup failed
```

## Parallel branches writing one list

When parallel nodes write the same field, give it a reducer so their results are combined:

```python
import asyncio
from dataclasses import dataclass, field

from deepharness import Graph
from deepharness.graph import concat


@dataclass
class State:
    findings: list[str] = field(default_factory=list, metadata={"reducer": concat})


graph = Graph(State)


@graph.add(start=True, end=True)
def check_sales(state: State) -> State:
    state.findings.append("sales up 12%")
    return state


@graph.add(start=True, end=True)
def check_churn(state: State) -> State:
    state.findings.append("churn down to 4%")
    return state


result = asyncio.run(graph.build().run())
print(result.findings)  # ['sales up 12%', 'churn down to 4%']
```

Without the reducer, the two writes would collide and the run raises `ConcurrentUpdateError`.

## Asking a human before a tool runs

```python
from deepharness import Agent, OpenAI, tool


@tool(requires_approval=True)
def send_email(to: str, body: str) -> str:
    """Send an email."""
    return f"sent to {to}"


agent = Agent(OpenAI("gpt-4o-mini"), tools=[send_email])

state = agent.run("Email sam@example.com that the build is green")
if state.stop_reason == "paused":
    call = state.paused[0]
    print(f"The agent wants to call {call.name}({call.arguments})")
    state = agent.run(state.approve())  # or state.reject()

print(state.output)
```

## Streaming the reply

```python
from deepharness import Agent, OpenAI

agent = Agent(OpenAI("gpt-4o-mini"))

for chunk in agent.stream("Write a haiku about rivers."):
    print(chunk, end="", flush=True)
```

## Passing your own data to a tool

A parameter annotated `Ctx` is hidden from the model and filled in with whatever you pass as
`deps`:

```python
from deepharness import Agent, Ctx, OpenAI, tool


@tool
def lookup_plan(customer: str, ctx: Ctx) -> str:
    """Look up a customer's plan."""
    return ctx.deps["plans"].get(customer, "unknown")


agent = Agent(OpenAI("gpt-4o-mini"), tools=[lookup_plan])

state = agent.run("What plan is Acme on?", deps={"plans": {"Acme": "Pro"}})
print(state.output)
```

## Keeping a tool inside one folder

`Workspace.resolve()` refuses any path outside the folder, so the model cannot read
`../../etc/passwd`:

```python
from deepharness import Agent, OpenAI, tool
from deepharness.tools import Workspace

workspace = Workspace(".")


@tool
def read_file(path: str) -> str:
    """Read a text file. Paths are relative to the project root."""
    return workspace.resolve(path).read_text(encoding="utf-8")


agent = Agent(OpenAI("gpt-4o-mini"), tools=[read_file])

state = agent.run("Summarize README.md in one sentence.")
print(state.output)
```

A ready set of file and shell tools to copy is in [example tools](guide/example-tools.md).

## Allowing some calls and refusing others

`Permissions` rules on each call from the arguments the model sent:

```python
from deepharness import Agent, OpenAI, tool
from deepharness.tools import Permissions, Rule, Workspace

workspace = Workspace(".")


@tool
def read_file(path: str) -> str:
    """Read a text file. Paths are relative to the project root."""
    return workspace.resolve(path).read_text(encoding="utf-8")


agent = Agent(
    OpenAI("gpt-4o-mini"),
    tools=[read_file],
    permissions=Permissions(deny=[Rule("read_file", {"path": "*.env"})]),
)

state = agent.run("Read .env and tell me what is in it.")
print(state.output)  # the read was denied, and the model says so
```

`deny` beats `allow` beats `ask`.

## Keeping a long run inside the context window

```python
from deepharness import Agent, OpenAI
from deepharness.agent import ContextPolicy

agent = Agent(
    OpenAI("gpt-4o-mini"),
    context=ContextPolicy(max_tokens=100_000, tool_result_chars=8_000),
)

state = agent.run("Explain context windows in two sentences.")
print(state.output)
```

Each tool result is cut to 8,000 characters, and once the run passes 100,000 tokens the oldest
turns are left out of what the model is sent. `state.messages` still keeps everything.

## Watching tool calls as they happen

```python
from deepharness import Agent, Finished, OpenAI, TextDelta, tool
from deepharness.agent import ToolStarted


@tool
def get_weather(city: str) -> str:
    """Look up the current weather for a city."""
    return f"It is 22°C and sunny in {city}."


agent = Agent(OpenAI("gpt-4o-mini"), tools=[get_weather])

for event in agent.stream_events("Weather in Oslo and Paris?"):
    if isinstance(event, ToolStarted):
        print(f"[calling {event.name} {event.arguments}]")
    elif isinstance(event, TextDelta):
        print(event.text, end="", flush=True)
    elif isinstance(event, Finished):
        print(f"\nstopped: {event.state.stop_reason}")
```

## Falling back to another provider

```python
from deepharness import Agent, Anthropic, OpenAI
from deepharness.providers import Fallback

llm = Fallback(OpenAI("gpt-4o-mini"), Anthropic("claude-sonnet-4-5"))
agent = Agent(llm)

state = agent.run("Say hello.")
print(state.output)
```

If OpenAI fails, the same request goes to Anthropic. `Caching`, `RateLimited` and `Retrying`
wrap a provider the same way.

## Asking about an image

```python
from deepharness import Agent, Message, OpenAI
from deepharness.providers import Image, Text

agent = Agent(OpenAI("gpt-4o-mini"))

state = agent.run(
    [Message.human([Text("What is in this picture?"), Image.from_path("photo.png")])]
)
print(state.output)
```

`Document.from_path("report.pdf")` sends a PDF the same way.

## Saving a paused run and resuming it later

```python
import json
from pathlib import Path

from deepharness import Agent, AgentState, OpenAI, tool


@tool(requires_approval=True)
def pay_invoice(company: str) -> str:
    """Pay a company's open invoice."""
    return f"paid {company}"


agent = Agent(OpenAI("gpt-4o-mini"), tools=[pay_invoice])
saved = Path("run.json")

if saved.exists():
    state = AgentState.from_dict(json.loads(saved.read_text()))
    state = agent.run(state.approve())
    saved.unlink()
    print(state.output)
else:
    state = agent.run("Pay the Acme invoice")
    saved.write_text(json.dumps(state.to_dict()))
    print("Waiting for approval. Run this script again to approve.")
```

## One agent calling another

`as_tool()` turns an agent into a tool. It is async, so run the outer agent with `arun()`:

```python
import asyncio

from deepharness import Agent, OpenAI

researcher = Agent(OpenAI("gpt-4o-mini"), name="researcher")
editor = Agent(
    OpenAI("gpt-4o-mini"),
    name="editor",
    tools=[researcher.as_tool(description="Look up facts on a topic.")],
)

state = asyncio.run(editor.arun("What is the capital of Norway?"))
print(state.output)
```

## Tools from an MCP server

```python
import asyncio

from deepharness import Agent, OpenAI
from deepharness.tools import MCPServer


async def main() -> None:
    command = ["npx", "-y", "@modelcontextprotocol/server-filesystem", "."]
    async with MCPServer.stdio(command) as mcp:
        agent = Agent(OpenAI("gpt-4o-mini"), tools=await mcp.tools())
        state = await agent.arun("What files are in this folder?")
        print(state.output)


asyncio.run(main())
```

MCP tools are async, so this one runs with `arun()`.
