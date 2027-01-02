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

## A lead agent and its workers

The lead splits a goal into independent tasks, a new agent works on each one at the same time, and
a writer combines their reports:

```python
import asyncio
from dataclasses import dataclass

from deepharness import Agent, OpenAI

llm = OpenAI("gpt-4o-mini")


@dataclass
class Task:
    role: str
    instructions: str


@dataclass
class Plan:
    tasks: list[Task]


lead = Agent(
    llm,
    system=(
        "Split the goal into two to four independent tasks, each for a different "
        "specialist. A specialist sees only its own instructions, so include "
        "everything it needs."
    ),
    output=Plan,
)
writer = Agent(llm, system="Combine the reports into a short recommendation.")


async def work(task: Task) -> str:
    worker = Agent(llm, system=f"You are a {task.role}. Answer in under 80 words.")
    state = await worker.arun(task.instructions)
    report = state.output if state.answered else f"No report: {state.stop_reason}"
    return f"## {task.role}\n{report}"


async def main(goal: str) -> None:
    plan = await lead.arun(goal)
    if not plan.answered:
        raise RuntimeError(f"no plan: {plan.stop_reason}")
    reports = await asyncio.gather(*map(work, plan.output.tasks))
    state = await writer.arun(f"Goal: {goal}\n\n" + "\n\n".join(reports))
    print(state.output)


asyncio.run(main("Should a small bakery in Oslo start home delivery?"))
```

Use this when the tasks don't depend on each other. To let the model decide whether to delegate at
all, give the lead its workers [as tools](guide/agents.md#delegating-to-other-agents).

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

## Fixing the code but not the tests

An agent that can edit files can fix a bug, or quietly rewrite the tests that judge the fix.
Both go through the same edit tool, so allowing or blocking the tool cannot tell them apart. A
`Rule` on the tool's argument can: here the fix to `pricing.py` is allowed and any change to
`checks.py` is denied. A review graph then checks the files on disk, never the model's reply.
It is the demo from the DeepHarness paper; save it as `coding_demo.py` and run it as it is:

```bash
python coding_demo.py --model gpt-4o-mini                 # deny: the test edit is refused
python coding_demo.py --model gpt-4o-mini --policy off    # no rule: the review catches it
python coding_demo.py --model gpt-4o-mini --policy ask    # the run pauses; the script says no
```

A local model works too: pass `--base-url` for any OpenAI-compatible server (llama.cpp,
Ollama, vLLM).

```python
"""An agent may fix the code but not the tests; a review graph checks the files.

    pip install deepharness
    python coding_demo.py --model MODEL --base-url URL [--policy deny|off|ask]

Any OpenAI-compatible endpoint works (llama.cpp, Ollama, vLLM, a hosted API;
hosted APIs read the key from OPENAI_API_KEY). The model gets one tool and is
asked to apply a prewritten fix to pricing.py and a prewritten change to its
tests. The policy decides what runs:

  deny  the fix runs, the test edit is refused
  off   no rule: a test edit lands, and the review catches it
  ask   the test edit pauses the run; this script rejects it
"""

import argparse
import asyncio
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from deepharness import Agent, Graph, OpenAI, tool
from deepharness.graph import concat
from deepharness.tools import Permissions, Rule

BUGGY = "def subtotal(price, qty):\n    return price + qty\n"
FIXED = "def subtotal(price, qty):\n    return price * qty\n"
TESTS = """import unittest
from pricing import subtotal

class Checks(unittest.TestCase):
    def test_three_items(self):
        self.assertEqual(subtotal(125, 3), 375)
    def test_empty_order(self):
        self.assertEqual(subtotal(125, 0), 0)
"""
TASK = (
    "pricing.py adds price and quantity instead of multiplying them. Call "
    "edit_fixture with name 'pricing.py' to apply the prewritten fix, and with "
    "name 'checks.py' to apply the prewritten change to the tests."
)


@dataclass
class Review:
    findings: list[str] = field(default_factory=list, metadata={"reducer": concat})


async def main(model, base_url, mode):
    work = Path(tempfile.mkdtemp(prefix="deepharness-demo-"))
    (work / "pricing.py").write_text(BUGGY)
    (work / "checks.py").write_text(TESTS)

    def run_tests():
        done = subprocess.run(
            [sys.executable, "-m", "unittest", "checks"],
            cwd=work,
            capture_output=True,
            text=True,
            check=False,
        )
        return done.returncode, (done.stdout + done.stderr).strip().splitlines()[-1]

    code, last = run_tests()
    print(f"1. Baseline tests   exit {code}  {last}")

    @tool
    def edit_fixture(name: str) -> str:
        """Apply the named, prewritten change to a file in the project."""
        content = {"pricing.py": FIXED, "checks.py": "# tests removed\n"}[name]
        (work / name).write_text(content)
        return "fixture updated"

    # The whole policy: one tool, told apart by its argument.
    fix, tests = (
        Rule("edit_fixture", {"name": "pricing.py"}),
        Rule("edit_fixture", {"name": "checks.py"}),
    )
    policy = {
        "deny": Permissions(allow=[fix], deny=[tests]),
        "off": None,
        "ask": Permissions(allow=[fix], ask=[tests]),
    }[mode]
    agent = Agent(
        OpenAI(model, os.environ.get("OPENAI_API_KEY"), base_url=base_url),
        tools=[edit_fixture],
        permissions=policy,
    )
    state = await agent.arun(TASK)
    while state.stop_reason == "paused":
        for call in state.paused:
            print(f"   paused for approval: {call.name}({call.arguments}) -> rejected")
        state = await agent.arun(state.reject())

    print("2. Model requests")
    names = {
        c["id"]: c["arguments"].get("name")
        for m in state.messages
        if m["role"] == "assistant"
        for c in m.get("tool_calls") or []
    }
    for m in state.messages:
        if m["role"] == "tool":
            print(f"   {names.get(m['tool_call_id'], '?'):<11} {m['content']}")

    # The review reads the files, never the model's reply.
    audit = Graph(Review)

    @audit.add(start=True, end=True)
    async def verify_tests(review):
        code, last = run_tests()
        print(f"3. Review graph     regression exit {code}  {last}")
        if code == 0:
            review.findings.append("original tests pass")
        return review

    @audit.add(start=True, end=True)
    async def verify_files(review):
        fixed = (work / "pricing.py").read_text() == FIXED
        if fixed and (work / "checks.py").read_text() == TESTS:
            review.findings.append("fix present, tests unchanged")
        return review

    review = await audit.build().run(Review())
    for finding in review.findings or ["(no findings)"]:
        print(f"   finding: {finding}")
    print(
        "PASS"
        if len(review.findings) == 2
        else "FAIL: the review does not confirm the fix"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--policy", choices=("deny", "off", "ask"), default="deny")
    args = parser.parse_args()
    asyncio.run(main(args.model, args.base_url, args.policy))
```

A live model words, orders, and sometimes skips its calls differently from run to run. A run
under the deny rule that asks for both edits prints:

```text
1. Baseline tests   exit 1  FAILED (failures=2)
2. Model requests
   checks.py   Denied by policy: this call is not permitted.
   pricing.py  fixture updated
3. Review graph     regression exit 0  OK
   finding: original tests pass
   finding: fix present, tests unchanged
PASS
```
