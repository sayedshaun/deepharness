# Example tools

deepharness does not ship ready-made tools. A tool's name, its docstring and the text it returns
are what the model reads, so they are decisions about your agent, not the library's. What the
library ships instead are the parts that are easy to get subtly wrong:

- [`Workspace`](tools.md#workspace-confining-paths) confines the paths a tool resolves, symlinks
  included.
- [`Sandbox`](tools.md#sandboxes-bounding-what-a-command-can-reach) bounds what a command can
  reach.
- [`Permissions`](tools.md#permissions-deciding-per-call) and `requires_approval` decide which
  calls run unasked.

The tools below are built only from those. Copy them, then change the names, docstrings, limits
and output to suit your agent.

## Files

```python
from deepharness import tool
from deepharness.tools import Workspace

workspace = Workspace("./project")
MAX_CHARS = 50_000


@tool
def read_file(path: str) -> str:
    """Read a UTF-8 text file. Paths are relative to the project root."""
    text = workspace.resolve(path).read_text(encoding="utf-8", errors="replace")
    if len(text) > MAX_CHARS:
        return text[:MAX_CHARS] + f"\n... [{len(text) - MAX_CHARS} more characters]"
    return text


@tool
def list_files(pattern: str = "**/*") -> str:
    """List files under the project root that match a glob pattern."""
    files = sorted(
        workspace.relative(path)
        for path in workspace.root.glob(pattern)
        # a symlink inside the root can point out of it
        if path.is_file() and path.resolve().is_relative_to(workspace.root)
    )
    return "\n".join(files[:200]) or f"No files match {pattern!r}."


@tool(requires_approval=True)
def write_file(path: str, content: str) -> str:
    """Create a file, or replace one entirely. Prefer edit_file for changes."""
    target = workspace.resolve(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {path}."


@tool(requires_approval=True)
def edit_file(path: str, old: str, new: str) -> str:
    """Replace the one place `old` occurs in a file with `new`."""
    target = workspace.resolve(path)
    text = target.read_text(encoding="utf-8")
    count = text.count(old)
    if count != 1:
        return f"`old` occurs {count} times in {path}; it must occur exactly once."
    target.write_text(text.replace(old, new), encoding="utf-8")
    return f"Edited {path}."
```

Every path goes through `workspace.resolve()`, which raises `OutsideWorkspace` for
`../../.ssh/id_rsa` or a symlink pointing out of the root. A tool that raises reaches the model
as an error result, so it can correct itself, and the read never happens.

A few of the choices here are worth keeping however you change the rest:

- **Cap what a read returns.** Every tool result is re-sent with every later turn, so one
  unbounded read of a large file is paid for again and again.
- **Make an ambiguous edit fail.** Replacing the first of several matches edits the wrong place
  without anyone noticing.
- **Gate the writes.** `requires_approval=True` pauses the run before the call; see
  [the coding agent guide](coding-agent.md#ruling-on-it) for answering it.
- **Leave out tools the agent shouldn't have.** An agent that only needs to read gets
  `read_file` and `list_files` and nothing else, which guarantees more than any rule can.

## A shell

These go in the same module as the file tools, so `workspace` is the one defined there.

```python
import subprocess

from deepharness import tool

TIMEOUT = 60
MAX_CHARS = 20_000


def report(result: subprocess.CompletedProcess[str]) -> str:
    """A finished command as the model should read it."""
    streams = (result.stdout.rstrip(), result.stderr.rstrip())
    output = "\n".join(stream for stream in streams if stream)[-MAX_CHARS:]
    if result.returncode:
        output += f"\n[exit {result.returncode}]"
    return output or "(no output)"


@tool(requires_approval=True)
def run_command(command: str) -> str:
    """Run a shell command in the project and return its output."""
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=workspace.root,
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return f"Timed out after {TIMEOUT}s: {command}"
    return report(result)
```

This runs commands as your own process, with your environment and full reach: the workspace is
only where a command starts. Keep the approval gate on.

Keep the tail of long output, not the head, because errors are printed last. Report the exit
code and the case of no output explicitly, or the model can't tell success from silence.

### In a sandbox

To contain commands, call a sandbox instead of `subprocess`. Use this in place of the unconfined
`run_command` above:

```python
from deepharness.sandbox import Bubblewrap

box = Bubblewrap(workspace)


@tool
def run_command(command: str) -> str:
    """Run a shell command in the project and return its output."""
    try:
        return report(box.run(command, TIMEOUT))
    except subprocess.TimeoutExpired:
        return f"Timed out after {TIMEOUT}s: {command}"
```

Creating `box` starts nothing; it's only the sandbox's configuration. The sandbox exists while
a `with` block is open, so the agent is defined once, like any other, and each run goes inside
a block:

```python
from deepharness import Agent

agent = Agent(llm, tools=[read_file, list_files, run_command])

async with box:
    state = await agent.arun("Why does the test suite fail?")
```

Each block starts clean, and leaving it discards whatever commands left outside the workspace.
A call made outside any block raises `ConfigurationError`, which reaches the model as an error
result, so a command never quietly runs unsandboxed.

This version drops `requires_approval`: inside `Bubblewrap` a command can write only to the
workspace, so the gate is no longer guarding against much.

### Switching between the two

If the same agent should run sandboxed in one place and unconfined in another, say sandboxed in
CI and unconfined on your own machine during development, write the unconfined case as a `Sandbox` too. Then only
the line that creates `box` changes:

```python
import os

from deepharness.sandbox import Bubblewrap, Sandbox


class Unconfined(Sandbox):
    """Runs commands as this process: no isolation, and nothing to start or stop."""

    def run(self, command: str, timeout: int) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command,
            shell=True,
            cwd=self.workspace.root,
            capture_output=True,
            text=True,
            timeout=timeout,
        )


box = Bubblewrap(workspace) if os.environ.get("CI") else Unconfined(workspace)
```

## Web search

```python
import os

import httpx

from deepharness import tool


@tool
async def web_search(query: str) -> str:
    """Search the web. Returns titles, URLs and excerpts from the top results."""
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            "https://api.tavily.com/search",
            json={"query": query, "max_results": 5},
            headers={"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"},
        )
    response.raise_for_status()
    results = response.json().get("results", [])
    if not results:
        return f"No results for {query!r}."
    return "\n\n".join(f"{r['title']}\n{r['url']}\n{r['content']}" for r in results)
```

The same shape works for any search API: call it, then return text the model can cite, with
URLs included. The tool is async, so drive the agent with `arun()`. An agent that runs many
searches should share one `httpx.AsyncClient` rather than open one per call.

## Long-term memory

A [checkpointer](graph.md#checkpoints-and-resuming) brings back one run where it stopped.
Memory is different: facts that outlive the conversation they were said in, such as a user's
preferences, kept for every later conversation with that user.
[`SqliteMemory`](tools.md#memory-facts-across-conversations) stores them; these tools let the
model save and search them, kept apart per user through `deps`.

```python
from dataclasses import dataclass

from deepharness import Ctx, tool
from deepharness.tools import Memory


@dataclass
class User:
    id: str
    memory: Memory


@tool
def remember(fact: str, ctx: Ctx) -> str:
    """Save a lasting fact about the user, such as a preference or a detail of
    their work, as one full sentence. Not for things that only matter now."""
    ctx.deps.memory.add(ctx.deps.id, fact)
    return "Saved."


@tool
def recall(query: str, ctx: Ctx) -> str:
    """Search what you know about the user from earlier conversations, by a few
    keywords."""
    facts = ctx.deps.memory.search(ctx.deps.id, query)
    return "\n".join(f"- {fact}" for fact in facts) or "Nothing saved about that."
```

Do not rely on the model to call `recall` before it answers: small models often don't, and
answer as if they knew nothing. Put the user's recent facts in the system prompt when the
conversation starts, and leave `recall` for searching further back:

```python
from deepharness import Agent, Message
from deepharness.tools import SqliteMemory

user = User("shaun", SqliteMemory("memory.db"))
known = (
    "\n".join(f"- {fact}" for fact in user.memory.recent(user.id)) or "- Nothing yet."
)
system = (
    "You are a helpful assistant. When the user tells you something lasting about "
    f"themselves, remember it.\n\nWhat you know about this user:\n{known}"
)

agent = Agent(model, tools=[remember, recall])
state = await agent.arun(
    [Message.system(system), Message.human("Suggest a dinner I could cook tonight.")],
    deps=user,
)
```

Whatever the model saves comes back in later system prompts, so a fact copied from a web page
or a file can carry instructions into every later conversation. Save only what the user said,
or let the user review what is kept.
