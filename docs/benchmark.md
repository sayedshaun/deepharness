# Benchmark findings

A first pilot of DeepHarness on real terminal tasks, run on 2026-12-22: what it scored, what went
wrong, and how to run it again.

DeepHarness ships no tools or agent of its own, so this measures the library **plus** the agent
from [Building a coding agent](guide/coding-agent.md), with the [example tools](guide/example-tools.md)
and that guide's system prompt. A failure can come from any of the three, or from the model.

## Setup

| | |
|---|---|
| Harnesses | DeepHarness 0.5.1, and mini-swe-agent 2.4.6 as a baseline |
| Model | Qwen4-35B-A3B, Q4_K_M, on llama.cpp with thinking off and a 131,072-token window |
| Tasks | 6 short tasks from [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1), one attempt each |
| Runner | [Harbor](https://github.com/harbor-framework/harbor) 0.31.0, one agent using the model at a time |
| Changed from the guide | `Budget(steps=500)`, and an `allow` rule for the three gated tools so nothing pauses |

## Results

| Task | DeepHarness | Steps | Time | mini-swe-agent | Steps | Time |
|---|---|---|---|---|---|---|
| `fix-git` | pass | 13 | 24 s | pass | 13 | 31 s |
| `kv-store-grpc` | pass | 10 | 26 s | pass | 18 | 78 s |
| `log-summary-date-ranges` | pass | 78 | 127 s | pass | 11 | 29 s |
| `multi-source-data-merger` | pass | 26 | 163 s | pass | 6 | 36 s |
| `openssl-selfsigned-cert` | **fail** | 21 | 39 s | pass | 9 | 226 s |
| `regex-log` | **fail** | 186 | 900 s (limit) | pass | 21 | 184 s |
| **Total** | **4 of 6** | | 1,279 s | **6 of 6** | | 584 s |

DeepHarness sent 10.3M input tokens in total, 8.9M of them in `regex-log`; mini-swe-agent sent
0.45M.

**This is not a ranking.** Six tasks with one attempt each cannot separate two harnesses, and the
server was shared, so times are rough. The pilot is useful for the failures it exposed.

`openssl-selfsigned-cert` passed 5 of 6 checks. The model's script imported `cryptography`, which it
had installed for the container's Python, but the grader runs the script with another Python. That
looks like chance rather than a harness problem.

## Issues found

### 1. Nothing notices an agent repeating itself

- In `regex-log` the agent made 186 tool calls, but only 42 distinct pairs of call and result. One
  pair came back 51 times. It ran until the task's time limit.
- In `log-summary-date-ranges` it passed, but printed the same finished file 11 times with the same
  output.

The loop has no check for this, so only `Budget` or an outside timeout ends such a run. The
`regex-log` calls alternated between writing the file and testing it: only one call in the run
matched the call and result just before it. A check has to count repeats over the run, not compare
neighbours.

The cause is not isolated. The guide's short prompt, the quantized model and having thinking off
may each contribute. So may context pruning: above 100,000 tokens the runner's `ContextPolicy` drops
the oldest turns from what the model sees, which can hide its earlier attempts. The `regex-log`
calls averaged about 48,000 input tokens, so a steadily growing transcript would end near that
limit. Whether the run reached it was not checked.

### 2. The guide's coding agent stops after 10 steps

`Budget.steps` defaults to 10, and the complete script in
[Building a coding agent](guide/coding-agent.md#all-of-it) does not set a budget. Five of the six
DeepHarness runs here took more than 10 steps. With the default they would have ended with
`stop_reason == "step_budget"` and an empty `output`, and the guide does not mention it.

### 3. A rejected `reasoning_effort` is retried, and its reason is lost

This llama.cpp server runs with thinking off, and its chat template rejects a request that sets
`reasoning_effort`. It answers 500 with a clear message: `Conflicting thinking settings:
enable_thinking=false with reasoning_effort=high`. DeepHarness retries the 500 for about 7 seconds,
then raises a `ProviderError` whose message has the status and URL but not that text.

An agent run cannot recover it either. Agents stream their requests, and the error is raised before
the response body is read, so `exc.__cause__.response.text` raises `httpx.ResponseNotRead`. Only a
direct `generate()` or `agenerate()` call keeps the text there.

## What to do next

1. Decide how the library should expose repetition. By the scope in `AGENTS.md`, the text shown to
   the model belongs to the application, so this is likely a small hook rather than a canned message.
2. Set a `Budget` in the coding-agent guide and explain `"step_budget"` there.
3. Include the server's error text in `ProviderError`, which for a streamed request means reading the
   body before raising.
4. Rerun `regex-log` and `log-summary-date-ranges` five times each, with and without a repetition
   check, before crediting it with any improvement.
5. Then compare harnesses on about 20 tasks with three attempts each.

## Run it again

Put three files in one folder. `tools.py` holds the [file tools](guide/example-tools.md#files) and the
unconfined [`run_command`](guide/example-tools.md#a-shell), with `workspace = Workspace(".")`. The task's
container is the sandbox.

`runner.py` runs inside the container:

```python
import asyncio
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from deepharness import Agent
from deepharness.agent import (
    Budget,
    ContextPolicy,
    StepFinished,
    ToolFinished,
    ToolStarted,
)
from deepharness.providers import LlamaCpp
from deepharness.tools import Permissions

from tools import edit_file, list_files, read_file, run_command, write_file

SYSTEM = """You are a coding agent working inside one repository.

Read before you change anything: list_files to find your way,
read_file before an edit, edit_file for part of a file and write_file for a new
one, run_command for anything else. Keep prose short - the tool calls show your
work."""


async def main(instruction: Path, events: Path) -> None:
    with events.open("w", buffering=1) as log:

        def record(event: object) -> None:
            if isinstance(event, (StepFinished, ToolStarted, ToolFinished)):
                row = {"type": type(event).__name__} | asdict(event)
                log.write(json.dumps(row, default=str) + "\n")

        agent = Agent(
            LlamaCpp(os.environ["DH_MODEL"], base_url=os.environ["DH_BASE_URL"]),
            tools=[read_file, list_files, write_file, edit_file, run_command],
            system=SYSTEM,
            budget=Budget(steps=500),
            context=ContextPolicy(max_tokens=100_000, tool_result_chars=8_000),
            permissions=Permissions(allow=[run_command, write_file, edit_file]),
            on_event=record,
        )
        state = await agent.arun(instruction.read_text())
    print(state.stop_reason, state.usage, state.output, sep="\n")


asyncio.run(main(Path(sys.argv[1]), Path(sys.argv[2])))
```

`adapter.py` tells Harbor how to install and start it:

```python
import json
from pathlib import Path

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

VENV = "/opt/deepharness"
HERE = Path(__file__).parent


class DeepHarness(BaseInstalledAgent):
    def __init__(self, *args, endpoint: str, **kwargs):
        self._endpoint = endpoint
        super().__init__(*args, **kwargs)

    @staticmethod
    def name() -> str:
        return "deepharness"

    async def install(self, environment: BaseEnvironment) -> None:
        await self.ensure_system_dependencies(environment, ("curl", "bash"))
        user = environment.default_user or "root"
        await self.exec_as_root(
            environment, command=f"mkdir -p {VENV} && chown {user} {VENV}"
        )
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; command -v uv >/dev/null 2>&1 || "
                "curl -LsSf https://astral.sh/uv/install.sh | sh; "
                'export PATH="$HOME/.local/bin:$PATH"; '
                f"uv venv {VENV} --python 3.12 --clear && uv pip install "
                f"--python {VENV}/bin/python deepharness=={self._version}"
            ),
        )
        for name in ("tools.py", "runner.py"):
            await environment.upload_file(
                source_path=HERE / name, target_path=f"{VENV}/{name}"
            )

    @with_prompt_template
    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        local = self.logs_dir / "instruction.txt"
        local.write_text(instruction)
        await environment.upload_file(
            source_path=local, target_path="/tmp/instruction.txt"
        )
        await self.exec_as_agent(
            environment,
            command=(
                f"set -o pipefail; {VENV}/bin/python {VENV}/runner.py "
                "/tmp/instruction.txt /logs/agent/events.jsonl "
                "2>&1 | tee /logs/agent/deepharness.txt"
            ),
            env={
                "DH_MODEL": self.model_name.split("/", 1)[-1],
                "DH_BASE_URL": self._endpoint,
            },
        )

    def populate_context_post_run(self, context: AgentContext) -> None:
        log = self.logs_dir / "events.jsonl"
        if not log.exists():
            return
        usage = []
        for line in log.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # A run killed at its time limit can leave the last line half-written.
                break
            if row.get("usage"):
                usage.append(row["usage"])
        context.n_input_tokens = sum(u["prompt_tokens"] for u in usage)
        context.n_output_tokens = sum(u["completion_tokens"] for u in usage)
```

Then, with Docker running and a clone of `terminal-bench-2-1` beside the folder:

```bash
pip install harbor==0.31.0
export PYTHONPATH=. OPENAI_API_KEY=none

harbor run -p ../terminal-bench-2-1/tasks/regex-log \
  -a adapter:DeepHarness -m openai/Qwen4-35B-A3B \
  --ak version=0.5.1 --ak endpoint=http://YOUR-SERVER/v1

harbor run -p ../terminal-bench-2-1/tasks/regex-log \
  -a mini-swe-agent -m openai/Qwen4-35B-A3B --ak version=2.4.6 \
  --base-url http://YOUR-SERVER/v1 --api-key-name OPENAI_API_KEY \
  --api-format openai_chat_completions
```

`localhost` inside the container is the container, so give an address it can reach. If the server has
one slot, run one job at a time.
