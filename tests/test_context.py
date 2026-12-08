"""Bounding what a long run sends: tool-result truncation and pruning."""

import pytest

from deepharness.agent import Agent, AgentState, ContextPolicy, Measured, Message
from deepharness.agent.context import truncate
from deepharness.errors import ConfigurationError
from deepharness.providers.base import LLM, CompletionResponse, TokenUsage, ToolCall
from deepharness.tools.toolbox import tool


class Recorder(LLM):
    """Replays scripted responses and keeps every transcript it was sent."""

    def __init__(self, responses):
        self.responses = responses
        self.sent = []

    async def agenerate(self, messages, *, tools=None):
        return self.generate(messages, tools=tools)

    def generate(self, messages, *, tools=None):
        self.sent.append([dict(message) for message in messages])
        return self.responses[len(self.sent) - 1]


@tool
def dump() -> str:
    """Return far more text than a policy will allow through."""
    return "y" * 5000


def test_truncate_leaves_short_text_alone():
    assert truncate("short", 100) == "short"
    assert truncate("short", None) == "short"


def test_truncate_keeps_both_ends_and_says_what_went_missing():
    result = truncate("a" * 50 + "b" * 50, 30)

    assert result.startswith("a" * 20)
    assert result.endswith("b" * 10)
    assert "[70 characters elided]" in result


@pytest.mark.parametrize(
    "kwargs",
    [{"max_tokens": 0}, {"tool_result_chars": 0}, {"keep_last": 0}],
)
def test_policy_rejects_meaningless_limits(kwargs):
    with pytest.raises(ConfigurationError):
        ContextPolicy(**kwargs)


def _tool_run(steps: int) -> list[dict]:
    """A system prompt, a task, then `steps` turns of a tool call and its result."""
    messages = [
        Message.system("You are terse.").to_dict(),
        Message.human("the task").to_dict(),
    ]
    for index in range(steps):
        messages.append(
            Message.ai(
                "", tool_calls=[{"id": str(index), "name": "dump", "arguments": {}}]
            ).to_dict()
        )
        messages.append(
            Message.tool("output", name="dump", call_id=str(index)).to_dict()
        )
    return messages


def _marks(*pairs: tuple[int, int]) -> list[Measured]:
    return [Measured(messages, tokens) for messages, tokens in pairs]


# What a provider would report for _tool_run(3): the first request (task only)
# cost 1000, and each turn after it about 2000 - 100 of reply, 1900 of result.
MEASURED = _marks((2, 1000), (3, 1100), (4, 3000), (5, 3100), (6, 5000), (7, 5100))


def test_prune_sends_everything_when_off_unmeasured_or_within_budget():
    messages = _tool_run(3)

    assert ContextPolicy().prune(messages, MEASURED) == (messages, 0)
    assert ContextPolicy(max_tokens=10).prune(messages, []) == (messages, 0)
    assert ContextPolicy(max_tokens=6000).prune(messages, MEASURED) == (messages, 0)


def test_prune_drops_the_oldest_measured_turns_it_needs_to():
    messages = _tool_run(3)

    view, left_out = ContextPolicy(max_tokens=3500, keep_last=2).prune(
        messages, MEASURED
    )

    # 5100 is 1600 over, so the cut is the first measured point saving that
    # much: before the assistant turn at index 4, which saves 3000 - 1000.
    assert left_out == 2000
    assert view[:2] == messages[:2]
    assert "2 earlier messages elided" in view[2]["content"]
    assert view[3:] == messages[4:]


def test_prune_never_cuts_at_a_tool_result():
    messages = _tool_run(3)

    view, _ = ContextPolicy(max_tokens=4000, keep_last=1).prune(messages, MEASURED)

    first_kept = view[3]
    assert first_kept["role"] == "assistant"


def test_prune_keeps_the_tail_even_when_it_cannot_fit():
    messages = _tool_run(3)

    view, left_out = ContextPolicy(max_tokens=1, keep_last=4).prune(messages, MEASURED)

    assert view[-4:] == messages[-4:]
    assert left_out == 2000  # the latest cut the tail allows, still over budget


def test_prune_ignores_marks_beyond_the_transcript():
    messages = _tool_run(1)

    assert ContextPolicy(max_tokens=10).prune(messages, MEASURED) == (messages, 0)


def _usage(prompt: int, completion: int = 10) -> TokenUsage:
    return TokenUsage(prompt, completion, prompt + completion)


def _calls(*prompts: int) -> list[CompletionResponse]:
    """A dump call answered with each prompt figure, then a final answer."""
    calls = [
        CompletionResponse(
            content="",
            tool_calls=[ToolCall(name="dump", arguments={}, id=str(index))],
            usage=_usage(prompt),
        )
        for index, prompt in enumerate(prompts[:-1])
    ]
    return [*calls, CompletionResponse(content="done", usage=_usage(prompts[-1]))]


def test_a_run_prunes_from_what_the_provider_reports_in_any_language():
    # Short in characters, expensive in tokens: what a character count gets wrong.
    model = Recorder(_calls(3000, 6000, 9000))
    agent = Agent(
        model,
        tools=[dump],
        context=ContextPolicy(max_tokens=5000, keep_last=2),
    )

    state = agent.run("আমাদের পরীক্ষা চালাও 你好")

    assert [len(sent) for sent in model.sent] == [1, 3, 4]
    assert "elided" in model.sent[2][1]["content"]
    assert len(state.messages) == 6


def test_the_tokens_left_out_are_added_back_to_the_next_figure():
    model = Recorder(_calls(3000, 6000, 5000))
    agent = Agent(
        model, tools=[dump], context=ContextPolicy(max_tokens=5000, keep_last=2)
    )

    state = agent.run("go")

    # The third request left out 6000 - 3000 = 3000 measured tokens, and the
    # provider counted 5000, so the whole transcript up to it cost 8000.
    assert Measured(5, 8000) in state.measured


def test_a_provider_that_reports_no_usage_is_never_pruned():
    responses = _calls(1, 1, 1)
    for response in responses:
        response.usage = None
    model = Recorder(responses)
    agent = Agent(model, tools=[dump], context=ContextPolicy(max_tokens=1))

    state = agent.run("go")

    assert [len(sent) for sent in model.sent] == [1, 3, 5]
    assert state.measured == []


def test_measured_tokens_survive_a_round_trip():
    state = AgentState(messages=_tool_run(3), measured=MEASURED)

    assert AgentState.from_dict(state.to_dict()).measured == MEASURED


def test_a_run_records_a_truncated_tool_result():
    model = Recorder(
        [
            CompletionResponse(
                content="", tool_calls=[ToolCall(name="dump", arguments={}, id="1")]
            ),
            CompletionResponse(content="done"),
        ]
    )
    agent = Agent(model, tools=[dump], context=ContextPolicy(tool_result_chars=100))

    state = agent.run("dump it")

    recorded = next(m for m in state.messages if m["role"] == "tool")
    assert len(recorded["content"]) < 5000
    assert "characters elided" in recorded["content"]
