"""Keeping a long run inside the model's context window.

A think/act loop grows its own transcript: every turn appends the model's
request and whatever its tools returned, and a tool that reads a file or greps
a tree can return more text than the window holds. Two bounds handle that from
opposite ends - truncate what one tool may contribute, and prune what the
transcript as a whole may carry - and both live here so the loop only has to
consult one object.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..errors import ConfigurationError
from .state import Measured, Message


def truncate(text: str, limit: int | None) -> str:
    """Shorten text to about `limit` characters, eliding the middle.

    The middle rather than the tail: a long tool result usually says what it is
    at the top and how it ended at the bottom, and a plain head-cut throws the
    ending away. The marker counts what went missing so the model can tell it is
    reading an excerpt and ask for the rest a different way.
    """
    if limit is None or len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    elided = len(text) - head - tail
    kept_tail = text[-tail:] if tail else ""
    return f"{text[:head]}\n... [{elided} characters elided] ...\n{kept_tail}"


@dataclass(frozen=True, slots=True)
class ContextPolicy:
    """How much transcript a run may send, and how much one tool may add.

    `tool_result_chars` bounds each recorded tool result and is on by default,
    because an unbounded result is the usual way a run dies: one oversized
    result poisons every later turn, since it is sent again with each of them.

    `max_tokens` bounds the whole transcript and is off by default, since
    pruning drops history. Set it to somewhere under the model's real window and
    the loop sends a pruned view of the transcript while `AgentState.messages`
    keeps every message, so nothing is lost to the caller that only had to be
    kept from the provider.

    Every token figure comes from the provider's usage, never from counting
    characters here, so it is right in any language. That means pruning can only
    act on what has been measured: the messages a run started with are always
    sent, and so is whatever was added since the last response - tool results
    are bounded by `tool_result_chars` instead. Leave headroom for them under
    the real window. A provider that reports no usage is never pruned.

    Pruning never touches the last `keep_last` messages, so a transcript whose
    tail alone exceeds the budget is sent over it rather than mangled - a bound
    is not worth breaking a turn's tool-call pairing for.

    Frozen, so one policy can be shared between agents without a run
    re-tuning another's limits.
    """

    max_tokens: int | None = None
    tool_result_chars: int | None = 8000
    keep_last: int = 4

    def __post_init__(self) -> None:
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ConfigurationError(
                f"ContextPolicy.max_tokens must be at least 1 when set, "
                f"got {self.max_tokens}"
            )
        if self.tool_result_chars is not None and self.tool_result_chars < 1:
            raise ConfigurationError(
                f"ContextPolicy.tool_result_chars must be at least 1 when set, "
                f"got {self.tool_result_chars}"
            )
        if self.keep_last < 1:
            raise ConfigurationError(
                f"ContextPolicy.keep_last must be at least 1, got {self.keep_last}"
            )

    def prune(
        self, messages: list[dict[str, Any]], measured: Sequence[Measured]
    ) -> tuple[list[dict[str, Any]], int]:
        """The transcript as it should be sent, and the measured tokens left out.

        Returns the list unchanged, with 0, when it fits - the common case, so a
        short run pays nothing for a policy it never needs. The loop adds the
        tokens left out to the next response's prompt_tokens, to know what the
        whole transcript costs. Override this to prune differently.
        """
        known = [mark for mark in measured if mark.messages <= len(messages)]
        if self.max_tokens is None or not known or known[-1].tokens <= self.max_tokens:
            return messages, 0

        # Only a measured point can be cut at, since only there is the saving
        # known; and a tool result cannot outlive the assistant turn that asked
        # for it - providers reject an orphan - so never at a tool message.
        start = known[0]
        cuts = [
            mark
            for mark in known
            if start.messages < mark.messages <= len(messages) - self.keep_last
            and messages[mark.messages].get("role") != "tool"
        ]
        if not cuts:
            return messages, 0
        excess = known[-1].tokens - self.max_tokens
        cut = next(
            (mark for mark in cuts if mark.tokens - start.tokens >= excess), cuts[-1]
        )
        view = [
            *messages[: start.messages],
            self._elision(cut.messages - start.messages),
            *messages[cut.messages :],
        ]
        return view, cut.tokens - start.tokens

    @staticmethod
    def _elision(count: int) -> dict[str, Any]:
        """Stand in for the dropped messages, so the gap is visible to the model.

        A user-role note rather than a second system message: vendors that lift
        system messages into a separate field would hoist this one to the front,
        away from the gap it describes.
        """
        return Message.human(
            f"[{count} earlier messages elided to fit the context budget.]"
        ).to_dict()
