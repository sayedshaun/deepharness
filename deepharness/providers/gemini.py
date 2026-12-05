from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..errors import ConfigurationError, ProviderError
from ..http import HTTPClient
from .base import (
    CompletionResponse,
    FinishReason,
    ReasoningLevel,
    TextDelta,
    ThinkingDelta,
    ToolCall,
    token_usage,
    without_none,
)
from .content import Document, Image, Text, Thinking, merge, parse, text_of
from .rest import RestCompletions, RestLLM
from .wire import Usage, clip, finish_reason_from, usage_from

_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_ROLE_MAP = {"assistant": "model", "user": "user"}
_ENV_KEYS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
_FINISH_REASONS: dict[str, FinishReason] = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "filtered",
    "RECITATION": "filtered",
    "BLOCKLIST": "filtered",
    "PROHIBITED_CONTENT": "filtered",
    "SPII": "filtered",
    "IMAGE_SAFETY": "filtered",
}
"""Gemini's finishReason values, normalized. An unlisted one maps to "other":
new reasons get added over time and every one of them still means the answer
stopped for a reason that is not "the model was done"."""


@dataclass(slots=True)
class GeminiPayload:
    """Request body for :generateContent / :streamGenerateContent, with unset
    optional fields dropped rather than sent as null.

    The system prompt travels in systemInstruction, not as a turn in contents:
    sent as a user turn it carries no more weight than the user content after
    it.
    """

    contents: list[dict[str, Any]]
    systemInstruction: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    generationConfig: dict[str, Any] | None = None

    def to_json(self) -> dict[str, Any]:
        return without_none(self)


class Gemini(RestLLM):
    """Provider backed by Google's Gemini REST API."""

    __slots__ = ("_http", "_model", "_reasoning_effort", "_rest")

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        *,
        reasoning_effort: ReasoningLevel | None = None,
        client: httpx.AsyncClient | None = None,
        sync_client: httpx.Client | None = None,
        timeout: httpx.Timeout | float | None = None,
        max_concurrency: int | None = None,
    ):
        if api_key is None:
            api_key = next(
                (key for name in _ENV_KEYS if (key := os.environ.get(name))), None
            )
        # In a header rather than the documented ?key= query parameter: httpx
        # puts the full URL in its error messages, so a query-string credential
        # ends up in every ProviderError a failed request raises.
        self._http = HTTPClient(
            _BASE_URL,
            headers={"x-goog-api-key": api_key or ""},
            client=client,
            sync_client=sync_client,
            timeout=timeout,
            max_concurrency=max_concurrency,
        )
        self._rest = RestCompletions(self._http, self)
        self._model = model
        self._reasoning_effort = reasoning_effort

    def payload(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        output_schema: dict[str, Any] | None = None,
        stream: bool = False,
    ) -> GeminiPayload:
        return _build_payload(messages, tools, self._reasoning_effort, output_schema)

    def endpoint(self, *, stream: bool = False) -> str:
        action = "streamGenerateContent" if stream else "generateContent"
        return f"/models/{self._model}:{action}"

    def request_args(self, *, stream: bool = False) -> dict[str, Any]:
        """Gemini needs alt=sse to send a stream as server-sent events."""
        return {"params": {"alt": "sse"}} if stream else {}

    def parse_response(self, response: httpx.Response) -> CompletionResponse:
        return _from_gemini_response(GeminiResponse.from_json(response.json()))

    def accumulator(self) -> GeminiStream:
        return GeminiStream()


def _build_payload(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    reasoning_effort: ReasoningLevel | None = None,
    output_schema: dict[str, Any] | None = None,
) -> GeminiPayload:
    generation_config: dict[str, Any] = {}
    if reasoning_effort:
        budget = ReasoningLevel(reasoning_effort).budget
        generation_config["thinkingConfig"] = {"thinkingBudget": budget}
    if output_schema is not None:
        # responseJsonSchema rather than responseSchema: it takes a JSON Schema
        # as written, where responseSchema takes an OpenAPI subset that rejects
        # common keywords such as additionalProperties.
        generation_config["responseMimeType"] = "application/json"
        generation_config["responseJsonSchema"] = output_schema
    system = [text_of(m.get("content")) for m in messages if m["role"] == "system"]
    return GeminiPayload(
        contents=[_to_gemini_content(m) for m in messages if m["role"] != "system"],
        systemInstruction={"parts": [{"text": "\n".join(system)}]} if system else None,
        tools=[_to_gemini_tool(t) for t in tools] if tools else None,
        generationConfig=generation_config or None,
    )


def _to_gemini_content(message: dict[str, Any]) -> dict[str, Any]:
    role = message["role"]

    if role == "tool":
        return {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "name": message.get("name", ""),
                        "response": {"result": message["content"]},
                    }
                }
            ],
        }

    if role == "assistant" and message.get("tool_calls"):
        parts: list[dict[str, Any]] = []
        if message.get("content"):
            parts.append({"text": message["content"]})
        parts.extend(
            {"functionCall": {"name": call["name"], "args": call["arguments"]}}
            for call in message["tool_calls"]
        )
        return {"role": "model", "parts": parts}

    return {
        "role": _ROLE_MAP.get(role, "user"),
        "parts": _to_gemini_parts(message.get("content")),
    }


def _to_gemini_parts(content: Any) -> list[dict[str, Any]]:
    """One message's content as Gemini parts.

    Thinking is not replayed: Gemini does not require its own reasoning back,
    and a thought part sent as plain text would read as the model's own answer.
    """
    parts: list[dict[str, Any]] = []
    for block in parse(content):
        match block:
            case Text():
                parts.append({"text": block.text})
            case Image() | Document() if block.data:
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": block.media_type,
                            "data": block.data,
                        }
                    }
                )
            case Image():
                raise ConfigurationError(
                    "Gemini takes inline image data, not a URL; use "
                    "Image.from_path() or upload the file first"
                )
            case Thinking():
                continue
    return parts or [{"text": ""}]


def _to_gemini_tool(tool: dict[str, Any]) -> dict[str, Any]:
    return {
        "functionDeclarations": [
            {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get(
                    "parameters", {"type": "object", "properties": {}}
                ),
            }
        ]
    }


def _from_gemini_response(response: GeminiResponse) -> CompletionResponse:
    tool_calls = [
        ToolCall(name=part.name, arguments=dict(part.args))
        for part in response.parts
        if part.name
    ]
    return CompletionResponse(
        blocks=_blocks(response.parts),
        tool_calls=tool_calls,
        usage=token_usage(response.usage),
        finish_reason=response.finish_reason or "stop",
    )


def _blocks(parts: list[GeminiPart]) -> list[Text | Thinking]:
    return [
        Thinking(part.text) if part.thought else Text(part.text)
        for part in parts
        if part.text
    ]


class GeminiStream:
    """Folds Gemini's stream into text plus tool calls.

    Simpler than the others: every chunk is a complete GenerateContentResponse,
    so a functionCall arrives whole rather than in fragments - nothing to
    reassemble, only to collect.
    """

    __slots__ = ("_blocks", "_calls", "_finish_reason", "_usage")

    def __init__(self) -> None:
        self._blocks: list[Text | Thinking] = []
        self._calls: list[ToolCall] = []
        self._usage: Usage | None = None
        self._finish_reason: FinishReason = "stop"

    def feed(self, data: dict[str, Any]) -> TextDelta | ThinkingDelta | None:
        chunk = GeminiResponse.from_json(data)
        if chunk.usage is not None:
            self._usage = chunk.usage
        if chunk.finish_reason is not None:
            self._finish_reason = chunk.finish_reason
        self._calls.extend(
            ToolCall(name=part.name, arguments=dict(part.args))
            for part in chunk.parts
            if part.name
        )
        blocks = _blocks(chunk.parts)
        self._blocks.extend(blocks)
        # One chunk mixing thought and answer is possible but rare; reporting
        # the reasoning first matches the order Gemini sends the parts in.
        thinking = "".join(b.text for b in blocks if isinstance(b, Thinking))
        if thinking:
            return ThinkingDelta(thinking)
        text = "".join(b.text for b in blocks if isinstance(b, Text))
        return TextDelta(text) if text else None

    def response(self) -> CompletionResponse:
        return CompletionResponse(
            blocks=merge(self._blocks),
            tool_calls=list(self._calls),
            usage=token_usage(self._usage),
            finish_reason=self._finish_reason,
        )


@dataclass(slots=True)
class GeminiPart:
    text: str | None = None
    name: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    thought: bool = False
    """Gemini marks a reasoning part with `thought: true` and sends it in the
    same parts list as the answer, so without this the two run together."""

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> GeminiPart:
        call = data.get("functionCall") or {}
        return cls(
            text=data.get("text"),
            name=call.get("name"),
            args=call.get("args") or {},
            thought=bool(data.get("thought")),
        )


@dataclass(slots=True)
class GeminiResponse:
    parts: list[GeminiPart] = field(default_factory=list)
    usage: Usage | None = None
    finish_reason: FinishReason | None = None
    """None while the stream is still running; set on the chunk that ends it."""

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> GeminiResponse:
        candidates = data.get("candidates")
        if candidates is None:
            raise ProviderError(f"Gemini response has no candidates: {clip(data)}")
        candidate = candidates[0] if candidates else {}
        return cls(
            parts=[
                GeminiPart.from_json(part)
                for part in (candidate.get("content") or {}).get("parts", [])
            ],
            usage=_usage(data.get("usageMetadata")),
            finish_reason=finish_reason_from(
                candidate.get("finishReason"), _FINISH_REASONS
            ),
        )


def _usage(metadata: dict[str, Any] | None) -> Usage | None:
    """Token counts, with thinking tokens counted as completion.

    Gemini reports reasoning tokens only in thoughtsTokenCount: they are inside
    totalTokenCount but absent from candidatesTokenCount, so taking that field
    at face value under-reports what a thinking model actually generated - and
    leaves the three numbers not adding up.
    """
    usage = usage_from(
        metadata,
        prompt="promptTokenCount",
        completion="candidatesTokenCount",
        total="totalTokenCount",
        cached="cachedContentTokenCount",
    )
    if usage is not None and metadata:
        usage.completion_tokens += metadata.get("thoughtsTokenCount", 0)
    return usage
