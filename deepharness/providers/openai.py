from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

import httpx

from deepharness.errors import ProviderError
from deepharness.http import HTTPClient
from deepharness.providers.base import (
    CompletionResponse,
    FinishReason,
    ReasoningLevel,
    TextDelta,
    ThinkingDelta,
    ToolCall,
    token_usage,
    without_none,
)
from deepharness.providers.content import (
    Document,
    Image,
    Text,
    Thinking,
    parse,
    text_of,
)
from deepharness.providers.rest import RestCompletions, RestLLM
from deepharness.providers.wire import (
    Usage,
    clip,
    finish_reason_from,
    load_arguments,
    require,
    usage_from,
)

_BASE_URL = "https://api.openai.com/v1"
_REASONING_KEYS = ("reasoning_content", "reasoning")
"""Where an OpenAI-compatible server puts the model's thinking. Not in OpenAI's
own schema, which is why there are two spellings: llama.cpp and DeepSeek send
reasoning_content, OpenRouter sends reasoning. Chat Completions has no field
for it at all, so a server that reasons has to invent one."""
_FINISH_REASONS: dict[str, FinishReason] = {
    "stop": "stop",
    "tool_calls": "stop",
    "function_call": "stop",
    "length": "length",
    "content_filter": "filtered",
}
"""OpenAI's finish_reason values, normalized. "tool_calls" is a complete turn -
the model finished, it just asked for a tool - so it maps to "stop" rather than
being reported as an answer cut short."""


@dataclass(slots=True)
class OpenAIPayload:
    """Request body for POST /chat/completions, with unset optional fields
    dropped rather than sent as null."""

    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    temperature: float | None = None
    reasoning_effort: ReasoningLevel | None = None
    stream: bool | None = None
    stream_options: dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None

    def to_json(self) -> dict[str, Any]:
        return without_none(self)


class OpenAI(RestLLM):
    """Provider backed by OpenAI's Chat Completions REST API.

    Also the base for any OpenAI-compatible gateway (see providers/gateways.py):
    a subclass overriding default_base_url/env_key gets that endpoint and
    reads its API key from that environment variable with no other code.

    stream_usage asks a streamed turn to report its token counts, which OpenAI
    only sends when asked and without which an Agent's token budget can never
    fire. It defaults on; pass stream_usage=False for a gateway that rejects
    the field outright rather than ignoring it, at the cost of an unenforceable
    Budget(tokens=...) against that endpoint.

    strict_schema asks OpenAI to enforce an output_schema rather than treat it
    as a hint. It is off by default because strict mode rejects most schemas
    as written - every object needs additionalProperties false and every
    property must be required, which a Pydantic model with an optional field
    does not satisfy. llama.cpp and vLLM ignore the flag either way and turn
    the schema into a grammar.
    """

    provider: str = "openai"
    default_base_url: str = _BASE_URL
    env_key: str = "OPENAI_API_KEY"

    __slots__ = (
        "_http",
        "_model",
        "_reasoning_effort",
        "_rest",
        "_stream_usage",
        "_strict_schema",
        "_temperature",
    )

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        temperature: float | None = None,
        reasoning_effort: ReasoningLevel | None = None,
        stream_usage: bool = True,
        strict_schema: bool = False,
        client: httpx.AsyncClient | None = None,
        sync_client: httpx.Client | None = None,
        timeout: httpx.Timeout | float | None = None,
        max_concurrency: int | None = None,
    ):
        if api_key is None and self.env_key:
            api_key = os.environ.get(self.env_key)

        # No credential means no header at all: "Bearer " with an empty value
        # is an illegal header value that httpx refuses to send, which is the
        # normal case for a local server (Ollama, vLLM, LM Studio, llama.cpp).
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        resolved_base_url = base_url or self.default_base_url
        self._http = HTTPClient(
            resolved_base_url,
            headers=headers,
            client=client,
            sync_client=sync_client,
            timeout=timeout,
            max_concurrency=max_concurrency,
        )
        self._rest = RestCompletions(self._http, self)
        self._model = model
        self._temperature = temperature
        self._reasoning_effort = reasoning_effort
        self._stream_usage = stream_usage
        self._strict_schema = strict_schema

    def payload(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        output_schema: dict[str, Any] | None = None,
        stream: bool = False,
    ) -> OpenAIPayload:
        payload = _build_payload(
            self._model, messages, tools, self._temperature, self._reasoning_effort
        )
        payload.stream = stream or None
        payload.stream_options = (
            {"include_usage": True} if stream and self._stream_usage else None
        )
        payload.response_format = _response_format(output_schema, self._strict_schema)
        return payload

    def endpoint(self, *, stream: bool = False) -> str:
        return "/chat/completions"

    def parse_response(self, response: httpx.Response) -> CompletionResponse:
        return _from_openai_response(OpenAIChatCompletion.from_json(response.json()))

    def accumulator(self) -> OpenAIStream:
        return OpenAIStream()


def _build_payload(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    temperature: float | None = None,
    reasoning_effort: ReasoningLevel | None = None,
) -> OpenAIPayload:
    return OpenAIPayload(
        model=model,
        messages=_to_openai_messages(messages),
        tools=[_to_openai_tool(tool) for tool in tools] if tools else None,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
    )


def _response_format(
    output_schema: dict[str, Any] | None, strict: bool
) -> dict[str, Any] | None:
    """Chat Completions' response_format for a JSON Schema; see OpenAI.strict_schema."""
    if output_schema is None:
        return None
    json_schema: dict[str, Any] = {"name": "output", "schema": output_schema}
    if strict:
        json_schema["strict"] = True
    return {"type": "json_schema", "json_schema": json_schema}


def _to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []

    for message in messages:
        if message["role"] == "assistant" and message.get("tool_calls"):
            converted.append(
                {
                    "role": "assistant",
                    # An assistant turn takes text only here, and its thinking
                    # is not replayable through Chat Completions anyway.
                    "content": text_of(message.get("content")) or None,
                    "tool_calls": [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(call["arguments"]),
                            },
                        }
                        for call in message["tool_calls"]
                    ],
                }
            )
        elif message["role"] == "tool":
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": message.get("tool_call_id", ""),
                    "content": text_of(message.get("content")),
                }
            )
        else:
            entry = dict(message)
            entry["content"] = _to_openai_content(message.get("content"))
            converted.append(entry)

    return converted


def _to_openai_content(content: Any) -> str | list[dict[str, Any]]:
    """One message's content as OpenAI parts, or a plain string if that is all.

    The string form is kept for plain text so an ordinary conversation's payload
    is unchanged; anything else becomes the multipart form, which is the only
    one that can carry an image or a file.
    """
    blocks = parse(content)
    if all(isinstance(block, Text) for block in blocks):
        return text_of(blocks)

    parts: list[dict[str, Any]] = []
    for block in blocks:
        match block:
            case Text():
                parts.append({"type": "text", "text": block.text})
            case Image():
                parts.append(
                    {"type": "image_url", "image_url": {"url": block.data_url}}
                )
            case Document():
                parts.append(
                    {
                        "type": "file",
                        "file": {
                            "filename": block.name or "document",
                            "file_data": block.data_url,
                        },
                    }
                )
            case Thinking():
                continue
    return parts


def _to_openai_tool(tool: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
        },
    }


def _from_openai_response(completion: OpenAIChatCompletion) -> CompletionResponse:
    tool_calls = [
        ToolCall(id=call.id, name=call.name, arguments=load_arguments(call.arguments))
        for call in completion.message.tool_calls
    ]
    blocks: list[Thinking | Text] = []
    if completion.message.reasoning:
        blocks.append(Thinking(completion.message.reasoning))
    if completion.message.content:
        blocks.append(Text(completion.message.content))
    return CompletionResponse(
        content=completion.message.content or "",
        tool_calls=tool_calls,
        usage=token_usage(completion.usage),
        finish_reason=completion.finish_reason,
        blocks=blocks,
    )


def _reasoning(data: dict[str, Any]) -> str | None:
    """The thinking a server sent, under whichever name it uses for it."""
    for key in _REASONING_KEYS:
        if value := data.get(key):
            return str(value)
    return None


@dataclass(slots=True)
class OpenAIToolCall:
    id: str
    name: str
    arguments: str = "{}"

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> OpenAIToolCall:
        function = require(data, "function", "OpenAI")
        return cls(
            id=require(data, "id", "OpenAI"),
            name=require(function, "name", "OpenAI"),
            arguments=function.get("arguments") or "{}",
        )


@dataclass(slots=True)
class OpenAIMessage:
    content: str | None = None
    tool_calls: list[OpenAIToolCall] = field(default_factory=list)
    reasoning: str | None = None

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> OpenAIMessage:
        return cls(
            content=data.get("content"),
            tool_calls=[
                OpenAIToolCall.from_json(call) for call in data.get("tool_calls") or []
            ],
            reasoning=_reasoning(data),
        )


@dataclass(slots=True)
class OpenAIChatCompletion:
    message: OpenAIMessage
    usage: Usage | None = None
    finish_reason: FinishReason = "stop"

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> OpenAIChatCompletion:
        choices = require(data, "choices", "OpenAI")
        if not choices:
            raise ProviderError(f"OpenAI response has no choices: {clip(data)}")
        return cls(
            message=OpenAIMessage.from_json(require(choices[0], "message", "OpenAI")),
            finish_reason=finish_reason_from(
                choices[0].get("finish_reason"), _FINISH_REASONS
            )
            or "stop",
            usage=usage_from(
                data.get("usage"),
                prompt="prompt_tokens",
                completion="completion_tokens",
                total="total_tokens",
                cached="prompt_tokens_details.cached_tokens",
            ),
        )


class OpenAIStream:
    """Folds OpenAI's chat-completion chunks into text plus tool calls.

    Tool calls arrive spread over many chunks: the first carries an index, id and
    function name, and later ones append fragments of the argument JSON. They are
    keyed by index because that is the only field present on every fragment.
    """

    __slots__ = ("_calls", "_finish_reason", "_text", "_thinking", "_usage")

    def __init__(self) -> None:
        self._text: list[str] = []
        self._thinking: list[str] = []
        self._calls: dict[int, dict[str, Any]] = {}
        self._usage: Usage | None = None
        self._finish_reason: FinishReason = "stop"

    def feed(self, data: dict[str, Any]) -> TextDelta | ThinkingDelta | None:
        if usage := data.get("usage"):
            self._usage = usage_from(
                usage,
                prompt="prompt_tokens",
                completion="completion_tokens",
                total="total_tokens",
                cached="prompt_tokens_details.cached_tokens",
            )
        choices = data.get("choices") or []
        if not choices:
            return None
        chunk_finish = finish_reason_from(
            choices[0].get("finish_reason"), _FINISH_REASONS
        )
        if chunk_finish is not None:
            self._finish_reason = chunk_finish
        delta = choices[0].get("delta") or {}
        for fragment in delta.get("tool_calls") or []:
            call = self._calls.setdefault(
                fragment.get("index", 0), {"id": "", "name": "", "arguments": ""}
            )
            call["id"] = fragment.get("id") or call["id"]
            function = fragment.get("function") or {}
            call["name"] = function.get("name") or call["name"]
            call["arguments"] += function.get("arguments") or ""
        # Reasoning first: a chunk carrying both is the model finishing a
        # thought and starting to answer, and that is the order it happened in.
        if (thinking := _reasoning(delta)) is not None:
            self._thinking.append(thinking)
            return ThinkingDelta(thinking)
        text = delta.get("content")
        if not text:
            return None
        self._text.append(text)
        return TextDelta(text)

    def response(self) -> CompletionResponse:
        text = "".join(self._text)
        blocks: list[Thinking | Text] = []
        if self._thinking:
            blocks.append(Thinking("".join(self._thinking)))
        if text:
            blocks.append(Text(text))
        return CompletionResponse(
            content=text,
            tool_calls=[
                ToolCall(
                    id=call["id"] or None,
                    name=call["name"],
                    arguments=load_arguments(call["arguments"]),
                )
                for call in self._calls.values()
                if call["name"]
            ],
            usage=token_usage(self._usage),
            finish_reason=self._finish_reason,
            blocks=blocks,
        )
