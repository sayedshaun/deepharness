from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from deepharness.providers.anthropic import Anthropic, AnthropicStream
from deepharness.providers.base import LLM, CompletionResponse, TokenUsage, ToolCall
from deepharness.providers.gateways import Groq
from deepharness.providers.gemini import Gemini
from deepharness.providers.openai import OpenAI


def make_client(json_body):
    response = AsyncMock()
    response.raise_for_status = lambda: None
    response.json = lambda: json_body
    client = AsyncMock()
    client.post = AsyncMock(return_value=response)
    return client


def make_sync_client(json_body):
    response = MagicMock()
    response.raise_for_status = lambda: None
    response.json = lambda: json_body
    client = MagicMock()
    client.post = MagicMock(return_value=response)
    return client


def make_async_stream_client(lines):
    async def aiter_lines():
        for line in lines:
            yield line

    response = MagicMock()
    response.raise_for_status = lambda: None
    response.aiter_lines = aiter_lines

    class _StreamContext:
        async def __aenter__(self):
            return response

        async def __aexit__(self, *exc_info):
            return False

    client = MagicMock()
    client.stream = MagicMock(return_value=_StreamContext())
    return client


def make_sync_stream_client(lines):
    response = MagicMock()
    response.raise_for_status = lambda: None
    response.iter_lines = lambda: iter(lines)

    class _StreamContext:
        def __enter__(self):
            return response

        def __exit__(self, *exc_info):
            return False

    client = MagicMock()
    client.stream = MagicMock(return_value=_StreamContext())
    return client


async def test_openai_complete_returns_content():
    client = make_client(
        {"choices": [{"message": {"content": "hello", "tool_calls": None}}]}
    )
    provider = OpenAI(model="gpt-test", client=client)

    result = await provider.agenerate([{"role": "user", "content": "hi"}])

    assert result.content == "hello"
    assert result.tool_calls == []
    client.post.assert_awaited_once_with(
        "/chat/completions",
        json={"model": "gpt-test", "messages": [{"role": "user", "content": "hi"}]},
    )


async def test_openai_parses_usage():
    client = make_client(
        {
            "choices": [{"message": {"content": "hello", "tool_calls": None}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
    )
    provider = OpenAI(model="gpt-test", client=client)

    result = await provider.agenerate([{"role": "user", "content": "hi"}])

    assert result.usage.prompt_tokens == 10
    assert result.usage.completion_tokens == 5
    assert result.usage.total_tokens == 15


async def test_openai_usage_is_none_when_absent():
    client = make_client(
        {"choices": [{"message": {"content": "hello", "tool_calls": None}}]}
    )
    provider = OpenAI(model="gpt-test", client=client)

    result = await provider.agenerate([{"role": "user", "content": "hi"}])

    assert result.usage is None


async def test_openai_complete_passes_tools_and_parses_tool_calls():
    client = make_client(
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {
                                    "name": "search",
                                    "arguments": '{"query": "cats"}',
                                },
                            }
                        ],
                    }
                }
            ]
        }
    )
    provider = OpenAI(model="gpt-test", client=client)
    tools = [
        {
            "name": "search",
            "description": "Search the web",
            "parameters": {"type": "object", "properties": {}},
        }
    ]

    result = await provider.agenerate([{"role": "user", "content": "hi"}], tools=tools)

    assert result.tool_calls[0].id == "call_1"
    assert result.tool_calls[0].name == "search"
    assert result.tool_calls[0].arguments == {"query": "cats"}
    sent_kwargs = client.post.await_args.kwargs
    assert sent_kwargs["json"]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search the web",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]


async def test_openai_reconstructs_assistant_tool_call_turn_and_links_result():
    client = make_client(
        {"choices": [{"message": {"content": "done", "tool_calls": None}}]}
    )
    provider = OpenAI(model="gpt-test", client=client)

    await provider.agenerate(
        [
            {"role": "user", "content": "search cats"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "name": "search", "arguments": {"query": "cats"}}
                ],
            },
            {
                "role": "tool",
                "name": "search",
                "content": "found 3 cats",
                "tool_call_id": "call_1",
            },
        ]
    )

    sent_messages = client.post.await_args.kwargs["json"]["messages"]
    assert sent_messages[1] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "search", "arguments": '{"query": "cats"}'},
            }
        ],
    }
    assert sent_messages[2] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "found 3 cats",
    }


async def test_gemini_complete_returns_content():
    client = make_client({"candidates": [{"content": {"parts": [{"text": "hello"}]}}]})
    provider = Gemini(model="gemini-test", client=client)

    result = await provider.agenerate([{"role": "user", "content": "hi"}])

    assert result.content == "hello"
    assert result.tool_calls == []
    client.post.assert_awaited_once_with(
        "/models/gemini-test:generateContent",
        json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
    )


async def test_gemini_parses_usage():
    client = make_client(
        {
            "candidates": [{"content": {"parts": [{"text": "hello"}]}}],
            "usageMetadata": {
                "promptTokenCount": 8,
                "candidatesTokenCount": 4,
                "totalTokenCount": 12,
            },
        }
    )
    provider = Gemini(model="gemini-test", client=client)

    result = await provider.agenerate([{"role": "user", "content": "hi"}])

    assert result.usage.prompt_tokens == 8
    assert result.usage.completion_tokens == 4
    assert result.usage.total_tokens == 12


def test_openai_generate_returns_content_sync():
    sync_client = make_sync_client(
        {"choices": [{"message": {"content": "hello", "tool_calls": None}}]}
    )
    provider = OpenAI(model="gpt-test", client=AsyncMock(), sync_client=sync_client)

    result = provider.generate([{"role": "user", "content": "hi"}])

    assert result.content == "hello"
    sync_client.post.assert_called_once_with(
        "/chat/completions",
        json={"model": "gpt-test", "messages": [{"role": "user", "content": "hi"}]},
    )


def test_gemini_generate_returns_content_sync():
    sync_client = make_sync_client(
        {"candidates": [{"content": {"parts": [{"text": "hello"}]}}]}
    )
    provider = Gemini(model="gemini-test", client=AsyncMock(), sync_client=sync_client)

    result = provider.generate([{"role": "user", "content": "hi"}])

    assert result.content == "hello"
    sync_client.post.assert_called_once_with(
        "/models/gemini-test:generateContent",
        json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
    )


async def test_openai_astream_yields_content_deltas():
    client = make_async_stream_client(
        [
            'data: {"choices":[{"delta":{"content":"Hel"}}]}',
            'data: {"choices":[{"delta":{"content":"lo"}}]}',
            "data: [DONE]",
        ]
    )
    provider = OpenAI(model="gpt-test", client=client)

    chunks = [
        chunk async for chunk in provider.astream([{"role": "user", "content": "hi"}])
    ]

    assert chunks == ["Hel", "lo"]
    sent_args = client.stream.call_args.args
    sent_kwargs = client.stream.call_args.kwargs
    assert sent_args == ("POST", "/chat/completions")
    assert sent_kwargs["json"]["stream"] is True


def test_openai_stream_yields_content_deltas_sync():
    sync_client = make_sync_stream_client(
        [
            'data: {"choices":[{"delta":{"content":"Hel"}}]}',
            'data: {"choices":[{"delta":{"content":"lo"}}]}',
            "data: [DONE]",
        ]
    )
    provider = OpenAI(model="gpt-test", client=AsyncMock(), sync_client=sync_client)

    chunks = list(provider.stream([{"role": "user", "content": "hi"}]))

    assert chunks == ["Hel", "lo"]


async def test_gemini_astream_yields_content_deltas():
    client = make_async_stream_client(
        [
            'data: {"candidates":[{"content":{"parts":[{"text":"Hel"}]}}]}',
            'data: {"candidates":[{"content":{"parts":[{"text":"lo"}]}}]}',
        ]
    )
    provider = Gemini(model="gemini-test", client=client)

    chunks = [
        chunk async for chunk in provider.astream([{"role": "user", "content": "hi"}])
    ]

    assert chunks == ["Hel", "lo"]
    sent_args = client.stream.call_args.args
    sent_kwargs = client.stream.call_args.kwargs
    assert sent_args == ("POST", "/models/gemini-test:streamGenerateContent")
    assert sent_kwargs["params"] == {"alt": "sse"}


def test_gemini_stream_yields_content_deltas_sync():
    sync_client = make_sync_stream_client(
        [
            'data: {"candidates":[{"content":{"parts":[{"text":"Hel"}]}}]}',
            'data: {"candidates":[{"content":{"parts":[{"text":"lo"}]}}]}',
        ]
    )
    provider = Gemini(model="gemini-test", client=AsyncMock(), sync_client=sync_client)

    chunks = list(provider.stream([{"role": "user", "content": "hi"}]))

    assert chunks == ["Hel", "lo"]


async def test_anthropic_complete_returns_content():
    client = make_client({"content": [{"type": "text", "text": "hello"}]})
    provider = Anthropic(model="claude-test", api_key="x", client=client)

    result = await provider.agenerate([{"role": "user", "content": "hi"}])

    assert result.content == "hello"
    assert result.tool_calls == []
    client.post.assert_awaited_once_with(
        "/messages",
        json={
            "model": "claude-test",
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )


async def test_anthropic_parses_usage():
    client = make_client(
        {
            "content": [{"type": "text", "text": "hello"}],
            "usage": {"input_tokens": 12, "output_tokens": 6},
        }
    )
    provider = Anthropic(model="claude-test", api_key="x", client=client)

    result = await provider.agenerate([{"role": "user", "content": "hi"}])

    assert result.usage.prompt_tokens == 12
    assert result.usage.completion_tokens == 6
    assert result.usage.total_tokens == 18


async def test_anthropic_moves_system_message_to_top_level_field():
    client = make_client({"content": [{"type": "text", "text": "hello"}]})
    provider = Anthropic(model="claude-test", api_key="x", client=client)

    await provider.agenerate(
        [
            {"role": "system", "content": "be helpful"},
            {"role": "user", "content": "hi"},
        ]
    )

    sent_kwargs = client.post.await_args.kwargs
    assert sent_kwargs["json"]["system"] == "be helpful"
    assert sent_kwargs["json"]["messages"] == [{"role": "user", "content": "hi"}]


async def test_anthropic_reconstructs_assistant_tool_use_turn_and_links_result():
    client = make_client({"content": [{"type": "text", "text": "hello"}]})
    provider = Anthropic(model="claude-test", api_key="x", client=client)

    await provider.agenerate(
        [
            {"role": "user", "content": "search for cats"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "toolu_1", "name": "search", "arguments": {"query": "cats"}}
                ],
            },
            {
                "role": "tool",
                "name": "search",
                "content": "found 3 cats",
                "tool_call_id": "toolu_1",
            },
        ]
    )

    sent_messages = client.post.await_args.kwargs["json"]["messages"]
    assert sent_messages[1] == {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "search",
                "input": {"query": "cats"},
            }
        ],
    }
    assert sent_messages[2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "found 3 cats"}
        ],
    }


async def test_anthropic_complete_passes_tools_and_parses_tool_calls():
    client = make_client(
        {
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "search",
                    "input": {"query": "cats"},
                },
            ]
        }
    )
    provider = Anthropic(model="claude-test", api_key="x", client=client)
    tools = [
        {
            "name": "search",
            "description": "Search the web",
            "parameters": {"type": "object", "properties": {}},
        }
    ]

    result = await provider.agenerate([{"role": "user", "content": "hi"}], tools=tools)

    assert result.tool_calls[0].id == "toolu_1"
    assert result.tool_calls[0].name == "search"
    assert result.tool_calls[0].arguments == {"query": "cats"}
    sent_kwargs = client.post.await_args.kwargs
    assert sent_kwargs["json"]["tools"] == [
        {
            "name": "search",
            "description": "Search the web",
            "input_schema": {"type": "object", "properties": {}},
        }
    ]


def test_anthropic_generate_returns_content_sync():
    sync_client = make_sync_client({"content": [{"type": "text", "text": "hello"}]})
    provider = Anthropic(
        model="claude-test", api_key="x", client=AsyncMock(), sync_client=sync_client
    )

    result = provider.generate([{"role": "user", "content": "hi"}])

    assert result.content == "hello"
    sync_client.post.assert_called_once_with(
        "/messages",
        json={
            "model": "claude-test",
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )


async def test_anthropic_astream_yields_content_deltas():
    client = make_async_stream_client(
        [
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hel"}}',
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"lo"}}',
            'data: {"type":"message_stop"}',
        ]
    )
    provider = Anthropic(model="claude-test", api_key="x", client=client)

    chunks = [
        chunk async for chunk in provider.astream([{"role": "user", "content": "hi"}])
    ]

    assert chunks == ["Hel", "lo"]
    sent_args = client.stream.call_args.args
    sent_kwargs = client.stream.call_args.kwargs
    assert sent_args == ("POST", "/messages")
    assert sent_kwargs["json"]["stream"] is True


def test_anthropic_stream_yields_content_deltas_sync():
    sync_client = make_sync_stream_client(
        [
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hel"}}',
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"lo"}}',
            'data: {"type":"message_stop"}',
        ]
    )
    provider = Anthropic(
        model="claude-test", api_key="x", client=AsyncMock(), sync_client=sync_client
    )

    chunks = list(provider.stream([{"role": "user", "content": "hi"}]))

    assert chunks == ["Hel", "lo"]


async def test_gemini_complete_passes_tools_and_parses_tool_calls():
    client = make_client(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "search",
                                    "args": {"query": "cats"},
                                }
                            }
                        ]
                    }
                }
            ]
        }
    )
    provider = Gemini(model="gemini-test", client=client)
    tools = [
        {
            "name": "search",
            "description": "Search the web",
            "parameters": {"type": "object", "properties": {}},
        }
    ]

    result = await provider.agenerate(
        [{"role": "assistant", "content": "hi"}], tools=tools
    )

    assert result.tool_calls[0].name == "search"
    assert result.tool_calls[0].arguments == {"query": "cats"}
    sent_kwargs = client.post.await_args.kwargs
    assert sent_kwargs["json"]["contents"] == [
        {"role": "model", "parts": [{"text": "hi"}]}
    ]
    assert sent_kwargs["json"]["tools"] is not None


async def test_openai_sends_reasoning_effort():
    client = make_client(
        {"choices": [{"message": {"content": "hello", "tool_calls": None}}]}
    )
    provider = OpenAI(model="gpt-test", client=client, reasoning_effort="high")

    await provider.agenerate([{"role": "user", "content": "hi"}])

    assert client.post.await_args.kwargs["json"]["reasoning_effort"] == "high"


async def test_anthropic_sends_adaptive_thinking_with_an_effort():
    client = make_client({"content": [{"type": "text", "text": "hello"}]})
    provider = Anthropic(
        model="claude-test", api_key="x", client=client, reasoning_effort="low"
    )

    await provider.agenerate([{"role": "user", "content": "hi"}])

    sent_json = client.post.await_args.kwargs["json"]
    assert sent_json["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert sent_json["output_config"] == {"effort": "low"}


async def test_anthropic_sends_effort_and_output_schema_together():
    client = make_client({"content": [{"type": "text", "text": "{}"}]})
    provider = Anthropic(
        model="claude-test", api_key="x", client=client, reasoning_effort="high"
    )
    schema = {"type": "object", "properties": {}, "additionalProperties": False}

    await provider.agenerate([{"role": "user", "content": "hi"}], output_schema=schema)

    assert client.post.await_args.kwargs["json"]["output_config"] == {
        "effort": "high",
        "format": {"type": "json_schema", "schema": schema},
    }


async def test_anthropic_without_reasoning_sends_no_thinking():
    client = make_client({"content": [{"type": "text", "text": "hello"}]})
    provider = Anthropic(model="claude-test", api_key="x", client=client)

    await provider.agenerate([{"role": "user", "content": "hi"}])

    sent_json = client.post.await_args.kwargs["json"]
    assert "thinking" not in sent_json
    assert "output_config" not in sent_json


async def test_gemini_sends_thinking_budget():
    client = make_client({"candidates": [{"content": {"parts": [{"text": "hello"}]}}]})
    provider = Gemini(model="gemini-test", client=client, reasoning_effort="medium")

    await provider.agenerate([{"role": "user", "content": "hi"}])

    sent_json = client.post.await_args.kwargs["json"]
    assert sent_json["generationConfig"]["thinkingConfig"]["thinkingBudget"] == 4096


async def test_gemini_sends_system_messages_as_system_instruction():
    client = make_client({"candidates": [{"content": {"parts": [{"text": "hello"}]}}]})
    provider = Gemini(model="gemini-test", client=client)

    await provider.agenerate(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "system", "content": "Answer in French."},
            {"role": "user", "content": "hi"},
        ]
    )

    sent_json = client.post.await_args.kwargs["json"]
    assert sent_json["systemInstruction"] == {
        "parts": [{"text": "Be brief.\nAnswer in French."}]
    }
    assert sent_json["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]


async def test_gemini_without_a_system_message_sends_no_system_instruction():
    client = make_client({"candidates": [{"content": {"parts": [{"text": "hello"}]}}]})
    provider = Gemini(model="gemini-test", client=client)

    await provider.agenerate([{"role": "user", "content": "hi"}])

    assert "systemInstruction" not in client.post.await_args.kwargs["json"]


async def test_gemini_stream_sends_system_instruction():
    client = make_async_stream_client(
        ['data: {"candidates":[{"content":{"parts":[{"text":"hi"}]}}]}']
    )
    provider = Gemini(model="gemini-test", client=client)

    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
    ]
    [chunk async for chunk in provider.astream(messages)]

    sent_json = client.stream.call_args.kwargs["json"]
    assert sent_json["systemInstruction"] == {"parts": [{"text": "Be brief."}]}
    assert sent_json["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]


async def test_gemini_reconstructs_assistant_function_call_turn_and_result():
    client = make_client({"candidates": [{"content": {"parts": [{"text": "hello"}]}}]})
    provider = Gemini(model="gemini-test", client=client)

    await provider.agenerate(
        [
            {"role": "user", "content": "search for cats"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": None, "name": "search", "arguments": {"query": "cats"}}
                ],
            },
            {"role": "tool", "name": "search", "content": "found 3 cats"},
        ]
    )

    sent_contents = client.post.await_args.kwargs["json"]["contents"]
    assert sent_contents[1] == {
        "role": "model",
        "parts": [{"functionCall": {"name": "search", "args": {"query": "cats"}}}],
    }
    assert sent_contents[2] == {
        "role": "user",
        "parts": [
            {
                "functionResponse": {
                    "name": "search",
                    "response": {"result": "found 3 cats"},
                }
            }
        ],
    }


async def test_a_text_only_provider_still_streams_in_one_piece():
    """No stub needed: the default turns one completion into one delta."""

    class TextOnly(LLM):
        async def agenerate(self, messages, *, tools=None):
            return CompletionResponse(content="hi")

        def generate(self, messages, *, tools=None):
            return CompletionResponse(content="hi")

    provider = TextOnly()

    assert [chunk async for chunk in provider.astream([])] == ["hi"]
    assert list(provider.stream([])) == ["hi"]


async def test_a_text_only_provider_still_reports_tool_calls_when_streaming():
    class ToolOnly(LLM):
        async def agenerate(self, messages, *, tools=None):
            return CompletionResponse(
                content="", tool_calls=[ToolCall(id="1", name="add", arguments={})]
            )

        def generate(self, messages, *, tools=None):
            raise NotImplementedError

    events = [event async for event in ToolOnly().astream_events([])]

    assert len(events) == 1
    assert events[0].response.tool_calls[0].name == "add"


async def test_openai_asks_for_usage_when_streaming():
    """Without stream_options a streamed turn reports no usage at all, which
    leaves an Agent's token budget unenforceable."""
    client = make_async_stream_client(
        ['data: {"choices":[{"delta":{"content":"hi"}}]}']
    )
    provider = OpenAI(model="gpt-test", api_key="k", client=client)

    [chunk async for chunk in provider.astream([{"role": "user", "content": "hi"}])]

    body = client.stream.call_args.kwargs["json"]
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}


async def test_openai_omits_stream_options_when_not_streaming():
    client = make_client({"choices": [{"message": {"content": "hello"}}]})
    provider = OpenAI(model="gpt-test", api_key="k", client=client)

    await provider.agenerate([{"role": "user", "content": "hi"}])

    body = client.post.await_args.kwargs["json"]
    assert "stream_options" not in body
    assert "stream" not in body


async def test_openai_tolerates_truncated_tool_arguments():
    """A cut-off response should reach the tool as missing arguments, which the
    model can correct, rather than killing the run with a JSON error."""
    client = make_client(
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {"name": "search", "arguments": '{"q": '},
                            }
                        ],
                    }
                }
            ]
        }
    )
    provider = OpenAI(model="gpt-test", api_key="k", client=client)

    result = await provider.agenerate([{"role": "user", "content": "hi"}])

    assert result.tool_calls == [ToolCall(name="search", arguments={}, id="call_1")]


def test_anthropic_stream_keeps_prompt_tokens_from_message_start():
    """Anthropic splits usage across the stream: input_tokens arrives with
    message_start and the final output_tokens with message_delta."""
    stream = AnthropicStream()

    stream.feed(
        {
            "type": "message_start",
            "message": {"usage": {"input_tokens": 1000, "output_tokens": 1}},
        }
    )
    stream.feed(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "hi"},
        }
    )
    stream.feed({"type": "message_delta", "usage": {"output_tokens": 50}})

    assert stream.response().usage == TokenUsage(
        prompt_tokens=1000, completion_tokens=50, total_tokens=1050
    )


def test_anthropic_reads_its_api_key_from_the_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-env")

    provider = Anthropic(model="claude-test", client=AsyncMock())

    assert provider._http._sync().headers["x-api-key"] == "from-env"


async def test_gemini_sends_its_api_key_as_a_header(monkeypatch):
    """Not as ?key=: httpx puts the whole URL in its error messages, so a
    query-string credential lands in every ProviderError."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    client = make_client({"candidates": [{"content": {"parts": [{"text": "hi"}]}}]})

    provider = Gemini(model="gemini-test", api_key="secret", client=client)

    assert provider._http._sync().headers["x-goog-api-key"] == "secret"
    await provider.agenerate([{"role": "user", "content": "hi"}])
    assert "params" not in client.post.await_args.kwargs


def test_gemini_reads_its_api_key_from_the_environment(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "from-env")

    provider = Gemini(model="gemini-test", client=AsyncMock())

    assert provider._http._sync().headers["x-goog-api-key"] == "from-env"


async def test_openai_can_stop_asking_for_streamed_usage():
    """An OpenAI-compatible gateway that rejects the field outright needs a way
    out; the cost is an unenforceable token budget against that endpoint."""
    client = make_async_stream_client(
        ['data: {"choices":[{"delta":{"content":"hi"}}]}']
    )
    provider = OpenAI(
        model="local-model", api_key="k", stream_usage=False, client=client
    )

    [chunk async for chunk in provider.astream([{"role": "user", "content": "hi"}])]

    body = client.stream.call_args.kwargs["json"]
    assert body["stream"] is True
    assert "stream_options" not in body


def test_gateways_ask_for_streamed_usage_by_default():
    assert Groq("llama-test", api_key="k").payload(
        [], None, stream=True
    ).stream_options == {"include_usage": True}


async def test_gemini_counts_thinking_tokens_as_completion():
    client = make_client(
        {
            "candidates": [{"content": {"parts": [{"text": "hello"}]}}],
            "usageMetadata": {
                "promptTokenCount": 89,
                "candidatesTokenCount": 19,
                "totalTokenCount": 164,
                "thoughtsTokenCount": 56,
            },
        }
    )
    provider = Gemini(model="gemini-test", client=client)

    result = await provider.agenerate([{"role": "user", "content": "hi"}])

    # 89 + 19 does not reach 164; the missing 56 are the model's reasoning.
    assert result.usage.completion_tokens == 75
    assert (
        result.usage.prompt_tokens + result.usage.completion_tokens
        == result.usage.total_tokens
    )


async def test_gemini_reports_a_finished_answer_as_stop():
    client = make_client(
        {
            "candidates": [
                {"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}
            ]
        }
    )
    provider = Gemini(model="gemini-test", client=client)

    result = await provider.agenerate([{"role": "user", "content": "hi"}])

    assert result.finish_reason == "stop"


async def test_gemini_response_without_a_finish_reason_defaults_to_stop():
    client = make_client({"candidates": [{"content": {"parts": [{"text": "hi"}]}}]})
    provider = Gemini(model="gemini-test", client=client)

    result = await provider.agenerate([{"role": "user", "content": "hi"}])

    assert result.finish_reason == "stop"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("MAX_TOKENS", "length"),
        ("RECITATION", "filtered"),
        ("SAFETY", "filtered"),
        ("PROHIBITED_CONTENT", "filtered"),
        ("SOMETHING_NEW", "other"),
    ],
)
async def test_gemini_normalizes_a_cut_short_answer(raw, expected):
    client = make_client(
        {
            "candidates": [
                {"content": {"parts": [{"text": "half a sen"}]}, "finishReason": raw}
            ]
        }
    )
    provider = Gemini(model="gemini-test", client=client)

    result = await provider.agenerate([{"role": "user", "content": "hi"}])

    assert result.finish_reason == expected
    assert result.content == "half a sen"  # the partial text is kept


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("stop", "stop"),
        ("tool_calls", "stop"),
        ("length", "length"),
        ("content_filter", "filtered"),
        ("something_new", "other"),
        (None, "stop"),
    ],
)
async def test_openai_normalizes_its_finish_reason(raw, expected):
    client = make_client(
        {"choices": [{"message": {"content": "half a sen"}, "finish_reason": raw}]}
    )
    provider = OpenAI(model="gpt-test", api_key="k", client=client)

    result = await provider.agenerate([{"role": "user", "content": "hi"}])

    assert result.finish_reason == expected
    assert result.content == "half a sen"


async def test_a_gateway_inherits_the_finish_reason_mapping():
    client = make_client(
        {"choices": [{"message": {"content": "cut"}, "finish_reason": "length"}]}
    )
    provider = Groq(model="llama-test", api_key="k", client=client)

    result = await provider.agenerate([{"role": "user", "content": "hi"}])

    assert result.finish_reason == "length"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("end_turn", "stop"),
        ("tool_use", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("refusal", "filtered"),
        ("pause_turn", "other"),
        (None, "stop"),
    ],
)
async def test_anthropic_normalizes_its_stop_reason(raw, expected):
    client = make_client(
        {"content": [{"type": "text", "text": "half a sen"}], "stop_reason": raw}
    )
    provider = Anthropic(model="claude-test", api_key="k", client=client)

    result = await provider.agenerate([{"role": "user", "content": "hi"}])

    assert result.finish_reason == expected
    assert result.content == "half a sen"


def test_openai_sends_no_auth_header_without_a_key(monkeypatch):
    """A local server takes no credential, and "Bearer " with an empty value is
    an illegal header value httpx refuses to send at request time."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    provider = OpenAI(model="local", api_key="")

    assert "authorization" not in provider._http._sync().headers


def test_openai_still_sends_a_key_when_given_one():
    provider = OpenAI(model="gpt-test", api_key="secret")

    assert provider._http._sync().headers["authorization"] == "Bearer secret"


async def test_anthropic_puts_a_cache_breakpoint_on_the_prompt_and_tools():
    client = make_client({"content": [{"type": "text", "text": "hi"}]})
    provider = Anthropic(
        model="claude-test", api_key="x", client=client, cache_prompt=True
    )

    await provider.agenerate(
        [{"role": "system", "content": "be terse"}, {"role": "user", "content": "hi"}],
        tools=[
            {"name": "a", "description": "", "parameters": {}},
            {"name": "b", "description": "", "parameters": {}},
        ],
    )

    body = client.post.await_args.kwargs["json"]
    assert body["system"] == [
        {"type": "text", "text": "be terse", "cache_control": {"type": "ephemeral"}}
    ]
    assert "cache_control" not in body["tools"][0]
    assert body["tools"][1]["cache_control"] == {"type": "ephemeral"}


async def test_anthropic_leaves_the_prompt_uncached_by_default():
    client = make_client({"content": [{"type": "text", "text": "hi"}]})
    provider = Anthropic(model="claude-test", api_key="x", client=client)

    await provider.agenerate([{"role": "system", "content": "be terse"}])

    assert client.post.await_args.kwargs["json"]["system"] == "be terse"


async def test_openai_reasoning_becomes_a_thinking_block():
    client = make_client(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "391",
                        "reasoning_content": "17 x 23 = 391",
                    },
                    "finish_reason": "stop",
                }
            ]
        }
    )
    provider = OpenAI(model="gpt-test", api_key="x", client=client)

    result = await provider.agenerate([{"role": "user", "content": "17*23?"}])

    assert result.content == "391"
    assert result.thinking == "17 x 23 = 391"
    assert [type(block).__name__ for block in result.blocks] == ["Thinking", "Text"]


async def test_openai_reports_tokens_served_from_its_prompt_cache():
    client = make_client(
        {
            "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            "usage": {
                "prompt_tokens": 74,
                "completion_tokens": 3,
                "total_tokens": 77,
                "prompt_tokens_details": {"cached_tokens": 69},
            },
        }
    )
    provider = OpenAI(model="gpt-test", api_key="x", client=client)

    usage = (await provider.agenerate([{"role": "user", "content": "hi"}])).usage

    assert (usage.prompt_tokens, usage.cached_tokens) == (74, 69)
    assert usage.cache_write_tokens == 0


async def test_anthropic_reports_cache_reads_and_writes_separately():
    client = make_client(
        {
            "content": [{"type": "text", "text": "hi"}],
            "usage": {
                "input_tokens": 12,
                "output_tokens": 4,
                "cache_read_input_tokens": 900,
                "cache_creation_input_tokens": 120,
            },
        }
    )
    provider = Anthropic(model="claude-test", api_key="x", client=client)

    usage = (await provider.agenerate([{"role": "user", "content": "hi"}])).usage

    assert usage.cached_tokens == 900
    assert usage.cache_write_tokens == 120


async def test_a_provider_that_reports_no_cache_counts_zero():
    client = make_client(
        {
            "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        }
    )
    provider = OpenAI(model="gpt-test", api_key="x", client=client)

    usage = (await provider.agenerate([{"role": "user", "content": "hi"}])).usage

    assert (usage.cached_tokens, usage.cache_write_tokens) == (0, 0)


@pytest.mark.parametrize("provider_class", [OpenAI, Gemini, Anthropic])
def test_provider_passes_its_timeout_to_its_http_client(provider_class):
    provider = provider_class("model-test", api_key="key", timeout=12.0)

    assert provider._http._sync().timeout == httpx.Timeout(12.0)


HELLO = [{"role": "user", "content": "hi"}]

ARTICLE = {
    "type": "object",
    "properties": {"title": {"type": "string"}},
    "required": ["title"],
    "additionalProperties": False,
}


async def test_openai_sends_an_output_schema_as_response_format():
    client = make_client({"choices": [{"message": {"content": "{}"}}]})
    provider = OpenAI(model="gpt-test", client=client)

    await provider.agenerate(HELLO, output_schema=ARTICLE)

    assert client.post.await_args.kwargs["json"]["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "output", "schema": ARTICLE},
    }


async def test_openai_asks_for_strict_mode_when_told_to():
    client = make_client({"choices": [{"message": {"content": "{}"}}]})
    provider = OpenAI(model="gpt-test", client=client, strict_schema=True)

    await provider.agenerate(HELLO, output_schema=ARTICLE)

    json_schema = client.post.await_args.kwargs["json"]["response_format"]
    assert json_schema["json_schema"]["strict"] is True


def test_gateways_take_strict_schema():
    body = Groq("llama-test", api_key="k", strict_schema=True).payload(
        [], None, output_schema=ARTICLE
    )

    assert body.to_json()["response_format"]["json_schema"]["strict"] is True


async def test_openai_without_an_output_schema_sends_no_response_format():
    client = make_client({"choices": [{"message": {"content": "hi"}}]})
    provider = OpenAI(model="gpt-test", client=client)

    await provider.agenerate(HELLO)

    assert "response_format" not in client.post.await_args.kwargs["json"]


async def test_openai_stream_sends_an_output_schema():
    client = make_async_stream_client(
        ['data: {"choices":[{"delta":{"content":"{}"}}]}', "data: [DONE]"]
    )
    provider = OpenAI(model="gpt-test", client=client)

    [chunk async for chunk in provider.astream(HELLO, output_schema=ARTICLE)]

    body = client.stream.call_args.kwargs["json"]
    assert body["response_format"]["json_schema"]["schema"] == ARTICLE


def test_gateways_send_an_output_schema():
    body = Groq("llama-test", api_key="k").payload([], None, output_schema=ARTICLE)

    assert body.to_json()["response_format"]["json_schema"]["schema"] == ARTICLE


async def test_gemini_maps_an_output_schema_to_a_json_response():
    client = make_client({"candidates": [{"content": {"parts": [{"text": "{}"}]}}]})
    provider = Gemini(model="gemini-test", client=client, reasoning_effort="low")

    await provider.agenerate(HELLO, output_schema=ARTICLE)

    config = client.post.await_args.kwargs["json"]["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"] == ARTICLE
    assert "thinkingConfig" in config


async def test_gemini_without_an_output_schema_sends_no_generation_config():
    client = make_client({"candidates": [{"content": {"parts": [{"text": "hi"}]}}]})
    provider = Gemini(model="gemini-test", client=client)

    await provider.agenerate(HELLO)

    assert "generationConfig" not in client.post.await_args.kwargs["json"]


async def test_anthropic_maps_an_output_schema_to_output_config():
    client = make_client({"content": [{"type": "text", "text": "{}"}]})
    provider = Anthropic(model="claude-test", client=client)

    await provider.agenerate(HELLO, output_schema=ARTICLE)

    assert client.post.await_args.kwargs["json"]["output_config"] == {
        "format": {"type": "json_schema", "schema": ARTICLE}
    }


async def test_anthropic_without_an_output_schema_sends_no_output_config():
    client = make_client({"content": [{"type": "text", "text": "hi"}]})
    provider = Anthropic(model="claude-test", client=client)

    await provider.agenerate(HELLO)

    assert "output_config" not in client.post.await_args.kwargs["json"]
