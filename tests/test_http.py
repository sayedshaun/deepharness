import asyncio
import http.server
import threading
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from deepharness.errors import ConfigurationError, ProviderError
from deepharness.http import DEFAULT_TIMEOUT, HTTPClient

_real_sleep = asyncio.sleep
"""Bound before the autouse fixture replaces asyncio.sleep: a test about
requests overlapping needs the event loop to actually yield."""


@pytest.fixture(autouse=True)
def _no_real_sleep(monkeypatch):
    monkeypatch.setattr("deepharness.http.asyncio.sleep", AsyncMock())
    monkeypatch.setattr("deepharness.http.time.sleep", MagicMock())


def make_response(status_code, headers=None):
    response = MagicMock()
    response.status_code = status_code
    response.headers = headers or {}
    response.raise_for_status = MagicMock(
        side_effect=(
            httpx.HTTPStatusError("error", request=MagicMock(), response=response)
            if status_code >= 400
            else None
        )
    )
    return response


async def test_post_retries_on_429_then_succeeds():
    ok_response = make_response(200)
    rate_limited = make_response(429)
    client = AsyncMock()
    client.post = AsyncMock(side_effect=[rate_limited, ok_response])

    http = HTTPClient("https://example.com", client=client)
    response = await http.post("/thing")

    assert response is ok_response
    assert client.post.await_count == 2


async def test_post_raises_after_exhausting_retries():
    client = AsyncMock()
    client.post = AsyncMock(return_value=make_response(500))

    http = HTTPClient("https://example.com", client=client)

    with pytest.raises(ProviderError):
        await http.post("/thing")

    assert client.post.await_count == 4  # initial attempt + 3 retries


async def test_post_does_not_retry_on_non_retryable_error():
    client = AsyncMock()
    client.post = AsyncMock(return_value=make_response(400))

    http = HTTPClient("https://example.com", client=client)

    with pytest.raises(ProviderError):
        await http.post("/thing")

    assert client.post.await_count == 1


async def test_post_honors_retry_after_header(monkeypatch):
    ok_response = make_response(200)
    rate_limited = make_response(429, headers={"retry-after": "2.5"})
    client = AsyncMock()
    client.post = AsyncMock(side_effect=[rate_limited, ok_response])
    sleep_mock = AsyncMock()
    monkeypatch.setattr("deepharness.http.asyncio.sleep", sleep_mock)

    http = HTTPClient("https://example.com", client=client)
    await http.post("/thing")

    sleep_mock.assert_awaited_once_with(2.5)


def test_post_sync_retries_on_429_then_succeeds():
    ok_response = make_response(200)
    rate_limited = make_response(429)
    client = MagicMock()
    client.post = MagicMock(side_effect=[rate_limited, ok_response])

    http = HTTPClient("https://example.com", sync_client=client, client=AsyncMock())
    response = http.post_sync("/thing")

    assert response is ok_response
    assert client.post.call_count == 2


def test_clients_get_a_timeout_long_enough_for_a_completion():
    http = HTTPClient("https://example.com")

    assert http._sync().timeout == DEFAULT_TIMEOUT
    assert DEFAULT_TIMEOUT.read is not None and DEFAULT_TIMEOUT.read > 60


def test_explicit_timeout_is_passed_through():
    http = HTTPClient("https://example.com", timeout=12.0)

    assert http._sync().timeout == httpx.Timeout(12.0)


async def test_post_retries_transport_errors_then_succeeds():
    ok_response = make_response(200)
    client = AsyncMock()
    client.post = AsyncMock(
        side_effect=[httpx.ConnectError("no route"), ok_response],
    )

    http = HTTPClient("https://example.com", client=client)
    response = await http.post("/thing")

    assert response is ok_response
    assert client.post.await_count == 2


async def test_post_reports_a_transport_error_as_a_provider_error():
    client = AsyncMock()
    client.post = AsyncMock(side_effect=httpx.ConnectTimeout("too slow"))

    http = HTTPClient("https://example.com", client=client)

    with pytest.raises(ProviderError, match="request to /thing failed"):
        await http.post("/thing")

    assert client.post.await_count == 4


def test_post_sync_reports_a_transport_error_as_a_provider_error():
    client = MagicMock()
    client.post = MagicMock(side_effect=httpx.ReadTimeout("too slow"))

    http = HTTPClient("https://example.com", sync_client=client, client=AsyncMock())

    with pytest.raises(ProviderError, match="request to /thing failed"):
        http.post_sync("/thing")


async def test_retry_after_is_capped(monkeypatch):
    ok_response = make_response(200)
    rate_limited = make_response(429, headers={"retry-after": "3600"})
    client = AsyncMock()
    client.post = AsyncMock(side_effect=[rate_limited, ok_response])
    sleep_mock = AsyncMock()
    monkeypatch.setattr("deepharness.http.asyncio.sleep", sleep_mock)

    http = HTTPClient("https://example.com", client=client)
    await http.post("/thing")

    sleep_mock.assert_awaited_once_with(30.0)


async def test_aclose_releases_both_pools_it_created():
    http = HTTPClient("https://example.com")
    client = http._async_client()
    sync_client = http._sync()

    await http.aclose()

    assert client.is_closed
    assert sync_client.is_closed


async def test_aclose_leaves_a_callers_clients_open():
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200))
    )
    sync_client = httpx.Client()

    http = HTTPClient("https://example.com", client=client, sync_client=sync_client)
    await http.aclose()

    assert not sync_client.is_closed
    response = await client.get("https://example.com/still-usable")
    assert response.status_code == 200
    await client.aclose()
    sync_client.close()


async def test_async_use_opens_no_sync_client():
    http = HTTPClient(
        "https://example.com",
        client=httpx.AsyncClient(
            base_url="https://example.com",
            transport=httpx.MockTransport(lambda request: httpx.Response(200)),
        ),
    )

    await http.post("/thing")
    await http.aclose()

    assert http._sync_client is None


def test_close_leaves_a_callers_sync_client_open():
    sync_client = httpx.Client()

    HTTPClient("https://example.com", sync_client=sync_client).close()

    assert not sync_client.is_closed
    sync_client.close()


def _peak_counter():
    """A transport that records how many requests were ever in flight at once."""
    state = {"now": 0, "peak": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await _real_sleep(0.01)
        state["now"] -= 1
        return httpx.Response(200, json={"ok": True})

    return state, httpx.MockTransport(handler)


def _client(transport, **kwargs):
    return HTTPClient(
        "http://test",
        client=httpx.AsyncClient(base_url="http://test", transport=transport),
        **kwargs,
    )


async def test_a_concurrency_cap_holds_requests_in_flight():
    """A fan-out of agents must not open more sockets than the cap allows."""
    state, transport = _peak_counter()
    client = _client(transport, max_concurrency=2)

    await asyncio.gather(*(client.post("/x") for _ in range(6)))

    assert state["peak"] == 2


async def test_requests_are_uncapped_by_default():
    state, transport = _peak_counter()
    client = _client(transport)

    await asyncio.gather(*(client.post("/x") for _ in range(4)))

    assert state["peak"] == 4


def test_a_meaningless_cap_is_refused():
    with pytest.raises(ConfigurationError):
        HTTPClient("http://test", max_concurrency=0)


def test_a_capped_client_survives_a_second_event_loop():
    """A contended asyncio primitive binds to its loop; the cap must not."""
    state, transport = _peak_counter()
    client = _client(transport, max_concurrency=2)

    async def four():
        await asyncio.gather(*(client.post("/x") for _ in range(4)))

    asyncio.run(four())
    asyncio.run(four())  # a provider outliving one asyncio.run() is normal

    assert state["peak"] == 2


def test_a_client_survives_a_second_asyncio_run():
    """A keep-alive connection from the first loop must not be reused in the next."""

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = HTTPClient(f"http://127.0.0.1:{server.server_port}")
        for _ in range(2):
            response = asyncio.run(client.post("/", json={}))
            assert response.text == "ok"
    finally:
        server.shutdown()


async def test_a_retry_is_logged_without_the_query_string(caplog):
    client = AsyncMock()
    client.post = AsyncMock(side_effect=[make_response(429), make_response(200)])
    http = HTTPClient("https://example.com", client=client)

    with caplog.at_level("WARNING", logger="deepharness"):
        await http.post("/thing?key=secret")

    [record] = caplog.records
    assert record.name == "deepharness.http"
    assert "HTTP 429" in record.getMessage()
    assert "/thing" in record.getMessage()
    assert "secret" not in record.getMessage()


async def test_the_library_installs_no_handler_that_prints():
    import logging

    import deepharness  # noqa: F401 - importing installs the NullHandler

    handlers = logging.getLogger("deepharness").handlers
    assert handlers and all(isinstance(h, logging.NullHandler) for h in handlers)
