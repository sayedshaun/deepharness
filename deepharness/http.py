from __future__ import annotations

import asyncio
import logging
import time
import weakref
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager, nullcontext
from typing import Any

import httpx

from .errors import ConfigurationError, ProviderError

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_MAX_RETRIES = 3
_MAX_ATTEMPTS = _MAX_RETRIES + 1
_BASE_DELAY_SECONDS = 1.0
_MAX_DELAY_SECONDS = 30.0

DEFAULT_TIMEOUT = httpx.Timeout(600.0, connect=10.0)
"""httpx defaults to five seconds for every phase, which a completion routinely
exceeds - a long generation is a working request, not a stalled one. Connecting
is the one phase that should still fail fast."""


def _raise_for_status(response: httpx.Response) -> None:
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise ProviderError(str(exc)) from exc


def _retry_delay(attempt: int, response: httpx.Response | None = None) -> float:
    """How long to wait before the next attempt, capped.

    Retry-After is honored when the server sends one, but a rate limiter asking
    for an hour is not something a library should silently sleep through.
    """
    if response is not None:
        retry_after = response.headers.get("retry-after")
        if retry_after is not None:
            try:
                return min(float(retry_after), _MAX_DELAY_SECONDS)
            except ValueError:
                pass
    return min(_BASE_DELAY_SECONDS * (2**attempt), _MAX_DELAY_SECONDS)


def _log_retry(url: str, attempt: int, delay: float, reason: str) -> None:
    """Say a request is being retried, which is otherwise invisible: a run slowed
    by backoff looks exactly like a slow model.

    The query string is dropped so a credential passed there never reaches a log.
    """
    logger.warning(
        "retrying %s in %.1fs (attempt %d of %d): %s",
        url.split("?", 1)[0],
        delay,
        attempt + 2,
        _MAX_ATTEMPTS,
        reason,
    )


def _transport_failure(url: str, exc: httpx.TransportError) -> ProviderError:
    """A connection-level failure as a ProviderError, so callers never catch httpx."""
    return ProviderError(f"request to {url} failed: {exc!r}")


class HTTPClient:
    """Pairs an async and sync httpx client for one base URL.

    Centralizes client construction and request/stream mechanics so the rest of
    the library never imports or calls httpx directly. It lives here rather than
    under providers/ because it is not provider-specific: tools/ reaches for the
    same retries and timeouts when it calls an API of its own. Requests are retried with
    exponential backoff on transient failures - 429 rate limits, 5xx server
    errors, and connection-level errors - honoring a Retry-After header when the
    server sends one. Whatever still fails after the last attempt surfaces as a
    ProviderError, so a caller has one exception type to handle rather than two.

    A client passed as client= or sync_client= belongs to the caller, who may
    share it with other providers or their own code: closing this object leaves
    it open, and the caller closes it when they are done with it.
    """

    __slots__ = (
        "_client",
        "_clients",
        "_config",
        "_gates",
        "_max_concurrency",
        "_owns_sync_client",
        "_sync_client",
    )

    def __init__(
        self,
        base_url: str,
        headers: dict[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
        sync_client: httpx.Client | None = None,
        timeout: httpx.Timeout | float | None = None,
        max_concurrency: int | None = None,
    ):
        self._config: dict[str, Any] = {
            "base_url": base_url,
            "headers": headers,
            "timeout": timeout or DEFAULT_TIMEOUT,
        }
        self._client = client
        # One async client per event loop, for the same reason as the gates
        # below: its pooled connections belong to the loop that opened them, so
        # a second asyncio.run() reusing them fails with "Event loop is closed".
        self._clients: dict[asyncio.AbstractEventLoop, httpx.AsyncClient] = {}
        # Made on first use, so a caller who only awaits never opens a
        # sync pool they would also have to close.
        self._owns_sync_client = sync_client is None
        self._sync_client = sync_client
        if max_concurrency is not None and max_concurrency < 1:
            raise ConfigurationError(
                f"max_concurrency must be at least 1 when set, got {max_concurrency}"
            )
        self._max_concurrency = max_concurrency
        # One semaphore per event loop, made on first use rather than in
        # __init__: a contended asyncio primitive binds to the loop that
        # awaited it and raises in any other, and a provider built at import
        # time routinely outlives a script's first asyncio.run().
        self._gates: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Semaphore
        ] = weakref.WeakKeyDictionary()

    async def aclose(self) -> None:
        """Release the sync pool and the running loop's async pool.

        A pool opened in an earlier, now closed loop cannot be closed from
        this one; its connections died with that loop and it is just dropped.
        A caller's own clients are left open.
        """
        client = self._clients.pop(asyncio.get_running_loop(), None)
        if client is not None:
            await client.aclose()
        self.close()

    def close(self) -> None:
        """Release the sync client's pool.

        Only the sync half: closing the async client needs a running event loop,
        so a caller outside one can still clean up what generate() opened.
        A caller's own sync client is left open.
        """
        if self._owns_sync_client and self._sync_client is not None:
            self._sync_client.close()

    def _sync(self) -> httpx.Client:
        """The sync client, made on the first sync request."""
        if self._sync_client is None:
            self._sync_client = httpx.Client(**self._config)
        return self._sync_client

    def _async_client(self) -> httpx.AsyncClient:
        """The async client for the running loop; a caller's own is used as given."""
        if self._client is not None:
            return self._client
        loop = asyncio.get_running_loop()
        client = self._clients.get(loop)
        if client is None:
            self._clients = {
                other: kept
                for other, kept in self._clients.items()
                if not other.is_closed()
            }
            client = self._clients[loop] = httpx.AsyncClient(**self._config)
        return client

    def _gate(self) -> Any:
        """The concurrency gate for the running loop, or a no-op when uncapped.

        In-flight requests are what a rate limiter counts, so the gate is held
        across retries and for a stream's whole body - releasing it early would
        let the cap be exceeded by exactly the requests already backing off.
        """
        if self._max_concurrency is None:
            return nullcontext()
        loop = asyncio.get_running_loop()
        gate = self._gates.get(loop)
        if gate is None:
            gate = asyncio.Semaphore(self._max_concurrency)
            self._gates[loop] = gate
        return gate

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        async with self._gate():
            return await self._post(url, **kwargs)

    async def _post(self, url: str, **kwargs: Any) -> httpx.Response:
        for attempt in range(_MAX_ATTEMPTS):
            try:
                response = await self._async_client().post(url, **kwargs)
            except httpx.TransportError as exc:
                if attempt == _MAX_RETRIES:
                    raise _transport_failure(url, exc) from exc
                delay = _retry_delay(attempt)
                _log_retry(url, attempt, delay, type(exc).__name__)
                await asyncio.sleep(delay)
                continue
            if (
                response.status_code not in _RETRYABLE_STATUS_CODES
                or attempt == _MAX_RETRIES
            ):
                _raise_for_status(response)
                return response
            delay = _retry_delay(attempt, response)
            _log_retry(url, attempt, delay, f"HTTP {response.status_code}")
            await asyncio.sleep(delay)
        raise AssertionError("unreachable: last attempt always returns or raises")

    def post_sync(self, url: str, **kwargs: Any) -> httpx.Response:
        for attempt in range(_MAX_ATTEMPTS):
            try:
                response = self._sync().post(url, **kwargs)
            except httpx.TransportError as exc:
                if attempt == _MAX_RETRIES:
                    raise _transport_failure(url, exc) from exc
                delay = _retry_delay(attempt)
                _log_retry(url, attempt, delay, type(exc).__name__)
                time.sleep(delay)
                continue
            if (
                response.status_code not in _RETRYABLE_STATUS_CODES
                or attempt == _MAX_RETRIES
            ):
                _raise_for_status(response)
                return response
            delay = _retry_delay(attempt, response)
            _log_retry(url, attempt, delay, f"HTTP {response.status_code}")
            time.sleep(delay)
        raise AssertionError("unreachable: last attempt always returns or raises")

    @asynccontextmanager
    async def stream(
        self, method: str, url: str, **kwargs: Any
    ) -> AsyncGenerator[httpx.Response]:
        async with self._gate(), self._stream(method, url, **kwargs) as response:
            yield response

    @asynccontextmanager
    async def _stream(
        self, method: str, url: str, **kwargs: Any
    ) -> AsyncGenerator[httpx.Response]:
        started = False
        for attempt in range(_MAX_ATTEMPTS):
            delay = None
            try:
                async with self._async_client().stream(
                    method, url, **kwargs
                ) as response:
                    if (
                        response.status_code in _RETRYABLE_STATUS_CODES
                        and attempt < _MAX_RETRIES
                    ):
                        delay = _retry_delay(attempt, response)
                        reason = f"HTTP {response.status_code}"
                    else:
                        _raise_for_status(response)
                        started = True
                        yield response
                        return
            except httpx.TransportError as exc:
                # A stream that breaks mid-body is not retried: its deltas are
                # already with the caller, and starting over would repeat them.
                if started or attempt == _MAX_RETRIES:
                    raise _transport_failure(url, exc) from exc
                delay = _retry_delay(attempt)
                reason = type(exc).__name__

            _log_retry(url, attempt, delay, reason)
            await asyncio.sleep(delay)

    @contextmanager
    def stream_sync(
        self, method: str, url: str, **kwargs: Any
    ) -> Generator[httpx.Response]:
        started = False
        for attempt in range(_MAX_ATTEMPTS):
            delay = None
            try:
                with self._sync().stream(method, url, **kwargs) as response:
                    if (
                        response.status_code in _RETRYABLE_STATUS_CODES
                        and attempt < _MAX_RETRIES
                    ):
                        delay = _retry_delay(attempt, response)
                        reason = f"HTTP {response.status_code}"
                    else:
                        _raise_for_status(response)
                        started = True
                        yield response
                        return
            except httpx.TransportError as exc:
                if started or attempt == _MAX_RETRIES:
                    raise _transport_failure(url, exc) from exc
                delay = _retry_delay(attempt)
                reason = type(exc).__name__

            _log_retry(url, attempt, delay, reason)
            time.sleep(delay)
