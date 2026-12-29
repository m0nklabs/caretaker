"""Optional per-app MCP-request observer (thin HTTP reverse proxy, caretaker#108 3a).

The observer is a timestamp recorder in front of an app's MCP-over-HTTP
endpoint: every proxied request renews that app's activity lease with source
``"observer"`` **before** it is forwarded, except caretaker's own readiness
probe (identified by ``X-Caretaker-Probe`` carrying caretaker's per-process
random token) which is forwarded without renewal. It never parses, inspects,
captures or logs request/response bodies.

Design limits (deliberate for slice 3a):

* **HTTP only.** WebSocket/HTTP Upgrade requests are not proxied and get a
  typed ``426`` flat JSON response (``app_observer_upgrade_not_supported``).
  MCP-over-HTTP apps (streamable HTTP / SSE) are the target; the Blender bridge
  still needs verification before it can be put behind this listener.
* **No protocol knowledge.** Streaming request and response bodies are passed
  through incrementally (SSE included) with a bounded upload buffer; upstream
  status and end-to-end headers
  are preserved, hop-by-hop headers (and headers named by ``Connection``) are
  dropped, and ``Host`` is rewritten to the upstream host. ``Authorization`` and
  other client headers pass through unchanged.
* **No env proxies, no redirects.** The upstream client sets ``trust_env=False``
  and ``follow_redirects=False`` so environment proxy variables cannot divert a
  loopback request and a redirect is returned to the caller, not followed.
* **Bind failures are non-fatal.** A listener that cannot be bound is logged and
  reported as a typed error in ``GET /apps/status``; caretaker keeps serving.
* **Renewal is conservative at request entry.** A proxied request renews before
  the upstream send; a readiness probe and an upgrade refused with 426 never
  renew. A client that disconnects after its request reached the observer may
  still have renewed the lease: counting it as activity protects in-flight work
  and never causes an eviction. The disconnect still cancels the upstream send
  and closes an in-flight upstream response stream.

The module is transport-generic: it does not import :mod:`caretaker.apps`. The
caller supplies the renewal callback, the readiness marker and the app id, so
the observer stays a thin, independently testable ASGI app.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import socket
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
import uvicorn

logger = logging.getLogger("caretaker.apps_observer")

# RFC 7230 hop-by-hop headers (lowercase bytes for ASGI header lists).
_HOP_BY_HOP_HEADERS = frozenset(
    {
        b"connection",
        b"keep-alive",
        b"proxy-authenticate",
        b"proxy-authorization",
        b"te",
        b"trailers",
        b"transfer-encoding",
        b"upgrade",
    }
)

_UPSTREAM_CONNECT_TIMEOUT_S = 5.0
#: Request uploads are queued without blocking so ``http.disconnect`` is always
#: observed; the queued bytes are capped here and exceeding it aborts the upload
#: with a typed 413 instead of buffering without bound.
_REQUEST_BODY_BUFFER_MAX_BYTES = 64 * 1024 * 1024
_SHUTDOWN_TIMEOUT_S = 5.0
#: Per-listener uvicorn graceful-shutdown cap: an open stream is cancelled at
#: this bound instead of waiting indefinitely for uvicorn's default (none).
_GRACEFUL_SHUTDOWN_TIMEOUT_S = 1.0
_LISTEN_BACKLOG = 2048
_JSON_CONTENT_TYPE = b"application/json"

_WEBSOCKET_UNSUPPORTED_CODE = "app_observer_upgrade_not_supported"
_UPSTREAM_ERROR_CODE = "app_observer_upstream_error"
_REQUEST_BODY_TOO_LARGE_CODE = "app_observer_request_body_too_large"


def _error(code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"error": code, "message": message, **extra}


def _header_value(headers: list[tuple[bytes, bytes]], name: bytes) -> bytes | None:
    lowered = name.lower()
    for key, value in headers:
        if key.lower() == lowered:
            return value
    return None


def _filter_headers(
    headers: list[tuple[bytes, bytes]],
    *,
    blocked: frozenset[bytes] = _HOP_BY_HOP_HEADERS,
) -> list[tuple[bytes, bytes]]:
    """Drop hop-by-hop headers plus every header named by ``Connection``."""
    drop = set(blocked)
    for key, value in headers:
        if key.lower() == b"connection":
            for token in value.split(b","):
                token = token.strip().lower()
                if token:
                    drop.add(token)
    return [(key.lower(), value) for key, value in headers if key.lower() not in drop]


def _is_readiness_probe(
    headers: list[tuple[bytes, bytes]],
    header_name: str,
    header_value: str,
) -> bool:
    raw = _header_value(headers, header_name.lower().encode("latin-1"))
    if raw is None:
        return False
    try:
        decoded = raw.decode("latin-1").strip()
    except UnicodeDecodeError:  # pragma: no cover - latin-1 decodes every byte
        return False
    # Exact match: the value is a per-process random token shared only by
    # caretaker's readiness probe and its observer, never a public literal.
    return decoded == header_value.strip()


def _upstream_host(upstream_url: str) -> str:
    """The ``Host`` header value for the upstream (host[:port], no userinfo)."""
    parts = urlsplit(upstream_url)
    netloc = parts.netloc.rsplit("@", 1)[-1]
    return netloc


def _target_url(upstream_url: str, scope: dict[str, Any]) -> str:
    """Combine the configured upstream base with the incoming path and query."""
    parts = urlsplit(upstream_url)
    raw_path = scope.get("raw_path")
    if raw_path:
        incoming = raw_path.decode("latin-1")
    else:
        incoming = scope.get("path") or "/"
    if not incoming.startswith("/"):
        incoming = "/" + incoming
    base_path = parts.path.rstrip("/")
    target_path = base_path + incoming
    if not target_path.startswith("/"):
        target_path = "/" + target_path
    query_bytes = scope.get("query_string") or b""
    incoming_query = query_bytes.decode("latin-1") if isinstance(query_bytes, bytes) else str(query_bytes)
    if parts.query and incoming_query:
        query = f"{parts.query}&{incoming_query}"
    else:
        query = incoming_query or parts.query
    return urlunsplit((parts.scheme, parts.netloc, target_path, query, ""))


class _RequestBody:
    """Pump the ASGI request body and watch for disconnect without blocking."""

    def __init__(self, receive: Callable[[], Awaitable[dict[str, Any]]], *, queue_body: bool) -> None:
        self._receive = receive
        self._queue_body = queue_body
        # Unbounded queue: a bounded queue used to block the pump on ``put``, so
        # a stalled upstream hid an ``http.disconnect`` forever. Queued bytes
        # are capped separately in ``_pump``.
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._queued_bytes = 0
        self.disconnected = asyncio.Event()
        # Set on disconnect OR upload overflow; wakes the upstream send race.
        self.stopped = asyncio.Event()
        self.overflowed = False
        self._task: asyncio.Task[None] | None = None
        self._ended = False

    def start(self) -> None:
        self._task = asyncio.create_task(self._pump())

    async def _pump(self) -> None:
        try:
            while True:
                message = await self._receive()
                message_type = message.get("type")
                if message_type == "http.request":
                    body = message.get("body", b"")
                    if self._queue_body and body:
                        if self._queued_bytes + len(body) > _REQUEST_BODY_BUFFER_MAX_BYTES:
                            logger.warning(
                                "apps observer: request upload exceeded %s bytes; "
                                "aborting the upload",
                                _REQUEST_BODY_BUFFER_MAX_BYTES,
                            )
                            self.overflowed = True
                            self._finish_body()
                            self.stopped.set()
                            return
                        self._queued_bytes += len(body)
                        self._queue.put_nowait(body)
                    if not message.get("more_body", False) and self._queue_body and not self._ended:
                        self._finish_body()
                        # Keep listening: a later http.disconnect must wake the
                        # upstream wait; the end marker already told the body
                        # generator the request body is complete.
                elif message_type == "http.disconnect":
                    self.disconnected.set()
                    self._finish_body()
                    self.stopped.set()
                    return
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a broken receive ends the body
            logger.debug(
                "apps observer: request body pump stopped (%s)", type(exc).__name__
            )
            self.disconnected.set()
            self._finish_body()
            self.stopped.set()

    def _finish_body(self) -> None:
        """End the body generator once (idempotent)."""
        if self._queue_body and not self._ended:
            self._ended = True
            self._queue.put_nowait(None)

    async def chunks(self) -> AsyncIterator[bytes]:
        while True:
            chunk = await self._queue.get()
            if chunk is None:
                return
            self._queued_bytes = max(0, self._queued_bytes - len(chunk))
            yield chunk

    async def aclose(self) -> None:
        task = self._task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        self._task = None


async def _next_response_chunk(
    stream_iter: AsyncIterator[bytes], disconnected: asyncio.Event
) -> tuple[bool, bytes | None]:
    """Race the next raw upstream chunk against the client-disconnect event.

    Returns ``(True, None)`` when the client is gone, or ``(False, None)`` at
    end-of-stream. Both candidate tasks are cancelled and drained on every exit
    so a cancel of this coroutine cannot leave a pending ``__anext__`` behind.
    """
    chunk_task = asyncio.create_task(stream_iter.__anext__())
    stop_task = asyncio.create_task(disconnected.wait())
    try:
        done, _pending = await asyncio.wait(
            {chunk_task, stop_task}, return_when=asyncio.FIRST_COMPLETED
        )
        if stop_task in done:
            return True, None
        try:
            return False, chunk_task.result()
        except StopAsyncIteration:
            return False, None
    finally:
        for task in (chunk_task, stop_task):
            if not task.done():
                task.cancel()
            with contextlib.suppress(BaseException):
                await task


class AppObserver:
    """ASGI HTTP reverse proxy for one app; renews the lease before forwarding."""

    def __init__(
        self,
        *,
        app_id: str,
        upstream_url: str,
        renew: Callable[[str], Awaitable[None]],
        readiness_header: str,
        readiness_value: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._app_id = app_id
        self._upstream_url = upstream_url
        self._renew = renew
        self._readiness_header = readiness_header
        self._readiness_value = readiness_value
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        kwargs: dict[str, Any] = {
            "trust_env": False,
            "follow_redirects": False,
            "timeout": httpx.Timeout(
                _UPSTREAM_CONNECT_TIMEOUT_S, read=None, write=None, pool=None
            ),
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        client = httpx.AsyncClient(**kwargs)
        # A transparent proxy forwards the client's headers, not httpx defaults
        # (Accept-Encoding/User-Agent/Connection would otherwise be injected).
        client.headers.clear()
        return client

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        scope_type = scope.get("type")
        if scope_type == "http":
            await self._handle_http(scope, receive, send)
        elif scope_type == "websocket":
            await self._reject_upgrade(send, scope)
        # lifespan and unknown scope types are intentionally ignored.

    async def _send_json(
        self,
        send: Callable[[dict[str, Any]], Awaitable[None]],
        status_code: int,
        body: dict[str, Any],
    ) -> None:
        payload = json.dumps(body).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", _JSON_CONTENT_TYPE),
                    (b"content-length", str(len(payload)).encode("ascii")),
                ],
            }
        )
        await send(
            {"type": "http.response.body", "body": payload, "more_body": False}
        )

    async def _send_body_too_large(
        self, send: Callable[[dict[str, Any]], Awaitable[None]]
    ) -> None:
        await self._send_json(
            send,
            413,
            {
                "error": _REQUEST_BODY_TOO_LARGE_CODE,
                "message": "request body exceeded the observer's buffered upload limit",
                "app": self._app_id,
            },
        )

    async def _reject_upgrade(
        self,
        send: Callable[[dict[str, Any]], Awaitable[None]],
        scope: dict[str, Any] | None = None,
    ) -> None:
        body = {
            "error": _WEBSOCKET_UNSUPPORTED_CODE,
            "message": "the app observer proxies HTTP only; WebSocket/Upgrade "
            "requests are not supported",
            "app": self._app_id,
        }
        payload = json.dumps(body).encode()
        extensions = (scope or {}).get("extensions") or {}
        if scope is not None and scope.get("type") == "websocket":
            # A websocket scope is only produced by a server that negotiated an
            # upgrade; uvicorn exposes a denial response extension. Without it,
            # close the handshake instead of accepting/proxying it.
            if "websocket.http.response" in extensions:
                await send(
                    {
                        "type": "websocket.http.response.start",
                        "status": 426,
                        "headers": [
                            (b"content-type", _JSON_CONTENT_TYPE),
                            (b"content-length", str(len(payload)).encode("ascii")),
                        ],
                    }
                )
                await send(
                    {
                        "type": "websocket.http.response.body",
                        "body": payload,
                        "more_body": False,
                    }
                )
            else:
                await send(
                    {
                        "type": "websocket.close",
                        "code": 1008,
                        "reason": _WEBSOCKET_UNSUPPORTED_CODE,
                    }
                )
            return
        await self._send_json(send, 426, body)

    async def _handle_http(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        headers = list(scope.get("headers") or [])
        upgrade = _header_value(headers, b"upgrade")
        if upgrade is not None and upgrade.strip():
            await self._reject_upgrade(send)
            return

        if not _is_readiness_probe(
            headers, self._readiness_header, self._readiness_value
        ):
            try:
                # Renew BEFORE forwarding: a request is activity the moment the
                # agent sends it, and a slow/refused upstream must not lose it.
                await self._renew(self._app_id)
            except Exception as exc:  # noqa: BLE001 - never block app traffic
                logger.warning(
                    "apps observer: lease renewal failed for %s (%s)",
                    self._app_id,
                    type(exc).__name__,
                )

        content_length = _header_value(headers, b"content-length")
        transfer_encoding = _header_value(headers, b"transfer-encoding")
        has_body = bool(
            (content_length is not None and content_length.strip() not in (b"", b"0"))
            or (transfer_encoding is not None and transfer_encoding.strip())
        )
        body = _RequestBody(receive, queue_body=has_body)
        body.start()
        client = self._client()
        response: httpx.Response | None = None
        send_task: asyncio.Task[httpx.Response] | None = None
        stop_task: asyncio.Task[bool] | None = None
        started = False
        try:
            target_url = _target_url(self._upstream_url, scope)
            upstream_headers = [
                (key, value)
                for key, value in _filter_headers(headers)
                if key != b"host"
            ]
            upstream_headers.append(
                (b"host", _upstream_host(self._upstream_url).encode("latin-1"))
            )
            request_headers = [
                (key.decode("latin-1"), value.decode("latin-1"))
                for key, value in upstream_headers
            ]
            content: Any = body.chunks() if has_body else b""
            request = client.build_request(
                scope.get("method", "GET"),
                target_url,
                headers=request_headers,
                content=content,
            )
            send_task = asyncio.create_task(client.send(request, stream=True))
            stop_task = asyncio.create_task(body.stopped.wait())
            done, _pending = await asyncio.wait(
                {send_task, stop_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if send_task not in done:
                # The client went away before the upstream answered: cancel the
                # upstream send; the finally block closes the client/stream.
                send_task.cancel()
                with contextlib.suppress(BaseException):
                    await send_task
                if body.overflowed and not body.disconnected.is_set():
                    with contextlib.suppress(Exception):
                        await self._send_body_too_large(send)
                return
            try:
                response = send_task.result()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - typed 502, no internals
                if body.overflowed and not body.disconnected.is_set():
                    with contextlib.suppress(Exception):
                        await self._send_body_too_large(send)
                    return
                if body.disconnected.is_set():
                    return
                logger.warning(
                    "apps observer: upstream request failed for %s (%s)",
                    self._app_id,
                    type(exc).__name__,
                )
                with contextlib.suppress(Exception):
                    await self._send_json(
                        send,
                        502,
                        {
                            "error": _UPSTREAM_ERROR_CODE,
                            "message": "upstream request failed",
                            "app": self._app_id,
                        },
                    )
                return
            if body.overflowed and not body.disconnected.is_set():
                with contextlib.suppress(Exception):
                    await self._send_body_too_large(send)
                return
            if body.disconnected.is_set():
                return

            response_headers = _filter_headers(
                [(key.lower(), value) for key, value in response.headers.raw]
            )
            await send(
                {
                    "type": "http.response.start",
                    "status": response.status_code,
                    "headers": response_headers,
                }
            )
            started = True
            raw_stream = response.aiter_raw()
            stream_iter = raw_stream.__aiter__()
            try:
                while True:
                    disconnected, chunk = await _next_response_chunk(
                        stream_iter, body.disconnected
                    )
                    if disconnected or chunk is None:
                        break
                    if chunk:
                        await send(
                            {
                                "type": "http.response.body",
                                "body": chunk,
                                "more_body": True,
                            }
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - client gone or upstream broke
                logger.warning(
                    "apps observer: response stream ended for %s (%s)",
                    self._app_id,
                    type(exc).__name__,
                )
            finally:
                # Close the upstream byte iterator too: on a client disconnect
                # (the next-chunk race or send raising) the loop exits before
                # the upstream finishes, and a generator-backed stream must run
                # its finally immediately rather than whenever it is
                # garbage-collected.
                with contextlib.suppress(Exception):
                    await raw_stream.aclose()
            with contextlib.suppress(Exception):
                await send(
                    {"type": "http.response.body", "body": b"", "more_body": False}
                )
            started = False
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - never crash the observer loop
            logger.warning(
                "apps observer: proxy request failed for %s (%s)",
                self._app_id,
                type(exc).__name__,
            )
            if not started:
                with contextlib.suppress(Exception):
                    await self._send_json(
                        send,
                        502,
                        {
                            "error": _UPSTREAM_ERROR_CODE,
                            "message": "upstream request failed",
                            "app": self._app_id,
                        },
                    )
        finally:
            if stop_task is not None and not stop_task.done():
                stop_task.cancel()
                with contextlib.suppress(BaseException):
                    await stop_task
            if send_task is not None and not send_task.done():
                send_task.cancel()
                with contextlib.suppress(BaseException):
                    await send_task
            if response is not None:
                with contextlib.suppress(Exception):
                    await response.aclose()
            with contextlib.suppress(Exception):
                await client.aclose()
            await body.aclose()


def build_observer_app(
    *,
    app_id: str,
    upstream_url: str,
    renew: Callable[[str], Awaitable[None]],
    readiness_header: str,
    readiness_value: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AppObserver:
    """Create the testable ASGI observer for one app."""
    return AppObserver(
        app_id=app_id,
        upstream_url=upstream_url,
        renew=renew,
        readiness_header=readiness_header,
        readiness_value=readiness_value,
        transport=transport,
    )


def _bind_socket(host: str, port: int) -> socket.socket:
    """Bind and listen on the configured loopback/Host address.

    Kept separate (and monkeypatchable in tests) so a bind failure is caught by
    :class:`ObserverManager` and reported instead of escaping into startup.
    """
    infos = socket.getaddrinfo(
        host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
    )
    last_error: OSError | None = None
    for family, socktype, proto, _canonname, sockaddr in infos:
        sock = socket.socket(family, socktype, proto)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(sockaddr)
            sock.listen(_LISTEN_BACKLOG)
            sock.setblocking(False)
            return sock
        except OSError as exc:
            last_error = exc
            sock.close()
    raise last_error or OSError("no address to bind")


class _NoSignalServer(uvicorn.Server):
    """Uvicorn server that never installs process signal handlers.

    The observer shares caretaker's event loop and process; uvicorn's signal
    capture would otherwise overwrite caretaker's SIGINT/SIGTERM handlers for
    the observer's whole lifetime.
    """

    @contextlib.contextmanager
    def capture_signals(self):  # type: ignore[override]
        yield


def _start_observer_server(
    asgi_app: Any, sock: socket.socket, *, host: str, port: int
) -> tuple[asyncio.Task[None], uvicorn.Server]:
    """Start a uvicorn server on an already-bound socket; return (task, server)."""
    config = uvicorn.Config(
        asgi_app,
        host=host,
        port=port,
        log_config=None,
        log_level="warning",
        access_log=False,
        lifespan="off",
        ws="none",
        server_header=False,
        date_header=False,
        proxy_headers=False,
        timeout_keep_alive=5,
        timeout_graceful_shutdown=_GRACEFUL_SHUTDOWN_TIMEOUT_S,
    )
    server = _NoSignalServer(config)
    task = asyncio.create_task(server.serve(sockets=[sock]))
    return task, server


class ObserverManager:
    """Owns the observer listeners for one caretaker process (start/stop/state)."""

    def __init__(self) -> None:
        self._states: dict[str, dict[str, Any]] = {}

    def state(self, app_id: str) -> dict[str, Any] | None:
        """Public runtime state for ``app_id`` (no socket/server handles)."""
        state = self._states.get(app_id)
        if state is None:
            return None
        return {
            "running": state["running"],
            "error": state["error"],
            "listen_host": state["listen_host"],
            "listen_port": state["listen_port"],
            "upstream_url": state["upstream_url"],
        }

    def _task_done(self, app_id: str, task: asyncio.Task[None]) -> None:
        state = self._states.get(app_id)
        if state is None or state.get("task") is not task:
            return
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.warning(
                "apps observer: listener task for %s exited (%s)",
                app_id,
                type(exc).__name__,
            )
            state["running"] = False
            # uvicorn's serve() does not run shutdown() when startup() raises,
            # so a socket already bound by _bind_socket would stay in LISTEN
            # with no acceptor (and block a rebind) until caretaker exits.
            sock = state.get("socket")
            if sock is not None:
                with contextlib.suppress(Exception):
                    sock.close()
                state["socket"] = None
            state["error"] = _error(
                "observer_task_failed",
                "observer listener task exited unexpectedly: "
                f"{type(exc).__name__}",
                app=app_id,
            )
        elif not (state.get("server") and getattr(state["server"], "should_exit", False)):
            state["running"] = False

    async def start_all(
        self,
        specs: dict[str, dict[str, Any]],
        *,
        renew: Callable[[str], Awaitable[None]],
        readiness_header: str,
        readiness_value: str,
    ) -> None:
        """Start one observer per spec entry; a failed listener never raises."""
        await self.shutdown()
        for app_id, spec in specs.items():
            host = spec["listen_host"]
            port = spec["listen_port"]
            upstream_url = spec["upstream_url"]
            try:
                sock = _bind_socket(host, port)
            except OSError as exc:
                detail = exc.strerror or str(exc) or type(exc).__name__
                error = _error(
                    "observer_bind_failed",
                    f"could not bind observer listener on {host}:{port}: {detail}",
                    app=app_id,
                    listen_host=host,
                    listen_port=port,
                )
                logger.warning("apps observer: %s", error["message"])
                self._states[app_id] = {
                    "running": False,
                    "error": error,
                    "listen_host": host,
                    "listen_port": port,
                    "upstream_url": upstream_url,
                    "socket": None,
                    "task": None,
                    "server": None,
                }
                continue
            try:
                observer_app = build_observer_app(
                    app_id=app_id,
                    upstream_url=upstream_url,
                    renew=renew,
                    readiness_header=readiness_header,
                    readiness_value=readiness_value,
                )
                task, server = _start_observer_server(
                    observer_app, sock, host=host, port=port
                )
            except asyncio.CancelledError:
                raise
            except BaseException as exc:  # noqa: BLE001 - non-fatal, typed error (uvicorn can SystemExit)
                with contextlib.suppress(OSError):
                    sock.close()
                error = _error(
                    "observer_start_failed",
                    f"could not start observer listener on {host}:{port}: "
                    f"{type(exc).__name__}",
                    app=app_id,
                    listen_host=host,
                    listen_port=port,
                )
                logger.warning("apps observer: %s", error["message"])
                self._states[app_id] = {
                    "running": False,
                    "error": error,
                    "listen_host": host,
                    "listen_port": port,
                    "upstream_url": upstream_url,
                    "socket": None,
                    "task": None,
                    "server": None,
                }
                continue
            self._states[app_id] = {
                "running": True,
                "error": None,
                "listen_host": host,
                "listen_port": port,
                "upstream_url": upstream_url,
                "socket": sock,
                "task": task,
                "server": server,
            }
            task.add_done_callback(lambda t, a=app_id: self._task_done(a, t))

    async def _shutdown_one(
        self, app_id: str, state: dict[str, Any]
    ) -> None:
        server = state.get("server")
        task = state.get("task")
        sock = state.get("socket")
        if server is not None:
            with contextlib.suppress(Exception):
                server.should_exit = True
        if task is not None:
            try:
                await asyncio.wait_for(
                    asyncio.shield(task), timeout=_SHUTDOWN_TIMEOUT_S
                )
            except TimeoutError:
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task
            except asyncio.CancelledError:
                if not task.done():
                    task.cancel()
                raise
            except BaseException as exc:  # noqa: BLE001 - shutdown never crashes
                logger.warning(
                    "apps observer: listener for %s did not stop cleanly (%s)",
                    app_id,
                    type(exc).__name__,
                )
        if sock is not None:
            with contextlib.suppress(Exception):
                sock.close()

    async def shutdown(self) -> None:
        """Stop all observer listeners concurrently and clear runtime state."""
        states = list(self._states.items())
        self._states.clear()
        if not states:
            return
        tasks = [
            asyncio.create_task(self._shutdown_one(app_id, state))
            for app_id, state in states
        ]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            with contextlib.suppress(BaseException):
                await asyncio.gather(*tasks, return_exceptions=True)
            raise


#: One manager per caretaker process; the lifespan starts/stops it from the
#: registry snapshot read at startup, and ``/apps/status`` reads its state.
observer_manager = ObserverManager()
