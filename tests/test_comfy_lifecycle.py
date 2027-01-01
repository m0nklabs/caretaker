"""Comfy lifecycle pins — idle-stop + wake proxy (the operator's VRAM spec:
GPU services stop after 5 min of non-use and the caretaker restarts them on
the next request)."""

import asyncio
import contextlib
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time

import httpx
import pytest
from caretaker import comfy as comfy_mod

_REAL_SUBPROCESS_SHELL = asyncio.create_subprocess_shell
_REAL_POPEN = subprocess.Popen
_REAL_OS_KILL = os.kill
_REAL_POSIX_SPAWN = getattr(os, "posix_spawn", None)
_REAL_POSIX_SPAWN_P = getattr(os, "posix_spawnp", None)


@pytest.fixture(autouse=True)
def _fresh_state():
    comfy_mod._last_activity_monotonic = None
    comfy_mod._stop_failures = 0
    comfy_mod._stop_retry_not_before = 0.0
    comfy_mod._idle_holds = 0
    comfy_mod._open_holds.clear()
    comfy_mod._proxy_server = None
    comfy_mod._enabled = False
    comfy_mod._slot_semaphore = None
    comfy_mod._slot_semaphore_size = 0
    comfy_mod._slot_active = 0
    comfy_mod._slot_waiting = 0
    comfy_mod._live_sessions.clear()
    comfy_mod._last_free_mb = None
    comfy_mod._vram_policy_warned = False
    comfy_mod._vram_gate_lock = asyncio.Lock()
    comfy_mod._start_lock = asyncio.Lock()
    comfy_mod._llama_evict_hook = None
    comfy_mod._strata_evict_hook = None
    comfy_mod._last_evict_monotonic = None
    comfy_mod._last_evict_by_engine = {}
    comfy_mod._evict_count = 0
    comfy_mod._evict_task = None
    comfy_mod._evict_running_engine = None
    yield
    comfy_mod._llama_evict_hook = None
    comfy_mod._strata_evict_hook = None
    if comfy_mod._proxy_server is not None:
        comfy_mod._proxy_server.close()
        comfy_mod._proxy_server = None


def _env(monkeypatch, **overrides):
    base = {
        "CARETAKER_COMFY_IDLE_SECONDS": "300",
        "CARETAKER_COMFY_URL": "http://127.0.0.1:8189",
        "CARETAKER_COMFY_START_COMMAND": "echo start",
        "CARETAKER_COMFY_STOP_COMMAND": "echo stop",
        "CARETAKER_COMFY_PROXY_PORT": "0",
    }
    base.update(overrides)
    for key, value in base.items():
        monkeypatch.setenv(key, value)


@pytest.fixture
def proxy_listener(monkeypatch, allow_test_listener):
    """Reserve an ephemeral socket; start_proxy's port=0 means disabled."""
    async def start_proxy():
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        real_start_server = asyncio.start_server

        async def start_server(handler, host, requested_port):
            assert (host, requested_port) == ("127.0.0.1", port)
            server = await real_start_server(handler, sock=sock)
            allow_test_listener(server)
            return server

        monkeypatch.setenv("CARETAKER_COMFY_PROXY_PORT", str(port))
        try:
            with monkeypatch.context() as patch:
                patch.setattr(asyncio, "start_server", start_server)
                await comfy_mod.start_proxy()
        except BaseException:
            sock.close()
            raise
        return port

    return start_proxy


# --- watcher tick ---


@pytest.mark.asyncio
async def test_idle_tick_stops_comfy_after_budget(monkeypatch):
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="5")
    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    stops = []

    async def ok_stop():
        stops.append(1)
        return True

    monkeypatch.setattr(comfy_mod, "stop_comfy", ok_stop)
    comfy_mod._last_activity_monotonic = time.monotonic() - 10  # idle past the budget
    assert await comfy_mod._idle_watcher_tick() == "stopped"
    assert stops == [1]


@pytest.mark.asyncio
async def test_idle_tick_reports_failed_stop(monkeypatch):
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="5")
    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    async def failed_stop():
        return False

    monkeypatch.setattr(comfy_mod, "stop_comfy", failed_stop)
    comfy_mod._last_activity_monotonic = time.monotonic() - 10
    assert await comfy_mod._idle_watcher_tick() == "stop_failed"  # never "stopped"


@pytest.mark.asyncio
async def test_busy_queue_resets_clock(monkeypatch):
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="5")
    async def snap():
        return {"queue_running": [1], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    stops = []
    monkeypatch.setattr(comfy_mod, "stop_comfy", lambda: stops.append(1) or asyncio.sleep(0))
    comfy_mod._last_activity_monotonic = time.monotonic() - 999  # way past
    assert await comfy_mod._idle_watcher_tick() == "busy"
    assert stops == []  # a running job is never stopped
    assert time.monotonic() - comfy_mod._last_activity_monotonic < 5


@pytest.mark.asyncio
async def test_unreachable_comfy_parks_clock(monkeypatch):
    _env(monkeypatch)
    async def snap():
        return None

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    assert await comfy_mod._idle_watcher_tick() == "down"
    assert comfy_mod._last_activity_monotonic is None


@pytest.mark.asyncio
async def test_zero_idle_budget_disables_watch(monkeypatch):
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="0")
    assert await comfy_mod._idle_watcher_tick() == "off"


@pytest.mark.asyncio
async def test_arm_reports_a_missing_stop_command_once(monkeypatch, caplog):
    """caretaker#28: no stop command is a static fact, decided once at arm time.

    Before this pin every idle tick called ``stop_comfy()`` and ``_shell()``
    answered "Comfy stop: no command configured" — ~120 identical warnings per
    hour, forever, on a host where no configuration could ever make the attempt
    succeed. The decision belongs to the arm line; the steady-state journal is
    silent. This pin drives eight ticks and asserts exactly one warning.
    """
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="5", CARETAKER_COMFY_STOP_COMMAND="")

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    attempts = []

    async def never_stop():
        attempts.append(1)
        return False

    monkeypatch.setattr(comfy_mod, "stop_comfy", never_stop)

    async def idle_loop():
        # Pin the decision, not the scheduling: the real loop's own tick could
        # otherwise park the idle clock between the driven ticks below.
        await asyncio.Event().wait()

    monkeypatch.setattr(comfy_mod, "_idle_watcher_loop", idle_loop)
    caplog.set_level(logging.INFO, logger="caretaker.comfy")

    await comfy_mod.init_async()  # arming is the one and only report
    try:
        comfy_mod._last_activity_monotonic = time.monotonic() - 60
        results = [await comfy_mod._idle_watcher_tick() for _ in range(8)]
    finally:
        await comfy_mod.shutdown_async()

    assert results == ["disabled"] * 8
    assert attempts == []  # never attempts a stop it cannot run
    expected_report = (
        "Comfy lifecycle armed without a stop command: idle release disabled "
        "(set CARETAKER_COMFY_STOP_COMMAND to enable it)"
    )
    warnings = [
        record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING
    ]
    assert warnings == [expected_report]
    # The report keeps its context: the ordinary arm line is right beside it.
    assert "Comfy lifecycle armed (idle 5s, proxy 0)" in caplog.text


@pytest.mark.asyncio
async def test_configured_stop_arms_without_a_warning(monkeypatch, caplog):
    """The arm-time warning is about the missing command only — a configured
    lifecycle arms as quietly as it did before caretaker#28."""
    _env(monkeypatch)

    async def idle_loop():
        await asyncio.Event().wait()

    monkeypatch.setattr(comfy_mod, "_idle_watcher_loop", idle_loop)
    caplog.set_level(logging.INFO, logger="caretaker.comfy")
    await comfy_mod.init_async()
    await comfy_mod.shutdown_async()

    assert "Comfy lifecycle armed (idle 300s, proxy 0)" in caplog.text
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []


@pytest.mark.asyncio
async def test_failed_stop_backs_off_instead_of_retrying_every_tick(monkeypatch, caplog):
    """caretaker#28: a *configured* stop that fails is still logged per attempt,
    but retried on a doubling delay (30 s, 60 s, …, capped at 600 s) instead of
    on every tick forever. A successful stop ends the streak and resets it."""
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="5")

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    outcomes = [False, False, True]
    attempts = []

    async def stop():
        attempts.append(1)
        return outcomes[len(attempts) - 1]

    monkeypatch.setattr(comfy_mod, "stop_comfy", stop)
    caplog.set_level(logging.INFO, logger="caretaker.comfy")
    comfy_mod._last_activity_monotonic = time.monotonic() - 60

    assert await comfy_mod._idle_watcher_tick() == "stop_failed"
    assert len(attempts) == 1
    assert comfy_mod._stop_failures == 1
    # One tick of backoff: the very next watcher pass must not re-run the command.
    assert 25 < comfy_mod._stop_retry_not_before - time.monotonic() <= 30
    assert await comfy_mod._idle_watcher_tick() == "backoff"
    assert len(attempts) == 1

    # Once the delay has elapsed the attempt runs again, at double the wait.
    comfy_mod._stop_retry_not_before = 0.0
    assert await comfy_mod._idle_watcher_tick() == "stop_failed"
    assert comfy_mod._stop_failures == 2
    assert 55 < comfy_mod._stop_retry_not_before - time.monotonic() <= 60

    # A success ends the streak: the schedule is reset for the next failure.
    comfy_mod._stop_retry_not_before = 0.0
    assert await comfy_mod._idle_watcher_tick() == "stopped"
    assert comfy_mod._stop_failures == 0
    assert comfy_mod._stop_retry_not_before == 0.0
    assert caplog.text.count("Comfy stop failed 1 time(s) in a row") == 1
    assert "next attempt in 30 s" in caplog.text
    assert "next attempt in 60 s" in caplog.text


@pytest.mark.asyncio
async def test_stop_retry_survives_the_1025th_consecutive_failure(monkeypatch):
    """caretaker#28 review finding (#88): cap the exponent before converting it.

    ``2 ** 1024`` is an integer no float can hold, so the pre-fix
    ``min(30.0 * 2 ** (failures - 1), ceiling)`` raised ``OverflowError`` on the
    1,025th consecutive failure — roughly seven days at the default ceiling. The
    error escaped the tick, so ``_record_stop_failure()`` never moved the retry
    deadline and the watcher resumed a stop attempt (and its warnings) every
    30 s: the very defect this change removes, seven days later.

    Red on 2e877906 with ``OverflowError: int too large to convert to float``.
    """
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="5")

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    async def failed_stop():
        return False

    monkeypatch.setattr(comfy_mod, "stop_comfy", failed_stop)
    comfy_mod._stop_failures = 1024  # 1,024 failures behind us: this is 1,025
    comfy_mod._last_activity_monotonic = time.monotonic() - 60

    assert await comfy_mod._idle_watcher_tick() == "stop_failed"
    assert comfy_mod._stop_failures == 1025
    # The deadline really moved: the ceiling bounds the wait, the tick backs off.
    assert 595 < comfy_mod._stop_retry_not_before - time.monotonic() <= 600
    assert await comfy_mod._idle_watcher_tick() == "backoff"


def test_stop_retry_delay_caps_at_the_ceiling(monkeypatch):
    """The retry schedule is bounded, so a permanently broken command settles at
    one attempt (and one log pair) per ceiling instead of per tick."""
    _env(monkeypatch)
    cases = (
        (0, 0.0),
        (1, 30.0),
        (2, 60.0),
        (5, 480.0),
        (6, 600.0),
        (40, 600.0),
        (1024, 600.0),
        (1025, 600.0),  # the exponent where a float conversion used to overflow
        (10**6, 600.0),
    )
    for failures, expected in cases:
        monkeypatch.setattr(comfy_mod, "_stop_failures", failures)
        assert comfy_mod._stop_retry_delay() == expected


def test_stop_retry_ceiling_is_configurable_and_validated(monkeypatch):
    """``CARETAKER_COMFY_STOP_RETRY_MAX_SECONDS`` is honoured (not ignored) and a
    value below one watcher tick is clamped instead of turning the backoff into a
    sub-tick hammer."""
    _env(monkeypatch, CARETAKER_COMFY_STOP_RETRY_MAX_SECONDS="90")
    monkeypatch.setattr(comfy_mod, "_stop_failures", 3)  # 120 s uncapped
    assert comfy_mod._stop_retry_delay() == 90.0
    _env(monkeypatch, CARETAKER_COMFY_STOP_RETRY_MAX_SECONDS="5")  # below the tick
    assert comfy_mod._stop_retry_delay() == 30.0
    _env(monkeypatch, CARETAKER_COMFY_STOP_RETRY_MAX_SECONDS="soon")  # garbage
    assert comfy_mod._stop_retry_delay() == 120.0  # the default 600 s cap


@pytest.mark.asyncio
async def test_status_reports_a_missing_stop_command(monkeypatch):
    """The quiet journal must not hide the disabled release path (caretaker#28):
    ``/comfy/status`` keeps reporting the idle budget, the enabled state and
    whether a stop command is configured at all."""
    _env(monkeypatch, CARETAKER_COMFY_STOP_COMMAND="", CARETAKER_COMFY_PROXY_PORT="18128")

    def offline(request):
        raise httpx.ConnectError("Synthetic offline backend", request=request)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        comfy_mod.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(offline), **kwargs),
    )
    status = await comfy_mod.astatus()
    assert status["idle_seconds"] == 300
    assert status["enabled"] is True
    assert status["start_configured"] is True
    assert status["stop_configured"] is False  # the release path is disabled


@pytest.mark.asyncio
async def test_explicit_release_still_reports_a_missing_command(monkeypatch, caplog):
    """The fix silences the idle watcher, not the operator.

    ``POST /comfy/release`` calls the same ``stop_comfy()``; on an unconfigured
    host that request still fails with its reason (and a ``comfy_stop_failed``
    503), once per request. That line is request-triggered, so it stops when the
    caller stops — unlike the watcher's old per-tick repeat (caretaker#28)."""
    _env(monkeypatch, CARETAKER_COMFY_STOP_COMMAND="")
    caplog.set_level(logging.WARNING, logger="caretaker.comfy")
    assert await comfy_mod.stop_comfy() is False
    assert caplog.text.count("Comfy stop: no command configured") == 1


# --- wake proxy ---


@pytest.mark.asyncio
async def test_proxy_pumps_when_comfy_already_up(monkeypatch, proxy_listener, allow_test_listener):
    _env(monkeypatch)
    wake_calls = []

    async def snap():
        return {"queue_running": [], "queue_pending": []}  # comfy already up

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    async def fake_start():
        wake_calls.append(1)
        return True

    monkeypatch.setattr(comfy_mod, "start_comfy", fake_start)

    async def echo(reader, writer):
        data = await reader.read(100)
        writer.write(data.upper())
        await writer.drain()
        writer.close()

    upstream = await asyncio.start_server(echo, "127.0.0.1", 0)
    allow_test_listener(upstream)
    port_up = upstream.sockets[0].getsockname()[1]
    # comfy_url() prefers CARETAKER_COMFY_URL — point it at the fake upstream
    monkeypatch.setenv("CARETAKER_COMFY_URL", f"http://127.0.0.1:{port_up}")
    port = await proxy_listener()

    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"ping")
    await writer.drain()
    assert await reader.read(100) == b"PING"
    writer.close()
    upstream.close()
    assert wake_calls == []  # comfy already up -> no wake needed


@pytest.mark.asyncio
async def test_proxy_wake_failure_closes_connection(monkeypatch, proxy_listener):
    _env(monkeypatch)

    async def snap():
        return None  # comfy down

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    async def fake_start():
        return False  # the start command failed

    monkeypatch.setattr(comfy_mod, "start_comfy", fake_start)
    port = await proxy_listener()

    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"GET / HTTP/1.0\r\n\r\n")
    await writer.drain()
    # Contract: a failed wake drops the connection WITHOUT response data —
    # the client sees EOF or a reset, never a fake success. The request head is
    # prefetched before the wake decision now, so the close is usually a clean
    # FIN instead of an RST from unread inbound bytes.
    got_reset = False
    try:
        data = await asyncio.wait_for(reader.read(100), timeout=3)
    except (ConnectionResetError, ConnectionAbortedError):
        got_reset = True
        data = b""
    assert data == b""
    if not got_reset:
        assert reader.at_eof() or reader.exception() is not None


# --- status surface ---


@pytest.mark.asyncio
async def test_unbindable_port_degrades_instead_of_boot_failure(monkeypatch):
    """A taken/unbindable proxy port must never abort the caretaker boot —
    the feature degrades to proxy-off and init_async still completes."""
    _env(monkeypatch, CARETAKER_COMFY_PROXY_PORT="18127")

    async def boom(handler, host, port):
        raise OSError(98, "address already in use")

    real = comfy_mod.asyncio.start_server
    comfy_mod.asyncio.start_server = boom
    try:
        await comfy_mod.init_async()  # must NOT raise
    finally:
        comfy_mod.asyncio.start_server = real
    assert comfy_mod._proxy_server is None  # degraded, not bound
    assert comfy_mod._watcher_task is not None  # watcher still armed
    await comfy_mod.shutdown_async()


@pytest.mark.asyncio
async def test_silent_connection_times_out_and_releases(monkeypatch, allow_test_listener):
    """An abandoned connection (no bytes, no FIN) must not pin its connection
    slot forever — the pipe closes after the silence budget."""
    _env(monkeypatch)
    monkeypatch.setenv("CARETAKER_COMFY_CONN_IDLE_TIMEOUT", "1")

    async def black_hole(reader, writer):
        await asyncio.sleep(60)  # holds the connection open, never sends

    server = await asyncio.start_server(black_hole, "127.0.0.1", 0)
    allow_test_listener(server)
    port = server.sockets[0].getsockname()[1]
    _client_reader, client_writer = await asyncio.open_connection("127.0.0.1", port)
    upstream_reader, upstream_writer = await asyncio.open_connection("127.0.0.1", port)

    async def dead_pipe():
        await comfy_mod._pipe(upstream_reader, upstream_writer)

    started = time.monotonic()
    await asyncio.wait_for(dead_pipe(), timeout=5)  # must END, not hang
    elapsed = time.monotonic() - started
    assert 0.9 <= elapsed < 4.5  # released after the ~1s silence budget
    assert upstream_writer.transport.is_closing()
    client_writer.close()
    server.close()
    upstream_writer.close()


def test_malformed_env_falls_back_to_defaults(monkeypatch):
    """A garbage env value must never abort boot or wedge the watcher —
    every integer env read falls back to its default."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_IDLE_SECONDS="five minutes ",
        CARETAKER_COMFY_PROXY_PORT="8188 ",
        CARETAKER_COMFY_WAKE_TIMEOUT="soon",
    )
    assert comfy_mod._idle_seconds() == 300  # non-numeric -> default
    # a benign trailing space is stripped and parses
    assert comfy_mod._env_int("CARETAKER_COMFY_PROXY_PORT", 0) == 8188
    assert comfy_mod._env_int("CARETAKER_COMFY_WAKE_TIMEOUT", 90) == 90


@pytest.mark.asyncio
async def test_status_reports_shape(monkeypatch):
    _env(monkeypatch, CARETAKER_COMFY_PROXY_PORT="18125")

    requests = []

    def offline(request):
        requests.append(request)
        raise httpx.ConnectError("Synthetic offline backend", request=request)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        comfy_mod.httpx, "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(offline), **kwargs),
    )
    status = await comfy_mod.astatus()
    assert len(requests) == 1
    assert requests[0].url.path == "/queue"
    assert status["idle_seconds"] == 300
    assert status["proxy_port"] == 18125
    assert status["up"] is False
    # Commands never echo raw — only their configured-ness (info exposure).
    assert status["start_configured"] is True
    assert status["stop_configured"] is True
    assert "start_command" not in status and "stop_command" not in status


@pytest.mark.asyncio
async def test_proxy_binds_loopback_by_default(monkeypatch):
    """Safe-by-default: the wake proxy binds 127.0.0.1 unless the operator
    explicitly exposes it (a LAN-reachable wake is an unauthenticated GPU
    trigger)."""
    _env(monkeypatch, CARETAKER_COMFY_PROXY_PORT="18126")
    binds = []

    from unittest.mock import Mock

    real_start_server = comfy_mod.asyncio.start_server

    async def spy(handler, host, port):
        binds.append(host)
        return Mock()

    comfy_mod.asyncio.start_server = spy
    try:
        await comfy_mod.start_proxy()
    finally:
        comfy_mod.asyncio.start_server = real_start_server
    assert binds == ["127.0.0.1"]
    assert comfy_mod._proxy_server is not None
    comfy_mod._proxy_server.close()
    comfy_mod._proxy_server = None


def test_portless_url_falls_back_to_module_default(monkeypatch):
    """One internal-port default everywhere: a port-less URL falls back to
    8189 (the module/deployment default), never Comfy's stock 8188."""
    _env(monkeypatch)
    monkeypatch.setenv("CARETAKER_COMFY_URL", "http://comfy.internal")  # no port
    assert comfy_mod.upstream_target() == ("comfy.internal", 8189)


def test_probe_and_upstream_may_split(monkeypatch):
    """CARETAKER_COMFY_INTERNAL_URL is the real forward target; the probe URL
    only drives health/activity checks. Split configs forward to the internal
    URL, not to the probe endpoint."""
    _env(monkeypatch)
    monkeypatch.setenv("CARETAKER_COMFY_URL", "http://probe.internal:9000")
    monkeypatch.setenv("CARETAKER_COMFY_INTERNAL_URL", "http://127.0.0.1:8189")
    assert comfy_mod.upstream_target() == ("127.0.0.1", 8189)
    assert comfy_mod.comfy_url() == "http://probe.internal:9000"
    # default single-URL setup: the probe IS the upstream
    monkeypatch.delenv("CARETAKER_COMFY_INTERNAL_URL")
    assert comfy_mod.upstream_target() == ("probe.internal", 9000)


# --- VRAM gate + connection slots (the cross-workload GPU arbiter, fase 1) ---


@pytest.mark.asyncio
async def test_gate_off_by_default_never_probes(monkeypatch, proxy_listener, allow_test_listener):
    """Gate-off is zero-change behavior: no VRAM probing, pure wake+forward."""
    _env(monkeypatch)  # no VRAM keys -> gate off
    probes = []

    async def bomb():
        probes.append(1)
        return 999999

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", bomb)

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    async def echo(reader, writer):
        data = await reader.read(100)
        writer.write(data.upper())
        await writer.drain()
        writer.close()

    upstream = await asyncio.start_server(echo, "127.0.0.1", 0)
    allow_test_listener(upstream)
    monkeypatch.setenv("CARETAKER_COMFY_URL", f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}")
    port = await proxy_listener()

    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"ping")
    await writer.drain()
    assert await asyncio.wait_for(reader.read(100), timeout=3) == b"PING"
    writer.close()
    upstream.close()
    assert probes == []  # the gate never even looked at VRAM


@pytest.mark.asyncio
async def test_slot_serializes_concurrent_connections(monkeypatch, proxy_listener, allow_test_listener):
    """MAX_CONCURRENT=1: the second client waits for the slot until the first
    connection closes — requests wait on each other by design."""
    _env(monkeypatch, CARETAKER_COMFY_MAX_CONCURRENT="1")

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    hold = asyncio.Event()

    async def hold_echo(reader, writer):
        data = await reader.read(100)
        await hold.wait()
        writer.write(data.upper())
        await writer.drain()
        writer.close()

    upstream = await asyncio.start_server(hold_echo, "127.0.0.1", 0)
    allow_test_listener(upstream)
    monkeypatch.setenv("CARETAKER_COMFY_URL", f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}")
    port = await proxy_listener()

    a_reader, a_writer = await asyncio.open_connection("127.0.0.1", port)
    a_writer.write(b"aa")
    await a_writer.drain()
    await asyncio.sleep(0.3)  # let A take the slot and reach the held upstream

    b_reader, b_writer = await asyncio.open_connection("127.0.0.1", port)
    b_writer.write(b"bb")
    await b_writer.drain()
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(b_reader.read(100), timeout=0.5)  # B is queued, not served

    hold.set()  # upstream releases A
    assert await asyncio.wait_for(a_reader.read(100), timeout=3) == b"AA"
    a_writer.close()
    assert await asyncio.wait_for(b_reader.read(100), timeout=5) == b"BB"  # B proceeds after release
    b_writer.close()
    upstream.close()


@pytest.mark.asyncio
async def test_slot_timeout_closes_with_503(monkeypatch, proxy_listener, allow_test_listener):
    """A client that waits past CARETAKER_COMFY_SLOT_WAIT_TIMEOUT gets a
    synthetic 503 with a JSON error body, never a hang or fake success."""
    _env(monkeypatch, CARETAKER_COMFY_MAX_CONCURRENT="1", CARETAKER_COMFY_SLOT_WAIT_TIMEOUT="1")

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    async def black_hole(reader, writer):
        await asyncio.sleep(60)

    upstream = await asyncio.start_server(black_hole, "127.0.0.1", 0)
    allow_test_listener(upstream)
    monkeypatch.setenv("CARETAKER_COMFY_URL", f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}")
    port = await proxy_listener()

    _a_reader, a_writer = await asyncio.open_connection("127.0.0.1", port)
    a_writer.write(b"aa")
    await a_writer.drain()
    await asyncio.sleep(0.3)  # A owns the only slot, upstream never answers

    b_reader, b_writer = await asyncio.open_connection("127.0.0.1", port)
    # A non-probe request: a silent client is closed without waking or queueing
    # now (caretaker#104), and this pin is about the slot wait timeout.
    b_writer.write(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    await b_writer.drain()
    body = await asyncio.wait_for(b_reader.read(4096), timeout=6)
    assert b"503 Service Unavailable" in body
    assert b"comfy_slot_timeout" in body
    b_writer.close()
    a_writer.close()
    upstream.close()


@pytest.mark.asyncio
async def test_vram_gate_waits_frees_then_forwards(monkeypatch, proxy_listener, allow_test_listener):
    """wait-policy: below-threshold probe -> /free nudge -> re-probe passes ->
    connection forwarded. Both probes and the nudge are asserted."""
    _env(monkeypatch, CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000", CARETAKER_COMFY_VRAM_WAIT_SECONDS="30")

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    probe_results = [500, 5000]  # first below threshold, then sufficient

    async def fake_probe():
        return probe_results.pop(0) if probe_results else 5000

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", fake_probe)

    free_posts = []

    def transport_handler(request):
        free_posts.append(request.url.path)
        return httpx.Response(200, json={})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        comfy_mod.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(transport_handler), **kwargs),
    )
    async def echo(reader, writer):
        data = await reader.read(100)
        writer.write(data.upper())
        await writer.drain()
        writer.close()

    upstream = await asyncio.start_server(echo, "127.0.0.1", 0)
    allow_test_listener(upstream)
    monkeypatch.setenv("CARETAKER_COMFY_URL", f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}")
    port = await proxy_listener()

    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"ping")
    await writer.drain()
    assert await asyncio.wait_for(reader.read(100), timeout=10) == b"PING"
    writer.close()
    upstream.close()
    assert free_posts == ["/free"]  # exactly one nudge before the re-probe passed
    assert len(probe_results) == 0  # both probes ran


@pytest.mark.asyncio
async def test_vram_gate_fail_policy_rejects_without_free(monkeypatch, proxy_listener, allow_test_listener):
    """fail-policy: below-threshold probe rejects immediately with the VRAM 503
    body; Comfy's /free is never nudged."""
    _env(monkeypatch, CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000", CARETAKER_COMFY_VRAM_POLICY="fail")

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    async def fake_probe():
        return 100

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", fake_probe)

    free_posts = []

    def transport_handler(request):
        free_posts.append(request.url.path)
        return httpx.Response(200, json={})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        comfy_mod.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(transport_handler), **kwargs),
    )
    port = await proxy_listener()

    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    await writer.drain()
    body = await asyncio.wait_for(reader.read(4096), timeout=5)
    assert b"comfy_vram_unavailable" in body
    assert b'"free_mb": 100' in body
    assert b'"required_mb": 1000' in body
    writer.close()
    assert free_posts == []  # fail-policy never nudges


@pytest.mark.asyncio
async def test_vram_probe_failure_fails_open(monkeypatch, proxy_listener, allow_test_listener):
    """A broken nvidia-smi must never brick the proxy: probe raises -> the
    connection passes (fail-open) with a warning."""
    _env(monkeypatch, CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000")

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    probes = []

    async def broken_probe():
        probes.append(1)
        raise RuntimeError("nvidia-smi exploded")

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", broken_probe)

    async def echo(reader, writer):
        data = await reader.read(100)
        writer.write(data.upper())
        await writer.drain()
        writer.close()

    upstream = await asyncio.start_server(echo, "127.0.0.1", 0)
    allow_test_listener(upstream)
    monkeypatch.setenv("CARETAKER_COMFY_URL", f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}")
    port = await proxy_listener()

    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"ping")
    await writer.drain()
    assert await asyncio.wait_for(reader.read(100), timeout=3) == b"PING"
    writer.close()
    upstream.close()
    assert probes == [1]  # probed exactly once, then failed open


def test_invalid_concurrency_and_budgets_clamp(monkeypatch):
    _env(monkeypatch)
    monkeypatch.setenv("CARETAKER_COMFY_MAX_CONCURRENT", "0")
    monkeypatch.setenv("CARETAKER_COMFY_SLOT_WAIT_TIMEOUT", "soon")
    monkeypatch.setenv("CARETAKER_COMFY_VRAM_MIN_FREE_MB", "-5")
    monkeypatch.setenv("CARETAKER_COMFY_VRAM_WAIT_SECONDS", "later")
    assert comfy_mod._max_concurrent() == 1  # 0 clamps to 1
    assert comfy_mod._slot_wait_timeout() == 300  # garbage -> default
    assert comfy_mod._vram_min_free_mb() == -5  # negative reads as gate-off (<= 0)
    assert comfy_mod._vram_wait_seconds() == 120


@pytest.mark.asyncio
async def test_status_reports_gate_keys(monkeypatch):
    _env(monkeypatch, CARETAKER_COMFY_VRAM_MIN_FREE_MB="2500", CARETAKER_COMFY_VRAM_POLICY="fail",
         CARETAKER_COMFY_MAX_CONCURRENT="2")

    def offline(request):
        raise httpx.ConnectError("offline", request=request)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        comfy_mod.httpx, "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(offline), **kwargs),
    )
    status = await comfy_mod.astatus()
    assert status["vram_gate_enabled"] is True
    assert status["vram_policy"] == "fail"
    assert status["max_concurrent"] == 2
    assert status["slot_active"] == 0
    assert status["slot_waiting"] == 0
    assert status["last_free_mb"] is None


@pytest.mark.asyncio
async def test_gate_runs_inside_slot_not_per_waiter(monkeypatch, proxy_listener, allow_test_listener):
    """The gate probes only after a connection HOLDS its slot: a queued client
    must not spin probe/nudge loops while waiting (finding: the /free herd)."""
    _env(monkeypatch, CARETAKER_COMFY_MAX_CONCURRENT="1", CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000")

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    async def fake_probe():
        return 5000  # sufficient — the gate passes immediately when it runs

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", fake_probe)

    hold = asyncio.Event()

    async def hold_echo(reader, writer):
        data = await reader.read(100)
        await hold.wait()
        writer.write(data.upper())
        await writer.drain()
        writer.close()

    upstream = await asyncio.start_server(hold_echo, "127.0.0.1", 0)
    allow_test_listener(upstream)
    monkeypatch.setenv("CARETAKER_COMFY_URL", f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}")
    port = await proxy_listener()

    a_reader, a_writer = await asyncio.open_connection("127.0.0.1", port)
    a_writer.write(b"aa")
    await a_writer.drain()
    await asyncio.sleep(0.3)  # A owns the slot and reaches the held upstream

    b_reader, b_writer = await asyncio.open_connection("127.0.0.1", port)
    b_writer.write(b"bb")
    await b_writer.drain()
    await asyncio.sleep(0.3)
    assert comfy_mod._slot_waiting == 1  # B is queued on the slot...

    hold.set()
    assert await asyncio.wait_for(a_reader.read(100), timeout=3) == b"AA"
    a_writer.close()
    # Only after A releases may B enter the gate at all.
    assert await asyncio.wait_for(b_reader.read(100), timeout=5) == b"BB"
    b_writer.close()
    upstream.close()
    await asyncio.sleep(0.1)  # let the handler's finally run before asserting
    assert comfy_mod._slot_active == 0  # released, no permit leak


@pytest.mark.asyncio
async def test_gate_lock_serializes_probe_loops(monkeypatch, proxy_listener, allow_test_listener):
    """Two concurrent gate entrants share ONE serialized probe sequence: the
    second waits for the lock instead of running its own loop (3 probes, not
    4 — the exact /free-herd shape PR-Piet flagged)."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_MAX_CONCURRENT="2",
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_WAIT_SECONDS="30",
    )

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    # Serialized with the gate lock: conn A consumes [500 (fail), 5000 (pass)],
    # conn B then gets 5000 (pass). Without the lock both would interleave and
    # drain 4 probes.
    probe_results = [500, 5000, 5000]
    probe_calls = []

    async def fake_probe():
        probe_calls.append(1)
        return probe_results.pop(0) if probe_results else 5000

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", fake_probe)

    free_posts = []

    def transport_handler(request):
        free_posts.append(request.url.path)
        return httpx.Response(200, json={})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        comfy_mod.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(transport_handler), **kwargs),
    )
    async def echo(reader, writer):
        data = await reader.read(100)
        writer.write(data.upper())
        await writer.drain()
        writer.close()

    upstream = await asyncio.start_server(echo, "127.0.0.1", 0)
    allow_test_listener(upstream)
    monkeypatch.setenv("CARETAKER_COMFY_URL", f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}")
    port = await proxy_listener()

    readers = []
    for _ in range(2):
        r, w = await asyncio.open_connection("127.0.0.1", port)
        readers.append((r, w))
        w.write(b"ping")
        await w.drain()
    for r, w in readers:
        assert await asyncio.wait_for(r.read(100), timeout=10) == b"PING"
        w.close()
    upstream.close()
    assert len(probe_calls) == 3  # serialized sequence, no interleave inflation
    assert free_posts == ["/free"]  # exactly one nudge


@pytest.mark.asyncio
async def test_semaphore_not_rebuilt_while_waiters_pending(monkeypatch):
    """Rebuild waits for BOTH zero active and zero waiting: queued clients
    must never be stranded on a stale semaphore instance."""
    _env(monkeypatch, CARETAKER_COMFY_MAX_CONCURRENT="2")
    sem = comfy_mod._get_slot_semaphore()
    comfy_mod._slot_active = 1
    comfy_mod._slot_waiting = 1
    monkeypatch.setenv("CARETAKER_COMFY_MAX_CONCURRENT", "5")
    assert comfy_mod._get_slot_semaphore() is sem  # unchanged while occupied
    comfy_mod._slot_active = 0
    assert comfy_mod._get_slot_semaphore() is sem  # still: waiter pending
    comfy_mod._slot_waiting = 0
    assert comfy_mod._get_slot_semaphore() is not sem  # idle now: rebuilt at 5


@pytest.mark.asyncio
async def test_gate_never_frees_while_job_running(monkeypatch, proxy_listener, allow_test_listener):
    """The /free nudge is skipped while Comfy reports a running job: /free can
    unload models mid-generation (PR-Piet ronde 3). The gate just keeps
    waiting/re-probing until the budget runs out instead."""
    _env(monkeypatch, CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000", CARETAKER_COMFY_VRAM_WAIT_SECONDS="30")

    async def busy_snap():
        return {"queue_running": [1], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", busy_snap)

    probe_results = [500, 5000]  # low -> (guard skips nudge) -> re-probe passes

    async def fake_probe():
        return probe_results.pop(0) if probe_results else 5000

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", fake_probe)

    free_posts = []

    def transport_handler(request):
        free_posts.append(request.url.path)
        return httpx.Response(200, json={})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        comfy_mod.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(transport_handler), **kwargs),
    )
    async def echo(reader, writer):
        data = await reader.read(100)
        writer.write(data.upper())
        await writer.drain()
        writer.close()

    upstream = await asyncio.start_server(echo, "127.0.0.1", 0)
    allow_test_listener(upstream)
    monkeypatch.setenv("CARETAKER_COMFY_URL", f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}")
    port = await proxy_listener()

    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"ping")
    await writer.drain()
    assert await asyncio.wait_for(reader.read(100), timeout=3) == b"PING"
    writer.close()
    upstream.close()
    assert free_posts == []  # busy queue -> the nudge never fires


@pytest.mark.asyncio
async def test_503_delivered_despite_pipelined_request(monkeypatch, proxy_listener, allow_test_listener):
    """A client that pipelines its HTTP request right after connect must still
    receive the 503: the proxy drains inbound bytes before closing, otherwise
    the TCP RST discards the response (PR-Piet ronde 4)."""
    _env(monkeypatch, CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000", CARETAKER_COMFY_VRAM_POLICY="fail")

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    async def fake_probe():
        return 100

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", fake_probe)
    port = await proxy_listener()

    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"POST /prompt HTTP/1.1\r\nHost: proxy\r\nContent-Length: 2\r\n\r\n{}")
    await writer.drain()
    body = await asyncio.wait_for(reader.read(4096), timeout=6)
    assert b"503 Service Unavailable" in body
    assert b"comfy_vram_unavailable" in body
    writer.close()


@pytest.mark.asyncio
async def test_queued_connection_not_closed_by_conn_idle(monkeypatch, proxy_listener, allow_test_listener):
    """The per-connection silence budget lives in _pipe, which exists only
    after the permit: a QUEUED connection is untouched by conn_idle, so with
    SLOT_WAIT=0 (indefinite) and CONN_IDLE=1 — the racing config PR-Piet
    named — the queued client is neither stranded nor silently closed; it is
    served when a permit frees (refutation pinned with code)."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_MAX_CONCURRENT="1",
        CARETAKER_COMFY_SLOT_WAIT_TIMEOUT="0",
        CARETAKER_COMFY_CONN_IDLE_TIMEOUT="1",
    )

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    hold = asyncio.Event()

    async def hold_echo(reader, writer):
        data = await reader.read(100)
        # Like a live Comfy job: stream progress bytes while the work runs,
        # or conn_idle would rightly close the (half-)silent connection — the
        # interaction under test is B's queued window, not A's.
        while not hold.is_set():
            writer.write(b".")
            await writer.drain()
            await asyncio.sleep(0.4)
        writer.write(data.upper())
        await writer.drain()
        writer.close()

    upstream = await asyncio.start_server(hold_echo, "127.0.0.1", 0)
    allow_test_listener(upstream)
    monkeypatch.setenv("CARETAKER_COMFY_URL", f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}")
    port = await proxy_listener()

    a_reader, a_writer = await asyncio.open_connection("127.0.0.1", port)
    a_writer.write(b"aa")
    await a_writer.drain()
    await asyncio.sleep(0.3)  # A owns the slot, upstream held

    # A behaves like a live websocket job: it keeps sending input bytes,
    # otherwise conn_idle would rightly close ITS half-silent connection
    # (and free the slot) — under test is B's queued window, not A's.
    stop = asyncio.Event()

    async def keepalive(writer: asyncio.StreamWriter):
        while not stop.is_set():
            try:
                writer.write(b"x")
                await writer.drain()
            except Exception:  # noqa: BLE001 — any transport error ends the job
                return
            await asyncio.sleep(0.4)

    ka = asyncio.create_task(keepalive(a_writer))

    b_reader, b_writer = await asyncio.open_connection("127.0.0.1", port)
    b_writer.write(b"bb")
    await b_writer.drain()
    await asyncio.sleep(2.5)  # 2.5x conn_idle — the named silent close window
    assert comfy_mod._slot_waiting == 1  # B is STILL queued, not silently closed
    assert not b_writer.is_closing()

    stop.set()
    await asyncio.gather(ka, return_exceptions=True)
    hold.set()
    a_buf = b""
    while b"AA" not in a_buf:  # progress dots may arrive before the reply
        a_buf += await asyncio.wait_for(a_reader.read(100), timeout=3)
    a_writer.close()
    await asyncio.sleep(0.1)  # let A's handler finally release the permit
    assert await asyncio.wait_for(b_reader.read(100), timeout=5) == b"BB"
    b_writer.close()
    upstream.close()


@pytest.mark.asyncio
async def test_idle_permit_drift_rebuilds_semaphore(monkeypatch):
    """Permit accounting is verified at the idle boundary: a normal release
    keeps the semaphore, but free-permit drift at zero holders (phantom
    consumption on pre-3.12.4 asyncio, or an over-release) drops it for a
    clean rebuild. asyncio.Semaphore never raises on over-release, so this
    check — not a ValueError guard — is what can actually detect the race."""
    _env(monkeypatch, CARETAKER_COMFY_MAX_CONCURRENT="1")
    sem = comfy_mod._get_slot_semaphore()
    await sem.acquire()  # a real holder, so the release below is a normal one
    comfy_mod._slot_active = 1
    comfy_mod._release_slot(sem)  # normal release: value == size, kept
    assert comfy_mod._slot_active == 0
    assert comfy_mod._slot_semaphore is sem
    sem.release()  # simulate the phantom-permit shape (value inflates)
    comfy_mod._slot_active = 1
    comfy_mod._release_slot(sem)  # idle boundary: value != size
    assert comfy_mod._slot_semaphore is None  # drift -> dropped for rebuild
    fresh = comfy_mod._get_slot_semaphore()
    assert fresh is not sem


@pytest.mark.asyncio
async def test_drift_check_degrades_without_private_value(monkeypatch):
    """`sem._value` is private asyncio state: if a future CPython drops it,
    the drift check degrades to disabled — the release path must never crash
    on a missing private attribute."""
    _env(monkeypatch, CARETAKER_COMFY_MAX_CONCURRENT="1")

    class ValuelessSemaphore:
        def __init__(self):
            self._permits = 1

        async def acquire(self):
            assert self._permits > 0
            self._permits -= 1

        def release(self):
            self._permits += 1

    comfy_mod._slot_semaphore_size = 1
    sem = ValuelessSemaphore()
    comfy_mod._slot_semaphore = sem  # installed as the live instance
    await sem.acquire()
    comfy_mod._slot_active = 1
    comfy_mod._release_slot(sem)  # no _value attribute -> no crash, no rebuild
    assert comfy_mod._slot_active == 0
    assert comfy_mod._slot_semaphore is sem  # kept as-is (check degraded off)


# --- evict policy (fase 2: the cross-workload GPU arbiter) ---


@pytest.mark.asyncio
async def test_evict_policy_unloads_llm_after_nudge_fails(monkeypatch, proxy_listener, allow_test_listener):
    """evict-policy: VRAM short -> one /free nudge (comfy can release its own
    cache) -> VRAM STILL short -> the LLM hook fires and the connection
    proceeds once the probe passes. Hook and nudge both asserted."""
    _env(monkeypatch, CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000", CARETAKER_COMFY_VRAM_POLICY="evict")
    monkeypatch.delenv("CARETAKER_COMFY_EVICT_MIN_TENURE_S", raising=False)

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    # probe sequence: low (nudge path) -> low (evict path) -> sufficient
    probe_results = [500, 500, 5000]

    async def fake_probe():
        return probe_results.pop(0) if probe_results else 5000

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", fake_probe)

    evictions = []

    async def fake_evict():
        evictions.append(1)
        return True

    comfy_mod.set_llama_evict_hook(fake_evict)
    free_posts = []

    def transport_handler(request):
        free_posts.append(request.url.path)
        return httpx.Response(200, json={})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        comfy_mod.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(transport_handler), **kwargs),
    )
    try:
        async def echo(reader, writer):
            data = await reader.read(100)
            writer.write(data.upper())
            await writer.drain()
            writer.close()

        upstream = await asyncio.start_server(echo, "127.0.0.1", 0)
        allow_test_listener(upstream)
        monkeypatch.setenv("CARETAKER_COMFY_URL", f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}")
        port = await proxy_listener()

        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"ping")
        await writer.drain()
        assert await asyncio.wait_for(reader.read(100), timeout=10) == b"PING"
        writer.close()
        upstream.close()
    finally:
        comfy_mod.set_llama_evict_hook(None)
    assert free_posts == ["/free"]  # nudge first...
    assert evictions == [1]  # ...then the hook, exactly once
    assert comfy_mod._evict_count == 1


@pytest.mark.asyncio
async def test_evict_tenure_blocks_repeat_unloads(monkeypatch):
    """Anti-flap: within CARETAKER_COMFY_EVICT_MIN_TENURE_S the hook must not
    fire again — the LLM stays, the job keeps waiting (wait rhythm)."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
        CARETAKER_COMFY_EVICT_MIN_TENURE_S="600",
        CARETAKER_COMFY_VRAM_WAIT_SECONDS="5",
    )

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    async def low_probe():
        return 500  # always short

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", low_probe)

    free_posts = []

    def transport_handler(request):
        free_posts.append(request.url.path)
        return httpx.Response(200, json={})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        comfy_mod.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(transport_handler), **kwargs),
    )
    evictions = []

    async def ok_evict():
        evictions.append(1)
        return True

    comfy_mod.set_llama_evict_hook(ok_evict)
    try:
        # evicted 0 s ago — the tenure is per engine, so only llama is blocked
        comfy_mod._last_evict_by_engine["llama"] = time.monotonic()
        assert await comfy_mod._vram_gate() is not None  # budget burns out waiting
        assert evictions == []  # tenure blocked the second unload
    finally:
        comfy_mod.set_llama_evict_hook(None)
        comfy_mod._last_evict_by_engine.clear()


@pytest.mark.asyncio
async def test_evict_without_hook_degrades_to_wait(monkeypatch):
    """No hook installed (broken models config, test double): the evict policy
    must degrade to plain wait — never crash the proxy path."""
    _env(monkeypatch, CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000", CARETAKER_COMFY_VRAM_POLICY="evict",
         CARETAKER_COMFY_VRAM_WAIT_SECONDS="5")
    comfy_mod.set_llama_evict_hook(None)

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    async def low_probe():
        return 500

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", low_probe)
    free_posts = []

    def transport_handler(request):
        free_posts.append(request.url.path)
        return httpx.Response(200, json={})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        comfy_mod.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(transport_handler), **kwargs),
    )
    assert await comfy_mod._vram_gate() is not None  # wait-shaped budget timeout


@pytest.mark.asyncio
async def test_evict_hook_failure_degrades_to_wait(monkeypatch):
    """A raising hook must not crash the gate: it degrades to wait for the
    rest of this connection's gate pass."""
    _env(monkeypatch, CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000", CARETAKER_COMFY_VRAM_POLICY="evict",
         CARETAKER_COMFY_VRAM_WAIT_SECONDS="5")
    monkeypatch.delenv("CARETAKER_COMFY_EVICT_MIN_TENURE_S", raising=False)

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    async def low_probe():
        return 500

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", low_probe)
    free_posts = []

    def transport_handler(request):
        free_posts.append(request.url.path)
        return httpx.Response(200, json={})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        comfy_mod.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(transport_handler), **kwargs),
    )

    async def bomb():
        raise RuntimeError("manager exploded")

    comfy_mod.set_llama_evict_hook(bomb)
    try:
        assert await comfy_mod._vram_gate() is not None  # waited out, no crash
    finally:
        comfy_mod.set_llama_evict_hook(None)
    assert comfy_mod._evict_count == 0


@pytest.mark.asyncio
async def test_failed_free_nudge_never_escalates_to_evict(monkeypatch):
    """A /free that fails released nothing, so evict-policy must retry the cheap
    path instead of unloading the LLM on a nudge that never happened
    (PR-Piet finding, comfy.py:591)."""
    _env(monkeypatch, CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000", CARETAKER_COMFY_VRAM_POLICY="evict",
         CARETAKER_COMFY_VRAM_WAIT_SECONDS="5")
    monkeypatch.delenv("CARETAKER_COMFY_EVICT_MIN_TENURE_S", raising=False)

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    async def low_probe():
        return 500

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", low_probe)

    free_posts = []

    def failing_handler(request):
        free_posts.append(request.url.path)
        return httpx.Response(500, json={"error": "nudge failed"})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        comfy_mod.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(failing_handler), **kwargs),
    )

    evictions = []

    async def fake_evict():
        evictions.append(1)
        return True

    comfy_mod.set_llama_evict_hook(fake_evict)
    try:
        assert await comfy_mod._vram_gate() is not None  # budget burns out -> 503
    finally:
        comfy_mod.set_llama_evict_hook(None)
    assert evictions == []  # the LLM was never unloaded on a failed nudge
    assert comfy_mod._evict_count == 0
    assert len(free_posts) >= 2  # the nudge was retried, not treated as done


@pytest.mark.asyncio
async def test_busy_job_rearms_the_nudge_before_evict(monkeypatch):
    """A comfy job that ran during the wait may have (re)loaded models and
    undone the earlier /free, so the cheap nudge must run again before the LLM
    is evicted (PR-Piet finding, comfy.py:547)."""
    _env(monkeypatch, CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000", CARETAKER_COMFY_VRAM_POLICY="evict",
         CARETAKER_COMFY_VRAM_WAIT_SECONDS="7")
    monkeypatch.delenv("CARETAKER_COMFY_EVICT_MIN_TENURE_S", raising=False)

    # idle (nudge) -> a job starts -> idle again (must nudge before evicting)
    snapshots = [
        {"queue_running": [], "queue_pending": []},
        {"queue_running": [{"id": 1}], "queue_pending": []},
    ]

    async def snap():
        return snapshots.pop(0) if snapshots else {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    async def low_probe():
        return 500

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", low_probe)

    events = []

    def transport_handler(request):
        events.append("free")
        return httpx.Response(200, json={})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        comfy_mod.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(transport_handler), **kwargs),
    )

    async def fake_evict():
        events.append("evict")
        return True

    comfy_mod.set_llama_evict_hook(fake_evict)
    try:
        assert await comfy_mod._vram_gate() is not None  # budget burns out -> 503
    finally:
        comfy_mod.set_llama_evict_hook(None)
    assert events == ["free", "free", "evict"]  # the post-busy pass nudged again


# --- evict-hook deadline bounding (PR #16 review: unbounded eviction) ---


def _short_vram_env(monkeypatch, wait_seconds: int = 3) -> None:
    """VRAM short + ``evict`` policy + a tight gate budget, no sockets."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
        CARETAKER_COMFY_VRAM_WAIT_SECONDS=str(wait_seconds),
    )
    monkeypatch.delenv("CARETAKER_COMFY_EVICT_MIN_TENURE_S", raising=False)

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    async def low_probe():
        return 500  # VRAM never recovers on its own

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", low_probe)

    def transport_handler(request):
        return httpx.Response(200, json={})  # the /free nudge "succeeds"

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        comfy_mod.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(transport_handler), **kwargs),
    )


def _install_stalled_evict_hook() -> tuple[asyncio.Event, asyncio.Event]:
    """Install a hook that never returns on its own (a wedged unload)."""
    started = asyncio.Event()
    release = asyncio.Event()

    async def stalled_evict():
        started.set()
        await release.wait()

    comfy_mod.set_llama_evict_hook(stalled_evict)
    return started, release


async def _drop_stalled_evict_hook() -> None:
    """Release/cancel the test hook and clear the module's in-flight ref."""
    comfy_mod.set_llama_evict_hook(None)
    task = comfy_mod._evict_task
    comfy_mod._evict_task = None
    if task is not None and not task.done():
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task


@pytest.mark.asyncio
async def test_stalled_evict_hook_is_bounded_by_the_wait_budget(monkeypatch):
    """A hook that never returns must not hold the gate past its budget.

    Regression for the PR #16 review finding (comfy.py:577): the hook await was
    unbounded, so a stalled unload kept ``_vram_gate_lock`` forever and no
    client ever got the configured 503.
    """
    budget = 3
    _short_vram_env(monkeypatch, budget)
    started, _release = _install_stalled_evict_hook()
    try:
        t0 = time.monotonic()
        gate = await asyncio.wait_for(comfy_mod._vram_gate(), timeout=budget + 5)
        elapsed = time.monotonic() - t0
        assert started.is_set()  # the hook really was awaited, not skipped
        assert gate is not None
        assert gate["error"] == "comfy_vram_unavailable"
        assert elapsed < budget + 3, f"gate answered after {elapsed:.1f}s (budget {budget}s)"
        # The eviction never completed: bookkeeping must not claim one.
        assert comfy_mod._evict_count == 0
        assert comfy_mod._last_evict_monotonic is None
    finally:
        await _drop_stalled_evict_hook()


@pytest.mark.asyncio
async def test_stalled_evict_hook_does_not_block_the_next_connection(monkeypatch):
    """A second gate call behind a stalled eviction must still answer.

    On the unfixed head the first caller blocks inside the hook forever, so the
    second caller blocks on ``_vram_gate_lock`` forever as well.
    """
    budget = 3
    _short_vram_env(monkeypatch, budget)
    started, _release = _install_stalled_evict_hook()
    second: asyncio.Task | None = None
    try:
        t0 = time.monotonic()
        first = asyncio.create_task(comfy_mod._vram_gate())
        await asyncio.wait_for(started.wait(), timeout=budget + 5)  # hook in flight
        second = asyncio.create_task(comfy_mod._vram_gate())
        first_gate = await asyncio.wait_for(first, timeout=budget + 5)
        first_elapsed = time.monotonic() - t0
        second_gate = await asyncio.wait_for(second, timeout=budget + 10)
        second_elapsed = time.monotonic() - t0
        assert first_gate is not None and second_gate is not None
        assert first_gate["error"] == "comfy_vram_unavailable"
        assert second_gate["error"] == "comfy_vram_unavailable"
        assert first_elapsed < budget + 3, f"first gate {first_elapsed:.1f}s (budget {budget}s)"
        # The second caller queues behind the first one's budget, never behind
        # the stalled hook: at most ~2 budgets, not "forever".
        assert second_elapsed < (2 * budget) + 6, f"second gate {second_elapsed:.1f}s"
        assert not _release.is_set()  # the hook never finished during the test
        assert comfy_mod._evict_count == 0
        assert comfy_mod._last_evict_monotonic is None
        # The abandoned hook is detached (still pending), never stacked twice.
        assert comfy_mod._evict_task is not None
        assert not comfy_mod._evict_task.done()
        assert comfy_mod._evict_running_engine == "llama"  # named while it drains
    finally:
        if second is not None and not second.done():
            second.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await second
        await _drop_stalled_evict_hook()


@pytest.mark.asyncio
async def test_eviction_completing_after_the_budget_is_recorded_once(monkeypatch):
    """A late unload is recorded when it *lands*, never when it was requested.

    The gate answers its 503 at the budget and leaves the detached hook to
    finish; ``evict_count``/``last_evict_epoch`` only move on completion, so the
    anti-flap tenure starts from the real completion and no failed/abandoned
    attempt is ever reported as an eviction.
    """
    budget = 3
    _short_vram_env(monkeypatch, budget)
    unloaded = asyncio.Event()

    async def slow_evict():
        await asyncio.sleep(2.5)  # outlives the remaining gate budget
        unloaded.set()
        return True

    comfy_mod.set_llama_evict_hook(slow_evict)
    try:
        t0 = time.monotonic()
        gate = await asyncio.wait_for(comfy_mod._vram_gate(), timeout=budget + 5)
        elapsed = time.monotonic() - t0
        assert gate is not None and gate["error"] == "comfy_vram_unavailable"
        assert elapsed < budget + 3, f"gate answered after {elapsed:.1f}s (budget {budget}s)"
        assert comfy_mod._evict_count == 0  # not claimed while still unloading
        task = comfy_mod._evict_task
        assert task is not None and not task.done()
        await asyncio.wait_for(task, timeout=5)
        assert unloaded.is_set()
        assert comfy_mod._evict_count == 1  # recorded exactly once, on completion
        assert comfy_mod._last_evict_monotonic is not None
    finally:
        await _drop_stalled_evict_hook()


# --- evict policy: Strata, the other engine on this host --------------------
#
# The arbiter used to evict llama only. On this host the warm engine is often
# Strata (24 GB across two cards, freed by its own 600 s idle timer), so a comfy
# wake waited for that timer instead of claiming the GPU. Strata is now a
# second, ordered candidate released through its own surface (never a shell
# command, never a second controller) — and, because its only release path is a
# process-group drain that can fail, the wake gate runs BEFORE comfy starts: a
# release that fails, or whose result cannot be confirmed, answers 503 instead
# of starting comfy on top of the engine that still holds the VRAM.


class _FakeWriter:
    """Minimal StreamWriter double: a rejected wake writes and closes."""

    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.closed = False

    def write(self, data) -> None:
        self.chunks.append(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        return None

    def body(self) -> bytes:
        return b"".join(self.chunks)


class _EofReader:
    """Minimal StreamReader double: no inbound bytes, immediate EOF."""

    async def read(self, _size: int = -1) -> bytes:
        return b""


class _HeadReader:
    """StreamReader double yielding one non-probe request head, then EOF.

    No ``_eof``/``at_eof``: the client has not closed its side, it merely sent
    the request before ``_prepare_upstream`` was called directly in a test.
    """

    def __init__(self, data: bytes = b"GET / HTTP/1.1\r\nHost: proxy\r\n\r\n") -> None:
        self._data = data

    async def read(self, _size: int = -1) -> bytes:
        data, self._data = self._data, b""
        return data


def _comfy_down(monkeypatch) -> None:
    """Comfy never answers: the pre-start pass keeps its pre-start shape."""

    async def snap():
        return None

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)


@pytest.mark.asyncio
async def test_evict_prewake_releases_strata_then_starts_comfy(
    monkeypatch, proxy_listener, allow_test_listener
):
    """RED→GREEN: comfy down + Strata warm + ``evict`` -> ONE Strata release, and
    comfy starts only after it landed.

    On the llama-only head this wake starts comfy immediately and has no Strata
    release path at all; the assertion is on the call sequence (release called
    once, start after it), not on a status field.
    """
    _env(
        monkeypatch,
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
        CARETAKER_COMFY_VRAM_WAIT_SECONDS="15",
    )
    monkeypatch.delenv("CARETAKER_COMFY_EVICT_MIN_TENURE_S", raising=False)

    # comfy is down until this wake starts it; after that it is up and idle.
    state = {"comfy_up": False}

    async def snap():
        if not state["comfy_up"]:
            return None
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    events: list[str] = []
    strata_free = asyncio.Event()

    async def release():
        events.append("strata_release")
        strata_free.set()
        return True

    comfy_mod.set_strata_evict_hook(release)

    async def fake_probe():
        return 5000 if strata_free.is_set() else 500

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", fake_probe)

    async def fake_start():
        # A COMPLETED release is recorded before comfy claims the GPU; a
        # requested-but-unfinished release is not freed memory.
        assert comfy_mod._evict_count == 1, "comfy started before the release completed"
        events.append("comfy_start")
        state["comfy_up"] = True
        return True

    monkeypatch.setattr(comfy_mod, "start_comfy", fake_start)

    async def echo(reader, writer):
        data = await reader.read(100)
        writer.write(data.upper())
        await writer.drain()
        writer.close()

    upstream = await asyncio.start_server(echo, "127.0.0.1", 0)
    allow_test_listener(upstream)
    monkeypatch.setenv(
        "CARETAKER_COMFY_URL", f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
    )
    port = await proxy_listener()

    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"ping")
    await writer.drain()
    assert await asyncio.wait_for(reader.read(100), timeout=15) == b"PING"
    writer.close()
    upstream.close()

    assert events == ["strata_release", "comfy_start"]  # once, and in that order
    assert comfy_mod._evict_count == 1
    assert comfy_mod._last_evict_monotonic is not None


@pytest.mark.asyncio
async def test_evict_prewake_release_failure_reports_and_never_starts(monkeypatch):
    """A failed Strata release is reported (503) and comfy is never started.

    The release verdict is never trusted as proof of free memory: the pass
    degrades to probe-only waiting, never retries the release, and the wake ends
    in the 503 rather than starting comfy over the engine it could not free.
    """
    _env(
        monkeypatch,
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
        CARETAKER_COMFY_VRAM_WAIT_SECONDS="5",
    )
    monkeypatch.delenv("CARETAKER_COMFY_EVICT_MIN_TENURE_S", raising=False)

    async def snap():
        return None  # comfy stays down: this wake must not start it

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    releases: list[int] = []

    async def failing_release():
        releases.append(1)
        raise RuntimeError("strata did not stop")

    comfy_mod.set_strata_evict_hook(failing_release)

    async def low_probe():
        return 500

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", low_probe)

    starts: list[int] = []

    async def fake_start():
        starts.append(1)
        return True

    monkeypatch.setattr(comfy_mod, "start_comfy", fake_start)

    writer = _FakeWriter()
    session = comfy_mod._ProxySession(_HeadReader(), writer)
    assert await comfy_mod._prepare_upstream(session) is False

    body = writer.body()
    assert b"503 Service Unavailable" in body
    assert b"comfy_vram_unavailable" in body
    assert releases == [1]  # one attempt; a failed release is not retried in this wake
    assert starts == []  # never start comfy on top of an engine it could not free
    assert comfy_mod._evict_count == 0
    assert comfy_mod._last_evict_monotonic is None


@pytest.mark.asyncio
async def test_wait_policy_never_releases_strata(monkeypatch):
    """``wait`` stays untouched: no pre-wake release, no eviction, start-first kept."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_WAIT_SECONDS="3",
    )
    monkeypatch.delenv("CARETAKER_COMFY_VRAM_POLICY", raising=False)  # default: wait

    releases: list[int] = []

    async def release():
        releases.append(1)
        return True

    comfy_mod.set_strata_evict_hook(release)

    async def low_probe():
        return 500

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", low_probe)
    _comfy_down(monkeypatch)  # no live queue probe: comfy never answers here

    # The gate itself refuses to release under wait, in the pre-wake shape too.
    assert await comfy_mod._vram_gate(comfy_running=False) is not None
    assert releases == []

    events: list[str] = []

    async def fake_start():
        events.append("comfy_start")
        return True

    monkeypatch.setattr(comfy_mod, "start_comfy", fake_start)

    writer = _FakeWriter()
    session = comfy_mod._ProxySession(_HeadReader(), writer)
    assert await comfy_mod._prepare_upstream(session) is False

    assert b"503 Service Unavailable" in writer.body()
    assert events == ["comfy_start"]  # the historical start-then-gate order
    assert releases == []  # and no release path at all under wait
    assert comfy_mod._evict_count == 0


@pytest.mark.asyncio
async def test_evict_releases_llama_before_strata(monkeypatch):
    """Both candidates armed: llama is released first, Strata only after that
    release completed and the probe still shows a shortfall."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
        CARETAKER_COMFY_VRAM_WAIT_SECONDS="20",
    )
    monkeypatch.delenv("CARETAKER_COMFY_EVICT_MIN_TENURE_S", raising=False)

    _comfy_down(monkeypatch)  # the pre-start pass stays pre-start

    events: list[str] = []

    async def llama():
        events.append("llama")
        return True

    async def strata():
        events.append("strata")
        return True

    comfy_mod.set_llama_evict_hook(llama)
    comfy_mod.set_strata_evict_hook(strata)

    async def fake_probe():
        return 5000 if "strata" in events else 500

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", fake_probe)

    assert await comfy_mod._vram_gate(comfy_running=False) is None
    assert events == ["llama", "strata"]
    assert comfy_mod._evict_count == 2


@pytest.mark.asyncio
async def test_evict_llama_only_frees_enough_and_leaves_strata_alone(monkeypatch):
    """The llama path is unchanged: one llama release, and Strata is never
    touched when that release already freed enough — never both blindly."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
        CARETAKER_COMFY_VRAM_WAIT_SECONDS="20",
    )
    monkeypatch.delenv("CARETAKER_COMFY_EVICT_MIN_TENURE_S", raising=False)

    _comfy_down(monkeypatch)  # the pre-start pass stays pre-start

    events: list[str] = []

    async def llama():
        events.append("llama")
        return True

    async def strata():
        events.append("strata")
        return True

    comfy_mod.set_llama_evict_hook(llama)
    comfy_mod.set_strata_evict_hook(strata)

    async def fake_probe():
        return 5000 if events else 500

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", fake_probe)

    assert await comfy_mod._vram_gate(comfy_running=False) is None
    assert events == ["llama"]  # exactly the previous llama-only sequence
    assert comfy_mod._evict_count == 1
    assert "strata" not in comfy_mod._last_evict_by_engine


@pytest.mark.asyncio
async def test_evict_concurrent_wake_attempts_release_once(monkeypatch):
    """Two wake attempts in flight, one release: ``_vram_gate_lock`` serialises
    the pass, so the second probes AFTER the first release and finds the GPU
    free instead of stacking a second release."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
        CARETAKER_COMFY_VRAM_WAIT_SECONDS="30",
    )
    monkeypatch.delenv("CARETAKER_COMFY_EVICT_MIN_TENURE_S", raising=False)

    _comfy_down(monkeypatch)  # the pre-start pass stays pre-start

    release_started = asyncio.Event()
    let_go = asyncio.Event()
    free = asyncio.Event()
    releases: list[int] = []

    async def slow_release():
        releases.append(1)
        release_started.set()
        await let_go.wait()
        free.set()
        return True

    comfy_mod.set_strata_evict_hook(slow_release)

    async def fake_probe():
        return 5000 if free.is_set() else 500

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", fake_probe)

    first = asyncio.create_task(comfy_mod._vram_gate(comfy_running=False))
    await asyncio.wait_for(release_started.wait(), timeout=5)
    second = asyncio.create_task(comfy_mod._vram_gate(comfy_running=False))
    await asyncio.sleep(0.2)  # second is queued on the gate lock, not releasing
    let_go.set()

    assert await asyncio.wait_for(first, timeout=15) is None
    assert await asyncio.wait_for(second, timeout=15) is None
    assert releases == [1]  # one release for two wake attempts
    assert comfy_mod._evict_count == 1


@pytest.mark.asyncio
async def test_evict_strata_eviction_updates_the_status_counters(monkeypatch):
    """The existing counters record a Strata eviction too; status names the
    armed candidates without leaking command lines or paths."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
        CARETAKER_COMFY_VRAM_WAIT_SECONDS="10",
    )
    monkeypatch.delenv("CARETAKER_COMFY_EVICT_MIN_TENURE_S", raising=False)

    _comfy_down(monkeypatch)  # the pre-start pass stays pre-start

    freed = asyncio.Event()

    async def release():
        freed.set()
        return True

    comfy_mod.set_strata_evict_hook(release)

    async def fake_probe():
        return 5000 if freed.is_set() else 500

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", fake_probe)

    assert await comfy_mod._vram_gate(comfy_running=False) is None
    assert comfy_mod._evict_count == 1
    assert comfy_mod._last_evict_by_engine.get("strata") is not None

    def offline(request):
        raise httpx.ConnectError("offline", request=request)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        comfy_mod.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(offline), **kwargs),
    )
    status = await comfy_mod.astatus()
    assert status["evict_count"] == 1
    assert status["last_evict_epoch"] is not None
    assert status["evict_hook_set"] is True
    assert status["evict_hooks"] == ["strata"]  # engine names only: no commands, no paths
    assert status["evict_in_flight"] is False
    assert status["evict_in_flight_engine"] is None


@pytest.mark.asyncio
async def test_evict_concurrent_wake_rechecks_readiness_inside_the_gate(
    monkeypatch, proxy_listener, allow_test_listener
):
    """Review finding (PR #57): a wake pass must not act on a stale "comfy down".

    Two wakes can both observe comfy down; one starts it and its cache fills the
    GPU again before the other's pass runs. The second pass must recheck
    readiness inside the gate loop, nudge ``/free`` and proceed — not skip the
    queue check on the stale observation, find the GPU short and answer 503.
    """
    _env(
        monkeypatch,
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
        CARETAKER_COMFY_VRAM_WAIT_SECONDS="8",
        CARETAKER_COMFY_MAX_CONCURRENT="2",
    )
    monkeypatch.delenv("CARETAKER_COMFY_EVICT_MIN_TENURE_S", raising=False)

    state = {"comfy_up": False, "cache_loaded": False, "nudged": False, "freed": False}

    async def snap():
        if not state["comfy_up"]:
            return None
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    async def fake_probe():
        if not state["comfy_up"]:
            return 5000 if state["freed"] else 500
        if state["cache_loaded"] and not state["nudged"]:
            return 500  # comfy's own startup/queued job refilled the GPU
        return 5000

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", fake_probe)

    releases: list[int] = []
    freed = asyncio.Event()

    async def release_strata():
        releases.append(1)
        state["freed"] = True
        freed.set()
        return True

    comfy_mod.set_strata_evict_hook(release_strata)

    starts: list[int] = []

    async def fake_start():
        if state["comfy_up"]:
            return True  # the real start_comfy re-probes before starting
        starts.append(1)
        state["comfy_up"] = True
        state["cache_loaded"] = True
        return True

    monkeypatch.setattr(comfy_mod, "start_comfy", fake_start)

    def transport_handler(request):
        if request.url.path == "/free":
            state["nudged"] = True
        return httpx.Response(200, json={})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        comfy_mod.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(transport_handler), **kwargs),
    )

    async def echo(reader, writer):
        data = await reader.read(100)
        writer.write(data.upper())
        await writer.drain()
        writer.close()

    upstream = await asyncio.start_server(echo, "127.0.0.1", 0)
    allow_test_listener(upstream)
    monkeypatch.setenv(
        "CARETAKER_COMFY_URL", f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
    )
    port = await proxy_listener()

    # Wake A observes comfy down and gets through: it releases Strata and starts
    # comfy, whose cache refills the GPU.
    a_reader, a_writer = await asyncio.open_connection("127.0.0.1", port)
    a_writer.write(b"pingA")
    await a_writer.drain()
    await asyncio.wait_for(freed.wait(), timeout=10)  # A's release ran

    # Wake B is accepted while comfy is still down (its readiness observation is
    # the stale one) and has to wait for A's gate pass.
    b_reader, b_writer = await asyncio.open_connection("127.0.0.1", port)
    b_writer.write(b"pingB")
    await b_writer.drain()

    assert await asyncio.wait_for(a_reader.read(100), timeout=20) == b"PINGA"
    assert await asyncio.wait_for(b_reader.read(100), timeout=20) == b"PINGB"
    a_writer.close()
    b_writer.close()
    upstream.close()

    assert starts == [1]  # one real start, not two
    assert releases == [1]  # B did not release another engine on stale knowledge
    assert state["nudged"] is True  # B reclaimed comfy's cache instead
    assert comfy_mod._evict_count == 1


# --- the idle clock counts work, not traffic (operator finding, 2026-12-09) ---
#
# With the wake proxy enabled, every proxied connection used to reset the idle
# clock — including a client that only polls ``GET /queue`` — so Comfy was never
# stopped while ``comfy-mcp`` polled the public port. The documented contract
# (module docstring, mechanism 1) says the queue snapshot is the authority and
# only work resets the timer. These pins use the operator's real shape: a fake
# upstream whose ``/queue`` always reports empty, a client polling the public
# port, and the watcher's own clock.
#
# This inverts the earlier pin ``test_open_connection_blocks_idle_stop`` ("a
# client is connected -> busy"), which is exactly the behaviour that kept Comfy
# alive forever. An open connection is now covered by two narrower things: a
# running job in the queue, and the one-tick deferral for a request that is
# still inside the wake pipeline.


async def _fake_comfy_upstream(allow_test_listener, state=None):
    """A real HTTP upstream standing in for Comfy.

    ``state`` is read on every request, so a pin can move a job into
    ``queue_running`` between two ticks exactly as Comfy would. Polls and
    submissions both answer 200, so a proxied client can really poll and really
    submit. Returns ``(server, port, handler)`` — ``handler`` lets a pin bring
    the backend "back" on the same port, like the real start command does.
    """
    state = {"running": [], "pending": []} if state is None else state

    async def handle(reader, writer):
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                parts = head.split(b"\r\n", 1)[0].decode("latin-1").split()
                path = parts[1].split("?", 1)[0] if len(parts) > 1 else "/"
                # Consume the declared body first: an upstream that answers a
                # half-sent request would make a slow upload untestable.
                body_len = 0
                for line in head.decode("latin-1").split("\r\n")[1:]:
                    name, _sep, value = line.partition(":")
                    if name.strip().lower() == "content-length":
                        body_len = int(value.strip() or 0)
                if body_len:
                    await reader.readexactly(body_len)
                elif "chunked" in head.decode("latin-1").lower():
                    while True:  # consume the chunked body, terminator included
                        size_line = await reader.readuntil(b"\r\n")
                        size = int(size_line.split(b";", 1)[0].strip() or b"0", 16)
                        if size == 0:
                            await reader.readuntil(b"\r\n")  # trailer terminator
                            break
                        await reader.readexactly(size + 2)
                if path.startswith("/queue"):
                    body = json.dumps(
                        {"queue_running": state["running"], "queue_pending": state["pending"]}
                    )
                else:
                    body = json.dumps({"prompt_id": "p1", "number": 1})
                payload = body.encode()
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                    + str(len(payload)).encode()
                    + b"\r\n\r\n"
                    + payload
                )
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    allow_test_listener(server)
    return server, server.sockets[0].getsockname()[1], handle


def _point_comfy_at(monkeypatch, port):
    """Both the probe URL and the forward target are the fake upstream."""
    url = f"http://127.0.0.1:{port}"
    monkeypatch.setenv("CARETAKER_COMFY_URL", url)
    monkeypatch.setenv("CARETAKER_COMFY_INTERNAL_URL", url)


async def _read_response(reader):
    head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10)
    text = head.decode("latin-1")
    length = 0
    for line in text.split("\r\n"):
        if line.lower().startswith("content-length:"):
            length = int(line.split(":", 1)[1])
    body = await asyncio.wait_for(reader.readexactly(length), timeout=10) if length else b""
    return int(text.split()[1]), body


async def _poll_queue(port, *, path="/queue"):
    """One read-only poll through the public (proxied) port."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode())
        await writer.drain()
        return await _read_response(reader)
    finally:
        writer.close()


async def _ui_request(port, *, path="/"):
    """One non-probe request (the Comfy UI) through the public port."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode())
        await writer.drain()
        return await _read_response(reader)
    finally:
        writer.close()


async def _submit_prompt(port, *, path="/prompt"):
    """One job submission through the public (proxied) port."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    body = b'{"prompt": {}}'
    try:
        writer.write(
            f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n".encode()
            + body
        )
        await writer.drain()
        return await _read_response(reader)
    finally:
        writer.close()


async def _wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached in time")


class _StopRecorder:
    """Stand-in for the shell seam that runs the configured start/stop commands
    (the unit-test I/O sandbox forbids spawning one)."""

    def __init__(self):
        self.calls = []
        self.on_start = None

    async def __call__(self, command, *, label):
        self.calls.append((label, command))
        if label == "start" and self.on_start is not None:
            await self.on_start()
        return True

    def labels(self):
        return [label for label, _command in self.calls]


@pytest.mark.asyncio
async def test_polling_client_never_resets_the_idle_clock(
    monkeypatch, caplog, proxy_listener, allow_test_listener
):
    """Red→green for the operator's aikvm3 measurement.

    ``/queue`` is always empty and a client polls the public port. Poll traffic
    must not move the clock, and a poll connection that is still open must not
    keep the watcher from firing — so the configured stop command runs exactly
    once, at the window.
    """
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="5")
    upstream, up_port, _handle = await _fake_comfy_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    port = await proxy_listener()

    # Five poll round-trips, each its own short connection.
    comfy_mod._last_activity_monotonic = time.monotonic()
    clock_before = comfy_mod._last_activity_monotonic
    for _ in range(5):
        status, body = await _poll_queue(port)
        assert status == 200
        assert json.loads(body)["queue_running"] == []
    assert comfy_mod._last_activity_monotonic == clock_before, "a poll reset the idle clock"
    assert shell.calls == []

    # A client that keeps its poll connection open is not activity either: with
    # the budget expired the stop fires — once.
    held_reader, held_writer = await asyncio.open_connection("127.0.0.1", port)
    held_writer.write(b"GET /queue HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    await held_writer.drain()
    assert (await _read_response(held_reader))[0] == 200
    caplog.set_level(logging.INFO, logger="caretaker.comfy")
    comfy_mod._last_activity_monotonic = time.monotonic() - 6  # past the 5 s budget
    assert await comfy_mod._idle_watcher_tick() == "stopped"
    assert shell.calls == [("stop", "echo stop")]  # exactly one stop, one command
    # The operator can see why it went down — one decision line per stop.
    assert caplog.text.count("Comfy stopped after") == 1
    assert "Comfy stopped after 6 s idle" in caplog.text

    held_writer.close()
    upstream.close()


@pytest.mark.asyncio
async def test_job_submission_resets_the_clock_and_never_stops_a_running_job(
    monkeypatch, proxy_listener, allow_test_listener
):
    """Work resets the timer: a recognised submission, and the job it queued.

    The queue snapshot stays the authority — a run in ``queue_running`` is never
    stopped, whatever the clock says.
    """
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="5")
    state = {"running": [], "pending": []}
    upstream, up_port, _handle = await _fake_comfy_upstream(allow_test_listener, state)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    port = await proxy_listener()

    stale = time.monotonic() - 999
    # POST /prompt is a submission: it resets the clock ...
    comfy_mod._last_activity_monotonic = stale
    assert (await _submit_prompt(port))[0] == 200
    assert comfy_mod._last_activity_monotonic > stale
    assert time.monotonic() - comfy_mod._last_activity_monotonic < 5

    # ... so is the prefixed /api/prompt surface ...
    comfy_mod._last_activity_monotonic = stale
    assert (await _submit_prompt(port, path="/api/prompt"))[0] == 200
    assert comfy_mod._last_activity_monotonic > stale

    # ... and the job it queued is what keeps the backend alive: an expired
    # clock must never stop a run in progress.
    state["running"] = [["p1", 1, 0, {}, {}, []]]
    expired = time.monotonic() - 999
    comfy_mod._last_activity_monotonic = expired
    assert await comfy_mod._idle_watcher_tick() == "busy"
    assert shell.calls == []  # never stopped mid-job
    assert comfy_mod._last_activity_monotonic > expired
    upstream.close()


@pytest.mark.asyncio
async def test_a_request_inside_the_wake_pipeline_defers_the_stop(
    monkeypatch, proxy_listener, allow_test_listener
):
    """A client whose request the proxy has accepted but not yet forwarded must
    not have Comfy stopped underneath it.

    This is the narrow replacement for "an open connection is activity": the
    tick defers while a request waits in the pipeline (probe, slot, gate,
    upstream connect) — and, unlike work, a deferral does not move the clock.
    """
    _env(
        monkeypatch,
        CARETAKER_COMFY_IDLE_SECONDS="5",
        CARETAKER_COMFY_MAX_CONCURRENT="1",
        CARETAKER_COMFY_SLOT_WAIT_TIMEOUT="2",
    )
    upstream, up_port, _handle = await _fake_comfy_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    port = await proxy_listener()

    # The first client takes the single slot and keeps it (it is being served).
    # A non-probe request: passive polls skip the slot/gate path entirely
    # (caretaker#104), and this pin is about a queued *request*.
    holder_reader, holder_writer = await asyncio.open_connection("127.0.0.1", port)
    holder_writer.write(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    await holder_writer.drain()
    assert (await _read_response(holder_reader))[0] == 200
    assert comfy_mod._slot_active == 1

    # The second client is accepted and waits for the slot: its request has not
    # reached Comfy yet, so the idle release must not cut it off.
    waiter_reader, waiter_writer = await asyncio.open_connection("127.0.0.1", port)
    waiter_writer.write(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    await waiter_writer.drain()
    await _wait_until(lambda: comfy_mod._slot_waiting == 1)
    await _wait_until(lambda: comfy_mod._idle_holds == 1)

    clock = time.monotonic() - 999
    comfy_mod._last_activity_monotonic = clock
    assert await comfy_mod._idle_watcher_tick() == "deferred"
    assert comfy_mod._last_activity_monotonic == clock, "a deferral moved the idle clock"
    assert shell.calls == []

    # The waiter's slot budget runs out; it is answered and the pipeline drains.
    assert (await _read_response(waiter_reader))[0] == 503
    await _wait_until(lambda: comfy_mod._idle_holds == 0)
    waiter_writer.close()
    holder_writer.close()
    upstream.close()


@pytest.mark.asyncio
async def test_idle_stop_is_followed_by_a_wake_on_the_next_connection(
    monkeypatch, proxy_listener, allow_test_listener
):
    """The wake path survives the new clock: an idle-stopped Comfy is started
    again by the next non-probe request, immediately after the stop — while a
    passive poll to the stopped backend answers 503 without waking it
    (caretaker#104)."""
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="5")
    state = {"running": [], "pending": [], "up": True}
    upstream, up_port, _handle = await _fake_comfy_upstream(allow_test_listener, state)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)

    # "Down" is the fake's own readiness flag, not a closed port: a probe of a
    # closed listener is real I/O the unit sandbox rejects, and the wake path is
    # what this pin is about.
    probe = comfy_mod._queue_snapshot

    async def snapshot(timeout_s=5.0):
        if not state["up"]:
            return None
        return await probe(timeout_s=timeout_s)

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snapshot)
    port = await proxy_listener()

    # The watcher stops an idle Comfy (the stop command is configured).
    comfy_mod._last_activity_monotonic = time.monotonic() - 6
    assert await comfy_mod._idle_watcher_tick() == "stopped"
    assert shell.calls == [("stop", "echo stop")]

    # The stop command "ran": Comfy is down until the start command runs.
    state["up"] = False

    async def restart_upstream():
        state["up"] = True

    shell.on_start = restart_upstream

    # A passive poll neither wakes ComfyUI nor runs anything else: 503.
    status, body = await _poll_queue(port)
    assert status == 503
    assert json.loads(body)["error"] == "comfy_not_running"
    assert shell.calls == [("stop", "echo stop")]

    # The Comfy UI request is not passive: it wakes the backend and gets served.
    status, body = await _ui_request(port)
    assert status == 200
    assert json.loads(body)["prompt_id"] == "p1"
    assert shell.calls == [("stop", "echo stop"), ("start", "echo start")]
    upstream.close()


@pytest.mark.asyncio
async def test_zero_budget_still_disables_the_stop_under_polling_traffic(
    monkeypatch, proxy_listener, allow_test_listener
):
    """``IDLE_SECONDS=0`` stays the documented "never stop" switch, whatever
    traffic the public port carries."""
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="0")
    upstream, up_port, _handle = await _fake_comfy_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    port = await proxy_listener()

    comfy_mod._last_activity_monotonic = time.monotonic() - 999
    assert (await _poll_queue(port))[0] == 200
    assert await comfy_mod._idle_watcher_tick() == "off"
    assert shell.calls == []
    upstream.close()


async def _keepalive_request(reader, writer, method, path, body=b""):
    """One request/response exchange on an existing connection."""
    head = f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
    if body:
        head += f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
    writer.write(head.encode() + b"\r\n" + body)
    await writer.drain()
    status, payload = await _read_response(reader)
    return status, payload


@pytest.mark.asyncio
async def test_probe_primed_keepalive_cannot_carry_a_submission_on_the_same_socket(
    monkeypatch, proxy_listener, allow_test_listener
):
    """caretaker#104 review: a pooled client's probe cannot carry a submission.

    A probe connection is forwarded without a slot/VRAM gate, so it must never
    forward a later request on the same socket: the plain HTTP probe carries
    ``Connection: close`` and is single-request. The client's pooled submission
    therefore lands on a fresh connection through the normal path, where the
    work marker still fires.
    """
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="5")
    upstream, up_port, _handle = await _fake_comfy_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    port = await proxy_listener()

    comfy_mod._last_activity_monotonic = time.monotonic() - 999
    stale = comfy_mod._last_activity_monotonic

    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        # The poll on this socket is traffic and must not move the clock.
        assert (await _keepalive_request(reader, writer, "GET", "/queue"))[0] == 200
        assert comfy_mod._last_activity_monotonic == stale, "a keep-alive poll moved the clock"

        # Reusing the probe-primed socket for a submission is refused: the
        # connection closes instead of forwarding it ungated.
        writer.write(
            b"POST /prompt HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}"
        )
        with contextlib.suppress(ConnectionError):
            await writer.drain()
        try:
            data = await asyncio.wait_for(reader.read(4096), timeout=2)
        except (ConnectionResetError, ConnectionAbortedError):
            data = b""
        assert data == b""
        assert comfy_mod._last_activity_monotonic == stale
    finally:
        writer.close()

    # The fresh connection's submission is work and must move the clock.
    status, body = await _submit_prompt(port)
    assert status == 200
    assert json.loads(body)["prompt_id"] == "p1"
    assert comfy_mod._last_activity_monotonic > stale
    assert time.monotonic() - comfy_mod._last_activity_monotonic < 5
    upstream.close()


@pytest.mark.asyncio
async def test_handoff_to_the_pump_keeps_deferring_until_the_request_is_read(
    monkeypatch, proxy_listener, allow_test_listener
):
    """Review finding 2: the guard must survive the handoff to the pump.

    A client whose request has not been read yet (its bytes may already be
    buffered, or not sent at all) is exactly the gap between
    ``_prepare_upstream`` returning and the pump's first classification. A stop
    there would kill a submission Comfy never saw, so the tick defers — and the
    deferral still does not move the clock.
    """
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="5")
    upstream, up_port, _handle = await _fake_comfy_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    port = await proxy_listener()

    comfy_mod._last_activity_monotonic = time.monotonic() - 999
    stale = comfy_mod._last_activity_monotonic

    # Connected, upstream piped, and nothing classified yet: the client has
    # started a non-probe request head but not completed it. (A silent client
    # no longer even reaches the slot/pump path — caretaker#104 closes it after
    # CARETAKER_COMFY_HEAD_TIMEOUT without waking.)
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(b"POST /pro")
        await writer.drain()
        await _wait_until(lambda: comfy_mod._slot_active == 1)
        assert comfy_mod._idle_holds == 1
        assert await comfy_mod._idle_watcher_tick() == "deferred"
        assert comfy_mod._last_activity_monotonic == stale
        assert shell.calls == []

        # The rest of the submission (on this socket) arrives, is classified,
        # resets the clock and drops the guard.
        writer.write(b"mpt HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}")
        await writer.drain()
        assert (await _read_response(reader))[0] == 200
        assert comfy_mod._last_activity_monotonic > stale
        await _wait_until(lambda: comfy_mod._idle_holds == 0)
    finally:
        writer.close()
    upstream.close()


def test_work_sniffer_tracks_the_whole_request_and_its_boundaries():
    """The framer's contract, including what it deliberately does not handle.

    Body bytes are never parsed, a submission counts when its body is complete,
    a poll never arms the deferral, and the two kinds of framing it cannot
    follow (a chunked body, a ``/ws`` upgrade) end classification instead of
    guessing — best effort at the head, and the queue snapshot stays the
    authority.
    """
    marks = []
    sniff = comfy_mod._WorkSniffer(lambda: marks.append(1))

    # A poll is classified at once and never holds the release.
    sniff.feed(b"GET /queue HTTP/1.1\r\nHost: x\r\n\r\n")
    assert sniff.decided is True
    assert sniff.pending_body is False
    assert marks == []

    # A submission counts when its BODY is complete, not when its head lands.
    sniff.feed(b"POST /prompt HTTP/1.1\r\nContent-Length: 10\r\n\r\n12345")
    assert sniff.pending_body is True
    assert marks == []
    sniff.feed(b"67890")
    assert sniff.pending_body is False
    assert marks == [1]

    # A head that arrives in fragments is a message in progress: the release
    # must not be able to land inside it, even between two requests.
    sniff.feed(b"POST /pro")
    assert sniff.in_message is True  # partial head buffered
    sniff.feed(b"mpt HTTP/1.1\r\nContent-Le")
    assert sniff.in_message is True
    sniff.feed(b"ngth: 2\r\n\r\n{}")
    assert sniff.in_message is False  # complete request: between requests again
    assert marks == [1, 1]

    # A body that looks exactly like a submission is still a body: never parsed.
    marks.clear()
    body = b"POST /prompt HTTP/1.1\r\n\r\n"
    sniff.feed(
        b"POST /interrupt HTTP/1.1\r\nContent-Length: "
        + str(len(body)).encode()
        + b"\r\n\r\n"
        + body
    )
    assert marks == []  # /interrupt is not work, and its body was skipped

    # Two requests in one chunk (pipelining / keep-alive) are both classified.
    marks.clear()
    sniff.feed(b"GET /queue HTTP/1.1\r\n\r\nPOST /api/prompt HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}")
    assert marks == [1]

    # A chunked body is followed through its terminator: the request is in
    # progress (so the release is held) until the last chunk, and only then is
    # it work — a streamed submission is not marked at its head either.
    marks.clear()
    sniff = comfy_mod._WorkSniffer(lambda: marks.append(1))
    sniff.feed(b"POST /prompt HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n")
    assert sniff.decided is True
    assert sniff.in_message is True and sniff.pending_body is True
    assert marks == []  # nothing received yet but the head
    sniff.feed(b"a\r\n")
    assert sniff.in_message is True and marks == []
    sniff.feed(b"0" * 10)  # chunk data, split so the framing arrives later
    assert sniff.in_message is True and marks == []
    sniff.feed(b"\r\nb\r\n")
    assert sniff.in_message is True and marks == []  # second chunk still open
    sniff.feed(b"12345678901\r\n0\r\n\r\n")
    assert sniff.in_message is False
    assert sniff.pending_body is False
    assert marks == [1]  # the terminating chunk completed the submission

    # Round-5 review: the chunk-size CRLF itself can be split by TCP. Searching
    # only the new bytes spliced the saved prefix onto the chunk content and
    # "failed" a perfectly valid size line, marking work early and dropping the
    # hold mid-stream.
    marks.clear()
    sniff = comfy_mod._WorkSniffer(lambda: marks.append(1))
    sniff.feed(b"POST /prompt HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n")
    sniff.feed(b"2\r")  # half of the size line's CRLF
    assert sniff.in_message is True and marks == []
    sniff.feed(b"\n{}")  # the rest of the CRLF, then the chunk data
    assert sniff.in_message is True and marks == []
    sniff.feed(b"\r\n0")  # chunk closed, last-chunk size
    assert sniff.in_message is True and marks == []
    sniff.feed(b"\r\n\r\n")  # terminator: only now is it work
    assert sniff.in_message is False
    assert marks == [1]

    # A transfer coding other than chunked is framing the framer cannot follow:
    # marked best effort at the head, then classification stops (never a hold it
    # cannot justify).
    marks.clear()
    sniff = comfy_mod._WorkSniffer(lambda: marks.append(1))
    sniff.feed(b"POST /prompt HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n")
    assert marks == [1]
    assert sniff.decided is True
    assert sniff.in_message is False

    # A /ws upgrade ends the HTTP message stream: no more heads, no hold.
    marks.clear()
    sniff = comfy_mod._WorkSniffer(lambda: marks.append(1))
    sniff.feed(b"GET /ws?sid=1 HTTP/1.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
    assert marks == []
    assert sniff.decided is True
    assert sniff.pending_body is False


@pytest.mark.asyncio
async def test_slow_submission_body_is_never_cut_off(
    monkeypatch, proxy_listener, allow_test_listener
):
    """Review finding (round 2): a body that outlives the idle budget.

    With a one-second budget, a ``POST /prompt`` whose body streams in for
    longer than that must never be cut off by the idle release — the request is
    work, and it counts when it is *fully received*. Once the upload completes
    and the queue stays empty, the window is measured from the completed
    submission, so the stop fires afterwards.
    """
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="1")
    upstream, up_port, _handle = await _fake_comfy_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    port = await proxy_listener()

    # A plain poll on its own connection neither defers nor resets the clock.
    comfy_mod._last_activity_monotonic = time.monotonic()
    clock_before = comfy_mod._last_activity_monotonic
    assert (await _poll_queue(port))[0] == 200
    assert comfy_mod._idle_holds == 0, "a poll held the idle release"
    assert comfy_mod._last_activity_monotonic == clock_before

    # A submission whose body takes longer than the budget to arrive.
    payload = b'{"prompt": {"1": {"class_type": "KSampler"}}}'
    head = (
        b"POST /prompt HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        b"Content-Length: " + str(len(payload)).encode() + b"\r\n\r\n"
    )
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(head + payload[:8])
        await writer.drain()
        await _wait_until(lambda: comfy_mod._idle_holds == 1)

        # The clock is already past its budget while the body is still arriving.
        comfy_mod._last_activity_monotonic = time.monotonic() - 2
        for chunk in (payload[8:16], payload[16:24]):
            assert await comfy_mod._idle_watcher_tick() == "deferred"
            assert shell.calls == []  # the upload is not cut off
            await asyncio.sleep(0.5)  # three chunks > the 1 s budget
            writer.write(chunk)
            await writer.drain()
            assert await comfy_mod._idle_watcher_tick() == "deferred"  # still incomplete

        # The last chunk completes the submission: the deferral ends with it.
        await asyncio.sleep(0.5)
        writer.write(payload[24:])
        await writer.drain()
        assert (await _read_response(reader))[0] == 200  # the upstream saw it all
        await _wait_until(lambda: comfy_mod._idle_holds == 0)
        assert shell.calls == []

        # Completed submission + empty queue: the budget runs from completion.
        assert await comfy_mod._idle_watcher_tick() == "idle"  # just submitted
        await asyncio.sleep(1.1)
        assert await comfy_mod._idle_watcher_tick() == "stopped"
        assert shell.calls == [("stop", "echo stop")]
    finally:
        writer.close()
    upstream.close()


@pytest.mark.asyncio
async def test_a_stalled_upload_holds_only_until_the_silence_budget(
    monkeypatch, proxy_listener, allow_test_listener
):
    """A body that never completes (stalled client, or a Content-Length that
    lies) defers the release, but only until the connection-silence budget
    closes the pipe — bounded, never an unbounded pin."""
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="1")
    monkeypatch.setenv("CARETAKER_COMFY_CONN_IDLE_TIMEOUT", "1")
    upstream, up_port, _handle = await _fake_comfy_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    port = await proxy_listener()

    _reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        # Claims 40 bytes, sends 2, then goes quiet mid-upload.
        writer.write(
            b"POST /prompt HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 40\r\n\r\n{}"
        )
        await writer.drain()
        await _wait_until(lambda: comfy_mod._idle_holds == 1)

        comfy_mod._last_activity_monotonic = time.monotonic() - 2
        assert await comfy_mod._idle_watcher_tick() == "deferred"
        assert shell.calls == []

        # The silence budget closes the pipe and releases the hold.
        await _wait_until(lambda: comfy_mod._idle_holds == 0, timeout=5)
        assert await comfy_mod._idle_watcher_tick() == "stopped"
        assert shell.calls == [("stop", "echo stop")]
    finally:
        writer.close()
    upstream.close()


@pytest.mark.asyncio
async def test_fragmented_submission_header_is_never_cut_off(
    monkeypatch, proxy_listener, allow_test_listener
):
    """Review finding (round 3): a head that arrives in several chunks.

    On a keep-alive socket that has already served a non-probe request, a
    ``POST /prompt`` head that is still being assembled is a request in
    progress: the idle release must not land inside it. (A passive-probe
    connection is single-request since caretaker#104, so the warm socket here
    uses a non-probe ``GET /``.)
    """
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="1")
    upstream, up_port, _handle = await _fake_comfy_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    port = await proxy_listener()

    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        # The socket is warm from a completed non-probe request: the framer is between
        # requests, so nothing delays a stop yet.
        assert (await _keepalive_request(reader, writer, "GET", "/"))[0] == 200
        await _wait_until(lambda: comfy_mod._idle_holds == 0)

        # Now a submission whose HEAD arrives in pieces, clock already expired.
        comfy_mod._last_activity_monotonic = time.monotonic() - 2
        body = b'{"prompt": {}}'
        for fragment in (
            b"POST /pro",
            b"mpt HTTP/1.1\r\nHost: 127.0.0.1\r\n",
            b"Content-Type: application/json\r\n",
        ):
            writer.write(fragment)
            await writer.drain()
            await _wait_until(lambda: comfy_mod._idle_holds == 1)
            assert await comfy_mod._idle_watcher_tick() == "deferred"
            assert shell.calls == []  # the half-sent head is not cut off

        writer.write(b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        await writer.drain()
        status, payload = await _read_response(reader)
        assert status == 200
        assert json.loads(payload)["prompt_id"] == "p1"
        await _wait_until(lambda: comfy_mod._idle_holds == 0)

        # Complete request + empty queue: the budget runs from the submission.
        await asyncio.sleep(1.1)
        assert await comfy_mod._idle_watcher_tick() == "stopped"
        assert shell.calls == [("stop", "echo stop")]
    finally:
        writer.close()
    upstream.close()


def _chunk(data):
    """One HTTP/1.1 chunked-body chunk."""
    return f"{len(data):x}\r\n".encode() + data + b"\r\n"


@pytest.mark.asyncio
async def test_slow_chunked_submission_is_never_cut_off(
    monkeypatch, proxy_listener, allow_test_listener
):
    """Review finding (round 4): a streamed (chunked) submission.

    httpx sends ``Transfer-Encoding: chunked`` for a streamed body, so this is
    not a theoretical client shape. The chunked framing is followed through its
    terminating chunk: the release is held for the whole stream and the
    submission counts as work when — and only when — it is complete.
    """
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="1")
    upstream, up_port, _handle = await _fake_comfy_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    port = await proxy_listener()

    parts = [b'{"prompt"', b': {"1"', b': {}}}']
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(
            b"POST /prompt HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
            + _chunk(parts[0])
        )
        await writer.drain()
        await _wait_until(lambda: comfy_mod._idle_holds == 1)

        comfy_mod._last_activity_monotonic = time.monotonic() - 2  # budget spent
        for part in parts[1:]:
            assert await comfy_mod._idle_watcher_tick() == "deferred"
            assert shell.calls == []  # the chunked upload is not cut off
            await asyncio.sleep(0.6)  # two chunks > the 1 s budget
            # The size line's CRLF straddles two writes on purpose: TCP may
            # split it, and the framer has to survive that.
            size_line = f"{len(part):x}\r".encode()
            writer.write(size_line)
            await writer.drain()
            await asyncio.sleep(0.02)
            writer.write(b"\n" + part + b"\r\n")
            await writer.drain()
            assert await comfy_mod._idle_watcher_tick() == "deferred"

        # The terminating chunk completes the request; only now is it work.
        await asyncio.sleep(0.6)
        writer.write(b"0\r\n\r\n")
        await writer.drain()
        status, payload = await _read_response(reader)
        assert status == 200
        assert json.loads(payload)["prompt_id"] == "p1"
        await _wait_until(lambda: comfy_mod._idle_holds == 0)
        assert shell.calls == []

        await asyncio.sleep(1.1)
        assert await comfy_mod._idle_watcher_tick() == "stopped"
        assert shell.calls == [("stop", "echo stop")]
    finally:
        writer.close()
    upstream.close()


# --- connection lifecycle: a disconnected client must not leak a socket or a
# --- hold (operator finding caretaker#60, 2026-12-09)
#
# `_handle_client` waited for BOTH directions to finish before it let go of the
# slot, and the client socket was only closed by the upstream→client pump. With
# a client that disconnects after its response (what a polling client does), the
# upstream direction keeps waiting for the next message — so the accepted socket
# stays in CLOSE-WAIT, the only proxy slot stays taken, and every later client
# queues behind it with its own hold open. The tick then defers forever, silently.


def _close_wait_sockets(port):
    """Count this process' CLOSE-WAIT sockets on ``port`` (from /proc/net/tcp*).

    State 08 is TCP_CLOSE_WAIT: the peer sent FIN and we have not closed, which
    is exactly what the operator measured on aikvm3."""
    total = 0
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(path, encoding="ascii") as handle:
                rows = handle.read().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            fields = row.split()
            if len(fields) < 4 or fields[3] != "08":
                continue
            try:
                local_port = int(fields[1].rsplit(":", 1)[1], 16)
            except (IndexError, ValueError):
                continue
            if local_port == port:
                total += 1
    return total


async def _fake_comfy_keeps_connections(allow_test_listener, state=None):
    """A fake upstream that behaves like a keep-alive server after our FIN.

    Comfy does not close a half-closed keep-alive connection promptly (that is
    what the operator observed), so the proxy must not depend on it: this fake
    answers a complete request and then merely stops reading, holding the socket
    open, while a peer that vanished leaves it waiting.
    """
    state = {"running": [], "pending": []} if state is None else state

    async def handle(reader, writer):
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                body_len = 0
                for line in head.decode("latin-1").split("\r\n")[1:]:
                    name, _sep, value = line.partition(":")
                    if name.strip().lower() == "content-length":
                        body_len = int(value.strip() or 0)
                if body_len:
                    await reader.readexactly(body_len)
                payload = json.dumps(
                    {"queue_running": state["running"], "queue_pending": state["pending"]}
                ).encode()
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                    + str(len(payload)).encode()
                    + b"\r\n\r\n"
                    + payload
                )
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            # The peer went away: keep the connection open, like a keep-alive
            # server that has not noticed (or does not care). Longer than any
            # assertion window here, so a leaked side is visible rather than
            # resolved by this fake going away.
            await asyncio.sleep(30)
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    allow_test_listener(server)
    return server, server.sockets[0].getsockname()[1]


@pytest.mark.asyncio
async def test_client_that_gives_up_without_a_slot_is_closed_at_once(
    monkeypatch, proxy_listener, allow_test_listener
):
    """Operator finding #60, in the shape that actually leaks.

    A pooled keep-alive client holds the only slot. A second client queues for
    it and then gives up (its FIN is what ``curl`` sends when it times out).
    Nothing reads the client socket while it waits, so the handler used to leave
    it in CLOSE-WAIT with its hold open for the whole slot budget — and that
    pair is what kept the idle stop deferred forever.

    The probe below is the operator's own evidence: state ``08`` on the proxy
    port, ``_idle_holds > 0``, and a tick that answers ``deferred``.
    """
    _env(
        monkeypatch,
        CARETAKER_COMFY_IDLE_SECONDS="1",
        CARETAKER_COMFY_MAX_CONCURRENT="1",
        CARETAKER_COMFY_SLOT_WAIT_TIMEOUT="30",
    )
    upstream, up_port = await _fake_comfy_keeps_connections(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    port = await proxy_listener()

    # The pooled client: one successful non-probe request (a passive poll skips
    # the slot path since caretaker#104), then it stays connected and idle.
    pooled_reader, pooled_writer = await asyncio.open_connection("127.0.0.1", port)
    pooled_writer.write(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    await pooled_writer.drain()
    assert (await _read_response(pooled_reader))[0] == 200
    assert comfy_mod._slot_active == 1
    assert comfy_mod._idle_holds == 0  # an idle keep-alive connection never holds

    # The impatient client: queued for the slot, then gone.
    waiter_reader, waiter_writer = await asyncio.open_connection("127.0.0.1", port)
    waiter_writer.write(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    await waiter_writer.drain()
    await _wait_until(lambda: comfy_mod._slot_waiting == 1)
    assert comfy_mod._idle_holds == 1

    waiter_writer.close()
    await waiter_writer.wait_closed()
    waiter_reader.feed_eof()

    # Its socket, its hold and its place in the queue go within a tick.
    await _wait_until(lambda: comfy_mod._idle_holds == 0, timeout=2)
    await _wait_until(lambda: comfy_mod._slot_waiting == 0, timeout=2)
    await _wait_until(lambda: _close_wait_sockets(port) == 0, timeout=2)
    assert comfy_mod._slot_active == 1  # the pooled client still owns its slot

    # Nothing is waiting any more, so the idle stop is reachable again.
    comfy_mod._last_activity_monotonic = time.monotonic() - 2
    assert await comfy_mod._idle_watcher_tick() == "stopped"
    assert shell.calls == [("stop", "echo stop")]
    pooled_writer.close()
    upstream.close()


@pytest.mark.asyncio
async def test_a_disconnected_client_does_not_pin_the_only_slot(
    monkeypatch, proxy_listener, allow_test_listener
):
    """The hung-client symptom of #60, in its own right.

    MAX_CONCURRENT=1: a client that disconnects mid-request must not keep the
    only slot, or the next client waits for it while holding a deferral of its
    own — which is how the idle stop became unreachable.
    """
    _env(
        monkeypatch,
        CARETAKER_COMFY_IDLE_SECONDS="1",
        CARETAKER_COMFY_MAX_CONCURRENT="1",
        CARETAKER_COMFY_SLOT_WAIT_TIMEOUT="5",
    )
    upstream, up_port = await _fake_comfy_keeps_connections(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    port = await proxy_listener()

    # A client that starts a submission and vanishes mid-body.
    first_reader, first_writer = await asyncio.open_connection("127.0.0.1", port)
    first_writer.write(
        b"POST /prompt HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 40\r\n\r\n{}"
    )
    await first_writer.drain()
    await asyncio.sleep(0.2)
    first_writer.close()
    await first_writer.wait_closed()
    first_reader.feed_eof()

    # The next client must be served, not queued behind a dead connection.
    await _wait_until(lambda: comfy_mod._slot_active == 0, timeout=2)
    status, _body = await asyncio.wait_for(_poll_queue(port), timeout=3)
    assert status == 200

    await _wait_until(lambda: comfy_mod._idle_holds == 0, timeout=5)
    assert comfy_mod._idle_holds == 0
    assert _close_wait_sockets(port) == 0

    comfy_mod._last_activity_monotonic = time.monotonic() - 2
    assert await comfy_mod._idle_watcher_tick() == "stopped"
    assert shell.calls == [("stop", "echo stop")]
    upstream.close()


@pytest.mark.asyncio
async def test_deferral_is_logged_and_bounded(monkeypatch, caplog, proxy_listener, allow_test_listener):
    """A silent client must not be able to defer the stop forever, silently.

    The deferral is correct for a real upload, so it logs why it happened; a
    hold older than ``CARETAKER_COMFY_REQUEST_MAX_SECONDS`` is either a stuck
    socket or a stalled client, and that one no longer defers the stop.
    """
    _env(
        monkeypatch,
        CARETAKER_COMFY_IDLE_SECONDS="1",
        CARETAKER_COMFY_REQUEST_MAX_SECONDS="1",
    )
    upstream, up_port, _handle = await _fake_comfy_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    port = await proxy_listener()
    caplog.set_level(logging.INFO, logger="caretaker.comfy")

    # A client that sends half a request head and then goes quiet for good.
    _reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"POST /pro")
    await writer.drain()
    await _wait_until(lambda: comfy_mod._idle_holds == 1)

    comfy_mod._last_activity_monotonic = time.monotonic() - 2
    assert await comfy_mod._idle_watcher_tick() == "deferred"
    assert shell.calls == []
    assert caplog.text.count("Comfy stop deferred: 1 connection(s) mid-request") == 1

    # Past the bound the deferral stops: a stuck request cannot mute the release.
    await asyncio.sleep(1.1)
    assert await comfy_mod._idle_watcher_tick() == "stopped"
    assert shell.calls == [("stop", "echo stop")]
    assert "older than 1s" in caplog.text
    writer.close()
    upstream.close()



@pytest.mark.asyncio
async def test_a_half_closing_client_still_gets_its_answer(
    monkeypatch, proxy_listener, allow_test_listener
):
    """Review finding (caretaker#60 round): a complete request's answer.

    A client may close its write side once the request is forwarded and still
    read the answer (RFC 9112 §9.6). The pump used to cancel the response
    direction the moment the client's side ended, so that answer was dropped —
    and the socket/CLOSE-WAIT bookkeeping must not turn that into a lost
    response. The upstream answers late, so the FIN is guaranteed to arrive
    first.
    """
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="1")
    request_seen = asyncio.Event()

    async def slow_upstream(reader, writer):
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                # Only the *proxied* request is delayed: the caretaker's own
                # health probe also comes through here, and the client must
                # half-close after its request was forwarded, not before.
                if b"proxied" in head:
                    request_seen.set()
                    await asyncio.sleep(0.3)  # the client's FIN lands in here
                payload = b'{"queue_running": [], "queue_pending": []}'
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                    + str(len(payload)).encode()
                    + b"\r\n\r\n"
                    + payload
                )
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        finally:
            writer.close()

    upstream = await asyncio.start_server(slow_upstream, "127.0.0.1", 0)
    allow_test_listener(upstream)
    _point_comfy_at(monkeypatch, upstream.sockets[0].getsockname()[1])
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    port = await proxy_listener()

    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"GET /queue?proxied=1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    await writer.drain()
    await asyncio.wait_for(request_seen.wait(), timeout=5)  # forwarded ...
    writer.write_eof()  # ... and only now does the client half-close

    status, body = await asyncio.wait_for(_read_response(reader), timeout=5)
    assert status == 200
    assert json.loads(body)["queue_running"] == []
    # The hold went with the client's side, so the stop is not deferred.
    await _wait_until(lambda: comfy_mod._idle_holds == 0, timeout=2)
    writer.close()
    upstream.close()


@pytest.mark.asyncio
async def test_an_incomplete_request_is_closed_without_waiting_for_an_answer(
    monkeypatch, proxy_listener, allow_test_listener
):
    """The other half of the same rule: no request, no answer, no wait.

    A client that leaves mid-request has nothing coming, so its socket must not
    sit for the close grace — that is the CLOSE-WAIT the operator measured.
    """
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="1", CARETAKER_COMFY_CLOSE_GRACE="30")
    upstream, up_port = await _fake_comfy_keeps_connections(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    port = await proxy_listener()

    _reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"POST /prompt HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 40\r\n\r\n{}")
    await writer.drain()
    await asyncio.sleep(0.2)
    writer.close()
    await writer.wait_closed()

    # Even with a 30 s grace configured, an unfinished request closes at once.
    await _wait_until(lambda: _close_wait_sockets(port) == 0, timeout=2)
    await _wait_until(lambda: comfy_mod._idle_holds == 0, timeout=2)
    upstream.close()


# --- caretaker#62: a slot may not outlive the sockets that held it
#
# The operator measured ``slot_active=1`` with ESTAB 0 and CLOSE-WAIT 1, the
# waiting clients decaying (2 -> 1 -> 0) as they gave up, NO "deferred" line
# (no hold was open) and no idle stop. The slot belongs to a session, and a
# session only ends when its handler's ``finally`` runs or a pipe ends. Both
# pipes write with an unbounded ``await writer.drain()``, so a peer that stops
# reading blocks a direction where it can no longer read: that pipe never sees
# the client's FIN, and once the reader's buffer saturates the transport stops
# reading the socket altogether. The session then lives on with a dead client
# and keeps the slot — the exact state the operator found, permanent until a
# restart because nothing else owned that permit.


class _GoneReader(_EofReader):
    """A reader whose peer already sent FIN (``_eof`` set, nothing buffered)."""

    _eof = True


async def _stalled_comfy_upstream(allow_test_listener):
    """Accept, never read, and keep sending: both proxy pipes end up writing.

    That is what a slot stuck behind an unbounded drain needs: one direction is
    blocked writing TO this upstream (which is not reading), the other blocked
    writing to a client that gave up. Small socket buffers make the saturation
    immediate and deterministic instead of depending on a multi-megabyte
    payload.
    """
    async def handle(reader, writer):
        sock = writer.get_extra_info("socket")
        for option, size in (("SO_RCVBUF", 2048), ("SO_SNDBUF", 2048)):
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.SOL_SOCKET, getattr(socket, option), size)
        try:
            while True:
                writer.write(b"z" * 65536)
                await writer.drain()
        except (ConnectionError, OSError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    allow_test_listener(server)
    return server, server.sockets[0].getsockname()[1]


def _stop_reading(writer) -> None:
    """Shrink this side's receive window so the proxy's writes to it stall."""
    sock = writer.get_extra_info("socket")
    with contextlib.suppress(OSError):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2048)


@pytest.mark.asyncio
async def test_a_slot_does_not_outlive_a_client_whose_pipes_are_blocked(
    monkeypatch, proxy_listener, allow_test_listener
):
    """Red->green for caretaker#62, in the shape the operator measured.

    One complete request is forwarded, then the client half-closes (FIN, what a
    browser tab or a ``curl`` that gave up leaves behind) and stops reading.
    Comfy is not reading that request, so the client->upstream pipe blocks in
    ``drain()`` and never observes the FIN; the response direction blocks
    writing to the client for the same reason. The hold is already closed (the
    request was complete), so the tick neither deferred nor knew: the only
    concurrency permit was gone for good.
    """
    _env(
        monkeypatch,
        CARETAKER_COMFY_MAX_CONCURRENT="1",
        # The request side of a gone client is released by the silence budget,
        # so the pin configures that budget small instead of waiting five
        # minutes of wall clock.
        CARETAKER_COMFY_CONN_IDLE_TIMEOUT="1",
    )
    upstream, up_port = await _stalled_comfy_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    port = await proxy_listener()

    _reader, writer = await asyncio.open_connection("127.0.0.1", port)
    _stop_reading(writer)
    body = b"q" * 8000
    writer.write(
        b"POST /prompt HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 8000\r\n\r\n" + body
    )
    await writer.drain()  # forwarded: the upstream absorbs ~2 KB and reads no more
    await _wait_until(lambda: comfy_mod._slot_active == 1, timeout=2)
    await _wait_until(lambda: comfy_mod._idle_holds == 0, timeout=2)  # the silent state: slot, no hold
    writer.write_eof()  # the client is gone, without ever reading the answer

    # A slot cannot outlive the sockets that held it, whatever the pipes do.
    await _wait_until(lambda: comfy_mod._slot_active == 0, timeout=5)
    await _wait_until(lambda: not comfy_mod._live_sessions, timeout=8)
    await _wait_until(lambda: _close_wait_sockets(port) == 0, timeout=8)
    await asyncio.sleep(0.2)  # let the fake upstream's handler see the closed peer
    upstream.close()


@pytest.mark.asyncio
async def test_a_slot_behind_a_blocked_pipe_is_bounded_by_the_silence_budget(
    monkeypatch, proxy_listener, allow_test_listener
):
    """The other half: the client's FIN is not even readable.

    A stalled upload saturates the reader's buffer, so the transport stops
    reading the socket and the peer's FIN stays in the kernel. No liveness probe
    can see it, so the *write* side has to be bounded: a peer that has accepted
    no byte for ``CARETAKER_COMFY_CONN_IDLE_TIMEOUT`` is as dead as a silent
    reader, and ending the pipe is what folds the session and returns the slot.
    """
    _env(
        monkeypatch,
        CARETAKER_COMFY_MAX_CONCURRENT="1",
        CARETAKER_COMFY_CONN_IDLE_TIMEOUT="1",
    )
    upstream, up_port = await _stalled_comfy_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    port = await proxy_listener()

    _reader, writer = await asyncio.open_connection("127.0.0.1", port)
    _stop_reading(writer)
    with contextlib.suppress(TimeoutError, ConnectionError):
        async with asyncio.timeout(2):
            writer.write(
                b"POST /prompt HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 4194304\r\n\r\n"
            )
            for _ in range(64):
                writer.write(b"y" * 65536)
                await writer.drain()
    writer.write_eof()  # ignored by the socket: its buffer is full
    # The head is prefetched before the slot decision (caretaker#104); give the
    # proxy task its event-loop turn to read it and acquire the permit.
    await _wait_until(lambda: comfy_mod._slot_active == 1, timeout=2)

    await _wait_until(lambda: comfy_mod._slot_active == 0, timeout=6)
    await _wait_until(lambda: not comfy_mod._live_sessions, timeout=6)
    await asyncio.sleep(0.2)  # let the fake upstream's handler see the closed peer
    upstream.close()


@pytest.mark.asyncio
async def test_a_slot_held_by_a_gone_client_is_detected_and_released(
    monkeypatch, caplog
):
    """The contradiction has to be detectable, not silent (caretaker#62).

    A session whose client is already gone can never use its slot again. The
    idle boundary knows both halves — the counter and the registered sessions —
    so it folds such a slot and says so at WARNING level instead of leaving
    ``slot_active=1`` standing with no live connection behind it.
    """
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="1", CARETAKER_COMFY_MAX_CONCURRENT="1")

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    monkeypatch.setattr(comfy_mod, "_shell", _StopRecorder())

    session = comfy_mod._ProxySession(_GoneReader(), _FakeWriter())
    ok, _sem = await comfy_mod._acquire_slot(5, session=session)
    assert ok
    # A *completed* poll: request over and drained. That is the only state the
    # idle boundary may reclaim — an unfinished upload keeps its hold, which is
    # what the sibling pin (test_a_half_closed_upload_is_never_stopped_under)
    # requires (caretaker#62 review round 2).
    session.sniff.feed(b"GET /queue HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    session.hold.close()  # the request was complete: no hold, exactly as measured
    assert comfy_mod._slot_active == 1
    assert len(comfy_mod._live_sessions) == 1

    with caplog.at_level(logging.WARNING):
        assert await comfy_mod._idle_watcher_tick() == "idle"

    assert comfy_mod._slot_active == 0
    assert session.holds_slot() is False
    messages = [record.getMessage() for record in caplog.records]
    assert any("no live connection" in message for message in messages), messages
    await session.close()


@pytest.mark.asyncio
async def test_a_phantom_slot_is_returned_to_the_concurrency_budget(monkeypatch, caplog):
    """``slot_active`` above the sessions that hold it has to heal, not stand.

    A leaked counter is the whole capacity under ``max_concurrent: 1``: the
    permit must go back to the shared semaphore so the next client is served
    without a restart.
    """
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="1", CARETAKER_COMFY_MAX_CONCURRENT="1")

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    monkeypatch.setattr(comfy_mod, "_shell", _StopRecorder())

    sem = comfy_mod._get_slot_semaphore()
    await sem.acquire()  # the permit really is consumed
    comfy_mod._slot_active = 1  # ... but no session owns it

    with caplog.at_level(logging.WARNING):
        assert await comfy_mod._idle_watcher_tick() == "idle"

    assert comfy_mod._slot_active == 0
    messages = [record.getMessage() for record in caplog.records]
    assert any("no live connection" in message for message in messages), messages
    # Capacity is back: the next client is served instead of queueing forever.
    ok, granted = await comfy_mod._acquire_slot(1)
    assert ok
    comfy_mod._release_slot(granted)


@pytest.mark.asyncio
async def test_shutdown_returns_while_a_proxied_connection_is_held(
    monkeypatch, proxy_listener, allow_test_listener
):
    """Red->green for the shutdown half of caretaker#62.

    ``shutdown_async`` closed the listening socket and then awaited
    ``wait_closed()``, which returns only once every handler has finished. One
    held proxied connection therefore pinned the lifespan shutdown: the systemd
    unit sat in silence for its whole ``TimeoutStopSec`` (90 s) and was
    SIGKILLed, three times in a row on the production unit.
    """
    _env(monkeypatch)
    upstream, up_port = await _fake_comfy_keeps_connections(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    port = await proxy_listener()

    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        # A non-probe request: it takes the slot the connection holds (passive
        # polls skip the slot path since caretaker#104).
        writer.write(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        await writer.drain()
        assert (await _read_response(reader))[0] == 200
        assert comfy_mod._slot_active == 1  # the connection holds the only slot

        async with asyncio.timeout(3):
            await comfy_mod.shutdown_async()
    finally:
        writer.close()
        upstream.close()

    assert comfy_mod._proxy_server is None
    assert comfy_mod._slot_active == 0  # folded with the session, not left standing
    assert len(comfy_mod._live_sessions) == 0


# --- caretaker#62 review round 1: two verified bugs in the first fix
#
# 1. A FIN is the end of the *request side*, not of the request. The first round
#    folded the session on the bare EOF flag, which is set even while request
#    bytes are still buffered (or still inside a blocked write), so a client
#    that half-closed after a complete upload could have that upload truncated.
# 2. The shutdown budget started only after session closure, which may spend its
#    full per-writer allowance first — so the advertised ceiling was not a bound.


class _HalfClosedUpload:
    """Client reader double: the FIN has arrived, upload bytes have not.

    ``_eof`` is what a real ``StreamReader`` sets once the peer's FIN is
    processed, and it is set here even though bytes are still to be read — the
    state in which folding on the raw EOF flag loses the tail of a valid upload.
    ``at_eof()`` reports the *drained* truth (``_eof`` and nothing left), which
    is what the pump and the idle boundary have to ask (caretaker#62 reviews).
    """

    _eof = True

    def __init__(self, first: bytes, rest: bytes) -> None:
        self._parts = [first, rest]

    def at_eof(self) -> bool:
        return not self._parts

    async def read(self, _size: int = -1) -> bytes:
        return self._parts.pop(0) if self._parts else b""


class _GatedWriter:
    """Upstream writer double: the first write is not accepted for a while."""

    def __init__(self) -> None:
        self.chunks = bytearray()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    def write(self, data) -> None:
        self.chunks.extend(data)
        self.started.set()

    async def drain(self) -> None:
        if not self.release.is_set():
            await self.release.wait()

    def close(self) -> None:
        return None

    async def wait_closed(self) -> None:
        return None


class _SilentReader:
    """Upstream reader double: the answer never comes in this pin."""

    async def read(self, _size: int = -1) -> bytes:
        await asyncio.Event().wait()
        return b""  # pragma: no cover


async def _half_closed_upload_session(first: bytes, rest: bytes):
    """A registered session holding a real permit, mid-upload, with FIN seen."""
    upstream_writer = _GatedWriter()
    session = comfy_mod._ProxySession(_HalfClosedUpload(first, rest), _FakeWriter())
    session.attach_upstream(_SilentReader(), upstream_writer)
    ok, _sem = await comfy_mod._acquire_slot(5, session=session)
    assert ok
    return session, upstream_writer


@pytest.mark.asyncio
async def test_a_half_closed_upload_is_not_truncated_by_the_fold():
    """Review finding 1: the pump may free the slot, never the unread upload.

    The client has sent FIN and part of its upload is still to be forwarded (the
    request direction is waiting for the upstream to accept an earlier chunk).
    Folding the session on the bare EOF flag cancels that direction, so the
    remaining request bytes never reach Comfy and a valid upload arrives
    truncated. The permit is real here, so the assertions can tell release from
    hold, and the drained answer is exercised through ``at_eof()``.
    """
    first = b"POST /prompt HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 14\r\n\r\nabcdef"
    rest = b"ghijklmnop"
    session, upstream_writer = await _half_closed_upload_session(first, rest)
    assert comfy_mod._slot_active == 1

    pump = asyncio.create_task(comfy_mod._pump(session))
    try:
        await asyncio.wait_for(upstream_writer.started.wait(), timeout=2)
        # Unread body bytes are still pending: the upload keeps its hold (which
        # is what keeps the idle stop off it) and its permit.
        await asyncio.sleep(0.8)  # a folding poll fires inside this window
        assert comfy_mod._idle_holds == 1
        assert comfy_mod._slot_active == 1
        # The idle boundary must not reclaim it either, whatever the raw EOF says.
        assert comfy_mod._reconcile_slot_accounting() == 0
        assert comfy_mod._slot_active == 1
        assert comfy_mod._idle_holds == 1
        upstream_writer.release.set()

        await asyncio.wait_for(pump, timeout=5)
    finally:
        if not pump.done():
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)

    assert bytes(upstream_writer.chunks) == first + rest
    # Once the upload has drained, both are folded.
    assert comfy_mod._slot_active == 0
    assert comfy_mod._idle_holds == 0


@pytest.mark.asyncio
async def test_a_half_closed_upload_is_never_stopped_under(monkeypatch):
    """Review finding 1's consequence: the idle watcher must not kill Comfy.

    The tick reconciles the proxy's slots before it decides anything. Reclaiming
    a half-closed session there closes the hold that defers the release, and
    with an expired budget and an empty queue the watcher then stops Comfy while
    the client's upload is still on its way — the exact outage the deferral
    exists to prevent.
    """
    _env(monkeypatch, CARETAKER_COMFY_IDLE_SECONDS="5")
    stops: list[int] = []

    async def empty_queue():
        return {"queue_running": [], "queue_pending": []}

    async def record_stop():
        stops.append(1)
        return True

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", empty_queue)
    monkeypatch.setattr(comfy_mod, "stop_comfy", record_stop)

    session, _upstream_writer = await _half_closed_upload_session(
        b"POST /prompt HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 40\r\n\r\nabcdef",
        b"ghijklmnop",
    )
    session.sniff.feed(b"POST /prompt HTTP/1.1\r\nContent-Length: 40\r\n\r\nabcdef")
    assert session.sniff.in_message is True  # the request is not complete yet
    assert comfy_mod._idle_holds == 1
    comfy_mod._last_activity_monotonic = time.monotonic() - 60  # budget long gone

    assert await comfy_mod._idle_watcher_tick() == "deferred"
    assert stops == []  # Comfy was not stopped under a live upload
    assert comfy_mod._slot_active == 1  # nor was the permit reclaimed
    assert comfy_mod._idle_holds == 1
    await session.close()


class _HangingServer:
    """Server double: ``wait_closed()`` never returns on its own."""

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        await asyncio.Event().wait()


class _StuckTranscript:
    """Transport double behind a writer whose graceful close never lands."""

    def __init__(self, writer: "_StuckCloseWriter") -> None:
        self._writer = writer

    def abort(self) -> None:
        self._writer.aborted = True
        self._writer.finished.set()


class _StuckCloseWriter:
    """Upstream writer double: the flush a graceful close waits for never lands."""

    def __init__(self) -> None:
        self.aborted = False
        self.finished = asyncio.Event()
        self.transport = _StuckTranscript(self)

    def write(self, _data) -> None:
        return None

    async def drain(self) -> None:
        return None

    def get_extra_info(self, _name):
        return None

    def close(self) -> None:
        return None

    async def wait_closed(self) -> None:
        await self.finished.wait()


@pytest.mark.asyncio
async def test_shutdown_aborts_a_close_that_is_already_flushing(monkeypatch):
    """Review finding 2: the deadline has to cancel work it does not own.

    A handler that is already inside ``session.close()``, waiting for the request
    side to flush, is not cancelled by the shutdown's own (immediately returning)
    second close. Without an explicit abort on timeout the sockets survive the
    deadline for the whole connection-idle allowance — or for ever when that is
    zero — while shutdown reports that the connections were aborted.
    """
    _env(
        monkeypatch,
        CARETAKER_COMFY_SHUTDOWN_TIMEOUT="1",
        CARETAKER_COMFY_CONN_IDLE_TIMEOUT="300",  # the original close would wait it out
    )
    server = _HangingServer()
    comfy_mod._proxy_server = server

    session = comfy_mod._ProxySession(_FakeWriter(), _FakeWriter())
    upstream_writer = _StuckCloseWriter()
    session.attach_upstream(_SilentReader(), upstream_writer)
    close_task = asyncio.create_task(session.close())  # the handler's own close
    try:
        await _wait_until(lambda: session._closed, timeout=2)  # inside the flush
        assert not close_task.done()

        started = time.monotonic()
        await asyncio.wait_for(comfy_mod.shutdown_async(), timeout=10)
        elapsed = time.monotonic() - started

        assert elapsed < 1.6, f"shutdown took {elapsed:.2f}s with a 1s budget"
        assert server.closed is True
        assert upstream_writer.aborted is True, "the stuck close was not aborted"
        await _wait_until(lambda: close_task.done(), timeout=2)
        await _wait_until(lambda: not comfy_mod._live_sessions, timeout=2)
    finally:
        if not close_task.done():
            close_task.cancel()
            await asyncio.gather(close_task, return_exceptions=True)
        comfy_mod._proxy_server = None


@pytest.mark.asyncio
async def test_shutdown_spends_one_budget_on_sessions_and_the_listener(
    monkeypatch, proxy_listener, allow_test_listener
):
    """Review finding 2: the budget has to cover the shutdown, not follow it.

    Both peers refuse the last buffered write, so neither socket can be closed
    gracefully. With one second configured, spending a second per writer before
    the clock even starts (and only then waiting for the listener) makes the
    advertised budget meaningless: the whole shutdown takes about twice it.
    """
    _env(
        monkeypatch,
        CARETAKER_COMFY_MAX_CONCURRENT="1",
        CARETAKER_COMFY_SHUTDOWN_TIMEOUT="1",
    )
    upstream, up_port = await _stalled_comfy_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    shell = _StopRecorder()
    monkeypatch.setattr(comfy_mod, "_shell", shell)

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    port = await proxy_listener()

    _reader, writer = await asyncio.open_connection("127.0.0.1", port)
    _stop_reading(writer)  # neither peer will take the last bytes
    try:
        # Payloads large enough that both of the proxy's sockets hold data the
        # peers will not take: a graceful close can then only wait on each of
        # them, which is exactly what must not happen before the budget starts.
        body = b"w" * (4 * 1024 * 1024)
        writer.write(
            b"POST /prompt HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: "
            + str(len(body)).encode()
            + b"\r\n\r\n"
            + body
        )
        await _wait_until(lambda: comfy_mod._slot_active == 1, timeout=2)
        await asyncio.sleep(1.5)  # both directions have queued data by now

        started = time.monotonic()
        await asyncio.wait_for(comfy_mod.shutdown_async(), timeout=10)
        elapsed = time.monotonic() - started
    finally:
        writer.close()
        await asyncio.sleep(0.2)
        upstream.close()

    assert comfy_mod._proxy_server is None
    assert not comfy_mod._live_sessions
    assert elapsed < 1.6, f"shutdown took {elapsed:.2f}s with a 1s budget"


@pytest.mark.asyncio
async def test_a_permit_granted_to_an_already_closed_session_is_returned(
    monkeypatch,
):
    """Review round 3: a session folded while queued must not take the permit.

    Shutdown closes a queued session while its semaphore acquisition is still
    pending. The acquisition then completes anyway, counts itself and attaches
    the permit to a session that is already released and out of the registry —
    and every later ``release_request_side()`` returns at once because
    ``_released`` is already true. That permit belongs to nobody: ``slot_active``
    grows for a dead session and the concurrency budget is gone until a restart.
    """
    _env(monkeypatch, CARETAKER_COMFY_MAX_CONCURRENT="1")
    monkeypatch.setattr(comfy_mod, "_shell", _StopRecorder())

    ok, holder_sem = await comfy_mod._acquire_slot(1)
    assert ok
    assert comfy_mod._slot_active == 1  # the only permit is taken

    session = comfy_mod._ProxySession(_EofReader(), _FakeWriter())
    acquire = asyncio.create_task(comfy_mod._acquire_slot(30, session=session))
    try:
        await _wait_until(lambda: comfy_mod._slot_waiting == 1, timeout=2)

        # The shutdown folds the queued session while its wait is still pending.
        await comfy_mod._close_proxy_sessions()
        assert not comfy_mod._live_sessions  # folded and unregistered

        comfy_mod._release_slot(holder_sem)  # the queued acquire now succeeds
        ok, _sem = await asyncio.wait_for(acquire, timeout=3)
    finally:
        if not acquire.done():
            acquire.cancel()
            await asyncio.gather(acquire, return_exceptions=True)

    assert ok is False, "a closed session must not be handed a permit"
    assert comfy_mod._slot_active == 0
    assert session.holds_slot() is False
    # ... and the permit itself is back: the next client is served at once.
    ok, granted = await comfy_mod._acquire_slot(1)
    assert ok
    comfy_mod._release_slot(granted)


# --- caretaker#104: passive polls neither wake ComfyUI nor evict engines ---
#
# The wake/gate decision used to happen before any client byte was read, so
# oelala's ``GET /queue`` every 2 s started an idle-stopped ComfyUI and a poll
# connection ran the evict pre-gate and released the loaded LLM engine. The
# first request head is now prefetched (bounded) and classified on the request
# line: passive read-only probes answer 503 when Comfy is down and forward
# untouched (no slot, no VRAM gate, no eviction) when it is up; every other
# request keeps the wake/gate/slot path. The prefetched bytes are replayed first
# into the pump byte-identically.


@pytest.mark.parametrize(
    "request_line",
    [
        "GET /queue HTTP/1.1",
        "GET /queue/ HTTP/1.1",
        "GET /queue?sid=1 HTTP/1.1",
        "GET /system_stats HTTP/1.1",
        "GET /object_info HTTP/1.1",
        "GET /history HTTP/1.1",
        "GET /history/abc-123 HTTP/1.1",
        "GET /history/abc-123/?x=1 HTTP/1.1",
        "GET /prompt HTTP/1.1",
        "GET /api/queue HTTP/1.1",
        "GET /api/system_stats/ HTTP/1.1",
        "GET /api/object_info?node=KSampler HTTP/1.1",
        "GET /api/history/xyz HTTP/1.1",
        "GET /api/prompt HTTP/1.1",
        "GET http://127.0.0.1:8188/queue HTTP/1.1",
        "GET http://127.0.0.1:8188/api/history/abc?x=1 HTTP/1.1",
        "get /queue HTTP/1.1",
    ],
)
def test_passive_probe_classification(request_line):
    assert comfy_mod._is_passive_probe(request_line) is True


@pytest.mark.parametrize(
    "request_line",
    [
        "GET / HTTP/1.1",
        "GET /index.html HTTP/1.1",
        "GET /queue/extra HTTP/1.1",
        "GET /api/ HTTP/1.1",
        "GET /object_infofoo HTTP/1.1",
        "POST /prompt HTTP/1.1",
        "POST /api/prompt HTTP/1.1",
        "POST /interrupt HTTP/1.1",
        "POST /free HTTP/1.1",
        "POST /queue HTTP/1.1",
        "HEAD /queue HTTP/1.1",
        "PUT /history HTTP/1.1",
        "GET /ws HTTP/1.1",  # no Upgrade header: not an upgrade, not a probe
        "GET /api/ws HTTP/1.1",
        "",
        "GARBAGE",
    ],
)
def test_non_probe_classification(request_line):
    assert comfy_mod._is_passive_probe(request_line) is False


def test_ws_probe_requires_a_websocket_upgrade():
    """GET /ws is a probe only for a full websocket handshake: ``Upgrade:
    websocket`` plus the ``upgrade`` token in ``Connection``."""
    ws_head = (
        b"GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
    )
    plain_head = b"GET /ws HTTP/1.1\r\nHost: x\r\n\r\n"
    assert (
        comfy_mod._is_passive_probe(
            "GET /ws HTTP/1.1", {"upgrade": "websocket", "connection": "Upgrade"}
        )
        is True
    )
    assert (
        comfy_mod._is_passive_probe(
            "GET /api/ws HTTP/1.1",
            {"upgrade": "WebSocket", "connection": "keep-alive, upgrade"},
        )
        is True
    )
    assert comfy_mod._is_passive_probe("GET /ws HTTP/1.1") is False
    assert comfy_mod._is_passive_probe("GET /ws HTTP/1.1", {}) is False
    assert (
        comfy_mod._is_passive_probe("GET /ws HTTP/1.1", {"upgrade": "websocket"})
        is False
    )
    assert (
        comfy_mod._is_passive_probe(
            "GET /ws HTTP/1.1", {"upgrade": "websocket", "connection": "keep-alive"}
        )
        is False
    )
    assert (
        comfy_mod._is_passive_probe(
            "GET /ws HTTP/1.1", {"upgrade": "h2c", "connection": "Upgrade"}
        )
        is False
    )
    assert comfy_mod._classify_request_head(ws_head) == "probe"
    assert comfy_mod._classify_request_head(plain_head) == "non_probe"
    incomplete_ws_head = (
        b"GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\n\r\n"
    )
    assert comfy_mod._classify_request_head(incomplete_ws_head) == "non_probe"
    assert (
        comfy_mod._classify_request_head(
            b"GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: h2c\r\nConnection: Upgrade\r\n\r\n"
        )
        == "non_probe"
    )
    assert comfy_mod._classify_request_head(b"GET /ws HTTP/1.1\r\nHost: x\r\n") == "need_more"


def test_probe_forward_head_rewrites_connection_close_once():
    """Plain probes gain exactly one Connection: close; header replaced, not duplicated."""
    head = (
        b"GET /queue HTTP/1.1\r\nHost: x\r\nConnection: keep-alive\r\n"
        b"User-Agent: poll\r\n\r\n"
    )
    forwarded, single = comfy_mod._probe_forward_head(head)
    assert single is True
    assert forwarded.lower().count(b"connection:") == 1
    assert b"keep-alive" not in forwarded
    assert forwarded == (
        b"GET /queue HTTP/1.1\r\nHost: x\r\nUser-Agent: poll\r\n"
        b"Connection: close\r\n\r\n"
    )

    duplicate = (
        b"GET /queue HTTP/1.1\r\nConnection: keep-alive\r\nConnection: close\r\n"
        b"Host: x\r\n\r\n"
    )
    forwarded2, single2 = comfy_mod._probe_forward_head(duplicate)
    assert single2 is True
    assert forwarded2.lower().count(b"connection:") == 1
    assert forwarded2 == b"GET /queue HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"

    bare = b"GET /queue HTTP/1.1\r\nHost: x\r\n\r\n"
    forwarded3, single3 = comfy_mod._probe_forward_head(bare)
    assert single3 is True
    assert forwarded3 == b"GET /queue HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"

    ws = b"GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
    assert comfy_mod._probe_forward_head(ws) == (ws, False)

    # Only a websocket upgrade on /ws is exempt: an arbitrary Upgrade header on
    # another probe path must not bypass the rewrite/single-request guard.
    for upgrade_path in (b"GET /queue", b"GET /system_stats"):
        head_with_upgrade = (
            upgrade_path
            + b" HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\n"
            b"Connection: keep-alive\r\n\r\n"
        )
        forwarded_u, single_u = comfy_mod._probe_forward_head(head_with_upgrade)
        assert single_u is True
        assert forwarded_u.lower().count(b"connection:") == 1
        assert forwarded_u.endswith(b"Connection: close\r\n\r\n")
        assert b"Upgrade: websocket\r\n" in forwarded_u
        assert b"keep-alive" not in forwarded_u

    ws_h2c = b"GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: h2c\r\nConnection: Upgrade\r\n\r\n"
    forwarded_h2c, single_h2c = comfy_mod._probe_forward_head(ws_h2c)
    assert single_h2c is True
    assert forwarded_h2c == (
        b"GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: h2c\r\nConnection: close\r\n\r\n"
    )

    # A websocket Upgrade without the Connection: upgrade token is not a real
    # handshake: classification calls it non-probe and the forwarder rewrites it.
    incomplete_ws = b"GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\n\r\n"
    forwarded_inc, single_inc = comfy_mod._probe_forward_head(incomplete_ws)
    assert single_inc is True
    assert forwarded_inc == (
        b"GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\n"
        b"Connection: close\r\n\r\n"
    )
    ws_missing_upgrade_token = (
        b"GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\n"
        b"Connection: keep-alive\r\n\r\n"
    )
    forwarded_m, single_m = comfy_mod._probe_forward_head(ws_missing_upgrade_token)
    assert single_m is True
    assert forwarded_m == (
        b"GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\n"
        b"Connection: close\r\n\r\n"
    )

    api_ws = (
        b"GET /api/ws HTTP/1.1\r\nHost: x\r\nUpgrade: WebSocket\r\n"
        b"Connection: Upgrade\r\n\r\n"
    )
    assert comfy_mod._probe_forward_head(api_ws) == (api_ws, False)


def test_head_timeout_knob_is_configurable_and_validated(monkeypatch, caplog):
    _env(monkeypatch)
    monkeypatch.delenv("CARETAKER_COMFY_HEAD_TIMEOUT", raising=False)
    assert comfy_mod._head_timeout_seconds() == 5.0
    monkeypatch.setenv("CARETAKER_COMFY_HEAD_TIMEOUT", "0.25")
    assert comfy_mod._head_timeout_seconds() == 0.25  # a non-default value is honoured
    monkeypatch.setenv("CARETAKER_COMFY_HEAD_TIMEOUT", "3600")
    assert comfy_mod._head_timeout_seconds() == 3600.0  # the ceiling itself is accepted
    monkeypatch.setenv("CARETAKER_COMFY_HEAD_TIMEOUT", "0")
    assert comfy_mod._head_timeout_seconds() == comfy_mod._MIN_HEAD_TIMEOUT_S
    caplog.set_level(logging.WARNING, logger="caretaker.comfy")
    for bad in ("soon", "inf", "-inf", "nan", "1e9", "1e300", "3600.1"):
        caplog.clear()
        monkeypatch.setenv("CARETAKER_COMFY_HEAD_TIMEOUT", bad)
        assert comfy_mod._head_timeout_seconds() == 5.0, bad
        assert any(
            "CARETAKER_COMFY_HEAD_TIMEOUT" in record.getMessage()
            for record in caplog.records
        ), bad


@pytest.mark.asyncio
async def test_probe_down_answers_503_without_waking_gating_or_slot(
    monkeypatch, proxy_listener
):
    """Comfy down + passive poll: synthetic 503, never start, gate, evict or slot."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
    )

    async def snap():
        return None  # comfy down

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    calls: list[object] = []

    async def fake_start():
        calls.append("start")
        return True

    async def fake_gate(*, comfy_running=None):
        calls.append(("gate", comfy_running))

    async def fake_acquire(*_args, **_kwargs):
        calls.append("slot")
        return False, None

    async def fake_evict():
        calls.append("evict")

    monkeypatch.setattr(comfy_mod, "start_comfy", fake_start)
    monkeypatch.setattr(comfy_mod, "_vram_gate", fake_gate)
    monkeypatch.setattr(comfy_mod, "_acquire_slot", fake_acquire)
    comfy_mod.set_llama_evict_hook(fake_evict)
    port = await proxy_listener()
    requests = (
        b"GET /queue HTTP/1.1\r\nHost: proxy\r\n\r\n",
        b"GET /system_stats HTTP/1.1\r\nHost: proxy\r\n\r\n",
        b"GET /object_info HTTP/1.1\r\nHost: proxy\r\n\r\n",
        b"GET /history HTTP/1.1\r\nHost: proxy\r\n\r\n",
        b"GET /history/abc HTTP/1.1\r\nHost: proxy\r\n\r\n",
        b"GET /prompt HTTP/1.1\r\nHost: proxy\r\n\r\n",
        b"GET /ws HTTP/1.1\r\nHost: proxy\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n",
        b"GET /api/queue HTTP/1.1\r\nHost: proxy\r\n\r\n",
    )
    try:
        for request in requests:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                writer.write(request)
                await writer.drain()
                status, body = await _read_response(reader)
                assert status == 503
                assert json.loads(body)["error"] == "comfy_not_running"
            finally:
                writer.close()
            assert calls == [], "a passive poll woke, gated, evicted or queued"
    finally:
        comfy_mod.set_llama_evict_hook(None)


async def _recording_http_upstream(allow_test_listener, *, ignore_connection_close=False):
    """Real HTTP upstream recording each raw request (head + body) and answering 200.

    By default one request is served per connection and the connection closes
    (as a server honouring ``Connection: close`` would). ``ignore_connection_close``
    keeps the connection open for further requests, to pin the proxy's own
    refusal to forward a second request on a probe-primed socket.
    """
    received: list[bytes] = []

    async def handle(reader, writer):
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                body_len = 0
                for line in head.decode("latin-1").split("\r\n")[1:]:
                    name, _sep, value = line.partition(":")
                    if name.strip().lower() == "content-length":
                        body_len = int(value.strip() or 0)
                body = await reader.readexactly(body_len) if body_len else b""
                received.append(head + body)
                payload = b'{"ok": true}'
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                    + str(len(payload)).encode()
                    + b"\r\n\r\n"
                    + payload
                )
                await writer.drain()
                if not ignore_connection_close:
                    break
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    allow_test_listener(server)
    return server, server.sockets[0].getsockname()[1], received


@pytest.mark.asyncio
async def test_probe_bypasses_gate_and_slot_while_submission_uses_them(
    monkeypatch, proxy_listener, allow_test_listener
):
    """Comfy up: a poll forwards with one Connection: close and no
    gate/slot/start, while a submission stays byte-identical and still acquires
    the slot and runs the post-start VRAM gate."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
    )

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    gate_calls: list[object] = []
    acquire_calls: list[int] = []
    start_calls: list[int] = []

    async def spy_gate(*, comfy_running=None):
        gate_calls.append(comfy_running)

    real_acquire = comfy_mod._acquire_slot

    async def spy_acquire(*args, **kwargs):
        acquire_calls.append(1)
        return await real_acquire(*args, **kwargs)

    async def spy_start():
        start_calls.append(1)
        return True

    monkeypatch.setattr(comfy_mod, "_vram_gate", spy_gate)
    monkeypatch.setattr(comfy_mod, "_acquire_slot", spy_acquire)
    monkeypatch.setattr(comfy_mod, "start_comfy", spy_start)
    upstream, up_port, received = await _recording_http_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    port = await proxy_listener()

    probe = (
        b"GET http://127.0.0.1:8188/queue/?sid=1 HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\nX-Probe: caretaker\r\n\r\n"
    )
    rewritten_probe = (
        b"GET http://127.0.0.1:8188/queue/?sid=1 HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\nX-Probe: caretaker\r\nConnection: close\r\n\r\n"
    )
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(probe)
        await writer.drain()
        assert (await _read_response(reader))[0] == 200
    finally:
        writer.close()
    assert received == [rewritten_probe]
    assert rewritten_probe.lower().count(b"connection:") == 1
    assert gate_calls == []
    assert acquire_calls == []
    assert start_calls == []

    body = b'{"prompt": {}}'
    submit = (
        b"POST /prompt HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n"
        b"Content-Length: "
        + str(len(body)).encode()
        + b"\r\n\r\n"
        + body
    )
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(submit)
        await writer.drain()
        assert (await _read_response(reader))[0] == 200
    finally:
        writer.close()
    assert received == [rewritten_probe, submit]  # non-probe stays byte-identical
    assert acquire_calls == [1]  # the submission took the slot
    assert gate_calls == [None]  # and ran the gate once, post-start
    assert start_calls == []
    upstream.close()


@pytest.mark.asyncio
async def test_probe_with_arbitrary_upgrade_header_is_rewritten_and_single_request(
    monkeypatch, proxy_listener, allow_test_listener
):
    """A GET /queue carrying an Upgrade header is still a plain probe: only a
    websocket upgrade on /ws is exempt, so this head gets Connection: close and
    the single-request guard (a later submission on the socket is refused)."""
    _env(monkeypatch)

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    gate_calls: list[object] = []
    acquire_calls: list[int] = []

    async def spy_gate(*, comfy_running=None):
        gate_calls.append(comfy_running)

    real_acquire = comfy_mod._acquire_slot

    async def spy_acquire(*args, **kwargs):
        acquire_calls.append(1)
        return await real_acquire(*args, **kwargs)

    monkeypatch.setattr(comfy_mod, "_vram_gate", spy_gate)
    monkeypatch.setattr(comfy_mod, "_acquire_slot", spy_acquire)
    upstream, up_port, received = await _recording_http_upstream(
        allow_test_listener, ignore_connection_close=True
    )
    _point_comfy_at(monkeypatch, up_port)
    port = await proxy_listener()

    request = (
        b"GET /queue HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\n"
        b"Connection: keep-alive\r\n\r\n"
    )
    rewritten = (
        b"GET /queue HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\n"
        b"Connection: close\r\n\r\n"
    )
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(request)
        await writer.drain()
        assert (await _read_response(reader))[0] == 200
        assert received == [rewritten]

        writer.write(
            b"POST /prompt HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}"
        )
        with contextlib.suppress(ConnectionError):
            await writer.drain()
        try:
            after = await asyncio.wait_for(reader.read(4096), timeout=2)
        except (ConnectionResetError, ConnectionAbortedError):
            after = b""
        assert after == b""
        assert received == [rewritten]
        assert gate_calls == []
        assert acquire_calls == []
    finally:
        writer.close()
    upstream.close()


@pytest.mark.asyncio
async def test_submission_down_wakes_pregates_slots_and_gates(
    monkeypatch, proxy_listener, allow_test_listener
):
    """Comfy down + POST /prompt keeps the full wake path in order:
    evict pre-gate, start, slot, post-start VRAM gate, then forward."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
    )
    events: list[tuple[str, object]] = []
    state = {"up": False}

    async def snap():
        if not state["up"]:
            return None
        return {"queue_running": [], "queue_pending": []}

    async def spy_gate(*, comfy_running=None):
        events.append(("gate", comfy_running))

    async def spy_start():
        events.append(("start", None))
        state["up"] = True
        return True

    real_acquire = comfy_mod._acquire_slot

    async def spy_acquire(*args, **kwargs):
        events.append(("slot", None))
        return await real_acquire(*args, **kwargs)

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    monkeypatch.setattr(comfy_mod, "_vram_gate", spy_gate)
    monkeypatch.setattr(comfy_mod, "start_comfy", spy_start)
    monkeypatch.setattr(comfy_mod, "_acquire_slot", spy_acquire)
    upstream, up_port, received = await _recording_http_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    port = await proxy_listener()

    body = b'{"prompt": {"1": {}}}'
    submit = (
        b"POST /prompt HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: "
        + str(len(body)).encode()
        + b"\r\n\r\n"
        + body
    )
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(submit)
        await writer.drain()
        assert (await _read_response(reader))[0] == 200
    finally:
        writer.close()
    assert events == [
        ("gate", False),  # evict pre-gate before starting Comfy
        ("start", None),
        ("slot", None),
        ("gate", None),  # post-start gate inside the slot
    ]
    assert received == [submit]
    upstream.close()


@pytest.mark.asyncio
async def test_prefetched_probe_head_and_tail_reach_upstream_in_order(
    monkeypatch, proxy_listener, allow_test_listener
):
    """A probe head split across writes keeps its fields in order and gains one
    Connection: close: the prefetched part is replayed first, the rest after it."""
    _env(monkeypatch)

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    upstream, up_port, received = await _recording_http_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    port = await proxy_listener()

    part1 = b"GET /queue HTTP/1.1\r\nHost: 127.0.0.1\r\n"
    part2 = b"X-Fragment: tail\r\n\r\n"
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(part1)
        await writer.drain()
        await asyncio.sleep(0.05)  # prefetch classifies the request line as a probe
        writer.write(part2)
        await writer.drain()
        assert (await _read_response(reader))[0] == 200
    finally:
        writer.close()
    assert received == [
        (
            b"GET /queue HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Fragment: tail\r\n"
            b"Connection: close\r\n\r\n"
        )
    ]
    upstream.close()


@pytest.mark.asyncio
async def test_pipe_replays_a_prefetched_head_through_the_sniffer_exactly_once():
    """_pipe(initial=...) forwards the prefetched head first, unchanged and once;
    the sniffer sees it and marks the completed submission exactly once."""
    marks: list[int] = []
    sniff = comfy_mod._WorkSniffer(lambda: marks.append(1))
    hold = comfy_mod._IdleHold()
    initial = b"POST /pro"
    rest = b"mpt HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}"

    class _ChunksReader:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = list(chunks)

        async def read(self, _size: int = -1) -> bytes:
            return self._chunks.pop(0) if self._chunks else b""

    writer = _FakeWriter()
    assert comfy_mod._idle_holds == 1
    await comfy_mod._pipe(
        _ChunksReader([rest]), writer, sniff=sniff, hold=hold, initial=initial
    )
    assert writer.body() == initial + rest
    assert marks == [1]
    assert sniff.decided is True and sniff.in_message is False
    assert comfy_mod._idle_holds == 0


@pytest.mark.asyncio
async def test_pipe_forward_initial_only_never_forwards_later_requests():
    """A single-request probe pipe forwards its prefetched head and stops on a
    second request instead of passing it upstream ungated."""
    marks: list[int] = []
    sniff = comfy_mod._WorkSniffer(lambda: marks.append(1))
    hold = comfy_mod._IdleHold()
    initial = b"GET /queue HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"
    later = b"POST /prompt HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}"

    class _LaterReader:
        def __init__(self) -> None:
            self._chunks = [later]

        async def read(self, _size: int = -1) -> bytes:
            return self._chunks.pop(0) if self._chunks else b""

    writer = _FakeWriter()
    await comfy_mod._pipe(
        _LaterReader(),
        writer,
        sniff=sniff,
        hold=hold,
        initial=initial,
        forward_initial_only=True,
    )
    assert writer.body() == initial
    assert marks == []
    assert writer.closed is True
    assert comfy_mod._idle_holds == 0


@pytest.mark.asyncio
async def test_ws_upgrade_probe_stays_probe_without_rewrite(
    monkeypatch, proxy_listener, allow_test_listener
):
    """GET /ws with Upgrade: websocket is still a slot-less probe, but its head
    is forwarded untouched (no Connection: close on an upgrade)."""
    _env(monkeypatch)

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    gate_calls: list[object] = []
    acquire_calls: list[int] = []

    async def spy_gate(*, comfy_running=None):
        gate_calls.append(comfy_running)

    real_acquire = comfy_mod._acquire_slot

    async def spy_acquire(*args, **kwargs):
        acquire_calls.append(1)
        return await real_acquire(*args, **kwargs)

    monkeypatch.setattr(comfy_mod, "_vram_gate", spy_gate)
    monkeypatch.setattr(comfy_mod, "_acquire_slot", spy_acquire)
    upstream, up_port, received = await _recording_http_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    port = await proxy_listener()

    ws = (
        b"GET /ws HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\n"
        b"Connection: Upgrade\r\n\r\n"
    )
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(ws)
        await writer.drain()
        assert (await _read_response(reader))[0] == 200
    finally:
        writer.close()
    assert received == [ws]  # no Connection: close added
    assert gate_calls == []
    assert acquire_calls == []
    upstream.close()


@pytest.mark.asyncio
async def test_non_upgrade_ws_wakes_comfy_instead_of_being_a_probe(
    monkeypatch, proxy_listener
):
    """A plain or incomplete-handshake GET /ws is non-probe: it takes the wake
    path, including the evict pre-gate, instead of answering 503 as a poll."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
    )

    async def snap():
        return None  # comfy down

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    starts: list[int] = []
    gates: list[object] = []

    async def fake_start():
        starts.append(1)
        return False  # wake fails: no upstream needed for this classification pin

    async def fake_gate(*, comfy_running=None):
        gates.append(comfy_running)

    monkeypatch.setattr(comfy_mod, "start_comfy", fake_start)
    monkeypatch.setattr(comfy_mod, "_vram_gate", fake_gate)
    port = await proxy_listener()

    for request in (
        b"GET /ws HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        b"GET /ws HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\n\r\n",
    ):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            writer.write(request)
            await writer.drain()
            data = await asyncio.wait_for(reader.read(4096), timeout=2)
        finally:
            writer.close()
        assert data == b""  # not the probe's synthetic 503
    assert gates == [False, False]  # evict pre-gate ran before each wake
    assert starts == [1, 1]  # the normal wake path was attempted


@pytest.mark.asyncio
async def test_probe_is_served_while_the_only_slot_is_held(
    monkeypatch, proxy_listener, allow_test_listener
):
    """A poll never waits on a slot: with MAX_CONCURRENT=1 occupied by a
    non-probe keep-alive client, the poll is still served immediately."""
    _env(monkeypatch, CARETAKER_COMFY_MAX_CONCURRENT="1")
    upstream, up_port, _handle = await _fake_comfy_upstream(allow_test_listener)
    _point_comfy_at(monkeypatch, up_port)
    port = await proxy_listener()

    holder_reader, holder_writer = await asyncio.open_connection("127.0.0.1", port)
    holder_writer.write(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    await holder_writer.drain()
    assert (await _read_response(holder_reader))[0] == 200
    assert comfy_mod._slot_active == 1  # the holder owns the only permit

    status, body = await asyncio.wait_for(_poll_queue(port), timeout=3)
    assert status == 200
    assert json.loads(body)["queue_running"] == []
    assert comfy_mod._slot_waiting == 0  # never queued
    assert comfy_mod._slot_active == 1  # the holder still owns its permit
    holder_writer.close()
    upstream.close()


@pytest.mark.asyncio
async def test_probe_primed_keepalive_refuses_submission_even_if_upstream_ignores_close(
    monkeypatch, proxy_listener, allow_test_listener
):
    """The upstream ignores Connection: close, so the proxy itself must refuse
    a second request on the probe-primed socket; a submission can only reach
    Comfy through a fresh connection with slot + VRAM gate."""
    _env(monkeypatch, CARETAKER_COMFY_MAX_CONCURRENT="1")

    async def snap():
        return {"queue_running": [], "queue_pending": []}

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    gate_calls: list[object] = []
    acquire_calls: list[int] = []
    start_calls: list[int] = []

    async def spy_gate(*, comfy_running=None):
        gate_calls.append(comfy_running)

    async def spy_start():
        start_calls.append(1)
        return True

    real_acquire = comfy_mod._acquire_slot

    async def spy_acquire(*args, **kwargs):
        acquire_calls.append(1)
        return await real_acquire(*args, **kwargs)

    monkeypatch.setattr(comfy_mod, "_vram_gate", spy_gate)
    monkeypatch.setattr(comfy_mod, "_acquire_slot", spy_acquire)
    monkeypatch.setattr(comfy_mod, "start_comfy", spy_start)
    upstream, up_port, received = await _recording_http_upstream(
        allow_test_listener, ignore_connection_close=True
    )
    _point_comfy_at(monkeypatch, up_port)
    port = await proxy_listener()

    probe = b"GET /queue HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n"
    rewritten_probe = (
        b"GET /queue HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
    )
    body = b'{"prompt": {}}'
    submit = (
        b"POST /prompt HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: "
        + str(len(body)).encode()
        + b"\r\n\r\n"
        + body
    )
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(probe)
        await writer.drain()
        assert (await _read_response(reader))[0] == 200
        assert received == [rewritten_probe]

        # Reuse the probe-primed socket for a submission: the upstream stays
        # open, so only the proxy's single-request refusal prevents the bypass.
        writer.write(submit)
        with contextlib.suppress(ConnectionError):
            await writer.drain()
        try:
            after = await asyncio.wait_for(reader.read(4096), timeout=2)
        except (ConnectionResetError, ConnectionAbortedError):
            after = b""
        assert after == b""
        assert received == [rewritten_probe]  # never forwarded ungated
        assert gate_calls == []
        assert acquire_calls == []
        assert start_calls == []
    finally:
        writer.close()

    # A fresh connection carries the submission through slot + gate.
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(submit)
        await writer.drain()
        assert (await _read_response(reader))[0] == 200
    finally:
        writer.close()
    await _wait_until(lambda: len(received) == 2, timeout=2)
    assert received == [rewritten_probe, submit]
    assert acquire_calls == [1]
    assert gate_calls == [None]
    assert start_calls == []
    upstream.close()


@pytest.mark.asyncio
async def test_silent_client_is_closed_without_waking_comfy(monkeypatch, proxy_listener):
    """A client that sends nothing (or closes) within the head bound is closed
    quietly: no Comfy probe/start/gate/slot happens."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_HEAD_TIMEOUT="0.2",
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
    )
    calls: list[object] = []

    async def snap():
        calls.append("snap")

    async def fake_start():
        calls.append("start")
        return True

    async def fake_gate(*, comfy_running=None):
        calls.append(("gate", comfy_running))

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    monkeypatch.setattr(comfy_mod, "start_comfy", fake_start)
    monkeypatch.setattr(comfy_mod, "_vram_gate", fake_gate)
    port = await proxy_listener()

    # Connected, sends nothing: closed at the head-timeout bound with no response.
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        started = time.monotonic()
        data = await asyncio.wait_for(reader.read(100), timeout=3)
        elapsed = time.monotonic() - started
        assert data == b""
        assert elapsed < 2.0
    finally:
        writer.close()

    # Connected and closes within the bound: same quiet close.
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.close()
    await writer.wait_closed()
    try:
        try:
            data = await asyncio.wait_for(reader.read(100), timeout=2)
        except (ConnectionResetError, ConnectionAbortedError):
            data = b""
        assert data == b""
    finally:
        reader.feed_eof()

    await _wait_until(lambda: comfy_mod._idle_holds == 0, timeout=2)
    assert calls == [], "a silent connection probed, woke or gated ComfyUI"


@pytest.mark.asyncio
async def test_oversized_probe_head_answers_503_without_waking(monkeypatch, proxy_listener):
    """A passive-probe head above ``_REQUEST_HEAD_MAX`` gets an explicit 503
    ``request_head_too_large`` instead of a silent close, and never wakes."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
    )
    calls: list[object] = []

    async def snap():
        calls.append("snap")

    async def fake_start():
        calls.append("start")
        return True

    async def fake_gate(*, comfy_running=None):
        calls.append(("gate", comfy_running))

    async def fake_acquire(*_args, **_kwargs):
        calls.append("slot")
        return False, None

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    monkeypatch.setattr(comfy_mod, "start_comfy", fake_start)
    monkeypatch.setattr(comfy_mod, "_vram_gate", fake_gate)
    monkeypatch.setattr(comfy_mod, "_acquire_slot", fake_acquire)
    port = await proxy_listener()

    request = (
        b"GET /system_stats HTTP/1.1\r\nHost: 127.0.0.1\r\nCookie: "
        + b"a" * (comfy_mod._REQUEST_HEAD_MAX + 64)
        + b"\r\n\r\n"
    )
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(request)
        await writer.drain()
        status, body = await _read_response(reader)
    finally:
        writer.close()
    assert status == 503
    assert json.loads(body)["error"] == "request_head_too_large"
    assert calls == [], "an oversized probe woke, gated, evicted or queued"


# --- caretaker#58: one total wake budget + typed wake-timeout refusal ---


@contextlib.contextmanager
def _allow_shell_child(monkeypatch, io_guard, command):
    """Permit exactly one shell command (and its kill/reap) for a test.

    The autouse I/O guard fails closed on every real process; this narrow seam
    allows only ``/bin/sh -c <command>``. Children are collected so the test
    can assert the wake path reaped them; a child left alive (the pre-fix
    behaviour) is killed at teardown instead of leaking for the command's
    whole lifetime.
    """
    children: list[subprocess.Popen] = []
    argv = ["/bin/sh", "-c", command]

    async def spawn(cmd, *args, **kwargs):
        if cmd != command:
            io_guard.reject("unexpected shell command", cmd)
        return await _REAL_SUBPROCESS_SHELL(cmd, *args, **kwargs)

    def popen(args, **kwargs):
        if args != command or kwargs.get("shell") is not True:
            io_guard.reject("unexpected shell subprocess", (args, kwargs))
        child = _REAL_POPEN(args, **kwargs)
        children.append(child)
        return child

    def posix_spawn(executable, spawn_argv, env, *args, **kwargs):
        if executable != "/bin/sh" or list(spawn_argv) != argv:
            io_guard.reject("unexpected posix_spawn", (executable, list(spawn_argv)))
        return _REAL_POSIX_SPAWN(executable, spawn_argv, env, *args, **kwargs)

    def kill(pid, sig):
        if not any(child.pid == pid for child in children) or sig not in (
            signal.SIGKILL,
            signal.SIGTERM,
        ):
            io_guard.reject("unexpected process signal", (pid, sig))
        return _REAL_OS_KILL(pid, sig)

    with monkeypatch.context() as patch:
        patch.setattr(asyncio, "create_subprocess_shell", spawn)
        patch.setattr(subprocess, "Popen", popen)
        patch.setattr(os, "kill", kill)
        if _REAL_POSIX_SPAWN is not None:
            patch.setattr(os, "posix_spawn", posix_spawn)
        if _REAL_POSIX_SPAWN_P is not None:
            patch.setattr(os, "posix_spawnp", posix_spawn)
        try:
            yield children
        finally:
            for child in children:
                if child.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        _REAL_OS_KILL(child.pid, signal.SIGKILL)
                    with contextlib.suppress(Exception):
                        child.wait()


@pytest.mark.asyncio
async def test_start_comfy_already_up_returns_true_without_start(monkeypatch):
    """Already-up path stays a fast True and never runs the start command."""
    _env(monkeypatch, CARETAKER_COMFY_WAKE_TIMEOUT="0.2")

    async def snap(*, timeout_s=5.0):
        return {"queue_running": [], "queue_pending": []}

    async def forbidden(*args, **kwargs):
        raise AssertionError("an already-up Comfy must not run the start command")

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    monkeypatch.setattr(comfy_mod, "_shell", forbidden)
    assert await comfy_mod.start_comfy() is True


@pytest.mark.asyncio
async def test_start_comfy_successful_start_waits_until_ready(monkeypatch):
    """A successful start keeps polling and returns True once /queue answers."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_WAKE_TIMEOUT="5",
        CARETAKER_COMFY_START_COMMAND="echo start",
    )
    replies = iter([None, None, {"queue_running": [], "queue_pending": []}])
    calls: list[object] = []

    async def snap(*, timeout_s=5.0):
        calls.append(("snap", timeout_s))
        return next(replies)

    async def shell(command, *, label):
        calls.append((command, label))
        return True

    real_sleep = asyncio.sleep

    async def fake_sleep(seconds):
        calls.append(("sleep", seconds))
        await real_sleep(0)

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    monkeypatch.setattr(comfy_mod.asyncio, "sleep", fake_sleep)
    assert await comfy_mod.start_comfy() is True
    assert calls[:4] == [
        ("snap", 3.0),
        ("echo start", "start"),
        ("snap", 3.0),
        ("sleep", 2.0),
    ]
    assert calls[4] == ("snap", 3.0)
    assert len(calls) == 5


@pytest.mark.asyncio
async def test_start_comfy_start_failure_returns_false_without_polling(monkeypatch):
    """A failed start command still returns False (not a wake timeout)."""
    _env(monkeypatch, CARETAKER_COMFY_WAKE_TIMEOUT="0.3")
    snaps: list[float] = []

    async def snap(*, timeout_s=5.0):
        snaps.append(timeout_s)

    calls: list[object] = []

    async def shell(command, *, label):
        calls.append((command, label))
        return False

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    assert await comfy_mod.start_comfy() is False
    assert calls == [("echo start", "start")]
    assert snaps == [3.0]  # the pre-start probe only; no readiness polling loop


@pytest.mark.asyncio
async def test_start_comfy_held_start_lock_expires_typed(monkeypatch):
    """A held start lock must not hold a caller past the total wake budget."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_WAKE_TIMEOUT="0.25",
        CARETAKER_COMFY_START_COMMAND="echo start",
    )

    async def forbidden(*args, **kwargs):
        raise AssertionError("start_comfy did work while the start lock was held")

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", forbidden)
    monkeypatch.setattr(comfy_mod, "_shell", forbidden)
    async with comfy_mod._start_lock:
        started = time.monotonic()
        # Guarded so the pre-fix code (unbounded lock wait) fails instead of
        # hanging the test; the budget itself is 0.25 s.
        with pytest.raises(TimeoutError) as info:
            await asyncio.wait_for(comfy_mod.start_comfy(), timeout=1.5)
        elapsed = time.monotonic() - started
    assert elapsed < 1.0, f"wake held the lock wait for {elapsed:.2f}s"
    assert type(info.value).__name__ == "ComfyWakeTimeout"
    assert "0.25" in str(info.value)


@pytest.mark.asyncio
async def test_start_comfy_hanging_start_command_times_out_and_reaps_child(
    monkeypatch, io_guard
):
    """A start command that never exits is bounded and its child is killed/reaped."""
    if sys.platform == "win32":
        pytest.skip("POSIX shell child cleanup test")
    _env(
        monkeypatch,
        CARETAKER_COMFY_WAKE_TIMEOUT="0.3",
        CARETAKER_COMFY_START_COMMAND="exec sleep 10",
    )

    async def snap(*, timeout_s=5.0):
        return None

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    with _allow_shell_child(monkeypatch, io_guard, "exec sleep 10") as children:
        started = time.monotonic()
        # Guarded so the pre-fix code fails instead of hanging in communicate().
        with pytest.raises(TimeoutError) as info:
            await asyncio.wait_for(comfy_mod.start_comfy(), timeout=3.0)
        elapsed = time.monotonic() - started
        # Assert before the context manager's finally kills any survivor, or
        # this check would be vacuous (caretaker PR #114 review).
        assert elapsed < 1.5, f"hanging start held the caller for {elapsed:.2f}s"
        assert type(info.value).__name__ == "ComfyWakeTimeout"
        assert children, "the start command was never spawned"
        assert all(child.poll() is not None for child in children), (
            "the cancelled start command child was left running"
        )


@pytest.mark.asyncio
async def test_start_comfy_readiness_poll_expires_typed(monkeypatch):
    """The readiness wait is inside the same total budget and expires typed."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_WAKE_TIMEOUT="0.3",
        CARETAKER_COMFY_START_COMMAND="echo start",
    )

    async def snap(*, timeout_s=5.0):
        return None

    async def shell(command, *, label):
        return True

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    monkeypatch.setattr(comfy_mod, "_shell", shell)
    started = time.monotonic()
    with pytest.raises(TimeoutError) as info:
        await asyncio.wait_for(comfy_mod.start_comfy(), timeout=2.0)
    elapsed = time.monotonic() - started
    assert elapsed < 1.0, f"readiness poll ran for {elapsed:.2f}s past its budget"
    assert type(info.value).__name__ == "ComfyWakeTimeout"
    assert "0.3" in str(info.value)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0.25", 0.25),
        ("45", 45.0),
        (" 7.5 ", 7.5),
        ("1e2", 100.0),
    ],
)
def test_wake_timeout_seconds_accepts_positive_finite(monkeypatch, raw, expected):
    monkeypatch.setenv("CARETAKER_COMFY_WAKE_TIMEOUT", raw)
    assert comfy_mod._wake_timeout_seconds() == expected


@pytest.mark.parametrize(
    "raw", ["", "soon", "nan", "NaN", "inf", "-inf", "0", "-3", "1e309"]
)
def test_wake_timeout_seconds_falls_back_with_warning(monkeypatch, caplog, raw):
    monkeypatch.setenv("CARETAKER_COMFY_WAKE_TIMEOUT", raw)
    caplog.set_level(logging.WARNING, logger="caretaker.comfy")
    assert comfy_mod._wake_timeout_seconds() == 90.0
    assert "CARETAKER_COMFY_WAKE_TIMEOUT" in caplog.text
    assert any(record.levelno == logging.WARNING for record in caplog.records)


@pytest.mark.asyncio
async def test_wake_timeout_seconds_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("CARETAKER_COMFY_WAKE_TIMEOUT", raising=False)
    assert comfy_mod._wake_timeout_seconds() == 90.0


@pytest.mark.asyncio
async def test_proxy_wake_timeout_answers_typed_503(monkeypatch, proxy_listener):
    """A ComfyWakeTimeout becomes a typed 503 instead of a silent close."""
    _env(monkeypatch)

    async def snap(*, timeout_s=5.0):
        return None

    async def wake_timeout():
        raise comfy_mod.ComfyWakeTimeout(
            "Comfy did not become ready within the wake timeout (1 s)"
        )

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    monkeypatch.setattr(comfy_mod, "start_comfy", wake_timeout)
    port = await proxy_listener()

    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(b"POST /prompt HTTP/1.0\r\nContent-Length: 0\r\n\r\n")
        await writer.drain()
        status, body = await _read_response(reader)
    finally:
        writer.close()
    assert status == 503
    assert json.loads(body) == {
        "error": "comfy_wake_timeout",
        "message": "Comfy did not become ready within the wake timeout",
    }


@pytest.mark.asyncio
async def test_proxy_real_wake_budget_answers_typed_503_within_budget(
    monkeypatch, proxy_listener
):
    """Real start_comfy (held lock + tiny budget) refuses within the budget."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_WAKE_TIMEOUT="0.3",
        CARETAKER_COMFY_START_COMMAND="",
    )

    async def snap(*, timeout_s=5.0):
        return None

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    port = await proxy_listener()
    async with comfy_mod._start_lock:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            started = time.monotonic()
            writer.write(b"POST /prompt HTTP/1.0\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            try:
                status, body = await asyncio.wait_for(_read_response(reader), timeout=2.0)
            except TimeoutError:
                pytest.fail("the wake proxy held the connection past the wake budget")
            elapsed = time.monotonic() - started
        finally:
            writer.close()
    assert status == 503
    assert json.loads(body)["error"] == "comfy_wake_timeout"
    assert elapsed < 1.5, f"proxy answered after {elapsed:.2f}s for a 0.3s budget"


@pytest.mark.asyncio
async def test_proxy_wake_deadline_starts_before_pre_probe(
    monkeypatch, proxy_listener
):
    """The wake budget starts BEFORE the pre-wake probe, not at start_comfy().

    A slow pre-probe must eat into the budget: with a 1.0 s budget, a 0.8 s
    probe and a held start lock the typed 503 has to arrive within the budget
    measured from before the probe, not ~1.8 s later.
    """
    _env(
        monkeypatch,
        CARETAKER_COMFY_WAKE_TIMEOUT="1.0",
        CARETAKER_COMFY_START_COMMAND="echo start",
    )
    probe_calls: list[int] = []

    async def slow_down(*, timeout_s=5.0):
        probe_calls.append(1)
        await asyncio.sleep(0.8)

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", slow_down)
    port = await proxy_listener()
    async with comfy_mod._start_lock:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            started = time.monotonic()
            writer.write(b"POST /prompt HTTP/1.0\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            try:
                status, body = await asyncio.wait_for(_read_response(reader), timeout=2.0)
            except TimeoutError:
                pytest.fail("the wake proxy held the connection past the wake budget")
            elapsed = time.monotonic() - started
        finally:
            writer.close()
    assert status == 503
    assert json.loads(body)["error"] == "comfy_wake_timeout"
    assert probe_calls, "the pre-wake probe never ran"
    assert elapsed <= 1.3, (
        f"proxy answered after {elapsed:.2f}s for a 1.0s budget that starts "
        "before the pre-wake probe (~1.8s unreserved)"
    )


@pytest.mark.asyncio
async def test_proxy_wake_deadline_covers_pre_probe_and_hanging_start_cleanup(
    monkeypatch, proxy_listener, io_guard
):
    """The whole active wake (pre-probe through child cleanup) fits the budget.

    A 2.0 s budget: the pre-probe spends 0.75 s, the start command hangs (its
    child must be killed/reaped inside the remaining budget), and the typed 503
    still arrives within ~2.0 s from before the probe.
    """
    if sys.platform == "win32":
        pytest.skip("POSIX shell child cleanup test")
    _env(
        monkeypatch,
        CARETAKER_COMFY_WAKE_TIMEOUT="2.0",
        CARETAKER_COMFY_START_COMMAND="exec sleep 10",
    )

    async def slow_down(*, timeout_s=5.0):
        await asyncio.sleep(0.75)

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", slow_down)
    with _allow_shell_child(monkeypatch, io_guard, "exec sleep 10") as children:
        port = await proxy_listener()
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            started = time.monotonic()
            writer.write(b"POST /prompt HTTP/1.0\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            try:
                status, body = await asyncio.wait_for(_read_response(reader), timeout=3.0)
            except TimeoutError:
                pytest.fail("the wake proxy held the connection past the wake budget")
            elapsed = time.monotonic() - started
        finally:
            writer.close()
        assert children, "the start command was never spawned"
        assert all(child.poll() is not None for child in children), (
            "the cancelled start command child was left running"
        )
    assert status == 503
    assert json.loads(body)["error"] == "comfy_wake_timeout"
    assert elapsed <= 2.4, (
        f"proxy answered after {elapsed:.2f}s for a 2.0s budget that starts "
        "before the pre-wake probe (~2.75s unreserved)"
    )


@pytest.mark.asyncio
async def test_prepare_upstream_guard_elapsed_counts_toward_wake_budget(monkeypatch):
    """Guard time before start_comfy() eats into the same absolute wake deadline."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_WAKE_TIMEOUT="1.0",
        CARETAKER_COMFY_START_COMMAND="echo start",
    )

    async def snap(*, timeout_s=5.0):
        return None

    guard_calls: list[int] = []

    async def slow_guard(wait):
        guard_calls.append(wait)
        if len(guard_calls) == 1:
            await asyncio.sleep(0.8)

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    monkeypatch.setattr(comfy_mod.apps_mod, "guard_app_leases", slow_guard)
    writer = _FakeWriter()
    session = comfy_mod._ProxySession(_HeadReader(), writer)
    async with comfy_mod._start_lock:
        started = time.monotonic()
        assert await asyncio.wait_for(
            comfy_mod._prepare_upstream(session), timeout=3.0
        ) is False
        elapsed = time.monotonic() - started
    body = writer.body()
    assert b"503 Service Unavailable" in body
    assert b"comfy_wake_timeout" in body
    assert elapsed <= 1.3, (
        f"wake answered after {elapsed:.2f}s for a 1.0s budget including 0.8s guard "
        "(~1.8s unreserved)"
    )


@pytest.mark.asyncio
async def test_prepare_upstream_evict_elapsed_counts_toward_wake_budget(monkeypatch):
    """Pre-start eviction elapsed time eats into the same absolute wake deadline."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_WAKE_TIMEOUT="1.0",
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
        CARETAKER_COMFY_VRAM_WAIT_SECONDS="60",
    )

    async def snap(*, timeout_s=5.0):
        return None

    gate_calls: list[object] = []

    async def slow_gate(*, comfy_running=None):
        gate_calls.append(comfy_running)
        await asyncio.sleep(0.8)

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    monkeypatch.setattr(comfy_mod, "_vram_gate", slow_gate)
    writer = _FakeWriter()
    session = comfy_mod._ProxySession(_HeadReader(), writer)
    async with comfy_mod._start_lock:
        started = time.monotonic()
        assert await asyncio.wait_for(
            comfy_mod._prepare_upstream(session), timeout=3.0
        ) is False
        elapsed = time.monotonic() - started
    body = writer.body()
    assert gate_calls == [False]
    assert b"503 Service Unavailable" in body
    assert b"comfy_wake_timeout" in body
    assert elapsed <= 1.3, (
        f"wake answered after {elapsed:.2f}s for a 1.0s budget including 0.8s evict "
        "(~1.8s unreserved)"
    )


@pytest.mark.asyncio
async def test_prepare_upstream_exhausted_wake_budget_fails_without_start_or_wait(
    monkeypatch,
):
    """A pre-probe that exhausts the budget answers typed 503 without guard/start."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_WAKE_TIMEOUT="1.0",
        CARETAKER_COMFY_START_COMMAND="echo start",
    )

    async def slow_down(*, timeout_s=5.0):
        await asyncio.sleep(2.0)  # ignores its own timeout on purpose

    guard_calls: list[int] = []

    async def recording_guard(wait):
        guard_calls.append(wait)

    start_calls: list[int] = []

    async def recording_start():
        start_calls.append(1)
        return True

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", slow_down)
    monkeypatch.setattr(comfy_mod.apps_mod, "guard_app_leases", recording_guard)
    monkeypatch.setattr(comfy_mod, "start_comfy", recording_start)
    writer = _FakeWriter()
    session = comfy_mod._ProxySession(_HeadReader(), writer)
    started = time.monotonic()
    assert await asyncio.wait_for(comfy_mod._prepare_upstream(session), timeout=2.0) is False
    elapsed = time.monotonic() - started
    body = writer.body()
    assert b"503 Service Unavailable" in body
    assert b"comfy_wake_timeout" in body
    assert guard_calls == [], "guarded after the wake deadline was already exhausted"
    assert start_calls == [], "started after the wake deadline was already exhausted"
    assert elapsed <= 1.35, (
        f"exhausted wake answered after {elapsed:.2f}s for a 1.0s budget"
    )


@pytest.mark.asyncio
async def test_start_comfy_hanging_start_cleanup_stays_within_wake_budget(monkeypatch):
    """Cleanup after a cancelled start command is reserved inside the budget."""
    budget = 2.0
    cleanup = 0.5
    _env(
        monkeypatch,
        CARETAKER_COMFY_WAKE_TIMEOUT=str(budget),
        CARETAKER_COMFY_START_COMMAND="echo start",
    )

    async def snap(*, timeout_s=5.0):
        return None

    cancelled: list[int] = []

    async def hanging_shell(command, *, label):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(1)
            await asyncio.sleep(cleanup)  # simulated kill/reap cleanup
            raise

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    monkeypatch.setattr(comfy_mod, "_shell", hanging_shell)
    started = time.monotonic()
    with pytest.raises(TimeoutError) as info:
        await asyncio.wait_for(comfy_mod.start_comfy(), timeout=3.0)
    elapsed = time.monotonic() - started
    assert type(info.value).__name__ == "ComfyWakeTimeout"
    assert cancelled == [1], "the start command was never cancelled"
    assert elapsed <= budget + 0.2, (
        f"cancelled start total {elapsed:.2f}s exceeded the {budget}s budget + 0.2s "
        "grace; cleanup (~2.5s unreserved) was not reserved inside the deadline"
    )


@pytest.mark.asyncio
async def test_start_comfy_uses_propagated_absolute_wake_deadline(monkeypatch):
    """An incoming absolute deadline wins over a fresh full budget."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_WAKE_TIMEOUT="10",
        CARETAKER_COMFY_START_COMMAND="echo start",
    )

    async def snap(*, timeout_s=5.0):
        return None

    async def hanging_shell(command, *, label):
        await asyncio.sleep(10)

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    monkeypatch.setattr(comfy_mod, "_shell", hanging_shell)
    token = comfy_mod._wake_deadline.set(time.monotonic() + 1.0)
    try:
        started = time.monotonic()
        with pytest.raises(TimeoutError) as info:
            await asyncio.wait_for(comfy_mod.start_comfy(), timeout=1.5)
        elapsed = time.monotonic() - started
    finally:
        comfy_mod._wake_deadline.reset(token)
    assert type(info.value).__name__ == "ComfyWakeTimeout"
    assert "10" in str(info.value)  # reports the configured budget
    assert elapsed < 1.4, (
        f"start_comfy ran for {elapsed:.2f}s instead of the propagated 1.0s deadline"
    )


@pytest.mark.asyncio
async def test_discard_shell_child_reap_respects_cleanup_deadline(monkeypatch, caplog):
    """The killed child's reap waits only until the reserved cleanup deadline."""
    token = comfy_mod._shell_reap_deadline.set(time.monotonic() + 0.5)

    class SlowProc:
        pid = 424242

        def __init__(self):
            self.killed = False

        def kill(self):
            self.killed = True

        async def wait(self):
            await asyncio.sleep(30)

    proc = SlowProc()
    started = time.monotonic()
    try:
        with caplog.at_level(logging.WARNING, logger="caretaker.comfy"):
            await comfy_mod._discard_shell_child(proc, label="start")
    finally:
        comfy_mod._shell_reap_deadline.reset(token)
    elapsed = time.monotonic() - started
    assert proc.killed is True
    assert elapsed < 0.85, (
        f"reap waited {elapsed:.2f}s despite a 0.5s cleanup deadline "
        "(the unbounded variant waits 1.0s)"
    )
    assert "survived SIGKILL" in caplog.text


@pytest.mark.asyncio
async def test_synthetic_503_drains_unread_body_past_expired_wake_deadline():
    """An already-expired wake deadline still drains unread body bytes first.

    Closing with unread inbound data makes TCP emit RST and can discard the
    typed wake-timeout 503. The bounded grace must drain the unread body before
    the response is written/closed while keeping the extra wait small.
    """
    reader = asyncio.StreamReader()
    unread_body = b'{"prompt": {"1": {"inputs": {}}}} trailing-body-bytes'
    reader.feed_data(unread_body)
    events: list[tuple[str, bytes]] = []

    class TrackingReader:
        def __init__(self, inner):
            self._inner = inner

        async def read(self, size: int = -1) -> bytes:
            data = await self._inner.read(size)
            if data:
                events.append(("read", data))
            return data

    class RecordingWriter:
        def __init__(self):
            self.chunks: list[bytes] = []
            self.closed = False

        def write(self, data: bytes) -> None:
            events.append(("write", data))
            self.chunks.append(data)

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            events.append(("close", b""))
            self.closed = True

        async def wait_closed(self) -> None:
            return None

    writer = RecordingWriter()
    expired_deadline = time.monotonic() - 0.1
    started = time.monotonic()
    await comfy_mod._synthetic_response(
        TrackingReader(reader),
        writer,
        comfy_mod.wake_timeout_body(),
        deadline=expired_deadline,
    )
    elapsed = time.monotonic() - started

    # Every read event must precede the write and close events.
    kinds = [kind for kind, _data in events]
    write_index = kinds.index("write")
    drained_before_write = b"".join(
        data for kind, data in events[:write_index] if kind == "read"
    )
    assert drained_before_write == unread_body
    assert kinds.count("write") == 1
    assert kinds[-1] == "close"
    assert writer.closed is True
    assert elapsed <= 0.3, (
        f"expired wake 503 drain waited {elapsed:.2f}s for a bounded 0.05s grace"
    )
    head, _sep, payload = writer.chunks[0].partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 503 Service Unavailable")
    assert b"Connection: close" in head
    assert json.loads(payload) == comfy_mod.wake_timeout_body()


def _prestart_evict_env(monkeypatch, *, wait_seconds: str = "10") -> None:
    """evict policy with Comfy still down, so the gate goes straight to release."""
    _env(
        monkeypatch,
        CARETAKER_COMFY_VRAM_MIN_FREE_MB="1000",
        CARETAKER_COMFY_VRAM_POLICY="evict",
        CARETAKER_COMFY_VRAM_WAIT_SECONDS=wait_seconds,
    )
    monkeypatch.delenv("CARETAKER_COMFY_EVICT_MIN_TENURE_S", raising=False)

    async def snap(*, timeout_s=5.0):
        return None  # Comfy is down: the pre-start pass releases immediately

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    async def low_probe():
        return 500

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", low_probe)


@pytest.mark.asyncio
async def test_outer_wait_for_cancellation_preserves_detached_evict_hook(monkeypatch):
    """Cancelling an outer wait_for on the gate must not cancel the release hook.

    The pre-start evict gate now runs inside an outer ``asyncio.wait_for``
    (caretaker#58 wake deadline). Cancelling that wrapper may cancel the gate
    coroutine, but the release hook must stay detached, finish on its own and
    record its bookkeeping only when it lands; the gate lock must be free.
    """
    _prestart_evict_env(monkeypatch)
    started = asyncio.Event()
    release = asyncio.Event()
    hook_cancelled: list[int] = []

    async def slow_release():
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            hook_cancelled.append(1)
            raise
        return True

    comfy_mod.set_llama_evict_hook(slow_release)
    task: asyncio.Task | None = None
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                comfy_mod._vram_gate(comfy_running=False), timeout=0.2
            )
        await asyncio.wait_for(started.wait(), timeout=1.0)
        task = comfy_mod._evict_task
        assert task is not None and not task.done()
        assert not task.cancelled()
        assert hook_cancelled == []
        # The cancelled gate released the lock while the hook is still running.
        assert not comfy_mod._vram_gate_lock.locked()
        # A second caller can enter the gate right away (probe now says enough VRAM).
        async def high_probe():
            return 5000

        monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", high_probe)
        assert await asyncio.wait_for(
            comfy_mod._vram_gate(comfy_running=False), timeout=0.5
        ) is None
        assert comfy_mod._evict_count == 0  # not booked before the hook lands
        assert comfy_mod._last_evict_by_engine == {}

        release.set()
        await asyncio.wait_for(task, timeout=1.0)
        assert hook_cancelled == []
        assert comfy_mod._evict_count == 1
        assert comfy_mod._last_evict_by_engine["llama"] is not None
        assert comfy_mod._last_evict_monotonic == comfy_mod._last_evict_by_engine["llama"]
        assert comfy_mod._harvest_evict() is False
        assert comfy_mod._evict_task is None
        assert comfy_mod._evict_running_engine is None
    finally:
        release.set()
        pending = task or comfy_mod._evict_task
        if pending is not None and not pending.done():
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(pending), timeout=1.0)
        comfy_mod._evict_task = None
        comfy_mod._evict_running_engine = None
        comfy_mod.set_llama_evict_hook(None)


@pytest.mark.asyncio
async def test_synthetic_503_drain_cap_ends_streaming_body_at_deadline_plus_grace():
    """A body that keeps streaming across the deadline cannot extend the drain.

    The wake-timeout 503 is written after the deadline; an uncapped inbound
    drain would keep reading up to ``_SYNTHETIC_DRAIN_MAX_S`` (2 s) while a
    client streams body bytes and delay the typed refusal. The capped drain
    must stop shortly after deadline + ``_WAKE_503_DRAIN_GRACE_S``.
    """
    budget = 0.2
    deadline = time.monotonic() + budget
    reader = asyncio.StreamReader()
    stop = asyncio.Event()
    first_feed = asyncio.Event()

    async def feeder():
        while not stop.is_set():
            reader.feed_data(b"x" * 1024)
            first_feed.set()
            await asyncio.sleep(0.002)

    class TrackingReader:
        def __init__(self, inner):
            self._inner = inner
            self.bytes_read = 0
            self.bytes_after_deadline = 0

        async def read(self, size: int = -1) -> bytes:
            data = await self._inner.read(size)
            if data:
                self.bytes_read += len(data)
                if time.monotonic() >= deadline:
                    self.bytes_after_deadline += len(data)
            return data

    tracked = TrackingReader(reader)
    writer = _FakeWriter()
    feeder_task = asyncio.create_task(feeder())
    try:
        await asyncio.wait_for(first_feed.wait(), timeout=1.0)
        started = time.monotonic()
        await comfy_mod._synthetic_response(
            tracked,
            writer,
            comfy_mod.wake_timeout_body(),
            deadline=deadline,
        )
        elapsed = time.monotonic() - started
    finally:
        stop.set()
        feeder_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await asyncio.wait_for(feeder_task, timeout=1.0)

    grace = comfy_mod._WAKE_503_DRAIN_GRACE_S
    limit = budget + grace + 0.35
    assert tracked.bytes_read > 0, "the streaming feeder supplied no body bytes"
    assert tracked.bytes_after_deadline > 0, "the body did not stream past the deadline"
    assert elapsed <= limit, (
        f"streaming 503 drain took {elapsed:.2f}s; expected <= {limit:.2f}s "
        f"(deadline {budget}s + grace {grace}s + 0.35s slack), well under the "
        f"{comfy_mod._SYNTHETIC_DRAIN_MAX_S}s drain max"
    )
    assert writer.closed is True
    head, _sep, payload = writer.body().partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 503 Service Unavailable")
    assert b"Connection: close" in head
    assert json.loads(payload) == comfy_mod.wake_timeout_body()


@pytest.mark.asyncio
async def test_outer_gate_cancellation_keeps_failed_hook_without_bookkeeping(
    monkeypatch,
):
    """A hook that fails after gate cancellation leaves no half-updated state."""
    _prestart_evict_env(monkeypatch)
    started = asyncio.Event()
    release = asyncio.Event()

    async def failing_release():
        started.set()
        await release.wait()
        raise RuntimeError("release failed")

    comfy_mod.set_llama_evict_hook(failing_release)
    task: asyncio.Task | None = None
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                comfy_mod._vram_gate(comfy_running=False), timeout=0.2
            )
        await asyncio.wait_for(started.wait(), timeout=1.0)
        task = comfy_mod._evict_task
        assert task is not None and not task.done()
        release.set()
        assert await asyncio.wait_for(task, timeout=1.0) is False
        assert comfy_mod._evict_count == 0
        assert comfy_mod._last_evict_by_engine == {}
        assert comfy_mod._last_evict_monotonic is None
        assert comfy_mod._harvest_evict() is False
        assert comfy_mod._evict_task is None
        assert comfy_mod._evict_running_engine is None
        assert not comfy_mod._vram_gate_lock.locked()
    finally:
        release.set()
        pending = task or comfy_mod._evict_task
        if pending is not None and not pending.done():
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(pending), timeout=1.0)
        comfy_mod._evict_task = None
        comfy_mod._evict_running_engine = None
        comfy_mod.set_llama_evict_hook(None)


@pytest.mark.asyncio
async def test_evict_task_cancel_records_no_bookkeeping_and_harvests(monkeypatch):
    """An externally cancelled hook task leaves no booked eviction and clears."""
    _prestart_evict_env(monkeypatch)
    started = asyncio.Event()

    async def stalled_release():
        started.set()
        await asyncio.sleep(30)

    comfy_mod.set_llama_evict_hook(stalled_release)
    task: asyncio.Task | None = None
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                comfy_mod._vram_gate(comfy_running=False), timeout=0.2
            )
        await asyncio.wait_for(started.wait(), timeout=1.0)
        task = comfy_mod._evict_task
        assert task is not None and not task.done()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)
        assert task.cancelled()
        assert comfy_mod._evict_count == 0
        assert comfy_mod._last_evict_by_engine == {}
        assert comfy_mod._last_evict_monotonic is None
        assert comfy_mod._harvest_evict() is False
        assert comfy_mod._evict_task is None
        assert comfy_mod._evict_running_engine is None
        assert not comfy_mod._vram_gate_lock.locked()
    finally:
        pending = task or comfy_mod._evict_task
        if pending is not None and not pending.done():
            pending.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(pending), timeout=1.0)
        comfy_mod._evict_task = None
        comfy_mod._evict_running_engine = None
        comfy_mod.set_llama_evict_hook(None)


@pytest.mark.asyncio
async def test_probe_free_vram_mb_cancellation_kills_and_reaps_child(monkeypatch):
    """A gate cancelled mid-probe must not leak its nvidia-smi child."""
    started = asyncio.Event()

    class HangingProc:
        pid = 987654

        def __init__(self):
            self.killed = False
            self.waited = 0

        def kill(self):
            self.killed = True

        async def communicate(self):
            started.set()
            await asyncio.sleep(30)
            return b"", b""

        async def wait(self):
            self.waited += 1
            return 0

    proc = HangingProc()

    async def fake_exec(*args, **kwargs):
        return proc

    monkeypatch.setattr(comfy_mod.asyncio, "create_subprocess_exec", fake_exec)
    task = asyncio.create_task(comfy_mod._probe_free_vram_mb())
    try:
        await asyncio.wait_for(started.wait(), timeout=1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)
        assert proc.killed is True, "cancelled probe left the nvidia-smi child running"
        assert proc.waited == 1, "cancelled probe did not reap the nvidia-smi child"
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task


@pytest.mark.asyncio
async def test_prepare_upstream_wake_timeout_keeps_detached_evict_hook_running(
    monkeypatch,
):
    """The pre-start evict gate cancelled by the wake deadline still answers typed.

    The typed 503 returns, Comfy is never started, and the in-flight release
    hook stays detached, lands its bookkeeping later and can be harvested.
    """
    _env(
        monkeypatch,
        CARETAKER_COMFY_WAKE_TIMEOUT="0.3",
        CARETAKER_COMFY_START_COMMAND="echo start",
    )
    _prestart_evict_env(monkeypatch)
    started = asyncio.Event()
    release = asyncio.Event()
    hook_cancelled: list[int] = []

    async def slow_release():
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            hook_cancelled.append(1)
            raise
        return True

    starts: list[int] = []

    async def recording_start():
        starts.append(1)
        return True

    comfy_mod.set_llama_evict_hook(slow_release)
    monkeypatch.setattr(comfy_mod, "start_comfy", recording_start)
    task: asyncio.Task | None = None
    try:
        writer = _FakeWriter()
        session = comfy_mod._ProxySession(_HeadReader(), writer)
        assert await asyncio.wait_for(
            comfy_mod._prepare_upstream(session), timeout=2.0
        ) is False
        body = writer.body()
        assert b"503 Service Unavailable" in body
        assert b"comfy_wake_timeout" in body
        assert starts == [], "Comfy was started after the evict gate timed out"
        await asyncio.wait_for(started.wait(), timeout=1.0)
        task = comfy_mod._evict_task
        assert task is not None and not task.done()
        assert not task.cancelled()
        assert hook_cancelled == []
        assert not comfy_mod._vram_gate_lock.locked()
        assert comfy_mod._evict_count == 0
        release.set()
        await asyncio.wait_for(task, timeout=1.0)
        assert hook_cancelled == []
        assert comfy_mod._evict_count == 1
        assert comfy_mod._last_evict_by_engine["llama"] is not None
        assert comfy_mod._harvest_evict() is False
        assert comfy_mod._evict_task is None
        assert comfy_mod._evict_running_engine is None
    finally:
        release.set()
        pending = task or comfy_mod._evict_task
        if pending is not None and not pending.done():
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(pending), timeout=1.0)
        comfy_mod._evict_task = None
        comfy_mod._evict_running_engine = None
        comfy_mod.set_llama_evict_hook(None)
