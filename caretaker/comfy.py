"""ComfyUI lifecycle for caretaker: idle-stop + on-demand wake proxy.

The operator's spec (2026-09-23): GPU services shut down after 5 minutes of
non-use and are restarted by the caretaker on the next request — uniform
across hosts. ComfyUI on Windows runs as its own scheduled task, completely
outside the caretaker, holding VRAM around the clock.

Two mechanisms live here:

1. **Idle watcher** — poll ``{comfy_url}/queue`` every 30 s; when Comfy is up
   and both ``queue_running`` and ``queue_pending`` stay empty for
   ``CARETAKER_COMFY_IDLE_SECONDS`` (default 300; 0 = never stop), run
   ``CARETAKER_COMFY_STOP_COMMAND`` (e.g. ``schtasks /End /tn ComfyUIServer``).
   Any queued/executing work resets the timer.

   **No stop command means no release path** (caretaker#28): an unset or blank
   ``CARETAKER_COMFY_STOP_COMMAND`` is a static fact, decided once when the
   lifecycle is armed and said once there — the watcher then never attempts a
   stop and never warns about the missing command again, instead of writing a
   "no command configured" line on every tick forever. A *configured* stop that
   keeps failing is still logged per attempt, but retried with exponential
   backoff (30 s doubling to a ceiling, default 10 min, see
   ``CARETAKER_COMFY_STOP_RETRY_MAX_SECONDS``); one successful stop resets the
   schedule. ``astatus()`` keeps reporting the truth either way: the idle budget
   and ``stop_configured`` say whether the release can actually run.

   **Work, not traffic, resets the timer** (correction, 2026-12-09): the queue
   snapshot is the authority, and the only other thing that counts as work is a
   job submission the proxy recognises as it passes (``POST /prompt``, or the
   prefixed ``POST /api/prompt``). A proxied connection is *not* activity — a
   client polling ``GET /queue``, ``/system_stats`` or ``/object_info``, or
   holding a ``/ws`` progress socket, used to reset the clock on every connect
   and kept Comfy alive forever. A request the proxy has taken but not fully
   received — the wake probe, a slot wait, the VRAM gate, the upstream connect,
   a request still sitting unread on the socket, or a body that is still
   uploading — defers the stop by one tick instead: it must not be cut off, but
   it does not move the clock either. A submission only counts as work once its
   body has fully arrived, and a job in ``queue_running`` is never stopped. A
   hold that outlives ``CARETAKER_COMFY_REQUEST_MAX_SECONDS`` stops deferring
   and is logged as a stuck socket or a stalled client, and every connection's
   hold, slot and socket are folded exactly once by its session (caretaker#60: a
   missing exit left CLOSE-WAIT sockets behind, and the stop deferred forever).
   A session's *slot* is bound to the session, not to the handler coroutine that
   happens to be scheduled: the pump re-checks whether the client is still
   there, every write is bounded by the connection-silence budget, and the idle
   boundary reconciles the counter against the sessions that actually hold it,
   so a slot cannot outlive the sockets that held it (caretaker#62: an unbounded
   ``drain()`` let a client that stopped reading freeze both directions, and the
   only concurrency permit stayed consumed with no connection behind it).

2. **Wake proxy** — Comfy clients point at ``CARETAKER_COMFY_PROXY_PORT``
   (the public Comfy port); Comfy itself moves to the internal port. Before
   deciding anything the proxy reads the first request head from the client,
   bounded by ``CARETAKER_COMFY_HEAD_TIMEOUT`` (default 5 s) and
   ``_REQUEST_HEAD_MAX``. A passive read-only probe — ``GET /queue``,
   ``/system_stats``, ``/object_info``, ``/history``, ``/history/{id}``,
   ``/prompt`` or a real websocket handshake on ``/ws`` (``Upgrade: websocket``
   plus the ``Connection: upgrade`` token), plus their ``/api/...`` forms —
   never wakes ComfyUI and never runs the VRAM gate, its ``/free`` nudge, engine
   eviction or a connection slot: when Comfy is down the probe is answered with
   a synthetic 503 ``comfy_not_running``, when Comfy is up it is forwarded
   without a slot. An oversized probe head (above ``_REQUEST_HEAD_MAX``) is
   answered with a synthetic 503 ``request_head_too_large`` instead of a silent
   close. A plain HTTP probe's head gets one hop-by-hop
   ``Connection: close`` (replacing any existing ``Connection`` header; only a
   real websocket handshake on ``/ws`` — or ``/api/ws`` — is left untouched,
   never an arbitrary or incomplete ``Upgrade`` header) and the probe connection
   closes after the answer, so a later request on the same socket — a pooled
   client's ``POST /prompt`` — lands on a fresh connection through the normal
   wake/slot/gate path; a plain or malformed handshake on ``GET /ws`` is not a
   probe at all (caretaker#104). Any other request — a job submission, the
   Comfy UI (``GET /``), ``POST /interrupt``, ``POST /free``, ... — keeps the
   wake path: the proxy runs ``CARETAKER_COMFY_START_COMMAND`` (e.g.
   ``schtasks /Run /tn ComfyUIServer``), waits until the internal ``/queue``
   answers (one active wake deadline from before the pre-wake probe through
   the typed ``comfy_wake_timeout`` 503, derived from
   ``CARETAKER_COMFY_WAKE_TIMEOUT``, default 90 s — Comfy's python startup is
   slow; plus a bounded ≤50 ms pre-write drain grace so unread request bytes
   cannot RST the typed 503 away; the request-head read is bounded separately
   by ``CARETAKER_COMFY_HEAD_TIMEOUT``), then pumps bytes both ways
   transparently (HTTP and the ``/ws`` websocket flow through the raw TCP
   pipe); non-probe requests are replayed into the pump byte-identically and
   exactly once, so ``_WorkSniffer`` and the idle hold still see them. A client
   that sends no request head within the bound is closed quietly without
   waking ComfyUI.

Config (env, mirrors the TTS/STT module idiom):

- ``CARETAKER_COMFY_IDLE_SECONDS``  queue-empty budget (default 300; 0 = never stop)
- ``CARETAKER_COMFY_URL``           internal probe URL (default from the
                                    settings yaml ``services.comfyui_url``)
- ``CARETAKER_COMFY_START_COMMAND`` shell command that starts Comfy
- ``CARETAKER_COMFY_STOP_COMMAND``  shell command that stops Comfy
- ``CARETAKER_COMFY_STOP_RETRY_MAX_SECONDS``  ceiling for the idle-stop retry
                                    backoff (default 600: a stop command that
                                    keeps failing is retried at most once per
                                    ceiling, not on every tick)
- ``CARETAKER_COMFY_PROXY_PORT``    public listen port (default 0 = proxy off)
- ``CARETAKER_COMFY_PROXY_BIND``    listen interface (default 127.0.0.1 — the
                                    on-demand wake is local-only unless the
                                    operator explicitly exposes it; binding
                                    0.0.0.0 makes GPU-wake reachable LAN-wide
                                    without credentials, mirroring Comfy's own
                                    unauthenticated surface)
- ``CARETAKER_COMFY_HEAD_TIMEOUT``   seconds the proxy waits for the first
                                    request head before deciding (default 5;
                                    floats accepted; non-positive values collapse
                                    to a minimal 0.05 s bound; non-finite or
                                    > 3600 s values fall back to the default with
                                    a warning). A client that sends nothing within
                                    the bound is closed without waking ComfyUI
                                    (caretaker#104).
- ``CARETAKER_COMFY_INTERNAL_URL``  the real Comfy URL behind the proxy
- ``CARETAKER_COMFY_WAKE_TIMEOUT``  total seconds for one active wake, from
                                    before the proxy's pre-wake probe through
                                    the typed ``comfy_wake_timeout`` 503
                                    (default 90). It covers the pre-wake probe,
                                    the app-lease guard and pre-start eviction,
                                    the ``_start_lock`` wait, the start command,
                                    the readiness poll and the cancelled child's
                                    kill/reap cleanup, plus a bounded ≤50 ms
                                    pre-write drain grace so unread request
                                    bytes cannot RST the typed 503 away. The
                                    request-head read is bounded separately by
                                    ``CARETAKER_COMFY_HEAD_TIMEOUT``.
- ``CARETAKER_COMFY_CLOSE_GRACE``   seconds a *complete* request's answer may
                                    still land after the client's side ended
                                    (default 2; 0 = close at once). A client
                                    that disconnects mid-request is closed at
                                    once regardless — no answer is coming.
- ``CARETAKER_COMFY_REQUEST_MAX_SECONDS`` how long one request may stay
                                    partially received before it stops holding
                                    the idle release off (default 600; 0 =
                                    never). A real upload is bounded by
                                    bandwidth, so past this it is a stuck socket
                                    or a stalled client — and the tick says so.
- ``CARETAKER_COMFY_CONN_IDLE_TIMEOUT``  per-connection silence budget before
                                    the proxy closes it (default 300; 0 =
                                    never) — an abandoned client must not pin
                                    its connection slot forever. It bounds the
                                    *write* side as well as the read side: a
                                    peer that accepts no byte for it is as dead
                                    as a silent reader.
- ``CARETAKER_COMFY_SHUTDOWN_TIMEOUT`` seconds the wake proxy may spend closing
                                    its open sessions and its listening socket
                                    at shutdown (default 5). The lifespan
                                    shutdown is bounded, so a connection that
                                    will not die cannot hold the process until
                                    systemd's ``TimeoutStopSec`` SIGKILLs it.
- ``CARETAKER_COMFY_MAX_CONCURRENT``    proxied connection slots (default 1):
                                        clients wait for each other instead of
                                        piling onto the GPU
- ``CARETAKER_COMFY_SLOT_WAIT_TIMEOUT`` seconds a client may wait for a slot
                                        (default 300; 0 = wait indefinitely)
- ``CARETAKER_COMFY_VRAM_MIN_FREE_MB``  VRAM gate threshold (default 0 = gate
                                        off): connections proceed only when the
                                        GPU has at least this much free
- ``CARETAKER_COMFY_VRAM_POLICY``       ``wait`` (default: nudge Comfy's /free
                                        and re-probe), ``fail`` (reject at
                                        once with a 503) or ``evict`` (free the
                                        memory another engine holds: llama
                                        first, then Strata)
- ``CARETAKER_COMFY_VRAM_WAIT_SECONDS`` gate budget before rejecting (default 120)
- ``CARETAKER_COMFY_EVICT_MIN_TENURE_S`` anti-flap: minimum seconds between two
                                        evictions *of the same engine* under the
                                        ``evict`` policy (default 180) — a queued
                                        comfy burst must not unload/reload an
                                        engine on every request; the evicted
                                        engine re-loads itself on its next
                                        request through the existing ``/ensure``
                                        (llama) or ``/strata/ensure`` path

The ``evict`` policy is the cross-workload GPU arbiter. Comfy's own cache is
released first (its ``/free`` nudge), and only when that is not enough — or
cannot be asked, because Comfy is still down — does the gate release the engine
holding the memory. Candidates are tried in a fixed order (see
``_EVICT_ORDER``), one at a time, each only after the previous release
*completed* and a fresh probe still reports a shortfall; each released engine
carries its own anti-flap tenure. Because a release can fail or be
unconfirmable, a wake that needs one gates BEFORE it starts Comfy: the wake then
answers 503 instead of starting Comfy on top of the engine that still owns the
VRAM. ``wait`` and ``fail`` never release another engine and keep their
start-then-gate order unchanged.

Mirrors the TTS/STT module contract: ``init()`` from server.py, a 30 s
exception-proof watcher loop, and a ``status()`` for the control API.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import time
from collections.abc import Awaitable, Callable, Mapping
from contextvars import ContextVar
from typing import Any
from urllib.parse import urlparse

import httpx

from . import apps as apps_mod
from . import config as config_mod

logger = logging.getLogger("caretaker.comfy")

# One active wake's absolute deadline is propagated into start_comfy() and the
# cancelled start child's reap through ContextVars rather than new keyword
# arguments, so direct callers and existing start_comfy()/_shell() test doubles
# keep their signatures while each proxied connection still carries its own
# deadline.
_wake_deadline: ContextVar[float | None] = ContextVar(
    "caretaker_comfy_wake_deadline", default=None
)
_shell_reap_deadline: ContextVar[float | None] = ContextVar(
    "caretaker_comfy_shell_reap_deadline", default=None
)


class ComfyWakeTimeout(TimeoutError):
    """Comfy did not become ready within the total wake deadline.

    Raised when the active wake — the proxy's pre-wake probe, app-lease guard,
    pre-start eviction, the ``_start_lock`` wait, the start command, the
    readiness poll and child cleanup — exceeds one deadline derived from
    ``CARETAKER_COMFY_WAKE_TIMEOUT``. The request-head read is bounded
    separately by ``CARETAKER_COMFY_HEAD_TIMEOUT``. Callers translate it to the
    typed 503 ``comfy_wake_timeout`` refusal (caretaker#58); writing that
    refusal may still take a bounded ≤50 ms pre-write drain grace so unread
    request bytes do not RST it away.
    """


_last_activity_monotonic: float | None = None
_watcher_task: asyncio.Task | None = None
_proxy_server: asyncio.AbstractServer | None = None
_start_lock = asyncio.Lock()
_enabled = False
# Idle-release retry policy (caretaker#28). An *unconfigured* stop command is a
# static fact, not a failure: it is reported once at arm time and the watcher
# never attempts a stop (see ``stop_configured``). A *configured* stop that keeps
# failing is retried with exponential backoff — one tick (30 s) doubling to a
# ceiling — and a successful stop resets the schedule, so the journal carries one
# line per attempt at a falling rate instead of ~120 warnings per hour forever.
# Backoff, not a give-up state: a stop command usually fails because the engine is
# mid-shutdown or its service is busy, and that condition clears by itself.
_IDLE_WATCHER_PERIOD_S = 30.0
_stop_failures = 0
_stop_retry_not_before = 0.0
# Open holds on the idle release (``_IdleHold``): a connection whose request has
# been accepted but not fully received. The wake probe, a slot wait, the VRAM
# gate and the upstream connect can hold a client's request for seconds, and a
# request body can stream in for longer still, so the idle watcher must not stop
# Comfy underneath either. This is a *deferral*, never activity — it does not
# touch the idle clock (an open connection is not work; see ``_WorkSniffer``).
#
# ``_open_holds`` is the same population with each hold's age: a hold that is
# older than ``CARETAKER_COMFY_REQUEST_MAX_SECONDS`` is a stuck socket or a
# stalled client, not an upload, and must never defer the release silently for
# good (caretaker#60).
_idle_holds = 0
_open_holds: set = set()
# Connection-slot serialization (API/MCP clients wait on each other) + the
# VRAM gate state surfaced through astatus().
_slot_semaphore: asyncio.Semaphore | None = None
_slot_semaphore_size = 0
_slot_active = 0
_slot_waiting = 0
# Everything a proxied connection owns lives on its ``_ProxySession``; this is
# the registry of the sessions that have not folded yet. It exists so a slot's
# fate does not depend on a handler coroutine still being scheduled: a slot is
# only legitimate while a registered session that can release it exists, and
# that invariant is checked instead of assumed (caretaker#62).
_live_sessions: set = set()
_last_free_mb: int | None = None
_vram_policy_warned = False
# Serializes the VRAM gate: even with MAX_CONCURRENT > 1 only one probe/nudge
# loop may run at a time, or N clients turn the /free nudge into a herd that
# can unload Comfy models mid-job.
_vram_gate_lock = asyncio.Lock()
# The evict-policy hooks (cross-workload GPU arbiter): when a proxied comfy
# connection cannot get VRAM because another engine owns it, the gate releases
# that engine through its own owner's hook, and the next request re-loads it
# (llama via /ensure, Strata via /strata/ensure). server.py wires
# ``manager.unload`` and the Strata surface's ``release_strata`` at lifespan
# startup; the hooks are plain attributes so a missing/injected manager degrades
# to a warning instead of a broken proxy.
#
# Fixed candidate order, one release at a time, each only after the previous
# one completed and a fresh probe still reports a shortfall:
#
# 1. ``llama`` — caretaker's primary engine and the arbiter's established
#    target. ``Caretaker.unload`` is an in-process, lock-serialised stop with
#    its own bookkeeping and VRAM-slot release; on a host where llama is not
#    loaded it returns without process or network I/O. Keeping it first means
#    the llama-only host observes exactly its previous call sequence, and a
#    Strata occupant pays one cheap no-op instead of a process-group drain on
#    the wrong engine.
# 2. ``strata`` — released through the Strata surface's own ``release_strata``
#    (never a shell command and never a second controller). It is the
#    process-group drain: the expensive candidate, and the one that can fail on
#    an engine this caretaker has no handle for.
#
# The exclusivity rules make at most one of them hold the GPU today, but the
# gate does not assume that silently: with both armed, the second release is
# attempted only on probe evidence that the first freed too little. A failed
# release stops the escalation (the pass degrades to probe-only waiting), so a
# broken exclusivity invariant is reported instead of silently starving the
# wake.
_llama_evict_hook: Callable[[], Awaitable[object]] | None = None
_strata_evict_hook: Callable[[], Awaitable[object]] | None = None
_EVICT_ORDER: tuple[str, ...] = ("llama", "strata")
# Completion time of the latest eviction, for the status surface, plus the
# per-engine tenure timestamps: evicting llama must not silence the Strata
# release (different engines, different reload costs), and neither may a no-op
# release of the engine that was already down count as an eviction or block the
# engine that is warm (a hook reports that explicitly, caretaker#119).
_last_evict_monotonic: float | None = None
_last_evict_by_engine: dict[str, float] = {}
_evict_count = 0
# The eviction currently running, if any. A hook *is* a whole engine unload
# (``stop()`` of a subprocess or ``systemctl stop``, a Strata process-group
# drain), so it is only ever waited on until the gate's deadline — never
# cancelled (see ``_await_evict``) — and at most ONE runs at a time, whatever
# the engine: a second gate pass that finds it in flight waits its own budget
# out instead of stacking releases.
_evict_task: asyncio.Future[bool] | None = None
_evict_running_engine: str | None = None


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    """Parse an integer env value; fall back to the default on garbage so a
    misconfiguration can never abort the caretaker boot or wedge the watcher
    (the TTS/STT modules accept the same laxity via their own env reads)."""
    raw = _env(name, str(default)).strip()
    try:
        return int(raw)
    except ValueError:
        logger.warning("⚠️ %s=%r is not an integer — using %s", name, raw, default)
        return default


def _wake_timeout_seconds() -> float:
    """Total budget (seconds) for one cold Comfy wake.

    Read per call like every other comfy setting. Accepts any positive finite
    float (sub-second values are used by tests); unset, non-numeric, NaN,
    infinite or non-positive values warn and fall back to 90 s so a
    misconfiguration can never wedge or abort the wake path."""
    default = 90.0
    raw = _env("CARETAKER_COMFY_WAKE_TIMEOUT", "90").strip()
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "⚠️ CARETAKER_COMFY_WAKE_TIMEOUT=%r is not a number — using %.0f s",
            raw,
            default,
        )
        return default
    if not math.isfinite(value) or value <= 0:
        logger.warning(
            "⚠️ CARETAKER_COMFY_WAKE_TIMEOUT=%r must be a positive finite number — "
            "using %.0f s",
            raw,
            default,
        )
        return default
    return value


def _wake_timeout_error(budget: float) -> ComfyWakeTimeout:
    """Build the typed wake-timeout error carrying the configured budget."""
    return ComfyWakeTimeout(
        f"Comfy did not become ready within the wake timeout ({budget:g} s)"
    )


def comfy_url() -> str:
    """Internal probe URL: env override, else the settings-yaml comfyui_url."""
    override = _env("CARETAKER_COMFY_URL", "").strip()
    if override:
        return override.rstrip("/")
    try:
        return config_mod.comfyui_url().rstrip("/")
    except Exception:  # noqa: BLE001 — settings yaml absent/corrupt
        return _env("CARETAKER_COMFY_INTERNAL_URL", "http://127.0.0.1:8189").rstrip("/")


def comfy_enabled() -> bool:
    """Comfy lifecycle is available on every host; the commands decide whether
    stop/start can actually run (they are no-ops when unset)."""
    return _env("CARETAKER_COMFY_IDLE_SECONDS", "300") != "0" or _env(
        "CARETAKER_COMFY_PROXY_PORT", "0"
    ) not in ("", "0")


def stop_configured() -> bool:
    """Is a stop command configured at all? Without one there is no release path.

    A static fact, not a transient failure: it is reported exactly once when the
    lifecycle is armed (``init_async``) and the idle watcher then neither
    attempts a stop nor logs about the missing command on a tick. Before this
    decision the empty-command warning was re-emitted every 30 s, forever
    (caretaker#28). The check reads the env on call, like every other comfy
    setting, so the decision can never go stale within a process."""
    return bool(_env("CARETAKER_COMFY_STOP_COMMAND", "").strip())


def _idle_seconds() -> int:
    return _env_int("CARETAKER_COMFY_IDLE_SECONDS", 300)


async def _queue_snapshot(timeout_s: float = 5.0) -> dict[str, Any] | None:
    """Return the /queue body, or None when Comfy is unreachable."""
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.get(f"{comfy_url()}/queue")
        if resp.status_code != 200:
            return None
        body = resp.json()
        if not isinstance(body, dict):
            return None
        return body
    except Exception:  # noqa: BLE001 — unreachable = not running
        return None


# An active-wake refusal written after its deadline has expired may still
# drain unread inbound bytes for this tiny bounded grace: closing a socket with
# unread request-body data makes TCP emit RST, which can discard the typed 503.
_WAKE_503_DRAIN_GRACE_S = 0.05
_SYNTHETIC_DRAIN_MAX_S = 2.0
_SHELL_REAP_TIMEOUT_S = 1.0


def _shell_reap_reserve(remaining: float) -> float:
    """Part of the wake budget kept back for killing/reaping a cancelled child.

    Ordinary budgets keep the full ``_SHELL_REAP_TIMEOUT_S``; a sub-second
    remaining budget scales the reserve to a quarter so the cleanup still fits
    inside the total deadline."""
    return min(_SHELL_REAP_TIMEOUT_S, max(0.0, remaining) * 0.25)


def _shell_reap_timeout_s() -> float:
    """Reap bound for a cancelled lifecycle child (wake-deadline aware)."""
    deadline = _shell_reap_deadline.get()
    if deadline is None:
        return _SHELL_REAP_TIMEOUT_S
    return min(_SHELL_REAP_TIMEOUT_S, max(0.0, deadline - time.monotonic()))


async def _discard_shell_child(proc: asyncio.subprocess.Process, *, label: str) -> None:
    """Kill a cancelled lifecycle shell child and reap it briefly.

    Same cleanup shape as ``apps._discard_child``: cancellation of a start or
    stop command must not leave its direct child running (caretaker#58). The
    reap is bounded (by the wake cleanup deadline when one is reserved) so
    cleanup never holds the caller forever or past its wake budget."""
    try:
        proc.kill()
    except ProcessLookupError:
        pass
    except Exception as exc:  # noqa: BLE001 — cleanup never becomes the failure
        logger.debug("Comfy %s: could not kill shell child: %r", label, exc)
    reap_timeout = _shell_reap_timeout_s()
    if reap_timeout <= 0:
        logger.warning(
            "⚠️ Comfy %s: no cleanup time left in the wake budget for child %s — "
            "leaving its exit to the child watcher",
            label,
            proc.pid,
        )
        return
    try:
        await asyncio.wait_for(proc.wait(), timeout=reap_timeout)
    except TimeoutError:
        logger.warning(
            "⚠️ Comfy %s: child %s survived SIGKILL within %gs — leaving its exit to "
            "the child watcher",
            label,
            proc.pid,
            reap_timeout,
        )
    except ProcessLookupError:
        pass


async def _shell(command: str, *, label: str) -> bool:
    """Run a lifecycle shell command; returns True on exit code 0.

    Cancellation (for example the wake budget cancelling a hanging start
    command) kills and reaps the direct child before re-raising, so the child
    is never left orphaned; normal success/failure semantics are unchanged."""
    if not command.strip():
        logger.warning("Comfy %s: no command configured", label)
        return False
    proc = await asyncio.create_subprocess_shell(
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _stdout, stderr = await proc.communicate()
    except BaseException:
        await _discard_shell_child(proc, label=label)
        raise
    if proc.returncode == 0:
        logger.info("✅ Comfy %s: %s", label, command)
        return True
    logger.warning(
        "⚠️ Comfy %s failed (rc=%s): %s", label, proc.returncode, stderr.decode(errors="replace")[:200]
    )
    return False


async def start_comfy() -> bool:
    """Start Comfy via the configured command; wait until /queue answers.

    One total budget (``CARETAKER_COMFY_WAKE_TIMEOUT``, default 90 s) bounds
    the whole cold-start critical section: waiting for ``_start_lock``, the
    start command and the readiness polling. A caller that already set an
    absolute wake deadline (the proxy, from before its pre-wake probe) passes
    it through the ``_wake_deadline`` context; a no-argument call derives the
    deadline from the budget here. Part of the remaining budget is reserved
    for killing/reaping a cancelled start child, so cleanup cannot push the
    total past the deadline. Expiry raises :class:`ComfyWakeTimeout` instead
    of returning False (caretaker#58).

    Takes the same active-app-lease claim as every ensure path (zero wait) so
    the Comfy wake proxy and any other caller cannot start a GPU workload while
    an app holds an active lease. Raises ``apps.AppLeaseBusyError``; callers
    translate it to the flat ``gpu_busy_app_active`` refusal.
    """
    budget = _wake_timeout_seconds()
    deadline = _wake_deadline.get()
    if deadline is None:
        deadline = time.monotonic() + budget
    if deadline - time.monotonic() <= 0:
        logger.warning("⚠️ Comfy did not answer within the wake timeout (%.3g s)", budget)
        raise _wake_timeout_error(budget)
    await apps_mod.guard_app_leases(0)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        logger.warning("⚠️ Comfy did not answer within the wake timeout (%.3g s)", budget)
        raise _wake_timeout_error(budget)
    reserve = _shell_reap_reserve(remaining)
    operation_deadline = deadline - reserve
    reap_token = _shell_reap_deadline.set(deadline)
    try:
        try:
            async with asyncio.timeout_at(operation_deadline) as cm:
                async with _start_lock:
                    if await _queue_snapshot(timeout_s=3.0) is not None:
                        return True  # already up (race with another waker)
                    started = await _shell(
                        _env("CARETAKER_COMFY_START_COMMAND", ""), label="start"
                    )
                    if not started:
                        return False
                    while True:
                        if await _queue_snapshot(timeout_s=3.0) is not None:
                            logger.info("✅ Comfy up after wake — serving")
                            return True
                        await asyncio.sleep(2.0)
        except TimeoutError:
            if cm.expired():
                logger.warning(
                    "⚠️ Comfy did not answer within the wake timeout (%.3g s)", budget
                )
                raise _wake_timeout_error(budget) from None
            raise
    finally:
        _shell_reap_deadline.reset(reap_token)


async def stop_comfy() -> bool:
    """Stop Comfy via the configured command (VRAM release)."""
    stopped = await _shell(_env("CARETAKER_COMFY_STOP_COMMAND", ""), label="stop")
    if stopped:
        _reset_idle_clock()
    return stopped


def _reset_idle_clock() -> None:
    global _last_activity_monotonic
    _last_activity_monotonic = time.monotonic()


def mark_used() -> None:
    """Record *work*: a job submission reached Comfy through the proxy.

    Called from the proxy's request-line classifier (``_WorkSniffer``) — never
    on connection setup. Merely connecting, polling ``/queue`` or holding a
    ``/ws`` progress socket is traffic, and traffic does not reset the idle
    clock (the queue snapshot plus this marker are the whole clock)."""
    global _last_activity_monotonic
    _last_activity_monotonic = time.monotonic()


# The documented submission surfaces: Comfy's own ``POST /prompt`` and the
# prefixed form a fronting proxy or client may use. Only these count as work.
_SUBMISSION_PATHS: tuple[str, ...] = ("/prompt", "/api/prompt")
# Passive read-only surfaces (caretaker#104): a GET to one of these never wakes
# ComfyUI and never enters the slot gate, VRAM gate or eviction path. Each entry
# is also accepted with an ``/api`` prefix, and ``/history/{id}`` is matched as a
# prefix. ``GET /ws`` is only a probe with a websocket ``Upgrade`` header; a
# plain GET /ws is not an upgrade and keeps the normal wake/gate path.
# ``GET /`` (the Comfy UI) is deliberately not here: it must wake.
_PASSIVE_PROBE_PATHS: tuple[str, ...] = (
    "/queue",
    "/system_stats",
    "/object_info",
    "/history",
    "/prompt",
    "/ws",
)
# How many bytes of a single request head are buffered before the framer gives
# up. 8 KiB covers a real client head with cookies and an authorization header
# (the common server default is 8-16 KiB); beyond it the queue snapshot stays
# the authority instead of buffering without bound.
_REQUEST_HEAD_MAX = 8192
# The head wait is a deadline, never zero: a minimal bound still lets a request
# already in flight be read while keeping a silent connection from pinning the
# idle hold or delaying the close.
_MIN_HEAD_TIMEOUT_S = 0.05
_DEFAULT_HEAD_TIMEOUT_S = 5.0
# A finite ceiling keeps a garbage/absurdly large value from silently disabling
# the bound; values above it fall back to the default with a warning.
_MAX_HEAD_TIMEOUT_S = 3600.0


def _request_path(target: str) -> str:
    """Path of an HTTP request target, normalising absolute-form and queries."""
    if "://" in target:  # absolute-form request target
        target = urlparse(target).path or "/"
    return target.split("?", 1)[0].split("#", 1)[0]


def _head_headers(raw_head: bytes) -> dict[str, str]:
    """Parse request headers (lowercase names) from a prefetched head buffer."""
    lines = raw_head.decode("latin-1").split("\r\n")
    headers: dict[str, str] = {}
    for line in lines[1:]:
        name, sep, value = line.partition(":")
        if sep:
            headers[name.strip().lower()] = value.strip()
    return headers


def _is_submission(request_line: str) -> bool:
    """True when a client's first request line submits a job.

    Only the method and the path are read — never a body. An absolute-form
    request target (a proxy-style client) is normalised, and a query string or
    trailing slash is ignored."""
    parts = request_line.split()
    if len(parts) < 2 or parts[0].upper() != "POST":
        return False
    path = _request_path(parts[1])
    return (path.rstrip("/") or "/") in _SUBMISSION_PATHS


def _passive_probe_path(request_line: str) -> str | None:
    """Normalised path of a ``GET`` request line, or None for another method."""
    parts = request_line.split()
    if len(parts) < 2 or parts[0].upper() != "GET":
        return None
    path = _request_path(parts[1]).rstrip("/") or "/"
    if path.startswith("/api/"):
        path = path[4:] or "/"
    return path


def _websocket_upgrade_headers(headers: dict[str, str] | None) -> bool:
    """True when headers carry both halves of a websocket upgrade handshake:
    ``Upgrade: websocket`` and the ``upgrade`` token in ``Connection``."""
    if not headers:
        return False
    connection_tokens = {
        token.strip() for token in headers.get("connection", "").lower().split(",")
    }
    return (
        "websocket" in headers.get("upgrade", "").lower()
        and "upgrade" in connection_tokens
    )


def _is_websocket_upgrade_probe(
    request_line: str, headers: dict[str, str] | None
) -> bool:
    """True for a real websocket upgrade probe on the normalised ``/ws`` path."""
    return _passive_probe_path(request_line) == "/ws" and _websocket_upgrade_headers(
        headers
    )


def _is_passive_probe(request_line: str, headers: dict[str, str] | None = None) -> bool:
    """True when a client's first request line is a passive read-only poll.

    Only ``GET`` qualifies, and only on the documented read-only surfaces
    (``/queue``, ``/system_stats``, ``/object_info``, ``/history``,
    ``/history/{id}``, ``/prompt``) — with or without the ``/api`` prefix.
    ``/ws`` is a probe only for a real websocket handshake: ``Upgrade`` must
    announce ``websocket`` and ``Connection`` must contain the ``upgrade``
    token; a plain or malformed ``GET /ws`` is not a probe and stays on the
    normal wake/gate path. The target is normalised like ``_is_submission``:
    absolute-form is reduced to its path, and a query string, fragment or
    trailing slash is ignored."""
    path = _passive_probe_path(request_line)
    if path is None:
        return False
    if path == "/ws":
        return _is_websocket_upgrade_probe(request_line, headers)
    return path in _PASSIVE_PROBE_PATHS or path.startswith("/history/")


def _classify_request_head(buffer: bytes) -> str:
    """Classify prefetched request bytes: ``probe``, ``non_probe`` or ``need_more``.

    A probe is only final on the complete request head: ``GET /ws`` needs its
    websocket handshake headers, and a probe head is rewritten to
    ``Connection: close`` before forwarding. Before the first request line is
    complete, bytes that cannot begin a ``GET`` request line already prove this
    is not a probe — so a non-HTTP byte stream or a POST wakes immediately
    without waiting for a head terminator it never sends."""
    if not buffer:
        return "need_more"
    line_end = buffer.find(b"\r\n")
    if line_end != -1:
        line = buffer[:line_end].decode("latin-1")
        head_end = buffer.find(b"\r\n\r\n")
        if head_end != -1:
            headers = _head_headers(buffer[:head_end])
            return "probe" if _is_passive_probe(line, headers) else "non_probe"
        path = _passive_probe_path(line)
        if path is not None and (
            path in _PASSIVE_PROBE_PATHS or path.startswith("/history/")
        ):
            return "need_more"  # wait for the complete head (/ws needs Upgrade)
        return "non_probe"
    prefix = bytes(buffer[:4]).upper()
    if len(prefix) < 4:
        return "need_more" if b"GET ".startswith(prefix) else "non_probe"
    return "need_more" if prefix == b"GET " else "non_probe"


def _probe_forward_head(head: bytes) -> tuple[bytes, bool]:
    """Prepare a classified probe head for forwarding.

    Returns ``(forward_bytes, single_request)``. A plain HTTP probe is rewritten
    to carry one hop-by-hop ``Connection: close`` header (any existing
    ``Connection`` headers are replaced, never duplicated); the rest of the
    request head is unchanged and any bytes after the head are dropped. The
    probe connection is then single-request: ComfyUI closes it after the answer
    and the proxy refuses to forward a later request on it, so a submission on a
    probe-primed keep-alive socket can never bypass the wake/slot/gate path of a
    fresh connection.

    Only a real websocket handshake (``Upgrade: websocket`` plus the ``upgrade``
    ``Connection`` token) on ``/ws`` (normalised, so ``/api/ws`` counts) is
    returned untouched with ``single_request=False``: closing it would break the
    upgrade. Any other probe — even one carrying an ``Upgrade`` header on
    another path or missing the ``Connection: upgrade`` token — still gets the
    ``Connection: close`` rewrite and the single-request guard.
    """
    head_end = head.find(b"\r\n\r\n")
    if head_end == -1:
        return head, False  # caller only classifies complete heads; stay safe
    headers = _head_headers(head[:head_end])
    lines = head[:head_end].split(b"\r\n")
    first_line, header_lines = lines[0], lines[1:]
    if _is_websocket_upgrade_probe(first_line.decode("latin-1"), headers):
        # Only a real websocket handshake on /ws is left untouched; an
        # arbitrary/incomplete Upgrade header must not bypass the rewrite and
        # single-request guard.
        return head, False
    kept: list[bytes] = []
    for line in header_lines:
        name, sep, _value = line.partition(b":")
        if sep and name.strip().lower() == b"connection":
            continue  # replace, never duplicate
        kept.append(line)
    kept.append(b"Connection: close")
    rewritten = b"\r\n".join([first_line, *kept]) + b"\r\n\r\n"
    return rewritten, True


async def _prefetch_request_head(reader: asyncio.StreamReader) -> tuple[bytes, str]:
    """Read the first request head with a bounded wait and byte cap.

    Returns ``(prefetched, kind)`` with kind ``probe`` | ``non_probe`` |
    ``none``. The bytes are kept exactly as read so the pump can replay them
    first; a probe is returned only with its complete head (it is rewritten
    before forwarding), while a proven non-probe is returned as soon as the
    first line settles it. The wait is bounded by
    ``CARETAKER_COMFY_HEAD_TIMEOUT`` as a total deadline (a trickling client
    cannot stretch it forever) and the buffer by ``_REQUEST_HEAD_MAX``.
    ``none`` means no complete request arrived (nothing sent, EOF, or an
    incomplete head within the bound): the caller closes quietly and never wakes
    ComfyUI."""
    timeout_s = _head_timeout_seconds()
    deadline = time.monotonic() + timeout_s
    buffer = bytearray()
    while len(buffer) < _REQUEST_HEAD_MAX:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        size = min(65536, _REQUEST_HEAD_MAX - len(buffer))
        try:
            chunk = await asyncio.wait_for(reader.read(size), timeout=remaining)
        except TimeoutError:
            break
        except (ConnectionError, OSError):
            break
        if not chunk:
            break  # EOF: classify what already arrived
        buffer.extend(chunk)
        kind = _classify_request_head(bytes(buffer))
        # A proven non-probe (a non-GET stream, a POST, garbage) wakes
        # immediately; a probe is read through the complete head so it can be
        # rewritten/classified on the whole head, bounded by the deadline/cap.
        if kind == "non_probe":
            return bytes(buffer), kind
        if kind == "probe" and b"\r\n\r\n" in buffer:
            return bytes(buffer), kind
    kind = _classify_request_head(bytes(buffer))
    if kind == "need_more":
        # An oversized non-probe first line keeps the wake behaviour; an
        # incomplete probe head is no request at all and never wakes ComfyUI.
        if buffer and len(buffer) >= _REQUEST_HEAD_MAX:
            line_end = bytes(buffer).find(b"\r\n")
            if line_end != -1:
                path = _passive_probe_path(bytes(buffer)[:line_end].decode("latin-1"))
                if path is not None and (
                    path in _PASSIVE_PROBE_PATHS or path.startswith("/history/")
                ):
                    return bytes(buffer), "none"
            return bytes(buffer), "non_probe"
        return bytes(buffer), "none"
    return bytes(buffer), kind


class _WorkSniffer:
    """Recognise work in the client → upstream byte stream of a connection.

    This is the smallest HTTP *framer* that can answer one question: has this
    connection delivered a complete job submission? Request heads are parsed
    (bounded by ``_REQUEST_HEAD_MAX``), bodies are followed in both legal
    HTTP/1.1 framings — ``Content-Length`` and ``Transfer-Encoding: chunked`` —
    and the connection is followed for as long as it lasts: a client can send
    several requests on a keep-alive socket, so classification never stops after
    the first request. (The proxy now makes passive-probe connections
    single-request so a later submission cannot bypass wake/slot/gate; the
    framer still follows the whole stream for every other connection.)

    A submission counts when it has been **fully received**, not when its head
    arrives: a large prompt graph can stream in for longer than the idle budget,
    and a head-only marker would let the watcher stop Comfy in the middle of the
    upload. ``in_message`` exposes "partially received" so the proxy can keep
    the idle release away for exactly as long as that lasts.

    Only framing it cannot follow ends classification, and it says so instead of
    guessing: a transfer coding other than ``chunked`` (nothing Comfy receives
    uses one), a ``/ws`` upgrade (after which there are no further request
    heads), non-HTTP bytes, or a head over the bound. In those cases the request
    is marked as work best effort and the queue snapshot stays the authority.

    Nothing is reordered or delayed: every chunk is forwarded unchanged and only
    the bytes needed to read framing are retained. Classification can only miss
    work, never invent it — a miss falls back to the queue snapshot."""

    __slots__ = (
        "_body_left",
        "_chunk_buf",
        "_chunk_left",
        "_chunk_state",
        "_chunked",
        "_decided",
        "_head",
        "_is_work",
        "_on_work",
        "_stopped",
    )

    def __init__(self, on_work: Callable[[], None]) -> None:
        self._on_work = on_work
        self._head = b""
        self._body_left = 0
        self._chunked = False
        self._chunk_state = "size"  # "size" | "data" | "data_end" | "trailer"
        self._chunk_left = 0
        self._chunk_buf = b""
        self._is_work = False
        self._decided = False
        self._stopped = False

    @property
    def decided(self) -> bool:
        """True once the first request line has been classified."""
        return self._decided or self._stopped

    @property
    def pending_body(self) -> bool:
        """True while a request body is still arriving (either framing)."""
        return not self._stopped and (self._body_left > 0 or self._chunked)

    @property
    def in_message(self) -> bool:
        """True while a request is only partially received.

        That is every state between "the connection was accepted" and "the
        request is complete": nothing classified yet, a *head* still being
        assembled across chunks, a ``Content-Length`` body still arriving, or a
        chunked body that has not reached its terminator. Exactly one state is
        *not* a message in progress — a completed request, which is where a
        keep-alive client waits between requests — plus the framing the framer
        has given up on. The proxy keys its idle deferral on this, so the
        release can never land inside a request, and a poll that has just
        completed still leaves the backend releasable."""
        return not self._stopped and (
            not self._decided or bool(self._head) or self._body_left > 0 or self._chunked
        )

    def feed(self, chunk: bytes) -> None:
        if self._stopped or not chunk:
            return
        buffer = self._head + chunk
        self._head = b""
        pos = 0
        while True:
            if self._body_left:
                # A Content-Length body is skipped, never parsed: nothing in it
                # can be mistaken for a request line.
                skip = min(self._body_left, len(buffer) - pos)
                self._body_left -= skip
                pos += skip
                if self._body_left:
                    return  # body still arriving
                self._request_complete()
                if pos >= len(buffer):
                    return
                continue
            if self._chunked:
                next_pos = self._advance_chunked(buffer, pos)
                if next_pos is None:
                    return  # chunked body still arriving
                pos = next_pos
                if pos >= len(buffer):
                    return
                continue
            end = buffer.find(b"\r\n\r\n", pos)
            if end == -1:
                tail = buffer[pos:]
                if len(tail) >= _REQUEST_HEAD_MAX:
                    self._stopped = True  # not HTTP we can follow
                else:
                    self._head = tail
                return
            self._classify(buffer[pos:end])
            self._decided = True
            if self._stopped:
                return
            pos = end + 4
            if not self._body_left and not self._chunked:
                self._request_complete()
            if pos >= len(buffer):
                return

    def _classify(self, raw_head: bytes) -> None:
        """Read one request head: is it a submission, how is its body framed?"""
        lines = raw_head.decode("latin-1").split("\r\n")
        headers: dict[str, str] = {}
        for line in lines[1:]:
            name, sep, value = line.partition(":")
            if sep:
                headers[name.strip().lower()] = value.strip()
        self._is_work = _is_submission(lines[0])
        if "websocket" in headers.get("upgrade", "").lower():
            # A ws upgrade ends the HTTP message stream: no more request heads.
            self._stopped = True
            self._request_complete()
            return
        coding = headers.get("transfer-encoding", "").lower()
        if coding:
            if "chunked" in coding:
                self._chunked = True
                self._chunk_state = "size"
                self._chunk_left = 0
                self._chunk_buf = b""
                return
            # A transfer coding we cannot follow: mark what we saw, stop here.
            self._stopped = True
            self._request_complete()
            return
        try:
            self._body_left = max(0, int(headers.get("content-length", "0") or 0))
        except ValueError:
            self._stopped = True
            self._request_complete()

    def _advance_chunked(self, buffer: bytes, pos: int) -> int | None:
        """Consume chunked framing from ``buffer[pos:]``.

        Returns the position after the terminating chunk, or None when more
        bytes are needed. Chunk *content* is never retained or parsed — only the
        framing is — and an unparsable size line ends classification."""
        while True:
            if self._chunk_state in ("size", "trailer"):
                # Search the *combined* buffer: a chunk-size CRLF can be split
                # across two reads (``b"2\\r"`` then ``b"\\n{}"``), and looking
                # only at the new bytes would splice the saved prefix onto the
                # chunk content and fail the size parse.
                data = self._chunk_buf + buffer[pos:]
                end = data.find(b"\r\n")
                if end == -1:
                    if len(data) > _REQUEST_HEAD_MAX:
                        self._stopped = True
                        self._request_complete()
                        return None
                    self._chunk_buf = data
                    return None
                line = data[:end]
                # How many of the *new* bytes that line consumed (it may have
                # started in the previous read).
                consumed = end + 2 - len(self._chunk_buf)
                self._chunk_buf = b""
                pos += max(0, consumed)
                if self._chunk_state == "trailer":
                    if line:
                        continue  # a trailer field; the body ends at a blank line
                    self._chunked = False
                    self._chunk_state = "size"
                    self._request_complete()
                    return pos
                try:
                    size = int(line.split(b";", 1)[0].strip() or b"0", 16)
                except ValueError:
                    self._stopped = True
                    self._request_complete()
                    return None
                if size <= 0:
                    self._chunk_state = "trailer"
                    continue
                self._chunk_left = size
                self._chunk_state = "data"
                continue
            if self._chunk_state == "data":
                skip = min(self._chunk_left, len(buffer) - pos)
                self._chunk_left -= skip
                pos += skip
                if self._chunk_left:
                    return None
                self._chunk_state = "data_end"
                continue
            # "data_end": the line break that closes a chunk. Consumed one byte
            # at a time so a split CRLF (or every chunk fitting in its own TCP
            # segment) needs no extra buffer.
            if pos < len(buffer) and buffer[pos:pos + 1] in (b"\r", b"\n"):
                pos += 1
                continue
            if pos >= len(buffer):
                return None
            self._chunk_state = "size"  # next chunk size starts here

    def _request_complete(self) -> None:
        """A request is fully received: now it is work, or it never was."""
        if self._is_work:
            self._on_work()
        self._is_work = False


async def astatus() -> dict[str, Any]:
    """Control-API status surface, mirroring the TTS/STT status shapes.

    Fully async: the queue probe must never block the event loop (the wake
    proxy and the idle watcher share it)."""
    up = False
    queue: dict[str, Any] | None = None
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{comfy_url()}/queue")
        up = resp.status_code == 200
        if up and isinstance(resp.json(), dict):
            queue = resp.json()
    except Exception:  # noqa: BLE001 — down is a valid status
        up = False
    running = len((queue or {}).get("queue_running", []))
    pending = len((queue or {}).get("queue_pending", []))
    return {
        "enabled": comfy_enabled(),
        "url": comfy_url(),
        "up": up,
        "queue_running": running,
        "queue_pending": pending,
        "idle_seconds": _idle_seconds(),
        "idle_since_epoch": (
            round(time.time() - (time.monotonic() - _last_activity_monotonic), 1)
            if _last_activity_monotonic is not None
            else None
        ),
        "proxy_port": _env_int("CARETAKER_COMFY_PROXY_PORT", 0),
        "proxy_bind": _env("CARETAKER_COMFY_PROXY_BIND", "127.0.0.1"),
        # Booleans only — the raw command lines may embed hosts, task names,
        # tokens or internal paths and must not leak through the status API.
        "start_configured": bool(_env("CARETAKER_COMFY_START_COMMAND", "").strip()),
        "stop_configured": bool(_env("CARETAKER_COMFY_STOP_COMMAND", "").strip()),
        "vram_gate_enabled": _vram_min_free_mb() > 0,
        "vram_policy": _vram_policy(),
        "evict_count": _evict_count,
        "last_evict_epoch": (
            round(time.time() - (time.monotonic() - _last_evict_monotonic), 1)
            if _last_evict_monotonic is not None
            else None
        ),
        "evict_hook_set": bool(_armed_evict_candidates()),
        # Engine names only: this surface never carries a command line, task
        # name, host or internal path (see start_configured/stop_configured).
        "evict_hooks": [engine for engine, _hook in _armed_evict_candidates()],
        "evict_in_flight": _evict_task is not None and not _evict_task.done(),
        # Which candidate's release is still running (e.g. after the wait budget
        # was exceeded and the client already got its 503) — a name, never a
        # command line or path.
        "evict_in_flight_engine": (
            _evict_running_engine
            if _evict_task is not None and not _evict_task.done()
            else None
        ),
        "max_concurrent": _max_concurrent(),
        "slot_active": _slot_active,
        "slot_waiting": _slot_waiting,
        "last_free_mb": _last_free_mb,
    }


def _defer_for_open_holds() -> bool:
    """Should an open hold defer the idle release? Logs either way.

    A hold is normally a request genuinely on its way to Comfy, and the release
    must wait for it. But a hold can also be a stuck socket or a client that
    stalled, and a silent indefinite deferral is indistinguishable from a healthy
    proxy — the operator spent twenty minutes on exactly that silence
    (caretaker#60). So every deferral is logged once per tick, and holds older
    than ``CARETAKER_COMFY_REQUEST_MAX_SECONDS`` stop deferring and are named."""
    bound = _request_max_seconds()
    now = time.monotonic()
    stale = [hold for hold in list(_open_holds) if bound > 0 and now - hold.opened_at > bound]
    fresh = len(_open_holds) - len(stale)
    if stale:
        logger.warning(
            "⚠️ Comfy stop: %d connection hold(s) older than %ds — stuck socket or "
            "stalled client, not deferring on them",
            len(stale),
            bound,
        )
    if fresh:
        logger.info("Comfy stop deferred: %d connection(s) mid-request", fresh)
        return True
    return False


def _stop_retry_max_s() -> float:
    """Ceiling for the stop-retry backoff (default 600 s, env-overridable).

    Clamped to at least one watcher tick: a smaller ceiling would ask for a retry
    the loop cannot schedule sooner than its own period. Malformed values fall
    back to the default through ``_env_int``."""
    return float(
        max(
            _env_int("CARETAKER_COMFY_STOP_RETRY_MAX_SECONDS", 600),
            int(_IDLE_WATCHER_PERIOD_S),
        )
    )


def _stop_retry_delay() -> float:
    """How long to wait before the next stop attempt, given the failures so far.

    The exponent is bounded *before* the value is computed, not only afterwards:
    ``2 ** 1024`` is an integer no float can hold, so computing it and capping the
    product raises ``OverflowError`` on the 1,025th consecutive failure (about
    seven days at the default ceiling). That error escaped the tick and left the
    retry deadline expired, which put the watcher back on a stop attempt — and its
    warnings — every 30 s (caretaker#28 review finding). Doubling stops at the
    ceiling instead, so any failure count yields a bounded delay."""
    if _stop_failures <= 0:
        return 0.0
    ceiling = _stop_retry_max_s()
    delay = _IDLE_WATCHER_PERIOD_S
    doublings = 0
    while delay < ceiling and doublings < _stop_failures - 1:
        delay *= 2
        doublings += 1
    return min(delay, ceiling)


def _record_stop_failure() -> None:
    """Count a failed stop attempt and throttle the next one (caretaker#28).

    ``_shell()`` already logged the failure itself; this line adds what it cannot
    know — that the retry is backing off instead of re-running a broken command
    on every tick — and the running count, so "still broken after N attempts" is
    visible at a glance rather than inferred from a wall of identical lines."""
    global _stop_failures, _stop_retry_not_before
    _stop_failures += 1
    delay = _stop_retry_delay()
    _stop_retry_not_before = time.monotonic() + delay
    logger.warning(
        "⚠️ Comfy stop failed %d time(s) in a row — next attempt in %.0f s",
        _stop_failures,
        delay,
    )


async def _idle_watcher_tick() -> str:
    """One watcher pass: returns "stopped" | "stop_failed" | "busy" |
    "deferred" | "backoff" | "disabled" | "idle" | "down" | "off".

    Kept as its own awaitable so pins can drive a single tick without the
    30 s loop.

    The tick starts by reconciling the proxy's slot accounting: a permit that no
    live connection can release is a contradiction (`slot_active` above the
    sessions that hold it), and this periodic pass is where it is named and
    folded instead of standing until a restart (caretaker#62)."""
    global _last_activity_monotonic, _stop_failures, _stop_retry_not_before
    _reconcile_slot_accounting()
    idle_seconds = _idle_seconds()
    if not comfy_enabled() or idle_seconds <= 0:
        return "off"
    snapshot = await _queue_snapshot()
    if snapshot is None:
        # Comfy down — nothing to release; keep the clock parked.
        _last_activity_monotonic = None
        return "down"
    if snapshot.get("queue_running") or snapshot.get("queue_pending"):
        # Queued or executing work is the authority: it resets the timer, and a
        # running job is never stopped. Traffic does not do this any more.
        _last_activity_monotonic = time.monotonic()
        return "busy"
    if _idle_holds > 0 and _defer_for_open_holds():
        # A request the proxy has taken is not fully received yet: still inside
        # the wake pipeline, not yet classified, or still uploading its body.
        # Defer by one tick so the release cannot cut it off — but do NOT reset
        # the clock: an accepted request is not work until it is complete.
        return "deferred"
    if _last_activity_monotonic is None:
        _last_activity_monotonic = time.monotonic()
        return "idle"
    idle_for = time.monotonic() - _last_activity_monotonic
    if idle_for > idle_seconds:
        if not stop_configured():
            # Decided once at arm time and reported there (init_async): without a
            # stop command the release path is disabled for this process, so the
            # tick never attempts a stop it cannot run and never warns about it.
            return "disabled"
        if time.monotonic() < _stop_retry_not_before:
            # A configured stop is failing; the backoff sets when it may run again.
            return "backoff"
        if await stop_comfy():
            # One decision line per stop: the operator's answer to "why did
            # Comfy go down?" — and the idle budget that was configured.
            _stop_failures = 0
            _stop_retry_not_before = 0.0
            logger.info("Comfy stopped after %.0f s idle", idle_for)
            return "stopped"
        _record_stop_failure()
        return "stop_failed"
    return "idle"


async def _idle_watcher_loop() -> None:
    """Stop Comfy when the queue stays empty past the idle budget."""
    while True:
        try:
            await _idle_watcher_tick()
        except Exception as exc:  # noqa: BLE001 — the watcher must never die
            logger.warning("Comfy idle watcher error: %r", exc)
        await asyncio.sleep(_IDLE_WATCHER_PERIOD_S)


# ------------------------------------------------------------------ wake proxy


class _IdleHold:
    """One connection's hold on the idle release (see ``_idle_holds``).

    The idle watcher defers a stop while any hold is open. A hold is *not*
    activity: it never touches the idle clock. It only says "a request has been
    taken and is not fully received yet", so the release cannot cut it off.

    It is opened at accept (covering the wake pipeline and a request that has
    not been read yet) and reopened per request while that request's body is
    still arriving — a large upload must not be interrupted by an idle stop.
    It closes as soon as the request is complete, so a keep-alive client that
    just polls never holds the release: that was the bug this whole mechanism
    exists to fix. Open and close are idempotent; the pump, its own finally and
    the handler all get to close it."""

    __slots__ = ("_open", "opened_at")

    def __init__(self) -> None:
        self._open = False
        self.opened_at = 0.0
        self.open()

    def open(self) -> None:
        global _idle_holds
        if self._open:
            return
        self._open = True
        self.opened_at = time.monotonic()
        _idle_holds += 1
        _open_holds.add(self)

    def close(self) -> None:
        global _idle_holds
        if not self._open:
            return
        self._open = False
        _idle_holds -= 1
        _open_holds.discard(self)


async def _close_writer(writer: Any, *, grace: float = 1.0) -> None:
    """Close a socket and make sure it is really closed.

    ``close()`` alone schedules the FIN; not waiting leaves a socket that is
    still open on our side. A CLOSE-WAIT is a socket we never closed, which is
    exactly what the operator measured on 8033/8188 (caretaker#60).

    Waiting is not enough either: a *graceful* close completes only once the peer
    has accepted the data still buffered for it, so a peer that stopped reading
    keeps the socket (and the CLOSE-WAIT row, and the descriptor) alive for good
    — the operator's second measured symptom. ``grace`` is how long that final
    flush may take before the transport is aborted, and it is not the same on
    both ends of a session: a departed client's socket gets a second, while the
    request side of Comfy gets the connection-silence budget, because a request
    still queued there has to land before the socket goes — aborting it would
    truncate an upload the client had already finished sending (caretaker#62
    review)."""
    if writer is None:
        return
    try:
        writer.close()
        wait_closed = getattr(writer, "wait_closed", None)
        if wait_closed is not None:
            if grace > 0:
                await asyncio.wait_for(wait_closed(), timeout=grace)
            else:
                await wait_closed()
            return
    except TimeoutError:
        logger.debug(
            "Comfy proxy: peer accepted no close within %.0fs — aborting the socket", grace
        )
    except Exception:  # A socket that is already gone is not a problem.
        logger.debug("Comfy proxy: closing a socket failed", exc_info=True)
    abort = getattr(getattr(writer, "transport", None), "abort", None)
    if abort is not None:
        with contextlib.suppress(Exception):
            abort()


class _ProxySession:
    """Everything one accepted connection owns, folded exactly once.

    Besides its bytes a proxied connection holds three things: an idle hold (a
    deferral, never activity), a connection slot, and two sockets. Every way a
    connection can end — a completed request/response, a client FIN mid-request,
    a client that vanishes while queued for a slot, an upstream that closed, a
    cancelled task — funnels through ``release_request_side()`` and ``close()``,
    both idempotent. Nothing else may release the slot or close a socket, so no
    path can leak one of the three: caretaker#60 was a missing exit, and it left
    a CLOSE-WAIT socket plus an open hold behind every client that disconnected
    while the handler was still waiting for a slot."""

    def __init__(
        self,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        self.client_reader = client_reader
        self.client_writer = client_writer
        self.upstream_reader: asyncio.StreamReader | None = None
        self.upstream_writer: asyncio.StreamWriter | None = None
        self.sniff = _WorkSniffer(mark_used)
        self.hold = _IdleHold()
        # First request head prefetched before the wake/gate decision
        # (caretaker#104); the pump replays it into the upstream direction
        # exactly once, ahead of every later read.
        self.prefetched: bytes = b""
        # Probe connections are single-request unless they are a websocket
        # upgrade: only the prefetched probe head may be forwarded, never a
        # second request on the same socket (which would bypass wake/slot/gate).
        self.probe_single_request = False
        self._sem: asyncio.Semaphore | None = None
        self._released = False
        self._closed = False
        _live_sessions.add(self)

    def client_gone(self, *, drained: bool = False) -> bool:
        """True when the peer closed its side and left us nothing to serve.

        ``_eof`` is set as soon as the peer's FIN arrives, even with request
        bytes still buffered — where ``at_eof()`` stays False — so it is the
        only signal that sees a client which sent a request and gave up waiting.
        Private asyncio state, with the same documented degradation as the
        semaphore drift check: without it the probe falls back to ``at_eof()``
        and, if that is missing too, to "still there".

        ``drained=True`` answers the stricter question a *pump* has to ask: the
        peer is finished *and* everything it sent has already been read. A FIN
        that lands while request bytes are still buffered is a client that has
        finished sending, not a request that may be dropped — those bytes are a
        request Comfy has not seen yet, and treating the FIN as "nothing to
        deliver" truncates a valid upload (caretaker#62 review). Before any byte
        has been forwarded the raw answer still means "gave up", which is why
        the wake and queue paths keep it.

        Deliberate limitation: a FIN that arrives *before* the request has been
        forwarded is indistinguishable from a client that gave up (``curl`` at
        its timeout, an abandoned ``nc``), and this treats it as gone. A client
        that closes after its request was forwarded is unaffected: the pump
        drains the answer for ``CARETAKER_COMFY_CLOSE_GRACE`` and then folds."""
        transport = getattr(self.client_writer, "transport", None)
        if transport is not None and getattr(transport, "is_closing", lambda: False)():
            return True
        at_eof = getattr(self.client_reader, "at_eof", None)
        if drained and at_eof is not None:
            return bool(at_eof())
        eof = getattr(self.client_reader, "_eof", None)
        if eof is not None:
            return bool(eof)
        return bool(at_eof()) if at_eof is not None else False

    def is_released(self) -> bool:
        """Has this session's request side been folded already?

        ``_released`` is set by the first ``release_request_side()`` — including
        the one ``close()`` performs before it tears the sockets down — and every
        later release returns at once. A permit handed to such a session could
        therefore never be given back, which is why an acquisition checks this
        before it counts itself (caretaker#62 review round 3)."""
        return self._released

    def request_is_over(self) -> bool:
        """True only when this session's request can no longer change.

        The idle boundary may reclaim a session only on this answer: the peer is
        finished *and drained* (no request byte is left unread) and the framer is
        not inside a request. A half-close with bytes still buffered is an upload
        in flight, and folding it there closes the very hold that keeps the idle
        stop off that upload — the watcher would then stop Comfy underneath it
        (caretaker#62 review round 2)."""
        return self.client_gone(drained=True) and not self.sniff.in_message

    def attach_slot(self, sem: asyncio.Semaphore) -> None:
        self._sem = sem

    def holds_slot(self) -> bool:
        """Does this session still own a concurrency permit?"""
        return self._sem is not None

    def attach_upstream(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        self.upstream_reader = reader
        self.upstream_writer = writer

    def release_request_side(self) -> None:
        """No more requests can arrive: fold the hold and the slot now.

        The response direction may still be draining, but it needs neither, and
        holding them until Comfy speaks again is what made the deferral stick."""
        self.hold.close()
        if self._released:
            return
        self._released = True
        sem, self._sem = self._sem, None
        if sem is not None:
            _release_slot(sem)

    def abort_transports(self) -> None:
        """Drop both sockets now, without waiting for a flush or a FIN handshake."""
        for writer in (self.client_writer, self.upstream_writer):
            abort = getattr(getattr(writer, "transport", None), "abort", None)
            if abort is not None:
                with contextlib.suppress(Exception):
                    abort()

    async def close(self) -> None:
        """Release what the connection held and close both sockets (idempotent).

        A cancelled close (a shutdown deadline, a dying task) cannot wait for a
        graceful close any more, so both transports are aborted before the
        session leaves the registry: an entry that is gone from that registry
        must not still own a socket, or the slot accounting is reasoning about a
        connection that is half there (caretaker#62 review)."""
        self.release_request_side()
        if self._closed:
            return
        self._closed = True
        try:
            # The client's socket goes first and on a short leash — it is either
            # gone or not reading. The request side gets the silence budget: bytes
            # it has not accepted yet are part of a request the client finished
            # sending, and dropping them truncates it (caretaker#62 review).
            await _close_writer(self.client_writer)
            await _close_writer(self.upstream_writer, grace=_conn_idle_seconds())
        except BaseException:
            self.abort_transports()
            raise
        finally:
            # Only a folded session leaves the registry: while it is here the
            # slot-accounting check can see what the counter should be.
            _live_sessions.discard(self)


def _half_close(writer: Any) -> bool:
    """Send FIN without closing the read side; False when that is impossible.

    ``StreamWriter.close()`` tears the whole socket down, so propagating a peer's
    end of stream with it would kill the answer that is still coming the other
    way — the reason a half-closing client used to lose its response. Only
    sockets support this (not, say, an SSL transport), so it degrades to "cannot"
    and the caller closes instead."""
    write_eof = getattr(writer, "write_eof", None)
    if write_eof is None:
        return False
    try:
        write_eof()
    except Exception:  # noqa: BLE001 — a transport without half-close support
        # is not an error: the caller closes the socket instead.
        return False
    return True


async def _pipe(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    sniff: _WorkSniffer | None = None,
    hold: _IdleHold | None = None,
    initial: bytes = b"",
    forward_initial_only: bool = False,
) -> None:
    """Pump bytes one direction; give up after connection silence.

    A peer that vanishes without a FIN (dropped websocket, hung tab) would
    otherwise pin its connection slot up forever — so a connection silent for
    ``CARETAKER_COMFY_CONN_IDLE_TIMEOUT`` seconds (default 300; 0 = never) is
    closed from our side. Comfy's own ws client reconnects transparently.

    The same budget bounds the *write* side. ``drain()`` waits for the peer to
    accept what was written, and it had no ceiling: a peer that stopped reading
    froze this direction inside ``drain()``, where it could no longer read — so
    this pipe never noticed that its own reader had gone, and the session (with
    its slot) outlived every socket. A peer that accepts no byte for the silence
    budget is held to the same verdict as a peer that sends none (caretaker#62).

    ``sniff`` (client → upstream only) sees each chunk *before* it is
    forwarded, so work is recorded and the hold is updated before Comfy can act
    on the bytes. Every chunk is still passed through unchanged — nothing is
    buffered, so the proxy adds no latency.

    ``hold`` follows the *message*, not the connection: it stays open while a
    request is only partially received — nothing classified yet, a head still
    being assembled across chunks, or a body still arriving — and closes between
    requests. A poll closes it as soon as it is complete, a slow upload keeps it
    open until the last body byte. A body that never
    completes — a stalled client, or a ``Content-Length`` that lies — keeps it
    open until the silence budget closes the connection, which is bounded by
    design: the alternative is either cutting live uploads or letting an idle
    socket pin the release forever.

    ``initial`` is the request head the proxy prefetched before its wake/gate
    decision: it is forwarded first — through the same sniffer/hold path and
    exactly once — before the reader loop continues with the live socket.
    ``forward_initial_only`` marks a single-request probe connection: after
    ``initial`` nothing more is ever forwarded, and any further client bytes end
    the request side so a submission cannot reuse a probe-primed socket without
    the wake/slot/gate path (the connection closes instead)."""
    conn_idle = _conn_idle_seconds()
    eof = False

    async def _forward(chunk: bytes) -> None:
        if sniff is not None:
            sniff.feed(chunk)
            if hold is not None:
                # Follow the message, not the connection: the hold stays
                # open until the request is complete (a fragmented head and
                # a streaming body both count) and closes between requests,
                # so a keep-alive poller can never pin the release.
                if sniff.in_message:
                    hold.open()
                else:
                    hold.close()
        writer.write(chunk)
        if conn_idle > 0:
            await asyncio.wait_for(writer.drain(), timeout=conn_idle)
        else:
            await writer.drain()

    try:
        if initial:
            # The request head the proxy read before deciding wake/gate/slot is
            # replayed first — through the same sniffer/hold path and exactly
            # once, so classification and byte order match an unpaused stream
            # (caretaker#104).
            await _forward(initial)
        if forward_initial_only:
            # Single-request probe connection: a second request on the same
            # socket must never be forwarded (it would bypass the wake/slot/
            # gate path a fresh connection takes). Keep the pipe alive only to
            # notice the client's EOF; any extra bytes end the request side so
            # the session closes instead of serving them.
            while True:
                if conn_idle > 0:
                    chunk = await asyncio.wait_for(reader.read(65536), timeout=conn_idle)
                else:
                    chunk = await reader.read(65536)
                if not chunk:
                    eof = True
                    break
                break
            return
        while True:
            if conn_idle > 0:
                chunk = await asyncio.wait_for(reader.read(65536), timeout=conn_idle)
            else:
                chunk = await reader.read(65536)
            if not chunk:
                eof = True
                break
            await _forward(chunk)
    except TimeoutError:
        logger.info(
            "Comfy proxy: connection made no progress for %ss — releasing", conn_idle
        )
    except Exception:  # A broken pipe on either side is normal.
        logger.debug("Comfy proxy pipe closed after an error", exc_info=True)
    finally:
        if hold is not None:
            hold.close()  # never leave the release deferred behind a dead pipe
        # A clean end of stream is a HALF-close: the other direction may still
        # have an answer to deliver. Only an error or a silence timeout tears the
        # socket down here; the session closes both ends when the conversation is
        # over (and the idle release is already folded above, so nothing lingers
        # on the relay's account).
        if not (eof and _half_close(writer)):
            try:
                writer.close()
            except Exception:
                logger.debug("Comfy proxy writer close failed", exc_info=True)


def upstream_target() -> tuple[str, int]:
    """The TCP forward target for the wake proxy, as (host, port).

    ``CARETAKER_COMFY_INTERNAL_URL`` (the documented "real Comfy URL behind
    the proxy") wins when set; otherwise the probe URL is the upstream (the
    default single-URL setup, where probe and upstream coincide). A port-less
    URL falls back to the module default 8189 — never Comfy's stock 8188,
    because this deployment moves Comfy off the public port."""
    raw = _env("CARETAKER_COMFY_INTERNAL_URL", "").strip() or comfy_url()
    parsed = urlparse(raw if "://" in raw else f"http://{raw}")
    return (parsed.hostname or "127.0.0.1", parsed.port or 8189)


def _max_concurrent() -> int:
    return max(1, _env_int("CARETAKER_COMFY_MAX_CONCURRENT", 1))


def _slot_wait_timeout() -> int:
    return _env_int("CARETAKER_COMFY_SLOT_WAIT_TIMEOUT", 300)


def _conn_idle_seconds() -> int:
    """The connection-silence budget (``CARETAKER_COMFY_CONN_IDLE_TIMEOUT``).

    One number for every "this peer stopped making progress" decision: a silent
    reader, a write that is not accepted, and the final flush of a request the
    client already finished sending (0 = no limit)."""
    return _env_int("CARETAKER_COMFY_CONN_IDLE_TIMEOUT", 300)


def _head_timeout_seconds() -> float:
    """How long the proxy waits for the first request head before deciding.

    ``CARETAKER_COMFY_HEAD_TIMEOUT`` (default 5 s; floats accepted so sub-second
    bounds are testable). A client that sends no request within the bound is
    closed quietly without waking ComfyUI (caretaker#104). Unparsable values
    fall back to the default with a warning; non-finite values (``inf``/``nan``)
    and absurdly large values above ``_MAX_HEAD_TIMEOUT_S`` do the same so the
    bound can never silently disappear. Non-positive values collapse to the
    minimal deadline rather than making every legitimate request race the
    clock."""
    raw = _env("CARETAKER_COMFY_HEAD_TIMEOUT", str(int(_DEFAULT_HEAD_TIMEOUT_S))).strip()
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "⚠️ CARETAKER_COMFY_HEAD_TIMEOUT=%r is not a number — using %s",
            raw,
            _DEFAULT_HEAD_TIMEOUT_S,
        )
        return _DEFAULT_HEAD_TIMEOUT_S
    if not math.isfinite(value) or value > _MAX_HEAD_TIMEOUT_S:
        logger.warning(
            "⚠️ CARETAKER_COMFY_HEAD_TIMEOUT=%r is not a finite bound <= %ss — using %s",
            raw,
            int(_MAX_HEAD_TIMEOUT_S),
            _DEFAULT_HEAD_TIMEOUT_S,
        )
        return _DEFAULT_HEAD_TIMEOUT_S
    if value < _MIN_HEAD_TIMEOUT_S:
        return _MIN_HEAD_TIMEOUT_S
    return value


def _close_grace() -> int:
    """Seconds a complete request's answer may still land after the client's
    side ended (default 2; 0 = close at once).

    A client that half-closes after forwarding its request is entitled to the
    response (RFC 9112 §9.6: a server may still answer), and the answer can only
    arrive while the socket exists. Two seconds covers a normal answer on a LAN
    or a home link; a client that disconnects mid-request is not affected by this
    at all — that socket is closed at once, because no answer is coming."""
    return max(0, _env_int("CARETAKER_COMFY_CLOSE_GRACE", 2))


def _proxy_shutdown_timeout() -> float:
    """Seconds the wake proxy may spend folding its sessions at shutdown.

    ``Server.wait_closed()`` returns only once every accepted connection's
    handler has finished, so a connection that will not die used to pin the
    whole lifespan shutdown: the production unit sat in silence for its entire
    ``TimeoutStopSec`` (90 s) and was SIGKILLed, three stops in a row
    (caretaker#62). Closing the sessions first is what ends those handlers; this
    is the ceiling for the rest, so shutdown always completes."""
    return max(0.0, float(_env_int("CARETAKER_COMFY_SHUTDOWN_TIMEOUT", 5)))


def _request_max_seconds() -> int:
    """How long one request may stay partially received before the idle release
    stops deferring to it (default 600; 0 = never give up).

    A legitimate upload is bounded by bandwidth, not by the idle budget: Comfy's
    own UI sends a few hundred KB and a large prompt graph is well under 10 MB,
    so even on a 100 KB/s link a real request is minutes at worst. Ten minutes is
    far beyond that — anything older is a stuck socket or a stalled client, and
    the tick says so instead of deferring forever."""
    return max(0, _env_int("CARETAKER_COMFY_REQUEST_MAX_SECONDS", 600))


def _vram_min_free_mb() -> int:
    return _env_int("CARETAKER_COMFY_VRAM_MIN_FREE_MB", 0)


def _vram_policy() -> str:
    return _env("CARETAKER_COMFY_VRAM_POLICY", "wait").strip().lower()


def _vram_wait_seconds() -> int:
    return _env_int("CARETAKER_COMFY_VRAM_WAIT_SECONDS", 120)


def _evict_min_tenure_s() -> int:
    """Minimum seconds between two evictions *of the same engine* (anti-flap: a
    queued comfy burst must not unload/reload an engine every request)."""
    return max(0, _env_int("CARETAKER_COMFY_EVICT_MIN_TENURE_S", 180))


def set_llama_evict_hook(fn: Callable[[], Awaitable[object]] | None) -> None:
    """Install the llama-evict hook (server.py wires ``manager.unload`` at
    lifespan startup). Passing None disarms that candidate."""
    global _llama_evict_hook
    _llama_evict_hook = fn


def set_strata_evict_hook(fn: Callable[[], Awaitable[object]] | None) -> None:
    """Install the Strata-evict hook (server.py wires the Strata surface's own
    ``release_strata`` at lifespan startup). Passing None disarms that
    candidate; the gate then behaves as if Strata were never armed."""
    global _strata_evict_hook
    _strata_evict_hook = fn


def _armed_evict_candidates() -> list[tuple[str, Callable[[], Awaitable[object]]]]:
    """The armed release candidates, in the fixed ``_EVICT_ORDER``."""
    hooks = {"llama": _llama_evict_hook, "strata": _strata_evict_hook}
    return [(engine, hooks[engine]) for engine in _EVICT_ORDER if hooks[engine] is not None]


def _next_evict_candidate(
    released: set[str],
) -> tuple[str, Callable[[], Awaitable[object]]] | None:
    """First armed candidate not already released in this pass and outside its
    own anti-flap tenure, or None when every candidate is spent.

    ``released`` is the per-pass record: an engine released once in this gate
    pass is never released again by it, even when the probe still reports a
    shortfall (a second, immediately repeated unload would free nothing and
    would hide the shortfall behind a loop)."""
    now = time.monotonic()
    for engine, hook in _armed_evict_candidates():
        if engine in released:
            continue
        last = _last_evict_by_engine.get(engine)
        if last is not None and (now - last) < _evict_min_tenure_s():
            continue
        return engine, hook
    return None


def _get_slot_semaphore() -> asyncio.Semaphore:
    """Loop-created, shared across proxied connections; rebuilt only while NO
    slots are held or waited on (env is read per call, tests monkeypatch it),
    so a permit is never credited to a semaphore a live connection did not
    consume and queued waiters are never stranded on a stale instance."""
    global _slot_semaphore, _slot_semaphore_size
    want = _max_concurrent()
    if _slot_semaphore is None or (
        _slot_semaphore_size != want and _slot_active == 0 and _slot_waiting == 0
    ):
        _slot_semaphore = asyncio.Semaphore(want)
        _slot_semaphore_size = want
    return _slot_semaphore


async def _probe_free_vram_mb() -> int | None:
    """Minimum free VRAM across GPUs (nvidia-smi), or None on any failure.

    Fail-open: a broken probe must never brick the proxy — the gate logs and
    lets the connection through."""
    global _last_free_mb
    try:
        proc = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=10.0)
        except BaseException:
            # A cancelled communicate() leaves the child running — kill and
            # reap it, or a wedged nvidia-smi leaks a zombie on every probe.
            with contextlib.suppress(Exception):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
            raise
    except Exception:
        logger.warning("⚠️ Comfy VRAM probe failed — gate fails open", exc_info=True)
        return None
    try:
        values = [int(line.strip()) for line in out.decode().splitlines() if line.strip()]
    except ValueError:
        logger.warning("⚠️ Comfy VRAM probe returned unparsable output — gate fails open")
        return None
    if not values:
        return None
    _last_free_mb = min(values)
    return _last_free_mb


async def _synthetic_503(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    body: dict[str, Any],
    *,
    deadline: float | None = None,
) -> None:
    """Answer a not-yet-piped connection with a minimal HTTP 503 + JSON body."""
    await _synthetic_response(reader, writer, body, deadline=deadline)


async def _synthetic_response(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    body: dict[str, Any],
    *,
    status_code: int = 503,
    reason: str = "Service Unavailable",
    headers: dict[str, str] | None = None,
    deadline: float | None = None,
) -> None:
    """Answer a not-yet-piped connection with a minimal HTTP response + JSON body.

    The proxy speaks raw bytes; this is only ever sent BEFORE forwarding
    starts, so no HTTP parsing is involved. Inbound bytes are drained first
    (bounded): closing a socket with unread client data makes the TCP stack
    emit RST, which can discard the response before the client ever reads it.
    ``deadline`` caps that drain so an active-wake refusal still lands within
    the shared wake budget, plus at most ``_WAKE_503_DRAIN_GRACE_S`` after the
    deadline/now so unread request-body bytes cannot RST the refusal away."""
    payload = json.dumps(body).encode()
    extra = "".join(f"{name}: {value}\r\n" for name, value in (headers or {}).items())
    head = (
        f"HTTP/1.1 {status_code} {reason}\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"{extra}"
        "Connection: close\r\n\r\n"
    ).encode()
    try:
        now = time.monotonic()
        drain_deadline = now + _SYNTHETIC_DRAIN_MAX_S
        if deadline is not None:
            drain_deadline = min(
                drain_deadline,
                max(deadline, now) + _WAKE_503_DRAIN_GRACE_S,
            )
        while True:
            remaining = drain_deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                if not await asyncio.wait_for(
                    reader.read(65536), timeout=min(0.25, remaining)
                ):
                    break  # EOF — the client is already gone
            except TimeoutError:
                break  # nothing more inbound within the read budget
        writer.write(head + payload)
        await writer.drain()
    except Exception:
        logger.debug("Comfy proxy: synthetic response write failed", exc_info=True)
    finally:
        with contextlib.suppress(Exception):
            writer.close()
            await writer.wait_closed()


async def _synthetic_app_lease_refusal(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    exc: apps_mod.AppLeaseBusyError,
    *,
    deadline: float | None = None,
) -> None:
    """Flat 409 ``gpu_busy_app_active`` on the raw wake-proxy connection."""
    await _synthetic_response(
        reader,
        writer,
        apps_mod.app_lease_refusal_body(exc),
        status_code=409,
        reason="Conflict",
        headers={"Retry-After": str(exc.retry_after_seconds)},
        deadline=deadline,
    )


def _comfy_not_running_body() -> dict[str, Any]:
    """Synthetic 503 body for a passive probe while ComfyUI is down."""
    return {
        "error": "comfy_not_running",
        "message": "ComfyUI is not running; a passive read-only poll does not wake it",
    }


def _request_head_too_large_body() -> dict[str, Any]:
    """Synthetic 503 body for an oversized passive-probe request head."""
    return {
        "error": "request_head_too_large",
        "message": (
            f"passive probe request head exceeded {_REQUEST_HEAD_MAX} bytes; "
            "ComfyUI was not woken"
        ),
    }


def wake_timeout_body() -> dict[str, Any]:
    """Flat 503 body for a wake that exhausted its total budget (caretaker#58)."""
    return {
        "error": "comfy_wake_timeout",
        "message": "Comfy did not become ready within the wake timeout",
    }


async def _evict_and_record(
    engine: str, hook: Callable[[], Awaitable[object]]
) -> bool:
    """Await one candidate's release hook and record only a *real* release.

    Runs as its own task (``_evict_task``) so the gate can bound its **wait**
    without cancelling the release. Bookkeeping happens here, before the task
    completes, so ``status()``'s ``evict_count`` / ``last_evict_epoch`` — and
    the anti-flap tenure derived from them — never claim an eviction that did
    not finish: a failed hook records nothing (the gate then behaves as
    ``wait``), and a timeout leaves the counters untouched until the release
    really lands. ``engine`` is recorded per engine as well, so releasing one
    engine never spends the other's anti-flap tenure.

    The hook contract is explicit (caretaker#119): returning ``True`` or a
    mapping with ``released: True`` means a loaded engine was actually released
    and is counted; ``False``, a mapping with ``released: False``, or ``None`` is
    a completed no-op. A no-op still completes normally (so the gate keeps its
    candidate order and can move on to the next engine) but records neither the
    counter nor the tenure.
    """
    global _last_evict_monotonic, _evict_count
    try:
        result = await hook()
    except asyncio.CancelledError:
        logger.warning("⚠️ Comfy %s evict hook was cancelled — no eviction recorded", engine)
        raise
    except Exception:
        logger.warning(
            "⚠️ Comfy %s evict hook failed — no eviction recorded", engine, exc_info=True
        )
        return False
    if not _release_was_real(result):
        logger.info("Comfy %s release completed with nothing loaded — not counted", engine)
        return True
    _last_evict_by_engine[engine] = time.monotonic()
    _last_evict_monotonic = _last_evict_by_engine[engine]
    _evict_count += 1
    return True


def _release_was_real(result: object) -> bool:
    """Whether a hook result explicitly reports a loaded engine release."""
    if isinstance(result, Mapping):
        return result.get("released") is True
    return result is True


def _harvest_evict() -> bool:
    """Drop the finished hook task; return True while one is still running."""
    global _evict_task, _evict_running_engine
    task = _evict_task
    if task is None:
        return False
    if not task.done():
        return True
    _evict_task = None  # outcome was already recorded by _evict_and_record
    _evict_running_engine = None
    return False


async def _await_evict(
    deadline: float, engine: str, hook: Callable[[], Awaitable[object]]
) -> str:
    """Start (or join) one candidate's release hook and wait at most until
    ``deadline``.

    Returns ``"done"`` | ``"failed"`` | ``"cancelled"`` | ``"timeout"``. On
    ``"timeout"`` the hook is **detached, never cancelled**: the hooks are wired
    to ``Caretaker.unload`` / ``StrataSurface.release_strata``, which await
    ``ServerProcess.stop()`` (``sudo systemctl stop`` / SIGTERM+wait / a
    process-group drain). Cancelling that mid-flight would leave the child
    unreaped while the unload hook skips its own bookkeeping — the backend goes
    down but ``is_unloaded``/``current_model`` still claim a loaded model and the
    VRAM slot stays booked, so the next ``/ensure`` can think the GPU is full (or
    race the orphaned stop and have its fresh server killed). The hook is
    therefore not cancellation-safe by construction; the least harmful behaviour
    is to bound only *our wait*, answer the client, and let the owner finish its
    own bounded stop (systemd ``TimeoutStopSec``, ``DirectServerProcess`` 5 s TERM
    + 5 s KILL, the Strata adapter's stop budget).
    """
    global _evict_task, _evict_running_engine
    task = _evict_task
    if task is None or task.done():
        task = asyncio.ensure_future(_evict_and_record(engine, hook))
        _evict_task = task
        _evict_running_engine = engine
    remaining = deadline - time.monotonic()
    if remaining > 0:
        done, _pending = await asyncio.wait({task}, timeout=remaining)
        if not done:
            return "timeout"  # hook keeps running; the caller answers now
    elif not task.done():
        return "timeout"
    _evict_task = None
    _evict_running_engine = None
    if task.cancelled():
        return "cancelled"
    return "done" if task.result() else "failed"


async def _vram_gate(*, comfy_running: bool | None = None) -> dict[str, Any] | None:
    """VRAM gate: return None to proceed, or a 503 body dict to reject.

    ``wait`` policy nudges Comfy's /free (release cached models) and re-probes
    within the wait budget; ``fail`` rejects on the first below-threshold
    probe; ``evict`` additionally releases the engine holding the memory
    through its own hook, in the fixed candidate order (llama, then Strata) and
    once per engine per pass — the released engine re-loads on its next request
    through /ensure or /strata/ensure. Probe failure always passes (fail-open).
    Serialized by ``_vram_gate_lock``: concurrent connections must not each
    spawn their own probe/nudge loop — the /free herd can unload models mid-job
    — and the whole pass (including an eviction) is bounded by the wait budget,
    so a stalled release can never pin that lock (PR #16 review).

    ``comfy_running=False`` is the pre-start wake pass: the caller observed
    Comfy down, so there is no Comfy cache to nudge and no queued job to protect
    — the pass goes straight to the cross-workload candidates. That observation
    is re-checked *inside* the loop: a concurrent wake can start Comfy (and fill
    its cache) while this pass waits for the gate lock, and the pass then turns
    into a normal post-start pass instead of acting on stale knowledge. The
    default (``None``) keeps the post-start behaviour: probe the queue, never
    touch a busy Comfy, nudge /free before escalating.
    """
    global _vram_policy_warned
    min_free = _vram_min_free_mb()
    if min_free <= 0:
        return None
    async with _vram_gate_lock:
        policy = _vram_policy()
        if policy not in ("wait", "fail", "evict"):
            if not _vram_policy_warned:
                logger.warning("⚠️ Unknown CARETAKER_COMFY_VRAM_POLICY %r — treating as wait", policy)
                _vram_policy_warned = True
            policy = "wait"
        deadline = time.monotonic() + _vram_wait_seconds()
        nudged = False
        released: set[str] = set()
        # Only the caller's *observation* is pre-start; the flag is dropped as
        # soon as a readiness probe answers inside the loop (concurrent wake).
        prestart = comfy_running is False
        while True:
            try:
                free = await _probe_free_vram_mb()
            except Exception:
                logger.warning("⚠️ Comfy VRAM probe raised — gate fails open", exc_info=True)
                return None
            if free is None:
                return None
            if free >= min_free:
                return None
            if policy == "fail":
                return {
                    "error": "comfy_vram_unavailable",
                    "message": "free VRAM below the comfy gate threshold",
                    "free_mb": free,
                    "required_mb": min_free,
                }
            if time.monotonic() >= deadline:
                return {
                    "error": "comfy_vram_unavailable",
                    "message": "free VRAM stayed below threshold within the wait budget",
                    "free_mb": free,
                    "required_mb": min_free,
                }
            snap = await _queue_snapshot()
            if prestart and snap is not None:
                # Another wake started comfy while this pass waited: from here on
                # this is a normal post-start pass — its cache is reclaimable and
                # its queue must be protected.
                prestart = False
            if not prestart and (not snap or snap.get("queue_running")):
                # Busy (or unreachable): a job owns the VRAM and /free can
                # unload models mid-generation — never nudge, never release an
                # engine; just keep the re-probe rhythm until the budget runs
                # out. A job that ran during the wait may have (re)loaded models
                # and undone an earlier /free, so the cheap nudge path is
                # re-armed: under ``evict`` the engines must not be released on
                # the strength of a nudge that a later job invalidated.
                nudged = False
                await asyncio.sleep(2.0)
                continue
            if policy == "evict" and (nudged or prestart):
                # Comfy's own cache was already released — or does not exist yet,
                # because this is the pre-start wake pass — and VRAM is STILL
                # short: release the engines that can hold it, in order, so the
                # queued comfy job can claim the GPU.
                if not _armed_evict_candidates():
                    logger.warning("⚠️ Comfy evict policy without an armed release hook — behaving as wait")
                    policy = "wait"
                    await asyncio.sleep(2.0)
                    continue
                if _harvest_evict():
                    # A previous release is still running (slow unload): never
                    # stack a second one; keep the re-probe rhythm until it
                    # lands or the budget runs out (deadline check at the top).
                    await asyncio.sleep(2.0)
                    continue
                candidate = _next_evict_candidate(released)
                if candidate is None:
                    # Every armed engine was released in this pass already, or is
                    # inside its own anti-flap tenure: the job waits exactly like
                    # under the wait policy.
                    await asyncio.sleep(2.0)
                    continue
                engine, hook = candidate
                logger.info(
                    "Comfy VRAM gate: releasing %s engine (free %s MB < %s MB) for a queued comfy job",
                    engine,
                    free,
                    min_free,
                )
                outcome = await _await_evict(deadline, engine, hook)
                released.add(engine)
                if outcome == "timeout":
                    # The release outlived the wait budget: the client gets the
                    # configured 503 now, the hook stays detached and finishes on
                    # its own (never cancelled — see _await_evict). Nothing is
                    # recorded for an eviction that has not completed.
                    logger.warning(
                        "⚠️ Comfy %s evict hook still running after the %ss wait budget — "
                        "answering 503, release left to finish",
                        engine,
                        _vram_wait_seconds(),
                    )
                    return {
                        "error": "comfy_vram_unavailable",
                        "message": f"{engine} release did not finish within the wait budget",
                        "free_mb": free,
                        "required_mb": min_free,
                    }
                if outcome != "done":
                    # The release failed or was cancelled: the engine may still
                    # hold the memory, so the pass stops releasing engines and
                    # only keeps probing. Free VRAM is the truth — the next pass
                    # either finds it and proceeds, or answers 503; it never
                    # starts comfy on the strength of a release that did not
                    # complete, and it never stacks a second release on top.
                    logger.warning("⚠️ Comfy %s release did not complete — behaving as wait", engine)
                    policy = "wait"
                    await asyncio.sleep(2.0)
                    continue
                await asyncio.sleep(2.0)
                continue
            if prestart:
                # Wait-shaped pass with comfy still down: there is no cache to
                # nudge and a ``wait``/degraded pass releases nothing. Keep the
                # re-probe rhythm until the budget answers for us (or another
                # wake starts comfy, which flips ``prestart`` above).
                await asyncio.sleep(2.0)
                continue
            # Nudge Comfy to release cached models, then re-probe. The wait
            # policy nudges on every idle pass; the evict policy nudges once
            # and then escalates (the flag above).
            host, port = upstream_target()
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    response = await client.post(
                        f"http://{host}:{port}/free", json={"unload_models": True}
                    )
                response.raise_for_status()
            except Exception:
                logger.debug("Comfy /free nudge failed during VRAM gate", exc_info=True)
            else:
                # Only a nudge that actually ran counts as "comfy released its
                # cache". A failed /free frees nothing, so marking it would let
                # the next pass evict an engine while the shortfall is unchanged —
                # retry the cheap path instead (bounded by the wait budget).
                nudged = True
            await asyncio.sleep(2.0)


#: How often a slot wait re-checks whether its client is still there. Small
#: enough that a client which gives up is noticed at once, large enough that a
#: queue of waiters costs nothing.
_SLOT_POLL_SECONDS = 0.1

#: How often a *piped* session re-checks its client while neither direction has
#: ended. A disconnect is normally observed by the client->upstream pipe
#: returning; this covers the case where that pipe is blocked writing to an
#: upstream that stopped reading, so the EOF cannot be read. Without it a
#: vanished client is only noticed when the other direction's silence budget
#: expires — and the slot it holds lives that whole time (caretaker#62).
_PUMP_POLL_SECONDS = 0.5


async def _acquire_slot(
    timeout_s: int,
    *,
    gone: Callable[[], bool] | None = None,
    session: _ProxySession | None = None,
) -> tuple[bool, asyncio.Semaphore | None]:
    """Acquire a connection slot; ``(False, None)`` on timeout or when ``gone``
    reports the waiting client left.

    Tracks active/waiting and returns the acquired semaphore, so the release
    credits the exact instance — a mid-connection rebuild must not miscredit a
    permit. The wait is polled rather than one long ``wait_for`` so a client that
    disconnects while queued is dropped immediately: it used to stay in
    CLOSE-WAIT with its hold open for the whole slot budget, which kept the idle
    stop deferred (caretaker#60).

    ``session`` takes ownership of the permit inside this call, in the same
    synchronous step that counts it. That is what makes the two inseparable: a
    cancellation between the acquire and the caller's next statement can no
    longer leave a counted permit that no session is able to release, and the
    idle boundary can always compare ``_slot_active`` against the sessions that
    actually hold a permit (caretaker#62)."""
    global _slot_active, _slot_waiting
    sem = _get_slot_semaphore()
    started = time.monotonic()
    deadline = None if timeout_s <= 0 else started + timeout_s
    _slot_waiting += 1
    try:
        while True:
            if gone is not None and gone():
                return False, None
            try:
                await asyncio.wait_for(sem.acquire(), timeout=_SLOT_POLL_SECONDS)
            except TimeoutError:
                if deadline is not None and time.monotonic() >= deadline:
                    return False, None
                continue
            break
    finally:
        _slot_waiting -= 1
    if session is not None and session.is_released():
        # The session was folded while this wait was pending — shutdown closes a
        # queued session without cancelling the handler that is waiting for it.
        # The permit it just received has no owner left to release it, so it goes
        # straight back instead of being counted: otherwise `_slot_active` grows
        # for a session that is already gone and out of the registry, and every
        # later client queues for a permit nothing can return (caretaker#62
        # review round 3).
        sem.release()
        return False, None
    _slot_active += 1
    if session is not None:
        session.attach_slot(sem)
    elapsed = time.monotonic() - started
    if elapsed > 0.05:
        logger.info("Comfy proxy: connection waited %.1fs for a slot", elapsed)
    return True, sem


def _release_slot(sem: asyncio.Semaphore) -> None:
    """Release the semaphore this connection actually acquired."""
    global _slot_active, _slot_semaphore
    _slot_active = max(0, _slot_active - 1)
    sem.release()
    # asyncio.Semaphore never raises on over-release (unbounded, unlike
    # threading.BoundedSemaphore), so a lost-permit race cannot be caught as
    # ValueError. Instead the permit accounting is verified at the idle
    # boundary — with no slots held AND no waiters (a waiting client receives
    # the permit directly: value stays 0) every permit must be free, anything
    # else is drift (phantom consumption on pre-3.12.4 asyncio, or a double
    # release) and the semaphore is dropped for a clean rebuild. `_value` is
    # private asyncio state; if a future CPython removes it, the check
    # degrades to disabled instead of crashing the release path.
    value = getattr(sem, "_value", None)
    if value is not None and _slot_active == 0 and _slot_waiting == 0 and value != _slot_semaphore_size:
        logger.warning(
            "⚠️ Comfy slot accounting drift (value=%s size=%s) — rebuilding semaphore",
            value,
            _slot_semaphore_size,
        )
        _slot_semaphore = None


def _reconcile_slot_accounting() -> int:
    """Fold slots whose request is over, and report the contradiction.

    ``slot_active`` is the number of proxied connections that hold a concurrency
    permit, and a permit may only be held while a session that can release it
    exists. Nothing used to check that: a session whose client had vanished kept
    its slot forever, and with ``max_concurrent: 1`` that one leaked permit was
    the whole capacity — every later client queued for a permit nothing would
    ever release and gave up, while the idle stop could not be reasoned about
    (caretaker#62, measured as ``slot_active=1`` with zero live connections).

    Two shapes are repaired, and both are logged rather than silently patched:

    * a registered session whose request is over — drained EOF *and* a completed
      request (``request_is_over()``) — can never use its slot again, so its
      request side is folded here (idempotent with the session's own release,
      which the pump still performs). Anything less than that is an upload still
      in flight: folding it would drop the deferral that keeps the idle stop off
      a client's unfinished request (caretaker#62 review round 2);
    * a counter larger than the sessions that hold it is phantom: the surplus
      permits are returned to the shared semaphore so a queued client is served.

    Returns the number of permits reclaimed (0 = the accounting is consistent)."""
    global _slot_active
    before = _slot_active
    folded = 0
    for session in list(_live_sessions):
        if session.holds_slot() and session.request_is_over():
            session.release_request_side()
            folded += 1
    holders = sum(1 for session in _live_sessions if session.holds_slot())
    surplus = _slot_active - holders
    if surplus > 0:
        # A permit with no session behind it can never be released by an exit
        # path, so give it straight back to the instance the waiters are on.
        for _ in range(surplus):
            if _slot_semaphore is not None:
                _slot_semaphore.release()
        _slot_active = holders
    if folded or surplus > 0:
        logger.warning(
            "⚠️ Comfy slot accounting: %d slot(s) held with no live connection "
            "(folded %d gone session(s), returned %d permit(s); slot_active %d -> %d) "
            "— a slot may not outlive the sockets that held it",
            folded + max(0, surplus),
            folded,
            max(0, surplus),
            before,
            holders,
        )
    return folded + max(0, surplus)


async def _handle_client(
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
) -> None:
    """Prefetch the first request head, decide wake/gate, then pump bytes both ways.

    A connection is not activity: this handler never touches the idle clock
    (that is what let a polling client keep Comfy alive forever). What the
    connection *carries* is recognised as it passes — ``_WorkSniffer`` — and a
    fully received job submission is what resets the clock.

    The first request head is read before any decision (caretaker#104): a
    passive read-only probe never starts ComfyUI and never runs the VRAM gate,
    its nudge or an engine eviction, and never waits on a connection slot; any
    other request (job submission, Comfy UI, ``/interrupt``, ``/free``, ...)
    keeps the wake/slot/gate path. The prefetched bytes are replayed first by
    the pump, through the sniffer and idle hold like any other bytes. Plain
    HTTP probes carry ``Connection: close`` and are single-request, while a
    websocket upgrade probe keeps the bidirectional pipe.

    What the connection *holds* is an ``_ProxySession``: its idle hold (a
    deferral, never work), its slot and its two sockets. The session is closed in
    this handler's ``finally``, whatever path the connection took — that is the
    one guarantee caretaker#60 was missing."""
    session = _ProxySession(client_reader, client_writer)
    try:
        if not await _prepare_upstream(session):
            return
        await _pump(session)
    finally:
        await session.close()


async def _pump(session: _ProxySession) -> None:
    """Pump both directions until either ends, then fold the session.

    The request head prefetched before the wake/gate decision is handed to the
    client → upstream pipe as its first chunk (and consumed from the session so
    it can never be replayed twice); the rest of the conversation streams after
    it unchanged. A plain-probe session forwards only that prefetched head
    (``forward_initial_only``), so a second request on the probe-primed socket
    is never forwarded and the connection closes instead.

    The session lives exactly as long as the conversation does: whichever side
    finishes ends it, so a client that disconnects is closed instead of waiting
    for Comfy to speak again. The client's side is folded first — hold and slot
    go the moment no more requests can arrive — and an *incomplete* request ends
    the session at once, while a complete one still gets its answer delivered
    within ``CARETAKER_COMFY_CLOSE_GRACE`` (RFC 9112: a server may answer a
    half-closed client, and the socket has to exist for that).

    The wait is polled rather than one unbounded ``wait()``: when both
    directions are blocked writing to peers that stopped reading, the client's
    end of stream is never read, so the wait alone would never end even though
    the client is gone. ``client_gone(drained=True)`` is the independent signal —
    drained, because a FIN with request bytes still to forward is a client that
    finished *sending*, not a request that may be dropped. What that signal folds
    is the *slot*, never the pipe: the bytes the client already sent still have to
    reach Comfy, and a peer that truly stopped reading is ended by the
    connection-silence budget instead (caretaker#62, review round 1)."""
    initial, session.prefetched = session.prefetched, b""
    to_upstream = asyncio.create_task(
        _pipe(
            session.client_reader,
            session.upstream_writer,
            sniff=session.sniff,
            hold=session.hold,
            initial=initial,
            forward_initial_only=session.probe_single_request,
        )
    )
    to_client = asyncio.create_task(
        _pipe(session.upstream_reader, session.client_writer)
    )
    try:
        done: set[asyncio.Task] = set()
        released = False
        while True:
            done, _pending = await asyncio.wait(
                {to_upstream, to_client},
                timeout=_PUMP_POLL_SECONDS,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if done:
                break
            if not released and session.client_gone(drained=True):
                # The client is finished and everything it sent has been read:
                # no more requests can arrive, so its hold and its slot go now
                # instead of when Comfy speaks again. The pipes keep running —
                # bytes already on their way to Comfy still have to be delivered,
                # and cancelling them here truncates a valid upload. A peer that
                # really stopped reading is the write side's business: the
                # connection-silence budget ends it (caretaker#62 review).
                session.release_request_side()
                released = True
        if to_upstream in done or session.client_gone(drained=True):
            # The request direction ended, or the client's side is over and
            # drained: no more requests can arrive, so its hold and its slot go
            # now rather than when Comfy speaks again.
            session.release_request_side()
            # An INCOMPLETE request is over — nobody is left to read an answer,
            # and this is the socket that used to stay in CLOSE-WAIT. A complete
            # one may still have its answer in flight: give the response
            # direction a bounded drain, or a half-closing client would lose it.
            if to_client not in done and session.sniff.decided and not session.sniff.in_message:
                grace = _close_grace()
                if grace > 0:
                    await asyncio.wait({to_client}, timeout=grace)
    finally:
        for task in (to_upstream, to_client):
            task.cancel()
        await asyncio.gather(to_upstream, to_client, return_exceptions=True)
        session.release_request_side()


async def _prepare_upstream(session: _ProxySession) -> bool:
    """Prefetch the request head, then wake/gate/slot/connect for work.

    False when it was already answered (503 or closed) — or when the client left
    while we were waking Comfy or queued for a slot. The session folds the slot
    and the hold on every path, so there is no early return that can leak them.
    A wake that exhausts its total budget answers a typed 503
    ``comfy_wake_timeout`` instead of closing the connection silently
    (caretaker#58).

    The first request head is read here, bounded by
    ``CARETAKER_COMFY_HEAD_TIMEOUT`` and ``_REQUEST_HEAD_MAX`` (caretaker#104),
    and stored on the session for the pump to replay first. A passive read-only
    probe (``_is_passive_probe``) never starts ComfyUI, never runs the evict
    pre-gate, the VRAM gate, its ``/free`` nudge or a connection slot: Comfy
    down answers a synthetic 503 ``comfy_not_running``; Comfy up is forwarded
    without a slot. A plain HTTP probe's head is rewritten with one hop-by-hop
    ``Connection: close`` (replacing any existing ``Connection`` header, rest
    unchanged) and becomes single-request; only a real websocket handshake
    probe on ``/ws`` (or ``/api/ws``) stays untouched and keeps the
    bidirectional pipe. The request otherwise stays byte-identical for
    non-probe requests. Any other request keeps the wake path
    (including the ``evict`` pre-start gate pass), slot and post-start gate. A
    client that sends no complete request line within the bound is closed
    quietly without waking ComfyUI; a probe whose head fills
    ``_REQUEST_HEAD_MAX`` is answered with a synthetic 503
    ``request_head_too_large`` instead (also without waking ComfyUI).

    Nothing here marks work: the prefetched head is only classified for the
    wake/gate decision; ``_WorkSniffer`` in the pump still decides what counts
    as work once the complete request has arrived.

    The active non-probe wake runs under one absolute deadline derived from
    ``CARETAKER_COMFY_WAKE_TIMEOUT``, set BEFORE the pre-wake probe: the capped
    probe, the app-lease guard, the ``evict`` pre-start gate, ``start_comfy()``
    (lock wait, start command, readiness poll, child cleanup) and the final
    typed 503 share it. An exhausted deadline answers the typed 503 without
    starting or waiting; writing that 503 may still take a bounded ≤50 ms
    pre-write drain grace so unread request bytes do not RST it away. The
    request-head read above is bounded separately by
    ``CARETAKER_COMFY_HEAD_TIMEOUT``; the post-start slot wait and VRAM gate
    keep their own budgets."""
    client_reader = session.client_reader
    client_writer = session.client_writer
    head, kind = await _prefetch_request_head(client_reader)
    session.prefetched = head
    if kind == "none":
        # No complete request within the bound. A probe whose head filled the
        # byte cap gets an explicit 503 instead of an opaque close; a genuinely
        # silent/EOF/truncated client stays a quiet close. Neither wakes ComfyUI.
        if len(head) >= _REQUEST_HEAD_MAX:
            await _synthetic_503(
                client_reader, client_writer, _request_head_too_large_body()
            )
        return False
    if session.client_gone():
        return False
    internal_host, internal_port = upstream_target()
    if kind == "probe":
        # Passive read-only poll: no wake, no evict pre-gate, no VRAM gate, no
        # connection slot. Answer 503 when Comfy is down; when it is up, a plain
        # HTTP probe is rewritten with a hop-by-hop ``Connection: close`` (and
        # becomes single-request) while only a websocket upgrade on /ws stays
        # untouched, so a later request on the same socket — or an arbitrary
        # Upgrade header on another probe path — cannot bypass wake/slot/gate
        # (caretaker#104).
        forward_head, single_request = _probe_forward_head(head)
        session.prefetched = forward_head
        session.probe_single_request = single_request
        if await _queue_snapshot() is None:
            await _synthetic_503(client_reader, client_writer, _comfy_not_running_body())
            return False
        if session.client_gone():
            return False
        try:
            upstream_reader, upstream_writer = await asyncio.open_connection(
                internal_host, int(internal_port)
            )
        except Exception as exc:  # noqa: BLE001 — race with Comfy going down
            logger.warning(
                "Comfy wake proxy: upstream connect failed for passive probe: %r", exc
            )
            await _synthetic_503(client_reader, client_writer, _comfy_not_running_body())
            return False
        session.attach_upstream(upstream_reader, upstream_writer)
        return True
    # One absolute wake deadline covers the whole active wake from BEFORE the
    # pre-wake probe through the typed 503 (caretaker#58): the probe, guard,
    # pre-start eviction, start lock/command/poll/cleanup and the response
    # drain all share it. The request-head read above is a separate bound.
    budget = _wake_timeout_seconds()
    wake_deadline = time.monotonic() + budget
    deadline_token = _wake_deadline.set(wake_deadline)
    try:
        try:
            remaining = wake_deadline - time.monotonic()
            if remaining <= 0:
                raise _wake_timeout_error(budget)
            try:
                comfy_up = (
                    await asyncio.wait_for(_queue_snapshot(), timeout=remaining)
                ) is not None
            except TimeoutError:
                # The capped pre-wake probe consumed the remaining budget.
                raise _wake_timeout_error(budget) from None
            if not comfy_up:
                if wake_deadline - time.monotonic() <= 0:
                    raise _wake_timeout_error(budget)
                # The wake proxy starts Comfy directly (not via /comfy/ensure): take the
                # same active-app-lease claim BEFORE the pre-start VRAM gate can release
                # another engine or any start command can run. No opt-in wait here; the
                # raw proxy answers the flat typed refusal and never starts Comfy.
                try:
                    await apps_mod.guard_app_leases(0)
                except apps_mod.AppLeaseBusyError as exc:
                    logger.info("Comfy wake proxy: active app lease — not starting comfy")
                    await _synthetic_app_lease_refusal(
                        client_reader, client_writer, exc, deadline=wake_deadline
                    )
                    return False
                if wake_deadline - time.monotonic() <= 0:
                    raise _wake_timeout_error(budget)
                # Under ``evict`` the GPU must be free BEFORE Comfy claims it. The
                # wake's own release is done here, ahead of the start, because (a)
                # comfy has no cache to nudge while it is down, and (b) a release that
                # fails or cannot be confirmed must reject the wake rather than start
                # comfy on top of the engine that still holds the VRAM. ``wait`` and
                # ``fail`` deliberately keep the historical start-then-gate order: they
                # never release another engine, and a client's 503 is the same either
                # way. Gate off (threshold 0) makes this a no-op. The pre-start gate
                # runs under the remaining wake deadline: its configured wait budget
                # is capped by the wake deadline so eviction time counts.
                if _vram_policy() == "evict":
                    remaining = wake_deadline - time.monotonic()
                    if remaining <= 0:
                        raise _wake_timeout_error(budget)
                    try:
                        gate_error = await asyncio.wait_for(
                            _vram_gate(comfy_running=False), timeout=remaining
                        )
                    except TimeoutError:
                        raise _wake_timeout_error(budget) from None
                    if gate_error is not None:
                        if wake_deadline - time.monotonic() <= 0:
                            raise _wake_timeout_error(budget)
                        logger.warning(
                            "⚠️ Comfy wake proxy: not starting comfy — %s",
                            gate_error["message"],
                        )
                        await _synthetic_503(
                            client_reader,
                            client_writer,
                            gate_error,
                            deadline=wake_deadline,
                        )
                        return False
                if wake_deadline - time.monotonic() <= 0:
                    raise _wake_timeout_error(budget)
                logger.info(
                    "Comfy wake proxy: connection on the public port — starting Comfy"
                )
                remaining = wake_deadline - time.monotonic()
                try:
                    woke = await asyncio.wait_for(start_comfy(), timeout=remaining)
                except ComfyWakeTimeout:
                    raise
                except TimeoutError:
                    # start_comfy() itself is deadline-bound; this outer bound also
                    # covers a caller double or guard that ignores the context.
                    raise _wake_timeout_error(budget) from None
                except apps_mod.AppLeaseBusyError as exc:
                    # A lease appeared between the pre-gate check and start_comfy's
                    # own zero-wait guard: answer the same typed refusal.
                    await _synthetic_app_lease_refusal(
                        client_reader, client_writer, exc, deadline=wake_deadline
                    )
                    return False
                if not woke:
                    return False
        except ComfyWakeTimeout:
            # The active wake exhausted its total deadline (caretaker#58): answer
            # a typed 503 instead of closing the client silently.
            logger.warning("⚠️ Comfy wake proxy: wake timeout — answering 503")
            if session.client_gone():
                return False
            await _synthetic_503(
                client_reader,
                client_writer,
                wake_timeout_body(),
                deadline=wake_deadline,
            )
            return False
    finally:
        _wake_deadline.reset(deadline_token)
    if session.client_gone():
        return False  # a cold start can take a minute; the client may be gone
    ok, _sem = await _acquire_slot(
        _slot_wait_timeout(), gone=session.client_gone, session=session
    )
    if not ok:
        if session.client_gone():
            return False  # nobody left to answer: the session closes instead
        await _synthetic_503(
            client_reader,
            client_writer,
            {"error": "comfy_slot_timeout", "message": "Comfy proxy slot wait timed out"},
        )
        return False
    # The gate runs INSIDE the slot (and is lock-serialized) so probing
    # and /free nudges stay bounded by max_concurrent instead of fanning
    # out per waiting client.
    gate_error = await _vram_gate()
    if gate_error is not None:
        await _synthetic_503(client_reader, client_writer, gate_error)
        return False
    if session.client_gone():
        # The gate can legitimately take the whole wait budget, and a client
        # that gave up during it has nothing left to serve: skip the upstream
        # connect and let the session fold the slot now (caretaker#62).
        return False
    try:
        upstream_reader, upstream_writer = await asyncio.open_connection(
            internal_host, int(internal_port)
        )
    except Exception as exc:  # noqa: BLE001 — comfy refusing after a "successful" start
        logger.warning("Comfy wake proxy: upstream connect failed: %r", exc)
        return False
    session.attach_upstream(upstream_reader, upstream_writer)
    return True


async def start_proxy() -> None:
    """Bind the public Comfy port (idempotent)."""
    global _proxy_server
    port = _env_int("CARETAKER_COMFY_PROXY_PORT", 0)
    if not port or _proxy_server is not None:
        return
    # Safe-by-default bind: 127.0.0.1 unless the operator explicitly exposes
    # the wake surface (a LAN-reachable proxy would let any host trigger the
    # start command without credentials).
    bind = _env("CARETAKER_COMFY_PROXY_BIND", "127.0.0.1")
    try:
        _proxy_server = await asyncio.start_server(_handle_client, bind, port)
    except OSError as exc:
        # Optional feature: an unbindable port (already taken, permissions)
        # degrades to proxy-off — it must never abort the caretaker boot.
        logger.warning("⚠️ Comfy wake proxy not started (%s:%s): %r", bind, port, exc)
        return
    logger.info("🎧 Comfy wake proxy listening on %s:%s -> %s", bind, port, comfy_url())


async def init_async() -> None:
    """Start the watcher + wake proxy (called from the FastAPI startup)."""
    global _watcher_task, _enabled
    if _enabled:
        return
    _enabled = True
    _watcher_task = asyncio.create_task(_idle_watcher_loop())
    await start_proxy()
    logger.info("Comfy lifecycle armed (idle %ss, proxy %s)", _idle_seconds(), _env("CARETAKER_COMFY_PROXY_PORT", "0"))
    if not stop_configured():
        # The one and only report of a static fact (caretaker#28). After this line
        # the idle watcher is silent about it: no command means no release path,
        # and repeating that every 30 s buried every real warning in the journal.
        logger.warning(
            "Comfy lifecycle armed without a stop command: idle release disabled "
            "(set CARETAKER_COMFY_STOP_COMMAND to enable it)"
        )


async def _close_proxy_sessions() -> None:
    """Fold every open proxied session (used by the shutdown path).

    ``Server.wait_closed()`` returns only after each accepted connection's
    handler has finished, and a handler finishes when its pipes end. Closing the
    session's sockets is what ends a blocked pipe; doing it before the wait is
    what keeps one held connection from pinning the whole lifespan shutdown
    until systemd's ``TimeoutStopSec`` SIGKILLs the process (caretaker#62).
    Every ``close()`` is idempotent, so a session that its own handler is
    finishing at the same time is not double-released."""
    sessions = list(_live_sessions)
    if not sessions:
        return
    logger.info("Comfy wake proxy: closing %d open connection(s) at shutdown", len(sessions))
    await asyncio.gather(*(session.close() for session in sessions), return_exceptions=True)


async def shutdown_async() -> None:
    """Cancel the watcher, fold the proxied connections and release the socket."""
    global _watcher_task, _proxy_server, _enabled, _stop_failures, _stop_retry_not_before
    if _watcher_task is not None:
        _watcher_task.cancel()
        try:
            await _watcher_task
        except (asyncio.CancelledError, Exception):  # Shutdown is best-effort.
            logger.debug("Comfy idle watcher stopped during shutdown", exc_info=True)
        _watcher_task = None
    server, _proxy_server = _proxy_server, None
    if server is not None:
        server.close()
        budget = _proxy_shutdown_timeout()
        try:
            # ONE deadline covers folding the sessions and releasing the
            # listener together: the per-writer allowances inside a session
            # close must not be spent before the configured ceiling starts, or
            # the advertised budget is not a bound at all (caretaker#62 review).
            async with asyncio.timeout(budget if budget > 0 else None):
                await _close_proxy_sessions()
                await server.wait_closed()
        except TimeoutError:
            # A handler that is already inside its own ``close()`` is not
            # cancelled from here — that close returns immediately because the
            # session is marked closed, and it may be waiting out the whole
            # connection-idle allowance (or for ever, when that is zero). So the
            # remaining sessions are aborted explicitly, which is what releases
            # those sockets and lets the handlers finish: the deadline has to
            # cancel work it does not own, not just report it (caretaker#62
            # review round 2).
            remaining = list(_live_sessions)
            for session in remaining:
                session.release_request_side()
                session.abort_transports()
            settle_deadline = time.monotonic() + 1.0
            while _live_sessions and time.monotonic() < settle_deadline:
                await asyncio.sleep(0.02)
            logger.warning(
                "⚠️ Comfy wake proxy: shutdown did not finish within %.0fs — "
                "aborted %d remaining connection(s)",
                budget,
                len(remaining),
            )
        except Exception:
            logger.debug("Comfy proxy shutdown did not complete cleanly", exc_info=True)
    _enabled = False
    # A re-armed lifecycle starts from a clean retry schedule, not from the
    # previous process generation's failure count.
    _stop_failures = 0
    _stop_retry_not_before = 0.0
    logger.info("Comfy lifecycle disarmed")


def init() -> None:
    """Module init hook for server.py import-time wiring (mirrors tts.init)."""
    # The actual tasks start on the FastAPI startup event (they need a loop).
