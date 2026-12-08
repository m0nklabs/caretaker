"""On-demand Strata engine lifecycle — the engine surface for Strata.

:mod:`caretaker.manager_strata` (PR #37) owns *how* a Strata engine is launched
and stopped; this module owns *when*, exactly as :mod:`caretaker.tts` does for
the TTS engine and :mod:`caretaker.comfy` for ComfyUI. ``caretaker.server``
exposes the three routes below and never talks to the adapter directly.

Contract:
- ``POST /strata/ensure``  — idempotent: readiness-probe first, start when down,
  refresh the idle timer. Raises :class:`StrataLifecycleError` (a typed code)
  instead of reporting a start that did not reach readiness.
- ``POST /strata/release`` — stop the engine, freeing its VRAM; idempotent.
- ``GET  /strata/status``  — readiness, idle timer and pid.

Exclusivity is unconditional, not a policy switch. Strata and ``llama-server``
are both engines and cannot coexist on this GPU: measured, llama-server fails
with a CUDA0 allocation error while Strata holds its ~11 GB. A cold start
therefore unloads the caretaker's own llama-server first — always, with no env
var that turns it off — and a *failed* unload aborts the start with a typed
error, because a half-stopped llama-server racing Strata for the memory is worse
than a refused start. ``unload()`` is idempotent, so a host that never loaded a
model pays nothing for this.

The idle watcher is the other half of the same problem: measured, no Strata
setting hands VRAM back while idle, so a started engine keeps 11-15 GB until
something stops it. ``init_async()`` (called from the FastAPI startup) arms a
loop that releases the engine after ``CARETAKER_STRATA_IDLE_SECONDS`` without an
ensure. It touches nothing while the engine is down: no timer armed, no probe
and no adapter built.

``shutdown_async()`` (the FastAPI shutdown) disarms that loop and then drains an
engine *this* caretaker spawned, because the child handle that lets ``stop()``
sign for it does not survive the process: after a restart the replacement would
adopt our own engine through the readiness probe and be unable to stop it. An
engine it did not spawn is left alone on purpose (see ``_drain_owned_engine``,
which also names the case this does not cover: a hard crash).

Configuration (env, read at call time, in the module's ``_env`` idiom). The
launch contract itself — binary, profile, host, port, engine, ready file,
parallel, stop timeout, extra args — belongs to :mod:`caretaker.manager_strata`
and is deliberately not duplicated here:

- ``CARETAKER_STRATA_IDLE_SECONDS``  idle budget before release (default 600;
  ``0`` = never release)
- ``CARETAKER_STRATA_WAKE_TIMEOUT``  cold-start readiness budget (default 120 s)

Tests inject a process double by replacing the module-level
``_process_factory``: the surface only ever calls ``start()``, ``stop()`` and
``health_ok()``, plus ``build_argv()`` when the object offers it.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time

from .manager_strata import (
    StrataAlreadyRunningError,
    StrataConfigError,
    StrataServerProcess,
)

logger = logging.getLogger("caretaker.strata")

# Machine-readable reasons the control API reports at the top level of a 503
# body (``{"error": code, "message": ...}``). They are distinct because the
# repair differs: a config error needs an env fix, a wake timeout needs a
# slower/failing engine investigated, and a refused/unload failure needs the
# other engine looked at. The gateway branches on ``error``, not on prose.
CODE_UNLOAD_FAILED = "strata_unload_failed"
CODE_NOT_CONFIGURED = "strata_not_configured"
CODE_START_CONFLICT = "strata_start_conflict"
CODE_START_FAILED = "strata_start_failed"
CODE_WAKE_TIMEOUT = "strata_wake_timeout"
CODE_STOP_FAILED = "strata_stop_failed"

DEFAULT_IDLE_SECONDS = 600.0
DEFAULT_WAKE_TIMEOUT = 120.0

# Readiness is polled, not awaited per-request: the adapter's probe is a ready
# file read or one ``GET /v1/models``, so a 1 s cadence is cheap even on a cold
# model load that takes a minute.
READY_POLL_SECONDS = 1.0

# The idle watcher ticks a tenth of its budget, clamped: a 5 s poll on a 600 s
# budget is plenty, and a short budget must not be overshot by a fixed 30 s
# poll. Disabled (``idle == 0``) ticks at the maximum — a cheap env read, no I/O.
IDLE_WATCH_MIN_TICK = 0.01
IDLE_WATCH_MAX_TICK = 5.0

# Upper bound for the shutdown drain (see ``_drain_owned_engine``). The adapter's
# ``stop()`` bounds each phase by its own ``CARETAKER_STRATA_STOP_TIMEOUT`` (35 s
# default) plus a 5 s SIGKILL reap, so this ceiling sits above a healthy drain; it
# exists only so a wedged stop cannot hold the shutdown open.
SHUTDOWN_DRAIN_TIMEOUT = 60.0

# Replaced by tests to inject the process double; the real default is the PR #37
# adapter, which spawns ``strata serve`` from the env contract.
_process_factory = StrataServerProcess

_process: object | None = None
_watcher_task: asyncio.Task | None = None
_last_use_monotonic: float | None = None
_manager_getter = None  # set by init(): lazy access to the Caretaker singleton

# True while this caretaker holds the child handle of the engine *it* started:
# set when a spawn lands, cleared once a stop confirmed the group is gone. The
# adapter keeps its handle private, so this is the surface's own record of
# ownership. It decides two things: an engine adopted after a restart is never
# claimed as ours (there is nothing to sign for), and an engine we did start is
# not silently lost at shutdown.
_owns_engine = False

# Serializes ensure and release. A release that waits for an in-flight start to
# finish is honest ("stop it, then report the truth"); a release racing the
# start would be answered by the adapter with a conflict instead.
_lifecycle_lock = asyncio.Lock()


class StrataLifecycleError(RuntimeError):
    """A Strata lifecycle operation could not be completed.

    ``code`` is the machine-readable reason the control API puts at the top
    level of its 503 body. Typed, not a bare ``False``: the caller must be able
    to tell "the engine is slow" from "your config is wrong" from "llama-server
    would not step aside", and each of those needs a different repair.
    """

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


def init(manager_getter) -> None:
    """Inject the lazy manager accessor (``lambda: _manager()`` from server.py).

    Without it a start cannot prove the host's llama-server is gone, and
    :func:`ensure_strata` refuses to start rather than trust that it is.
    """
    global _manager_getter
    _manager_getter = manager_getter


def _env(name: str, default: str = "") -> str:
    """Read an env var, treating whitespace-only as unset so ``default`` applies."""
    return os.environ.get(name, "").strip() or default


def _env_float(name: str, default: float) -> float:
    """Read a float env var, rejecting non-numeric values instead of guessing."""
    raw = _env(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise StrataConfigError(f"{name} must be a number, got {raw!r}") from exc


def _idle_seconds() -> float:
    """Resolve the idle budget (``0`` = never release)."""
    value = _env_float("CARETAKER_STRATA_IDLE_SECONDS", DEFAULT_IDLE_SECONDS)
    if not math.isfinite(value) or value < 0:
        # ``inf`` would never trigger and ``nan`` compares False against
        # everything, so both slip past a plain ``<= 0`` test.
        raise StrataConfigError(
            f"CARETAKER_STRATA_IDLE_SECONDS must be finite and >= 0, got {value}"
        )
    return value


def _wake_timeout() -> float:
    """Resolve the cold-start readiness budget."""
    value = _env_float("CARETAKER_STRATA_WAKE_TIMEOUT", DEFAULT_WAKE_TIMEOUT)
    if not math.isfinite(value) or value <= 0:
        # A zero/negative budget would stop a start that never had a chance.
        raise StrataConfigError(
            f"CARETAKER_STRATA_WAKE_TIMEOUT must be finite and positive, got {value}"
        )
    return value


def _watch_interval(idle_seconds: float) -> float:
    """Return the watcher's sleep, tied to the idle budget."""
    if idle_seconds <= 0:
        return IDLE_WATCH_MAX_TICK
    return min(IDLE_WATCH_MAX_TICK, max(IDLE_WATCH_MIN_TICK, idle_seconds / 10.0))


def _new_process():
    """Build (once) and return the process object the surface drives."""
    global _process
    if _process is None:
        _process = _process_factory()
    return _process


def _process_or_new():
    """Return the current process object, building one on first use."""
    return _process if _process is not None else _new_process()


def _pid_of(proc) -> int | None:
    """Return the engine's pid when the process object exposes one.

    ``StrataServerProcess`` keeps its child handle private and offers no public
    ``pid``, so this reports ``None`` in production until that adapter exposes
    one; a double (or a future adapter) carrying ``pid`` surfaces it unchanged.
    Inventing a value from caretaker's own process would be a lie.
    """
    pid = getattr(proc, "pid", None)
    return pid if isinstance(pid, int) else None


def _mark_used() -> None:
    global _last_use_monotonic
    _last_use_monotonic = time.monotonic()


def _disarm_idle_timer() -> None:
    """Forget the idle session: the engine is gone, so no tick can release it."""
    global _last_use_monotonic
    _last_use_monotonic = None


def _snapshot(*, up: bool) -> dict:
    """Describe the surface: readiness, idle budget/timer, pid, configuration.

    An unusable idle budget is *reported*, not raised: ``/strata/status`` is the
    route an operator uses to find out why the engine never releases, so a 503
    caused by the very knob under investigation would hide the answer. The
    watcher logs the same reason on every tick it skips.
    """
    try:
        idle_seconds: float | None = _idle_seconds()
        idle_error: str | None = None
    except StrataConfigError as exc:
        idle_seconds, idle_error = None, str(exc)
    last = _last_use_monotonic
    return {
        "engine": "strata",
        "up": bool(up),
        "pid": _pid_of(_process),
        # Cold start needs a profile (the adapter refuses without one); the
        # status says so up front instead of leaving the operator to discover
        # it through a 503 on ensure.
        "configured": bool(_env("CARETAKER_STRATA_PROFILE")),
        "idle_seconds": idle_seconds,
        "idle_error": idle_error,
        "idle_for_seconds": (
            round(time.monotonic() - last, 1) if last is not None else None
        ),
        "last_use_epoch": (
            round(time.time() - (time.monotonic() - last), 1) if last is not None else None
        ),
    }


def _preflight_launch(proc) -> None:
    """Reject an unusable launch spec BEFORE llama-server is unloaded.

    ``StrataServerProcess.build_argv()`` is the adapter's own dry run: it raises
    ``StrataConfigError`` for a missing profile or an unusable value without
    spawning anything. Asking it first keeps the exclusivity rule from costing
    this host its chat engine for a start that was never going to happen. A
    double without ``build_argv`` simply has nothing to pre-flight.
    """
    builder = getattr(proc, "build_argv", None)
    if builder is not None:
        builder()


async def _unload_llama() -> None:
    """Unload the caretaker's llama-server — unconditionally, before any start.

    Not a policy switch: there is no env var that turns this off, because the
    overlap does not work (measured CUDA0 allocation failure in llama-server
    while Strata holds ~11 GB), and a switch would only offer a way to make a
    working host fail differently. ``unload()`` is idempotent, so the no-model
    case is free.
    """
    getter = _manager_getter
    if getter is None:
        raise StrataLifecycleError(
            "cannot unload llama-server: no manager accessor was injected "
            "(strata.init), so a second engine cannot be ruled out — refusing to start",
            code=CODE_UNLOAD_FAILED,
        )
    try:
        await getter().unload()
    except Exception as exc:  # any failure means the engine may still be running
        raise StrataLifecycleError(
            f"llama-server did not unload ({exc}) — refusing to start Strata next to it",
            code=CODE_UNLOAD_FAILED,
        ) from exc


async def _wait_until_ready(proc, timeout_s: float) -> bool:
    """Poll readiness until it says ready or the budget runs out.

    Each probe is bounded by what is left of the budget. The adapter's HTTP probe
    carries its own (5 s) timeout, so an unbounded await could outlive a short
    wake budget and then report a success the caller had already given up on.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        try:
            async with asyncio.timeout(remaining):
                if await proc.health_ok():
                    return True
        except TimeoutError:
            # The budget expired inside the probe, so a later "ready" would be
            # reported after a timeout the caller already counted on.
            return False
        await asyncio.sleep(min(READY_POLL_SECONDS, max(0.0, deadline - time.monotonic())))


async def _abandon_start(proc) -> BaseException | None:
    """Stop an engine that never became ready; return the stop error, if any.

    A half-started engine holding VRAM is worse than a refused start, so this
    attempts the stop unconditionally. A failing stop is reported to the caller
    instead of being swallowed: "we tried" is not "it is gone".
    """
    global _owns_engine
    try:
        await proc.stop()
    except Exception as exc:  # noqa: BLE001 — reported to the caller, not hidden
        logger.error("strata: stopping the unready engine failed: %r", exc)
        return exc
    _owns_engine = False  # the group is gone, so there is no handle left to lose
    return None


async def _stop_unready_start(proc) -> BaseException | None:
    """Drain a start that never became ready, shielded from cancellation.

    The wake deadline expiring and the caller giving up are the same moment, so
    the timeout cleanup is as exposed to a cancellation as the readiness wait it
    follows. Abandoning it half-way is what leaks: the adapter keeps its shutdown
    handle and marks the engine down, but this path armed no idle timer, so a
    worker that ignores SIGTERM would sit on its VRAM with nothing left to retry
    it. The drain therefore runs in its own task and is awaited to completion; a
    cancellation is re-raised only once the engine is gone.
    """
    drain = asyncio.ensure_future(_abandon_start(proc))
    cancelled = False
    while not drain.done():
        try:
            # ``asyncio.wait`` suspends without cancelling ``drain``, so a
            # cancellation of this task costs one resume instead of the cleanup.
            await asyncio.wait({drain})
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError()
    return drain.result()


async def _drain_cancelled_start(proc) -> None:
    """Stop a cancelled start before its cancellation propagates.

    A start cancelled while it waits for readiness — or while the adapter is still
    spawning — would leave a live engine behind with no idle timer armed (the
    watcher only releases what an ensure marked as used). The drain is protected
    (see ``_stop_unready_start``), so a second cancellation cannot skip it; a
    stop that could not finish is reported, never swallowed: "we tried" is not
    "it is gone".
    """
    stop_error = await _stop_unready_start(proc)
    if stop_error is not None:
        logger.error("strata: the cancelled start could not be stopped: %r", stop_error)


async def ensure_strata() -> dict:
    """Start the Strata engine on demand and refresh the idle timer.

    Idempotent: a ready engine (ours, adopted after a caretaker restart, or
    started by hand) is taken as-is. A cold start unloads llama-server first
    (see the module docstring), spawns through the adapter, and returns only
    once the adapter reports readiness. Raises :class:`StrataLifecycleError`
    with a typed code when any of that cannot be completed; a start that misses
    its wake budget is stopped again before the error is raised.
    """
    async with _lifecycle_lock:
        return await _ensure_locked()


async def _ensure_locked() -> dict:
    global _owns_engine
    proc = _process_or_new()
    if await proc.health_ok():
        # The health probe is the contract, not the pid: this may be our child,
        # an engine started elsewhere, or one adopted after a caretaker restart.
        _mark_used()
        return {**_snapshot(up=True), "ok": True, "already_running": True}

    # Validate everything that can be validated before the unload: a start that
    # was never going to happen must not cost this host its chat engine. An
    # invalid idle budget is *not* checked here — it is not used by a start, and
    # failing a healthy ensure over an unused knob would be needless.
    try:
        wake_timeout = _wake_timeout()
        _preflight_launch(proc)
    except StrataConfigError as exc:
        raise StrataLifecycleError(str(exc), code=CODE_NOT_CONFIGURED) from exc

    await _unload_llama()

    try:
        await proc.start()
    except StrataConfigError as exc:
        # The adapter validates the launch spec before spawning, so nothing was
        # left behind by this failure.
        raise StrataLifecycleError(str(exc), code=CODE_NOT_CONFIGURED) from exc
    except StrataAlreadyRunningError as exc:
        raise StrataLifecycleError(str(exc), code=CODE_START_CONFLICT) from exc
    except OSError as exc:
        raise StrataLifecycleError(f"spawn failed: {exc}", code=CODE_START_FAILED) from exc
    except asyncio.CancelledError:
        # The adapter adopts a child it already spawned, keeps that handle, leaves
        # the engine down and re-raises. That is the same live-group-no-timer state
        # the readiness cancellation drains, so it is drained here too; marked as
        # owned first, so a drain that cannot finish is retried at shutdown.
        _owns_engine = True
        await _drain_cancelled_start(proc)
        raise
    # The spawn landed, so this caretaker now holds a handle: the engine is ours
    # to stop, and the shutdown hook has to know that before it discards anything.
    _owns_engine = True

    try:
        ready = await _wait_until_ready(proc, wake_timeout)
    except asyncio.CancelledError:
        # A cancelled readiness wait would leave a live engine behind with no idle
        # timer armed (the watcher only releases what an ensure marked as used).
        # Stop it before the cancellation propagates, or that engine holds its
        # VRAM until something else kills it.
        await _drain_cancelled_start(proc)
        raise

    if not ready:
        # Same protected drain as above: a cancellation that lands while the
        # timeout cleanup runs must not skip it.
        stop_error = await _stop_unready_start(proc)
        message = f"strata did not become ready within {wake_timeout:g}s"
        if stop_error is not None:
            message += (
                f"; stopping it also failed ({stop_error}) — it may still hold VRAM"
            )
        raise StrataLifecycleError(message, code=CODE_WAKE_TIMEOUT)

    _mark_used()
    return {**_snapshot(up=True), "ok": True, "already_running": False}


async def release_strata() -> dict:
    """Stop the Strata engine (freeing its VRAM); idempotent and lock-serialized.

    Waits for an in-flight ensure instead of racing it: stopping an engine that
    is still being launched is answered by the adapter with a conflict, and a
    conflict tells the caller nothing about the engine. ``stop()`` drains the
    process group within the adapter's own budget.
    """
    async with _lifecycle_lock:
        return await _stop_locked()


async def _stop_locked() -> dict:
    """Stop the engine and report the truth; the caller holds the lifecycle lock."""
    global _owns_engine
    proc = _process_or_new()
    try:
        await proc.stop()
    except StrataConfigError as exc:
        # The adapter resolves its stop budget here; an unusable one is a
        # configuration error, not a stop that ran and failed.
        raise StrataLifecycleError(str(exc), code=CODE_NOT_CONFIGURED) from exc
    except Exception as exc:
        # Anything else -- a conflicting launch, a group that survived SIGKILL,
        # an unexpected error -- is "the engine did not stop". Any of them must
        # reach the caller as a typed 503 body instead of a generic 500 that
        # carries no code to branch on.
        raise StrataLifecycleError(
            f"strata did not stop: {exc}", code=CODE_STOP_FAILED
        ) from exc
    if await proc.health_ok():
        # ``stop()`` is a no-op for an engine this caretaker did not spawn (one
        # adopted after a restart, or started by hand): the adapter has no child
        # handle to signal. Reporting ``ok`` there would claim a release that
        # freed nothing, and the idle watcher would then repeat the same
        # ineffective stop forever -- so a still-serving engine is a failed stop.
        raise StrataLifecycleError(
            "strata still serves after the stop: this caretaker has no handle on "
            "that engine (adopted after a restart, or started by hand), so its "
            "VRAM was not released",
            code=CODE_STOP_FAILED,
        )
    # Nothing is left that a later tick could release: disarm the timer so the
    # watcher stays quiet until the next ensure arms it again — and forget that
    # this caretaker owns an engine, because the group it held is gone.
    _disarm_idle_timer()
    _owns_engine = False
    return {"ok": True, **_snapshot(up=False)}


async def _release_if_idle() -> dict | None:
    """Release the engine only if it is still idle once the lock is held.

    The watcher checks the timer and probes readiness *outside* the lock, so a
    concurrent ensure can refresh the timer while that probe is in flight and
    return successfully. Deciding again here — under the same lock an ensure
    holds — is what keeps the watcher from stopping an engine that was just
    used. ``None`` means "not idle after all": nothing was touched.
    """
    async with _lifecycle_lock:
        idle_seconds = _idle_seconds()
        last = _last_use_monotonic
        if idle_seconds <= 0 or last is None:
            return None
        idle_for = time.monotonic() - last
        if idle_for <= idle_seconds:
            return None
        logger.info(
            "Strata engine idle for %.0fs (budget %gs) — releasing", idle_for, idle_seconds
        )
        return await _stop_locked()


async def status_strata() -> dict:
    """Report readiness, the idle timer and the pid of the Strata engine.

    Readiness is the adapter's own verdict — the ready file's ``api_state`` and
    ``model_state``, or ``GET /v1/models``; Strata serves no ``/health``, so
    "up" *is* "ready". The probe also finds an engine this caretaker did not
    spawn (adopted after a restart), which bare bookkeeping would report as down.
    """
    proc = _process_or_new()
    return _snapshot(up=await proc.health_ok())


async def init_async() -> None:
    """Start the idle watcher (called from the FastAPI startup event)."""
    global _watcher_task
    if _watcher_task is not None and not _watcher_task.done():
        return
    _watcher_task = asyncio.create_task(_idle_watcher_loop(), name="strata-idle-watcher")
    logger.info(
        "Strata lifecycle armed (idle %ss, wake timeout %ss)",
        _env("CARETAKER_STRATA_IDLE_SECONDS", str(DEFAULT_IDLE_SECONDS)),
        _env("CARETAKER_STRATA_WAKE_TIMEOUT", str(DEFAULT_WAKE_TIMEOUT)),
    )


async def shutdown_async() -> None:
    """Cancel the idle watcher, then drain the engine this caretaker started.

    The watcher goes first: a release it is running must not race the drain below.
    An engine this caretaker did *not* spawn (adopted after a restart, or started
    by hand) is left alone — adoption is exactly what the readiness probe is for,
    and the adapter has no handle to stop it with anyway. An engine this
    caretaker *did* spawn must be drained here: see ``_drain_owned_engine`` for
    why losing that handle leaks 11-15 GB on the next start.
    """
    global _watcher_task
    task, _watcher_task = _watcher_task, None
    if task is not None:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):  # Shutdown is best-effort.
            logger.debug("Strata idle watcher stopped during shutdown", exc_info=True)
    await _drain_owned_engine()


async def _drain_owned_engine() -> None:
    """Stop the engine this caretaker spawned, before shutdown discards its handle.

    Everything that can reclaim an engine's VRAM lives in this process: the child
    handle, the idle timer, the process object. A restart that merely drops them
    leaves the replacement probing an engine no handle can sign for — it reports
    readiness, ``stop()`` is a no-op, and neither ``/strata/release`` nor the idle
    watcher can free that VRAM. Draining first is what keeps a clean restart from
    turning our own engine into a stranger's.

    Best-effort and bounded on purpose: a drain that fails, or that outlives
    ``SHUTDOWN_DRAIN_TIMEOUT``, is logged and swallowed. A shutdown must never be
    blocked, crashed or rolled back by an engine that will not stop.

    What this deliberately does NOT cover: a hard crash. A SIGKILL of caretaker
    itself never runs this hook, so that engine still leaks — reclaiming it needs
    an ownership witness that outlives this process (a lease the replacement can
    verify against the engine), not a handle. That is a conscious residual bound,
    not an overlooked case: this hook closes the clean-shutdown half only.
    """
    global _process
    if not _owns_engine or _process is None:
        return
    try:
        async with asyncio.timeout(SHUTDOWN_DRAIN_TIMEOUT):
            await release_strata()
    except TimeoutError:
        logger.warning(
            "strata: shutdown drain exceeded %gs — the engine may still hold VRAM",
            SHUTDOWN_DRAIN_TIMEOUT,
        )
        return
    except StrataLifecycleError as exc:
        logger.warning("strata: shutdown could not release the engine: %s", exc)
        return
    except Exception as exc:  # noqa: BLE001 — a shutdown stays best-effort
        logger.warning("strata: shutdown release failed: %r", exc)
        return
    # The group is gone and the timer is disarmed: drop the adapter object as
    # well, so a later startup in this process cannot inherit a stale handle.
    _process = None


async def _idle_watcher_loop() -> None:
    """Release the engine after ``CARETAKER_STRATA_IDLE_SECONDS`` without an ensure.

    Nothing here may touch the GPU while nothing of this caretaker runs: an
    engine that was never ensured has no timer (``_last_use_monotonic`` is
    ``None``) and no adapter is built from the watcher, so a host that never
    runs Strata keeps its VRAM untouched. ``0`` disables the release everywhere.

    Readiness is deliberately NOT a cleanup signal. When a previously ready
    Strata leader exits, its workers can outlive it and keep their allocation;
    ``health_ok()`` is ``False`` in exactly that state (the tracked child
    exited), while ``stop()`` is what sweeps the surviving group. Gating the
    release on readiness would leak that VRAM forever, so an expired timer
    attempts the idempotent stop — which costs nothing when there really is
    nothing left to stop.
    """
    refused = False
    while True:
        interval = IDLE_WATCH_MAX_TICK
        try:
            idle_seconds = _idle_seconds()
            interval = _watch_interval(idle_seconds)
            if (
                idle_seconds > 0
                and _process is not None
                and _last_use_monotonic is not None
                and (time.monotonic() - _last_use_monotonic) > idle_seconds
            ):
                try:
                    await _release_if_idle()
                except StrataLifecycleError as exc:
                    # An engine this caretaker cannot stop needs a human. One
                    # warning per idle episode says so; the same warning every
                    # tick would bury the rest of the log.
                    if not refused:
                        logger.warning("strata idle release refused: %s", exc)
                        refused = True
                else:
                    refused = False
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — the watcher must never die
            logger.warning("strata idle watcher error: %r", exc)
        await asyncio.sleep(interval)