"""Basalt engine lifecycle — the third engine kind, behind its own ``/basalt`` surface.

This module owns exactly one thing: the process tree of a ``basalt`` engine and the
question whether it may be started, is ready, and is gone again. It deliberately
does **not** know about model routing, the catalogue or the gateway — one controller
per engine, and the HTTP layer decides which request reaches which surface.

Ground truth, measured on this host (2026-12-10) — each fact below shapes the code,
so it is recorded here rather than rediscovered:

* ``basalt serve --config <json>`` starts a **supervisor** that spawns the **engine**
  as its child. The supervisor is ~88 MB; the child is ~14 GB RSS and holds the
  ~14.4 GiB of VRAM. The VRAM therefore lives in a descendant, which is why every
  signal here goes to the process *group* and never to a single pid.
* **The listening port lies.** It accepts connections long before the engine can
  answer, and ``GET /v1/models`` replies with ``status.value == "loading"`` while
  the weights load. Readiness therefore requires the engine's own status *and* the
  ``kv`` allocation line in its output; a port probe would hand the gateway a dead
  endpoint, which is the exact failure the strata adapter exists to avoid.
* **A stop during placement is not a prompt stop (E7).** After ``SIGTERM`` the
  supervisor logs ``stopping`` and the child *keeps loading*: RSS rises 14.7 -> 31.3
  GB, VRAM stays pinned at 14.4 GB, and everything is released at once at t~=22 s.
  So a cancel must **wait for the pid to end with a budget that covers the
  remaining load**, and no other engine may start in that window: a second engine
  would compete with a dying one that is at its peak of allocation.
* **A stop in steady state is <= 3 s (E8).** The same generous budget costs nothing
  when the engine is not mid-start.

Residual bound, stated rather than hidden: a ``SIGKILL`` of caretaker itself runs no
hook here, so the tree survives and keeps its VRAM. Reclaiming that needs an
ownership witness that outlives this process, not a handle; until then a foreign
engine is refused (never adopted, never killed), which is at least honest.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import httpx

logger = logging.getLogger("caretaker.basalt")

#: Typed codes: the HTTP layer branches on these instead of on message text.
CODE_NOT_CONFIGURED = "basalt_not_configured"
CODE_START_FAILED = "basalt_start_failed"
CODE_START_CONFLICT = "basalt_start_conflict"
CODE_STOP_FAILED = "basalt_stop_failed"
CODE_FOREIGN_ENGINE = "basalt_foreign_engine"
CODE_NOT_READY = "basalt_not_ready"

#: Supervisor output anchors. ``ready`` means "the HTTP server is up", which is
#: *not* readiness; ``kv`` is printed after the weights are resident and the KV
#: cache is allocated, so it is the last thing that happens before serving.
READY_ANCHOR = "[server] ready"
SERVING_ANCHOR = "[server] kv"

#: Statuses a ``/v1/models`` entry may report that mean "not yet".
_NOT_READY_STATUSES = frozenset({"loading", "starting", "initializing", "placing"})

TAIL_LINES = 200


class BasaltLifecycleError(RuntimeError):
    """A refusal or a failure with a machine-readable ``code``.

    The HTTP layer maps this to a flat ``{"error": code, "message": ...}`` body, so
    a caller can branch on the code instead of matching prose.
    """

    def __init__(self, message: str, *, code: str = CODE_START_FAILED) -> None:
        super().__init__(message)
        self.code = code


# ── configuration ────────────────────────────────────────────────────
#
# Every path, port and timeout is resolved from the environment with a documented
# default: this host's layout is a default, not a fact baked into the code, and a
# second basalt installation must be configurable without editing this module.


def _env(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return default if value is None or not value.strip() else value.strip()


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise BasaltLifecycleError(
            f"{name} must be a number, got {raw!r}", code=CODE_NOT_CONFIGURED
        ) from exc
    if value < 0:
        raise BasaltLifecycleError(
            f"{name} must not be negative, got {raw!r}", code=CODE_NOT_CONFIGURED
        )
    return value


def binary_path() -> Path:
    """The ``basalt`` executable."""
    return Path(_env("CARETAKER_BASALT_BIN", "/home/flip/basalt/bin/basalt"))


def config_path() -> Path:
    """The JSON config the supervisor reads; its ``server`` block decides the port."""
    return Path(
        _env("CARETAKER_BASALT_CONFIG", str(binary_path().parent / "basalt_config.json"))
    )


def working_dir() -> Path:
    """The supervisor's cwd: ``basalt serve`` resolves relative paths against it."""
    return Path(_env("CARETAKER_BASALT_CWD", str(binary_path().parent)))


def python_path() -> str:
    """The embedded-interpreter site-packages the supervisor needs on ``PYTHONPATH``.

    The engine binary embeds its own CPython and imports ``serve.server``; without
    this it cannot start at all (measured: an immediate ``ModuleNotFoundError``).
    """
    default = str(working_dir() / ".venv" / "lib" / "python3.14" / "site-packages")
    return _env("CARETAKER_BASALT_PYTHONPATH", default)


def _config_document() -> dict[str, Any]:
    """Parse the config JSON; an unreadable one is a configuration error, not a crash."""
    path = config_path()
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BasaltLifecycleError(
            f"basalt config {path} is not readable ({exc})", code=CODE_NOT_CONFIGURED
        ) from exc
    try:
        document = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BasaltLifecycleError(
            f"basalt config {path} is not valid JSON ({exc})", code=CODE_NOT_CONFIGURED
        ) from exc
    if not isinstance(document, dict):
        raise BasaltLifecycleError(
            f"basalt config {path} must hold an object", code=CODE_NOT_CONFIGURED
        )
    return document


def base_url() -> str:
    """The engine's OpenAI-compatible base URL.

    Derived from the config's own ``server`` block so there is one source of truth
    for the port; the env override exists for a test listener and for a host that
    fronts the engine differently. No ``/v1`` suffix: callers append their path.
    """
    explicit = os.environ.get("CARETAKER_BASALT_BASE_URL")
    if explicit is not None and explicit.strip():
        return explicit.strip().rstrip("/")
    document = _config_document()
    server = document.get("server")
    if not isinstance(server, dict):
        raise BasaltLifecycleError(
            "basalt config has no 'server' block, so the port is unknown",
            code=CODE_NOT_CONFIGURED,
        )
    host = str(server.get("host") or "127.0.0.1")
    port = server.get("port")
    if not isinstance(port, int) or not 1 <= port <= 65535:
        raise BasaltLifecycleError(
            f"basalt config 'server.port' must be a port number, got {port!r}",
            code=CODE_NOT_CONFIGURED,
        )
    return f"http://{host}:{port}"


def idle_seconds() -> float:
    """Release the engine after this long without an ensure; ``0`` disables it."""
    return _env_float("CARETAKER_BASALT_IDLE_SECONDS", 900.0)


def ready_timeout() -> float:
    """How long a start may take to become ready (measured: ~30 s for a cold load)."""
    return _env_float("CARETAKER_BASALT_READY_TIMEOUT", 240.0)


def stop_timeout() -> float:
    """Budget for a stop to end the tree on its own.

    Deliberately generous: E7 measured a cancelled start taking ~22 s to release its
    memory, so a shorter budget would escalate to ``SIGKILL`` exactly in the window
    where the engine is at its allocation peak. In steady state the tree is gone in
    <= 3 s, so this never costs anything when it is not needed.
    """
    return _env_float("CARETAKER_BASALT_STOP_TIMEOUT", 30.0)


def kill_timeout() -> float:
    """Budget for the tree to disappear after ``SIGKILL``."""
    return _env_float("CARETAKER_BASALT_KILL_TIMEOUT", 10.0)


def probe_timeout() -> float:
    """Per-request timeout for the readiness probe."""
    return _env_float("CARETAKER_BASALT_PROBE_TIMEOUT", 5.0)


# ── state ────────────────────────────────────────────────────────────

_process: asyncio.subprocess.Process | None = None
_owns_engine = False
_ready = False
_served_model: str | None = None
_last_use: float | None = None
_watcher_task: asyncio.Task[None] | None = None
_capture_task: asyncio.Task[None] | None = None
_tail: deque[str] = deque(maxlen=TAIL_LINES)
_lock = asyncio.Lock()
_manager_getter: Callable[[], Any] | None = None


def init(manager_getter: Callable[[], Any]) -> None:
    """Inject the manager getter (llama exclusivity + unload), as ``strata.init`` does."""
    global _manager_getter
    _manager_getter = manager_getter


def _manager() -> Any:
    if _manager_getter is None:
        raise BasaltLifecycleError(
            "basalt surface is not initialised (no manager getter)",
            code=CODE_NOT_CONFIGURED,
        )
    return _manager_getter()


def _tail_has(anchor: str) -> bool:
    return any(anchor in line for line in _tail)


# ── probing ──────────────────────────────────────────────────────────


def _status_verdict(payload: Any) -> bool | None:
    """Read the engine's own "am I ready" answer.

    ``True`` when it says it is not loading, ``False`` when it says it still is, and
    ``None`` when it does not say — in which case the caller falls back to the output
    anchor rather than guessing. A missing status must never read as ready.
    """
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list) or not entries:
        return None
    first = entries[0]
    if not isinstance(first, dict):
        return None
    status = first.get("status")
    if isinstance(status, dict):
        value = status.get("value")
        if isinstance(value, str):
            return value.strip().lower() not in _NOT_READY_STATUSES
    if isinstance(status, str):
        return status.strip().lower() not in _NOT_READY_STATUSES
    return None


async def _models_payload() -> Any | None:
    """``GET /v1/models``, or ``None`` when the endpoint does not answer."""
    try:
        async with httpx.AsyncClient(timeout=probe_timeout()) as client:
            response = await client.get(f"{base_url()}/v1/models")
    except Exception:  # noqa: BLE001 — every transport failure means "no answer"
        return None
    if response.status_code != 200:
        return None
    try:
        return response.json()
    except Exception:  # noqa: BLE001 — a non-JSON body is not a readiness claim
        return None


async def _serving() -> bool:
    """True only when the engine reports loaded **and** its output completed the KV stage."""
    payload = await _models_payload()
    if payload is None:
        return False
    verdict = _status_verdict(payload)
    if verdict is False:
        return False
    if verdict is None and not _tail_has(SERVING_ANCHOR):
        # It does not say, and the output does not prove it either: not ready.
        return False
    if not _tail_has(SERVING_ANCHOR):
        # The status alone is not enough on a cold start: the engine answers
        # /v1/models before the KV allocation finishes.
        return False
    return True


async def _port_serves() -> bool:
    """Whether *anything* answers on the engine port (owned or foreign)."""
    return await _models_payload() is not None


# ── the tree ─────────────────────────────────────────────────────────


def _argv() -> list[str]:
    """Supervisor command line.

    ``serve`` (not ``--serve``) is the documented launcher: it starts the python
    supervisor that then spawns the engine child. Driving the launcher keeps the
    engine's own CLI contract in one place instead of reimplementing it here.
    """
    return [
        str(binary_path()),
        "serve",
        "--config",
        str(config_path()),
    ]


def _spawn_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = python_path()
    return env


def _validate_launch() -> None:
    path = binary_path()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise BasaltLifecycleError(
            f"basalt binary {path} is missing or not executable",
            code=CODE_NOT_CONFIGURED,
        )
    document = _config_document()
    models = document.get("models")
    if not isinstance(models, list) or not models:
        raise BasaltLifecycleError(
            f"basalt config {config_path()} declares no models",
            code=CODE_NOT_CONFIGURED,
        )
    for entry in models:
        if not isinstance(entry, dict):
            continue
        model = entry.get("model")
        if isinstance(model, str) and model and not Path(model).exists():
            raise BasaltLifecycleError(
                f"basalt model {model} from {config_path()} does not exist",
                code=CODE_NOT_CONFIGURED,
            )


async def _capture_output(stream: asyncio.StreamReader) -> None:
    """Keep the supervisor's recent output so readiness and failures are explainable."""
    try:
        while True:
            line = await stream.readline()
            if not line:
                return
            _tail.append(line.decode("utf-8", "replace").rstrip())
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 — output capture must never break the lifecycle
        logger.debug("basalt output capture ended", exc_info=True)


def _signal_group(proc: asyncio.subprocess.Process, sig: int) -> None:
    """Signal the whole tree, never one pid.

    The engine is a *child of the supervisor*, so signalling the supervisor alone
    would leave the VRAM holder behind. ``start_new_session=True`` at spawn makes the
    group id equal to the supervisor pid, so ``killpg`` reaches both by construction.
    """
    if proc.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(os.getpgid(proc.pid), sig)


async def _wait_gone(proc: asyncio.subprocess.Process, budget: float) -> bool:
    """Wait for the tree's top process to end, up to ``budget``."""
    try:
        await asyncio.wait_for(proc.wait(), timeout=budget)
    except (TimeoutError, asyncio.TimeoutError):
        return False
    return True


async def _stop_tree(reason: str) -> bool:
    """Stop the owned tree and report whether it is really gone.

    The escalation is deliberately shaped by the measurements: one ``SIGTERM``, then
    the full ``stop_timeout`` budget for a *cancelled start* to finish its load and
    release its own memory (the E7 window), then ``SIGKILL``. A second ``SIGTERM`` is
    not sent early — the supervisor documents ``Ctrl+C again to force``, and forcing
    during placement is exactly what the budget exists to avoid.
    """
    global _process, _capture_task, _ready
    proc = _process
    if proc is None:
        _ready = False
        return True
    if proc.returncode is None:
        logger.info("basalt: stopping the engine (%s)", reason)
        _signal_group(proc, signal.SIGTERM)
        if not await _wait_gone(proc, stop_timeout()):
            logger.warning(
                "basalt: the tree outlived its %ss budget after SIGTERM — forcing",
                stop_timeout(),
            )
            _signal_group(proc, signal.SIGKILL)
            if not await _wait_gone(proc, kill_timeout()):
                raise BasaltLifecycleError(
                    "basalt did not stop: the process group survived SIGKILL, so its "
                    "VRAM is still held",
                    code=CODE_STOP_FAILED,
                )
    if _capture_task is not None:
        _capture_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await _capture_task
        _capture_task = None
    _process = None
    _ready = False
    return True


# ── exclusivity ──────────────────────────────────────────────────────


async def _refuse_if_strata_warm() -> None:
    """Refuse to start next to a warm Strata engine.

    Strata needs both cards; a basalt start would either fail to allocate or evict
    it. This is a *refusal*, not arbitration: the caller releases Strata explicitly,
    so the decision stays visible in one place instead of being taken by whichever
    engine was asked last.
    """
    from . import strata as _strata

    snapshot = await _strata.status_strata()
    if not snapshot.get("up"):
        return
    raise BasaltLifecycleError(
        "a Strata engine is serving and needs both cards; release it "
        "(POST /strata/release) before starting basalt",
        code=CODE_START_CONFLICT,
    )


async def _unload_llama() -> None:
    """Unload llama-server before a start: the overlap does not fit."""
    manager = _manager()
    try:
        await manager.unload()
    except Exception as exc:  # noqa: BLE001 — any failure means it may still run
        raise BasaltLifecycleError(
            f"llama-server did not unload ({exc}) — refusing to start basalt next to it",
            code=CODE_STOP_FAILED,
        ) from exc


# ── public surface ───────────────────────────────────────────────────


def _snapshot(*, up: bool) -> dict[str, Any]:
    """Report the surface without ever raising on an unusable knob.

    ``/basalt/status`` is the route an operator uses to find out *why* the engine
    does not release; a 503 caused by the very setting under investigation would hide
    the answer, so an invalid knob is reported as text.
    """
    try:
        idle = idle_seconds()
        idle_error = None
    except BasaltLifecycleError as exc:
        idle, idle_error = None, str(exc)
    pid = _process.pid if _process is not None and _process.returncode is None else None
    return {
        "up": bool(up),
        "ready": _ready,
        "owned": _owns_engine,
        "pid": pid,
        "model": _served_model,
        "idle_seconds": idle,
        "idle_error": idle_error,
        "idle_remaining_seconds": (
            None
            if _last_use is None or idle is None or idle <= 0
            else max(0.0, idle - (time.monotonic() - _last_use))
        ),
        "base_url": base_url(),
        "binary": str(binary_path()),
        "config": str(config_path()),
        "tail": list(_tail)[-10:],
    }


async def status_basalt() -> dict[str, Any]:
    """Readiness plus the idle timer; probes the engine rather than trusting bookkeeping."""
    return _snapshot(up=await _port_serves())


async def ensure_basalt(model: str | None = None) -> dict[str, Any]:
    """Start the engine if it is not serving; idempotent.

    Serialised by a module lock so two concurrent callers cannot both spawn a tree —
    the failure mode that leaves one orphaned group holding the VRAM.
    """
    global _owns_engine, _served_model, _last_use, _ready, _process, _capture_task
    async with _lock:
        if await _serving():
            _last_use = time.monotonic()
            _served_model = model or _served_model
            _ready = True
            return {"ok": True, **_snapshot(up=True)}

        if _owns_engine and _process is not None:
            # We hold a tree that is not ready (still loading, or wedged). Starting a
            # second one is the one thing E7 says must never happen: the dying tree is
            # at its allocation peak.
            raise BasaltLifecycleError(
                "this caretaker already owns a basalt tree that is not ready yet; "
                "wait for it or release it — starting a second engine now would compete "
                "with one that is still allocating",
                code=CODE_START_CONFLICT,
            )

        if await _port_serves():
            # Something answers but we did not start it: never adopt it (its model is
            # unprovable) and never kill it (it is not ours).
            raise BasaltLifecycleError(
                "a basalt engine is already serving on "
                f"{base_url()} but this caretaker did not start it; refusing to adopt "
                "or replace a foreign engine",
                code=CODE_FOREIGN_ENGINE,
            )

        _validate_launch()
        await _refuse_if_strata_warm()
        await _unload_llama()

        _tail.clear()
        logger.info("basalt: starting %s", " ".join(_argv()))
        try:
            proc = await asyncio.create_subprocess_exec(
                *_argv(),
                cwd=str(working_dir()),
                env=_spawn_env(),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            raise BasaltLifecycleError(
                f"basalt could not be started: {exc}", code=CODE_START_FAILED
            ) from exc

        _process = proc
        _owns_engine = True
        _ready = False
        if proc.stdout is not None:
            _capture_task = asyncio.create_task(
                _capture_output(proc.stdout), name="basalt-output"
            )

        if await _wait_until_ready():
            _last_use = time.monotonic()
            _served_model = model
            _ready = True
            logger.info("basalt: ready on %s", base_url())
            return {"ok": True, **_snapshot(up=True)}

        # A start that never becomes ready must not leave a tree behind: stop what we
        # spawned, then report the failure with the last output lines as evidence.
        detail = " | ".join(list(_tail)[-3:]) or "no output"
        with contextlib.suppress(BasaltLifecycleError):
            await _stop_tree("start did not become ready")
        raise BasaltLifecycleError(
            f"basalt did not become ready within {ready_timeout():g}s; last output: {detail}",
            code=CODE_NOT_READY,
        )


async def _wait_until_ready() -> bool:
    """Poll until the engine is serving, the tree exits, or the budget runs out."""
    deadline = time.monotonic() + ready_timeout()
    while time.monotonic() < deadline:
        proc = _process
        if proc is not None and proc.returncode is not None:
            # It died while starting (bad config, OOM, missing model): no point in
            # waiting out the rest of the budget.
            return False
        if await _serving():
            return True
        await asyncio.sleep(0.5)
    return False


async def release_basalt() -> dict[str, Any]:
    """Stop the engine this caretaker owns; refuse to touch a foreign one."""
    global _owns_engine, _last_use, _served_model
    async with _lock:
        if not _owns_engine or _process is None:
            if await _port_serves():
                raise BasaltLifecycleError(
                    "a basalt engine is serving on "
                    f"{base_url()} but this caretaker has no handle on it (started by "
                    "hand or by a predecessor); its VRAM was not released",
                    code=CODE_FOREIGN_ENGINE,
                )
            # Nothing running and nothing owned: an idempotent success.
            return {"ok": True, **_snapshot(up=False)}
        await _stop_tree("release requested")
        if await _port_serves():
            raise BasaltLifecycleError(
                "basalt still answers after the stop — the port is served by "
                "something this caretaker cannot see",
                code=CODE_STOP_FAILED,
            )
        _owns_engine = False
        _last_use = None
        _served_model = None
        return {"ok": True, **_snapshot(up=False)}


# ── idle watcher + shutdown ──────────────────────────────────────────


def _watch_interval(idle: float) -> float:
    """Tick often enough to honour the budget, rarely enough to be free."""
    if idle <= 0:
        return 30.0
    return max(1.0, min(30.0, idle / 4.0))


async def _idle_watcher_loop() -> None:
    """Release the engine once it has been unused for ``idle_seconds``.

    Nothing here touches the GPU while nothing of this caretaker runs: a foreign
    engine has no timer (``_last_use`` stays ``None``) and is never stopped.
    """
    warned: set[str] = set()
    while True:
        interval = 30.0
        try:
            idle = idle_seconds()
            interval = _watch_interval(idle)
            if idle > 0 and _owns_engine and _last_use is not None:
                if (time.monotonic() - _last_use) > idle:
                    await release_basalt()
                    logger.info("basalt: released after %ss without an ensure", idle)
        except BasaltLifecycleError as exc:
            if exc.code not in warned:
                warned.add(exc.code)
                logger.warning("basalt idle watcher: %s", exc)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — the watcher must survive its own bugs
            logger.exception("basalt idle watcher tick failed")
        await asyncio.sleep(interval)


async def init_async() -> None:
    """Arm the idle watcher (called from the API startup event)."""
    global _watcher_task
    if _watcher_task is not None and not _watcher_task.done():
        return
    _watcher_task = asyncio.create_task(
        _idle_watcher_loop(), name="basalt-idle-watcher"
    )
    logger.info("basalt lifecycle armed (idle %ss)", idle_seconds())


async def shutdown_async() -> None:
    """Cancel the watcher, then drain an engine this caretaker started.

    The watcher goes first so a release it is running cannot race the drain. A
    shutdown must never be blocked by an engine that will not stop: the drain is
    bounded and its failure is logged, not raised.
    """
    global _watcher_task, _owns_engine, _last_use, _served_model
    task, _watcher_task = _watcher_task, None
    if task is not None:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
    if not _owns_engine or _process is None:
        return
    try:
        await _stop_tree("caretaker shutdown")
    except BasaltLifecycleError as exc:
        logger.warning("basalt: shutdown could not release the engine: %s", exc)
        return
    _owns_engine = False
    _last_use = None
    _served_model = None
