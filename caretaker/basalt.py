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
import math
import os
import re
import signal
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx

from .manager_llamacpp import AdmissionBudget, LifecycleBusyError, parse_model_id

logger = logging.getLogger("caretaker.basalt")

#: Typed codes: the HTTP layer branches on these instead of on message text.
CODE_NOT_CONFIGURED = "basalt_not_configured"
CODE_START_FAILED = "basalt_start_failed"
CODE_START_CONFLICT = "basalt_start_conflict"
CODE_STOP_FAILED = "basalt_stop_failed"
CODE_FOREIGN_ENGINE = "basalt_foreign_engine"
CODE_NOT_READY = "basalt_not_ready"
CODE_MODEL_LOAD_FAILED = "basalt_model_load_failed"
CODE_UNKNOWN_MODEL = "basalt_unknown_model"

#: Supervisor output anchors. ``ready`` means "the HTTP server is up", which is
#: *not* readiness; ``kv`` is printed after the weights are resident and the KV
#: cache is allocated, so it is the last thing that happens before serving.
#: Basalt v0.10 also prints ``[server] weights  loaded, ctx=...`` for models that
#: do not emit an engine load-progress ``kv`` line (Mistral 5); accept that final
#: weights anchor as readiness evidence too, still only with a ready status.
READY_ANCHOR = "[server] ready"
SERVING_ANCHOR = "[server] kv"
SERVING_ANCHOR_WEIGHTS = "[server] weights"

#: Statuses that positively mean "serving". A status outside these sets is *not*
#: readiness: an allowlist is the only form that cannot mistake ``failed``, a new
#: engine's private wording, or a missing field for success.
_READY_STATUSES = frozenset({"ready", "loaded", "serving", "idle"})

#: Statuses that mean "not serving" — useful only for the message, never for a
#: verdict. ``unloaded`` is a router's resting state, not a load in progress.
_NOT_READY_STATUSES = frozenset(
    {"loading", "starting", "initializing", "placing", "unloaded"}
)

#: Verdict from :func:`_refuse_impossible_start` for an owned, reachable router whose
#: every ``/v1/models`` entry is positively ``unloaded``: the router holds its VRAM
#: with no model loaded and is recoverable by one ``POST /v1/load`` on the same tree
#: (caretaker#94 item 3). Callers branch on this value explicitly; ``True`` keeps
#: meaning "already serving".
_RECOVERABLE_OWNED_ROUTER = "recoverable_owned_router"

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
#
# The default layout is one installation root, the one the engine ships and this host
# uses (caretaker#68):
#
#     <root>/bin/basalt           the launcher this module starts
#     <root>/basalt_config.json   the config the supervisor reads
#     <root>/.venv/…              the embedded interpreter's packages
#
# ``bin/`` holds executables only, so every derived default hangs off the root and a
# second installation is a ``CARETAKER_BASALT_BIN`` change.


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
    if not math.isfinite(value):
        raise BasaltLifecycleError(
            f"{name} must be a finite number, got {raw!r}", code=CODE_NOT_CONFIGURED
        )
    if value < 0:
        raise BasaltLifecycleError(
            f"{name} must not be negative, got {raw!r}", code=CODE_NOT_CONFIGURED
        )
    return value


def binary_path() -> Path:
    """The ``basalt`` executable, resolved.

    Absolute on purpose: the subprocess runs in the engine's working directory, so a
    relative value would be validated against caretaker's cwd and then executed relative
    to a different one — preflight and launch would be looking at two different files.
    """
    return Path(_env("CARETAKER_BASALT_BIN", "/home/flip/basalt/bin/basalt")).expanduser().resolve()


def working_dir() -> Path:
    """The engine's home: the supervisor's cwd, and the root every derived path hangs off.

    ``basalt serve`` resolves the relative paths in its own config against this
    directory, and the installation keeps its data next to it. The documented layout
    therefore puts it at the *installation root*, one level above ``bin/``
    (caretaker#68)::

        <root>/bin/basalt           the launcher
        <root>/basalt_config.json   its config (see :func:`config_path`)
        <root>/.venv/…              its embedded interpreter (see :func:`python_path`)

    Before caretaker#68 the default was ``binary_path().parent`` — ``bin/``, which in
    that layout holds executables only — so a zero-config launch ran the engine from
    ``bin/`` and looked for ``bin/basalt_config.json``, and a correctly installed host
    reported ``basalt_not_configured`` on its first status read.
    """
    return Path(
        _env("CARETAKER_BASALT_CWD", str(binary_path().parent.parent))
    ).expanduser().resolve()


def config_path() -> Path:
    """The JSON config the supervisor reads; its ``server`` block decides the port.

    Derived from :func:`working_dir` — ``<root>/basalt_config.json`` — because that is
    where the engine keeps it when it is started by hand: ``cd <root> && ./bin/basalt
    serve --config basalt_config.json``. Deriving from the same root as the other
    defaults keeps one notion of "the installation" instead of two that can disagree,
    so a ``CARETAKER_BASALT_CWD`` override moves the config default with it.
    ``CARETAKER_BASALT_CONFIG`` still wins whenever it is set.
    """
    return Path(
        _env("CARETAKER_BASALT_CONFIG", str(working_dir() / "basalt_config.json"))
    ).expanduser().resolve()


def python_path() -> str:
    """The embedded-interpreter site-packages the supervisor needs on ``PYTHONPATH``.

    The engine binary embeds its own CPython and imports ``serve.server``; without
    this it cannot start at all (measured: an immediate ``ModuleNotFoundError``).
    The default follows the installation root (see :func:`working_dir`), which is
    where ``.venv`` lives in the documented layout.
    """
    default = str(working_dir() / ".venv" / "lib" / "python3.14" / "site-packages")
    raw = _env("CARETAKER_BASALT_PYTHONPATH", default)
    # Absolute entries only: the subprocess runs in the engine's directory, so a relative
    # entry would be validated here and imported there — two different trees.
    entries = [
        str(Path(entry).expanduser().resolve())
        for entry in raw.split(os.pathsep)
        if entry.strip()
    ]
    return os.pathsep.join(entries)


def _config_document() -> dict[str, Any]:
    """Parse the config JSON; an unreadable one is a configuration error, not a crash."""
    path = config_path()
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BasaltLifecycleError(
            f"basalt config {path} is not readable ({exc})", code=CODE_NOT_CONFIGURED
        ) from exc
    except UnicodeDecodeError as exc:
        # Bytes that are not UTF-8 still have to reach the operator as a typed
        # configuration refusal: /basalt/status is where they go to find out why.
        raise BasaltLifecycleError(
            f"basalt config {path} is not valid UTF-8 ({exc})", code=CODE_NOT_CONFIGURED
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


def _configured_aliases() -> set[str]:
    """The model aliases the Basalt config declares, for a refusal before any eviction.

    ``models`` is a list of entries; a malformed entry is skipped rather than
    failing the whole check. Only an unreadable or invalid config raises, through
    ``_config_document()``, as ``basalt_not_configured``.
    """
    models = _config_document().get("models")
    if not isinstance(models, list):
        return set()
    aliases: set[str] = set()
    for entry in models:
        if not isinstance(entry, dict):
            continue
        alias = entry.get("alias")
        if isinstance(alias, str) and alias.strip():
            aliases.add(alias.strip())
    return aliases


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
    if ":" in host and not host.startswith("["):
        # `http://::1:11470` is not a URL: an IPv6 literal needs its brackets.
        host = f"[{host}]"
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


def version_timeout() -> float:
    """How long ``basalt --version`` may take before the status reports no version.

    The probe exists so a benchmark row can name the engine build (caretaker#80);
    three seconds is generous for a local ``--version`` and short enough that a
    wedged binary cannot hold the status route open.
    """
    return _env_float("CARETAKER_BASALT_VERSION_TIMEOUT", 3.0)


# ── state ────────────────────────────────────────────────────────────

_process: asyncio.subprocess.Process | None = None
#: The process group established at spawn. Kept separately from ``_process`` because
#: the launcher can exit while its engine descendant is still alive — and that
#: descendant is the one holding the VRAM, so the group must outlive the handle.
_pgid: int | None = None
#: Latched readiness evidence. The diagnostic tail is bounded and evicts old lines, so
#: "the KV line was printed" cannot be answered by the tail alone once a long-running
#: engine has written 200 more lines: a healthy engine would then be reported as
#: starting. Reset on every start and stop.
_anchor_seen = False
_owns_engine = False
_ready = False
_last_use: float | None = None
_watcher_task: asyncio.Task[None] | None = None
_capture_task: asyncio.Task[None] | None = None
_tail: deque[str] = deque(maxlen=TAIL_LINES)
_lock = asyncio.Lock()
_manager_getter: Callable[[], Any] | None = None
#: The build of the binary this caretaker spawned, frozen at a successful start
#: (caretaker#80): an upgrade replaces the binary before the engine restarts, so
#: asking it again on every status read would relabel a process that still serves
#: the old build. ``_launch_version_known`` distinguishes "the probe ran and had
#: no answer" from "nothing was captured".
_launch_version: str | None = None
_launch_version_known = False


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


def _status_value(entry: Any) -> str | None:
    """The normalised status word of one ``/v1/models`` entry, when it has one."""
    if not isinstance(entry, dict):
        return None
    status = entry.get("status")
    value = status.get("value") if isinstance(status, dict) else status
    if not isinstance(value, str):
        return None
    return value.strip().lower()


def _status_verdict(payload: Any) -> bool | None:
    """Read the engine's own "am I ready" answer from every listed model.

    Basalt's router lists every configured model and the loaded one is not
    necessarily the first: after a swap it is whichever alias the router now
    serves. Any entry that positively says serving makes the payload ready; a
    payload with no ready entry but one that says it is loading or unloaded is
    ``False``; anything else is ``None``. ``None`` is deliberately *not* success:
    an allowlist cannot be talked into "ready" by a status this code has never
    seen, which is how a failed load used to read as a healthy one.
    """
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list) or not entries:
        return None
    saw_not_ready = False
    for entry in entries:
        normalised = _status_value(entry)
        if normalised is None:
            continue
        if normalised in _READY_STATUSES:
            return True
        if normalised in _NOT_READY_STATUSES:
            saw_not_ready = True
    return False if saw_not_ready else None


def _all_models_unloaded(payload: Any) -> bool:
    """True when the router answers and *every* listed entry is positively ``unloaded``.

    Deliberately narrower than ``_status_verdict(payload) is False``: a router that
    says one entry is ``loading`` (or ``starting``, ``placing``, …) is allocating and
    must keep the ``basalt_start_conflict`` refusal (E7). Only a complete listing in
    which every entry positively reads ``unloaded`` is a warm router resting with no
    model loaded — the one recoverable non-serving state (caretaker#94 item 3). An
    empty, missing, non-dict or status-less entry is not that positive observation.
    """
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list) or not entries:
        return False
    return all(_status_value(entry) == "unloaded" for entry in entries)


def _loaded_model_from_payload(payload: Any) -> str | None:
    """The id of the entry the engine reports as loaded, or ``None``."""
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return None
    for entry in entries:
        if _status_value(entry) not in _READY_STATUSES or not isinstance(entry, dict):
            continue
        ident = entry.get("id")
        if isinstance(ident, str) and ident.strip():
            return ident.strip()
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


async def _health_payload() -> Any | None:
    """``GET /health``, or ``None`` when the endpoint does not answer."""
    try:
        async with httpx.AsyncClient(timeout=probe_timeout()) as client:
            response = await client.get(f"{base_url()}/health")
    except Exception:  # noqa: BLE001 — every transport failure means "no answer"
        return None
    if response.status_code != 200:
        return None
    try:
        return response.json()
    except Exception:  # noqa: BLE001 — a non-JSON body is not a loaded claim
        return None


def _health_loaded_model(payload: Any) -> str | None:
    """The model a ``/health`` answer reports loaded, when it claims loaded."""
    if not isinstance(payload, dict) or payload.get("loaded") is not True:
        return None
    model = payload.get("model")
    if isinstance(model, str) and model.strip():
        return model.strip()
    return None


async def _loaded_model(payload: Any) -> str | None:
    """Which model is loaded, from a ``/v1/models`` payload or ``/health``."""
    model = _loaded_model_from_payload(payload)
    if model is not None:
        return model
    if payload is not None and _status_verdict(payload) is True:
        # The listing says something serves but did not name it; /health reports
        # the loaded alias directly.
        return _health_loaded_model(await _health_payload())
    return None


async def _current_loaded_model() -> str | None:
    """Probe the engine and report which model it is actually serving."""
    return await _loaded_model(await _models_payload())


async def _probe_loaded_model(deadline: float) -> tuple[str | None, bool]:
    """Probe once and return ``(loaded model, ready verdict)`` from the same payload.

    Readiness is judged from the final ``/v1/models`` answer itself, not carried
    over from an earlier probe. A ready listing that names no single loaded model
    is ``(None, True)`` — the alias may legitimately be unknown — while an
    unloaded, unrecognised or unreachable payload is ``(None, False)``. The
    request is bounded by ``deadline``.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise BasaltLifecycleError(
            f"basalt model probe exceeded the {ready_timeout():g}s budget",
            code=CODE_NOT_READY,
        )
    try:
        payload = await asyncio.wait_for(_models_payload(), timeout=remaining)
    except TimeoutError as exc:
        raise BasaltLifecycleError(
            f"basalt model probe exceeded the {ready_timeout():g}s budget",
            code=CODE_NOT_READY,
        ) from exc
    ready = _status_verdict(payload) is True
    loaded = _loaded_model_from_payload(payload)
    if loaded is None and ready:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise BasaltLifecycleError(
                f"basalt model probe exceeded the {ready_timeout():g}s budget",
                code=CODE_NOT_READY,
            )
        try:
            loaded = await asyncio.wait_for(
                _loaded_model(payload), timeout=remaining
            )
        except TimeoutError as exc:
            raise BasaltLifecycleError(
                f"basalt model probe exceeded the {ready_timeout():g}s budget",
                code=CODE_NOT_READY,
            ) from exc
    return loaded, ready


async def _bounded_model_probe(deadline: float) -> tuple[str | None, bool]:
    """Run :func:`_probe_loaded_model` under the same deadline even when replaced."""
    try:
        return await asyncio.wait_for(
            _probe_loaded_model(deadline),
            timeout=max(0.0, deadline - time.monotonic()),
        )
    except TimeoutError as exc:
        raise BasaltLifecycleError(
            f"basalt model probe exceeded the {ready_timeout():g}s budget",
            code=CODE_NOT_READY,
        ) from exc


def _normalise_model(model: str | None) -> str | None:
    """Strip whitespace and a ``@basalt`` engine suffix from a requested id.

    Guardian sends ``<id>@basalt`` when the caller pinned the engine; the engine's
    own aliases are bare (``qwen4-35b-a3b-abliterated``), so the suffix must not
    reach the comparison or ``/v1/load``. A suffix naming another engine is kept
    intact rather than silently reinterpreted for this surface.
    """
    if model is None:
        return None
    stripped = model.strip()
    if not stripped:
        return None
    name, engine = parse_model_id(stripped)
    if engine == "basalt" and name.strip():
        return name.strip()
    return stripped


def _engine_load_detail(body: Any) -> str:
    """The most useful word from an engine refusal body."""
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()
        if isinstance(error, str) and error.strip():
            return error.strip()
        status = body.get("status")
        if isinstance(status, str) and status.strip():
            return status.strip()
    return "no detail"


async def _engine_load(model: str, timeout: float) -> None:
    """Ask the running engine to load ``model`` through its own ``/v1/load``.

    ``/v1/load`` swaps the router ahead of a request and blocks until the model is
    loaded (measured ~41 s on this host); the call is bounded by the remaining wake
    budget, and any refusal or non-loaded answer is a typed failure rather than a
    silent success.
    """
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await asyncio.wait_for(
                client.post(f"{base_url()}/v1/load", json={"model": model}),
                timeout=timeout,
            )
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise BasaltLifecycleError(
            f"basalt did not load model {model!r} within the wake budget",
            code=CODE_NOT_READY,
        ) from exc
    except Exception as exc:  # a transport failure is a load failure
        raise BasaltLifecycleError(
            f"basalt could not load model {model!r}: engine did not answer ({exc})",
            code=CODE_MODEL_LOAD_FAILED,
        ) from exc
    try:
        body = response.json()
    except Exception:  # noqa: BLE001 — a non-JSON body is not a positive answer
        body = None
    if response.status_code != 200:
        raise BasaltLifecycleError(
            f"basalt could not load model {model!r}: engine answered HTTP "
            f"{response.status_code} ({_engine_load_detail(body)})",
            code=CODE_MODEL_LOAD_FAILED,
        )
    status = body.get("status") if isinstance(body, dict) else None
    if not isinstance(status, str) or status.strip().lower() != "loaded":
        raise BasaltLifecycleError(
            f"basalt could not load model {model!r}: engine did not confirm the load "
            f"({_engine_load_detail(body)})",
            code=CODE_MODEL_LOAD_FAILED,
        )


async def _switch_model(
    model: str, *, deadline: float, require_anchor: bool = True
) -> None:
    """Load ``model`` in the running engine before ``deadline``.

    The engine's own ``/v1/load`` swaps the router: the old model is unloaded
    before the requested one is served. A 200 answer is still confirmed against
    the engine's own status so ensure never returns before the requested model is
    the loaded one, and the whole wait is bounded by the caller's deadline.

    ``require_anchor`` is the serving-path KV gate; recovery of an owned router that
    never latched a KV anchor (caretaker#94 items 1 and 3) passes ``False``.
    """
    # The caller's model probe awaited: revalidate the tree before the engine load so
    # a replacement engine that took the port during that probe is never asked to load
    # (caretaker#94 item 1).
    _reassert_owned_tree("model switch", require_anchor=require_anchor)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise BasaltLifecycleError(
            f"basalt did not load model {model!r} within the "
            f"{ready_timeout():g}s budget",
            code=CODE_NOT_READY,
        )
    await _engine_load(model, remaining)
    # The load call awaited too: its answer is only ours while the tree still is.
    _reassert_owned_tree("model switch")
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise BasaltLifecycleError(
                f"basalt did not report model {model!r} loaded within the "
                f"{ready_timeout():g}s budget",
                code=CODE_NOT_READY,
            )
        try:
            loaded = await asyncio.wait_for(
                _current_loaded_model(), timeout=remaining
            )
        except TimeoutError as exc:
            raise BasaltLifecycleError(
                f"basalt did not confirm model {model!r} within the "
                f"{ready_timeout():g}s budget",
                code=CODE_NOT_READY,
            ) from exc
        if loaded is not None:
            _reassert_owned_tree("model switch confirmation")
        if loaded == model:
            if time.monotonic() < deadline:
                _reassert_owned_tree(
                    "model switch confirmation", require_anchor=require_anchor
                )
                return
            raise BasaltLifecycleError(
                f"basalt confirmed model {model!r} only after the "
                f"{ready_timeout():g}s budget expired",
                code=CODE_NOT_READY,
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise BasaltLifecycleError(
                f"basalt did not report model {model!r} loaded within the "
                f"{ready_timeout():g}s budget (engine reports {loaded or 'no model'})",
                code=CODE_NOT_READY,
            )
        await asyncio.sleep(min(0.5, remaining))


def _is_serving(payload: Any) -> bool:
    """Judge one ``/v1/models`` answer: positively loaded **and** the KV stage ran.

    Both halves are required, and both are positive evidence: an allowlisted status and
    a latched anchor. Neither alone may be read as ready.
    """
    if payload is None or _status_verdict(payload) is not True:
        return False
    return _serving_evidence()


def _serving_evidence() -> bool:
    """The KV half of :func:`_is_serving`: an anchored or retained KV/weights line."""
    return _anchor_seen or _tail_has(SERVING_ANCHOR) or _tail_has(SERVING_ANCHOR_WEIGHTS)


async def _serving() -> bool:
    """Probe the engine and judge it."""
    return _is_serving(await _models_payload())


async def _port_serves() -> bool:
    """Whether a *basalt-shaped* answer comes back on the engine port."""
    return await _models_payload() is not None


async def _port_answers() -> bool:
    """Whether *anything* speaks HTTP on the engine port, whatever it says.

    Deliberately independent of the readiness payload: a foreign service that answers
    404, or 200 with a body that is not JSON, still occupies the port. Treating that as
    "free" would unload llama and then fail the launch against an occupied address —
    the most expensive order in which to discover it.
    """
    try:
        async with httpx.AsyncClient(timeout=probe_timeout()) as client:
            await client.get(f"{base_url()}/v1/models")
    except (httpx.ConnectError, httpx.ConnectTimeout, OSError):
        # Nothing accepted the connection: the port really is free.
        return False
    except Exception:  # noqa: BLE001 — accepted but stalled or garbage
        # A read timeout means something *accepted* and did not answer; a protocol error
        # means something answered nonsense. Both are an occupied endpoint, and launching
        # here would fail after llama had been unloaded.
        return True
    return True


# ── which build is installed ─────────────────────────────────────────
#
# ``/basalt/status`` names the binary but not its build, so a benchmark row could
# not tell v0.7.2 from v0.7.3 under the same ``"engine": "basalt"`` label
# (caretaker#80). The binary is the authority on its own version (``basalt
# --version`` prints ``v0.7.3``), and there is no marker file beside it, so the
# status route asks it — once per read, off the event loop, with a short budget.
# A missing, failing, silent or wedged binary is ``version: null``; this field
# may never turn the status route into an error.

#: ``v0.7.3``, ``0.7.3`` and ``basalt v0.7.3 (abc123)`` all name build ``v0.7.3``.
_VERSION_RE = re.compile(r"v?(\d+(?:\.\d+)+)")


def _parse_version(text: str | None) -> str | None:
    """The build the binary reports, normalised to one leading ``v`` (``v0.7.3``).

    ``--version`` output is a human line, not a stable format: the first
    ``v<number>``/``<number>`` token of its first non-empty line is the version,
    and any text around it (a program name, a git suffix) is dropped. No version
    token at all is ``None``, never a guess.
    """
    if not text:
        return None
    for line in text.splitlines():
        if not line.strip():
            continue
        match = _VERSION_RE.search(line)
        return f"v{match.group(1)}" if match else None
    return None


async def _version_probe(binary: Path, timeout: float) -> str | None:
    """Run ``<binary> --version`` and return its stdout, or ``None`` when it fails.

    Deliberately low-level: this is the seam a test replaces (the suite's autouse
    I/O guard forbids a real subprocess) and the one place a non-zero exit, a
    missing binary or a process that outlives ``timeout`` becomes "no answer".
    The caller adds the parsing and the fail-open contract. A cancellation is
    not a failure: the probe is killed and reaped first, then the cancellation
    continues to unwind, so a caller that went away cannot leave the child behind.
    """
    proc = await asyncio.create_subprocess_exec(
        str(binary),
        "--version",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        stdout, _stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        # The budget is the whole point: kill the probe instead of letting a
        # wedged ``--version`` (a damaged binary, a hung loader) hold the route.
        await _stop_version_probe(proc, timeout)
        logger.warning(
            "basalt: %s --version exceeded %.1fs; reporting no version", binary, timeout
        )
        return None
    except BaseException:
        # Cancellation (or any other BaseException) must not leave a child behind:
        # a wedged ``--version`` would otherwise outlive the request, and its
        # process group nothing is waiting on. Kill and reap, then keep unwinding.
        await _stop_version_probe(proc, timeout)
        raise
    if proc.returncode:
        logger.debug("basalt: %s --version exited %s", binary, proc.returncode)
        return None
    return stdout.decode("utf-8", "replace") if stdout else ""


async def _stop_version_probe(proc: Any, timeout: float) -> None:
    """Kill and reap a probe the caller will not keep waiting for.

    Bounded by the probe's own budget: after ``SIGKILL`` the wait returns in
    microseconds, so the ceiling only matters if the kernel never reaps. A failure
    to reap is logged at debug and never raised — the status route must not turn
    an unreadable build into an error.
    """
    with contextlib.suppress(ProcessLookupError):
        proc.kill()
    try:
        await asyncio.wait_for(proc.wait(), timeout=timeout)
    except (TimeoutError, ProcessLookupError):
        logger.debug("basalt: the version probe could not be reaped")


async def _engine_version() -> str | None:
    """The build of the configured basalt binary, or ``None`` when it cannot be read.

    Fail-open on purpose: no binary, a permission error, an unusable timeout knob,
    a non-zero exit or a probe that outlives its budget all mean "unknown", and
    ``/basalt/status`` still answers. Asked on every read rather than cached: an
    upgrade replaces the binary in place, and a stale version is worse than a
    probe.
    """
    try:
        stdout = await _version_probe(binary_path(), version_timeout())
    except Exception as exc:  # noqa: BLE001 — an unknown build, never a raised route
        logger.debug("basalt: version probe failed: %r", exc)
        return None
    return _parse_version(stdout)


async def _launch_identity() -> str | None:
    """The build of the binary this start is about to run (caretaker#80).

    Asked before the spawn, not after startup: the readiness wait can take minutes
    (measured ~30 s), and an upgrade that replaces the binary in that window must
    not be frozen onto the process that is already starting. Asking again on every
    status read would have the same defect one step later — it would run the
    replacement under a still-serving engine. A probe failure is frozen as unknown.
    """
    return await _engine_version()


def _forget_launch_version() -> None:
    """Drop the frozen build: the engine it described is gone."""
    global _launch_version, _launch_version_known
    _launch_version = None
    _launch_version_known = False


async def _reported_version(*, up: bool) -> str | None:
    """The build to report: the running engine's, or the next start's while it is down.

    **Ownership, not readiness, decides.** While this caretaker owns the tree it
    keeps the build it was launched with (``_launch_version``), even when the
    readiness probe returns nothing: an unreachable or still-loading engine is not
    a restart, and asking the configured binary there would report the replacement
    the upgrade just put in place. A tree this caretaker does not own has no launch
    record, so while something serves its build is unknown rather than guessed (the
    same rule the strata surface applies to an adopted engine's model). Once
    nothing serves, the configured binary's build is what the next start would run.
    """
    if _owns_engine and _launch_version_known:
        return _launch_version
    if up:
        return None
    return await _engine_version()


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


def _validate_python_path() -> None:
    """Reject an import path that cannot belong to the interpreter the engine embeds.

    The binary embeds CPython and imports ``serve.server`` from ``PYTHONPATH``, so a
    path for a different minor version passes every other check and then fails *inside*
    the engine — after llama-server has already been unloaded for the start. Catching it
    here costs one ``isdir`` and keeps a misconfiguration from becoming an outage.
    """
    expected = _env("CARETAKER_BASALT_PYTHON_VERSION", "3.14")
    for entry in python_path().split(os.pathsep):
        candidate = Path(entry)
        if not entry or not candidate.is_dir():
            raise BasaltLifecycleError(
                f"CARETAKER_BASALT_PYTHONPATH entry {entry!r} is not a directory",
                code=CODE_NOT_CONFIGURED,
            )
        wanted = f"python{expected}"
        versions = [part for part in candidate.parts if part.startswith("python3.")]
        if not versions:
            # An unversioned directory can hold extensions built for any minor version,
            # so "it exists" proves nothing; the versioned layout is the evidence.
            raise BasaltLifecycleError(
                f"CARETAKER_BASALT_PYTHONPATH entry {entry!r} is not a versioned "
                f"site-packages path; expected .../{wanted}/site-packages",
                code=CODE_NOT_CONFIGURED,
            )
        # `versions[-1]` is the nearest versioned directory in the path, and that is the
        # one the packages belong to: `/opt/python3.14/archive/python3.13/site-packages`
        # contains both names, and only the inner one says what was compiled.
        if versions[-1] != wanted:
            raise BasaltLifecycleError(
                f"CARETAKER_BASALT_PYTHONPATH points at {versions[-1]} packages but the "
                f"engine runs {wanted}",
                code=CODE_NOT_CONFIGURED,
            )


def _validate_launch() -> None:
    path = binary_path()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise BasaltLifecycleError(
            f"basalt binary {path} is missing or not executable",
            code=CODE_NOT_CONFIGURED,
        )
    cwd = working_dir()
    if not cwd.is_dir():
        # Every relative path inside the engine config resolves here, and subprocess
        # creation fails on a bad cwd — but only *after* llama has been unloaded.
        raise BasaltLifecycleError(
            f"CARETAKER_BASALT_CWD {cwd} is not a directory",
            code=CODE_NOT_CONFIGURED,
        )
    _validate_python_path()
    # Every timeout is resolved *before* anything is unloaded or spawned: an invalid
    # budget discovered during the readiness wait would surface after the tree exists,
    # leaving an engine nobody asked to keep.
    for resolve in (ready_timeout, stop_timeout, kill_timeout, probe_timeout):
        resolve()
    # The base URL decides where every readiness probe goes; resolving it here surfaces a
    # missing or unusable server.port as basalt_not_configured *before* llama is unloaded,
    # instead of as a bare "not ready" after the tree has already been spawned.
    base_url()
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
        if isinstance(model, str) and model:
            # Resolve against the directory the engine runs in, not caretaker's cwd: a
            # relative path in the config is relative to *basalt*, so checking it here
            # would either reject a valid model or bless an unrelated file.
            candidate = Path(model)
            if not candidate.is_absolute():
                candidate = working_dir() / candidate
            if not candidate.exists():
                raise BasaltLifecycleError(
                    f"basalt model {model} from {config_path()} does not exist "
                    f"(resolved to {candidate})",
                    code=CODE_NOT_CONFIGURED,
                )


async def _capture_output(
    stream: asyncio.StreamReader, proc: asyncio.subprocess.Process
) -> None:
    """Keep the supervisor's recent output, and latch the one line readiness needs.

    The tail is diagnostics and is bounded; the anchor is evidence and must survive the
    eviction of the line that carried it.
    """
    global _anchor_seen
    try:
        while True:
            line = await stream.readline()
            if not line:
                return
            text = line.decode("utf-8", "replace").rstrip()
            if _process is not proc:
                # Buffered output from a tree we have already dropped: it belongs to a
                # dead engine, and its KV line must not vouch for whatever answers next.
                continue
            _tail.append(text)
            if SERVING_ANCHOR in text or SERVING_ANCHOR_WEIGHTS in text:
                _anchor_seen = True
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.debug("basalt output capture ended", exc_info=True)


def _group_alive() -> bool:
    """Whether anything in the spawned group still exists.

    The launcher can exit while its engine descendant lives on, and *that* descendant
    holds the VRAM — so "is it gone" has to be asked of the group, not of the handle.
    """
    if _pgid is None:
        return False
    try:
        os.killpg(_pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # it exists; we simply may not signal it
    return True


def _signal_group(sig: int) -> None:
    """Signal the whole tree, never one pid.

    ``start_new_session=True`` at spawn makes the group id equal to the launcher pid,
    so ``killpg`` reaches the engine descendant too — including after the launcher has
    exited, which is precisely the case that used to leak its memory.
    """
    if _pgid is None:
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(_pgid, sig)


async def _wait_group_gone(budget: float) -> bool:
    """Wait for the entire group to disappear, up to ``budget``.

    Waiting on the launcher alone is not enough: it is a member of the group, so group
    disappearance implies the launcher ended *and* nothing of the engine survived.
    """
    if _pgid is None:
        proc = _process
        if proc is None:
            return True
        with contextlib.suppress(TimeoutError, asyncio.TimeoutError):
            await asyncio.wait_for(proc.wait(), timeout=budget)
            return proc.returncode is not None
        return False
    deadline = time.monotonic() + budget
    while _group_alive():
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(0.1)
    return True


async def _await_shielded(coro: Any) -> Any:
    """Await a cleanup to completion even when the caller is cancelled, then re-raise.

    A cancellation arriving mid-escalation (SIGTERM sent, SIGKILL not yet reached) would
    otherwise hand the lifecycle lock back while the tree still holds its VRAM — and with
    the idle release disabled nothing comes back for it.

    Cancellations are absorbed in a loop rather than once: a caller that is cancelled
    again while the cleanup is finishing would otherwise cut the *recovery* await short,
    which is the same leak one step later.

    A cleanup that fails while the caller is cancelled is retrieved and logged, but the
    pending cancellation still wins: the caller gets ``CancelledError`` and cannot
    mistake a failed cleanup for permission to continue its own work. A caller that was
    not cancelled gets the cleanup's result or exception unchanged.
    """
    task = asyncio.create_task(coro)
    current = asyncio.current_task()
    interrupted = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            interrupted = True
            if current is not None:
                current.uncancel()
        except BaseException:
            # The shielded cleanup itself failed. If this caller was cancelled too,
            # retrieve and log the failure below and let the cancellation win; an
            # un-cancelled caller gets the original error from task.result().
            if not interrupted:
                raise
            break
    if interrupted:
        if task.cancelled():
            logger.error(
                "basalt: shielded cleanup was cancelled while the request was cancelled"
            )
        else:
            exc = task.exception()
            if exc is not None:
                logger.error(
                    "basalt: shielded cleanup failed while the request was cancelled: %s",
                    exc,
                    exc_info=(type(exc), exc, exc.__traceback__),
                )
        raise asyncio.CancelledError()
    return task.result()


async def _stop_tree(reason: str) -> bool:
    """Stop the owned tree and report whether its **group** is really gone.

    The escalation is deliberately shaped by the measurements: one ``SIGTERM``, then
    the full ``stop_timeout`` budget for a *cancelled start* to finish its load and
    release its own memory (the E7 window), then ``SIGKILL``. A second ``SIGTERM`` is
    not sent early — the supervisor documents ``Ctrl+C again to force``, and forcing
    during placement is exactly what the budget exists to avoid.

    Two things this must not get wrong, because both are silent VRAM leaks:

    * the launcher exiting is not the tree exiting — its engine child is what holds the
      memory, so the signal goes to the group even when the handle already ended;
    * a group that still exists after ``SIGKILL`` is a failed stop, never a release.
    """
    global _process, _capture_task, _ready, _pgid, _anchor_seen, _owns_engine
    if _process is None and _pgid is None:
        _ready = False
        _forget_launch_version()
        return True
    logger.info("basalt: stopping the engine (%s)", reason)
    _signal_group(signal.SIGTERM)
    if not await _wait_group_gone(stop_timeout()):
        logger.warning(
            "basalt: the tree outlived its %ss budget after SIGTERM — forcing",
            stop_timeout(),
        )
        _signal_group(signal.SIGKILL)
        if not await _wait_group_gone(kill_timeout()):
            raise BasaltLifecycleError(
                "basalt did not stop: its process group survived SIGKILL, so its "
                "VRAM is still held",
                code=CODE_STOP_FAILED,
            )
    proc, _process = _process, None
    if proc is not None and proc.returncode is None:
        # Reap the launcher so it does not linger as a zombie now that the group is
        # gone; a failure here cannot hold VRAM, so it is not worth raising.
        with contextlib.suppress(TimeoutError, asyncio.TimeoutError, ProcessLookupError):
            await asyncio.wait_for(proc.wait(), timeout=kill_timeout())
    if _capture_task is not None:
        _capture_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await _capture_task
        _capture_task = None
    _pgid = None
    _anchor_seen = False
    _ready = False
    _owns_engine = False
    _forget_launch_version()
    # Drop the dead tree's output as well: it is diagnostics for a human, and a KV line
    # left behind would read as evidence that whatever answers on the port next is ready.
    _tail.clear()
    return True


# ── exclusivity ──────────────────────────────────────────────────────


async def _refuse_if_strata_warm(deadline: float | None = None) -> None:
    """Refuse to start next to a warm Strata engine.

    Strata needs both cards; a basalt start would either fail to allocate or evict
    it. This is a *refusal*, not arbitration: the caller releases Strata explicitly,
    so the decision stays visible in one place instead of being taken by whichever
    engine was asked last.

    The readiness probe is bounded by the ensure's remaining budget when one is
    passed: a slow sibling probe must not outlive the wake deadline.
    """
    from . import strata as _strata

    if deadline is None:
        deadline = time.monotonic() + ready_timeout()
    try:
        snapshot = await asyncio.wait_for(
            _strata.status_strata(),
            timeout=max(0.0, deadline - time.monotonic()),
        )
    except TimeoutError as exc:
        raise BasaltLifecycleError(
            "could not determine whether a Strata engine is warm within the "
            "basalt wake budget; refusing to start next to it",
            code=CODE_NOT_READY,
        ) from exc
    if not snapshot.get("up"):
        return
    raise BasaltLifecycleError(
        "a Strata engine is serving and needs both cards; release it "
        "(POST /strata/release) before starting basalt",
        code=CODE_START_CONFLICT,
    )


async def _strata_eviction_needed(
    budget: AdmissionBudget, *, deadline: float | None = None
) -> bool:
    """Preflight: is a warm Strata in the way of this start?

    Nothing is touched here. ``False`` means "do not evict", and only two answers say
    it (they were the early-outs of the release this reserves):

    - basalt already serves: the caller asked for something that is already there,
      and evicting the other engine would cost production for a no-op;
    - the launch spec is invalid: a config error must not take the host's other
      engine down for a start that was never going to happen (the in-lock path
      raises the typed refusal).

    Everything else answers ``True``, including "strata is not up" (nothing to stop,
    and stopping an absent engine is a no-op) and every **inconclusive** probe: a
    spent admission allowance, an expired wake deadline (that one raises the typed
    not-ready above) or a Strata that cannot be reached all mean "cannot prove it is
    not in the way", and taking the reservations is what keeps the decision safe.

    The probes are bounded by **both** budgets: the admission allowance (their answer
    only decides which reservations to take, so they must not spend a caller's whole
    readiness window — review 12) and the readiness deadline (the start has to finish
    inside it). This runs with the reservations already taken, so a busy lock has
    already answered: reaching the probes means the admission succeeded.
    """
    from . import strata as _strata

    remaining = budget.remaining()
    if remaining is not None and remaining <= 0:
        # No allowance left to prove anything. Skipping the eviction here would answer a
        # warm Strata with the typed conflict, i.e. a 503 that no zero-budget retry can
        # ever get past — so assume the eviction may be needed and let the reservations
        # decide (they take no time when the locks are free, and stopping an engine that
        # is not there is a no-op).
        return True
    serving_deadline = deadline
    if remaining is not None:
        budget_deadline = time.monotonic() + remaining
        serving_deadline = (
            budget_deadline if deadline is None else min(deadline, budget_deadline)
        )
    try:
        if serving_deadline is not None:
            async with asyncio.timeout(
                max(0.0, serving_deadline - time.monotonic())
            ):
                serving = await _serving()
        else:
            serving = await _serving()
    except TimeoutError:
        # Inconclusive inside the allowance. Assume the eviction may be needed and let
        # the reservations decide: they answer the typed busy answer when a lock is held,
        # and a stop of an absent engine is a no-op. Raising here instead would answer
        # basalt_not_ready for a request that only ever needed a different lock (#90
        # review 13).
        return True
    except Exception:  # noqa: BLE001 — an unprovable probe must not block a start
        return False
    if serving:
        return False
    try:
        _validate_launch()
    except BasaltLifecycleError:
        return False
    # Refresh the allowance: the readiness probe above has already spent some of it, and
    # two slow probes must not add up to twice the caller's budget (#90 review 13).
    remaining = budget.remaining()
    if remaining is not None and remaining <= 0:
        return True
    strata_deadline = deadline
    if remaining is not None:
        allowance_deadline = time.monotonic() + remaining
        strata_deadline = (
            allowance_deadline
            if strata_deadline is None
            else min(strata_deadline, allowance_deadline)
        )
    try:
        if strata_deadline is None:
            snapshot = await _strata.status_strata()
        else:
            async with asyncio.timeout(
                max(0.0, strata_deadline - time.monotonic())
            ):
                snapshot = await _strata.status_strata()
    except TimeoutError:
        # Two budgets, two answers (caretaker#65 review 14): an expired *wake deadline*
        # means this start cannot finish at all, so say so instead of taking
        # reservations for it; a spent *admission allowance* only means the probe could
        # not prove anything, and then an eviction may be needed (round 7's rule).
        if deadline is not None and time.monotonic() >= deadline:
            raise BasaltLifecycleError(
                "basalt did not start: the Strata status probe outlived the "
                "wake deadline",
                code=CODE_NOT_READY,
            ) from None
        return True
    except _strata.StrataLifecycleError:
        # Unknowable at all: assume it may be needed rather than refuse a warm Strata
        # forever.
        return True
    return bool(snapshot.get("up"))



@contextlib.asynccontextmanager
async def _reserved_llama_unload(
    budget: AdmissionBudget,
) -> AsyncIterator[Callable[[], Awaitable[None]]]:
    """Reserve the llama unload and hand back a one-shot "unload now, then release".

    Taken BEFORE the strata stop (caretaker#65 review 5) so a llama lifecycle that
    stays busy past this request's budget refuses with the Strata engine still
    serving. What is reserved is the lock, not the stop: the unload itself runs
    later, under it, and the callable drops the reservation as soon as the unload is
    done — the long start must hold only ``_lock``. This context manager drops it
    again on the way out (idempotently), so a body that never reaches its unload
    cannot leak the lifecycle lock.
    """
    admission = _manager().admit_unload(wait_budget=budget.remaining())
    unload_now = await admission.__aenter__()
    released = False

    async def _release() -> None:
        nonlocal released
        if not released:
            released = True
            await admission.__aexit__(None, None, None)

    async def _unload() -> None:
        try:
            await unload_now()
        finally:
            await _release()

    try:
        yield _unload
    finally:
        await _release()


async def _unload_llama(
    budget: AdmissionBudget | None = None,
    *,
    unload: Callable[[], Awaitable[None]] | None = None,
) -> None:
    """Unload llama-server before a start: the overlap does not fit.

    ``budget`` is this ensure's request-scoped admission budget (caretaker#65):
    only what is LEFT of it goes to the llama lifecycle lock, because this
    module's own lock and the strata eviction have already spent part of the
    request's allowance. A model switch may hold that lock for minutes, and this
    start must answer "busy, retry" rather than queue past the caller's deadline.
    ``LifecycleBusyError`` is re-raised as itself — nothing was unloaded, so
    wrapping it into ``basalt_stop_failed`` would report a failure that did not
    happen.

    ``unload`` is a reservation already taken by ``_evicted_for_start`` (caretaker#65
    review 5): the destructive step then runs under it instead of asking the manager
    for the same non-reentrant lock again. Its failures map exactly like the
    manager's.
    """
    manager = _manager()
    try:
        if unload is not None:
            await unload()
        else:
            await manager.unload(
                wait_budget=None if budget is None else budget.remaining()
            )
    except LifecycleBusyError:
        raise
    except Exception as exc:
        raise BasaltLifecycleError(
            f"llama-server did not unload ({exc}) — refusing to start basalt next to it",
            code=CODE_STOP_FAILED,
        ) from exc


# ── public surface ───────────────────────────────────────────────────


def _snapshot(
    *, up: bool, ready: bool | None = None, model: str | None = None
) -> dict[str, Any]:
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
    try:
        resolved_url: str | None = base_url()
        config_error: str | None = None
    except BasaltLifecycleError as exc:
        # Basalt is an optional third engine: a host without its config must still be
        # able to ask /basalt/status *why* it is unusable, instead of getting a 500.
        resolved_url, config_error = None, str(exc)
    return {
        "up": bool(up),
        "ready": _ready if ready is None else ready,
        "owned": _owns_engine,
        "pid": pid,
        "model": model,
        "idle_seconds": idle,
        "idle_error": idle_error,
        "idle_remaining_seconds": (
            None
            if _last_use is None or idle is None or idle <= 0
            else max(0.0, idle - (time.monotonic() - _last_use))
        ),
        "base_url": resolved_url,
        "config_error": config_error,
        "binary": str(binary_path()),
        "config": str(config_path()),
        "tail": list(_tail)[-10:],
    }


async def status_basalt() -> dict[str, Any]:
    """Readiness plus the idle timer from a **live** probe, and the binary's own build.

    Reporting the cached ``_ready`` would keep saying "ready" after the engine crashed
    or began reporting a failure — which is exactly when an operator reads this route.

    ``version`` names the build behind the engine (caretaker#80) so a benchmark
    row can copy ``{engine, version}`` at generation time and stay interpretable
    across an upgrade: a running engine reports what it was launched with, a down
    engine what its next start would run, and an adopted one nothing (its build
    is as unknowable as its model, see :func:`_reported_version`). Only the down
    case spawns ``basalt --version``, so a healthy status read starts nothing.
    """
    # Reconcile before reporting: a crashed tree keeps its handle and its latched anchor,
    # and both would vouch for whatever answers on the port next.
    _reconcile_exited_tree()
    payload = await _models_payload()
    up = payload is not None
    snapshot = _snapshot(
        up=up,
        ready=_is_serving(payload),
        model=await _loaded_model(payload),
    )
    snapshot["version"] = await _reported_version(up=up)
    return snapshot


def _reconcile_exited_tree() -> None:
    """Forget an owned tree whose launcher exited and whose group is gone.

    A crash after a successful start leaves a dead handle behind. Treating that as
    "still starting" would refuse every later ensure until something else cleaned it
    up — and nothing else owns it. The group check keeps the dangerous case honest: if
    the group survives, the engine still holds VRAM and the stop path must run instead.
    """
    global _process, _owns_engine, _ready, _pgid, _anchor_seen
    if not _owns_engine or _process is None or _process.returncode is None:
        return
    if _group_alive():
        return
    logger.warning(
        "basalt: the engine exited on its own (code %s); dropping the handle",
        _process.returncode,
    )
    _process = None
    _pgid = None
    _anchor_seen = False
    _ready = False
    _owns_engine = False
    _forget_launch_version()
    # The output belongs to the tree that died: stop reading it and drop what it left,
    # or a buffered KV line would vouch for a replacement we did not start.
    global _capture_task
    if _capture_task is not None:
        _capture_task.cancel()
        _capture_task = None
    _tail.clear()


def _reassert_owned_tree(what: str, *, require_anchor: bool = False) -> None:
    """Revalidate the tree this ensure acted on after an awaited probe (caretaker#94 item 1).

    A probe awaits, and ``status_basalt()`` reconciles an exited owned tree without
    taking ``_lock``. The launcher can therefore exit — and a concurrent status read
    can drop its ownership and KV anchor — while a replacement engine answers on the
    port. A loaded listing from that replacement must never be switched or reported as
    this ensure's own success.

    Every ensure path that is about to switch a model or report a ready snapshot calls
    this after the awaited probe and before that decision. A live owned tree is
    ``_owns_engine`` with a launcher handle whose ``returncode`` is still ``None``; the
    reconcile rule runs first, so a launcher that exited with its group gone is dropped
    as the tree being gone. A launcher that exited while its group still survives is
    our own orphan, not a foreign engine, and keeps the E7 refusal
    (``basalt_start_conflict``). A tree that is no longer owned or live, while a probe
    has just observed an answer, is refused as ``basalt_foreign_engine``: it is never
    switched and its answer is never adopted. Callers invoke this only after a probe
    actually produced an answer; a probe with no answer reconciles and reports not
    ready (or returns ``None`` to the caller), never foreign.

    ``require_anchor`` additionally demands the KV half of :func:`_is_serving` (the
    latched anchor or a retained KV/weights line), for callers about to confirm or
    report serving. Its absence on our own live tree is a start conflict, matching how
    :func:`_owned_router_verdict` classifies an owned tree that is not the confirmed
    serving one. Recovery of an all-unloaded owned router does not pass it: that state
    is by definition not serving and may never have latched an anchor (caretaker#94
    item 3).
    """
    _reconcile_exited_tree()
    if _owns_engine and _process is not None:
        if _process.returncode is not None:
            raise BasaltLifecycleError(
                f"basalt {what}: the owned tree's launcher exited while its group "
                f"survived; refusing to treat it as the confirmed serving engine on "
                f"{base_url()}",
                code=CODE_START_CONFLICT,
            )
        if require_anchor and not _serving_evidence():
            raise BasaltLifecycleError(
                f"basalt {what}: the owned tree is running but its KV anchor is "
                f"gone; refusing to report it as serving on {base_url()}",
                code=CODE_START_CONFLICT,
            )
        return
    raise BasaltLifecycleError(
        f"basalt {what}: the tree this caretaker started is gone while a basalt "
        f"engine answered on {base_url()}; refusing to switch or adopt a foreign "
        "engine",
        code=CODE_FOREIGN_ENGINE,
    )


@contextlib.asynccontextmanager
async def _llama_unload_held(
    budget: AdmissionBudget,
    held: Callable[[], Awaitable[None]] | None,
) -> AsyncIterator[Callable[[], Awaitable[None]]]:
    """Yield the llama unload to run, every reservation already in place.

    The in-body orphan cleanup is the first destructive step of a start that has no
    Strata to evict, so the llama admission must be held before it too: a busy llama
    lifecycle then refuses with the tree untouched instead of returning ``409
    lifecycle_busy`` after an actual stop (caretaker#65 review 6).

    ``held`` is the reservation the strata eviction already took, or ``None`` for the
    plain path, where one is taken here — right before the cleanup and the unload.
    """
    if held is not None:
        yield held
        return

    async with _reserved_llama_unload(budget) as unload:
        yield unload


async def _bounded_probe(awaitable: Any, deadline: float | None, what: str) -> Any:
    """Await a probe, bounded by the ensure's remaining deadline when it has one.

    A probe that outlives the deadline is reported as ``basalt_not_ready`` — never as
    a conflict or a busy answer: nothing refused this request, the engine just could
    not be confirmed in time (the #92 deadline, kept alongside the #90 lock budget).
    """
    if deadline is None:
        return await awaitable
    try:
        return await asyncio.wait_for(
            awaitable, timeout=max(0.0, deadline - time.monotonic())
        )
    except TimeoutError as exc:
        raise BasaltLifecycleError(
            f"basalt {what} exceeded the ensure deadline", code=CODE_NOT_READY
        ) from exc


def _orphan_cleanup_due() -> bool:
    """True when this caretaker owns a launcher that exited but may still hold VRAM.

    The group check is deliberately not part of this: a surviving descendant can keep
    answering the port, and that is still ours to clean up — not a foreign engine.
    """
    return _owns_engine and _process is not None and _process.returncode is not None


async def _owned_router_verdict(deadline: float | None = None) -> bool | str | None:
    """Classify an owned, running basalt tree from one readiness/recovery look.

    ``None`` means this caretaker has no live owned tree (nothing to classify here).
    ``True`` means the tree is positively serving its model. The
    :data:`_RECOVERABLE_OWNED_ROUTER` sentinel means the router is reachable and every
    ``/v1/models`` entry positively reports ``unloaded``: it owns its VRAM with no
    model loaded, so the next ensure loads one through ``POST /v1/load`` on the same
    tree instead of refusing (caretaker#94 item 3). Every other state — unreachable,
    loading/starting/placing, an unreadable payload, or a readiness probe that ran out
    of deadline — raises ``basalt_start_conflict``: starting a second tree while ours
    may still be allocating is what E7 forbids.

    The serving probe stays the existing ``_serving()`` call (the preflight/probe
    seams tests and the spent-allowance path rely on); only when it says not-serving is
    the raw listing read once more for the all-unloaded observation, both bounded by
    the ensure deadline.

    Each awaited probe is revalidated before its answer is trusted (caretaker#94 item
    1): an answer while the original tree is gone/orphan refuses instead of being
    classified, and a probe with no answer re-reads the state and returns ``None`` when
    no live owned tree remains so the caller's port check or orphan cleanup decides.
    """
    if not (_owns_engine and _process is not None and _process.returncode is None):
        return None
    serving = False
    try:
        serving = await _bounded_probe(_serving(), deadline, "readiness probe")
    except BasaltLifecycleError:
        # Inconclusive: the deadline is gone, so treat it as not serving.
        serving = False
    if serving:
        # The probe awaited: the tree can have exited and a concurrent status read can
        # have dropped its ownership and anchor while a replacement answered. Confirm
        # the original tree still owns the serving predicate before claiming it does.
        _reassert_owned_tree("readiness probe", require_anchor=True)
        return True
    recoverable = False
    try:
        payload = await _bounded_probe(
            _models_payload(), deadline, "recovery probe"
        )
    except BasaltLifecycleError:
        payload = None
    if payload is not None:
        # An engine answered this listing probe; it must still be our owned tree.
        _reassert_owned_tree("recovery probe")
    else:
        # Nothing answered: re-read the state without claiming an answer. A tree that
        # exited and was reconciled away leaves no owned tree to classify (the caller
        # then runs its normal port check), and a living orphan group is handled by
        # the caller's orphan cleanup path.
        _reconcile_exited_tree()
        if not (_owns_engine and _process is not None and _process.returncode is None):
            return None
    recoverable = _all_models_unloaded(payload)
    if recoverable:
        return _RECOVERABLE_OWNED_ROUTER
    # We hold a tree that is not ready (still loading, or wedged). Starting a
    # second one is the one thing E7 says must never happen: that tree is at its
    # peak.
    raise BasaltLifecycleError(
        "this caretaker already owns a basalt tree that is not ready yet; "
        "wait for it or release it — starting a second engine now would compete "
        "with one that is still allocating",
        code=CODE_START_CONFLICT,
    )


async def _refuse_impossible_start(
    deadline: float | None = None,
) -> bool | str:
    """Refuse a start that cannot work, touching no other engine.

    Runs under ``_lock`` and before any admission: a launch spec that cannot work, a
    port somebody else serves, or a tree of ours that is not ready yet are all
    *persistent* refusals, and a busy llama lifecycle must not mask them behind
    ``409 lifecycle_busy`` nor cost the Strata engine an eviction for a start that was
    never going to happen (caretaker#65 review 8).

    The order is the body's own: an owned tree that is not ready is answered first, then
    a port somebody else serves (``basalt_foreign_engine`` is a better answer than the
    ``basalt_not_configured`` a broken launch spec would give), then the launch spec.
    The owned-unready check skips the orphan case on purpose — that tree is cleaned up
    behind its llama admission, and the post-cleanup guard in the caller refuses only if
    it survives.

    The orphan state is reconciled here, under the module lock, before it is classified
    (caretaker#93 item 1): a launcher that exited with its group already gone is no
    longer "orphan cleanup due", so the occupied-port probe runs and a foreign engine
    refuses *before* the caller reserves llama or stops a warm Strata engine. A launcher
    whose group still survives is left alone by the reconcile, keeps
    ``_orphan_cleanup_due()`` true, and the port refusal stays deferred for the cleanup
    path below.

    An owned tree that is *running* is probed before it is refused: the preflight that
    would normally have told us whether it serves is inconclusive when the allowance is
    spent (``CARETAKER_LIFECYCLE_WAIT_SECONDS=0`` and the documented "never queue"), and
    refusing a tree that is in fact serving its model as ``basalt_start_conflict`` is
    wrong (caretaker#65 review 15). The probe is bounded by the wake deadline, so a
    hanging ``/v1/models`` on our own tree can delay a busy answer up to that deadline
    — the trade-off the reviewer named. The same classification returns the recoverable
    sentinel for an owned router whose every entry is positively ``unloaded`` instead of
    refusing it (caretaker#94 item 3); only that positively observed state is
    recoverable, any loading/starting/unreachable/unreadable tree still raises.

    Returns ``True`` when an owned tree turned out to be serving after all: the caller
    must then answer idempotently and must NOT take the llama reservation or stop
    Strata (caretaker#65 review 17). Returns :data:`_RECOVERABLE_OWNED_ROUTER` when the
    owned tree is a reachable router with every model positively ``unloaded``: the
    caller must then load a model on that same tree (``POST /v1/load``) and likewise
    must NOT reserve llama, stop Strata or spawn a second tree (caretaker#94 item 3).
    ``False`` means "nothing here proves the engine is already serving or recoverable".
    """
    # Every caller holds the module lock: this reconciles module state below and must
    # not race a concurrent ensure or status path (caretaker#93 item 1, review round 2).
    # A plain runtime check, not an assert: ``python -O`` must not strip the lock guard
    # (review round 3).
    if not _lock.locked():
        raise RuntimeError("_refuse_impossible_start() must run under the basalt lock")
    _reconcile_exited_tree()
    verdict = await _owned_router_verdict(deadline)
    if verdict is not None:
        return verdict
    if not _orphan_cleanup_due() and await _bounded_probe(
        _port_answers(), deadline, "port probe"
    ):
        # Something answers but we did not start it: never adopt it (its model is
        # unprovable) and never kill it (it is not ours). Deferred when our own launcher
        # exited: its surviving descendants answer the port too, and calling that foreign
        # would keep the orphan resident forever — the cleanup runs first, behind its
        # admission, and asks again afterwards (caretaker#65 review 9).
        raise BasaltLifecycleError(
            "a basalt engine is already serving on "
            f"{base_url()} but this caretaker did not start it; refusing to adopt "
            "or replace a foreign engine",
            code=CODE_FOREIGN_ENGINE,
        )
    _validate_launch()
    return False


@contextlib.asynccontextmanager
async def _evicted_for_start(
    budget: AdmissionBudget,
    *,
    deadline: float | None = None,
    wake_budget: float | None = None,
) -> AsyncIterator[Callable[[], Awaitable[None]] | None]:
    """Run the caller's start with Strata's reservation taken and ``_lock`` held.

    Every refusable admission on the path is established before the first
    destructive step (caretaker#65 rounds 4 and 5), in the only order that cannot
    deadlock: ``strata lifecycle → basalt module lock → llama lifecycle`` — the
    direction strata's own ensure uses when it holds its lock, takes this module's
    and then unloads llama-server. Taking the llama reservation any earlier would
    invert the existing basalt-to-llama edge and close a cycle.

    Strata's reservation is taken on **every** start, before anything is probed or
    decided: a Strata that reports ``up: false`` may simply still be loading, and
    without the reservation this request would queue only on basalt's own lock and
    then start on the same two cards while Strata allocated them (caretaker#65
    review 14). The reservation is dropped as soon as the decision is made unless an
    eviction really follows.

    Yields the reserved llama unload for the body to run instead of calling the
    manager again (the lifecycle lock is not reentrant), or ``None`` when there was
    nothing to evict — that path keeps the bounded admission ``manager.unload`` takes
    right before its own destructive step.
    """
    from . import strata as _strata

    strata_admission = _strata.admit_release(budget.remaining())
    stop_strata = await strata_admission.__aenter__()
    strata_open = True

    async def _close_strata() -> None:
        nonlocal strata_open
        if strata_open:
            strata_open = False
            await strata_admission.__aexit__(None, None, None)

    try:
        # Bounded, and before anything is destroyed: a busy module lock must refuse
        # with Strata still serving.
        await budget.acquire(
            _lock,
            holder="another basalt lifecycle operation",
            lock_label="basalt lifecycle lock",
        )
    except BaseException:
        await _close_strata()
        raise
    try:
        if not await _strata_eviction_needed(budget, deadline=deadline):
            # Nothing to evict. The reservation made sure no Strata start slipped in,
            # and the body's fast path (and its persistent refusals) answer from here.
            await _close_strata()
            yield None
            return
        # The re-check is a probe like the preflight's: bounded by what is left of the
        # admission allowance (min with the readiness deadline) and skipped once it is
        # spent — an inconclusive answer means "let the ordered reservations decide",
        # never "raise basalt_not_ready" (caretaker#65 reviews 12 and 13).
        remaining = budget.remaining()
        serving_now = False
        if remaining is None or remaining > 0:
            # Both bounds are optional and independent: no wake deadline means only the
            # allowance bounds the probe, and no allowance means only the deadline does.
            # ``min(None, float)`` raised a TypeError for a caller that passed only the
            # budget (caretaker#65 review 16); the sibling preflight guards the same way.
            probe_deadline = deadline
            if remaining is not None:
                allowance_deadline = time.monotonic() + remaining
                probe_deadline = (
                    allowance_deadline
                    if probe_deadline is None
                    else min(probe_deadline, allowance_deadline)
                )
            try:
                serving_now = await _bounded_probe(
                    _serving(), probe_deadline, "readiness probe"
                )
            except BasaltLifecycleError:
                serving_now = False
        if serving_now:
            # An earlier ensure finished starting while this request queued for the
            # lock: the eviction is moot and the body's fast path answers it. Stopping
            # Strata and reserving llama here would cost an engine — or refuse an
            # already-ready one — for a start that is not needed (caretaker#65 review 6).
            await _close_strata()
            yield None
            return
        # Last look at the clock before the only destructive step in this frame: a
        # start that cannot finish must leave Strata serving rather than stop it and
        # then fail on its own deadline (caretaker#65 review 14). It comes before the
        # persistent refusals on purpose: with an expired deadline nothing about this
        # request can be decided any more, and refusing it as a conflict would blame a
        # tree that may be serving perfectly well.
        _require_start_budget(deadline, wake_budget, step="the Strata stop")
        # Persistent refusals before any admission and before the stop: an impossible
        # start must not evict Strata, and `busy` must not hide it. ``True`` means our
        # own tree serves after all — the spent-allowance path can only learn that here —
        # and the recoverable sentinel means our own reachable router rests with every
        # model `unloaded`; in both cases the reservations and the stop are skipped
        # entirely and the body answers idempotently or loads a model on that tree
        # (caretaker#65 review 17, caretaker#94 item 3).
        verdict = await _refuse_impossible_start(deadline)
        if verdict is True or verdict == _RECOVERABLE_OWNED_ROUTER:
            await _close_strata()
            yield None
            return
        # The llama admission is the last refusable one, so it comes last — and still
        # BEFORE the stop, which is the first destructive step.
        async with _reserved_llama_unload(budget) as unload:
            try:
                # Shielded on this side: the stop has begun, and a caller cancellation
                # must not hand the reservation back while the engine is still draining
                # (#92's protection, now applied to the reservation basalt takes).
                await _await_shielded(stop_strata())
            except _strata.StrataLifecycleError as exc:
                # A strata that will not release is the in-lock refusal's problem: it
                # answers with the typed conflict instead of guessing a second message.
                # It is logged because this frame is the only place that knows the stop
                # was attempted and failed (caretaker#92 kept that evidence).
                logger.warning("basalt: the Strata stop failed: %s", exc)
            finally:
                # The start does not need Strata's lock; a 240 s start must not hold it.
                await _close_strata()
            yield unload
    finally:
        try:
            await _close_strata()  # no-op when the stop already dropped it
        finally:
            _lock.release()


def _require_start_budget(
    deadline: float | None, budget: float | None, *, step: str = "the spawn"
) -> None:
    """Refuse before a destructive step when preparation spent the wake budget."""
    if deadline is None or time.monotonic() < deadline:
        return
    window = "" if budget is None else f" within {budget:g}s"
    raise BasaltLifecycleError(
        f"basalt did not start{window}: the wake budget was exhausted before {step}",
        code=CODE_NOT_READY,
    )


async def ensure_basalt(
    model: str | None = None, *, wait_budget: float | None = None
) -> dict[str, Any]:
    """Start the engine if it is not serving, or switch it to ``model``; idempotent.

    Serialised by a module lock so two concurrent callers cannot both spawn a tree —
    the failure mode that leaves one orphaned group holding the VRAM.

    ``wait_budget`` is the whole admission allowance of this request
    (caretaker#65), and **one** budget covers every lock it must take: strata's
    (the eviction in front of the start), this module's own, and the llama
    lifecycle lock. A queued request therefore waits its budget in total, never
    a fresh budget per stage. Lock waits that outlive it raise
    :class:`~caretaker.manager_llamacpp.LifecycleBusyError`, which escapes
    unwrapped (a busy answer, not a start failure) and which the route turns into
    ``409 lifecycle_busy`` with ``Retry-After``. ``None`` keeps the historical
    unbounded wait for callers without a client deadline.

    ``model`` may carry a ``@basalt`` engine suffix; it is normalised before the
    engine's aliases are compared. When the engine already serves another model the
    switch goes through the engine's own ``POST /v1/load`` and waits for the requested
    model to be the loaded one, bounded by the ensure's shared deadline
    (``CARETAKER_BASALT_READY_TIMEOUT`` from entry). The same model (or no model) is a
    no-op.

    A requested alias that is not one of the config's ``models[].alias`` entries is
    refused with ``basalt_unknown_model`` before any probe, eviction, llama unload or
    spawn, so a misspelled model cannot cost the host its previously serving engine.

    An owned tree that is alive and reachable while ``/v1/models`` reports every entry
    positively ``unloaded`` (the state a failed warm ``POST /v1/load`` leaves behind)
    is loaded on that same router through its own ``POST /v1/load`` instead of being
    refused as ``basalt_start_conflict``: no second spawn, no llama unload and no
    Strata eviction (caretaker#94 item 3). With ``model`` given that alias is loaded;
    with no ``model`` only a config declaring exactly one alias is loaded, and several
    (or zero) aliases keep the typed start conflict because there is no unambiguous
    choice. Any other owned-tree state (unreachable, loading/starting, unreadable
    payload) keeps the ``basalt_start_conflict`` refusal.
    """
    global _owns_engine, _last_use, _ready, _process, _capture_task
    global _pgid, _anchor_seen, _launch_version, _launch_version_known
    # The single ensure deadline bounds every probe, the switch and the readiness wait
    # (#92), while the AdmissionBudget bounds every lock wait (#90). They are different
    # quantities on purpose: a probe that answers slowly must not spend another
    # request's lock allowance, and a lock wait must not extend the start's deadline.
    budget_seconds = ready_timeout()
    deadline = time.monotonic() + budget_seconds
    target = _normalise_model(model)
    if target is not None:
        aliases = _configured_aliases()
        if target not in aliases:
            detail = (
                "configured aliases: " + ", ".join(sorted(aliases))
                if aliases
                else "no aliases are configured"
            )
            raise BasaltLifecycleError(
                f"basalt model {target!r} is not configured; {detail}",
                code=CODE_UNKNOWN_MODEL,
            )
    budget = AdmissionBudget(wait_budget, operation="ensure_basalt")
    # Both admissions come first (strata's lock, then this module's — the only order
    # that cannot deadlock), because the strata eviction is destructive.
    async with _evicted_for_start(
        budget, deadline=deadline, wake_budget=budget_seconds
    ) as reserved_unload:
        # Reconcile *before* the readiness branch: a dead tree whose group is gone must
        # not lend its ownership, and its latched anchor must not vouch for whatever
        # answers on the port next.
        _reconcile_exited_tree()
        try:
            serving = await asyncio.wait_for(
                _serving(), timeout=max(0.0, deadline - time.monotonic())
            )
        except TimeoutError as exc:
            raise BasaltLifecycleError(
                f"basalt readiness probe exceeded the {budget_seconds:g}s budget",
                code=CODE_NOT_READY,
            ) from exc
        if serving:
            if not _owns_engine:
                # Serving, but we hold no handle: its model cannot be proven and it is
                # not ours to keep, claim or kill.
                raise BasaltLifecycleError(
                    "a basalt engine is already serving on "
                    f"{base_url()} but this caretaker did not start it; refusing to "
                    "adopt or replace a foreign engine",
                    code=CODE_FOREIGN_ENGINE,
                )
            return await _serve_idempotently(target, deadline, budget_seconds)

        # Two destructive steps may follow (an orphan cleanup, then the llama unload),
        # and both run under the llama admission — but it is taken lazily: only when a
        # cleanup really is due, or just before the unload itself. A busy llama lock then
        # cannot mask a persistent refusal (a launch config error, an occupied port, an
        # owned unready tree), and a no-op request does not hold the lock at all.
        # Both readiness shortcuts in _evicted_for_start can have skipped the preflight,
        # and this body can become not-serving after the reconciliation: ask again here,
        # still before anything destructive, so a state change cannot unload llama or
        # spawn for a start that is impossible right now (caretaker#65 review 10). The
        # port refusal stays deferred when our own orphan is due, exactly as in the
        # preflight. ``True`` means the owned engine serves after all; the recoverable
        # sentinel means it is a reachable router with every model `unloaded` — in
        # both cases nobody may unload llama, stop Strata or start a second tree
        # (caretaker#94 item 3 routes the latter into a `/v1/load` on that router).
        verdict = await _refuse_impossible_start(deadline)
        if verdict is True:
            return await _serve_idempotently(target, deadline, budget_seconds)
        if verdict == _RECOVERABLE_OWNED_ROUTER:
            return await _recover_owned_router(target, deadline, budget_seconds)
        async with contextlib.AsyncExitStack() as exits:
            unload = reserved_unload
            orphan = _orphan_cleanup_due()
            if orphan:
                unload = await exits.enter_async_context(
                    _llama_unload_held(budget, reserved_unload)
                )
                # The launcher ended but its group survives: a descendant is holding
                # VRAM with nobody left to reap it. Clean that up instead of refusing
                # forever.
                await _await_shielded(
                    _stop_tree("launcher exited while its engine survived")
                )

            if _owns_engine and _process is not None:
                # The post-cleanup guard: the orphan case above must leave no owned tree
                # behind, and one that is still running refuses the start (E7). The other
                # persistent refusals ran under `_lock` before any admission. Classify
                # the tree the same way as the refusal above so an owned router that
                # still turned out to serve, or to rest with every model `unloaded`, is
                # answered or recovered instead of refused (caretaker#94 item 3).
                verdict = await _owned_router_verdict(deadline)
                if verdict is True:
                    return await _serve_idempotently(target, deadline, budget_seconds)
                if verdict == _RECOVERABLE_OWNED_ROUTER:
                    return await _recover_owned_router(
                        target, deadline, budget_seconds
                    )
                raise BasaltLifecycleError(
                    "this caretaker already owns a basalt tree that is not ready yet; "
                    "wait for it or release it — starting a second engine now would compete "
                    "with one that is still allocating",
                    code=CODE_START_CONFLICT,
                )

            # The preflight could not call the port foreign while our own orphan was still
            # resident; with the cleanup done, the persistent refusals get their normal
            # order and answer it now.
            if orphan:
                verdict = await _refuse_impossible_start(deadline)
                if verdict is True:
                    return await _serve_idempotently(
                        target, deadline, budget_seconds
                    )
                if verdict == _RECOVERABLE_OWNED_ROUTER:
                    return await _recover_owned_router(
                        target, deadline, budget_seconds
                    )

            await _refuse_if_strata_warm(deadline)
            if unload is None:
                unload = await exits.enter_async_context(
                    _llama_unload_held(budget, reserved_unload)
                )
            await _unload_llama(budget, unload=unload)

        _require_start_budget(deadline, budget_seconds, step="the spawn")

        # Which build this start runs is decided now, before the spawn: the readiness
        # wait below can take minutes, and an upgrade landing in it must not be frozen
        # onto the process that is already starting.
        launch_version = await _launch_identity()
        _require_start_budget(deadline, budget_seconds, step="the spawn")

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
        _launch_version = launch_version
        _launch_version_known = True
        _ready = False
        # start_new_session makes the launcher the process-group leader, so its pid *is*
        # the group id we signal later — including after the launcher itself has exited.
        _pgid = proc.pid
        _anchor_seen = False
        if proc.stdout is not None:
            _capture_task = asyncio.create_task(
                _capture_output(proc.stdout, proc), name="basalt-output"
            )

        try:
            became_ready = await _wait_until_ready(
                max(0.0, deadline - time.monotonic())
            )
        except asyncio.CancelledError:
            # A cancelled ensure must not leave an owned tree behind: no caller is left
            # to release it, and the idle watcher only ages a tree that saw an ensure.
            # Shield the cleanup so the cancellation cannot cut it off half-way.
            with contextlib.suppress(Exception):
                await _await_shielded(_stop_tree("ensure was cancelled"))
            raise

        if became_ready:
            try:
                loaded = await _select_model(target, deadline, budget_seconds)
            except asyncio.CancelledError:
                # A cancelled ensure must not leave the newly spawned tree behind,
                # whether it was still waiting for readiness or already selecting
                # the requested model. Shield the cleanup so cancellation cannot
                # cut it off half-way, then re-raise the cancellation.
                with contextlib.suppress(Exception):
                    await _await_shielded(
                        _stop_tree("ensure was cancelled during model selection")
                    )
                raise
            except Exception as exc:
                # The default model became ready but selecting or loading the
                # requested one failed (or timed out). The tree is owned and has no
                # idle clock yet, so it would hold its VRAM forever: stop it before
                # re-raising the original error. A stop that itself fails is the
                # more important report — its VRAM is still held.
                try:
                    await _await_shielded(
                        _stop_tree("cold-start model selection failed")
                    )
                except BasaltLifecycleError as stop_exc:
                    raise BasaltLifecycleError(
                        f"{exc}; the newly started tree could not be stopped "
                        f"({stop_exc}) — its VRAM is still held",
                        code=CODE_STOP_FAILED,
                    ) from stop_exc
                raise
            # ``_select_model`` awaited probes; the newly started tree must still be
            # the live owned serving engine before the ready snapshot is reported
            # (caretaker#94 item 1).
            _reassert_owned_tree("cold-start model selection", require_anchor=True)
            _last_use = time.monotonic()
            _ready = True
            logger.info("basalt: ready on %s (%s)", base_url(), loaded or "unknown model")
            return {"ok": True, **_snapshot(up=True, model=loaded)}

        # A start that never becomes ready must not leave a tree behind: stop what we
        # spawned, then report the failure with the last output lines as evidence.
        detail = " | ".join(list(_tail)[-3:]) or "no output"
        try:
            await _await_shielded(_stop_tree("start did not become ready"))
        except BasaltLifecycleError as exc:
            # The cleanup is the part the caller needs to hear about: the tree is still
            # owned and still holding VRAM, so reporting "not ready" alone would hide
            # the leak behind a milder error. `_last_use` is unset on this path, so the
            # idle watcher will not retry either.
            raise BasaltLifecycleError(
                f"basalt did not become ready within {budget_seconds:g}s and could not "
                f"be stopped ({exc}) — its VRAM is still held; last output: {detail}",
                code=CODE_STOP_FAILED,
            ) from exc
        raise BasaltLifecycleError(
            f"basalt did not become ready within {budget_seconds:g}s; "
            f"last output: {detail}",
            code=CODE_NOT_READY,
        )


async def _serve_idempotently(
    target: str | None, deadline: float, budget_seconds: float
) -> dict[str, Any]:
    """Answer an ensure that found the engine already serving (switching if asked).

    One implementation for the three ways to discover it: the body's own readiness
    probe, an owned tree the persistent refusals probed, and (through them) the
    spent-allowance path. The idle clock is refreshed both before and after the model
    selection: a switch can take a minute, and a watcher already waiting for the lock
    would otherwise release the freshly ensured model as soon as this returns.
    """
    global _last_use, _ready
    # An awaited serving probe has already run: revalidate ownership and the full
    # serving predicate before this path switches or reports the engine as ours
    # (caretaker#94 item 1).
    _reassert_owned_tree("idempotent serve", require_anchor=True)
    _last_use = time.monotonic()
    loaded = await _select_model(target, deadline, budget_seconds)
    _reassert_owned_tree("idempotent serve", require_anchor=True)
    _last_use = time.monotonic()
    _ready = True
    return {"ok": True, **_snapshot(up=True, model=loaded)}


async def _recover_owned_router(
    target: str | None, deadline: float, budget_seconds: float
) -> dict[str, Any]:
    """Load a model on an owned router whose every listing entry is ``unloaded``.

    The tree is already running and holds its VRAM, so the recovery is one
    ``POST /v1/load`` on that same router: no spawn, no llama unload and no Strata
    eviction (caretaker#94 item 3). The requested alias is loaded through
    :func:`_switch_model`, which waits for the router to report it loaded, and the
    final readiness probe is the same confirmation :func:`_select_model` uses after a
    switch. A failed or timed-out load raises the existing typed codes and leaves the
    router owned and alive for the next ensure to retry.

    With no requested alias only a config that declares exactly one alias is
    unambiguous enough to load that alias; zero or several configured aliases keep the
    ``basalt_start_conflict`` refusal rather than inventing a model choice.
    """
    global _last_use, _ready
    model = target
    if model is None:
        aliases = _configured_aliases()
        if len(aliases) != 1:
            configured = ", ".join(sorted(aliases)) if aliases else "no aliases"
            raise BasaltLifecycleError(
                "this caretaker owns a basalt router that is up with no model "
                "loaded; request a model to load or release the router — "
                f"refusing to choose among configured aliases ({configured})",
                code=CODE_START_CONFLICT,
            )
        model = next(iter(aliases))
    # The all-unloaded verdict came from awaited probes: revalidate the tree before
    # sending ``/v1/load``, so a replacement engine is never switched (caretaker#94
    # item 1). A router resting with every model ``unloaded`` is by definition not
    # serving, and an owned live one may never have latched a KV anchor (an initial
    # warm load that failed before the cold-start stop also failed), so recovery does
    # not demand the anchor: it would block the recovery caretaker#94 item 3 exists
    # for. The serving path keeps its anchor gate in ``_select_model``.
    _reassert_owned_tree("owned router recovery")
    _last_use = time.monotonic()
    await _switch_model(model, deadline=deadline, require_anchor=False)
    _reassert_owned_tree("owned router recovery")
    loaded = await _confirm_switched_model(
        model, deadline, budget_seconds, require_anchor=False
    )
    _reassert_owned_tree("owned router recovery")
    _last_use = time.monotonic()
    _ready = True
    logger.info("basalt: loaded %s on the owned router (%s)", loaded, base_url())
    return {"ok": True, **_snapshot(up=True, model=loaded)}


async def _confirm_switched_model(
    target: str,
    deadline: float,
    budget_seconds: float,
    *,
    require_anchor: bool = True,
) -> str:
    """Confirm the requested alias is the loaded, ready one before the deadline.

    ``require_anchor`` is the serving-path KV gate; recovery of an owned router that
    never latched a KV anchor passes ``False`` (caretaker#94 items 1 and 3).
    """
    final_loaded, final_ready = await _bounded_model_probe(deadline)
    if time.monotonic() >= deadline:
        raise BasaltLifecycleError(
            f"basalt reported a loaded model only after the {budget_seconds:g}s "
            "budget expired",
            code=CODE_NOT_READY,
        )
    if not final_ready:
        raise BasaltLifecycleError(
            f"basalt is no longer serving within the {budget_seconds:g}s budget: "
            "the final model probe reported an unloaded or unreachable engine",
            code=CODE_NOT_READY,
        )
    if final_loaded is not None and final_loaded != target:
        raise BasaltLifecycleError(
            f"basalt did not report model {target!r} after the switch "
            f"(engine reports {final_loaded!r})",
            code=CODE_NOT_READY,
        )
    # The final probe awaited and reports success. When it named no model id (a ready
    # listing without one), the answer carries no model identity evidence, so a tree
    # that exited during that probe is "not ready", not a foreign engine
    # (caretaker#94 item 1 review round 2). A named model came from an answered probe:
    # if the tree is gone then, it is refused as foreign by the revalidation below.
    if final_loaded is None:
        _reconcile_exited_tree()
        if not (
            _owns_engine and _process is not None and _process.returncode is None
        ):
            raise BasaltLifecycleError(
                "basalt: the owned tree exited before the switch was confirmed",
                code=CODE_NOT_READY,
            )
    _reassert_owned_tree(
        "post-switch confirmation", require_anchor=require_anchor
    )
    return final_loaded if final_loaded is not None else target


async def _select_model(
    target: str | None, deadline: float, budget_seconds: float
) -> str | None:
    """Probe the loaded model and, when it differs, switch to ``target``; return it.

    Shared by the already-serving path and the freshly-ready path so both use one
    deadline and one probe/switch/verify sequence (#92). The deadline checks stay
    explicit rather than folded into a single ``wait_for``: a probe that answered
    *after* the deadline must not be accepted as timely.
    """
    loaded, ready = await _bounded_model_probe(deadline)
    if time.monotonic() >= deadline:
        raise BasaltLifecycleError(
            f"basalt reported a loaded model only after the {budget_seconds:g}s "
            "budget expired",
            code=CODE_NOT_READY,
        )
    if not ready:
        raise BasaltLifecycleError(
            f"basalt is no longer serving within the {budget_seconds:g}s budget: "
            "the final model probe reported an unloaded or unreachable engine",
            code=CODE_NOT_READY,
        )
    # The probe awaited and reports a ready model: the owned tree can have exited and
    # a concurrent status read can have dropped its ownership while a replacement
    # answered. Revalidate ownership and the full serving predicate before deciding to
    # switch that engine or report its model as ours (caretaker#94 item 1).
    _reassert_owned_tree("model probe", require_anchor=True)
    if target is None or loaded == target:
        return loaded if loaded is not None else target
    await _switch_model(target, deadline=deadline, require_anchor=True)
    return await _confirm_switched_model(
        target, deadline, budget_seconds, require_anchor=True
    )


async def _wait_until_ready(timeout: float | None = None) -> bool:
    """Poll until the engine is serving, the tree exits, or the budget runs out.

    ``timeout`` is the remaining slice of the ensure's shared deadline; omitting it
    keeps the historical fresh ``ready_timeout()`` for direct callers. Both the
    readiness probe and the poll sleep stay inside the deadline so startup cannot
    run past the budget only to stop the engine once the probe returns.
    """
    budget = ready_timeout() if timeout is None else max(0.0, timeout)
    deadline = time.monotonic() + budget
    while time.monotonic() < deadline:
        proc = _process
        if proc is not None and proc.returncode is not None:
            # It died while starting (bad config, OOM, missing model): no point in
            # waiting out the rest of the budget.
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        try:
            serving = await asyncio.wait_for(_serving(), timeout=remaining)
        except TimeoutError:
            return False
        if serving and time.monotonic() < deadline:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        await asyncio.sleep(min(0.5, remaining))
    return False


@contextlib.asynccontextmanager
async def admit_release(
    wait_budget: float | None = None,
) -> AsyncIterator[Callable[[], Awaitable[dict[str, Any]]]]:
    """Reserve the release of the engine, then hand the release itself back.

    Split out of :func:`release_basalt` for the cross-engine eviction
    (caretaker#65): ``strata`` must establish this admission **before** it
    unloads llama-server, because both evictions are destructive and a busy
    basalt must not turn into a refusal that has already cost the host its chat
    engine. The caller runs the returned callable after its own destructive step
    — inside the reservation, where it cannot be refused any more.

    ``wait_budget`` bounds the wait for the module lock; past it the admission
    raises :class:`~caretaker.manager_llamacpp.LifecycleBusyError` and nothing
    has been attempted. ``None`` keeps the historical unbounded wait.
    """
    async with AdmissionBudget(wait_budget, operation="release_basalt").hold(
        _lock,
        holder="another basalt lifecycle operation",
        lock_label="basalt lifecycle lock",
    ):

        async def _release() -> dict[str, Any]:
            """Stop the engine now; the module lock is held by ``admit_release``."""
            return await _await_shielded(_release_locked())

        yield _release


async def release_basalt(*, wait_budget: float | None = None) -> dict[str, Any]:
    """Stop the engine this caretaker owns; refuse to touch a foreign one.

    The stop runs as a shielded task and is waited for even when the *caller* is
    cancelled. A half-finished escalation (SIGTERM sent, SIGKILL never reached) would
    hand the lock back while a wedged engine still holds its VRAM, and with the idle
    release disabled nothing would ever come back for it.

    ``wait_budget`` bounds the wait for the module lock (caretaker#65); past it the
    release raises
    :class:`~caretaker.manager_llamacpp.LifecycleBusyError` instead of queueing.
    ``None`` (the release route, the idle watcher, the Comfy eviction hook) keeps the
    historical wait. A caller that has its own destructive step to run first uses
    :func:`admit_release` directly.
    """
    async with admit_release(wait_budget) as release:
        return await release()


async def _release_if_idle() -> dict[str, Any] | None:
    """Release only if the engine is *still* idle once the lock is held.

    The watcher decides from a snapshot taken without the lock, and an ensure can
    refresh the clock while that decision waits to be acted on. Without this re-check
    the queued release tears down an engine a caller has just asked for — a fresh start
    killed by a stale timer.
    """
    async with _lock:
        if not _owns_engine or _process is None or _last_use is None:
            return None
        idle = idle_seconds()
        if idle <= 0 or (time.monotonic() - _last_use) <= idle:
            return None
        return await _release_locked()


async def _release_locked() -> dict[str, Any]:
    """The release itself; the caller holds the lifecycle lock."""
    global _owns_engine, _last_use
    # A dead handle must not send a release down the owned path: with a replacement on
    # the port that would report a stop failure for an engine we never owned.
    _reconcile_exited_tree()
    if not _owns_engine or _process is None:
        if await _port_answers():
            raise BasaltLifecycleError(
                "a basalt engine is serving on "
                f"{base_url()} but this caretaker has no handle on it (started by "
                "hand or by a predecessor); its VRAM was not released",
                code=CODE_FOREIGN_ENGINE,
            )
        # Nothing running and nothing owned: an idempotent success.
        return {"ok": True, **_snapshot(up=False, model=None)}
    await _stop_tree("release requested")
    if await _port_answers():
        raise BasaltLifecycleError(
            "basalt still answers after the stop — the port is served by "
            "something this caretaker cannot see",
            code=CODE_STOP_FAILED,
        )
    _owns_engine = False
    _last_use = None
    return {"ok": True, **_snapshot(up=False, model=None)}


# ── idle watcher + shutdown ──────────────────────────────────────────


def _watch_interval(idle: float) -> float:
    """Tick often enough to honour the budget, rarely enough to be free."""
    if idle <= 0:
        return 30.0
    return max(1.0, min(30.0, idle / 4.0))


def _idle_expired(idle: float) -> bool:
    """Whether the owned engine has been unused past its budget.

    A *snapshot*, never the decision: the release re-checks under the lock, because by
    the time this answer is acted on an ensure may have reset the clock.
    """
    return (
        idle > 0
        and _owns_engine
        and _last_use is not None
        and (time.monotonic() - _last_use) > idle
    )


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
            # The decision is a snapshot taken outside the lock; an ensure may have
            # refreshed the clock while this tick waited for it, so the re-check happens
            # inside _release_if_idle, under the stop's own lock.
            if _idle_expired(idle) and await _release_if_idle() is not None:
                logger.info("basalt: released after %ss without an ensure", idle)
        except BasaltLifecycleError as exc:
            if exc.code not in warned:
                warned.add(exc.code)
                logger.warning("basalt idle watcher: %s", exc)
        except asyncio.CancelledError:
            raise
        except Exception:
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
    # Deliberately not resolving the budget here: a bad value belongs in the watcher's
    # own warning and in /basalt/status. Raising while logging would turn an optional
    # third engine's misconfiguration into a failed caretaker startup, taking the other
    # two engines down with it.
    logger.info("basalt lifecycle armed")


async def shutdown_async() -> None:
    """Cancel the watcher, then drain an engine this caretaker started.

    The watcher goes first so a release it is running cannot race the drain. A
    shutdown must never be blocked by an engine that will not stop: the drain is
    bounded and its failure is logged, not raised.
    """
    global _watcher_task, _owns_engine, _last_use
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
