"""Control API for caretaker.

FastAPI app exposing the thin control contract to the gateway:
``GET /status``, ``POST /ensure {model}``, ``POST /unload``. Every control call
requires ``Authorization: Bearer ${CARETAKER_KEY}`` read from the environment
(never committed).

Error responses carry machine-readable bodies at the top level (no ``detail``
wrapper), e.g. ``{"error": "model_not_found", "message": "..."}``, so the
gateway's repair logic can branch on ``error`` directly. A 200 from
``POST /ensure`` means the backend was **verified** (via llama-server
``GET /props``) to serve the requested model; when verification fails even
after one bounded retry, ``/ensure`` returns ``503
{"error": "model_mismatch", "expected": ..., "actual": ..., "model": ...}``
and never reports success (2026-09-01 false-positive incident). A model whose
catalog entry belongs to another engine (a flat ``kind: strata`` entry, or an
``engines`` entry whose default is strata) is refused with ``409
{"error": "model_engine_not_served", "message": ..., "model": ..., "engine":
..., "serve_route": "/strata/ensure"}``: this route drives the llama engine
only, and the other engine surface serves its own models.

A llama start whose readiness wait expires without a crash is answered ``503
{"error": "model_wake_timeout", "message": ..., "crash_details": null}`` —
distinct from ``model_load_failed`` (with ``crash_details``) so the client can
retry a slow wake instead of reporting a broken engine (caretaker#226).

A concurrent ensure does not queue behind another lifecycle operation without a
bound. The llama lifecycle lock serialises model switches and unloads, and a
switch may take minutes; an ensure that would have to wait longer than its budget
(``CARETAKER_LIFECYCLE_WAIT_SECONDS``, default 2 s — shorter than a caller's
control timeout on purpose, ``0`` = never queue) is
answered ``409 {"error": "lifecycle_busy", "message": ..., "holder": ...,
"retry_after_seconds": N}`` with a ``Retry-After`` header naming the operation in
flight — never an unbounded wait, and never a 200 (caretaker#65). The same answer
applies to ``/strata/ensure`` and ``/basalt/ensure``, whose cold start unloads
llama-server first and therefore waits on the same lock.

App activity leases (caretaker#108 slice 3a): ``GET /apps/status`` reports the
monitor plus each app's in-memory lease and observer state, and
``POST /apps/<id>/touch`` renews a lease explicitly. Every ensure path
(``/ensure``, ``/strata/ensure``, ``/basalt/ensure``, ``/comfy/ensure``) first
checks active app leases. If any app is active the ensure is refused by default
with ``409 {"error": "gpu_busy_app_active", "message": ..., "blocking_apps":
[...], "caller_action": ..., "retry_after_seconds": N}`` plus a ``Retry-After``
header, before any lifecycle action or lock is taken. A caller may opt into a
bounded wait with the uniform ``wait_for_app_lease_seconds`` query parameter
(invalid/non-finite/negative -> 400 ``invalid_wait_for_app_lease_seconds``),
capped by ``CARETAKER_APPS_ACTIVE_WAIT_SECONDS`` (default 0 = refuse
immediately) and by the remaining lease TTL. No app is ever evicted or stopped.
"""

from __future__ import annotations

import hmac
import logging
import math
import os
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse

from . import apps as _apps
from . import basalt as _basalt
from . import comfy as _comfy
from . import strata as _strata
from .manager_llamacpp import (
    DEFAULT_WATCHDOG_INITIAL_BACKOFF,
    DEFAULT_WATCHDOG_INTERVAL,
    DEFAULT_WATCHDOG_MAX_BACKOFF,
    Caretaker,
    LifecycleBusyError,
    LlamaLaunchConfigError,
    ModelLoadError,
    ModelMismatchError,
    ModelWakeTimeout,
    StrataEngineConflictError,
    UnsupportedModelEngineError,
)
from .stt import ensure_stt as _stt_ensure
from .stt import init as _stt_init
from .stt import release_stt as _stt_release
from .stt import stt_status as _stt_status
from .tts import ensure_tts as _tts_ensure
from .tts import init as _tts_init
from .tts import release_tts as _tts_release
from .tts import tts_status as _tts_status
from .vram import VramLimitExceededError

CARETAKER_KEY_ENV = "CARETAKER_KEY"

logger = logging.getLogger(__name__)

#: Admission budget for an ensure that arrives while a lifecycle operation runs.
#: A policy number rather than a deployment constant, and deliberately *shorter*
#: than the 5 s control timeout every caller already uses for answered calls
#: (Guardian's ``caretaker.client_timeout_seconds``): the request must be able to
#: answer the typed 409 before the client gives up, because a wait longer than the
#: caller's transport timeout is exactly the client-side error this knob removes
#: (caretaker#65; the 2 s default is the review's own suggestion).
#:
#: Deployments that verified a longer client timeout for an ACTIVATION — Guardian
#: measures ``/ensure`` against ``caretaker.activation_deadline_seconds`` (180 s)
#: rather than the control timeout — can raise this explicitly through
#: ``CARETAKER_LIFECYCLE_WAIT_SECONDS`` so a legitimate long switch is waited out
#: instead of refused. That is a deployment-config decision, not a default.
DEFAULT_LIFECYCLE_WAIT_SECONDS = 2.0

#: Seconds the typed busy answer asks the caller to wait before retrying: short
#: enough to catch the end of a long switch, long enough not to hammer it.
BUSY_RETRY_AFTER_SECONDS = 5

# Watchdog startup knobs (env name, settings key, manager default). Read at
# CALL time (not import time) so tests can monkeypatch the environment — same
# idiom as the TTS/STT/Comfy knobs.
_WATCHDOG_ENV_DEFAULTS: tuple[tuple[str, str, float], ...] = (
    ("CARETAKER_WATCHDOG_INTERVAL", "interval", DEFAULT_WATCHDOG_INTERVAL),
    (
        "CARETAKER_WATCHDOG_INITIAL_BACKOFF",
        "initial_backoff",
        DEFAULT_WATCHDOG_INITIAL_BACKOFF,
    ),
    ("CARETAKER_WATCHDOG_MAX_BACKOFF", "max_backoff", DEFAULT_WATCHDOG_MAX_BACKOFF),
)


def _watchdog_settings() -> dict[str, float] | None:
    """Return the watchdog timing settings from the environment, or ``None``
    when the watchdog is disabled (``CARETAKER_WATCHDOG_ENABLED=0``/``false``).

    Invalid numeric overrides fall back to the manager defaults with a logged
    warning — never silently. Unset/empty values use the defaults.
    """
    raw_enabled = os.environ.get("CARETAKER_WATCHDOG_ENABLED", "1").strip().lower()
    if raw_enabled in {"0", "false"}:
        return None
    if raw_enabled not in {"", "1", "true"}:
        logger.warning(
            "invalid CARETAKER_WATCHDOG_ENABLED=%r; treating as enabled", raw_enabled
        )
    settings: dict[str, float] = {}
    for env_name, key, default in _WATCHDOG_ENV_DEFAULTS:
        raw = os.environ.get(env_name, "").strip()
        if not raw:
            settings[key] = default
            continue
        try:
            value = float(raw)
        except ValueError:
            logger.warning("invalid %s=%r; using default %s", env_name, raw, default)
            settings[key] = default
            continue
        # float() also parses "inf"/"nan" — a non-finite or non-positive
        # timing would silently defeat the watchdog's sleep/backoff loop.
        if not math.isfinite(value) or value <= 0:
            logger.warning("invalid %s=%r; using default %s", env_name, raw, default)
            settings[key] = default
            continue
        settings[key] = value
    return settings


def lifecycle_wait_seconds() -> float:
    """The admission budget of an ensure that runs into a lifecycle operation.

    Read at CALL time (not import time) so tests can monkeypatch the environment
    and an operator can retune the daemon from its env file — the same idiom as
    the watchdog knobs above. ``0`` is meaningful and supported: it refuses a
    concurrent ensure immediately instead of queueing.

    Unset/empty → :data:`DEFAULT_LIFECYCLE_WAIT_SECONDS`. Non-numeric,
    non-finite (``inf``/``nan``) or negative values fall back to that default
    with a logged warning — never silently: a budget that silently became
    infinite would restore exactly the unbounded wait this knob exists to
    remove (caretaker#65).
    """
    raw = os.environ.get("CARETAKER_LIFECYCLE_WAIT_SECONDS", "").strip()
    if not raw:
        return DEFAULT_LIFECYCLE_WAIT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        # One validity check below covers a parse failure too: nan fails it.
        value = math.nan
    if not math.isfinite(value) or value < 0:
        logger.warning(
            "invalid CARETAKER_LIFECYCLE_WAIT_SECONDS=%r; using default %s",
            raw,
            DEFAULT_LIFECYCLE_WAIT_SECONDS,
        )
        return DEFAULT_LIFECYCLE_WAIT_SECONDS
    return value


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Arm the Comfy idle watcher + wake proxy and the llama-server crash
    watchdog at startup (both config-gated; no-ops when disabled/unset) — and
    clean them up at shutdown."""
    # The comfy evict-policy hooks (cross-workload GPU arbiter): when a proxied
    # comfy connection cannot get VRAM, the gate releases the engine holding it
    # — llama via the manager's unload, Strata via the Strata surface's own
    # release path (one controller per engine; never a shell command) — and the
    # next request re-loads it via /ensure or /strata/ensure. Fail-open: no
    # manager instance (broken models config, test double) leaves the llama
    # candidate unarmed. The Strata candidate does not read the models catalog,
    # so a broken config must not disarm it too: the engine can be warm either
    # way.
    try:
        _comfy.set_llama_evict_hook(_manager().unload)
    except Exception as exc:  # noqa: BLE001 — fail-open by design
        logger.warning("comfy llama evict hook not armed: %s", exc)
        _comfy.set_llama_evict_hook(None)
    _comfy.set_strata_evict_hook(_strata.release_strata)
    await _comfy.init_async()
    # The Strata idle watcher: without it a started engine keeps its 11-15 GB
    # until something else stops it (no Strata setting hands VRAM back).
    await _strata.init_async()
    # The basalt idle watcher: a started engine keeps ~14 GB of VRAM until something
    # stops it, and no basalt setting hands memory back on its own.
    await _basalt.init_async()
    # Optional per-app MCP-request observers (caretaker#108 slice 3a). Disabled
    # unless a registry entry carries an ``observer`` block; a bind/start
    # failure is logged and reported in GET /apps/status, never fatal to boot.
    try:
        await _apps.start_observers()
    except Exception as exc:  # noqa: BLE001 — fail-open by design
        logger.warning("app observers not started: %s", type(exc).__name__)
    armed: Caretaker | None = None
    watchdog_settings = _watchdog_settings()
    if watchdog_settings is not None:
        # Sleep-safety (llama.cpp --sleep-idle-seconds): a sleeping backend
        # still answers GET /health with 200 (and /props reports is_sleeping)
        # and only a generation request wakes it — upstream
        # tools/server/tests/unit/test_sleep.py. The watchdog's health probe
        # therefore never falsely restarts a sleeping-but-healthy server, and
        # does not wake it either.
        try:
            mgr = _manager()
            if hasattr(mgr, "start_watchdog"):
                mgr.start_watchdog(
                    interval=watchdog_settings["interval"],
                    initial_backoff=watchdog_settings["initial_backoff"],
                    max_backoff=watchdog_settings["max_backoff"],
                )
                armed = mgr
            else:
                # Manager doubles injected via init() may not implement the
                # watchdog surface; the real Caretaker always does.
                logger.warning("watchdog not armed: manager lacks start_watchdog")
        except Exception as exc:  # noqa: BLE001 — fail-open: neither a broken
            # models config nor a failing arming may block the API boot; the
            # routes surface the error per-request as before.
            logger.warning("watchdog not armed: %s", exc)
    try:
        yield
    finally:
        try:
            await _apps.shutdown_observers()
        except Exception:
            logger.exception("app observer shutdown failed")
        if armed is not None:
            try:
                armed.stop_watchdog()
            except Exception:
                # failing watchdog-stop must not skip the Comfy cleanup below.
                logger.exception("watchdog stop failed at shutdown")
        await _strata.shutdown_async()
        await _basalt.shutdown_async()
        await _comfy.shutdown_async()


app = FastAPI(title="caretaker", version="0.1.1", lifespan=_lifespan)

# Lazily-built manager singleton. Tests inject a manager (e.g. one backed by a
# fake ServerProcess) via :func:`init` so route tests never build a real one.
_manager_instance: Caretaker | None = None


def _configured_key() -> str | None:
    """Return the configured control key, or None if not set."""
    key = os.environ.get(CARETAKER_KEY_ENV)
    return key if key else None


async def require_caretaker_key(
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """Auth gate: enforce the single per-caretaker Bearer key.

    - No ``CARETAKER_KEY`` env var set → ``503`` "caretaker key not configured".
    - Non-ASCII ``CARETAKER_KEY`` → ``503`` (HTTP headers are latin-1 on the
      wire; a non-ASCII key can never be transmitted and would permanently
      lock the control API in a confusing 401 loop).
    - Wrong/missing key → ``401``.
    - Correct key → pass through.
    """
    expected = _configured_key()
    if expected is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="caretaker key not configured",
        )
    if not expected.isascii():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CARETAKER_KEY must be ASCII: non-ASCII keys can never be "
            "transmitted by HTTP clients and would lock the control API",
        )
    token = None
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:]
    if token is None or not hmac.compare_digest(
        token.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid caretaker key",
        )


def init(manager: Caretaker | None = None) -> None:
    """Set the manager singleton used by the routes.

    Tests inject a ``Caretaker`` backed by a fake ``ServerProcess`` via this
    hook so route tests never build (or touch) a real backend. Passing ``None``
    resets the singleton so the next request lazily rebuilds it.
    """
    global _manager_instance
    _manager_instance = manager


def _manager() -> Caretaker:
    """Return the manager singleton, lazily building a real one if not set."""
    global _manager_instance
    if _manager_instance is None:
        _manager_instance = Caretaker()
    return _manager_instance


# Give the TTS and STT lifecycles lazy access to the manager singleton so
# their ensures can coordinate VRAM with the caretaker's own llama-server
# (see tts.py / stt.py). Strata needs the same accessor for a harder reason:
# its start is exclusive (llama-server must be unloaded first), so the ensure
# cannot run at all without a manager to unload (see strata.py).
_tts_init(lambda: _manager())
_stt_init(lambda: _manager())
_strata.init(lambda: _manager())
# The basalt surface needs the same accessor for the same reason: its start unloads
# llama-server first and refuses to run next to a warm Strata engine, so it cannot
# arbitrate without a manager to ask.
_basalt.init(lambda: _manager())


def _invalid_request(message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={"error": "invalid_request", "message": message},
    )


def _engine_not_served(exc: UnsupportedModelEngineError) -> JSONResponse:
    """Typed refusal for a model owned by another engine's surface.

    ``409`` rather than ``404``/``422``: the model exists and the request body
    is well formed — what conflicts is the surface. A caller must be able to
    tell this apart from "unknown model" and branch on ``error``; the body
    names the model, the engine and the route that can serve it.
    """
    return JSONResponse(
        status_code=status.HTTP_409_CONFLICT,
        content={
            "error": "model_engine_not_served",
            "message": str(exc),
            "model": exc.model,
            "engine": exc.engine,
            "serve_route": exc.serve_route,
        },
    )


def _entry_not_launchable(exc: LlamaLaunchConfigError) -> JSONResponse:
    """Typed refusal for an entry the llama engine cannot launch as configured."""
    return JSONResponse(
        status_code=status.HTTP_409_CONFLICT,
        content={
            "error": "model_entry_not_launchable",
            "message": str(exc),
            "model": exc.model,
        },
    )


def _engine_holds_the_gpu(exc: StrataEngineConflictError) -> JSONResponse:
    """Typed refusal for a llama load while another engine holds the GPU.

    ``409`` for the same reason as the two refusals above: the model exists, the
    body is well formed and the surface is right — what conflicts is the device.
    ``error`` is the manager's own code (``strata_engine_running`` /
    ``strata_engine_stop_failed``, or ``basalt_engine_running`` /
    ``basalt_engine_stop_failed`` for the Basalt lane, caretaker#97), never
    ``model_load_failed``: the repair is to free the other engine, not to fix
    the model. ``engine`` names which engine is in the way, ``ownership`` says
    whose it is and ``action`` what the caller can do about it.
    """
    return JSONResponse(
        status_code=status.HTTP_409_CONFLICT,
        content={
            "error": exc.code,
            "message": str(exc),
            "model": exc.model,
            "engine": exc.engine,
            "ownership": exc.ownership,
            "action": exc.action,
        },
    )


def _lifecycle_busy(exc: LifecycleBusyError) -> JSONResponse:
    """Typed refusal for an ensure that would have to wait for a lifecycle operation.

    ``409`` rather than ``503``, for the reason the whole contract is built
    around: on this API a ``503`` means the lifecycle operation RAN and the
    engine is not serving (``model_load_failed``, ``model_mismatch``,
    ``vram_limit_exceeded``, the ``strata_*``/``basalt_*`` codes). This refusal
    attempted nothing, which is exactly the distinction the caller needs — the
    2026-12-09 incident turned a busy daemon into "model load crash" precisely
    because nothing separated the two. ``409`` is also what this API already
    answers for a well-formed request the host cannot honour right now
    (``model_engine_not_served``, ``strata_engine_running``,
    ``basalt_engine_running``), and the caller
    branches on the top-level ``error`` code in all of them.

    ``Retry-After`` (seconds) plus ``retry_after_seconds`` in the body, because
    the busy window is short-lived and a caller that has just learned "retry"
    should not have to guess when. ``holder`` names the operation in flight and
    is ``null`` only when the acquisition does not label itself.
    """
    holder = exc.holder
    return JSONResponse(
        status_code=status.HTTP_409_CONFLICT,
        headers={"Retry-After": str(BUSY_RETRY_AFTER_SECONDS)},
        content={
            "error": "lifecycle_busy",
            "message": str(exc),
            "holder": holder,
            "retry_after_seconds": BUSY_RETRY_AFTER_SECONDS,
        },
    )


def _invalid_app_lease_wait(raw: str) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "error": "invalid_wait_for_app_lease_seconds",
            "message": "'wait_for_app_lease_seconds' must be a non-negative finite "
            "number of seconds",
            "value": raw,
        },
    )


def _app_lease_wait(request: Request) -> tuple[float | None, JSONResponse | None]:
    """Parse the uniform opt-in ``wait_for_app_lease_seconds`` query parameter.

    Absent/blank means ``0`` (no wait: refuse immediately). Anything that is not
    a finite non-negative number is a typed 400, never a silent clamp.
    """
    raw = request.query_params.get("wait_for_app_lease_seconds")
    if raw is None or not raw.strip():
        return 0.0, None
    try:
        value = float(raw)
    except ValueError:
        return None, _invalid_app_lease_wait(raw)
    if not math.isfinite(value) or value < 0:
        return None, _invalid_app_lease_wait(raw)
    return value, None


def _gpu_busy_app_active(exc: _apps.AppLeaseBusyError) -> JSONResponse:
    """Typed refusal for an ensure while an app holds an active activity lease.

    ``409`` because the request is well formed and conflicts with the current
    device state; nothing was attempted. Flat top-level body: the blocking
    app(s) with their lease state, a ``caller_action`` and a ``Retry-After``
    (also in the body as ``retry_after_seconds``). Never a 503, which this API
    reserves for an operation that ran and failed.
    """
    return JSONResponse(
        status_code=status.HTTP_409_CONFLICT,
        headers={"Retry-After": str(exc.retry_after_seconds)},
        content=_apps.app_lease_refusal_body(exc),
    )


async def _guard_app_leases(request: Request) -> JSONResponse | None:
    """Shared ensure guard: return a typed response when an app lease blocks."""
    wait, invalid = _app_lease_wait(request)
    if invalid is not None:
        return invalid
    try:
        await _apps.guard_app_leases(wait)
    except _apps.AppLeaseBusyError as exc:
        return _gpu_busy_app_active(exc)
    return None


@app.get("/comfy/status", dependencies=[Depends(require_caretaker_key)])
async def comfy_status() -> dict:
    """Comfy lifecycle status (idle budget, queue, proxy, commands)."""
    return await _comfy.astatus()


@app.post("/comfy/ensure", dependencies=[Depends(require_caretaker_key)])
async def comfy_ensure(request: Request) -> JSONResponse:
    """Start Comfy on demand (the wake proxy also does this transparently)."""
    blocked = await _guard_app_leases(request)
    if blocked is not None:
        return blocked
    try:
        ok = await _comfy.start_comfy()
    except _apps.AppLeaseBusyError as exc:
        # start_comfy() re-checks leases with a zero wait so an every-caller
        # guard cannot be bypassed between this route's (possibly waited)
        # guard and the start. Same flat 409, no second wait.
        return _gpu_busy_app_active(exc)
    except _comfy.ComfyWakeTimeout:
        # The whole wake exceeded its budget (caretaker#58): typed refusal,
        # distinct from a start command that failed or returned without ready.
        return JSONResponse(status_code=503, content=_comfy.wake_timeout_body())
    if not ok:
        # Flat machine-readable body — the repo contract, no "detail" wrapper.
        return JSONResponse(
            status_code=503,
            content={"error": "comfy_start_failed", "message": "Comfy start command failed or the backend did not answer in time"},
        )
    return JSONResponse(content={"ok": True, "status": await _comfy.astatus()})


@app.post("/comfy/release", dependencies=[Depends(require_caretaker_key)])
async def comfy_release() -> JSONResponse:
    """Stop Comfy on demand (VRAM release)."""
    ok = await _comfy.stop_comfy()
    if not ok:
        return JSONResponse(
            status_code=503,
            content={"error": "comfy_stop_failed", "message": "Comfy stop command failed"},
        )
    return JSONResponse(content={"ok": True, "status": await _comfy.astatus()})


@app.get("/status", dependencies=[Depends(require_caretaker_key)])
async def get_status() -> dict:
    """Report loaded model + drift/"needs reload" status for discovery."""
    return _manager().health()


# ── App GPU lifecycle monitor/lease/observer — caretaker/apps.py (#108 slice 2/3a) ──
@app.get("/apps/status", dependencies=[Depends(require_caretaker_key)])
async def apps_status() -> dict:
    """App monitor + activity lease/observer state: unit/MainPID, per-PID VRAM,
    GET readiness, GPU totals/residents (A1-A4, A8), lease and observer (A5/A6).
    Read-only: reading status never renews a lease."""
    return await _apps.status()


@app.post("/apps/{app_id}/touch", dependencies=[Depends(require_caretaker_key)])
async def apps_touch(app_id: str) -> JSONResponse:
    """Renew one app's activity lease explicitly (source ``touch``).

    The only side effect is the in-memory lease; no probe or lifecycle action
    runs. Unknown app -> flat 404 ``app_not_found``; unconfigured/unreadable
    registry -> flat 400 ``apps_registry_not_configured``.
    """
    try:
        return JSONResponse(content=_apps.touch_app(app_id, source="touch"))
    except _apps.AppRegistryNotConfiguredError as exc:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": "apps_registry_not_configured",
                "message": str(exc),
                "configured": False,
            },
        )
    except _apps.AppNotFoundError as exc:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={
                "error": "app_not_found",
                "message": str(exc),
                "app": exc.app_id,
                "configured": True,
            },
        )


# ── TTS engine lifecycle (Windows; on-demand VRAM) — see caretaker/tts.py ──
@app.post("/tts/ensure", dependencies=[Depends(require_caretaker_key)])
async def tts_ensure() -> dict:
    """Idempotent: make sure the TTS engine is healthy and refresh its idle timer."""
    return await _tts_ensure()


@app.post("/tts/release", dependencies=[Depends(require_caretaker_key)])
async def tts_release() -> dict:
    """Stop the TTS engine service (frees its VRAM)."""
    return await _tts_release()


@app.post("/stt/ensure", dependencies=[Depends(require_caretaker_key)])
async def stt_ensure() -> dict:
    """Idempotent: make sure the STT engine is healthy and refresh its idle timer."""
    return await _stt_ensure()



@app.post("/stt/release", dependencies=[Depends(require_caretaker_key)])
async def stt_release() -> dict:
    """Stop the STT engine service (frees its VRAM)."""
    return await _stt_release()


@app.get("/tts/status", dependencies=[Depends(require_caretaker_key)])
async def tts_status_route() -> dict:
    """TTS lifecycle state (service, idle timer, last use)."""
    return _tts_status()


@app.get("/stt/status", dependencies=[Depends(require_caretaker_key)])
async def stt_status_route() -> dict:
    """TTS lifecycle state (service, idle timer, last use)."""
    return _stt_status()


# ── Strata engine lifecycle — see caretaker/strata.py (issue #36) ──
@app.get("/strata/status", dependencies=[Depends(require_caretaker_key)])
async def strata_status_route() -> dict:
    """Strata engine state: readiness, resolved model/profile, idle timer, pid.

    Also the last free-VRAM measurement taken before an unload
    (``vram_before_unload``), so an operator can reconstruct after the fact why a
    start did or did not have room.

    Unexpected serving-engine deaths are evidence, not just a down state
    (caretaker#73): ``last_exit`` is the newest record and ``exit_history`` the
    bounded stream (oldest first, at most ten). A record carries ``event:
    "engine_exit"``, ``at``, ``returncode``, derived ``signal``/``exit_code``, the
    bounded output ``detail`` and ``vram_at_exit`` (the free-VRAM measurement
    shape, or ``None`` while its bounded probe is pending).
    """
    return await _strata.status_strata()


@app.post("/strata/ensure", dependencies=[Depends(require_caretaker_key)])
async def strata_ensure_route(request: Request) -> JSONResponse:
    """Start the Strata engine on demand; llama-server is unloaded first (exclusive).

    The body is optional: ``{"model": "<name>"}`` (or ``"<name>@strata"``) picks
    which catalog entry the engine serves, by naming the profile the surface
    generates for it. Without a body the catalog must resolve to exactly one
    strata-capable model — a second one is a typed refusal that names the
    candidates, never a silent pick.

    The answer carries ``vram_before_unload``: the free VRAM measured per card
    and in total immediately before llama-server is unloaded. Diagnostics only —
    nothing gates, refuses or waits on it, and a failed measurement is ``null``
    with a ``reason`` (caretaker#39).

    A cold start unloads llama-server first, so this route waits on the llama
    lifecycle lock. The wait is bounded by :func:`lifecycle_wait_seconds`; past
    it the answer is the typed ``409 lifecycle_busy`` built by
    :func:`_lifecycle_busy`, never an unbounded queue (caretaker#65).
    """
    raw = await request.body()
    model: str | None = None
    if raw.strip():
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return _invalid_request("request body must be valid JSON")
        if not isinstance(body, dict):
            return _invalid_request("body must be a JSON object")
        requested = body.get("model")
        if requested is not None and (not isinstance(requested, str) or not requested.strip()):
            return _invalid_request("'model' must be a non-empty string when present")
        model = requested
    blocked = await _guard_app_leases(request)
    if blocked is not None:
        return blocked
    try:
        return JSONResponse(
            content=await _strata.ensure_strata(
                model, wait_budget=lifecycle_wait_seconds()
            )
        )
    except LifecycleBusyError as exc:
        # Not attempted: llama-server is still switching/unloading for another
        # request. A 409 with Retry-After, never a 503 that blames the engine.
        return _lifecycle_busy(exc)
    except _strata.StrataModelError as exc:
        # A malformed or foreign model id is the caller's to fix, so it is a
        # client error (422) rather than the 503 a host-side refusal carries.
        return _invalid_request(str(exc))
    except _strata.StrataLifecycleError as exc:
        # Flat machine-readable body — the repo contract, no "detail" wrapper.
        # A start that was refused, timed out or could not unload llama-server
        # is not a 200 with ok=false: the engine is not serving.
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": exc.code, "message": str(exc)},
        )


@app.post("/strata/release", dependencies=[Depends(require_caretaker_key)])
async def strata_release_route() -> JSONResponse:
    """Stop the Strata engine (frees its VRAM)."""
    try:
        return JSONResponse(content=await _strata.release_strata())
    except _strata.StrataLifecycleError as exc:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": exc.code, "message": str(exc)},
        )


@app.get("/basalt/status", dependencies=[Depends(require_caretaker_key)])
async def basalt_status_route() -> dict:
    """Readiness of the basalt engine, its idle timer and the actually loaded model.

    Never a refusal: this is the route an operator uses to find out why the engine
    does not release, so a broken knob is reported as text instead of a 503.
    """
    return await _basalt.status_basalt()


@app.post("/basalt/ensure", dependencies=[Depends(require_caretaker_key)])
async def basalt_ensure_route(request: Request) -> JSONResponse:
    """Start the basalt engine on demand, or switch it to the requested model.

    The body is optional: ``{"model": "<name>"}`` names the alias to serve. When the
    engine is already serving a different model, ensure asks the engine's own
    ``POST /v1/load`` to switch (the router unloads the old model first) and waits
    for the requested model to be the loaded one within the readiness budget; an
    ``@basalt`` suffix is normalised. The same model, or no model, is idempotent.
    An alias the Basalt config does not declare is refused with ``503
    basalt_unknown_model`` before any probe, eviction or unload.

    A cold start still unloads llama-server first (exclusive), so its wait on every
    lifecycle lock it needs — Strata's, this module's and llama's — is bounded by
    :func:`lifecycle_wait_seconds` and charged to one budget (caretaker#65): a
    concurrent ensure answers ``409 lifecycle_busy`` with ``Retry-After`` instead of
    queueing past the caller's timeout — never ``503`` or ``basalt_start_conflict``,
    which would blame or kill the in-flight switch.
    """
    raw = await request.body()
    model: str | None = None
    if raw.strip():
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return _invalid_request("request body must be valid JSON")
        if not isinstance(body, dict):
            return _invalid_request("body must be a JSON object")
        requested = body.get("model")
        if requested is not None and not isinstance(requested, str):
            return _invalid_request("'model' must be a string or null")
        model = requested
    blocked = await _guard_app_leases(request)
    if blocked is not None:
        return blocked
    try:
        return JSONResponse(
            content=await _basalt.ensure_basalt(
                model, wait_budget=lifecycle_wait_seconds()
            )
        )
    except LifecycleBusyError as exc:
        # Not attempted: llama-server is still switching/unloading for another
        # request. A 409 with Retry-After, never a 503 that blames the engine.
        return _lifecycle_busy(exc)
    except _basalt.BasaltLifecycleError as exc:
        # Flat machine-readable body — the repo contract, no "detail" wrapper. A start
        # that was refused, timed out or could not unload llama-server is not a 200
        # with ok=false: the engine is not serving.
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": exc.code, "message": str(exc)},
        )


@app.post("/basalt/release", dependencies=[Depends(require_caretaker_key)])
async def basalt_release_route() -> JSONResponse:
    """Stop the basalt engine (frees its ~14 GB of VRAM)."""
    try:
        return JSONResponse(content=await _basalt.release_basalt())
    except _basalt.BasaltLifecycleError as exc:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": exc.code, "message": str(exc)},
        )


@app.post("/ensure", dependencies=[Depends(require_caretaker_key)])
async def ensure(request: Request) -> dict:
    """Load/swap a llama model idempotently: any drift is repaired via switch_model.

    Only models whose resolved engine is llama reach the llama lifecycle. A
    model owned by another engine (``kind: strata`` / ``engines`` default
    strata) is a typed 409 naming that engine's surface — never a delegation,
    so exactly one route can start each engine. Resolution happens inside
    ``switch_model`` after its hot reload, under the lifecycle lock.

    The switch holds the llama lifecycle lock for its whole duration (unload,
    load, readiness), so a concurrent ensure would otherwise wait for it
    silently. The wait is bounded by :func:`lifecycle_wait_seconds`: past it the
    answer is ``409 lifecycle_busy`` with ``Retry-After`` and the operation in
    flight named, and the switch was never started for this request
    (caretaker#65).
    """
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return _invalid_request("request body must be valid JSON")
    if not isinstance(body, dict) or not isinstance(body.get("model"), str):
        return _invalid_request("body must be a JSON object with a string 'model' field")

    model = body["model"]
    enable_vision = body.get("enable_vision")
    if enable_vision is not None and not isinstance(enable_vision, bool):
        return _invalid_request("'enable_vision' must be a boolean or null")
    context_hint = body.get("context_hint")
    # bool is an int subclass — reject it explicitly so `context_hint: true`
    # cannot leak a boolean into the args builder (-c True).
    if context_hint is not None and (isinstance(context_hint, bool) or not isinstance(context_hint, int)):
        return _invalid_request("'context_hint' must be an integer or null")

    blocked = await _guard_app_leases(request)
    if blocked is not None:
        return blocked

    mgr = _manager()
    try:
        # Pass the caller's id UNCHANGED: switch_model hot-reloads the catalog
        # under the lifecycle lock and resolves alias + engine there. Resolving
        # it on this request's pre-lock snapshot would let a retargeted alias
        # load the previous target and still report 200. The manager guards
        # refuse a non-llama entry before any lifecycle action; the typed
        # errors below are the /ensure surface for that refusal (never a
        # delegation: /strata/ensure owns the other engine).
        fresh_load = await mgr.switch_model(
            model,
            enable_vision=enable_vision,
            context_hint=context_hint,
            wait_budget=lifecycle_wait_seconds(),
        )
    except LifecycleBusyError as exc:
        # Another lifecycle operation held the lock past this request's budget:
        # nothing was attempted, so this is a 409 "retry", not a load failure.
        return _lifecycle_busy(exc)
    except UnsupportedModelEngineError as exc:
        return _engine_not_served(exc)
    except LlamaLaunchConfigError as exc:
        return _entry_not_launchable(exc)
    except StrataEngineConflictError as exc:
        return _engine_holds_the_gpu(exc)
    except VramLimitExceededError as exc:
        # A model that alone exceeds the VRAM budget can never fit: the
        # gateway must not retry blindly, so surface the persistent
        # configuration problem explicitly (503, no crash record).
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "error": "vram_limit_exceeded",
                "message": str(exc),
                "crash_details": None,
            },
        )
    except ValueError as exc:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"error": "model_not_found", "message": str(exc)},
        )
    except ModelMismatchError as exc:
        # Strict /props verification failed even after the manager's one
        # bounded stop/start retry: the backend does not provably serve the
        # requested model. Report the machine-readable mismatch — NEVER a
        # success (the 2026-09-01 incident reported 200 for the wrong model).
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "error": "model_mismatch",
                "message": str(exc),
                "expected": exc.expected,
                "actual": exc.actual,
                "model": exc.model,
            },
        )
    except ModelWakeTimeout as exc:
        # The backend started but did not become healthy before the readiness
        # budget expired: a wake timeout, not a crash (caretaker#226). The
        # caller may retry within its activation deadline; a real load failure
        # keeps ``model_load_failed`` + crash details below. No crash record
        # exists for this branch, hence ``crash_details: null``.
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "error": exc.code,
                "message": str(exc),
                "crash_details": None,
            },
        )
    except ModelLoadError as exc:
        crash = exc.crash_record
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "error": "model_load_failed",
                "message": str(exc),
                "crash_details": crash.to_dict() if crash is not None else None,
            },
        )

    return {
        "ok": True,
        "loaded_model": mgr.current_model,
        # Gateway contract (read by app/gateway/caretaker_client.py +
        # caretaker_runtime.py): fresh_load=True means this call actually
        # (re)started llama-server — in-memory session state is gone, so the
        # gateway may restore the saved context.  False means the no-op
        # fast-path ran (the live session is authoritative — restoring a saved
        # context would clobber it).  vision_enabled is the daemon's own
        # resolution of the flag the loaded process runs with (mmproj present)
        # — authoritative over any gateway-side probe.
        "fresh_load": bool(fresh_load),
        "vision_enabled": bool(mgr.current_vision_enabled),
        # The context window the RUNNING process was launched with, after the client
        # hint was clamped. Typed so no consumer parses our argument string: a regex
        # against another component's render format is a coupling with no owner.
        "launched_context": mgr.launched_context,
        "needs_reload": False,
    }


@app.post("/unload", dependencies=[Depends(require_caretaker_key)])
async def unload() -> dict:
    """Unload the current model: stop llama-server and free VRAM (idempotent).

    ``unload()`` decides from the backend's real state: when nothing is running
    it converges the bookkeeping to unloaded and returns 200 without touching
    the service, so repeated calls (and a fresh start) are no-op 200 — the
    gateway may call it freely when the queue is empty (Phase D). A systemd
    unit that is not loaded is treated as already stopped.
    """
    try:
        await _manager().unload()
    except Exception as exc:  # noqa: BLE001 - best-effort surface; idempotent
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": "unload_failed", "message": str(exc)},
        )
    return {"ok": True, "is_unloaded": True}
