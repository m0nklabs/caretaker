"""Caretaker lifecycle manager (Phase A — lifecycle core).

Phase A (PLAN.md §2) relocates the local llama-server lifecycle core out of
``guardian-llmprovider-gateway/app/engine/manager.py`` into this module,
**behaviour-neutrally**: args building is byte-identical, and every
deployment literal is re-routed through ``caretaker.paths`` / config instead
of being hardcoded.

The gateway keeps the registry/choice/pinning/switch-allowlist (F4); the
caretaker only executes: spawn, stop, reload (drift-aware), health, unload.

This module is the llama.cpp engine adapter, but it also carries the
engine-agnostic orchestrator (`Caretaker`, `ServerProcess` ABC, `CrashRecord`,
death-cause classification, config knobs, VRAM lease). That belongs in a
neutral home once more engines exist — a known open trade-off, not a defect.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from . import config as config_mod
from .paths import (
    CURRENT_MODEL_ARGS_FILE,
    CURRENT_MODEL_ENV_FILE,
    CURRENT_MODEL_SIG_FILE,
    LLAMA_SERVER_BIN,
    SERVER_URL,
    SYSTEMD_SERVICE,
    llama_slots_dir,
    server_url,
)
from .vram import VramLimitExceededError, VramScheduler, get_model_size_mb

logger = logging.getLogger("caretaker.manager")

MAX_CRASH_HISTORY = 50  # Keep last N crash records

# Health-probe defaults mirroring the guardian's ``_wait_for_health`` (120 polls,
# 1s interval). They are constructor-injectable so tests/fakes can run fast.
DEFAULT_HEALTH_POLLS = 120
DEFAULT_HEALTH_INTERVAL = 1.0
DEFAULT_HEALTH_TIMEOUT = 5.0

# Short timeout for the strict GET /props model verification. Callers poll
# /health first (bounded ``_wait_for_health`` after a start; a single
# ``health_ok`` on the no-op path), so by the time /props is queried the
# backend answers requests — a single short-timeout call must suffice and
# keeps total /ensure latency bounded.
DEFAULT_PROPS_TIMEOUT = 5.0

# Watchdog defaults (Phase C). The operator starts the watchdog explicitly via
# ``manager.start_watchdog()``; interval/backoff are constructor-free here so
# tests can exercise ``_watchdog_loop`` with short values directly.
DEFAULT_WATCHDOG_INTERVAL = 15.0
DEFAULT_WATCHDOG_INITIAL_BACKOFF = 5.0
DEFAULT_WATCHDOG_MAX_BACKOFF = 60.0

# --- ComfyUI asynchronous /free drain (caretaker#103) ----------------------
# ComfyUI's POST /free only sets prompt-queue flags; its prompt worker applies
# them AFTER the currently running prompt finishes. An HTTP 200 therefore does
# not mean the GPU memory was released. These bounds make both the wait for an
# idle queue and the wait for a visible release explicit and testable.
#: Max seconds to wait for ComfyUI's queue to drain before a llama-server start
#: (env knob ``CARETAKER_LLAMA_GPU_WAIT_SECONDS``; ``0`` disables the wait and
#: keeps the legacy ``/free`` + 1 s path).
DEFAULT_LLAMA_GPU_WAIT_SECONDS = 60
#: Upper bound for the env knob: larger values would make the "bounded" wait
#: effectively infinite and fall back to the default instead.
MAX_LLAMA_GPU_WAIT_SECONDS = 3600
#: Queue counts returned when ComfyUI answered ``/queue`` unreadably (non-200,
#: malformed body, read timeout, ...). Unknown is never "gone": the drain wait
#: keeps polling and refuses at the deadline.
COMFY_QUEUE_UNKNOWN = (-1, -1)
#: Short timeout of the ``GET /queue`` probe.
COMFY_QUEUE_PROBE_TIMEOUT_S = 5.0
#: Poll cadence while waiting for ``queue_running``/``queue_pending`` to empty.
COMFY_QUEUE_POLL_INTERVAL_S = 1.0
#: Legacy settle delay after ``POST /free`` (also fallback when nvidia-smi is
#: unavailable/unreadable).
COMFY_FREE_SETTLE_S = 1.0
#: Bounds for confirming ComfyUI's release is visible in free VRAM.
GPU_VRAM_STABLE_MAX_WAIT_S = 5.0
GPU_VRAM_STABLE_POLL_INTERVAL_S = 0.5
GPU_VRAM_PROBE_TIMEOUT_S = 5.0


def backend_headers() -> dict[str, str]:
    """Read the optional backend credential per call; never reuse the control key."""
    key = os.environ.get("CARETAKER_BACKEND_KEY", "")
    return {"Authorization": f"Bearer {key}"} if key else {}


def classify_oom(error_text: str) -> tuple[bool, str | None]:
    """Classify memory failures from text, never from ambiguous exit codes.

    Source labels describe the log evidence, not a verified kernel OOM kill.
    CUDA markers take precedence for mixed allocator messages.
    """
    text = error_text.lower()
    if any(pattern in text for pattern in (
        "cuda out of memory", "cudamalloc failed", "failed to fit params to free device memory",
    )):
        return True, "cuda"
    if any(pattern in text for pattern in (
        "out of memory", "failed to allocate", "cannot meet free memory targets",
    )):
        return True, "cuda" if "cuda" in text else "kernel"
    return False, None



# Exit codes 128+N mean "terminated by signal N" (POSIX shell convention, which
# systemd also reports). Used to turn a bare exit status into a signal name so
# Guardian's ``last_death.cause`` can distinguish ``signal`` from ``exit_code``.
_SIGNAL_EXIT_BASE = 128

# journald's own line prefix: ``process[pid]: ``, always at the start of the
# line. Anchored and pid-shaped on purpose — an unprefixed message can contain
# ``]:`` in its payload (a path such as ``/tmp/slots]:x/``), and splitting on
# that cut the message start off, dropped its ``ERROR:`` classification and lost
# the line entirely.
_JOURNALD_PREFIX = re.compile(r"^[^\[\]:]+\[\d+\]:\s*")


async def _service_signal(process: object) -> str | None:
    """Ask a backend for the signal that killed it, tolerating duck-typed fakes.

    ``ServerProcess`` defines ``service_signal``, but tests and injected doubles
    implement only the surface they need (the same reason ``server.py`` guards
    ``start_watchdog`` with ``hasattr``). A backend that cannot answer is
    "unknown", never an error on the crash path.
    """
    getter = getattr(process, "service_signal", None)
    if getter is None:
        return None
    try:
        return await getter()
    except Exception:  # noqa: BLE001 - introspection must never mask a crash
        return None


def death_cause(crash: CrashRecord) -> tuple[str, int | None, str | None]:
    """Return ``(cause, exit_code, signal_name)`` for the backend-death contract.

    ``oom`` wins when the crash text matched a memory failure; otherwise a
    ``128+N`` exit code is reported as ``signal`` with its name; everything else
    — including an unknown exit status — is ``exit_code``, which is honest about
    "it stopped on its own and we do not know why".

    The cause vocabulary is Guardian's (``docs/API_REFERENCE.md``): ``oom``,
    ``signal``, ``exit_code``. A newer cause is carried verbatim on the wire by
    the consumer, so adding one here is a compatible change.
    """
    if crash.oom:
        return "oom", crash.exit_code, None
    if crash.signal:
        # The backend told us it was a signal death. systemd reports the signal
        # *number* in ExecMainStatus (9 for SIGKILL), so the status alone would
        # read as an ordinary exit code — this is the authoritative source.
        return "signal", crash.exit_code, crash.signal
    code = crash.exit_code
    if isinstance(code, int) and not isinstance(code, bool) and code > _SIGNAL_EXIT_BASE:
        name = _signal_name(code - _SIGNAL_EXIT_BASE)
        if name is not None:
            return "signal", code, name
    return "exit_code", code, None


def _signal_name(number: int) -> str | None:
    """Return ``SIGKILL``-style name for a signal number, or ``None`` if unknown.

    Realtime signals (``SIGRTMIN``..``SIGRTMAX``) are **not** members of
    :class:`signal.Signals` on Linux, so the enum lookup raises ``ValueError``
    for them. They are still real signal deaths — a backend killed with
    ``SIGRTMIN+1`` must not be published as an ordinary exit code — so the
    range is named explicitly.
    """
    try:
        return signal.Signals(number).name
    except ValueError:
        pass
    rtmin = getattr(signal, "SIGRTMIN", None)
    rtmax = getattr(signal, "SIGRTMAX", None)
    if rtmin is not None and rtmax is not None and rtmin <= number <= rtmax:
        return f"SIGRTMIN+{number - rtmin}"
    return None

@dataclass
class CrashRecord:
    """Record of a llama-server crash event."""

    timestamp: str
    model: str
    error_message: str
    exit_code: int | None = None
    config_snapshot: dict | None = None
    oom: bool = False
    oom_source: str | None = None
    #: Signal name when the backend was killed by one (``SIGKILL`` &c). A
    #: backend that reports a signal death as a plain status (systemd's
    #: ``ExecMainStatus`` holds the signal *number*) must supply this, or the
    #: death is indistinguishable from an ordinary non-zero exit.
    signal: str | None = None

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "model": self.model,
            "error_message": self.error_message,
            "exit_code": self.exit_code,
            "config_snapshot": self.config_snapshot,
            "oom": self.oom,
            "oom_source": self.oom_source,
            "signal": self.signal,
        }


class ModelLoadError(Exception):
    """Raised when llama-server fails to load a model."""

    def __init__(self, message: str, crash_record: CrashRecord | None = None):
        super().__init__(message)
        self.crash_record = crash_record


class ModelWakeTimeout(ModelLoadError):
    """The backend started but the readiness budget expired before it was healthy.

    A :class:`ModelLoadError` subclass on purpose: every existing catch-all and
    the watchdog's backoff keep treating it as a failed start. It is **not** a
    crash: the process was still not healthy when the budget ran out, with no
    evidence it died, exited non-zero or crash-looped. ``POST /ensure``
    therefore answers its own ``model_wake_timeout`` code instead of
    ``model_load_failed`` — the fix is to retry, not to look for a broken
    engine (caretaker#226). It carries no :class:`CrashRecord`.
    """

    def __init__(self, message: str, crash_record: CrashRecord | None = None):
        super().__init__(message, crash_record=crash_record)
        # Machine-readable code the control API returns; defined with the other
        # wire/refusal codes below so every code lives in one block.
        self.code = CODE_WAKE_TIMEOUT


#: How a bounded readiness wait ended (``Caretaker._wait_for_health``). Only a
#: budget that expired with the backend still not healthy and no crash evidence
#: is a wake timeout; a process that died on its own, exited non-zero or
#: crash-looped is a real load failure (caretaker#226).
HEALTH_WAIT_HEALTHY = "healthy"
HEALTH_WAIT_CRASHED = "crashed"
HEALTH_WAIT_TIMED_OUT = "timed_out"


@dataclass(frozen=True)
class HealthWaitResult:
    """Outcome of a readiness wait; truthy only when the backend is healthy.

    Truthiness keeps ``if not await _wait_for_health(...)`` its historical
    "not healthy" meaning, while the reason lets the caller raise a typed
    :class:`ModelWakeTimeout` for a budget expiry and a crash-recorded
    :class:`ModelLoadError` for a dead backend.
    """

    outcome: str

    @property
    def healthy(self) -> bool:
        return self.outcome == HEALTH_WAIT_HEALTHY

    @property
    def crashed(self) -> bool:
        return self.outcome == HEALTH_WAIT_CRASHED

    @property
    def timed_out(self) -> bool:
        return self.outcome == HEALTH_WAIT_TIMED_OUT

    def __bool__(self) -> bool:
        return self.healthy


class ModelMismatchError(Exception):
    """Raised when the backend does not provably serve the requested model.

    Strict post-load verification (GET /props) failed: either the backend
    reports a different model path than configured, or /props could not be
    consulted at all (verification must be proven, never assumed — the
    2026-09-01 incident let /ensure confirm success while llama-server was
    still serving the previous model). Carries the machine-readable fields
    the control API maps into its 503 ``model_mismatch`` body.
    """

    def __init__(
        self,
        model: str,
        expected: str | None,
        actual: str | None,
        message: str | None = None,
    ) -> None:
        self.model = model
        self.expected = expected
        self.actual = actual
        super().__init__(
            message
            or f"backend serves {actual!r}, expected {expected!r} for model '{model}'"
        )


class UnsupportedModelEngineError(ValueError):
    """A model entry resolves to an engine this llama manager does not launch.

    Typed rather than a ``KeyError`` from the args builder: `POST /ensure`
    must answer a refusal that names the model and the surface that serves it
    (``/strata/ensure``), not an untyped 500. The fields are the control API's
    machine-readable body; the message is for a human reading the log.
    """

    def __init__(self, model: str, engine: str) -> None:
        self.model = model
        self.engine = engine
        self.serve_route = f"/{engine}/ensure"
        super().__init__(
            f"model {model!r} is served by the {engine!r} engine; POST /ensure "
            f"drives the llama engine only — use POST {self.serve_route} for it"
        )


class LlamaLaunchConfigError(ValueError):
    """A model entry (or runtime config) the llama engine cannot launch.

    ``model`` is the catalog name when the refusal is entry-level, and
    ``None`` when the args builder itself received a config without a ``path``
    — the class-level guard that keeps a future caller from re-opening the
    ``KeyError: 'path'`` 500.
    """

    def __init__(self, message: str, *, model: str | None = None) -> None:
        self.model = model
        super().__init__(message)


#: Engine exclusivity (caretaker#54) — the llama surface's half of the rule the
#: Strata surface already implements as ``STOP_LLAMA``. Two engines cannot share
#: this GPU (measured: a llama load next to a Strata engine holding 9045 + 15169
#: MiB dies inside llama.cpp with ``failed to fit params to free device memory``),
#: so a llama load either swaps the Strata engine out or refuses.
STRATA_ABSENT = "absent"
STRATA_OWNED = "owned"
STRATA_FOREIGN = "foreign"
STRATA_UNKNOWN = "unknown"

@dataclass(frozen=True)
class _StrataProbe:
    """What the exclusivity probe found, and the readiness answer behind it.

    ``verdict`` is one of the ``STRATA_*`` values; ``serving`` is the raw
    readiness witness (``None`` when it could not be read) and exists so the
    unload log can say whether an engine was answering requests or merely
    holding the device — the two look identical from the verdict alone.
    """

    verdict: str
    serving: bool | None = None


#: Refusal codes, deliberately NOT ``model_load_failed``: the repair differs.
#: "llama-server refused this model" sends a person to the catalog and the args;
#: "the other engine holds the GPU" sends them to that engine. A client that
#: cannot tell the two apart retries a condition no retry can fix.
CODE_STRATA_ENGINE_RUNNING = "strata_engine_running"
CODE_STRATA_ENGINE_STOP_FAILED = "strata_engine_stop_failed"

#: Basalt's half of the same rule (caretaker#97): a warm Basalt engine holds its
#: VRAM too (measured 2026-12-25: 13,840 MiB on the 5060 Ti while the llama
#: surface had no probe for it), so a llama load died inside llama.cpp with
#: ``cudaMalloc failed: out of memory``. The verdicts mirror the ``STRATA_*``
#: values; the codes are that engine's own.
BASALT_ABSENT = "absent"
BASALT_OWNED = "owned"
BASALT_FOREIGN = "foreign"
BASALT_UNKNOWN = "unknown"

CODE_BASALT_ENGINE_RUNNING = "basalt_engine_running"
CODE_BASALT_ENGINE_STOP_FAILED = "basalt_engine_stop_failed"

#: llama readiness-budget expiry (caretaker#226): the start did not crash; the
#: readiness wait simply ran out before the backend was healthy. Distinct from
#: ``model_load_failed`` so the caller can retry instead of reporting a broken
#: engine. The Strata surface's own equivalent is ``strata_wake_timeout``.
CODE_WAKE_TIMEOUT = "model_wake_timeout"


@dataclass(frozen=True)
class _BasaltProbe:
    """What the Basalt exclusivity probe found, and the evidence behind it.

    ``verdict`` is one of the ``BASALT_*`` values; ``serving`` is the readiness
    witness (``None`` when it could not be read) and ``model``/``pid`` are the
    engine's own report, carried only so the release log can name what was
    swapped out.
    """

    verdict: str
    serving: bool | None = None
    model: str | None = None
    pid: int | None = None


class StrataEngineConflictError(ValueError):
    """A llama load cannot proceed while the other engine holds the GPU.

    A ``ValueError`` like the two entry refusals above, so ``POST /ensure`` maps
    it ahead of the generic ``model_not_found`` handler — and pointedly **not** a
    :class:`ModelLoadError`, whose ``model_load_failed`` code would blame the
    model for a host that is busy.

    ``code`` is the machine-readable reason, ``engine`` the engine in the way
    (``"strata"`` or ``"basalt"``, caretaker#97), and ``ownership`` the evidence
    behind the refusal: ``"foreign"`` (provably not this process's child),
    ``"unknown"`` (no readable ownership record — the fail-safe direction refuses
    rather than guess) or ``"owned"`` (ours, but the request arrived after the
    swap window closed). ``action`` is what the caller must do; it is part of the
    body because a refusal that does not say how to unblock is only half an
    answer.
    """

    def __init__(
        self,
        message: str,
        *,
        model: str | None = None,
        engine: str = "strata",
        code: str = CODE_STRATA_ENGINE_RUNNING,
        ownership: str = STRATA_FOREIGN,
        action: str,
    ) -> None:
        super().__init__(message)
        self.model = model
        self.engine = engine
        self.code = code
        self.ownership = ownership
        self.action = action


class LifecycleBusyError(RuntimeError):
    """A lifecycle request was refused because another operation holds the lock.

    The counterpart of :meth:`Caretaker._hold_lifecycle`'s bounded admission
    (caretaker#65). One lifecycle operation at a time is the contract, but a
    *concurrent ensure* must not wait for however long that operation happens
    to take: the caller has its own deadline, and when that expires first the
    request surfaces as a transport error ("caretaker alive but unresponsive",
    measured 2026-12-09: ~127 s of failed ``/strata/ensure`` calls behind one
    model switch). A request that passes a ``wait_budget`` gets this refusal
    instead: served, fast and explainable, with the operation in flight named.

    Deliberately **not** a :class:`ValueError`: ``POST /ensure`` maps
    ``ValueError`` to ``404 model_not_found``, and a busy daemon is not an
    unknown model. Deliberately not a :class:`ModelLoadError` either — nothing
    was attempted, so nothing failed to load, which is the distinction the
    caller needs to tell "retry in a moment" from "this will never work".

    ``holder`` names the operation that held (or still holds) the lock, or is
    ``None`` when the acquisition did not label itself; ``wait_budget`` is the
    budget that expired.
    """

    def __init__(
        self, message: str, *, holder: str | None = None, wait_budget: float = 0.0
    ) -> None:
        super().__init__(message)
        self.holder = holder
        self.wait_budget = wait_budget


#: How a lock's current holder is described: a fixed name, nothing, or a
#: resolver read at refusal time. The resolver exists because a holder can be
#: handed over while a request stays queued (an earlier waiter takes the lock
#: from the operation this request first waited on), and a refusal that still
#: names the old holder misidentifies what is blocking the caller.
HolderLabel = str | None | Callable[[], str | None]

class AdmissionBudget:
    """One request's whole admission budget, shared by every lock it must take.

    Created once at request entry (caretaker#65): a cold engine ensure takes its
    own surface lock *and* the llama lifecycle lock, and a request queued behind
    another one must not be granted a fresh budget per stage — that turns one
    bounded wait into ``N * budget`` for the N-th waiter, which is the very
    unbounded admission the lock policy exists to remove. Every stage may spend
    only what :meth:`remaining` says is left, so the whole request stays inside
    the budget it was admitted with.

    ``seconds=None`` means unbounded: internal callers with no client deadline
    (watchdog recovery, the Comfy eviction hook, a release) keep the historical
    wait. ``0`` never waits — the fail-fast policy.
    """

    def __init__(self, seconds: float | None, *, operation: str) -> None:
        #: Name of the request this budget belongs to (``ensure_strata``, …).
        self.operation = operation
        # A monotonic deadline fixed at entry; ``None`` = unbounded.
        self._deadline = (
            None if seconds is None else time.monotonic() + max(seconds, 0.0)
        )

    def remaining(self) -> float | None:
        """Seconds this request may still spend waiting (``None`` = unbounded)."""
        if self._deadline is None:
            return None
        return max(0.0, self._deadline - time.monotonic())

    async def acquire(
        self, lock: asyncio.Lock, *, holder: HolderLabel, lock_label: str
    ) -> None:
        """Take ``lock`` with what is left of the budget, or refuse.

        ``holder`` names what is in flight (``None`` when the acquisition does
        not label itself) or is a resolver read *at refusal time* — a holder
        handoff while this request stays queued must be named correctly, not as
        the operation that held the lock when the request arrived.
        ``lock_label`` names what the lock protects; both appear in the refusal
        and in the log lines. Raises :class:`LifecycleBusyError` when the budget
        expires first — nothing was attempted in that case. A cancellation is
        not a budget expiry and propagates.

        Two regimes, and the difference is a promise: a *positive* budget waits,
        bounded by what is left; an *expired* budget (``0`` and any request whose
        allowance ran out) never waits, not even for one loop turn's worth of a
        fair lock's queue — a lock nobody holds and nobody waits for is still
        taken, because that is not a wait at all.
        """
        remaining = self.remaining()
        if remaining is None:
            await lock.acquire()
            return
        if remaining <= 0:
            # An expired budget must not wait AT ALL — not even a bounded slice,
            # because ``asyncio.Lock`` is fair: right after a ``release()`` the lock
            # reads unlocked while the woken waiter already has priority, so an
            # ``acquire()`` here would queue behind that waiter and could still
            # succeed once it is done (a ``wait_budget=0`` that silently waited).
            # One loop turn decides it without waiting: if ``acquire()`` finished
            # there, the lock was genuinely free and unwaited and is ours; if it
            # registered a waiter instead, that IS queueing and we refuse.
            probe = asyncio.ensure_future(lock.acquire())
            try:
                await asyncio.sleep(0)
            except BaseException:
                # The request was cancelled at the decision point. The probe is an
                # independent task: it may already hold the lock (that needs no wait)
                # and nobody would ever release it, so collect it and hand the lock
                # back before the cancellation propagates.
                await self._abandon_probe(probe, lock)
                raise
            if probe.done() and probe.result():
                # True; a failure here is not a budget expiry.
                return
            await self._abandon_probe(probe, lock)
            raise self._busy(holder, lock_label, 0.0)
        # A positive budget waits, bounded by what is left of it.
        attempt = remaining
        queued_at = time.monotonic() if lock.locked() else None
        if queued_at is not None:
            # Resolved BEFORE the wait, and reused after it: the previous holder clears
            # ``_lifecycle_holder`` before releasing and the wait is what makes the race
            # visible, so re-reading it after ``acquire()`` always says "None released
            # it" (caretaker#65 review 15).
            waited_for = self._label(holder)
            logger.info(
                "lifecycle: %s is waiting for %s to release the %s "
                "(budget %gs left)",
                self.operation,
                waited_for,
                lock_label,
                round(remaining, 3),
            )
        try:
            await asyncio.wait_for(lock.acquire(), attempt)
        except TimeoutError as exc:
            # No fallback acquire: whatever the lock looks like now, this request
            # has spent its allowance and must not start waiting again.
            raise self._busy(holder, lock_label, max(remaining, 0.0)) from exc
        if queued_at is not None:
            logger.info(
                "lifecycle: %s acquired the %s after %.1fs (waited for %s)",
                self.operation,
                lock_label,
                time.monotonic() - queued_at,
                waited_for,
            )

    @staticmethod
    async def _abandon_probe(probe: asyncio.Task[bool], lock: asyncio.Lock) -> None:
        """Cancel ``probe``, drain it, and release the lock when it took it.

        A cancelled ``acquire()`` that had already completed — the lock was free and
        unwaited, so it was taken without waiting — still reports True, and that lock
        would then be held by a request that is no longer running: every later
        lifecycle operation would queue for a release that never comes. A probe that
        was still queued reports nothing and holds nothing, so there is nothing to
        release; draining it is what stops it from taking the lock later.
        """
        probe.cancel()
        current = asyncio.current_task()
        try:
            if await probe:
                lock.release()
        except asyncio.CancelledError:
            # Two different cancellations arrive here: the probe's own (expected — it
            # holds nothing and is being withdrawn) and one of the REQUESTING task while
            # it drains. The second must propagate: a cancelled request must never turn
            # into a busy answer (caretaker#65 review 8).
            if current is not None and current.cancelling():
                raise
        if current is not None and current.cancelling():
            # Cancelled during the drain, after the probe reported: still a cancellation.
            raise asyncio.CancelledError

    @asynccontextmanager
    async def hold(
        self, lock: asyncio.Lock, *, holder: HolderLabel, lock_label: str
    ) -> AsyncIterator[None]:
        """Hold ``lock`` under this budget for the body's duration."""
        await self.acquire(lock, holder=holder, lock_label=lock_label)
        try:
            yield
        finally:
            lock.release()

    @staticmethod
    def _label(holder: HolderLabel) -> str | None:
        """Read ``holder`` now (a resolver, not the snapshot from request entry)."""
        return holder() if callable(holder) else holder

    def _busy(
        self, holder: HolderLabel, lock_label: str, wait_budget: float
    ) -> LifecycleBusyError:
        """Build and log the refusal for a lock that stayed held past the budget."""
        # Resolved at refusal time: when an earlier waiter took over from the
        # operation this request first queued behind, THAT is what blocks it.
        resolved = self._label(holder)
        # Milliseconds are plenty for a diagnostic and keep "0.02s" readable
        # instead of "0.0199912s" — the deadline started a few microseconds ago.
        wait_budget = round(wait_budget, 3)
        logger.warning(
            "lifecycle: %s gave up after a %gs budget — %s still holds the %s; "
            "refusing with lifecycle_busy",
            self.operation,
            wait_budget,
            resolved or "an unlabeled operation",
            lock_label,
        )
        return LifecycleBusyError(
            f"{self.operation} was not started: "
            f"{resolved or 'another lifecycle operation'} holds the {lock_label} "
            f"(wait budget {wait_budget:g}s)",
            holder=resolved,
            wait_budget=wait_budget,
        )


def _strata_surface():
    """Return the Strata lifecycle surface, imported on use.

    ``caretaker.strata`` imports :func:`parse_model_id` from this module, so a
    module-level import here would be circular. Resolving it at call time also
    keeps the dependency one-directional: the llama engine asks the Strata
    surface a question, never the other way round.
    """
    from . import strata

    return strata


def _strata_engine_ownership(surface) -> bool | None:
    """Return whether the engine's child handle belongs to this process.

    ``True`` only on positive evidence: the surface's own ownership record *and*
    the adapter object the handle lives on. ``False`` when the surface disclaims
    the engine. ``None`` when the record cannot be read — an absent or
    non-boolean record is "unknown", never "mine": the fail-safe direction in
    :meth:`Caretaker._probe_strata_engine` turns that into a refusal instead of
    a kill.
    """
    owns = getattr(surface, "_owns_engine", None)
    if owns is False:
        return False
    if owns is True and getattr(surface, "_process", None) is not None:
        return True
    return None


async def _strata_engine_ready(surface) -> bool | None:
    """Probe the Strata adapter for readiness; ``None`` when it cannot answer.

    Uses the adapter the surface itself drives rather than ``status_strata()``:
    the status report also resolves the model catalog through the injected
    manager, and an exclusivity probe has no business reading a catalog — let
    alone building a manager on a host that never configured one. The surface's
    own accessor builds only the *adapter object* (no process, no socket), so a
    probe can never start an engine; readiness stays the adapter's answer.
    """
    adapter = getattr(surface, "_process", None)
    if adapter is None:
        builder = getattr(surface, "_process_or_new", None)
        adapter = builder() if builder is not None else None
    if adapter is None:
        raise RuntimeError("the Strata surface exposes no adapter to probe")
    ready = await adapter.health_ok()
    return ready if isinstance(ready, bool) else None


def _strata_engine_refusal(model_name: str, verdict: str) -> StrataEngineConflictError:
    """Build the typed refusal for a serving engine this load may not clear.

    ``verdict`` decides both the code and what the caller can do about it: a
    foreign or unreadable engine needs a human (this process will not kill what
    it cannot sign for), while an engine that reappeared inside the swap window
    only needs a retry.
    """
    if verdict == STRATA_OWNED:
        return StrataEngineConflictError(
            f"model {model_name!r} was not loaded: the Strata engine this caretaker "
            "started began serving between the engine swap and this load, so the GPU "
            "is not free — refusing rather than putting two engines on it",
            model=model_name,
            ownership=STRATA_OWNED,
            action=(
                "retry the request: the next call stops that engine before it loads, "
                "because this caretaker owns it"
            ),
        )
    if verdict == STRATA_FOREIGN:
        return StrataEngineConflictError(
            f"model {model_name!r} was not loaded: a Strata engine is serving and this "
            "caretaker did not start it, so it will not stop it — an engine whose child "
            "handle this process cannot sign for is never killed",
            model=model_name,
            ownership=STRATA_FOREIGN,
            action=(
                "stop the externally started Strata engine where it was launched, then "
                "retry; caretaker only takes ownership of engines it starts itself "
                "(POST /strata/ensure)"
            ),
        )
    return StrataEngineConflictError(
        f"model {model_name!r} was not loaded: whether a Strata engine is serving could "
        "not be established (an unreadable readiness probe, or an ownership record this "
        "process cannot read), so the GPU cannot be proven free and an engine that may "
        "not be ours is never stopped",
        model=model_name,
        ownership=STRATA_UNKNOWN,
        action=(
            "check GET /strata/status, stop any Strata engine where it was launched, "
            "then retry"
        ),
    )


def _strata_stop_refusal(model_name: str, detail: str) -> StrataEngineConflictError:
    """Build the refusal for an owned engine that did not actually go away."""
    return StrataEngineConflictError(
        f"model {model_name!r} was not loaded: the Strata engine this caretaker started "
        f"did not stop ({detail}), so the GPU is still held and two engines cannot share it",
        model=model_name,
        code=CODE_STRATA_ENGINE_STOP_FAILED,
        ownership=STRATA_OWNED,
        action="release the engine (POST /strata/release, or GET /strata/status first) and retry",
    )


def _basalt_surface():
    """Return the Basalt lifecycle surface, imported on use.

    ``caretaker.basalt`` imports :class:`AdmissionBudget`, the busy error and
    :func:`parse_model_id` from this module, so a module-level import here would
    be circular. Resolving it at call time keeps the dependency one-directional:
    the llama engine asks the Basalt surface a question, never the other way
    round.
    """
    from . import basalt

    return basalt


def _remaining_budget(deadline: float | None) -> float | None:
    """Seconds left until ``deadline``, or ``None`` when the wait is unbounded.

    One request's admission budget is a wall-clock deadline shared by every
    lock it has to take (caretaker#65, and the shared peer/lifecycle budget in
    :meth:`Caretaker.switch_model`, review 5055811969): a stage that spent the
    allowance must not hand the next stage a fresh one.
    """
    if deadline is None:
        return None
    return max(0.0, deadline - time.monotonic())


def _basalt_ownership_state(surface) -> bool:
    """Whether the Basalt surface still carries an ownership/process record.

    The witness consulted when ``status_basalt()`` itself raises. In current
    ``basalt.py`` neither ``CODE_NOT_CONFIGURED`` nor ``FileNotFoundError``
    escapes that call (``_models_payload``/``_health_payload`` catch every
    exception from ``base_url()``, ``_snapshot`` catches ``BasaltLifecycleError``
    and ``_reported_version`` catches everything from the version probe), so a
    raise with a live tree is hypothetical today. If it ever happens, a raise
    while this process may still hold a tree on the GPU is ``unknown`` (refuse),
    never the not-configured ``absent`` (caretaker#97 review 5055705742).
    ``_owns_engine`` and a non-``None`` ``_process`` are both checked, mirroring
    ``basalt._release_locked``'s own ownership test.
    """
    return (
        getattr(surface, "_owns_engine", None) is True
        or getattr(surface, "_process", None) is not None
    )


async def _probe_basalt_engine(surface, model_name: str) -> _BasaltProbe:
    """Read what the Basalt surface reports, fail-safe on anything unreadable.

    ``status_basalt()`` is the surface's live, read-only status answer (``up``,
    ``owned``, ``ready``, ``model``, ``pid``): it reconciles an exited tree and
    probes the engine port, never starting or stopping anything. A host with no
    Basalt configuration is reported *inside* that snapshot (``config_error``)
    rather than raised, so that case is "absent" too — a llama load on a host
    that never configured Basalt must proceed normally.

    Ownership decides, readiness only corroborates, exactly like the Strata
    probe: an owned tree that is not ready still holds its memory (mid-load or
    wedged), so it is released either way; ownership that cannot be read while
    something serves is ``unknown`` and refuses. Evidence on the device outranks
    the configuration state: an owned or serving engine is never reclassified as
    absent because its config became unreadable (caretaker#97 review 5055670164).
    The same rule covers a raising probe: only ``CODE_NOT_CONFIGURED`` or
    ``FileNotFoundError`` with no ownership/process record is ``absent``; either
    of those while such a record exists, and any other exception, is ``unknown``
    (reviews 5055705742, 5055766403).
    """
    try:
        snapshot = await surface.status_basalt()
    except surface.BasaltLifecycleError as exc:
        if (
            exc.code == surface.CODE_NOT_CONFIGURED
            and not _basalt_ownership_state(surface)
        ):
            # Not configured with no tree this process could be holding: nothing
            # to clear, so the llama load proceeds normally.
            return _BasaltProbe(BASALT_ABSENT)
        logger.warning(
            "Engine exclusivity: the Basalt status probe failed (%s: %r)%s — "
            "refusing to load llama model '%s' while a second engine cannot be "
            "ruled out",
            exc.code,
            exc,
            " while an ownership/process record exists"
            if _basalt_ownership_state(surface)
            else "",
            model_name,
        )
        return _BasaltProbe(BASALT_UNKNOWN)
    except FileNotFoundError:
        if not _basalt_ownership_state(surface):
            # The absent-configuration case reached through a path that resolves
            # before it can report the typed error, with no tree of ours.
            return _BasaltProbe(BASALT_ABSENT)
        logger.warning(
            "Engine exclusivity: the Basalt status probe raised FileNotFoundError "
            "while an ownership/process record exists — refusing to load llama "
            "model '%s' while a second engine cannot be ruled out",
            model_name,
        )
        return _BasaltProbe(BASALT_UNKNOWN)
    except Exception as exc:  # noqa: BLE001 — an unreadable probe refuses
        logger.warning(
            "Engine exclusivity: the Basalt status probe failed (%r) — refusing "
            "to load llama model '%s' while a second engine cannot be ruled out",
            exc,
            model_name,
        )
        return _BasaltProbe(BASALT_UNKNOWN)
    if not isinstance(snapshot, Mapping):
        return _BasaltProbe(BASALT_UNKNOWN)
    up = snapshot.get("up")
    owned = snapshot.get("owned")
    ready = snapshot.get("ready")
    model = snapshot.get("model")
    pid = snapshot.get("pid")
    serving = ready if isinstance(ready, bool) else None
    reported_model = model if isinstance(model, str) else None
    reported_pid = pid if isinstance(pid, int) and not isinstance(pid, bool) else None
    if owned is True:
        # Positively ours: release it whether or not it reports ready. Readiness
        # is not a footprint witness — a tree that is still loading or wedged
        # holds its VRAM while answering "not ready" (caretaker#97's collision
        # is an engine on the device, not one serving requests). Ownership is
        # decided before the configuration state on purpose: a config that
        # vanished or rotated while the tree runs must not hide it.
        return _BasaltProbe(BASALT_OWNED, serving, reported_model, reported_pid)
    if not isinstance(up, bool):
        return _BasaltProbe(BASALT_UNKNOWN)
    if up:
        # Something answers on the engine port. That is never "absent", even
        # when the config cannot be read (a config rotating away while a tree
        # serves): a foreign engine is refused as foreign, and an unreadable
        # ownership record with something serving is the fail-safe refusal.
        return _BasaltProbe(
            BASALT_FOREIGN if owned is False else BASALT_UNKNOWN,
            serving,
            reported_model,
            reported_pid,
        )
    # Nothing is proven on the device. A host with no Basalt configuration lands
    # here too (up False, owned False, config_error set), so "not configured" is
    # absent without needing its own branch — and nothing to sign for is not a
    # conflict.
    return _BasaltProbe(
        BASALT_ABSENT,
        serving,
        reported_model,
        reported_pid,
    )


def _basalt_engine_refusal(
    model_name: str, verdict: str
) -> StrataEngineConflictError:
    """Build the typed refusal for a Basalt engine this load may not clear.

    ``verdict`` decides both ownership and what the caller can do about it: a
    foreign or unreadable engine needs a human (this process will not kill what
    it cannot sign for), while an engine that reappeared inside the swap window
    only needs a retry.
    """
    if verdict == BASALT_OWNED:
        return StrataEngineConflictError(
            f"model {model_name!r} was not loaded: the Basalt engine this caretaker "
            "started began serving between the engine swap and this load, so the GPU "
            "is not free — refusing rather than putting two engines on it",
            model=model_name,
            engine="basalt",
            code=CODE_BASALT_ENGINE_RUNNING,
            ownership=BASALT_OWNED,
            action=(
                "retry the request: the next call stops that engine before it loads, "
                "because this caretaker owns it"
            ),
        )
    if verdict == BASALT_FOREIGN:
        return StrataEngineConflictError(
            f"model {model_name!r} was not loaded: a Basalt engine is serving and this "
            "caretaker did not start it, so it will not stop it — an engine whose child "
            "handle this process cannot sign for is never killed",
            model=model_name,
            engine="basalt",
            code=CODE_BASALT_ENGINE_RUNNING,
            ownership=BASALT_FOREIGN,
            action=(
                "stop the externally started Basalt engine where it was launched, then "
                "retry; caretaker only takes ownership of engines it starts itself "
                "(POST /basalt/release frees a Basalt engine this caretaker started)"
            ),
        )
    return StrataEngineConflictError(
        f"model {model_name!r} was not loaded: whether a Basalt engine is serving could "
        "not be established (an unreadable readiness probe, or an ownership record this "
        "process cannot read), so the GPU cannot be proven free and an engine that may "
        "not be ours is never stopped",
        model=model_name,
        engine="basalt",
        code=CODE_BASALT_ENGINE_RUNNING,
        ownership=BASALT_UNKNOWN,
        action=(
            "check GET /basalt/status, stop any Basalt engine where it was launched, "
            "then retry"
        ),
    )


def _basalt_stop_refusal(model_name: str, detail: str) -> StrataEngineConflictError:
    """Build the refusal for an owned Basalt engine that did not actually go away."""
    return StrataEngineConflictError(
        f"model {model_name!r} was not loaded: the Basalt engine this caretaker started "
        f"did not stop ({detail}), so the GPU is still held and two engines cannot share it",
        model=model_name,
        engine="basalt",
        code=CODE_BASALT_ENGINE_STOP_FAILED,
        ownership=BASALT_OWNED,
        action="release the engine (POST /basalt/release, or GET /basalt/status first) and retry",
    )


class ServerProcess(ABC):
    """Abstracts how caretaker starts/stops a llama-server backend.

    Phase A ships two implementations: :class:`SystemdServerProcess` (the
    default on Linux, controlling the ``llama-server`` systemd unit) and
    :class:`DirectServerProcess` (spawns ``LLAMA_SERVER_BIN`` directly as a
    subprocess — used for tests and as a fallback; the Windows/NSSM impl in
    Phase E). The manager also routes crash-detection introspection through
    this interface so the lifecycle logic stays generic.
    """

    @abstractmethod
    async def start(self) -> None:
        """Start llama-server."""

    @abstractmethod
    async def stop(self) -> None:
        """Stop llama-server."""

    async def health_ok(self, url: str = SERVER_URL) -> bool:
        """Return True when the managed llama-server at ``url`` accepts requests."""
        try:
            async with httpx.AsyncClient(timeout=DEFAULT_HEALTH_TIMEOUT) as client:
                resp = await client.get(f"{url}/health")
            return resp.status_code == 200
        except Exception:  # noqa: BLE001
            return False

    async def is_running(self) -> bool | None:
        """Return whether the backend's process/service is actually running.

        ``True`` on positive evidence, ``False`` only when the process or
        service is provably absent, and ``None`` when liveness cannot be
        determined. HTTP ``/health`` is NOT process liveness: a hung or
        still-loading backend fails that probe while its process still holds
        GPU memory, so callers must treat ``None`` as "may be running" and
        attempt a stop rather than assume nothing is there.
        """
        return None

    async def restart_count(self) -> int:
        """Return the service's restart counter (systemd NRestarts)."""
        return 0

    async def is_failed(self) -> bool:
        """Return True when the managed service entered a failed state."""
        return False

    async def crash_error(self) -> str:
        """Return a human-readable crash/reason string from the last run."""
        return "Unknown error (no crash-log source available)"

    async def service_exit_code(self) -> int | None:
        """Return the last run's exit code, if known."""
        return None

    async def service_signal(self) -> str | None:
        """Return the signal that killed the last run, if it was killed by one.

        ``None`` means "not a signal death, or not knowable from this backend".
        A backend that reports a signal death as a plain exit status (systemd
        puts the *signal number* in ``ExecMainStatus``) must override this, or
        the death is indistinguishable from an ordinary non-zero exit.
        """
        return None


_SYSTEMCTL_UNIT_NOT_LOADED = re.compile(r"\bUnit\b.*\bnot loaded\b", re.IGNORECASE)
_SYSTEMCTL_FAILURE_RC = re.compile(r"\brc=(-?\d+)\b")
_SYSTEMD_RUNNING_STATES = frozenset({"active", "activating", "reloading", "deactivating"})
_SYSTEMD_ABSENT_STATES = frozenset({"inactive"})


def _is_unit_not_loaded_message(detail: str) -> bool:
    """Return True for systemd's ``Unit <name> not loaded`` stop error text."""
    return bool(_SYSTEMCTL_UNIT_NOT_LOADED.search(detail))


def _is_unit_not_loaded_error(exc: BaseException) -> bool:
    """Return True when a stop failure really means the unit is already stopped.

    ``systemctl stop`` on a unit that is not loaded exits rc=5 with
    ``Failed to stop ...: Unit ... not loaded.`` — nothing is running, so the
    stop succeeded in effect. Keep every other ``RuntimeError``/``OSError``
    (another rc, another stderr) as the genuine failure it is, message intact.
    """
    if not isinstance(exc, (RuntimeError, OSError)):
        return False
    text = str(exc)
    if not _is_unit_not_loaded_message(text):
        return False
    match = _SYSTEMCTL_FAILURE_RC.search(text)
    return match is None or int(match.group(1)) == 5


class SystemdServerProcess(ServerProcess):
    """Linux systemd backend: ``sudo systemctl start|stop llama-server``.

    Uses ``asyncio.create_subprocess_exec`` (no shell, no f-string injection)
    exactly like the guardian's ``_stop_server``/``_start_server``. The unit
    name is configurable (``CARETAKER_SYSTEMD_SERVICE``, default
    ``llama-server``).
    """

    def __init__(self, service: str = SYSTEMD_SERVICE) -> None:
        self.service = service

    async def _run_systemctl(self, action: str) -> None:
        """Run ``sudo systemctl <action> <service>`` and surface failures.

        A non-zero exit (unit missing, sudo denied, …) must not be swallowed
        silently: the caller (switch_model / unload / stop) needs to know the
        backend did not actually start or stop. One exception is the
        already-stopped state: ``systemctl stop`` on a unit that is not loaded
        (rc=5, "Unit ... not loaded") means there is nothing to stop, so it is
        treated as success rather than as a failed stop.
        """
        proc = await asyncio.create_subprocess_exec(
            "sudo", "systemctl", action, self.service,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await proc.communicate()
        if proc.returncode != 0:
            detail = stderr.decode(errors="replace").strip() or "(no stderr)"
            if action == "stop" and proc.returncode == 5 and _is_unit_not_loaded_message(detail):
                logger.info(
                    "systemctl stop %s: unit not loaded (already stopped): %s",
                    self.service,
                    detail,
                )
                return
            raise RuntimeError(
                f"systemctl {action} {self.service} failed "
                f"(rc={proc.returncode}): {detail}"
            )

    async def start(self) -> None:
        await self._run_systemctl("start")

    async def stop(self) -> None:
        await self._run_systemctl("stop")

    async def is_running(self) -> bool | None:
        """Ask systemd whether the unit has a live process (``is-active``).

        ``active``/``activating``/``reloading``/``deactivating`` mean a process
        may still be alive; ``inactive`` (including a not-found or masked unit,
        which reports ``inactive``) proves there is none. Anything else —
        including ``failed`` and a probe failure — is unknown and
        conservatively treated as "may be running" by the caller.
        """
        try:
            proc = await asyncio.create_subprocess_exec(
                "systemctl", "is-active", self.service,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await proc.communicate()
        except Exception:  # noqa: BLE001 - introspection is best-effort
            return None
        state = stdout.decode(errors="replace").strip()
        if state in _SYSTEMD_RUNNING_STATES:
            return True
        if state in _SYSTEMD_ABSENT_STATES:
            return False
        return None

    async def restart_count(self) -> int:
        """Read ``NRestarts`` from systemd for the llama-server unit."""
        try:
            proc = await asyncio.create_subprocess_exec(
                "systemctl", "show", self.service, "--property=NRestarts", "--no-pager",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await proc.communicate()
            # Output like: NRestarts=16
            val = stdout.decode().strip().split("=")[-1]
            return int(val)
        except Exception:  # noqa: BLE001
            return 0

    async def is_failed(self) -> bool:
        """Return True when the systemd unit is in a failed state."""
        try:
            proc = await asyncio.create_subprocess_exec(
                "systemctl", "is-failed", self.service,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await proc.communicate()
            return stdout.decode().strip() == "failed"
        except Exception:  # noqa: BLE001
            return False

    async def crash_error(self) -> str:
        """Extract relevant error lines from journalctl for the last run."""
        try:
            proc = await asyncio.create_subprocess_exec(
                "journalctl", "-u", self.service, "-n", "120", "--no-pager", "-o", "cat",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await proc.communicate()
            lines = stdout.decode().strip().splitlines()
            return self._extract_crash_error_from_lines(lines)
        except Exception as e:  # noqa: BLE001
            return f"Failed to read crash logs: {e}"

    async def service_exit_code(self) -> int | None:
        """Read ``ExecMainStatus`` from systemd (last run's exit code)."""
        try:
            proc = await asyncio.create_subprocess_exec(
                "systemctl", "show", self.service, "--property=ExecMainStatus", "--no-pager",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await proc.communicate()
            # Output like: ExecMainStatus=1
            val = stdout.decode().strip().split("=")[-1]
            return int(val)
        except Exception:  # noqa: BLE001
            return None

    async def service_signal(self) -> str | None:
        """Return the signal name when systemd reports a signal death.

        ``ExecMainStatus`` holds the **signal number** for a signal death (9 for
        SIGKILL), not the shell-encoded 128+N — so a bare status cannot be told
        apart from an ordinary exit code. ``ExecMainCode`` is what distinguishes
        them: 1 = exited, 2 = killed by a signal, 3 = killed and dumped core.
        Only 2 and 3 are signal deaths.
        """
        try:
            proc = await asyncio.create_subprocess_exec(
                "systemctl", "show", self.service,
                "-p", "ExecMainCode", "-p", "ExecMainStatus",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await proc.communicate()
        except Exception:  # noqa: BLE001 - introspection must never raise
            return None
        fields: dict[str, str] = {}
        for line in stdout.decode(errors="replace").splitlines():
            key, _, value = line.partition("=")
            fields[key.strip()] = value.strip()
        try:
            code = int(fields.get("ExecMainCode", ""))
            status = int(fields.get("ExecMainStatus", ""))
        except ValueError:
            return None
        if code not in (2, 3):
            return None
        return _signal_name(status)

    @staticmethod
    def _extract_crash_error_from_lines(lines: list[str]) -> str:
        """Summarize the most relevant llama-server crash lines from logs."""
        error_keywords = [
            "cudamalloc failed",
            "cuda error",
            "out of memory",
            "failed to load model",
            "failed to allocate",
            "failed to fit params to free device memory",
            "cannot meet free memory targets",
            "failed to initialize the context",
            "failed to allocate compute pp buffers",
            "error loading model",
            "unknown model architecture",
            "alloc_tensor_range: failed",
            "graph_reserve: failed",
            "segmentation fault",
            "core dumped",
            "exiting due to",
            # Argument rejection happens *before* any model work, so these lines
            # are the whole cause of a failed start. llama-server prints
            # ``error while handling argument "--slot-save-path": not a
            # directory: /home/flip/llama_slots`` and exits 1 (issue #30); none
            # of the patterns above matched it, so /ensure reported the useless
            # "Unknown error (no recognizable error pattern in logs)".
            "error while handling argument",
            "unrecognized argument",
            "not a directory:",
            # The launcher's own fatal pre-flight lines. Substring form (not
            # only the "ERROR:" prefix rule below) so they still match when the
            # journal format prefixes them with ``process[pid]:``.
            "cannot create the llama-server slots directory",
            "cannot use the llama-server slots directory",
        ]

        error_lines: list[str] = []
        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue
            lower = line.lower()
            # The launcher (scripts/start_llama.sh) reports its own fatal
            # pre-flight failures as "ERROR: ..." on stderr — a missing
            # --slot-save-path directory or an unrunnable binary. When
            # llama-server is never exec'd those lines are the entire cause, so
            # they must not be filtered out as noise (issue #30). Strip
            # journald's ``process[pid]:`` prefix first: otherwise only the
            # path-bearing line matches a keyword and the separate reason line
            # ("permission denied ...") is dropped. Only a real, line-leading
            # prefix counts: matching ``]:`` anywhere in the line mistook a
            # bracketed path (``/tmp/slots]:x/``) for one and silently dropped
            # the message's ``ERROR:`` classification.
            journald_prefix = _JOURNALD_PREFIX.match(line)
            message = line[journald_prefix.end() :] if journald_prefix else line
            fatal_prefix = message.lower().startswith("error:")
            if (fatal_prefix or any(keyword in lower for keyword in error_keywords)) and (
                not error_lines or error_lines[-1] != line
            ):
                error_lines.append(line)

        if error_lines:
            return " | ".join(error_lines[-6:])
        return "Unknown error (no recognizable error pattern in logs)"


class DirectServerProcess(ServerProcess):
    """Spawn ``LLAMA_SERVER_BIN`` with the args caretaker just wrote.

    Reads ``CURRENT_MODEL_ARGS_FILE`` (written by ``_write_server_args``) and
    splits it into an argv array for ``create_subprocess_exec`` (no shell).
    The process runs in its own session/group so ``stop`` can terminate the
    whole group (covering worker children too). Used for tests and as a
    non-systemd fallback; the Windows impl lands in Phase E.

    Crash introspection is unavailable (no systemd/journalctl) → the abstract
    defaults (0/False/"Unknown") apply.
    """

    def __init__(self, binary: str = str(LLAMA_SERVER_BIN)) -> None:
        self.binary = binary
        self.process: asyncio.subprocess.SubprocessTransport | None = None
        self._proc: Any | None = None

    async def start(self) -> None:
        args_text = CURRENT_MODEL_ARGS_FILE.read_text().strip()
        argv = [self.binary, *shlex.split(args_text)]
        self._proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )

    async def stop(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.returncode is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception:  # noqa: BLE001
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except TimeoutError:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except Exception:  # noqa: BLE001
                    proc.kill()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                except TimeoutError:
                    pass
        self._proc = None

    async def is_running(self) -> bool | None:
        """A direct child is live while its handle exists and has not exited."""
        proc = self._proc
        if proc is None:
            return None  # no handle: nothing this process owns is provable either way
        return proc.returncode is None


def _default_server_process() -> ServerProcess:
    """Return the default ServerProcess on this platform.

    systemd is the default on Linux (production). Windows (F6, Phase E) gets
    :class:`WindowsDirectServerProcess` (spawns llama-server.exe directly,
    tree-killed via taskkill — no killpg/systemd there).
    ``DirectServerProcess`` remains the non-systemd Linux fallback and the
    test double.
    """
    if sys.platform == "win32":
        from .windows_process import WindowsDirectServerProcess

        return WindowsDirectServerProcess()
    return SystemdServerProcess()


def _parse_server_url(url: str = "") -> tuple[str, int | None]:
    """Split a server URL into (host, port) for ``--host``/``--port``.

    e.g. ``http://127.0.0.1:11440`` → ``("127.0.0.1", 11440)``. A missing port
    yields None (in which case `--port` is omitted). Defaults to the current
    ``SERVER_URL`` value (env honored at call time).
    """
    from urllib.parse import urlparse

    parsed = urlparse(url or server_url())
    host = parsed.hostname or "127.0.0.1"
    return host, parsed.port


def _read_optional_int_knob(
    config_path: str | None,
    key: str,
    *,
    reader: str,
) -> int | None:
    """Read one optional integer knob from the caretaker models YAML root.

    This is the single reader for the numeric knobs in that file. Before it,
    each knob had its own copy of this logic and they drifted: ``health_polls``
    learned to survive non-finite floats while ``vram_limit_mb`` did not, so
    ``vram_limit_mb: .inf`` aborted the daemon at boot with ``OverflowError``
    from ``int()`` (issue #17) — the reader runs in ``__init__``, so a bad knob
    took the whole unit down instead of being ignored.

    Contract, identical for every knob that uses it: absent, unreadable,
    non-integer and non-finite → ``None`` with exactly one warning, which means
    "not configured" and leaves the built-in default in force. A parse error
    never blocks construction or a hot-reload status call.
    """
    import yaml as _yaml

    try:
        path = Path(config_path) if config_path else config_mod.models_file_path()
        with path.open(encoding="utf-8") as fh:
            data = _yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            return None
        raw = data.get(key)
    except Exception:  # noqa: BLE001 - best-effort config read
        return None
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: a non-finite float (``.inf``/``-.inf``/``.nan``) is not
        # an integer knob value either. This is the one branch that must never
        # be narrowed per knob — see the docstring and issue #17.
        logger.warning("Ignoring invalid %s=%r in %s (%s)", key, raw, path, reader)
        return None


def _yaml_vram_limit_mb(config_path: str | None) -> int | None:
    """Read an optional ``vram_limit_mb`` from the models YAML root.

    A caretaker may declare its VRAM budget at the top of its own
    ``models.local.settings.yaml`` (the same document that holds ``models``).
    ``None`` (no field / unreadable / non-numeric / non-finite) means "not
    configured" → the caretaker enforces no VRAM slot. Best-effort: a parse
    error never blocks construction.
    """
    return _read_optional_int_knob(config_path, "vram_limit_mb", reader="vram limit")


def _read_health_polls(config_path: str | None) -> int | None:
    """Read the top-level ``health_polls`` from the caretaker models file.

    Large GGUFs (e.g. the 125B Flash-Next MoE) can take 200-300 s to reach
    ``/health``, which exceeds the built-in default and makes ``/ensure``
    abort (and stop the unit) before the load ever finishes. This knob lets a
    host config raise the ensure health-wait without code changes. Same
    best-effort contract as ``_yaml_vram_limit_mb``: absent/unreadable/
    non-integer/non-finite → ``None`` (the built-in default stays in force).
    Callers run this on the live daemon (boot AND after a hot-reload), so a bad
    knob must never break a status/switch/unload call.
    """
    return _read_optional_int_knob(config_path, "health_polls", reader="ensure health wait")


def _llama_gpu_wait_seconds() -> float:
    """Seconds to wait for ComfyUI's asynchronous ``/free`` to take effect.

    Reads ``CARETAKER_LLAMA_GPU_WAIT_SECONDS`` at call time (like the other
    lifecycle env knobs, so tests and environment updates take effect without
    manager state). Unset/empty → :data:`DEFAULT_LLAMA_GPU_WAIT_SECONDS`;
    ``0`` disables the drain/stability wait and keeps the legacy ``/free`` +
    1 s path. Invalid, non-finite (``inf``/``nan``), negative or above
    :data:`MAX_LLAMA_GPU_WAIT_SECONDS` values fall back to the default with a
    logged warning — never silently, and never an effectively infinite wait.
    """
    raw = os.environ.get("CARETAKER_LLAMA_GPU_WAIT_SECONDS", "").strip()
    if not raw:
        return DEFAULT_LLAMA_GPU_WAIT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0 or value > MAX_LLAMA_GPU_WAIT_SECONDS:
        logger.warning(
            "invalid CARETAKER_LLAMA_GPU_WAIT_SECONDS=%r; using default %s",
            raw,
            DEFAULT_LLAMA_GPU_WAIT_SECONDS,
        )
        return DEFAULT_LLAMA_GPU_WAIT_SECONDS
    return value


def _parse_free_memory_mb(text: str) -> tuple[int, ...] | None:
    """Parse ``nvidia-smi --query-gpu=memory.free`` CSV into one int per GPU."""
    values: list[int] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            free_mb = int(stripped)
        except ValueError:
            return None
        if free_mb < 0:
            return None
        values.append(free_mb)
    return tuple(values) if values else None


async def _gpu_free_memory_snapshot() -> tuple[int, ...] | None:
    """Read free VRAM (MiB) per GPU via nvidia-smi; None on any failure."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except Exception:  # noqa: BLE001 — a diagnostic probe must never break a load
        return None
    try:
        out, _ = await asyncio.wait_for(
            proc.communicate(), timeout=GPU_VRAM_PROBE_TIMEOUT_S
        )
    except TimeoutError:
        with suppress(Exception):
            proc.kill()
        with suppress(Exception):
            await proc.wait()
        return None
    except BaseException:
        # Cancellation/interrupts: never leave the probe child running.
        with suppress(Exception):
            proc.kill()
        with suppress(Exception):
            await proc.wait()
        raise
    if proc.returncode != 0:
        return None
    return _parse_free_memory_mb(out.decode(errors="replace"))


def _is_non_empty_string(value: object) -> bool:
    """True only for a string with something other than whitespace in it."""
    return isinstance(value, str) and bool(value.strip())


# --------------------------------------------------- model → engine variants
# One model name may be served by MORE THAN ONE engine (issue #46). The flat
# entry stays exactly what it always was — a single ``llama`` variant — so every
# existing models file keeps working with no migration; ``engines:`` adds named
# variants underneath the SAME name, and ``default_engine`` says which variant
# answers the bare name:
#
#     qwen4-35b-a3b:
#       default_engine: llama
#       engines:
#         llama: {path: ..., ngl: 99}
#         strata:
#           engine: strata
#           # every field the profile generator requires: STRATA_REQUIRED_*_FIELDS
#           strata: {model: ..., data_dir: ..., cwd: ..., tokenizer: ...,
#                    gpu: [...], layer_split: ...}
#
# The identity the rest of the system keys on is ``(name, engine)`` — never the
# file that declared the entry — so the future second models file
# (``models.strata.settings.yaml``) merges on that pair, not on the name.
KNOWN_MODEL_ENGINES: tuple[str, ...] = ("llama", "strata", "basalt")
    # `basalt` joined the set with its own lifecycle surface (caretaker#66): the
    # catalogue must recognise the engine name even though the engine is started by
    # `/basalt/ensure` and not by this manager.
# The engine an entry is served by when it declares none: the historical flat
# form, and the reason a plain entry needs no ``engines`` block at all.
DEFAULT_MODEL_ENGINE = "llama"
# Separator between a model name and an engine variant in an exported id. ``@``
# is URL-safe in a path segment (RFC 3986), shell-safe, and absent from every
# model name — see issue #46 for the alternatives that collide.
MODEL_ID_ENGINE_SEPARATOR = "@"
# The ``strata`` block fields ``caretaker.strata_profile`` refuses an entry
# without, in the two kinds the generator itself asks for. ``model`` and
# ``data_dir`` are the entry's identity and ``cwd``/``tokenizer`` are engine
# inputs: all four are required as non-empty strings. ``gpu`` and ``layer_split``
# are copied into the profile verbatim, so the generator only requires them to be
# present — an absent, ``null`` or blank value is refused rather than defaulted.
# The generator is the stricter truth — it also refuses a missing ``engine`` on
# the entry itself and a non-mapping ``strata`` block — so the gate below asks for
# exactly these lists. A field the generator starts requiring must be added here,
# or a config that can only fail at generation gets published as available
# (caretaker#52); ``tests/test_strata_gate_parity.py`` pins both lists against the
# generator rather than trusting this comment.
STRATA_REQUIRED_STRING_FIELDS: tuple[str, ...] = ("model", "data_dir", "cwd", "tokenizer")
STRATA_REQUIRED_PRESENT_FIELDS: tuple[str, ...] = ("gpu", "layer_split")


def parse_model_id(model_id: str) -> tuple[str, str | None]:
    """Split an exported model id into ``(name, engine)``.

    Applies the issue #46 parse rule: split on the LAST separator, and treat the
    tail as an engine suffix ONLY when it names a known engine. An unknown tail
    is not a suffix — the whole string stays the model name, because silently
    reinterpreting ``qwen4@vllm`` as "``qwen4`` on the default engine" would
    serve a model the caller never asked for. Rejecting such an id is the
    catalog resolver's job (a clean ``404``), not this parser's.

    ``engine`` is ``None`` for an id without a known suffix.

    >>> parse_model_id("qwen4-35b-a3b@strata")
    ('qwen4-35b-a3b', 'strata')
    >>> parse_model_id("qwen4-35b-a3b")
    ('qwen4-35b-a3b', None)
    >>> parse_model_id("qwen4@vllm")
    ('qwen4@vllm', None)
    """
    head, separator, tail = model_id.rpartition(MODEL_ID_ENGINE_SEPARATOR)
    if separator and tail in KNOWN_MODEL_ENGINES:
        return head, tail
    return model_id, None


def exported_model_ids(name: str, entry: Mapping[str, Any]) -> list[str]:
    """Return the model ids one catalog entry offers, bare name first.

    A flat entry (no ``engines``) is one llama variant and exports exactly its
    own name — the unchanged historical behavior. An entry with ``engines``
    exports the bare name (which ``default_engine`` answers) plus
    ``name@<engine>`` for EVERY variant, the default included, so a client can
    pin an engine explicitly or take the default by asking for the bare name.

    Only ids for a well-formed entry are meaningful; :func:`_config_validation_errors`
    is what refuses a malformed one before it reaches a running config, so a
    non-mapping or empty ``engines`` merely falls back to the flat answer.
    """
    engines = entry.get("engines") if isinstance(entry, Mapping) else None
    if not isinstance(engines, dict) or not engines:
        return [name]
    return [name, *(f"{name}{MODEL_ID_ENGINE_SEPARATOR}{engine}" for engine in engines)]


def resolve_model_id(
    model_id: str,
    models: Mapping[str, Any],
) -> tuple[str, str]:
    """Resolve an accepted model id to the ``(name, engine)`` identity.

    The counterpart of :func:`exported_model_ids`, and what a later ``/ensure``
    uses to accept ``name@engine``: a suffixed id yields that variant, a bare
    name yields its entry's default engine — ``default_engine``, or the entry's
    own ``kind`` for a flat ``kind: strata`` entry, or the implicit ``llama``
    for a plain one.

    Round trip: every id :func:`exported_model_ids` emits resolves back to the
    entry that emitted it. That holds because the hot-reload gate refuses a model
    KEY ending in a known engine suffix, so a published catalog cannot contain a
    name the parser would steal for a variant.

    ``models`` is the catalog the id is resolved against — the manager's own
    ``models`` mapping, or any ``name → entry`` mapping a caller holds. An id
    that resolves to no entry (including one whose ``@`` tail is not a known
    engine, so the whole string is the name) keeps the implicit default engine;
    refusing it is the caller's job, since only the caller knows whether the
    pair is exported at all.
    """
    name, engine = parse_model_id(model_id)
    if engine is not None:
        return name, engine
    return name, _default_engine(models.get(name))


def _expected_engines() -> str:
    """The accepted engine names, formatted for an error message."""
    return " or ".join(repr(engine) for engine in KNOWN_MODEL_ENGINES)


def _default_engine(entry: Any) -> str:
    """The engine a bare model name resolves to, given its catalog entry.

    Precedence, and each step is a different form of the same catalog:

    - an ``engines`` entry: ``default_engine`` when it names a usable default,
      otherwise its only variant (which is the default by definition — the
      reason a single-variant entry may omit the field);
    - a FLAT entry: its own ``kind`` discriminator, because ``kind: strata``
      (#43) is a strata entry with no ``engines`` block — reporting it as llama
      would name an engine that does not serve it;
    - anything else: the implicit :data:`DEFAULT_MODEL_ENGINE`, i.e. the
      historical flat llama model and the fallback for a name the catalog does
      not carry (which the caller rejects as unserved).
    """
    if isinstance(entry, Mapping):
        engines = entry.get("engines")
        if isinstance(engines, dict) and engines:
            configured = entry.get("default_engine")
            if _is_non_empty_string(configured):
                return configured
            if len(engines) == 1:
                return next(iter(engines))
            return DEFAULT_MODEL_ENGINE
        kind = entry.get("kind")
        if isinstance(kind, str) and kind in KNOWN_MODEL_ENGINES:
            return kind
    return DEFAULT_MODEL_ENGINE


def llama_variant_config(entry: Any) -> dict[str, Any] | None:
    """The llama-shaped view of a catalog entry, or ``None`` when llama does not serve it.

    A FLAT llama entry *is* that view. An ``engines`` entry contributes its
    ``engines.llama`` variant laid over the entry-level keys — the same shape a flat
    entry has, so the args builder, the launch signature and the identity check keep
    working unchanged instead of learning a second config form.

    This is what makes ``<model>@llama`` real for a model that also serves strata or
    basalt (caretaker#69). Before it, every one of those steps read the ENTRY and the
    entry has no llama ``path``, so the surface refused a variant it could have
    launched. The refusal stays for an entry that declares no llama variant: a
    strata-only model must still never reach the llama args builder.
    """
    if not isinstance(entry, Mapping):
        return None
    engines = entry.get("engines")
    if not isinstance(engines, dict):
        return dict(entry) if _default_engine(entry) == DEFAULT_MODEL_ENGINE else None
    variant = engines.get(DEFAULT_MODEL_ENGINE)
    if not isinstance(variant, Mapping):
        return None
    config = {
        key: value
        for key, value in entry.items()
        if key not in ("engines", "default_engine")
    }
    config.update(variant)
    return config


def _kind_field_errors(label: str, entry: dict, *, kind: str) -> list[str]:
    """Required fields for ONE entry of ``kind`` — the single kind rulebook.

    ``label`` names the checked thing in the message, so the flat form keeps its
    historical wording (``model entry 'x'``) while an engine variant says which
    variant broke (``model entry 'x' engine 'strata'``). Both forms reach the
    same rules: a ``strata`` variant is a ``strata`` entry.

    ``llama`` requires a GGUF ``path``; ``strata`` has no ``path`` at all and
    requires ``engine`` plus the ``strata`` fields the profile generator refuses
    an entry without (:data:`STRATA_REQUIRED_STRING_FIELDS` and
    :data:`STRATA_REQUIRED_PRESENT_FIELDS`); ``basalt`` requires nothing
    because its engine reads its own config, and anything else is refused
    rather than silently defaulted — a typo must not turn a Strata model into a
    llama entry that then fails at switch time.

    The strata field lists are parity with ``caretaker.strata_profile``, not a
    second opinion: that module generates the run profile from this very block, so
    an entry the gate accepts and the generator refuses is published into the
    running catalogue as available and only fails when a client asks for it
    (caretaker#52). The messages name the field, so the repair is a one-line edit.
    """
    errors: list[str] = []
    if kind == "llama":
        if not _is_non_empty_string(entry.get("path")):
            errors.append(f"{label} has no non-empty string 'path'")
    elif kind == "strata":
        if not _is_non_empty_string(entry.get("engine")):
            errors.append(f"{label} (kind: strata) has no non-empty string 'engine'")
        strata = entry.get("strata")
        if not isinstance(strata, dict):
            # One structural refusal instead of one per field: the block is the
            # defect, and naming every absent key would hide that.
            errors.append(f"{label} (kind: strata) has no mapping 'strata' block")
            return errors
        for field in STRATA_REQUIRED_STRING_FIELDS:
            if not _is_non_empty_string(strata.get(field)):
                errors.append(
                    f"{label} (kind: strata) has no non-empty string 'strata.{field}'"
                )
        for field in STRATA_REQUIRED_PRESENT_FIELDS:
            value = strata.get(field)
            # Presence only, exactly like the generator's ``_require_present``:
            # these values are copied verbatim, so any non-blank value (a list, a
            # number, ``auto``) is acceptable and only absence is a defect.
            if value is None or (isinstance(value, str) and not value.strip()):
                errors.append(f"{label} (kind: strata) has no 'strata.{field}'")
    elif kind == "basalt":
        # A basalt variant names the engine and nothing else: the engine serves what its
        # own JSON config declares, so the catalogue has no launch fields to require. A
        # nested block is allowed but must be a mapping, so a typo is refused instead of
        # silently ignored.
        nested = entry.get("basalt")
        if nested is not None and not isinstance(nested, dict):
            errors.append(f"{label} (kind: basalt) has a non-mapping 'basalt' block")
    else:
        errors.append(f"{label} has unknown kind {kind!r}: expected {_expected_engines()}")
    return errors


def _engines_errors(name: str, entry: dict) -> list[str]:
    """Validate an entry that declares ``engines`` (issue #46).

    The variant key IS the engine, so each variant is validated by the kind
    rulebook under its own key (``_kind_field_errors``): a ``strata`` variant
    must carry the same fields as a flat ``kind: strata`` entry (``engine`` plus
    :data:`STRATA_REQUIRED_STRING_FIELDS` and
    :data:`STRATA_REQUIRED_PRESENT_FIELDS`), and adds no parallel rule set.

    Two structural rules, both hard refusals at hot-reload:

    - ``default_engine`` is required once ``engines`` holds more than one
      variant and must name one of them; an entry with a single variant may omit
      it (that variant is the default by definition).
    - the nested ``engines`` form and the flat ``kind``/``path`` fields are
      mutually exclusive. An entry carrying both is ambiguous — two answers to
      "what launches this?" — so it is rejected instead of silently preferring
      one; the flat fields belong to a flat entry, the variants' fields to the
      variant that owns them.
    """
    errors: list[str] = []
    label = f"model entry {name!r}"
    for flat_field in ("kind", "path"):
        if flat_field in entry:
            errors.append(
                f"{label} declares 'engines' AND a flat {flat_field!r} field: "
                "use one form, not both"
            )
    engines = entry.get("engines")
    if not isinstance(engines, dict) or not engines:
        errors.append(f"{label} has an 'engines' that is not a non-empty mapping")
        return errors
    for engine, variant in engines.items():
        if not isinstance(engine, str) or engine not in KNOWN_MODEL_ENGINES:
            errors.append(
                f"{label} has unknown engine {engine!r} under 'engines': "
                f"expected {_expected_engines()}"
            )
            continue
        if not isinstance(variant, dict):
            errors.append(
                f"{label} engine {engine!r} is not a mapping (got {type(variant).__name__})"
            )
            continue
        errors.extend(_kind_field_errors(f"{label} engine {engine!r}", variant, kind=engine))
    default_engine = entry.get("default_engine")
    if default_engine is None:
        if len(engines) > 1:
            errors.append(
                f"{label} serves {len(engines)} engines but has no non-empty string "
                "'default_engine'"
            )
    elif not _is_non_empty_string(default_engine) or default_engine not in engines:
        errors.append(
            f"{label} names default_engine {default_engine!r}, which is not one of "
            f"its engines ({', '.join(str(engine) for engine in engines)})"
        )
    return errors


def _config_validation_errors(loaded: config_mod.ModelsConfig) -> list[str]:
    """Deep-validate a freshly loaded models config BEFORE publishing it.

    ``load_models_config`` only guarantees top-level mapping shapes. A
    hot-reload publishes the parsed dicts into a RUNNING daemon, so a
    shallow-valid file with a ``null`` model entry, an entry missing a
    required field, or a non-string alias target would replace the working
    config and crash later ensure calls. This gate runs ONLY on hot-reload —
    boot behavior (constructor load) is unchanged.

    The required fields depend on the entry's ``kind`` discriminator
    (``llama`` when absent, whose engine launches from a GGUF file):
    ``llama`` requires ``path``; ``strata`` requires ``engine`` plus
    :data:`STRATA_REQUIRED_STRING_FIELDS` and
    :data:`STRATA_REQUIRED_PRESENT_FIELDS` in its ``strata`` block, and has no
    ``path`` at all. Anything else is refused rather than silently defaulted — a
    typo must not turn a Strata model into a llama entry that then fails at switch
    time.

    An entry carrying ``engines`` (issue #46) is validated by
    :func:`_engines_errors` instead: each variant is a kind rulebook entry keyed
    by its engine, plus the ``default_engine`` and form-exclusivity rules. The
    flat path stays the flat form, so a config with no ``engines`` anywhere sees
    byte-identical messages.

    One rule belongs to the NAMESPACE rather than to a form: a model key must
    not end in a known engine suffix. Such a key exports an id that
    :func:`parse_model_id` reads as a different model on a pinned engine — the
    id would not round-trip to the entry that emitted it, which is exactly the
    ambiguity the suffix introduces.
    """
    errors: list[str] = []
    for name, entry in loaded["models"].items():
        if not isinstance(name, str) or not name.strip():
            errors.append(f"model key {name!r} is not a non-empty string")
            continue
        prefix, suffix_engine = parse_model_id(name)
        if suffix_engine is not None:
            errors.append(
                f"model key {name!r} ends in the known engine suffix "
                f"'{MODEL_ID_ENGINE_SEPARATOR}{suffix_engine}': its exported id "
                f"would parse as model {prefix!r} on engine {suffix_engine!r}"
            )
        if not isinstance(entry, dict):
            errors.append(
                f"model entry {name!r} is not a mapping (got {type(entry).__name__})"
            )
            continue
        if "engines" in entry:
            errors.extend(_engines_errors(name, entry))
        else:
            errors.extend(
                _kind_field_errors(
                    f"model entry {name!r}",
                    entry,
                    kind=entry.get("kind", DEFAULT_MODEL_ENGINE),
                )
            )
    for alias, target in loaded.get("aliases", {}).items():
        if not isinstance(alias, str) or not alias.strip():
            errors.append(f"alias key {alias!r} is not a non-empty string")
        if not isinstance(target, str) or not target.strip():
            errors.append(
                f"alias {alias!r} target {target!r} is not a non-empty string"
            )
    return errors


class Caretaker:
    """Owns the local llama-server lifecycle behind the control API.

    Instantiated by ``caretaker.server`` once the phases wire it to the
    ``/status`` / ``/ensure`` / ``/unload`` routes. ``config_path`` is
    optional (mirroring guardian ``ModelManager.__init__(config_path)``);
    when omitted the models file resolves via ``CARETAKER_MODELS_FILE``.
    ``server_process`` is injectable (default ``SystemdServerProcess``).
    """

    def __init__(
        self,
        config_path: str | None = None,
        server_process: ServerProcess | None = None,
        *,
        health_polls: int = DEFAULT_HEALTH_POLLS,
        health_interval: float = DEFAULT_HEALTH_INTERVAL,
        server_url: str = SERVER_URL,
        vram_limit_mb: int | None = None,
        check_vram: bool = True,
    ) -> None:
        self.config_path = Path(config_path) if config_path else config_mod.models_file_path()
        # Config hot-reload bookkeeping (f-config-hot-reload): the
        # (st_mtime_ns, st_size) signature of the models file snapshot read
        # here. ``_maybe_reload_config`` re-reads the file only when this
        # signature changes; a stat failure (missing file) stores None.
        #
        # Capture the signature BEFORE the parse. A write that lands between
        # the two must leave a stale SIGNATURE, not a mismatched pair: with the
        # signature taken afterwards, the edit would be recorded as "already
        # loaded" while the in-memory config is still the old one, and
        # ``_maybe_reload_config`` would keep skipping the file until some
        # later unrelated edit changes it again. Statting first means the next
        # reload check sees the change and re-parses.
        initial_config_sig: tuple[int, int] | None = self._stat_config_sig()
        loaded = config_mod.load_models_config(self.config_path)
        self.models: dict[str, dict] = dict(loaded["models"])
        # Alias map (alias → canonical model name) from the same host config.
        # The gateway resolves aliases for gateway traffic (F4 contract), but
        # /ensure is also called directly (operator curls, tooling) — resolving
        # here makes every name from models.local.settings.yaml addressable.
        # Double resolution is harmless: a canonical name is not an alias key,
        # so it passes through unchanged.
        self.aliases: dict[str, str] = dict(loaded.get("aliases", {}))
        self._config_file_sig = initial_config_sig
        # Whether the constructor received an explicit ``health_polls``
        # override (i.e. a value different from the built-in default): only
        # then is the models-file knob forbidden from touching
        # ``self.health_polls`` on a hot reload.
        self._health_polls_explicit: bool = health_polls != DEFAULT_HEALTH_POLLS
        self.server_process = server_process or _default_server_process()
        self.server_url = server_url
        # An explicit constructor argument (tests, programmatic use) wins over
        # the models-file knob; the configured value only replaces the default.
        self.health_polls = health_polls
        if health_polls == DEFAULT_HEALTH_POLLS:
            configured_polls = _read_health_polls(self.config_path)
            if configured_polls is not None:
                self.health_polls = configured_polls
        self.health_interval = health_interval

        # VRAM slot (Phase C): a single-per-caretaker scheduler serializes model
        # loads within a configurable budget. ``vram_limit_mb`` is None (no field
        # in the settings YAML) or enforced is off → no VRAM slot (None), so
        # switch_model skips acquire/release entirely.
        if check_vram and vram_limit_mb is None:
            vram_limit_mb = _yaml_vram_limit_mb(config_path)
        self.vram: VramScheduler | None = (
            VramScheduler(vram_limit_mb) if check_vram and vram_limit_mb else None
        )

        self.current_model: str | None = None
        self.current_vision_enabled: bool = False
        #: The context window the RUNNING process was launched with, as rendered into
        #: the args the launcher consumed — ``None`` when nothing is loaded. Reported so a
        #: consumer does not have to parse another component's argument string: it carries
        #: the value AFTER the client hint was clamped between the 4096 floor and the
        #: configured ceiling, so it can never echo the raw request.
        #:
        #: Honest limit: this is what the RENDERER wrote, not what the process read back.
        #: A process started by hand with different flags makes this field lie; real
        #: read-back is a separate decision, deliberately not smuggled in here.
        self.launched_context: int | None = None
        # True until a model is actually loaded/verified active: a fresh daemon
        # has nothing running, so /status reports is_unloaded=True (and
        # backend_alive=False) instead of contradicting itself. A deliberate
        # unload/stop sets it back to True; an unattended death leaves it False
        # with backend_alive=False so Guardian does not misread a death as an
        # intentional unload.
        self.is_unloaded: bool = True
        # Unix-epoch of the last successful model load (None when unloaded /
        # never loaded). The caretaker sees no request traffic, so this is a
        # load-age proxy: the gateway's own ``last_request_time`` is the
        # authoritative idle signal (Phase D contract — decision in gateway).
        self._loaded_at: float | None = None
        self.crash_history: list[CrashRecord] = []
        self.last_crash: CrashRecord | None = None
        #: Last *unattended* backend death, in the wire shape of Guardian's
        #: ``last_death`` contract. ``None`` = nothing to report (the key is
        #: still present on the wire: absent means "predates the contract").
        self.last_death: dict[str, Any] | None = None

        # Watchdog bookkeeping (Phase C). The watchdog is not started here; the
        # operator starts it via ``start_watchdog()`` (F5-deploy wiring).
        self._watchdog_task: asyncio.Task | None = None
        self._watchdog_interval: float = DEFAULT_WATCHDOG_INTERVAL
        self._watchdog_initial_backoff: float = DEFAULT_WATCHDOG_INITIAL_BACKOFF
        self._watchdog_max_backoff: float = DEFAULT_WATCHDOG_MAX_BACKOFF
        self._watchdog_backoff: float = DEFAULT_WATCHDOG_INITIAL_BACKOFF
        self._watchdog_running: bool = False
        # Model the watchdog keeps retrying after a failed forced restart
        # (switch_model clears ``current_model`` on failure; this remembers the
        # target so a crash-looping model is retried with backoff instead of
        # being abandoned after one attempt).
        self._watchdog_retry_model: str | None = None
        # True while a switch/load/unload/stop is running, so the watchdog does
        # not race an in-flight lifecycle transition.
        self._switch_in_progress: bool = False
        # Serialize every lifecycle mutation, including no-op verification and
        # watchdog crash handling (which itself stops the backend). Generation
        # invalidates observations across awaits, including same-model reloads.
        self._lifecycle_lock = asyncio.Lock()
        # Which operation holds the lifecycle lock (``switch_model <model>``,
        # ``unload``, ``watchdog restart <model>``, …). Set by
        # :meth:`_hold_lifecycle`, so a concurrent request that is refused can
        # say WHAT is in flight instead of "the daemon is unresponsive"
        # (caretaker#65); also the name the wait/give-up log lines carry.
        self._lifecycle_holder: str | None = None
        self._lifecycle_generation = 0

        # Set when the no-op fast-path refuses because the backend serves a
        # DIFFERENT model than the active-model bookkeeping claims (heal
        # reload): the running backend's session then belongs to the wrong
        # model, so the reload's context auto-save must NOT write it under the
        # target model's auto_save_ filename (cross-model slot restore is
        # refused by llama-server anyway, and a polluted file would be restored
        # as "valid" slot state on a later load of the target model).
        self._skip_next_context_save: bool = False

        # Simple per-model vision-validation reset map (the authoritative vision
        # cache stays in the gateway; caretaker only needs a no-op/bookkeeping
        # reset surface for Phase A).
        self._vision_validations: dict[str, str] = {}

        # In-flight same-name VRAM re-size (config hot-reload): (model_name,
        # previous_size_mb) once ``VramScheduler.update_size`` replaced the
        # held slot's size. The except-path reverts it to the previous size
        # while the OLD backend is still running (failure before the stop);
        # cleared in the switch's finally AND at the teardown boundary.
        self._vram_size_update: tuple[str, int] | None = None
        # In-flight released slot of a swap: (model_name, held_size_mb) once
        # the running model's reservation was released to make room for the
        # target. The except-path re-books this EXACT size while the old
        # backend still runs (failure before the stop) — recomputing it from
        # the hot-reloaded config could no longer fit and would leave the live
        # model unreserved. Cleared with ``_vram_size_update`` (same window).
        self._vram_released_held: tuple[str, int] | None = None

    # ------------------------------------------------------ config hot-reload
    def _stat_config_sig(self) -> tuple[int, int] | None:
        """File signature ``(st_mtime_ns, st_size)`` of the models config.

        ``None`` when the file cannot be stat'ed (missing/unreadable).
        """
        try:
            st = self.config_path.stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def refresh_models_config(self, *, defer_if_locked: bool = False) -> bool:
        """Public face of :meth:`_maybe_reload_config` for the strata surface.

        ``/strata/ensure`` generates its launch profile from ``self.models``
        through ``caretaker.strata._catalog``, and nothing on that path used to
        touch the models file: an edit stayed invisible to it until some
        llama-side call (or ``/status``) happened to reload it. Measured
        2026-12-15 (caretaker#81): an adopted ``layer_split`` answered a 200
        ensure from the OLD profile, and only a ``/status`` in between made the
        next ensure generate the new one.

        Same fail-open contract as the hook it wraps: a broken edit keeps the
        working config and warns once, never breaks the status route.
        """
        return self._maybe_reload_config(defer_if_locked=defer_if_locked)

    def _maybe_reload_config(self, *, defer_if_locked: bool = False) -> bool:
        """Hot-reload the models config when its file changed on disk.

        Fail-open contract — a broken edit never takes the daemon down and
        never loses the working config:

        - With ``defer_if_locked=True`` (used by the lock-free ``health()``):
          when the lifecycle lock is currently held, skip the reload
          entirely and return ``False``. A switch in flight must persist the
          launch signature computed from the config snapshot it STARTED
          with — a mid-switch swap would make it persist a signature for a
          backend launched from the old config (hiding drift, e.g. a ctx
          edit) or fail the strict /props verification spuriously (a path
          edit). During a switch, status therefore reports against the
          snapshot the switch started with; the next status call AFTER the
          switch persists its signature reloads and reflects the fresh file.
        - Missing/unreadable file (OSError on stat) → keep the current config
          AND the stored signature (return ``False``); the file may reappear,
          which then still counts as a change.
        - Unchanged ``(st_mtime_ns, st_size)`` → cheap one-stat no-op.
        - Changed file that fails to load (``ModelsConfigError``, OSError,
          YAML errors — anything) → log ONE warning, KEEP the previous
          in-memory config, and UPDATE the stored signature so the same
          broken edit warns once instead of on every call.
        - Changed file that loads but fails deep validation (model entries
          without a ``path``, null entries, non-string alias targets — see
          :func:`_config_validation_errors`) → identical fail-open path: ONE
          warning, previous config kept, signature updated. Validation runs
          ONLY here, never at boot (constructor load behavior unchanged).
        - Successful load → atomically REPLACE ``self.models`` /
          ``self.aliases`` with new dict objects (never mutate the old dicts:
          an in-flight switch keeps operating on its snapshot), refresh
          ``self.health_polls`` from the file only when the constructor did
          NOT explicitly override it (a REMOVED ``health_polls`` key restores
          the built-in default), and return ``True``.

        Fully synchronous, so the dict swap is atomic with respect to
        event-loop awaits; safe to call under the lifecycle lock
        (``switch_model``/``unload``) or lock-free (``health()``).
        """
        if defer_if_locked and self._lifecycle_lock.locked():
            # A switch holds the lifecycle lock: it must land on the snapshot
            # it started with (see docstring — mid-switch swaps corrupt the
            # persisted launch signature).
            return False
        sig = self._stat_config_sig()
        if sig is None:
            return False
        if sig == self._config_file_sig:
            return False
        try:
            loaded = config_mod.load_models_config(self.config_path)
        except Exception as exc:  # noqa: BLE001 - fail-open: a broken edit must never crash the daemon
            logger.warning(
                "models config hot-reload failed (%s: %s) — keeping previous "
                "in-memory config",
                type(exc).__name__,
                exc,
            )
            self._config_file_sig = sig
            return False
        validation_errors = _config_validation_errors(loaded)
        if validation_errors:
            logger.warning(
                "models config hot-reload rejected (%s) — keeping previous "
                "in-memory config",
                "; ".join(validation_errors),
            )
            self._config_file_sig = sig
            return False
        self.models = dict(loaded["models"])
        self.aliases = dict(loaded.get("aliases", {}))
        self._config_file_sig = sig
        if not self._health_polls_explicit:
            configured_polls = _read_health_polls(self.config_path)
            # An ABSENT key un-configures the knob: restore the built-in
            # default instead of keeping the last file override forever.
            self.health_polls = (
                configured_polls if configured_polls is not None else DEFAULT_HEALTH_POLLS
            )
        logger.info(
            "config hot-reloaded: %d models, %d aliases",
            len(self.models),
            len(self.aliases),
        )
        return True

    # ---------------------------------------------------------------- helpers
    def _resolve_vision_mmproj(self, config: dict[str, Any]) -> str | None:
        """Return the mmproj path used for vision runtime, if any."""
        mmproj = str(config.get("vision_mmproj") or config.get("mmproj") or "").strip()
        return mmproj or None

    def _resolve_runtime_value(self, config: dict[str, Any], key: str, *, enable_vision: bool) -> Any:
        """Return the effective runtime value for text or vision mode."""
        override_key = f"vision_{key}" if enable_vision else f"text_{key}"
        override_value = config.get(override_key)
        if override_value not in (None, ""):
            return override_value
        return config.get(key)

    def _resolve_runtime_vision_flag(self, model_name: str, enable_vision: bool | None) -> bool:
        """Resolve whether a load/switch should start the model with mmproj."""
        config = self.models.get(model_name, {})
        if not self._resolve_vision_mmproj(config):
            return False
        if enable_vision is None:
            if model_name == self.current_model:
                return self.current_vision_enabled
            return False
        return bool(enable_vision)

    def build_runtime_config(
        self,
        model_name: str,
        *,
        enable_vision: bool | None = None,
        context_hint: int | None = None,
    ) -> dict[str, Any]:
        """Build the effective runtime config for text or vision mode.

        Identical to the gateway's ``ModelRegistry.build_runtime_config``:
        deepcopy of the model config, vision flag, context/ngl via
        ``_resolve_runtime_value``, context-hint clamp, ``tensor_split`` ''
        pop, mmproj set/pop per vision.
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found in configuration")

        # An ``engines`` entry contributes its llama variant here (caretaker#69): the
        # rest of this method and the args builder then read one config shape,
        # whether the catalog wrote it flat or as a variant.
        runtime_config = copy.deepcopy(
            llama_variant_config(self.models[model_name]) or self.models[model_name]
        )
        vision_enabled = self._resolve_runtime_vision_flag(model_name, enable_vision)

        runtime_config["context"] = self._resolve_runtime_value(runtime_config, "context", enable_vision=vision_enabled)
        runtime_config["ngl"] = self._resolve_runtime_value(runtime_config, "ngl", enable_vision=vision_enabled)

        # Client context hint: clamp to a safe range. Always cap at the configured
        # context (never enlarge beyond config — clients can't grow the model's KV).
        # Floor at 4096 (llama-server requires a sane minimum).
        if context_hint is not None:
            cfg_ctx = runtime_config.get("context") or 4096
            hinted = max(4096, min(int(context_hint), int(cfg_ctx)))
            runtime_config["context"] = hinted

        tensor_split = self._resolve_runtime_value(runtime_config, "tensor_split", enable_vision=vision_enabled)
        if tensor_split not in (None, ""):
            runtime_config["tensor_split"] = tensor_split
        else:
            runtime_config.pop("tensor_split", None)

        if vision_enabled:
            mmproj = self._resolve_vision_mmproj(runtime_config)
            if mmproj:
                runtime_config["mmproj"] = mmproj
        else:
            runtime_config.pop("mmproj", None)

        return runtime_config

    def _build_crash_config_snapshot(
        self,
        model_name: str,
        *,
        runtime_config: dict[str, Any] | None = None,
        vision_enabled: bool | None = None,
    ) -> dict[str, Any]:
        """Capture both the configured profile and resolved runtime shape for crash reports."""
        snapshot = copy.deepcopy(self.models.get(model_name, {}))
        if vision_enabled is not None:
            snapshot["runtime_mode"] = "vision" if vision_enabled else "text"
        if runtime_config is not None:
            snapshot["effective_runtime_config"] = copy.deepcopy(runtime_config)
        return snapshot

    # ------------------------------------------------------------- args build
    def _build_args_string(self, config: dict[str, Any]) -> tuple[str, dict[str, str]]:
        """Build the llama-server CLI args string + env vars from a runtime config.

        MUST be byte-identical to the guardian's ``_build_args_string`` (the single
        source of truth for both launch and signature). The ``--host``/``--port``
        literals derive from ``SERVER_URL`` (default ``127.0.0.1:11440``) and the
        slot path from ``LLAMA_SLOTS_DIR``; the flags themselves stay flags.
        """
        path = config.get("path")
        if not _is_non_empty_string(path):
            # The class-level invariant: a llama launch needs a GGUF path. A
            # non-llama entry (``kind: strata``, an ``engines`` variant) has
            # none, so this used to die as ``KeyError: 'path'`` — an untyped
            # 500, sometimes after the running backend was already stopped.
            # Callers reach this only through a guard, but the builder itself
            # must never be able to invent a launch from such an entry.
            raise LlamaLaunchConfigError(
                "llama launch config has no non-empty 'path': a non-llama entry "
                "(e.g. 'kind: strata' or an 'engines' variant) cannot be launched "
                "by the llama engine"
            )
        ctx = config.get("context", 4096)
        ngl = config.get("ngl", 99)
        kv_type = config.get("kv_type", "q4_0")
        tensor_split = config.get("tensor_split", "")
        mmproj = config.get("mmproj", "")
        extra_args = config.get("extra_args", "")
        cuda_visible_devices = config.get("cuda_visible_devices", "")
        # DFlash / speculative-decoding draft model (llama-server b2111+)
        draft_model_path = str(config.get("draft_model_path", "")).strip()
        spec_type = str(config.get("spec_type", "draft-dflash")).strip()
        spec_draft_n_max = config.get("spec_draft_n_max", 8)
        spec_draft_n_min = config.get("spec_draft_n_min", 1)
        draft_cache_type_k = str(config.get("draft_cache_type_k", "f16")).strip()
        draft_cache_type_v = str(config.get("draft_cache_type_v", "f16")).strip()

        host, port = _parse_server_url(self.server_url)
        logger.info(f"Using official llama.cpp binary: {LLAMA_SERVER_BIN}")

        # Build args string
        slots_dir = llama_slots_dir()
        port_arg = f" --port {port}" if port is not None else ""
        args_content = (
            f"-m {path} -c {ctx} -ngl {ngl} -ctk {kv_type} -ctv {kv_type} "
            f"--host {host}{port_arg} --slot-save-path {slots_dir} --load-mode none"
        )

        # Multi-GPU weight distribution (e.g. "0.55,0.45" for 2 GPUs)
        if tensor_split:
            args_content += f" --tensor-split {tensor_split}"
            logger.info(f"Tensor split: {tensor_split}")

        # Vision-language projector (required for VL/multimodal models)
        if mmproj:
            mmproj_path = Path(mmproj)
            if not mmproj_path.exists():
                logger.error(f"❌ mmproj file not found: {mmproj} — vision input will NOT work!")
            else:
                args_content += f" --mmproj {mmproj}"
                logger.info(f"🖼️  mmproj: {mmproj}")

        # DFlash / speculative-decoding draft model (llama.cpp b2111+).
        # If draft_model_path is set and exists, llama-server will use --spec-type
        # with --model-draft to draft N tokens at a time before main-model verification.
        if draft_model_path:
            draft_path = Path(draft_model_path)
            if not draft_path.exists():
                logger.warning(
                    f"⚠️  draft_model_path set but file missing: {draft_model_path} — "
                    "speculative decoding will be DISABLED"
                )
            else:
                args_content += (
                    f" --spec-type {spec_type}"
                    f" --model-draft {draft_model_path}"
                    f" --spec-draft-n-max {spec_draft_n_max}"
                    f" --spec-draft-n-min {spec_draft_n_min}"
                    f" --cache-type-k-draft {draft_cache_type_k}"
                    f" --cache-type-v-draft {draft_cache_type_v}"
                )
                logger.info(
                    f"⚡ Speculative decoding enabled: spec_type={spec_type}, "
                    f"draft={draft_path.name}, n_max={spec_draft_n_max}, n_min={spec_draft_n_min}"
                )
        elif spec_type not in ("", "none", "draft-dflash"):
            # Speculative decoding WITHOUT an external draft model: either native
            # MTP layers (draft-mtp) or n-gram lookup (ngram-simple/ngram-map-k/
            # ngram-mod/ngram-cache). Emit only --spec-type, plus the draft-KV
            # quant knobs — honored on this embedded-MTP path too, but ONLY when
            # the key is explicitly present in the config so every existing
            # entry's args stay byte-identical (the f16 default stays silent;
            # 2026-10-25 finding: these keys were dead letter on this branch).
            args_content += f" --spec-type {spec_type}"
            if "draft_cache_type_k" in config:
                args_content += f" --cache-type-k-draft {draft_cache_type_k}"
            if "draft_cache_type_v" in config:
                args_content += f" --cache-type-v-draft {draft_cache_type_v}"
            logger.info(f"⚡ Speculative decoding enabled (no draft): spec_type={spec_type}")
        elif spec_type == "draft-dflash":
            # draft-dflash requires an external draft model; without one it cannot
            # launch — treat as a config error and emit nothing. Note: the spec_type
            # default IS "draft-dflash", so only warn when it was explicitly set.
            if "spec_type" in config:
                logger.warning(
                    "⚠️  spec_type=draft-dflash without draft_model_path — "
                    "speculative decoding DISABLED (draft-dflash needs --model-draft)"
                )

        # Optional per-model parallel slot count (--parallel). Higher slot counts
        # pair naturally with client-hinted smaller contexts. Part of args_content,
        # so a n_slots change also triggers launch-signature drift.
        n_slots = config.get("n_slots")
        if n_slots and int(n_slots) > 1:
            args_content += f" --parallel {int(n_slots)}"
            logger.info(f"Parallel slots: {n_slots}")

        # Pass-through for any extra flags not covered above
        if extra_args:
            args_content += f" {extra_args}"
            logger.info(f"Extra args: {extra_args}")

        # Optional per-model GPU pinning for the systemd launch wrapper.
        # scripts/start_llama.sh sources current_model.env before launching llama-server.
        env_dict: dict[str, str] = {}
        cuda_visible_devices = str(cuda_visible_devices).strip()
        if cuda_visible_devices:
            env_dict["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        return args_content, env_dict

    def _write_server_args(self, config: dict) -> None:
        """Build llama-server CLI arguments from model config and write to args file.

        Supported config keys (from models.yaml): path, context, ngl, kv_type,
        tensor_split, mmproj, extra_args, cuda_visible_devices, draft_model_path,
        spec_type, spec_draft_n_max, spec_draft_n_min, draft_cache_type_k,
        draft_cache_type_v. The draft cache keys are emitted on the external-
        draft path (``draft_model_path`` set) and on the embedded-MTP path
        (``spec_type`` set without ``draft_model_path``) only when explicitly
        present in the config; on the embedded-MTP path the f16 default stays
        silent so existing entries keep byte-identical args.
        """
        args_file = CURRENT_MODEL_ARGS_FILE
        env_file = CURRENT_MODEL_ENV_FILE

        args_content, env_dict = self._build_args_string(config)

        args_file.parent.mkdir(parents=True, exist_ok=True)
        with open(args_file, "w") as f:
            f.write(args_content)

        # Optional per-model GPU pinning for the systemd launch wrapper.
        # scripts/start_llama.sh sources current_model.env before launching llama-server.
        if env_dict:
            with open(env_file, "w") as f:
                f.write(f"export CUDA_VISIBLE_DEVICES={env_dict['CUDA_VISIBLE_DEVICES']}\n")
            logger.info(f"CUDA_VISIBLE_DEVICES={env_dict['CUDA_VISIBLE_DEVICES']}")
        elif env_file.exists():
            env_file.unlink()
            logger.info("Cleared model environment file (no CUDA_VISIBLE_DEVICES override)")

    # --------------------------------------------------- context save/restore
    async def _save_context(self, filename: str) -> None:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"{self.server_url}/slots/0?action=save",
                    json={"filename": filename},
                    headers=backend_headers(),
                    timeout=30.0,
                )
                if resp.status_code == 200:
                    logger.info(f"Auto-saved context to {filename}")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Failed to auto-save context: {e}")

    async def _load_context(self, filename: str) -> None:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{self.server_url}/slots/0?action=restore",
                json={"filename": filename},
                headers=backend_headers(),
                timeout=60.0,
            )
            if resp.status_code == 200:
                logger.info(f"Auto-restored context from {filename}")
            else:
                raise RuntimeError("Restore failed")

    # ------------------------------------------------------- GPU memory / etc.
    async def _free_gpu_memory(self) -> None:
        """Ask coexisting GPU services to release VRAM before loading a model.

        Instead of killing processes, this asks services politely via their APIs:
        - ComfyUI: POST /free {"unload_models": true, "free_memory": true},
          waiting for its asynchronous prompt-queue worker to drain and for
          the release to become visible in free VRAM (see
          :meth:`_request_comfyui_free`, caretaker#103)
        - Frigate: NEVER touched (cameras are sacred)
        Any unknown GPU processes are logged but left alone.
        """
        logger.info("🧹 Requesting GPU memory release from coexisting services...")

        try:
            await self._request_comfyui_free()
        finally:
            # Keep the consumer report on every exit, including a refusal: it
            # names the processes actually holding the GPU at that moment.
            self._log_gpu_processes()

    def _log_gpu_processes(self) -> None:
        """Log remaining GPU consumers for visibility (brief best-effort report)."""
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                for line in result.stdout.strip().splitlines():
                    logger.info(f"📊 GPU process: {line.strip()}")
        except Exception:  # noqa: BLE001
            logger.debug("nvidia-smi not available or failed — skipping GPU-consumer report")

    def _get_comfyui_url(self) -> str:
        """Read the ComfyUI URL from the caretaker's config/env, else default."""
        return config_mod.comfyui_url(self.config_path)

    async def _probe_comfyui_queue(
        self, comfyui_url: str, *, timeout: float
    ) -> tuple[int, int] | None:
        """Return queue lengths; None if gone, :data:`COMFY_QUEUE_UNKNOWN` if unreadable.

        Only a connection failure (``ConnectError``/``ConnectTimeout``) proves
        ComfyUI vanished, so only that returns ``None``. HTTP errors, malformed
        JSON/shapes and read timeouts return ``COMFY_QUEUE_UNKNOWN``: the queue
        state is unknown, never "gone", so a drain wait keeps waiting and
        refuses at its deadline instead of starting llama-server mid-prompt.
        """
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.get(f"{comfyui_url}/queue")
        except (httpx.ConnectError, httpx.ConnectTimeout):
            return None  # unreachable: ComfyUI is gone, its VRAM is released
        except Exception:  # noqa: BLE001 — timeout/transport error proves nothing
            return COMFY_QUEUE_UNKNOWN
        if resp.status_code != 200:
            return COMFY_QUEUE_UNKNOWN
        try:
            body = resp.json()
        except Exception:  # noqa: BLE001 — malformed JSON proves nothing
            return COMFY_QUEUE_UNKNOWN
        if not isinstance(body, dict):
            return COMFY_QUEUE_UNKNOWN
        running = body.get("queue_running") or []
        pending = body.get("queue_pending") or []
        if not isinstance(running, list) or not isinstance(pending, list):
            return COMFY_QUEUE_UNKNOWN
        return len(running), len(pending)

    async def _post_comfyui_free(self, comfyui_url: str) -> bool | None:
        """POST ``/free`` (asynchronous: 200 means flags accepted, not memory freed).

        Returns ``True`` on HTTP 200, ``None`` when ComfyUI is unreachable,
        and ``False`` on any other failure.
        """
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    f"{comfyui_url}/free",
                    json={"unload_models": True, "free_memory": True},
                )
        except (httpx.ConnectError, httpx.ConnectTimeout):
            logger.info("ℹ️ ComfyUI not running — no memory to free")
            return None
        except Exception as e:  # noqa: BLE001
            logger.warning(f"⚠️ Failed to request ComfyUI memory free: {e}")
            return False
        if resp.status_code == 200:
            logger.info("✅ ComfyUI accepted /free (unload_models + free_memory)")
            return True
        logger.warning(f"⚠️ ComfyUI /free returned HTTP {resp.status_code}")
        return False

    async def _wait_for_comfyui_drain(
        self,
        comfyui_url: str,
        *,
        budget: float,
        initial: tuple[int, int],
    ) -> tuple[int, int] | None:
        """Poll ``GET /queue`` until both queues are empty, bounded by ``budget``.

        Returns ``(0, 0)`` when idle, ``None`` only when ComfyUI is proven
        unreachable (``ConnectError``/``ConnectTimeout``; vanished → its VRAM
        is released), or the last counts when the budget expires. Unreadable
        probes (:data:`COMFY_QUEUE_UNKNOWN`) never count as idle or gone: the
        wait keeps polling and refuses at the deadline.
        """
        deadline = time.monotonic() + budget
        last = initial
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return last
            await asyncio.sleep(min(COMFY_QUEUE_POLL_INTERVAL_S, remaining))
            probe_timeout = min(
                COMFY_QUEUE_PROBE_TIMEOUT_S,
                max(deadline - time.monotonic(), 0.1),
            )
            counts = await self._probe_comfyui_queue(comfyui_url, timeout=probe_timeout)
            if counts is None:
                return None
            if counts == (0, 0):
                return counts
            last = counts

    async def _wait_for_gpu_memory_stable(self) -> None:
        """Wait until free VRAM readings settle after an idle ComfyUI ``/free``.

        The idle worker applies the queued flags at once, but CUDA releases the
        model memory asynchronously and not necessarily before the first probe.
        Two consecutive equal readings therefore count as a visible release
        only once at least :data:`COMFY_FREE_SETTLE_S` has elapsed since the
        post-/free probe — an early plateau of still-held memory must not be
        mistaken for stability. Poll nvidia-smi until that holds, capped at
        :data:`GPU_VRAM_STABLE_MAX_WAIT_S`. Best effort: a missing/failing
        nvidia-smi falls back to the legacy settle delay instead of failing a
        load on a diagnostic.
        """
        probe_started = time.monotonic()
        previous = await _gpu_free_memory_snapshot()
        if previous is None:
            logger.debug("nvidia-smi free-memory probe unavailable — using settle delay")
            await asyncio.sleep(COMFY_FREE_SETTLE_S)
            return
        deadline = probe_started + GPU_VRAM_STABLE_MAX_WAIT_S
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.warning(
                    "⚠️ GPU free memory did not stabilise within %gs — proceeding",
                    GPU_VRAM_STABLE_MAX_WAIT_S,
                )
                return
            await asyncio.sleep(min(GPU_VRAM_STABLE_POLL_INTERVAL_S, remaining))
            current = await _gpu_free_memory_snapshot()
            if current is None:
                logger.debug("nvidia-smi free-memory probe failed while waiting — proceeding")
                return
            settled_for = time.monotonic() - probe_started
            if current == previous and settled_for >= COMFY_FREE_SETTLE_S:
                logger.info("✅ GPU memory release visible (free MiB: %s)", list(current))
                return
            previous = current

    async def _legacy_comfyui_free(self, comfyui_url: str) -> None:
        """Single ``POST /free`` + settle delay (the pre-caretaker#103 path)."""
        if await self._post_comfyui_free(comfyui_url) is True:
            await asyncio.sleep(COMFY_FREE_SETTLE_S)

    async def _request_comfyui_free(self) -> None:
        """Drain ComfyUI's queue and request an actual GPU memory release.

        ComfyUI's ``POST /free`` is asynchronous: it only sets ``prompt_queue``
        flags that the prompt worker processes AFTER the currently running
        prompt finishes, so an HTTP 200 during a prompt frees nothing (the
        2026-12-27 OOM incident, caretaker#103). With a wait budget
        (``CARETAKER_LLAMA_GPU_WAIT_SECONDS``, default 60 s) this method:

        1. probes ``GET /queue``; unreachable (``ConnectError``/``ConnectTimeout``)
           → legacy fast path (log "not running", no wait); an unreadable
           answer (HTTP error, malformed body, timeout) → legacy ``/free`` +
           settle fallback, never the "ComfyUI is gone" path;
        2. when ``queue_running`` or ``queue_pending`` is non-empty, posts
           ``/free`` once (the worker consumes the flags when the prompt ends)
           and polls ``GET /queue`` until both lists are empty, bounded by the
           budget. Unreadable polls keep waiting (unknown ≠ drained). Budget
           expiry raises :class:`ModelLoadError` BEFORE any llama-server start
           (no crash record);
        3. posts ``/free`` again on the now-idle queue (the idle worker applies
           the flags at once) and waits until the release is visible (two equal
           nvidia-smi free-memory readings after a minimum settle window, capped
           at a few seconds).

        ``CARETAKER_LLAMA_GPU_WAIT_SECONDS=0`` disables the drain/stability
        wait and keeps the legacy ``/free`` + 1 s settle path.
        """
        comfyui_url = self._get_comfyui_url()
        wait_seconds = _llama_gpu_wait_seconds()

        if wait_seconds <= 0:
            await self._legacy_comfyui_free(comfyui_url)
            return

        counts = await self._probe_comfyui_queue(
            comfyui_url, timeout=COMFY_QUEUE_PROBE_TIMEOUT_S
        )
        if counts is None:
            logger.info("ℹ️ ComfyUI not running — no memory to free")
            return
        if counts == COMFY_QUEUE_UNKNOWN:
            logger.warning(
                "⚠️ ComfyUI /queue unreadable — falling back to /free + %gs settle",
                COMFY_FREE_SETTLE_S,
            )
            await self._legacy_comfyui_free(comfyui_url)
            return

        if counts != (0, 0):
            running, pending = counts
            logger.info(
                "⏳ ComfyUI busy (running=%d, pending=%d) — waiting up to %gs "
                "for its queue to drain",
                running,
                pending,
                wait_seconds,
            )
            posted = await self._post_comfyui_free(comfyui_url)
            if posted is None:
                return
            counts = await self._wait_for_comfyui_drain(
                comfyui_url, budget=wait_seconds, initial=counts
            )
            if counts is None:
                logger.info(
                    "ℹ️ ComfyUI stopped while draining — its GPU memory is released"
                )
                return
            if counts != (0, 0):
                if counts == COMFY_QUEUE_UNKNOWN:
                    busy_detail = "queue status unreadable — GET /queue failed"
                    logger.warning(
                        "⚠️ ComfyUI queue state unreadable after %gs — "
                        "refusing llama-server start",
                        wait_seconds,
                    )
                else:
                    running, pending = counts
                    busy_detail = f"queue_running={running}, queue_pending={pending}"
                    logger.warning(
                        "⚠️ ComfyUI still busy after %gs (running=%d, pending=%d) — "
                        "refusing llama-server start",
                        wait_seconds,
                        running,
                        pending,
                    )
                raise ModelLoadError(
                    f"ComfyUI is still busy after {wait_seconds:g}s "
                    f"({busy_detail}); "
                    "refusing to start llama-server while ComfyUI may hold the GPU "
                    "(CARETAKER_LLAMA_GPU_WAIT_SECONDS)"
                )
            logger.info("✅ ComfyUI queue drained — requesting GPU memory release")

        posted = await self._post_comfyui_free(comfyui_url)
        if posted is True:
            await self._wait_for_gpu_memory_stable()

    # ------------------------------------------------------------ signatures
    def _compute_launch_signature(
        self,
        model_name: str,
        *,
        enable_vision: bool | None,
        context_hint: int | None = None,
        config_vision: bool | None = None,
    ) -> dict | None:
        """Compute the launch signature for a model+vision-mode from current models.yaml.

        Returns None if the model is unknown, or when its catalog entry is not
        a flat llama entry this engine can launch (``kind: strata``, an
        ``engines`` variant): no llama launch signature exists for those, so
        drift reports "needs reload" instead of the args builder raising.
        Uses build_runtime_config (so vision/text overrides and the client
        context hint resolve correctly).

        ``config_vision`` (internal): force the vision flag to the model's
        config *default* without the loaded-runtime shortcut — pass
        ``False``/``True`` when the caller wants drift against the config
        default (health/needs_reload), not the currently loaded mode."""
        if model_name not in self.models:
            return None
        if self._launch_refusal(model_name) is not None:
            # No llama launch signature exists for an entry this engine must
            # not launch. Returning None (the same "cannot be loaded from this
            # config" answer as an unknown model) keeps health()/check_drift()
            # truthful — needs_reload / True — instead of letting a KeyError
            # escape out of GET /status.
            return None
        # config_vision=True → the model's config *default* vision (mmproj
        # present), independent of the loaded runtime mode: pass enable_vision
        # through (None → default) but force vision from config; for the args
        # builder use None when no mmproj (no vision) or None with the forced
        # True only when mmproj exists.
        if config_vision is True:
            vision = bool(self._resolve_vision_mmproj(self.models.get(model_name, {})))
        elif config_vision is False:
            vision = False
        else:
            vision = bool(self._resolve_runtime_vision_flag(model_name, enable_vision))
        runtime_config = self.build_runtime_config(
            model_name,
            enable_vision=None if config_vision is None else (True if vision else None),
            context_hint=context_hint,
        )
        args_str, env_dict = self._build_args_string(runtime_config)
        return {
            "model": model_name,
            "vision": vision,
            "args_sha256": hashlib.sha256(args_str.encode("utf-8")).hexdigest(),
            "env_sha256": hashlib.sha256(json.dumps(env_dict, sort_keys=True).encode("utf-8")).hexdigest(),
        }

    def _read_persisted_signature(self) -> dict | None:
        try:
            text = CURRENT_MODEL_SIG_FILE.read_text()
            return json.loads(text)
        except Exception:  # noqa: BLE001
            return None

    def _write_persisted_signature(self, sig: dict) -> None:
        try:
            CURRENT_MODEL_SIG_FILE.parent.mkdir(parents=True, exist_ok=True)
            CURRENT_MODEL_SIG_FILE.write_text(json.dumps(sig, sort_keys=True))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Failed to persist launch signature: {e}")

    def _config_drifted(
        self,
        model_name: str,
        *,
        enable_vision: bool | None,
        context_hint: int | None = None,
        config_vision: bool | None = None,
    ) -> bool:
        """True if the model must be reloaded to apply current models.yaml settings.

        Drift = persisted sig missing, OR model/vision differ, OR args/env hash differ.
        context_hint is folded into the computed signature, so a client-hinted
        context different from the persisted one counts as drift (triggers reload)."""
        persisted = self._read_persisted_signature()
        if not persisted:
            return True
        current = self._compute_launch_signature(
            model_name,
            enable_vision=enable_vision,
            context_hint=context_hint,
            config_vision=config_vision,
        )
        if not current:
            return True
        return persisted != current

    def check_drift(
        self,
        model_name: str,
        *,
        enable_vision: bool | None = None,
        context_hint: int | None = None,
    ) -> bool:
        """Report whether ``model_name`` must be reloaded to apply current config.

        Pure reporting wrapper around :meth:`_config_drifted` (no side-effects):
        ``True`` when the persisted launch signature is missing, or the model /
        vision / args / env (incl. the client ``context_hint``) no longer match
        the current config; ``False`` when identical. ``enable_vision`` semantics
        match :meth:`switch_model` (None resolves the running/default mode).

        Raises :class:`ValueError` when ``model_name`` is not configured, the
        same contract as :meth:`switch_model`. A configured entry that is not a
        flat llama entry has no llama launch signature and reports ``True``
        (reload needed) rather than raising — /ensure is where it is refused.
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found in configuration")
        return self._config_drifted(
            model_name, enable_vision=enable_vision, context_hint=context_hint
        )

    def _config_vision_default(self, model_name: str) -> bool:
        """The model's configured vision default (mmproj present → True)."""
        return bool(self._resolve_vision_mmproj(self.models.get(model_name, {})))

    # ------------------------------------------------------------ health/crash
    async def _health_wait_shows_crash(
        self,
        model_name: str,
        initial_restarts: int,
        max_crash_restarts: int,
    ) -> bool:
        """True when the backend shows crash/death evidence during a readiness wait.

        A crash-looped service, a failed unit, a process that exited on its own,
        a non-zero exit status or a signal death are all a failed load; the
        absence of any such evidence means a budget expiry is a wake timeout
        (caretaker#226). ``is_running`` may be missing on duck-typed test
        doubles: unknown liveness is never treated as proof of a crash, and a
        non-zero exit status only counts while the process is not provably
        alive.
        """
        current_restarts = await self.server_process.restart_count()
        restart_delta = current_restarts - initial_restarts
        if restart_delta >= max_crash_restarts:
            logger.error(
                f"❌ llama-server crash-looping ({restart_delta} restarts) "
                f"while loading '{model_name}'"
            )
            return True

        # Also check if service entered failed state (Restart=on-failure with limit)
        if await self.server_process.is_failed():
            logger.error(f"❌ llama-server service failed while loading '{model_name}'")
            return True

        running_probe = getattr(self.server_process, "is_running", None)
        running = await running_probe() if callable(running_probe) else None
        if running is False:
            logger.error(f"❌ llama-server process exited while loading '{model_name}'")
            return True
        if running is None:
            # Liveness is unknown (the probe failed, or a double has none): a
            # non-zero exit status is still positive evidence the process
            # exited. A live unit has no non-zero exit status to report.
            exit_code = await self.server_process.service_exit_code()
            if exit_code not in (None, 0):
                logger.error(
                    f"❌ llama-server exited with code {exit_code} while loading "
                    f"'{model_name}'"
                )
                return True
            # A signal death is a crash even when the exit-code probe is
            # unavailable (its own probe can succeed while the liveness or
            # ExecMainStatus probe fails or races). ``_service_signal`` tolerates
            # doubles without the method and treats an unreadable answer as None.
            signal_name = await _service_signal(self.server_process)
            if signal_name is not None:
                logger.error(
                    f"❌ llama-server was killed by {signal_name} while loading "
                    f"'{model_name}'"
                )
                return True
        return False

    async def _wait_for_health(self, model_name: str = "") -> HealthWaitResult:
        """Poll llama-server health within the readiness budget.

        Returns a :class:`HealthWaitResult` (truthy only when healthy):
        ``healthy`` when /health answered 200, ``crashed`` when the backend
        died, exited non-zero or crash-looped, or ``timed_out`` when the
        readiness budget expired with the backend still not healthy and no
        crash evidence. The periodic check samples crash evidence every 5
        polls; the expiry check runs once more so a death the periodic
        sampling missed (short budget, or right at the end) is still a crash
        while a genuinely slow start is a wake timeout (caretaker#226).
        """
        initial_restarts = await self.server_process.restart_count()
        max_crash_restarts = 3  # If service restarts 3+ times, it's definitely broken

        for i in range(self.health_polls):
            if await self.server_process.health_ok(self.server_url):
                logger.info(f"✅ Server healthy after {i}s (model: {model_name})")
                return HealthWaitResult(HEALTH_WAIT_HEALTHY)

            # Every 5 seconds, check if the service is crash-looping
            if i > 3 and i % 5 == 0 and await self._health_wait_shows_crash(
                model_name, initial_restarts, max_crash_restarts
            ):
                return HealthWaitResult(HEALTH_WAIT_CRASHED)

            await asyncio.sleep(self.health_interval)

        if await self._health_wait_shows_crash(
            model_name, initial_restarts, max_crash_restarts
        ):
            return HealthWaitResult(HEALTH_WAIT_CRASHED)
        logger.error(f"❌ Server health timeout after {self.health_polls}s for '{model_name}'")
        return HealthWaitResult(HEALTH_WAIT_TIMED_OUT)

    async def _readiness_failure_error(
        self,
        model_name: str,
        wait: HealthWaitResult,
        *,
        target_config: dict[str, Any],
        desired_vision: bool,
    ) -> ModelLoadError:
        """Build the typed error for a readiness wait that ended unhealthy.

        A crash (or any outcome that is not positively a wake timeout) is
        recorded through :meth:`_detect_crash` and answered as
        :class:`ModelLoadError` — the existing ``model_load_failed`` contract
        with its crash record. A wake timeout stops the stalled backend
        (best-effort, the same orphan protection the crash path performs) but
        carries no crash record and is answered as :class:`ModelWakeTimeout`
        (``model_wake_timeout``, caretaker#226).
        """
        if wait.crashed or not wait.timed_out:
            crash = await self._detect_crash(
                model_name,
                config_snapshot=self._build_crash_config_snapshot(
                    model_name,
                    runtime_config=target_config,
                    vision_enabled=desired_vision,
                ),
            )
            return ModelLoadError(
                f"Model '{model_name}' failed to load: {crash.error_message}",
                crash_record=crash,
            )

        budget = self.health_polls * self.health_interval
        logger.warning(
            "⏳ Model '%s' wake timeout: not healthy within the readiness budget "
            "(%d poll(s) at %gs = %gs) — stopping the stalled backend",
            model_name,
            self.health_polls,
            self.health_interval,
            budget,
        )
        try:
            await self.server_process.stop()
        except Exception:  # best-effort, never masks the timeout
            logger.debug("Failed to stop service after wake timeout", exc_info=True)
        return ModelWakeTimeout(
            f"Model '{model_name}' did not become healthy within the readiness "
            f"budget ({self.health_polls} poll(s) at {self.health_interval:g}s); "
            "the backend started but the wake budget expired"
        )

    async def _detect_crash(
        self, model_name: str, config_snapshot: dict[str, Any] | None = None
    ) -> CrashRecord:
        """Extract error details from the ServerProcess's crash log source and record the crash."""
        error_msg = await self.server_process.crash_error()
        oom, oom_source = classify_oom(error_msg)
        config_snap = copy.deepcopy(config_snapshot) if config_snapshot is not None else self.models.get(model_name, {}).copy()

        crash = CrashRecord(
            timestamp=datetime.now(UTC).isoformat(),
            model=model_name,
            error_message=error_msg,
            exit_code=await self.server_process.service_exit_code(),
            config_snapshot=config_snap,
            oom=oom,
            oom_source=oom_source,
            signal=await _service_signal(self.server_process),
        )

        self.last_crash = crash
        self.crash_history.append(crash)
        if len(self.crash_history) > MAX_CRASH_HISTORY:
            self.crash_history = self.crash_history[-MAX_CRASH_HISTORY:]

        runtime_mode = config_snap.get("runtime_mode") if isinstance(config_snap, dict) else None
        effective = config_snap.get("effective_runtime_config") if isinstance(config_snap, dict) else None
        logger.error(
            "💥 Crash recorded: model=%s runtime_mode=%s effective_runtime=%s error=%s",
            model_name,
            runtime_mode or "unknown",
            effective or {},
            error_msg,
        )

        # Stop the service to prevent restart loops (best-effort: a failing
        # stop during crash handling must not swallow the original crash).
        try:
            await self.server_process.stop()
        except Exception:  # best-effort on the crash path
            logger.debug("Failed to stop service during crash handling", exc_info=True)

        return crash

    async def _fetch_props(self) -> dict[str, Any] | None:
        """Fetch llama-server ``GET /props`` with a short timeout.

        Returns the parsed JSON object, or ``None`` when the backend is
        unreachable, answers non-200, or returns an unparseable/non-object
        body. The caller decides whether that is fatal — under strict
        verification it is: success must be proven, never assumed.
        """
        try:
            async with httpx.AsyncClient(timeout=DEFAULT_PROPS_TIMEOUT) as client:
                resp = await client.get(f"{self.server_url}/props", headers=backend_headers())
        except Exception:  # noqa: BLE001 - any transport failure means "unverified"
            return None
        if resp.status_code != 200:
            return None
        try:
            data = resp.json()
        except Exception:  # noqa: BLE001 - unparseable body means "unverified"
            return None
        return data if isinstance(data, dict) else None

    async def _verify_loaded_model(self, model_name: str) -> str:
        """Strict post-load verification: /props must report the expected model path.

        Compares the backend-reported model path (``model_path`` field, with
        ``model`` as legacy fallback) against the configured path for
        ``model_name`` and returns the actually-served path on success.

        Raises :class:`ModelMismatchError` when the backend provably serves a
        different model, or when /props cannot be consulted at all — a
        fail-open here is exactly what let the 2026-09-01 incident confirm
        ``/ensure`` success while llama-server still served the previous
        model. Callers poll /health first (bounded), so a single
        short-timeout /props call suffices once the backend answers.
        """
        configured = llama_variant_config(self.models.get(model_name)) or {}
        expected = str(configured.get("path") or "")
        if not expected:
            raise ModelMismatchError(
                model_name,
                None,
                None,
                message=f"no configured model path to verify against for '{model_name}'",
            )
        data = await self._fetch_props()
        if data is None:
            raise ModelMismatchError(
                model_name,
                expected,
                None,
                message=f"backend verification unavailable: GET {self.server_url}/props failed",
            )
        actual = data.get("model_path") or data.get("model") or None
        if actual is None:
            raise ModelMismatchError(
                model_name,
                expected,
                None,
                message="backend /props did not expose a model path",
            )
        actual = str(actual)
        if self._model_paths_diverge(actual, expected):
            raise ModelMismatchError(model_name, expected, actual)
        logger.info(f"✅ Backend model verified: {model_name} ({Path(actual).name})")
        return actual

    @staticmethod
    def _model_paths_diverge(actual: str, expected: str) -> bool:
        """True when the /props model path and the configured path differ.

        Compared on :func:`os.path.realpath` (after ``~``-expansion) rather
        than strict string equality: llama-server may echo the launched path
        in resolved form while the configured path uses a symlink, relative
        segment or trailing-slash variant — the same file must verify OK,
        otherwise a correctly loaded model is reported as model_mismatch and
        /ensure burns a pointless stop/start retry before 503-ing. Only a
        genuinely different file counts as a mismatch. Falls back to raw
        string equality if the filesystem cannot resolve a path.
        """
        try:
            actual_resolved = os.path.realpath(os.path.expanduser(actual))
            expected_resolved = os.path.realpath(os.path.expanduser(expected))
        except (OSError, ValueError):
            return actual != expected
        return actual_resolved != expected_resolved

    async def _start_backend(
        self,
        model_name: str,
        *,
        target_config: dict[str, Any],
        desired_vision: bool,
    ) -> None:
        """Start llama-server, reporting a launcher failure as a typed load error.

        ``systemctl start`` reports an ExecStart that dies during exec
        (``Type=exec``/``notify``) as a ``RuntimeError``. Left unwrapped, that
        exception leaves ``/ensure`` as an opaque HTTP 500 and the real cause —
        llama-server's rejected argument, or the launcher's own ``ERROR:`` line
        — stays in journald only, which is exactly the operator complaint in
        issue #30.

        The crash-log summary is the authoritative message (it names the path
        and the reason). The start exception is the fallback when the backend
        exposes no log source at all (``DirectServerProcess``) or the journal is
        unreadable: an ``Unknown error`` placeholder must never be the answer.

        Raises :class:`ModelLoadError` with the recorded crash; the active-model
        bookkeeping is cleared because nothing of this model is running.
        """
        try:
            await self.server_process.start()
        except Exception as exc:  # converted below, never swallowed
            self._clear_launch_state()
            crash = await self._detect_crash(
                model_name,
                config_snapshot=self._build_crash_config_snapshot(
                    model_name,
                    runtime_config=target_config,
                    vision_enabled=desired_vision,
                ),
            )
            detail = crash.error_message
            if not detail or detail.startswith("Unknown error"):
                detail = f"launcher failed ({type(exc).__name__}): {exc}"
                crash.error_message = detail
            raise ModelLoadError(
                f"Model '{model_name}' failed to load: {detail}",
                crash_record=crash,
            ) from exc

    async def _retry_verified_start(
        self,
        model_name: str,
        *,
        desired_vision: bool,
        target_config: dict[str, Any],
    ) -> None:
        """One bounded stop/start cycle + wait + verify after a failed verification.

        The launch args for ``model_name`` are already written (the launcher
        re-reads them on start), so the retry is exactly stop → start → wait
        for health → verify — the bounded single retry for a launcher race
        that left the old model running after the first start.

        Raises :class:`ModelLoadError` (crash-recorded, active-model
        bookkeeping cleared) when the retried backend crashes, or its
        :class:`ModelWakeTimeout` subclass when the readiness budget expires
        with the backend still not healthy (caretaker#226); and
        :class:`ModelMismatchError` (bookkeeping cleared — nothing is
        verified-loaded) when the second verification also fails.
        """
        await self.server_process.stop()
        await self._start_backend(
            model_name, target_config=target_config, desired_vision=desired_vision
        )
        wait = await self._wait_for_health(model_name)
        if not wait:
            # The old model is no longer running: clear the "active model"
            # bookkeeping so a later same-model ensure/switch actually
            # restarts llama-server instead of short-circuiting as
            # "already active" (same contract as the primary load path).
            self._clear_launch_state()
            failure = await self._readiness_failure_error(
                model_name,
                wait,
                target_config=target_config,
                desired_vision=desired_vision,
            )
            raise failure
        try:
            await self._verify_loaded_model(model_name)
        except ModelMismatchError:
            # Truthful final state: the backend does not provably serve the
            # target model even after the bounded retry. Clear the active-model
            # bookkeeping so /status reports needs_reload instead of a model
            # the backend is not actually serving.
            self._clear_launch_state()
            raise

    # ---------------------------------------------------- engine exclusivity
    async def _probe_strata_engine(self, model_name: str) -> _StrataProbe:
        """Return what the exclusivity probe can prove about the other engine.

        ``STRATA_OWNED`` when the child handle is this process's, ``STRATA_FOREIGN``
        when something serves and this process disclaims it, ``STRATA_ABSENT``
        when nothing is proven to be on the device, and ``STRATA_UNKNOWN`` when
        the answer cannot be established (an unreadable probe, or an ownership
        record that is missing or not boolean).

        **Ownership decides; readiness only corroborates.** A child this process
        spawned can hold its packs on the device while reporting not-ready —
        mid-load, or wedged — so a "not ready" answer must never be read as "the
        GPU is free" for an engine we own. For an engine we do *not* own,
        readiness is the only witness there is, and it can prove only *that*
        something answers, never *whose* child it is: that evidence lives in the
        surface's own handle record, whose absence is ``STRATA_UNKNOWN`` — not
        "ours", because assuming ownership is how a process kills an engine it
        never started.

        Read-only by construction: it never stops, starts or signals anything,
        and it takes no Strata lifecycle lock — which is exactly why it is safe
        to call from inside the llama lifecycle lock (see
        :meth:`_swap_out_peer_engines` for where stopping is allowed).
        """
        surface = _strata_surface()
        try:
            up = await _strata_engine_ready(surface)
        except Exception as exc:  # noqa: BLE001 — an unreadable probe refuses
            logger.warning(
                "Engine exclusivity: the Strata readiness probe failed (%r) — refusing "
                "to load llama model '%s' while a second engine cannot be ruled out",
                exc,
                model_name,
            )
            return _StrataProbe(STRATA_UNKNOWN)
        ownership = _strata_engine_ownership(surface)
        if up is None:
            # The probe ran but could not answer, so nothing about the device is
            # provable. Refuse instead of assuming the GPU is free.
            return _StrataProbe(STRATA_UNKNOWN)
        if ownership is True:
            # Positively ours: release it whether or not it reports ready.
            # Readiness is not a footprint witness — a child that is still
            # loading, or wedged with its packs mapped, reports "not ready"
            # while already holding the VRAM (issue #54's collision is exactly
            # an engine on the device, not an engine answering requests).
            return _StrataProbe(STRATA_OWNED, up)
        if ownership is False:
            return _StrataProbe(STRATA_FOREIGN if up else STRATA_ABSENT, up)
        # Ownership unreadable and nothing serving: there is no engine to sign
        # for and none observed, so the load proceeds. Something *serving* with
        # an unreadable record is the fail-safe case and refuses.
        return _StrataProbe(STRATA_UNKNOWN if up else STRATA_ABSENT, up)

    async def _arbitrate_strata_engine(self, model_name: str) -> _StrataProbe | None:
        """Decide whether a Strata engine blocks this llama load — read-only.

        The mirror of the Strata surface's ``STOP_LLAMA``: for an engine *this
        process started* the swap is caretaker's job, but stopping it is
        :meth:`_swap_out_peer_engines`' step; this decision only reads the
        surface and refuses a foreign or unreadable engine with
        :class:`StrataEngineConflictError` before anything is touched
        (caretaker#97 review 5055705745). It returns the probe (``owned`` or
        ``absent``) for that swap step, or ``None`` when the entry is not this
        surface's business.

        Runs before the lifecycle lock, which is the only place the Strata
        lifecycle lock may be taken from here: ``ensure_strata`` holds its
        surface lock and then calls ``manager.unload()``, so the reverse order
        (this lock, then that one) would deadlock the two surfaces against each
        other.

        A model this surface does not drive returns immediately: ``/ensure``
        refuses a Strata entry in :meth:`_switch_model_locked`, and that refusal
        must not cost the host its running engine. The same goes for an entry
        the llama engine cannot launch: its launch spec is validated here, before
        the other engine is touched, so a request that can never succeed never
        takes a serving engine offline — nor hides the configuration error behind
        an engine conflict.
        """
        # Resolve against the freshest catalog, exactly like the locked path
        # does: the engine is what decides whether this surface has any business
        # with the GPU. A resolution error is the locked path's to raise — this
        # step must not invent a different one.
        self._maybe_reload_config()
        try:
            name, engine = self.resolve_model_target(model_name)
        except Exception:  # noqa: BLE001 — see above: the locked path owns the error
            return None
        if name not in self.models or engine != DEFAULT_MODEL_ENGINE:
            # Unknown model (the locked path answers 404) or another engine's
            # entry (it refuses with the surface that serves it): neither is a
            # device conflict, and neither may cost the host its engine.
            return None
        if self._launch_refusal(name) is not None:
            # An entry this engine cannot launch as configured (e.g. no GGUF
            # path) is refused by the locked path. Validating it here is what
            # keeps that refusal from first taking the serving engine offline —
            # the same order the Strata surface keeps for its own launch spec
            # (``_preflight_launch`` before ``_unload_llama``), and it keeps a
            # foreign engine from masking a configuration error as a conflict.
            return None

        probe = await self._probe_strata_engine(model_name)
        if probe.verdict in (STRATA_ABSENT, STRATA_OWNED):
            return probe
        raise _strata_engine_refusal(model_name, probe.verdict)

    async def _release_owned_strata_engine(
        self,
        model_name: str,
        *,
        release,
    ) -> None:
        """Run an already-reserved Strata release and log the unload.

        The admission (the strata lifecycle lock) is held by the caller, so the
        reserved callable is awaited instead of ``release_strata()`` — which
        would try to re-acquire the non-reentrant lock (caretaker#97 review
        5055766397).

        The probe from the pre-lock decision is stale by now: a concurrent
        ``/ensure`` can have stopped the engine before this admission was
        granted (review 5055811959). The surface is re-probed under the held
        admission first — absent means nothing is left to stop, and the llama
        load proceeds; a foreign/unreadable state still refuses with the typed
        conflict rather than stopping something this process cannot sign for.
        Only a still-owned engine is released. Total by design: either the
        engine is gone when this returns, or the caller gets a typed refusal. A
        release that fails — including the surface's own "still serving after
        the stop" verdict for a handle it cannot sign for — leaves the GPU
        occupied, and loading next to it is the exact failure this issue is
        about.
        """
        surface = _strata_surface()
        current = await self._probe_strata_engine(model_name)
        if current.verdict == STRATA_ABSENT:
            return
        if current.verdict != STRATA_OWNED:
            raise _strata_engine_refusal(model_name, current.verdict)
        try:
            released = await release()
        except surface.StrataLifecycleError as exc:
            raise _strata_stop_refusal(model_name, f"{exc.code}: {exc}") from exc
        except Exception as exc:
            # Any other failure means the engine may still be holding the GPU:
            # "we tried" is not "it is gone", so the load refuses.
            raise _strata_stop_refusal(model_name, repr(exc)) from exc
        report = released if isinstance(released, Mapping) else {}
        logger.info(
            "🔀 Strata engine released to free the GPU for llama model '%s' "
            "(serving=%s engine model=%s profile=%s pid=%s) — the engines are peers, "
            "the device is not shared",
            model_name,
            current.serving,
            report.get("model"),
            report.get("profile"),
            report.get("pid"),
        )

    async def _refuse_strata_overlap(self, model_name: str) -> None:
        """Refuse a llama load if the other engine is serving *right now*.

        The under-lock counterpart of :meth:`_arbitrate_strata_engine`: the
        arbitration ran before this lock, so a concurrent ``/strata/ensure`` (or
        a catalog rewrite) can have put the engine back on the GPU in between.
        This step only refuses — stopping here would take the Strata lifecycle
        lock while holding this one, the deadlock the arbitration documents — and
        an engine that reappeared this way is either ours (retry swaps it) or
        foreign (a human has to free it).

        It also runs for callers that bypass the arbitration entirely, the
        watchdog being the one that matters: a background recovery must not load
        llama next to a serving engine either.
        """
        probe = await self._probe_strata_engine(model_name)
        if probe.verdict == STRATA_ABSENT:
            return
        raise _strata_engine_refusal(model_name, probe.verdict)

    async def _arbitrate_basalt_engine(
        self, model_name: str
    ) -> _BasaltProbe | None:
        """Decide whether a Basalt engine blocks this llama load — read-only.

        The Basalt mirror of :meth:`_arbitrate_strata_engine`. Measured on this
        host (2026-12-25): the Basalt engine held 13,840 MiB on the 5060 Ti and
        the next llama load died inside llama.cpp with ``cudaMalloc failed: out
        of memory``. Basalt's ensure already unloads llama-server and Strata's
        ensure already evicts a warm Basalt; this closes the missing direction.

        Returns the probe for an owned or absent engine so
        :meth:`_swap_out_peer_engines` can release it once every engine's
        refusal has been ruled out; an engine this process did not start — or
        cannot prove it started — is never touched and raises
        :class:`StrataEngineConflictError` here (caretaker#97 review
        5055705745). ``None`` means the entry is not this surface's business.

        Runs before the llama lifecycle lock, like the Strata arbitration:
        Basalt's own ensure holds its module lock while unloading llama-server,
        so stopping Basalt while holding the llama lifecycle lock would close
        that cycle into a deadlock. A model this surface does not drive, or
        cannot launch as configured, returns untouched for the reasons the
        Strata lane documents.
        """
        # Resolve against the freshest catalog, exactly like the locked path
        # does: an unknown model (404) or another engine's entry (refused with
        # its surface) is not a device conflict and must not cost the host its
        # engine.
        self._maybe_reload_config()
        try:
            name, engine = self.resolve_model_target(model_name)
        except Exception:  # noqa: BLE001 — the locked path owns the error
            return None
        if name not in self.models or engine != DEFAULT_MODEL_ENGINE:
            return None
        if self._launch_refusal(name) is not None:
            # An entry this engine cannot launch is refused by the locked path;
            # validating it here keeps that refusal from first taking the
            # serving engine offline or masking a configuration error behind a
            # device conflict.
            return None

        surface = _basalt_surface()
        probe = await _probe_basalt_engine(surface, model_name)
        if probe.verdict in (BASALT_ABSENT, BASALT_OWNED):
            return probe
        raise _basalt_engine_refusal(model_name, probe.verdict)

    async def _swap_out_peer_engines(
        self,
        model_name: str,
        *,
        strata_probe: _StrataProbe | None,
        basalt_probe: _BasaltProbe | None,
        deadline: float | None = None,
    ) -> bool:
        """Stop the owned peer engines this llama load may clear, and log it.

        Runs only after both :meth:`_arbitrate_strata_engine` and
        :meth:`_arbitrate_basalt_engine` returned without a refusal
        (caretaker#97 review 5055705745): a foreign or unreadable Basalt engine
        can no longer cost the host its owned Strata engine before the 409.

        Both admissions are reserved **before** either engine is stopped, in the
        one order both surfaces already agree on: strata's lifecycle lock first,
        then basalt's module lock — exactly the order ``strata.ensure_strata``
        takes them through ``_admit_basalt_eviction`` (caretaker#97 review
        5055766397). Taking basalt's lock and then calling ``release_strata()``
        (which wants strata's lock) would close that cycle into a deadlock with
        a concurrent llama ensure + strata ensure. A busy admission past the wait
        budget answers ``lifecycle_busy`` while both engines are still serving,
        and ``lifecycle_busy`` passes through untouched.

        The reserved releases run under the held admissions (release callables,
        never ``release_strata()``/``release_basalt()``, which would re-acquire
        their own non-reentrant locks): the owned Strata engine first, then the
        owned Basalt engine; either failure is the typed refusal the
        corresponding lane defines.

        ``deadline`` is the one wall-clock deadline ``switch_model`` computed for
        this request; the remaining time is re-read before each admission so the
        peer waits share the single budget the 409 contract advertises
        (caretaker#97 review 5055811969). Returns ``True`` when a peer admission
        was taken (the caller then hands the lifecycle lock only what is left) and
        ``False`` when neither engine is owned (no peer wait was spent).
        """
        strata_owned = strata_probe is not None and strata_probe.verdict == STRATA_OWNED
        basalt_owned = basalt_probe is not None and basalt_probe.verdict == BASALT_OWNED
        if not strata_owned and not basalt_owned:
            return False
        strata_surface = _strata_surface() if strata_owned else None
        basalt_surface = _basalt_surface() if basalt_owned else None

        # AsyncExitStack unwinds in reverse order (basalt's lock, then strata's)
        # and only tracks an admission that actually entered — a busy or broken
        # admission leaves nothing half-held.
        async with AsyncExitStack() as reservations:
            strata_release = None
            basalt_release = None
            if strata_surface is not None:
                try:
                    strata_release = await reservations.enter_async_context(
                        strata_surface.admit_release(_remaining_budget(deadline))
                    )
                except LifecycleBusyError:
                    raise
                except strata_surface.StrataLifecycleError as exc:
                    raise _strata_stop_refusal(
                        model_name, f"{exc.code}: {exc}"
                    ) from exc
                except Exception as exc:
                    raise _strata_stop_refusal(model_name, repr(exc)) from exc
            if basalt_surface is not None:
                try:
                    basalt_release = await reservations.enter_async_context(
                        basalt_surface.admit_release(_remaining_budget(deadline))
                    )
                except LifecycleBusyError:
                    raise
                except basalt_surface.BasaltLifecycleError as exc:
                    # An owned engine was on the device when the decision ran; a
                    # release that cannot resolve its configuration is a failed
                    # stop, never a no-op (caretaker#97 review 5055670164).
                    raise _basalt_stop_refusal(
                        model_name, f"{exc.code}: {exc}"
                    ) from exc
                except FileNotFoundError as exc:
                    raise _basalt_stop_refusal(model_name, repr(exc)) from exc
                except Exception as exc:
                    raise _basalt_stop_refusal(model_name, repr(exc)) from exc
            if strata_surface is not None:
                await self._release_owned_strata_engine(
                    model_name,
                    release=strata_release,
                )
            if basalt_surface is not None:
                await self._release_owned_basalt_engine(
                    model_name, release=basalt_release
                )
        return True

    async def _release_owned_basalt_engine(
        self,
        model_name: str,
        *,
        release,
    ) -> None:
        """Run an already-reserved Basalt release, verify it, and log the swap.

        The probe from the pre-lock decision is stale by now: a concurrent
        ``/ensure`` can have stopped the engine before this admission was
        granted (review 5055811959), and ``_release_locked`` treats an empty
        port as an idempotent success while a replacement on the port is a
        conflict. The surface is therefore re-probed under the held admission
        first — absent means nothing is left to stop and the llama load
        proceeds; a foreign/unreadable state still refuses with the typed
        conflict; only a still-owned engine is released. Total by design:
        either the engine is gone when this returns, or the caller gets a typed
        refusal. The admission is held by the caller, so anything answering the
        post-release probe is an engine the release did not remove rather than a
        concurrent ensure. ``lifecycle_busy`` is not possible here and passes
        through if it ever surfaces.
        """
        surface = _basalt_surface()
        current = await _probe_basalt_engine(surface, model_name)
        if current.verdict == BASALT_ABSENT:
            return
        if current.verdict != BASALT_OWNED:
            raise _basalt_engine_refusal(model_name, current.verdict)
        try:
            report = await release()
            # The admission is still held here, so anything answering now
            # is not a concurrent ensure: it is an engine this release did
            # not remove. Verify instead of trusting the return value.
            left = await _probe_basalt_engine(surface, model_name)
        except LifecycleBusyError:
            raise
        except surface.BasaltLifecycleError as exc:
            # This method is only entered once the probe said the engine is OURS
            # and on the device (caretaker#97 review 5055670164). A release that
            # cannot resolve its configuration or its binary is therefore a
            # failed stop, never the probe's "not configured" no-op: returning
            # would let llama load next to the still-running tree.
            raise _basalt_stop_refusal(model_name, f"{exc.code}: {exc}") from exc
        except FileNotFoundError as exc:
            raise _basalt_stop_refusal(model_name, repr(exc)) from exc
        except Exception as exc:
            # Any other failure means the engine may still be holding the GPU:
            # "we tried" is not "it is gone", so the load refuses.
            raise _basalt_stop_refusal(model_name, repr(exc)) from exc
        if left.verdict != BASALT_ABSENT:
            raise _basalt_stop_refusal(
                model_name,
                "the engine still answers after the release"
                if left.verdict in (BASALT_OWNED, BASALT_FOREIGN)
                else "the release could not prove the engine is gone",
            )
        report_map = report if isinstance(report, Mapping) else {}
        logger.info(
            "🔀 Basalt engine released to free the GPU for llama model '%s' "
            "(serving=%s engine model=%s pid=%s) — the engines are peers, "
            "the device is not shared",
            model_name,
            current.serving,
            report_map.get("model") or current.model,
            report_map.get("pid") or current.pid,
        )

    async def _refuse_basalt_overlap(self, model_name: str) -> None:
        """Refuse a llama load if a Basalt engine is serving *right now*.

        The under-lock counterpart of :meth:`_arbitrate_basalt_engine`, mirroring
        :meth:`_refuse_strata_overlap`: a concurrent ``/basalt/ensure`` can put
        its engine on the GPU between the pre-lock swap and this load, and the
        watchdog reaches :meth:`_switch_model_locked` without the arbitration.
        This step only refuses — stopping here would take the Basalt module lock
        while holding the llama lifecycle lock, the inverse of the order
        Basalt's ensure takes (its lock, then llama's unload), so it would
        deadlock the two surfaces against each other.
        """
        probe = await _probe_basalt_engine(_basalt_surface(), model_name)
        if probe.verdict == BASALT_ABSENT:
            return
        raise _basalt_engine_refusal(model_name, probe.verdict)

    # ------------------------------------------------------------- orchestrator
    def _current_lifecycle_holder(self) -> str | None:
        """The operation holding the lifecycle lock RIGHT NOW (``None`` = unknown).

        A resolver rather than a snapshot: a request that queued behind ``A`` can
        still be waiting when ``A`` finishes and an earlier waiter ``B`` takes
        over. The refusal must name ``B`` — the operation that actually blocks
        the caller — not ``A`` (caretaker#65 review round 2).
        """
        return self._lifecycle_holder if self._lifecycle_lock.locked() else None

    @asynccontextmanager
    async def _hold_lifecycle(
        self, operation: str, *, wait_budget: float | None = None
    ) -> AsyncIterator[None]:
        """Hold the lifecycle lock as ``operation``, optionally with a bounded wait.

        ``wait_budget`` is what the caller's request has left of its admission
        budget (:class:`AdmissionBudget`), and it is spent on this one
        acquisition: past it the request is refused with
        :class:`LifecycleBusyError`, a served and explainable answer, instead of
        queueing silently behind a model switch until the caller's own deadline
        expires and it reports a transport error. ``None`` keeps the historical
        unbounded wait — what the internal callers (watchdog recovery, the Comfy
        eviction hook) need, since they have no client deadline to protect.
        ``0`` never queues: a held lock is refused immediately.

        The wait and its outcome are logged (see
        :meth:`AdmissionBudget.acquire`), because "a request was waiting" is the
        evidence the daemon was missing in the 2026-12-09 incident: its journal
        showed the switch and nothing else.

        ``operation`` is recorded as the holder, so a refusal can name the
        operation in flight — resolved at refusal time, so a holder handoff is
        named correctly. Only the acquisition is bounded: what the lock protects
        and how long the operation itself may take are unchanged.
        """
        lock = self._lifecycle_lock
        await AdmissionBudget(wait_budget, operation=operation).acquire(
            lock,
            holder=self._current_lifecycle_holder,
            lock_label="lifecycle lock",
        )
        self._lifecycle_holder = operation
        try:
            yield
        finally:
            # Cleared before the release, never after: the next holder and this
            # one must never be reported as the same operation.
            self._lifecycle_holder = None
            lock.release()

    async def switch_model(
        self,
        model_name: str,
        *,
        enable_vision: bool | None = None,
        context_hint: int | None = None,
        force: bool = False,
        wait_budget: float | None = None,
    ) -> bool:
        """Swap the running llama-server to ``model_name``.

        The gateway keeps registry/choice/pinning/switch-allowlist; here we only
        execute: no-op when the same model+vision is already active, not
        drifted, and /props verifies the backend really serves it; else
        auto-save context → stop → write args → free GPU memory → start →
        wait for health (crash-aware) → persist signature → verify /props
        (strict; one bounded stop/start retry on mismatch) → restore context.

        Returns ``fresh_load``: ``True`` when this call actually (re)started
        llama-server (the backend is fresh — any prior in-memory session state
        is gone and the gateway may restore the saved context), ``False`` when
        the request was a no-op fast-path (the live session is authoritative —
        nothing was restarted, so restoring a saved context would clobber the
        live one).

        Raises :class:`ModelLoadError` when the backend fails to become
        healthy — its :class:`ModelWakeTimeout` subclass when the readiness
        budget simply expired with the process still not healthy, plain
        :class:`ModelLoadError` with the crash record when it crashed
        (caretaker#226) — and :class:`ModelMismatchError` when GET /props cannot prove
        the backend serves ``model_name`` (after the bounded retry) — the
        caller must never report success in that case (2026-09-01 incident:
        /ensure confirmed a model while llama-server still served the previous
        one). An entry this engine does not own refuses BEFORE any lifecycle
        action: :class:`UnsupportedModelEngineError` for another engine's entry
        and :class:`LlamaLaunchConfigError` for a non-flat llama entry. An entry
        this engine *does* own still cannot load while another engine holds the
        GPU: an engine this process started is stopped first, and one it did not
        (or cannot prove it did) refuses with :class:`StrataEngineConflictError`
        instead of failing deeper inside llama.cpp — for both the Strata
        (caretaker#54) and the Basalt engine (caretaker#97).

        ``wait_budget`` bounds the wait for the lifecycle lock (caretaker#65):
        the ensure surface passes the caller's budget so a concurrent switch
        yields :class:`LifecycleBusyError` instead of an unbounded queue. ``None``
        (internal callers) waits as long as the in-flight operation takes.
        """
        # Engine exclusivity runs BEFORE the lifecycle lock, deliberately: the
        # Strata surface serializes its own ensure on a surface lock and then
        # calls ``manager.unload()``, which takes this one. Stopping it while
        # holding this lock would close that cycle into a deadlock. The Basalt
        # surface does the same (its module lock, then ``manager.unload()``), so
        # its arbitration runs here too (caretaker#97).
        #
        # Both peer decisions are read-only and run first, so a refusal from one
        # lane can no longer cost the host an engine the other lane already
        # stopped (review 5055705745). Only once no refusal stands does
        # ``_swap_out_peer_engines`` stop/release the owned engines, reserving
        # both peer admissions (Strata's lock then Basalt's) before any
        # destructive step.
        #
        # One deadline covers the whole admission path (review 5055811969): the
        # peer admissions and the lifecycle lock share the request's wait budget
        # instead of each granting a fresh one. A request with no peer engines
        # keeps the historical full budget for the lifecycle lock. It starts
        # only after the read-only probes (review 5055932141): a slow or wedged
        # peer status probe must not eat the admission budget that decides
        # whether a stop is safe — the probe has its own HTTP timeout.
        strata_probe = await self._arbitrate_strata_engine(model_name)
        basalt_probe = await self._arbitrate_basalt_engine(model_name)
        deadline = None if wait_budget is None else time.monotonic() + wait_budget
        peer_admitted = await self._swap_out_peer_engines(
            model_name,
            strata_probe=strata_probe,
            basalt_probe=basalt_probe,
            deadline=deadline,
        )
        lifecycle_budget = (
            _remaining_budget(deadline) if peer_admitted else wait_budget
        )
        async with self._hold_lifecycle(
            f"switch_model {model_name}", wait_budget=lifecycle_budget
        ):
            # Config hot-reload first: this switch must resolve aliases and
            # validate against the freshest models.local.settings.yaml, not a
            # snapshot from daemon start (or a previous call).
            self._maybe_reload_config()
            # Invalidate even same-model/no-op observations: the foreground
            # request is authoritative over a previously scheduled restart.
            self._lifecycle_generation += 1
            if self.resolve_model_target(model_name)[0] in self.models:
                self._watchdog_retry_model = None
            return await self._switch_model_locked(
                model_name, enable_vision=enable_vision,
                context_hint=context_hint, force=force,
            )

    async def _switch_model_locked(
        self,
        model_name: str,
        *,
        enable_vision: bool | None = None,
        context_hint: int | None = None,
        force: bool = False,
    ) -> bool:
        """Execute a switch with the lifecycle lock already held by the caller."""
        model_name, engine = self.resolve_model_target(model_name)
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found in configuration")
        if engine != DEFAULT_MODEL_ENGINE:
            # The invariant lives here, not only at the route: no caller of the
            # switch may hand a strata (or future third-engine) entry to the
            # llama args builder. Refuse BEFORE the drift check, the context
            # save and the stop, so a request that can never succeed does not
            # touch the running backend.
            raise UnsupportedModelEngineError(model_name, engine)
        refusal = self._launch_refusal(model_name)
        if refusal is not None:
            raise refusal
        # Engine exclusivity, re-checked under the lock (caretaker#54, #97): the
        # swaps in ``switch_model`` ran before this lock, so a concurrent
        # ``/strata/ensure`` or ``/basalt/ensure`` can have put the other engine
        # back on the GPU since — and internal callers (the watchdog) reach this
        # method without the arbitration at all. Refuse rather than load two
        # engines onto one device; never report a no-op success over a foreign
        # engine either.
        await self._refuse_strata_overlap(model_name)
        await self._refuse_basalt_overlap(model_name)

        desired_vision = self._resolve_runtime_vision_flag(model_name, enable_vision)
        drifted = self._config_drifted(model_name, enable_vision=desired_vision, context_hint=context_hint)
        if (
            not force
            and model_name == self.current_model
            and desired_vision == self.current_vision_enabled
            and not drifted
        ):
            # The no-op is only truthful when the backend actually lives: a
            # crash between watchdog ticks (or a KillMode=control-group stop)
            # can leave ``current_model`` set with a dead llama-server.
            # Report "already active" then would lie to the gateway
            # (``ok: true, fresh_load: false`` on a dead backend) — refuse the
            # no-op and fall through to the real (re)load path so the ensure
            # heals the backend instead.  Uses ``self.server_url`` (call-time
            # resolved, same as _wait_for_health and the watchdog tick) — NOT
            # the import-time SERVER_URL default — so the gate probes the same
            # endpoint the rest of the flow probes.
            if await self.server_process.health_ok(self.server_url):
                # The no-op is only truthful when the backend actually lives AND
                # provably serves the requested model: a crash between watchdog
                # ticks (or a KillMode=control-group stop) can leave
                # ``current_model`` set with a dead llama-server, and a launcher
                # race can leave it alive but serving the WRONG model (the
                # 2026-09-01 incident: bookkeeping said qwen, /props showed
                # gemma). Either way the no-op would lie to the gateway
                # (``ok: true, fresh_load: false`` on a wrong backend) — refuse
                # it and fall through to the real (re)load path so the ensure
                # heals the backend instead.  Uses ``self.server_url`` (call-time
                # resolved, same as _wait_for_health and the watchdog tick) — NOT
                # the import-time SERVER_URL default — so the gate probes the same
                # endpoint the rest of the flow probes.
                try:
                    await self._verify_loaded_model(model_name)
                except ModelMismatchError as exc:
                    logger.warning(
                        f"Model {model_name} is marked active but the backend "
                        f"serves a different model ({exc}) — reloading to heal "
                        "(no-op refused)"
                    )
                    # The running session belongs to the WRONG model: its
                    # context must not be auto-saved under this target model's
                    # auto_save_ filename during the healing reload below.
                    self._skip_next_context_save = True
                else:
                    self.is_unloaded = False  # a live server is active; not unloaded
                    # Warn-only VRAM re-book after a config hot-reload: the
                    # no-op must never fail a healthy backend on a bookkeeping
                    # estimate (raising here would flap a working model off
                    # the gateway), but ``active_sizes`` should track a changed
                    # ``size_mb`` in the common case so the next cross-model
                    # acquire budget-checks on fresh numbers. The lifecycle
                    # lock is held, so watchdog ticks cannot interleave;
                    # ``_switch_in_progress`` stays False — this is not a
                    # lifecycle transition, only slot bookkeeping.
                    if self.vram is not None and model_name in self.vram.active_sizes:
                        new_size = get_model_size_mb(
                            model_name, self.models.get(model_name)
                        )
                        if new_size != self.vram.active_sizes.get(model_name):
                            try:
                                await self.vram.update_size(model_name, new_size)
                                logger.info(
                                    "VRAM slot re-sized (no-op path): '%s' → %dMB",
                                    model_name,
                                    new_size,
                                )
                            except VramLimitExceededError:
                                logger.warning(
                                    "Configured size_mb for '%s' (%dMB) exceeds the "
                                    "VRAM budget — the model keeps running with its "
                                    "previous booking (%dMB)",
                                    model_name,
                                    new_size,
                                    self.vram.active_sizes.get(model_name),
                                )
                    logger.info(f"Model {model_name} is already active")
                    return False
            else:
                logger.warning(
                    f"Model {model_name} is marked active but the backend does not "
                    "answer health — reloading to heal (no-op refused)"
                )
        if drifted:
            logger.info(
                f"🔄 Config drift detected for '{model_name}' "
                "(settings changed in models.yaml) — reloading to apply new settings"
            )

        # Mark a lifecycle transition in flight so the watchdog does not race
        # this load. The no-op fast-path above returns early, so this only runs
        # on a real (re)load. ``_switch_in_progress`` and the config build live
        # INSIDE the try so a raise in either (e.g. a malformed model entry in
        # build_runtime_config) still clears the flag via the finally — the
        # watchdog must never be permanently disabled by a stuck transition.
        try:
            self._switch_in_progress = True
            target_config = self.build_runtime_config(
                model_name, enable_vision=desired_vision, context_hint=context_hint
            )
            # VRAM slot: a swap A→B frees A's slot *before* acquiring B — this
            # switch stops the old model itself, so waiting for space only this
            # switch could free would deadlock forever. A same-model
            # reload/restart (drift, force) keeps the slot it already holds, so
            # it never double-acquires. Inside the try so a fail-fast (model
            # bigger than the whole budget) can never leave
            # ``_switch_in_progress`` stuck.
            held_model = self.current_model if self.vram is not None else None
            if self.vram is not None:
                if held_model is not None and held_model != model_name:
                    # Capture the EXACT reservation before releasing it: the
                    # rollback must re-book this number, not a recomputation
                    # from the (hot-reloadable) config — a grown ``size_mb``
                    # need not fit the budget the running process was admitted
                    # under, so a recomputed restore could fail and leave the
                    # live model unreserved.
                    held_size = self.vram.active_sizes.get(held_model)
                    await self.vram.release(held_model)
                    if held_size is not None:
                        self._vram_released_held = (held_model, held_size)
                if held_model != model_name:
                    await self.vram.acquire(
                        model_name,
                        get_model_size_mb(model_name, self.models.get(model_name)),
                    )
                else:
                    # Same-name reload/restart (drift or force): the held slot
                    # stays, but a config hot-reload may have changed the
                    # entry's ``size_mb`` — re-book the footprint in place so
                    # active_sizes cannot understate (later acquires would
                    # overcommit). Strict and non-blocking: growing beyond the
                    # budget fails the switch HERE, before any backend
                    # teardown; shrinking just updates the reservation.
                    old_size = self.vram.active_sizes.get(model_name)
                    new_size = get_model_size_mb(
                        model_name, self.models.get(model_name)
                    )
                    if old_size != new_size:
                        await self.vram.update_size(model_name, new_size)
                        # Booked for the except-path revert: the update is
                        # published, but the backend still runs the OLD
                        # footprint until the new process is up.
                        self._vram_size_update = (model_name, old_size)

            logger.info(
                "Switching from %s [%s] to %s [%s]",
                self.current_model,
                "vision" if self.current_vision_enabled else "text",
                model_name,
                "vision" if desired_vision else "text",
            )
            # 1. Auto-save current context (only if a model is actually loaded —
            #    on the first switch current_model is None, so nothing to save).
            #    Skipped when the active-model bookkeeping is known-stale (no-op
            #    refused on a wrong-model backend): the running session belongs
            #    to a different model and saving it under the target's
            #    auto_save_ name would pollute the target's restore file.
            if self.current_model is not None:
                if getattr(self, "_skip_next_context_save", False):
                    self._skip_next_context_save = False
                    logger.info(
                        "Skipping context auto-save: the backend was serving a "
                        "different model than the active-model bookkeeping claims "
                        f"(healing reload to '{model_name}')"
                    )
                else:
                    await self._save_context(f"auto_save_{self.current_model}")

            # Teardown boundary — the pre-stop rollback window ends HERE. Both
            # rollback tokens describe the OLD backend's footprint, which only
            # exists until this stop: a same-name re-size revert or a released
            # swap slot restored after the stop would overwrite the booking of
            # the process that comes up instead (understating ``active_sizes``
            # for whatever runs next), and a post-start failure sets
            # ``current_model`` again, so the except-path guard can no longer
            # tell an old backend from the new one.
            self._vram_size_update = None
            self._vram_released_held = None

            # 2. Stop llama-server. The old model is no longer running: clear the
            #    active-model bookkeeping NOW, so a later exception (args write,
            #    GPU free, start) cannot leave a stale "old model active" state.
            self._clear_launch_state()
            self.is_unloaded = False
            await self.server_process.stop()

            # 3. Write new model args
            logger.info(
                "Runtime config for %s [%s]: context=%s ngl=%s split=%s mmproj=%s",
                model_name,
                "vision" if desired_vision else "text",
                target_config.get("context"),
                target_config.get("ngl"),
                target_config.get("tensor_split") or "auto",
                target_config.get("mmproj") or "none",
            )
            self._write_server_args(target_config)

            # 4. Free GPU memory. ComfyUI's /free is asynchronous: this waits
            #    (bounded) for its queue to drain and for free VRAM to settle,
            #    and raises ModelLoadError (no crash record) BEFORE the start
            #    below when ComfyUI stays busy (caretaker#103).
            await self._free_gpu_memory()

            # 5. Start llama-server. A start that fails *synchronously* (the
            #    launcher's pre-flight guard, or llama-server rejecting an
            #    argument) becomes a typed ModelLoadError carrying the journal
            #    cause instead of an opaque 500 (issue #30).
            await self._start_backend(
                model_name, target_config=target_config, desired_vision=desired_vision
            )

            # 6. Wait for health with crash detection
            wait = await self._wait_for_health(model_name)

            if not wait:
                # The old model is no longer running: clear the "active model"
                # bookkeeping so a later same-model ensure/switch actually
                # restarts llama-server instead of short-circuiting as
                # "already active".
                self._clear_launch_state()
                failure = await self._readiness_failure_error(
                    model_name,
                    wait,
                    target_config=target_config,
                    desired_vision=desired_vision,
                )
                raise failure

            self.current_model = model_name
            self.current_vision_enabled = desired_vision
            # Same dict `_write_server_args` renders, read AFTER the hint was clamped:
            # `ctx = config.get("context", 4096)` feeds `-c {ctx}`, so this is the number
            # the launcher was given.
            self.launched_context = target_config.get("context", 4096)
            self.is_unloaded = False
            self._loaded_at = time.time()
            # Persist the launch signature so future same-model requests can
            # detect config drift and reload instead of skipping.
            launch_sig = self._compute_launch_signature(
                model_name, enable_vision=desired_vision, context_hint=context_hint
            )
            if launch_sig is not None:
                self._write_persisted_signature(launch_sig)
            self.reset_vision_validation(model_name)
            logger.info(f"✅ Model '{model_name}' loaded successfully")

            # Post-switch verification — STRICT since the 2026-09-01 incident:
            # /ensure may only report success when GET /props proves the
            # backend serves the requested model (a warn-only check here let a
            # launcher race confirm the old model as "loaded"). On a mismatch,
            # retry ONCE — bounded: one more stop/start cycle + wait + verify —
            # before failing the request.
            try:
                await self._verify_loaded_model(model_name)
            except ModelMismatchError as first:
                logger.warning(
                    f"⚠️ Post-load verification failed for '{model_name}' ({first}) "
                    "— retrying once (stop/start + wait + verify)"
                )
                await self._retry_verified_start(
                    model_name,
                    desired_vision=desired_vision,
                    target_config=target_config,
                )

            # 7. Restore context if exists.
            try:
                await self._load_context(f"auto_save_{model_name}")
            except Exception:  # noqa: BLE001
                logger.info(f"No auto-save found for {model_name}, starting fresh.")
        except BaseException:
            # Restore truthful VRAM accounting for whatever the failure state is:
            # - current_model is still set (failure before the stop, e.g. a
            #   failed acquire on the new model or a build error): the old
            #   server keeps running, so its slot must be restored if it was
            #   released for a swap — otherwise the scheduler under-counts and
            #   a later load can overcommit.
            # - current_model is None (failure after the stop, or cold start):
            #   the new model is not running, so release its slot — a swap
            #   frees the just-acquired slot, a same-model reload frees the
            #   slot it kept (its server is dead; holding it would
            #   phantom-block others), a cold-start failure is a no-op decrement.
            if self.vram is not None:
                # A same-name size update may have been published before the
                # failure. Revert it while the OLD backend still runs (failure
                # BEFORE the stop: ``current_model`` not yet cleared — it
                # serves the old footprint, so the reservation must return to
                # the old size). After the stop, the release branch below
                # frees the slot entirely — no double handling. The revert is
                # guarded: its own failure must never mask the original one.
                pending_size_update = self._vram_size_update
                self._vram_size_update = None
                released_held = self._vram_released_held
                self._vram_released_held = None
                if pending_size_update is not None and self.current_model is not None:
                    update_model, update_old_size = pending_size_update
                    try:
                        await self.vram.update_size(update_model, update_old_size)
                    except Exception:  # noqa: BLE001 - revert is best-effort, never masks the raise
                        logger.warning(
                            "VRAM size revert for '%s' to %sMB failed — active_sizes "
                            "may be inaccurate until the next switch",
                            update_model,
                            update_old_size,
                        )
                if self.current_model is not None:
                    if released_held is not None:
                        # Nothing of the failed swap target survives: it never
                        # started, so a slot its acquire already booked must be
                        # freed — otherwise it is a phantom that, together with
                        # the restored footprint, blocks every later acquire on
                        # space no release can free.
                        if self.vram.active_counts.get(model_name, 0) > 0:
                            await self.vram.release(model_name)
                        # The swap released the running model's slot to make
                        # room for the target. This failure is pre-stop (a
                        # post-stop failure has already retired the token), so
                        # the old backend still runs and gets the EXACT
                        # reservation it held back — non-blocking, because a
                        # running backend's footprint is reality even when the
                        # reloaded config no longer fits the budget.
                        await self.vram.restore_held(*released_held)
                        logger.info(
                            "VRAM slot for '%s' restored (%dMB) after the failed "
                            "switch to '%s'",
                            released_held[0],
                            released_held[1],
                            model_name,
                        )
                    elif self.vram.active_counts.get(self.current_model, 0) == 0:
                        await self.vram.acquire(
                            self.current_model,
                            get_model_size_mb(
                                self.current_model,
                                self.models.get(self.current_model),
                            ),
                        )
                else:
                    await self.vram.release(model_name)
            if self.current_model is None:
                # The new model is not running (failure after the stop, or a
                # cold-start failure): nothing is loaded, so a stale
                # _loaded_at from the PREVIOUS model must not survive —
                # health() would report a phantom load-age while
                # current_model is None (pre-existing oddity, fixed
                # 2026-09-02).
                self._loaded_at = None
            # One-shot scope: a failure must not leave the skip-flag armed and
            # silently suppress a legitimate auto-save on the NEXT switch.
            self._skip_next_context_save = False
            raise
        finally:
            self._switch_in_progress = False
            self._vram_size_update = None
            self._vram_released_held = None

        # Only reached on the successful (re)load path: the backend was freshly
        # started, so in-memory session state is gone and the gateway may
        # restore the target model's saved context.
        return True

    def resolve_model_alias(self, model_name: str) -> str:
        """Resolve ``model_name`` through the host config's alias map.

        Bounded walk (max 5 hops) so alias→alias chains resolve while a cycle
        in the operator config cannot loop forever. Names not present in the
        alias map pass through unchanged — the canonical membership check
        downstream still rejects genuinely unknown models with the existing
        404 ``model_not_found`` contract.
        """
        name = model_name
        seen: set[str] = set()
        for _ in range(5):
            target = self.aliases.get(name)
            if target is None or target in seen:
                break
            seen.add(name)
            name = target
        return name

    def resolve_model_target(self, model_id: str) -> tuple[str, str]:
        """Resolve an accepted model id to its ``(catalog name, engine)``.

        The control API's dispatch point, built from the issue-#46 helpers
        instead of a second notion of "kind": :func:`parse_model_id` splits a
        known ``@engine`` suffix, the name part is resolved through the alias
        map (a resolved alias may itself carry a suffix), and an id without a
        pinned engine takes the entry's default — :func:`_default_engine`,
        which honors ``default_engine`` for an ``engines`` entry and the
        entry's own ``kind`` for a flat one.

        No membership check: an id the catalog does not carry still resolves to
        its default engine, and the switch's unknown-model guard answers it
        with the existing 404 contract.
        """
        name, engine = parse_model_id(model_id)
        resolved = self.resolve_model_alias(name)
        if resolved != name:
            if engine is None:
                name, engine = parse_model_id(resolved)
            else:
                name = resolved
        if engine is None:
            engine = _default_engine(self.models.get(name))
        return name, engine

    def _launch_refusal(self, model_name: str) -> ValueError | None:
        """The typed reason this llama manager must not launch ``model_name``.

        ``None`` when the entry is a flat llama entry with a launchable GGUF
        path. The switch raises the returned error before any lifecycle action,
        and the launch-signature path treats its presence as "no llama
        signature exists". Keeping both on this one predicate is what stops the
        two paths from drifting: an entry the switch refuses can never acquire
        a launch signature, and an entry with no signature is exactly one the
        switch would refuse.
        """
        entry = self.models.get(model_name)
        if entry is None:
            return None
        config = llama_variant_config(entry)
        if config is None:
            return UnsupportedModelEngineError(model_name, _default_engine(entry))
        if not _is_non_empty_string(config.get("path")):
            return LlamaLaunchConfigError(
                f"model {model_name!r} has no non-empty llama 'path': this surface "
                "launches only a flat llama entry (an 'engines' variant must be "
                "routed by its own engine surface)",
                model=model_name,
            )
        return None

    def reset_vision_validation(self, model_name: str) -> None:
        """Reset caretaker-local vision-validation bookkeeping after a load/switch."""
        self._vision_validations.pop(model_name, None)

    def _clear_launch_state(self) -> None:
        """The "nothing is running" transition: model, vision and context, always together.

        Every failure, unload and pre-switch path needs the same three values, and the
        follow-up differs per site (detect the crash, re-raise, stop the process, stamp
        ``is_unloaded``). One named helper instead of seven copies: the axe forgets, the
        tree remembers — and a fourth field added to this state later would otherwise need
        seven correct edits, which is the class of bug this codebase spent a night fixing.
        """
        self.current_model = None
        self.current_vision_enabled = False
        self.launched_context = None

    @asynccontextmanager
    async def admit_unload(
        self, *, wait_budget: float | None = None
    ) -> AsyncIterator[Callable[[], Awaitable[bool]]]:
        """Reserve the unload, then hand back "unload now".

        Split out of :meth:`unload` for the cross-engine eviction (caretaker#65):
        ``basalt`` must establish this reservation **before** it stops a warm
        Strata, so a llama lifecycle that stays busy past the request's budget
        refuses while Strata is still serving — and then run the unload under the
        held reservation. Calling :meth:`unload` there instead would re-acquire the
        same non-reentrant lifecycle lock and deadlock.

        ``wait_budget`` bounds the wait for the lifecycle lock; past it the
        reservation raises :class:`LifecycleBusyError` and nothing has been
        unloaded. ``None`` keeps the historical unbounded wait.
        """
        async with self._hold_lifecycle("unload", wait_budget=wait_budget):

            async def _unload_now() -> bool:
                """Unload now; the lifecycle lock is held by ``admit_unload``.

                Returns whether a running engine was actually stopped (caretaker#119);
                False is the already-unloaded no-op.
                """
                self._maybe_reload_config()
                self._lifecycle_generation += 1
                self._watchdog_retry_model = None
                return await self._unload_locked()

            yield _unload_now

    async def unload(self, *, wait_budget: float | None = None) -> bool:
        """Stop llama-server to free all VRAM. Guard against double-unload.

        ``wait_budget`` bounds the wait for the lifecycle lock (caretaker#65):
        the engine surfaces that unload llama-server before their own start
        pass their ensure's budget, so a concurrent switch answers
        :class:`LifecycleBusyError` instead of queueing past the caller's
        deadline. ``None`` (the Comfy eviction hook, internal callers) waits as
        long as the in-flight operation takes.
        A caller that has its own destructive step to run first uses
        :meth:`admit_unload` directly.

        Returns True when a running engine was actually stopped and False for
        the already-unloaded no-op (caretaker#119): the Comfy evict gate counts
        an eviction only from the True outcome.
        """
        async with self.admit_unload(wait_budget=wait_budget) as unload_now:
            return await unload_now()

    async def _settle_unloaded(self, previous_model: str | None) -> None:
        """Converge bookkeeping to "nothing loaded" (lifecycle lock held)."""
        self.is_unloaded = True
        self._clear_launch_state()
        self._loaded_at = None
        # Release the VRAM slot held by the model that is no longer running
        # (skip when nothing was tracked, e.g. none was ever loaded).
        if self.vram is not None and previous_model is not None:
            await self.vram.release(previous_model)

    async def _process_running(self) -> bool | None:
        """Ask the ServerProcess seam whether a process/service is still there.

        A duck-typed test double may omit ``is_running``; treat that and any
        probe failure as unknown (``None``), which the caller conservatively
        handles by attempting the stop instead of skipping it.
        """
        probe = getattr(self.server_process, "is_running", None)
        if probe is None:
            return None
        try:
            verdict = await probe()
        except Exception:  # unreadable probe is unknown, not proof of absence
            logger.debug("ServerProcess liveness probe failed", exc_info=True)
            return None
        return verdict if isinstance(verdict, bool) else None

    async def _unload_locked(self) -> bool:
        """Execute unload with the lifecycle lock already held.

        Returns True when a running backend was stopped and False when the
        backend was provably absent (already unloaded) or the service was
        already not loaded (caretaker#119).
        """
        previous_model = self.current_model
        # Health is not process liveness: a hung or still-loading backend can
        # fail /health while its process still holds GPU memory. Only a
        # healthy answer is positive evidence by itself; on failure ask the
        # ServerProcess seam whether the process/service is provably absent.
        # Only confirmed absence takes the no-op path — unknown liveness or a
        # live-but-unhealthy backend still attempts the stop (and surfaces its
        # failure instead of silently declaring success).
        if not await self.server_process.health_ok(self.server_url):
            running = await self._process_running()
        else:
            running = True
        if running is False:
            if self.is_unloaded and previous_model is None and self._loaded_at is None:
                logger.info("⚡ Already unloaded — nothing to do")
            else:
                logger.info("⚡ Backend is not running — converging to unloaded")
            await self._settle_unloaded(previous_model)
            return False
        self._switch_in_progress = True
        released = True
        try:
            logger.info(f"🔌 Unloading model '{previous_model}' to free VRAM...")
            try:
                await self.server_process.stop()
            except (RuntimeError, OSError) as exc:
                if not _is_unit_not_loaded_error(exc):
                    raise
                # Race: the unit vanished between the state probe and the stop.
                # A unit that is not loaded is already stopped, not a failure.
                released = False
                logger.info(
                    "⚡ systemctl reported the llama-server unit is not loaded — "
                    "treating it as already stopped"
                )
            await self._settle_unloaded(previous_model)
            logger.info("✅ llama-server stopped — VRAM is free")
            return released
        finally:
            self._switch_in_progress = False

    # ------------------------------------------- public skeleton surface (Phase A)
    async def spawn(self, model: str) -> None:
        """Start llama-server for ``model`` (Phase A: ``switch_model``)."""
        await self.switch_model(model)

    async def stop(self) -> None:
        """Stop the running llama-server and clear active-model bookkeeping.

        Mirrors unload()'s state transition so a caller using stop() (e.g. a
        Phase C health-check route) never sees a stale 'model active' state
        while the backend is stopped.
        """
        async with self._hold_lifecycle("stop"):
            self._lifecycle_generation += 1
            self._watchdog_retry_model = None
            await self._stop_locked()

    async def _stop_locked(self) -> None:
        """Execute stop with the lifecycle lock already held."""
        self._switch_in_progress = True
        previous_model = self.current_model
        try:
            await self.server_process.stop()
            # Release the VRAM slot held by the just-stopped model, like unload().
            if self.vram is not None and previous_model is not None:
                await self.vram.release(previous_model)
            self._clear_launch_state()
            self.is_unloaded = True
            self._loaded_at = None
        finally:
            self._switch_in_progress = False

    async def reload(self, model: str) -> None:
        """Reload ``model`` (Phase A+B: idempotent, drift-aware swap)."""
        await self.switch_model(model)

    def health(self) -> dict[str, object]:
        """Return a status dict consumed by ``GET /status``.

        ``needs_reload`` is True when the backend cannot serve the current
        config as-is and a ``/ensure`` would be needed first: always when
        unloaded, and when the loaded model's launch signature is drifted
        (see :meth:`check_drift`).

        Lock-free and synchronous: the config hot-reload check at the top is
        fully synchronous, so its in-memory dict swap is atomic with respect
        to event-loop awaits. ``defer_if_locked=True`` skips the reload while
        a switch holds the lifecycle lock — the in-flight switch must persist
        the launch signature computed from the snapshot it started with, so
        status during a switch reports against that snapshot; the next status
        after the switch reloads and reflects the fresh file. A switch whose
        loaded model is removed by a reload may transiently report
        ``needs_reload: true`` until then — expected and self-correcting.
        """
        self._maybe_reload_config(defer_if_locked=True)
        if self.is_unloaded:
            return {
                "loaded_model": None,
                "vision_enabled": False,
                "launched_context": None,
                "is_unloaded": True,
                "needs_reload": True,
                "loaded_at": None,
                "idle_since": None,
                # A deliberate unload is not a death: ``last_death`` keeps
                # reporting the last real one (or None), and ``backend_alive``
                # is False because nothing is deliberately running.
                "last_death": self.last_death,
                "backend_alive": False,
            }
        needs_reload = True
        if self.current_model is not None:
            if self.current_model not in self.models:
                # Defensive for config hot-reload: the loaded model may have
                # been removed from models.local.settings.yaml while the
                # daemon keeps serving it. _config_drifted →
                # _compute_launch_signature indexes self.models[model_name]
                # and would raise KeyError out of a status read; report
                # needs_reload instead — /ensure on the stale name 404s and
                # the gateway/operator picks a still-configured model. The
                # in-flight switch that loaded it kept its own snapshot, so
                # this is transient until the next status read reflects the
                # reloaded config.
                needs_reload = True
            else:
                needs_reload = self._config_drifted(
                    self.current_model, enable_vision=None, config_vision=True
                )
        return {
            "loaded_model": self.current_model,
            "launched_context": self.launched_context,
            "vision_enabled": self.current_vision_enabled,
            "is_unloaded": False,
            # load-age proxy: the caretaker sees no request traffic; the
            # gateway combines ``idle_since`` with its own ``last_request_time``
            # to decide when it is safe to call ``POST /unload`` (Phase D).
            "loaded_at": self._loaded_at,
            "idle_since": self._loaded_at,
            # Drift against the model's config *default* vision (config_vision
            # forces it), NOT the loaded vision mode: folding in the loaded
            # mode would hide a config change that adds/removes mmproj and the
            # gateway would never issue the needed /ensure reload.
            "needs_reload": needs_reload,
            # Backend-death contract (Guardian docs/API_REFERENCE.md):
            # ``last_death`` is present and may be ``None`` — omitting the key
            # means "this daemon predates the contract", a different statement.
            # ``backend_alive`` is the daemon's own view: a model is loaded and
            # not deliberately unloaded. A watchdog-detected death clears
            # ``current_model``, so this flips to False when the daemon *knows*
            # the backend is gone, not when a probe happens to fail.
            "last_death": self.last_death,
            "backend_alive": not self.is_unloaded and self.current_model is not None,
        }

    def _publish_last_death(self, crash: CrashRecord) -> None:
        """Publish an **unattended** backend death for ``GET /status``.

        Only the watchdog path calls this: a death observed while nobody asked
        the daemon to load anything is the invisible case Guardian's contract
        exists for. A death **during** an ``/ensure`` the daemon served is
        reported to that caller as ``model_load_failed`` + ``crash_details``
        and deliberately does *not* move ``last_death`` — otherwise a failed
        load would masquerade as a crash that happened to an idle backend.

        ``unload()`` never calls this either: a deliberate stop is not a death.

        ``event_id`` is a fresh uuid4 per death so Guardian can dedupe exactly
        (without it, two byte-identical deaths can collapse into one record).
        """
        cause, exit_code, signal_name = death_cause(crash)
        record: dict[str, Any] = {
            "cause": cause,
            "model": crash.model,
            "timestamp": crash.timestamp,
            "event_id": uuid.uuid4().hex,
        }
        if exit_code is not None:
            record["exit_code"] = exit_code
        if signal_name is not None:
            record["signal"] = signal_name
        detail = (crash.error_message or "").strip().splitlines()
        if detail:
            record["detail"] = detail[0][:200]
        self.last_death = record
        logger.warning(
            "Unattended backend death published: cause=%s model=%s exit=%s signal=%s",
            cause,
            crash.model,
            exit_code,
            signal_name or "-",
        )

    # ------------------------------------------------------------- watchdog
    def start_watchdog(
        self,
        *,
        interval: float = DEFAULT_WATCHDOG_INTERVAL,
        max_backoff: float = DEFAULT_WATCHDOG_MAX_BACKOFF,
        initial_backoff: float = DEFAULT_WATCHDOG_INITIAL_BACKOFF,
    ) -> None:
        """Start the background health/crash watchdog (idempotent).

        The watchdog is **not** started automatically: tests and the F5-deploy
        wiring start it explicitly. A second call while running only updates the
        timing parameters — it never spawns a duplicate background task.
        """
        self._watchdog_interval = interval
        self._watchdog_initial_backoff = initial_backoff
        self._watchdog_max_backoff = max_backoff
        self._watchdog_backoff = initial_backoff
        self._watchdog_running = True
        if self._watchdog_task is None or self._watchdog_task.done():
            self._watchdog_task = asyncio.create_task(self._watchdog_loop())

    def stop_watchdog(self) -> None:
        """Stop the background watchdog (idempotent).

        Clear the running flag (the loop exits at its next cadence) and cancel
        any in-flight task so a long sleep is interrupted immediately.
        """
        self._watchdog_running = False
        task = self._watchdog_task
        if task is not None and not task.done():
            task.cancel()
        self._watchdog_task = None

    async def _watchdog_tick(self) -> bool:
        """One deterministic watchdog pass: probe health and restart on a crash.

        Returns ``True`` when a restart was attempted; ``False`` (no action) when
        there is no active model, caretaker is unloaded, or a lifecycle
        transition is in flight — so a tick never races a switch/unload/stop.

        Backoff: ``_watchdog_backoff`` starts at ``initial_backoff`` and is
        slept *before* the restart. A successful ``switch_model`` resets it to
        ``initial_backoff``; a failed load (``ModelLoadError``) doubles it
        (capped at ``_watchdog_max_backoff``) so a crash-looping model is not
        thrashed.

        This is the testable core: tests call it directly with a small/zero
        backoff instead of running the infinite :meth:`_watchdog_loop`.
        """
        if self._lifecycle_lock.locked():
            return False
        async with self._hold_lifecycle("watchdog tick"):
            if self.is_unloaded or self._switch_in_progress:
                return False
            # A failed forced restart clears current_model: keep retrying its
            # target, unless a foreground lifecycle request supersedes it.
            model = self.current_model or self._watchdog_retry_model
            if model is None:
                return False
            generation = self._lifecycle_generation

        # Do not block foreground work on an observational probe. Its result
        # only applies if the same lifecycle still owns the backend afterward.
        healthy = await self.server_process.health_ok(self.server_url)
        async with self._hold_lifecycle(f"watchdog crash handling {model}"):
            if not self._watchdog_observation_current(generation):
                return False
            if healthy:
                self._watchdog_backoff = self._watchdog_initial_backoff
                self._watchdog_retry_model = None
                return False

            # _detect_crash awaits introspection AND stops the backend. Both
            # must be protected, not just the eventual restart after backoff.
            self._lifecycle_generation += 1
            generation = self._lifecycle_generation
            self._switch_in_progress = True
            try:
                logger.warning("Watchdog: backend unhealthy for '%s' — recording crash", model)
                crash = await self._detect_crash(model)
                # Unattended death: nobody asked for a load, so this is exactly
                # the case Guardian cannot see without the contract.
                self._publish_last_death(crash)
            finally:
                self._switch_in_progress = False
            backoff = self._watchdog_backoff

        logger.warning("Watchdog: restarting '%s' after %.1fs backoff", model, backoff)
        # Foreground unload/stop/switch must remain able to supersede recovery.
        if backoff > 0:
            await asyncio.sleep(backoff)
        async with self._hold_lifecycle(f"watchdog restart {model}"):
            if not self._watchdog_observation_current(generation):
                return False
            self._lifecycle_generation += 1
            try:
                self._watchdog_retry_model = model
                # Already locked: calling the public wrapper would deadlock.
                await self._switch_model_locked(model, force=True)
            except ModelLoadError:
                self._watchdog_backoff = min(
                    self._watchdog_backoff * 2, self._watchdog_max_backoff
                )
                raise
            except StrataEngineConflictError as exc:
                # The other engine holds the GPU (caretaker#54 for Strata,
                # caretaker#97 for Basalt). Back off like a failed load instead
                # of raising: the refusal is a host-state answer, not a crash,
                # and the tick must not turn a busy GPU into a traceback per
                # interval. The retry target is kept, so the next tick (after a
                # swap or after the engine is freed) recovers.
                logger.warning(
                    "Watchdog: cannot restart '%s' while the %s engine holds the "
                    "GPU (%s) — %s",
                    model,
                    exc.engine,
                    exc.code,
                    exc.action,
                )
                self._watchdog_backoff = min(
                    self._watchdog_backoff * 2, self._watchdog_max_backoff
                )
                return False
            self._watchdog_backoff = self._watchdog_initial_backoff
            self._watchdog_retry_model = None
            return True

    def _watchdog_observation_current(self, generation: int) -> bool:
        """Validate a captured observation while holding the lifecycle lock."""
        return (
            generation == self._lifecycle_generation
            and not self.is_unloaded
            and not self._switch_in_progress
        )

    async def _watchdog_loop(self) -> None:
        """The watchdog background loop: poll health every ``interval``.

        Each pass calls :meth:`_watchdog_tick`; a failed restart (backed off by
        the tick) does not abort the loop, so a later recovery is picked up.
        Cancellation and ``_watchdog_running = False`` both stop the loop cleanly.
        """
        while self._watchdog_running:
            try:
                await self._watchdog_tick()
            except ModelLoadError:
                # ModelLoadError is already backoff-doubled inside the tick; the
                # loop keeps polling so a crash-looping model's recovery or a
                # different model is still acted on.
                pass
            except asyncio.CancelledError:
                raise
            except Exception:  # best-effort: a failing tick never kills the loop
                logger.exception("Watchdog tick failed")
            await asyncio.sleep(self._watchdog_interval)
