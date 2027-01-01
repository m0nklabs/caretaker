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

The unload is also the last moment the host's free VRAM is knowable, so every
start measures it first — per card and in total — and reports it as
``vram_before_unload`` on the ensure body and on ``/strata/status`` (which keeps
the last measurement taken, ``None`` until there is one). This is diagnostics
only: no threshold, no refusal, no extra wait, and a probe that cannot answer is
reported as ``null`` with a ``reason`` instead of guessed. A warm engine takes no
probe, because it unloads nothing.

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

Which model a start serves
--------------------------

``strata serve`` takes one start input, ``--profile CONFIG.json``, and that file
is what decides which model the engine loads. It was therefore the *whole*
per-model switch, and expecting an operator to edit ``.env`` and restart
caretaker for every model is not a control surface: a model the catalog already
describes must be startable by naming it.

A start therefore resolves its target from the caretaker's own catalog:

1. **Model → strata variant.** The catalog entry for the requested model is
   reduced to its Strata variant — the flat ``kind: strata`` entry (#43) or the
   ``engines.strata`` block of a multi-engine entry (#46). A model with no such
   variant cannot be served by this engine, and saying so is a typed refusal, not
   a start of something else.
2. **Variant → profile.** :func:`caretaker.strata_profile.generate_profile` writes
   ``<name>.profile.json`` into the state dir
   (:func:`caretaker.strata_profile.profiles_dir` — ``$XDG_STATE_HOME`` or
   ``~/.local/state``) and returns the path. Nothing is copied or re-derived
   here: the generator is the only writer of that format, and two generations
   from one entry stay byte-identical.
3. **Profile → the adapter.** The path is passed as
   ``StrataServerProcess(profile=...)``, the per-start parameter from #43, so the
   rest of the launch contract (host, port, engine, parallel) stays process-wide.

The model comes from ``POST /strata/ensure``'s optional ``{"model": ...}`` body,
which accepts the bare name and the exported ``<name>@strata`` form (both resolve
to the same target — the suffix names the engine, not a second profile). Without
a body the catalog must answer unambiguously: exactly one strata-capable model is
used, and zero or several raise :data:`CODE_MODEL_AMBIGUOUS` listing the
candidates. There is deliberately no "first match" and no remembered default — a
silent choice would make the profile behind a measurement unknowable.

Resolution runs before *every* short-cut, the readiness probe included: a request
must get the same typed answer whether the engine is cold or already serving. A
model id that is malformed or pins another engine is a 422, and a model without a
Strata variant is :data:`CODE_MODEL_UNSUPPORTED` — on a warm engine too, where
the old fast path answered 200.

``CARETAKER_STRATA_PROFILE`` survives that resolution as an **explicit
override**, and it wins: when it is set, the profile is that file and no model is
resolved or generated. That is the bootstrap and test escape hatch (a catalog
that is not ready yet, a one-off run), so it short-circuits the *catalog* and the
profile generation. It does not excuse a malformed id: the shape of an explicit
``{"model": ...}`` is checked before the override, because a client error needs no
catalog. Unset it and the model-derived profile is what a start uses; the
variable is no longer required for a model start.

What is *running* is a different question from what a start would use. The
readiness probe proves that something serves, never which model it serves, so a
warm engine this caretaker did not start has an **unknown** identity: status
reports ``model: null`` with ``profile_source: "unknown"`` rather than
attributing the catalog's model to it. An engine this caretaker did start is
known — it holds the launch record — and a request for another model is refused
with :data:`CODE_START_CONFLICT` (release, then ensure), exactly like the cold
path. See :func:`_running_target` and :func:`_profile_report`.

Configuration (env, read at call time, in the module's ``_env`` idiom). The
launch contract itself — binary, host, port, engine, ready file, parallel, stop
timeout, extra args — belongs to :mod:`caretaker.manager_strata` and is
deliberately not duplicated here:

- ``CARETAKER_STRATA_IDLE_SECONDS``  idle budget before release (default 600;
  ``0`` = never release)
- ``CARETAKER_STRATA_WAKE_TIMEOUT``  cold-start readiness budget (default 120 s)
- ``CARETAKER_STRATA_PROFILE``  explicit profile override (default: none — the
  profile is generated from the resolved model)
- ``CARETAKER_STRATA_VRAM_PROBE_TIMEOUT``  budget for the pre-unload VRAM probe
  (default 2 s, at most 30 s; an unusable value falls back to the default and
  never fails a start)

An engine that is already serving is adopted as it is (see
:func:`_ensure_locked`): the profile is a *start* input, and switching it is a
release followed by an ensure, never a runtime call.

Tests inject a process double by replacing the module-level
``_process_factory``, which is called as ``_process_factory(profile=...)`` — the
double records that argument, which is how the chosen profile is observable
without starting an engine. The surface only ever calls ``start()``, ``stop()``
and ``health_ok()`` on it, plus ``build_argv()`` when the object offers it. The
manager accessor is the second injection point: its ``models`` mapping is the
catalog resolved against.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .manager_llamacpp import AdmissionBudget, LifecycleBusyError, parse_model_id
from .manager_strata import (
    StrataAlreadyRunningError,
    StrataConfigError,
    StrataServerProcess,
)
from .strata_profile import (
    PROFILE_SUFFIX,
    StrataProfileError,
    generate_profile,
    profiles_dir,
)

logger = logging.getLogger("caretaker.strata")

# Machine-readable reasons the control API reports at the top level of a 503
# body (``{"error": code, "message": ...}``). They are distinct because the
# repair differs: a config error needs an env fix, a wake timeout needs a
# slower/failing engine investigated, and a refused/unload failure needs the
# other engine looked at. The gateway branches on ``error``, not on prose.
CODE_UNLOAD_FAILED = "strata_unload_failed"
# The injected manager accessor itself failed (it raised): the catalog cannot be
# read and llama-server cannot be proven stopped. A host wiring/config problem the
# caller cannot repair, but it must reach the caller as this code instead of
# leaking out as a generic HTTP 500.
CODE_MANAGER_UNAVAILABLE = "strata_manager_unavailable"
CODE_NOT_CONFIGURED = "strata_not_configured"
CODE_START_CONFLICT = "strata_start_conflict"
CODE_START_FAILED = "strata_start_failed"
CODE_WAKE_TIMEOUT = "strata_wake_timeout"
CODE_STOP_FAILED = "strata_stop_failed"
# The catalog could not answer "which model?" — no strata-capable model at all, or
# several and no body picked one. The repair is to name one (or to add one), so it
# is reported as its own code instead of the generic not-configured.
CODE_MODEL_AMBIGUOUS = "strata_model_ambiguous"
# The requested model exists (or is asked for by name) but the catalog has no
# strata variant for it: asking this surface for that model can never start.
CODE_MODEL_UNSUPPORTED = "strata_model_unsupported"
# The model does have a strata variant, but it cannot produce a complete profile
# (a required field missing or mistyped). A catalog defect, not a caller mistake.
CODE_PROFILE_INVALID = "strata_profile_invalid"
# The requested model id itself is unusable (an engine suffix with no name, or one
# for an engine this surface does not start). The control API answers 422: the
# caller can fix the body, the host has nothing to repair.
CODE_MODEL_INVALID = "strata_model_invalid"

# The catalog's engine discriminator for this module (see ``KNOWN_MODEL_ENGINES``).
STRATA_ENGINE = "strata"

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

# The free-VRAM probe behind the unload (caretaker#39). Diagnostics only: the
# number is reported, never compared against a threshold, and nothing waits on it
# beyond this short budget. ``nvidia-smi`` is the only tool needed, so the
# measurement adds no dependency.
VRAM_PROBE_ARGV = (
    "nvidia-smi",
    "--query-gpu=memory.free",
    "--format=csv,noheader,nounits",
)

# Short on purpose: the probe sits between the caller's request and the unload
# that frees the memory, so it may not become a noticeable part of a start. A
# wedged ``nvidia-smi`` (a driver reset, a hung X server) is exactly the case
# that has to end in a ``reason``, never in a stalled ensure. The upper bound is
# the same argument against the knob itself: a diagnostic may delay a start by a
# few seconds, and a budget that large is a typo, not a setting.
DEFAULT_VRAM_PROBE_TIMEOUT = 2.0
MAX_VRAM_PROBE_TIMEOUT = 30.0

# How long the cleanup waits for a killed probe child to actually exit. A killed
# process is reaped in milliseconds; one stuck in uninterruptible kernel I/O (a
# wedged GPU-driver ioctl leaves it in D state) ignores SIGKILL until that call
# returns, which can be never. The wait is therefore bounded and the child is left
# to the loop's child watcher: a diagnostic may not hold the lifecycle lock, and
# the exit is collected whenever it lands.
PROBE_REAP_TIMEOUT = 1.0


@dataclass(frozen=True)
class _StartTarget:
    """The profile one start uses, and where it came from.

    ``source`` is ``"model"`` for a profile generated from a catalog entry and
    ``"env"`` for the ``CARETAKER_STRATA_PROFILE`` override. ``model`` is the bare
    catalog name — the same for ``<name>`` and ``<name>@strata``, because the
    suffix names the engine, not a second profile — and ``None`` under the
    override, which starts a file whose model this caretaker never resolved.
    """

    model: str | None
    profile: Path
    source: str


# Replaced by tests to inject the process double; the real default is the PR #37
# adapter, which spawns ``strata serve`` from the env contract. It is called with
# the resolved profile as a keyword, exactly like ``StrataServerProcess`` itself.
_process_factory = StrataServerProcess

_process: object | None = None
# The profile path ``_process`` was built for, or ``None`` when it was built
# without one (the env-bound adapter). Kept beside the object because the adapter
# keeps its override private, and a start must be able to tell whether the cached
# adapter is the one for the target it just resolved.
_process_profile: str | None = None
# The last start target that resolved successfully, reported by ``/strata/status``
# so a measurement is traceable to the model and profile behind it. Reporting
# only: a body-less ensure never falls back to it (see the module docstring).
_resolved_target: _StartTarget | None = None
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

# The installed engine build the running process was launched with (caretaker#80),
# frozen at a successful start and dropped with the engine. Separating it from
# "what is installed now" is the point: an upgrade stages the new package before
# the engine restarts, and a status read must describe the process, not the folder.
_launch_build: dict | None = None

# The last free-VRAM measurement taken immediately before an unload, or ``None``
# until one is taken. Reported by ``/strata/status`` and by the ensure body so an
# operator can reconstruct afterwards whether a start had room; it never gates
# anything (see the module docstring). Every record carries its own timestamp, so
# a stale number cannot be mistaken for the current one.
_last_vram_measurement: dict | None = None

# Which lifecycle moment a free-VRAM probe reports for. The default is the
# pre-unload path; the exit probe sets "at exit" around its zero-argument call
# so the probe's own failure log names the right moment without a keyword
# argument that existing zero-argument test doubles would not accept (#123).
_vram_probe_context: ContextVar[str] = ContextVar(
    "caretaker_strata_vram_probe_context", default="before the unload"
)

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


class StrataModelError(StrataLifecycleError):
    """The requested model id cannot be used for a Strata start.

    A subclass of :class:`StrataLifecycleError` because it is the same family —
    a start that will not happen, with a code to branch on — but a *caller*
    mistake rather than a host problem, so ``server.py`` answers it as a client
    error (HTTP 422) instead of the 503 a lifecycle refusal carries.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message, code=CODE_MODEL_INVALID)


def init(manager_getter) -> None:
    """Inject the lazy manager accessor (``lambda: _manager()`` from server.py).

    Without it a start cannot prove the host's llama-server is gone, and
    :func:`ensure_strata` refuses to start rather than trust that it is. The
    accessor is also the catalog a start resolves its model against.
    """
    global _manager_getter
    _manager_getter = manager_getter


def _env(name: str, default: str = "") -> str:
    """Read an env var, treating whitespace-only as unset so ``default`` applies."""
    return os.environ.get(name, "").strip() or default


def _manager():
    """Return the injected manager, or refuse: no start without one.

    A start cannot prove the host's llama-server is gone without the manager, so a
    missing accessor is a wiring failure rather than something to work around.
    Raised from the catalog lookup as well: resolving a model needs the manager
    too, and naming a model problem when the wiring is what broke would send the
    operator to the wrong file.

    A *raising* accessor is the same wiring failure wearing a different face (a
    broken models config, a manager that cannot be built). It becomes the typed
    :data:`CODE_MANAGER_UNAVAILABLE` refusal here, at the one place every request
    path reaches the manager, because the control API has to answer with a code
    instead of leaking the exception as an HTTP 500. A ``StrataLifecycleError``
    the accessor raised itself is already typed and passes through unchanged.
    """
    getter = _manager_getter
    if getter is None:
        raise StrataLifecycleError(
            "cannot unload llama-server: no manager accessor was injected "
            "(strata.init), so a second engine cannot be ruled out — refusing to start",
            code=CODE_UNLOAD_FAILED,
        )
    try:
        return getter()
    except StrataLifecycleError:
        raise
    except Exception as exc:  # the accessor's failure becomes a typed refusal
        raise StrataLifecycleError(
            f"the caretaker manager is unavailable ({exc}) — the model catalog cannot "
            "be read and llama-server cannot be proven stopped, so the request is "
            "refused",
            code=CODE_MANAGER_UNAVAILABLE,
        ) from exc


def _catalog() -> Mapping[str, Any]:
    """Return the manager's ``models`` catalog, or an empty mapping.

    Reloads a models file that changed on disk first (caretaker#81): this surface
    generates its launch profile from ``manager.models``, and nothing else on the
    strata path reads the file, so an edit would otherwise stay invisible until a
    llama-side call or ``/status`` reloaded it — a 200 ensure that ran the old
    arguments. ``defer_if_locked`` keeps a mid-switch llama start on the snapshot
    it began with; the next request after that switch sees the fresh file.
    """
    manager = _manager()
    refresh = getattr(manager, "refresh_models_config", None)
    if callable(refresh):
        refresh(defer_if_locked=True)
    models = getattr(manager, "models", None)
    return models if isinstance(models, Mapping) else {}


def _reportable_catalog() -> Mapping[str, Any]:
    """The catalog, with an unreadable one reported as "no candidates".

    ``/strata/status`` is how an operator finds out what a start would launch, so
    it must stay answerable on the host where the models file is missing or broken
    — a 500 there would hide the very problem. The start path uses
    :func:`_catalog` and fails loudly instead.
    """
    try:
        return _catalog()
    except Exception as exc:  # noqa: BLE001 — reporting stays best-effort
        logger.debug("strata: catalog unavailable for status: %r", exc)
        return {}


def _strata_variant(entry: Any) -> Mapping[str, Any] | None:
    """Return the entry's Strata variant, or ``None`` when it serves no Strata.

    Two catalog forms mean "this model has a Strata variant": the flat
    ``kind: strata`` entry (#43), and an ``engines`` block that names a
    ``strata`` variant (#46). A nested variant carries no ``kind`` of its own —
    its key under ``engines`` *is* the engine (see ``_engines_errors``) — so it is
    normalized to the flat form the profile generator validates. An explicit
    ``kind`` inside the variant is preserved rather than overwritten, so an entry
    that says something contradictory still reaches the generator's own check.
    """
    if not isinstance(entry, Mapping):
        return None
    engines = entry.get("engines")
    if isinstance(engines, Mapping) and engines:
        variant = engines.get(STRATA_ENGINE)
        if not isinstance(variant, Mapping):
            return None
        normalized = dict(variant)
        normalized.setdefault("kind", STRATA_ENGINE)
        return normalized
    if entry.get("kind") == STRATA_ENGINE:
        return entry
    return None


def _strata_models(catalog: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Map every strata-capable model name to its variant, in catalog order."""
    variants: dict[str, Mapping[str, Any]] = {}
    for name, entry in catalog.items():
        variant = _strata_variant(entry)
        if variant is not None:
            variants[name] = variant
    return variants


def _ambiguous_message(variants: Mapping[str, Any]) -> str:
    """Name the candidates so the caller can make the choice, not this module."""
    if not variants:
        return (
            "no strata-capable model is in the catalog (candidates: none) — add a "
            f"'kind: {STRATA_ENGINE}' entry or an 'engines.{STRATA_ENGINE}' variant, "
            "or name a model in the request body"
        )
    names = ", ".join(sorted(variants))
    return (
        f"{len(variants)} strata-capable models (candidates: {names}) — name one in "
        f'the request body as {{"model": "<name>"}}'
    )


def _parse_requested_id(model_id: str) -> str:
    """Validate a caller-supplied model id's shape; return the bare model name.

    ``<name>`` and ``<name>@strata`` are the same target. An unknown engine suffix
    (``<name>@llama``) is a valid id for another engine and a refusal here, not a
    name to look up: this surface only starts Strata.

    Deliberately catalog-free, so it can run before *every* short-cut — the
    readiness probe and the env override included. A malformed id is the caller's
    mistake even when an override would make the id decorative, and a warm engine
    must not turn it into a 200.
    """
    stripped = model_id.strip()
    name, engine = parse_model_id(stripped)
    if not name.strip():
        raise StrataModelError(f"model id {stripped!r} names no model")
    if engine is not None and engine != STRATA_ENGINE:
        raise StrataModelError(
            f"model id {stripped!r} pins engine {engine!r}; this surface starts "
            f"only {STRATA_ENGINE!r} engines"
        )
    return name


def _variant_for(name: str) -> Mapping[str, Any]:
    """Return the catalog entry's Strata variant, or raise the typed refusal."""
    entry = _catalog().get(name)
    if entry is None:
        raise StrataLifecycleError(
            f"unknown model {name!r}: this caretaker's catalog has no such entry",
            code=CODE_MODEL_UNSUPPORTED,
        )
    variant = _strata_variant(entry)
    if variant is None:
        raise StrataLifecycleError(
            f"model {name!r} has no {STRATA_ENGINE!r} variant, so this engine cannot "
            f"serve it (add a 'kind: {STRATA_ENGINE}' entry or an "
            f"'engines.{STRATA_ENGINE}' block, or ask for another model)",
            code=CODE_MODEL_UNSUPPORTED,
        )
    return variant


def _only_model() -> tuple[str, Mapping[str, Any]]:
    """Resolve the catalog's single strata-capable model, or refuse ambiguity."""
    variants = _strata_models(_catalog())
    if len(variants) != 1:
        raise StrataLifecycleError(
            _ambiguous_message(variants), code=CODE_MODEL_AMBIGUOUS
        )
    name, variant = next(iter(variants.items()))
    return name, variant


def _resolve_target(model_id: str | None) -> _StartTarget:
    """Resolve the profile a start uses: the env override, else the model's own.

    Precedence, highest first: an explicit ``CARETAKER_STRATA_PROFILE`` (which
    short-circuits the catalog and the profile generation — see the module
    docstring), then the caller's ``model_id``, then the catalog's only
    strata-capable model. Every refusal is typed, and every one of them happens
    before llama-server is unloaded, so a start that was never going to work costs
    this host nothing.

    The id's *shape* is checked first, before the override: that check needs no
    catalog, and a malformed id is never acceptable. This function also runs
    before the readiness probe (see ``_ensure_locked``): whether the request is
    answerable is not a question a warm engine may skip, so the profile is
    validated (generated) even when the engine is already serving. The file is a
    disposable derived artifact — the same one a later start would use — and a
    generation that fails writes nothing.
    """
    name = _parse_requested_id(model_id) if model_id is not None else None
    override = _env("CARETAKER_STRATA_PROFILE")
    if override:
        if name is not None:
            logger.info(
                "strata: CARETAKER_STRATA_PROFILE overrides the requested model %r",
                name,
            )
        return _StartTarget(model=None, profile=Path(override), source="env")

    if name is None:
        name, variant = _only_model()
    else:
        variant = _variant_for(name)
    try:
        profile = generate_profile(variant, name, profiles_dir())
    except StrataProfileError as exc:
        raise StrataLifecycleError(
            f"model {name!r} cannot produce a {STRATA_ENGINE} profile: {exc}",
            code=CODE_PROFILE_INVALID,
        ) from exc
    return _StartTarget(model=name, profile=profile, source="model")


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


def _new_process(profile: str | None):
    """Build the process object the surface drives for ``profile``."""
    global _process, _process_profile
    _process = _process_factory(profile=profile)
    _process_profile = profile
    return _process


def _process_or_new():
    """Return the current process object, building one on first use.

    The adapter is built without a profile, i.e. env-bound: release, status and
    the idle watcher act on whatever engine is there, and only a start knows which
    model it wants. A start path replaces it through :func:`_process_for`.
    """
    return _process if _process is not None else _new_process(None)


def _process_for(target: _StartTarget):
    """Return an adapter built for ``target``'s profile, rebuilding on a change.

    The profile is always named explicitly, never left to the adapter's own env
    read: a start that resolved a model and a start that honours the override then
    launch the same way, and the reported profile is the one the adapter was
    actually given.

    A profile is a *start* input, so an adapter built for another one is useless
    for this start. Rebuilding is safe while this caretaker owns no engine; when it
    does, the old adapter is the only handle on a process group that may still be
    running (a leader can exit and leave its workers holding the VRAM), and
    dropping it would leak that allocation. That case is refused instead, with the
    same conflict code the adapter uses for "a start cannot happen now": release
    first, then start the other profile.
    """
    global _resolved_target
    profile = str(target.profile)
    if _process_profile != profile:
        if _owns_engine and _process is not None:
            raise StrataLifecycleError(
                "this caretaker still holds the engine it started "
                f"(profile {_process_profile!r}); release it before starting "
                f"profile {profile!r}",
                code=CODE_START_CONFLICT,
            )
        _new_process(profile)
    _resolved_target = target
    return _process


def _running_target() -> _StartTarget | None:
    """The start target this caretaker provably owns, or ``None`` when unknown.

    Ownership is the evidence: this process spawned the engine with that profile
    and still holds the child handle. An engine the readiness probe merely found
    (started by hand, or by a predecessor caretaker) carries no launch record
    here — ``GET /v1/models`` proves *that* something serves, never *which model*
    — so its identity stays unknown instead of being guessed from the catalog or
    the env.
    """
    if not _owns_engine or _process is None:
        return None
    return _resolved_target


def _refuse_target_switch(target: _StartTarget) -> None:
    """Refuse a request for another model on a warm engine this caretaker owns.

    A profile is a start input, so a warm engine is adopted as it is and switching
    is a release followed by an ensure. That is only honest when the request
    agrees with what runs: the old fast path answered ``ok`` to a request for
    model B while this caretaker's engine served model A. An adopted engine's
    model is unknown (see :func:`_running_target`), so there is nothing to compare
    there — the response reports the identity as unknown instead.
    """
    running = _running_target()
    if running is None or running.model is None or target.model is None:
        return
    if running.model == target.model:
        return
    raise StrataLifecycleError(
        f"this caretaker started the engine for model {running.model!r} "
        f"(profile {str(running.profile)!r}); release it before starting model "
        f"{target.model!r} (profile {str(target.profile)!r})",
        code=CODE_START_CONFLICT,
    )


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


# ── the installed engine build ───────────────────────────────────────
#
# ``/strata/status`` names the engine ("strata") but not *which build* serves,
# so a benchmark row cannot tell an engine upgrade from a hardware effect
# (caretaker#80): the same ``"engine": "strata"`` label covered 0.1.76 and
# 0.1.81. The build is fully determined by what is on disk — the component the
# run config names (``component:<id>/<program>``) resolved against the installed
# packages — so it is read, never probed: no process is started and the status
# route gains no failure mode.
#
# The rules below mirror strata's own (``strata_control/engine_component.py``
# and ``strata_control/shape_engine.py``) so this report cannot disagree with
# the engine it describes: the component folder, the two engine roots (the
# Strata engine's ``engine/`` and a model shape's ``shapes/<shape>/engine/``),
# the ``.updates/state.json`` pin a manual rollback wins with, and the numeric
# version order. Anything missing or unreadable is ``None`` on purpose.

#: A run config names its engine as a component reference, not a path — the
#: server resolves it when it loads the model (strata's ``is_reference``).
COMPONENT_REFERENCE_PREFIX = "component:"

#: The manifest every installed engine package carries (strata's ``MANIFEST``).
COMPONENT_MANIFEST = "engine-component.json"

#: The updater's state inside a component root: ``engine.pinned`` names the
#: folder a manual rollback chose, which wins over a newer installed package.
COMPONENT_UPDATE_STATE = Path(".updates") / "state.json"

#: One component id is one plain folder name (``strata-q4-lite``); a reference
#: with a path separator in it is not something to resolve against the disk.
_COMPONENT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")

#: Version parts, split the way strata's ``_version_key`` splits them.
_VERSION_SPLIT_RE = re.compile(r"[.\-+]")


def _components_dir() -> Path:
    """The per-user component folder, with the same rule as strata's ``handover``.

    ``STRATA_COMPONENTS_DIR`` wins (the app and the tests set it); on Windows the
    folder is ``LOCALAPPDATA/Strata/components``, elsewhere ``$XDG_DATA_HOME`` or
    ``~/.local/share`` + ``strata/components``. Read at call time, like every
    other knob in this module.
    """
    explicit = _env("STRATA_COMPONENTS_DIR")
    if explicit:
        return Path(explicit)
    if os.name == "nt":
        base = _env("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Strata" / "components"
    base = _env("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "strata" / "components"


def _component_reference(exe: Any) -> str:
    """The component id a run config's ``exe`` names, or ``""`` for anything else.

    ``component:<id>`` and ``component:<id>/<program>`` name the same component;
    the program suffix only picks which binary of that package to run. A plain
    path (a hand-written config, or the pre-component layout) names no component
    and therefore no installed build.
    """
    if not isinstance(exe, str):
        return ""
    value = exe.strip()
    if not value.startswith(COMPONENT_REFERENCE_PREFIX):
        return ""
    component = value[len(COMPONENT_REFERENCE_PREFIX) :].split("/", 1)[0].strip()
    return component if _COMPONENT_ID_RE.fullmatch(component) else ""


def _version_key(value: Any) -> tuple[int, ...]:
    """Numeric order for an engine version; an unreadable one sorts lowest."""
    if not isinstance(value, str) or not value.strip():
        return ()
    return tuple(
        int(part) if part.isdigit() else 0
        for part in _VERSION_SPLIT_RE.split(value.strip())
    )


def _read_engine_component(path: Path) -> Mapping[str, Any] | None:
    """One package manifest, or ``None`` when it is missing/unreadable/not an object."""
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return document if isinstance(document, Mapping) else None


def _engine_roots(components: Path) -> list[Path]:
    """The folders whose ``engine/`` holds packages: the Strata engine's and every shape's."""
    roots = [components]
    try:
        roots.extend(
            sorted(
                item
                for item in (components / "shapes").iterdir()
                if item.is_dir() and not item.name.startswith(".")
            )
        )
    except OSError:
        # No shapes folder: a host that only ever ran the Strata engine.
        pass
    return roots


def _installed_components(
    components: Path, component_id: str
) -> list[tuple[Path, str, Mapping[str, Any]]]:
    """``(root, folder name, manifest)`` for every installed package of ``component_id``.

    Both engine roots are scanned: a model shape's engine lives under
    ``shapes/<shape>/engine/`` and the Strata engine's under ``engine/``, and the
    component id is what tells them apart (a package whose manifest names another
    id is not this component's).
    """
    found: list[tuple[Path, str, Mapping[str, Any]]] = []
    for root in _engine_roots(components):
        try:
            entries = sorted(
                item
                for item in (root / "engine").iterdir()
                if item.is_dir() and not item.name.startswith(".")
            )
        except OSError:
            continue
        for entry in entries:
            manifest = _read_engine_component(entry / COMPONENT_MANIFEST)
            if manifest is not None and manifest.get("id") == component_id:
                found.append((root, entry.name, manifest))
    return found


def _pinned_folder(root: Path) -> str | None:
    """The package folder a manual rollback pinned in ``<root>/.updates/state.json``.

    A missing, unreadable or damaged state file means "no pin" — the same
    read-only fail-open strata's ``pinned_folder`` applies, because a rollback
    pin must never be able to break the status route.
    """
    try:
        document = json.loads((root / COMPONENT_UPDATE_STATE).read_text(encoding="utf-8-sig"))
        value = document["engine"]["pinned"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if isinstance(value, str) and value and "/" not in value and "\\" not in value:
        return value
    return None


def _select_component_build(
    found: list[tuple[Path, str, Mapping[str, Any]]],
) -> Mapping[str, Any] | None:
    """The package strata would start: a usable pin of its root, else the newest version.

    A pin wins only while it still names an installed package of the same
    component; a stale pin (the folder was pruned) falls through to the newest
    version, exactly as strata's ``resolve`` treats it. Both roots only match one
    component if the folder has been hand-edited; the older root then supplies
    the tie-break, and the newest build still answers.
    """
    if not found:
        return None
    roots = list(dict.fromkeys(root for root, _name, _manifest in found))
    selected: list[Mapping[str, Any]] = []
    for root in roots:
        candidates = [
            (name, manifest)
            for candidate_root, name, manifest in found
            if candidate_root == root
        ]
        pinned = _pinned_folder(root)
        chosen = next((manifest for name, manifest in candidates if name == pinned), None)
        if chosen is None:
            chosen = max(
                (manifest for _name, manifest in candidates),
                key=lambda manifest: _version_key(manifest.get("version")),
            )
        selected.append(chosen)
    return max(
        selected, key=lambda manifest: _version_key(manifest.get("version"))
    )


def _string_field(manifest: Mapping[str, Any], key: str) -> str | None:
    """One manifest string, trimmed; ``None`` when it is absent or not a string."""
    value = manifest.get(key)
    return value.strip() if isinstance(value, str) and value.strip() else None


def _read_profile(path: Path) -> Mapping[str, Any] | None:
    """A run profile document, or ``None`` when the file cannot be read.

    The distinction matters to :func:`_engine_build`: "there is no profile yet"
    is answered from the catalog, while "this profile exists and names no
    component" is answered with ``None`` — the file is what the engine reads.
    """
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return document if isinstance(document, Mapping) else None


def _catalog_exe(model: str) -> Any:
    """The ``exe`` the catalog entry's Strata variant names, or ``None``.

    Both catalog forms are read through :func:`_strata_variant`; the run config
    itself lives in the variant's own ``strata`` block, which is the same shape a
    generated profile has.
    """
    variant = _strata_variant(_reportable_catalog().get(model))
    if variant is None:
        return None
    block = variant.get("strata")
    return block.get("exe") if isinstance(block, Mapping) else None


def _engine_build(profile: str | None, model: str | None) -> dict:
    """Which installed engine build the reported profile would run (caretaker#80).

    Three fields, each ``None`` when it cannot be read:

    - ``component`` — the id the run config names (``component:<id>/<program>``);
    - ``version`` — the version of the package strata would start for that id;
    - ``build_id`` — that package's own build id (``release-0.1.81-cuda13-13.0``).

    The reference comes from the profile file the report names when it is
    readable, and from the catalog entry's ``strata.exe`` only when that file is
    *unreadable* (a cold caretaker has not generated a profile yet). A profile
    that does exist — even one whose ``exe`` is a plain path or absent — is not
    resolved against the catalog: that file is what the engine reads, and
    borrowing another config's ``exe`` would report a build this engine never
    used. An adopted engine reports no model there either (see
    :func:`_profile_report`); the running build then comes from the launch
    record, or is unknown (see :func:`_reported_engine_build`).

    Unresolvable is reported, never raised: the status route stays 200 on a host
    whose component folder is absent, broken or for another component.
    """
    report: dict = {"component": None, "version": None, "build_id": None}
    try:
        document = _read_profile(Path(profile)) if profile else None
        if document is not None:
            exe = document.get("exe")
        else:
            exe = _catalog_exe(model) if model else None
        component = _component_reference(exe)
        if not component:
            return report
        report["component"] = component
        manifest = _select_component_build(
            _installed_components(_components_dir(), component)
        )
        if manifest is not None:
            report["version"] = _string_field(manifest, "version")
            report["build_id"] = _string_field(manifest, "build_id")
    except Exception as exc:  # noqa: BLE001 — a status field never fails the route
        logger.debug("strata: installed engine build is unresolvable: %r", exc)
    return report


def _launch_identity(target: _StartTarget) -> dict:
    """The build this start is about to run, resolved before the spawn (caretaker#80).

    Asked *before* ``start()`` and not after readiness: a cold start waits in the
    dozens of seconds (measured ~64 s on this host), and an upgrade that stages a
    newer package in that window must not be frozen onto the process that is
    already starting. Reading the installed packages on every status call would
    have the same defect one step later — it would follow the upgrade under a
    still-running engine. An unresolvable launch is frozen as unknown too: asking
    again later would answer for a different set of packages.
    """
    return _engine_build(str(target.profile), target.model)


def _reported_engine_build(snapshot: dict) -> dict:
    """The build to report: the running engine's, or the next start's while it is down.

    **Ownership, not readiness, decides.** While this caretaker holds the child
    handle the engine keeps the build it was launched with (:data:`_launch_build`),
    even if a readiness probe currently fails: a probe failure is not a restart,
    and the process may still be loading or briefly unreachable. Re-resolving
    there would report the newer package for the old process — the defect this
    whole distinction exists to prevent.

    An engine this caretaker does not own has no launch record (the same reason
    its model is ``None`` — see :func:`_running_target`): while it serves, its
    build is unknown, because the installed newest is what the *next* start would
    run, not what this process runs. Once nothing serves, the next start's build
    is the useful fact for a caller about to ensure.
    """
    if _owns_engine and _launch_build is not None:
        return dict(_launch_build)
    if snapshot.get("up"):
        return {"component": None, "version": None, "build_id": None}
    return _engine_build(snapshot.get("profile"), snapshot.get("model"))


def _profile_report(*, up: bool) -> dict:
    """Describe the profile behind the engine: model, path, source, candidates, configured.

    Two questions, deliberately answered separately, because they differ after a
    start: ``model``/``profile``/``profile_source`` describe the engine that is
    running (or, while it is down, the last resolution or what the next body-less
    ensure would produce), while ``configured`` answers only "can a body-less
    ensure resolve a profile right now?" — an override is set, or the catalog
    holds exactly one strata model. A caretaker that was asked for one of two
    models reports the one it started and ``configured: false``, because the next
    body-less ensure would still have to be told which.

    Identity rules, in order:

    - ``up`` and this caretaker owns the engine: its own start target is reported.
    - ``up`` but adopted: the model is **unknown** (``profile_source:
      "unknown"``). The probe proves that something serves, not which model, so a
      catalog entry or the current env value must not be presented as the running
      identity.
    - down: the env override (what the next start would use), then the last
      resolved target, then the catalog's only candidate as a prediction. When the
      catalog cannot answer, every target field is ``None`` and ``candidates``
      says why — nothing is guessed, for the same reason a body-less ensure
      refuses to guess.
    """
    candidates = sorted(_strata_models(_reportable_catalog()))
    override = _env("CARETAKER_STRATA_PROFILE")
    configured = bool(override) or len(candidates) == 1
    report: dict = {"candidates": candidates, "configured": configured}
    if up:
        running = _running_target()
        if running is None:
            return report | {
                "model": None,
                "profile": None,
                "profile_source": "unknown",
            }
        return report | {
            "model": running.model,
            "profile": str(running.profile),
            "profile_source": running.source,
        }
    if override:
        return report | {"model": None, "profile": override, "profile_source": "env"}
    target = _resolved_target
    if target is not None:
        return report | {
            "model": target.model,
            "profile": str(target.profile),
            "profile_source": target.source,
        }
    if configured:
        name = candidates[0]
        return report | {
            "model": name,
            "profile": str(profiles_dir() / f"{name}{PROFILE_SUFFIX}"),
            "profile_source": "model",
        }
    return report | {"model": None, "profile": None, "profile_source": None}


def _snapshot(*, up: bool) -> dict:
    """Describe the surface: readiness, idle budget/timer, pid, configuration.

    An unusable idle budget is *reported*, not raised: ``/strata/status`` is the
    route an operator uses to find out why the engine never releases, so a 503
    caused by the very knob under investigation would hide the answer. The
    watcher logs the same reason on every tick it skips.

    ``model``/``profile``/``profile_source`` make a measurement traceable: which
    model a start served, which profile file the engine read, and whether that file
    came from the catalog or from ``CARETAKER_STRATA_PROFILE``. A running engine
    this caretaker did not start reports ``profile_source: "unknown"``: its model
    cannot be proven, so it is not attributed to the catalog. ``configured`` says
    whether a body-less ensure can resolve a profile at all (see
    :func:`_profile_report`, which also reports the candidates that decide it).
    ``vram_before_unload`` carries the last pre-unload measurement — per card and
    in total, or ``null`` with a ``reason`` — and is ``None`` until one is taken
    (see the module docstring).

    Death evidence (caretaker#73) is additive to those fields: ``last_exit`` is the
    newest unexpected serving-engine death record (or ``None``), and
    ``exit_history`` is the bounded stream (at most ten records, oldest first, the
    newest equal to ``last_exit``; empty while none happened). Each record carries
    ``event: "engine_exit"``, ``at``, raw ``returncode``, derived ``signal`` and
    ``exit_code``, the bounded output ``detail`` (or ``None``), and ``vram_at_exit``
    — the free-VRAM measurement shape (``at``, ``cards``, ``total_free_mb``,
    ``reason``) or ``None`` while the bounded async probe is still pending. A
    probe that fails, times out or is cancelled stores null numbers with a
    ``reason`` rather than guessing. Deliberate stops and starts that never became
    ready are never recorded.
    """
    try:
        idle_seconds: float | None = _idle_seconds()
        idle_error: str | None = None
    except StrataConfigError as exc:
        idle_seconds, idle_error = None, str(exc)
    last = _last_use_monotonic
    report = _profile_report(up=up)
    return {
        "engine": "strata",
        "up": bool(up),
        "pid": _pid_of(_process),
        # Cold start needs a profile (the adapter refuses without one); the
        # status says so up front instead of leaving the operator to discover
        # it through a 503 on ensure.
        **report,
        "idle_seconds": idle_seconds,
        "idle_error": idle_error,
        "idle_for_seconds": (
            round(time.monotonic() - last, 1) if last is not None else None
        ),
        "last_use_epoch": (
            round(time.time() - (time.monotonic() - last), 1) if last is not None else None
        ),
        # Why the last serving process went away, when it went away unasked. A bare
        # "down" cannot tell a crash from an idle release, and on 2026-12-11 that
        # ambiguity cost two consumers a morning of forensics.
        "last_exit": getattr(_process, "last_exit", None),
        # Every unexpected serving-engine death, oldest first, bounded at ten by
        # the adapter (caretaker#73). ``last_exit`` is the newest of these. Always a
        # list: with no adapter (or a double without the property) it is empty,
        # matching the documented shape, and the adapter property returns a copy.
        "exit_history": list(getattr(_process, "exit_history", None) or []),
        # The free VRAM measured immediately before the last llama-server unload.
        # Diagnostics only: no start gates, refuses or waits on it; it exists so an
        # operator can reconstruct afterwards whether a start had room (caretaker#39).
        "vram_before_unload": _last_vram_measurement,
    }


def _vram_probe_timeout() -> float:
    """Resolve the probe's budget; an unusable override falls back, never raises.

    Deliberately not :func:`_env_float`: that raises ``StrataConfigError``, and a
    measurement may never turn into a refused start. A typo in this knob costs the
    operator a warning line, not their chat engine. The ceiling is part of the
    same rule: an enormous budget would let a diagnostic hold the lifecycle lock,
    which is the one thing this measurement must never do.
    """
    raw = _env("CARETAKER_STRATA_VRAM_PROBE_TIMEOUT")
    if not raw:
        return DEFAULT_VRAM_PROBE_TIMEOUT
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value <= 0 or value > MAX_VRAM_PROBE_TIMEOUT:
        logger.warning(
            "invalid CARETAKER_STRATA_VRAM_PROBE_TIMEOUT=%r; using %gs (allowed: > 0 and <= %gs)",
            raw,
            DEFAULT_VRAM_PROBE_TIMEOUT,
            MAX_VRAM_PROBE_TIMEOUT,
        )
        return DEFAULT_VRAM_PROBE_TIMEOUT
    return value


def _vram_stamp() -> str:
    """The measurement's own timestamp, in the shape ``last_exit`` uses."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _unmeasured_vram(at: str, reason: str, *, context: str = "before the unload") -> dict:
    """A failed measurement: null per-card and total, plus the reason.

    Never a guess and never a partial number: a per-card failure cannot be turned
    into an honest total. The caller reports this verbatim, and the start it
    preceded proceeds exactly as it would have without the probe.
    """
    logger.info("strata: free VRAM %s was not measured: %s", context, reason)
    return {"at": at, "cards": None, "total_free_mb": None, "reason": reason}


async def _discard_probe_child(proc) -> None:
    """Kill a probe child that is no longer wanted, and wait for it only briefly.

    Waiting on ``communicate()`` with a timeout leaves the child running on
    expiry, and so does a cancellation, so both paths end here: signal it, then
    collect the exit so a killed ``nvidia-smi`` does not stay a zombie.

    The reap is **bounded** (PR #87 review, finding 1). A process stuck in
    uninterruptible kernel I/O — a wedged GPU-driver ioctl leaves it in D state —
    does not die on SIGKILL until that call returns, which may be never; an
    unbounded ``wait()`` here would sit before ``manager.unload()`` while holding
    the lifecycle lock, so the probe's own timeout would bound nothing. Instead
    the child is abandoned to the loop's child watcher, which collects the exit
    whenever it does arrive; nothing is leaked, and nothing waits for it.

    Cancellation is **propagated** (PR #87 review, finding 2): a request cancelled
    while this reap runs must not return a failure record and let
    :func:`_record_vram_before_unload` continue into an unload and a start as if
    nothing happened. The signal is already delivered and the child watcher takes
    the exit, so there is nothing to protect by swallowing it.
    """
    try:
        proc.kill()
    except ProcessLookupError:
        return  # already gone; nothing to reap
    except Exception as exc:  # noqa: BLE001 — cleanup never becomes the failure
        logger.debug("strata: could not kill the VRAM probe: %r", exc)
    try:
        await asyncio.wait_for(proc.wait(), timeout=PROBE_REAP_TIMEOUT)
    except TimeoutError:
        logger.debug(
            "strata: the VRAM probe child survived SIGKILL within %gs — leaving "
            "its exit to the child watcher",
            PROBE_REAP_TIMEOUT,
        )


async def _measure_free_vram() -> dict:
    """Measure free VRAM per card, or report why that was impossible.

    Returns ``{"at", "cards": [{"index", "free_mb"}...], "total_free_mb",
    "reason": None}`` on success, and ``{"at", "cards": None, "total_free_mb":
    None, "reason": "<why>"}`` when there is nothing to report honestly: a missing
    ``nvidia-smi``, a non-zero exit, a timeout, unparsable output, or a run that
    named no GPU at all.

    Diagnostics only (caretaker#39), so a failure is reported rather than raised:
    nothing downstream branches on this number, and an ensure must never become a
    refusal because a diagnostic could not be read. Cancellation is the exception
    — it propagates, after the child is signalled (a cleanup that is itself
    cancelled leaves the exit to the child watcher), because a cancelled request
    must not finish as if it had succeeded.

    Failure logging names the lifecycle moment from ``_vram_probe_context``
    ("before the unload" by default, "at exit" when the exit probe calls it),
    so an exit-probe failure does not claim it happened before an unload.
    """
    at = _vram_stamp()
    context = _vram_probe_context.get()
    timeout_s = _vram_probe_timeout()
    try:
        proc = await asyncio.create_subprocess_exec(
            *VRAM_PROBE_ARGV,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except Exception as exc:  # noqa: BLE001 — a host without nvidia-smi is a reason
        return _unmeasured_vram(
            at, f"could not run nvidia-smi ({exc})", context=context
        )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except TimeoutError:
        await _discard_probe_child(proc)
        return _unmeasured_vram(
            at,
            f"nvidia-smi did not answer within {timeout_s:g}s",
            context=context,
        )
    except BaseException:
        # Cancellation and interrupts included: the child must not outlive us.
        await _discard_probe_child(proc)
        raise
    if proc.returncode != 0:
        return _unmeasured_vram(
            at,
            f"nvidia-smi exited with status {proc.returncode}",
            context=context,
        )
    free: list[int] = []
    for line in out.decode(errors="replace").splitlines():
        value = line.strip()
        if not value:
            continue
        try:
            megabytes = int(value)
        except ValueError:
            return _unmeasured_vram(
                at,
                f"nvidia-smi reported a non-numeric free value: {value!r}",
                context=context,
            )
        if megabytes < 0:
            return _unmeasured_vram(
                at,
                f"nvidia-smi reported a negative free value: {megabytes}",
                context=context,
            )
        free.append(megabytes)
    if not free:
        return _unmeasured_vram(at, "nvidia-smi reported no GPU", context=context)
    return {
        "at": at,
        "cards": [
            {"index": index, "free_mb": megabytes}
            for index, megabytes in enumerate(free)
        ],
        "total_free_mb": sum(free),
        "reason": None,
    }


async def _record_vram_before_unload() -> None:
    """Take the diagnostic measurement and keep it for the body and ``/status``.

    Called immediately *before* the unload: afterwards the number is not
    reconstructable, because the memory it describes is exactly what the unload
    frees. It blocks nothing — the probe carries its own budget, and an error it
    somehow still raises becomes a ``reason`` in the record instead of a refused
    start (the unload that follows runs unconditionally either way). It does run
    under the lifecycle lock, which is precisely why the budget is short: a
    diagnostic may delay a start by its own timeout, never by a hung tool.
    """
    global _last_vram_measurement
    try:
        _last_vram_measurement = await _measure_free_vram()
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 — observability must block nothing
        _last_vram_measurement = _unmeasured_vram(
            _vram_stamp(), f"measurement failed ({exc})"
        )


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


async def _unload_llama(budget: AdmissionBudget | None = None) -> None:
    """Unload the caretaker's llama-server — unconditionally, before any start.

    Not a policy switch: there is no env var that turns this off, because the
    overlap does not work (measured CUDA0 allocation failure in llama-server
    while Strata holds ~11 GB), and a switch would only offer a way to make a
    working host fail differently. ``unload_now()`` is idempotent, so the no-model
    case is free.

    Admission is reserved **before** the diagnostics-only VRAM probe
    (caretaker#93 item 3): a probe can spend its whole timeout without gating a
    start, so a request refused for a busy llama lifecycle lock must answer
    ``lifecycle_busy`` without waiting for it. The measurement still runs under
    the held reservation and before ``unload_now()``.

    ``budget`` is the ensure's request-scoped admission budget (caretaker#65):
    only what is LEFT of it goes to the llama lifecycle lock, because this
    surface lock has already spent part of the request's allowance. A model
    switch may hold that lock for minutes, and this start must answer "busy,
    retry" rather than queue past the caller's deadline. The refusal is
    re-raised as :class:`~caretaker.manager_llamacpp.LifecycleBusyError` — not
    wrapped into ``strata_unload_failed`` — because nothing was unloaded and
    nothing failed: the llama lifecycle was simply in use.
    """
    # Resolved outside the ``try``: a missing accessor is already a typed refusal,
    # and wrapping it would bury that message under "did not unload".
    manager = _manager()
    try:
        # Reserve first: a busy lifecycle lock refuses here, before the probe can
        # spend its timeout. The measurement then runs under the held reservation.
        async with manager.admit_unload(
            wait_budget=None if budget is None else budget.remaining()
        ) as unload_now:
            # Measure only after admission and before the unload: the free VRAM at
            # this moment cannot be reconstructed afterwards, and it is the number
            # that explains whether this start had room. Diagnostics only — the
            # unload below is unconditional and never waits on, gates on or refuses
            # because of it.
            await _record_vram_before_unload()
            await unload_now()
    except LifecycleBusyError:
        raise
    except Exception as exc:  # any failure means the engine may still be running
        raise StrataLifecycleError(
            f"llama-server did not unload ({exc}) — refusing to start Strata next to it",
            code=CODE_UNLOAD_FAILED,
        ) from exc


@contextlib.asynccontextmanager
async def _admit_basalt_eviction(
    budget: AdmissionBudget | None = None,
) -> AsyncIterator[Callable[[], Awaitable[dict]]]:
    """Reserve the Basalt eviction BEFORE llama-server is unloaded.

    A cold Strata start evicts two engines, and **both evictions are
    destructive**. The admission to basalt's lifecycle lock is therefore
    established first: when another basalt operation holds it past this
    request's budget, the refusal is honest — "not started, retry", with the
    serving llama model still up. Establishing it *after* the unload (as the
    first version did) answered the same ``409 lifecycle_busy`` for a start that
    had already taken the host's chat engine down (caretaker#65 review 3).

    The yielded callable performs the release under that held lock, so it cannot
    be refused any more. The lock ORDER is unchanged and that is deliberate:
    Strata's surface lock → basalt's module lock, never the reverse (basalt takes
    Strata's lock *before* its own — see basalt's ``_evicted_for_start``
    and caretaker#74). Holding basalt's lock across the llama unload adds no
    cycle: ``ensure_basalt`` already holds it while unloading llama-server.

    The eviction itself is :func:`_release_basalt`'s job.
    """
    from . import basalt as _basalt

    # ``__aenter__``/``__aexit__`` instead of ``async with`` so that ONLY the
    # admission is mapped here: an exception from the body (the llama unload, the
    # start) is not a basalt-eviction failure and must not be reported as one.
    admission = _basalt.admit_release(None if budget is None else budget.remaining())
    try:
        release = await admission.__aenter__()
    except LifecycleBusyError:
        raise
    except Exception as exc:  # a broken admission must not cost a start either
        raise StrataLifecycleError(
            f"the Basalt engine could not be admitted for eviction ({exc}) — "
            "refusing to start Strata next to it",
            code=CODE_UNLOAD_FAILED,
        ) from exc
    try:
        yield release
    finally:
        await admission.__aexit__(None, None, None)


async def _release_basalt(release: Callable[[], Awaitable[dict]]) -> None:
    """Release a warm Basalt engine before a Strata start.

    The mirror direction of basalt's own exclusivity rule, and deliberately not the
    same mechanism. Basalt *refuses* to start next to a warm Strata because it cannot
    allocate there at all (measured: CUDA0 allocation failure); Strata *evicts* a
    resident basalt because it can start next to one — measured at 15.4 GiB instead of
    24.2 and ~66 tok/s instead of ~127 — and a caller who asked for Strata asked for the
    engine that needs both cards, not for half of it.

    Refusing here would be worse than evicting: a typed "release it first" sends the
    caller walking to another engine, and that walk is how a llama-server ended up on
    both cards and killed the Strata instance the requests needed (measured 2026-12-11:
    basalt 503 at 11:38:51, a llama load 19 s later, strata died mid-load).

    So: the engine that cannot share refuses; the engine that can share is evicted when
    something that needs the whole card is asked for.

    ``release`` is the callable :func:`_admit_basalt_eviction` reserved, so the
    wait for basalt's lock was charged to the request's budget *before* the llama
    unload and this call itself cannot be refused any more (caretaker#65). What
    it does NOT cover is a release that runs and fails (the engine will not stop);
    that stays the typed ``strata_unload_failed`` refusal it always was.
    """
    from . import basalt as _basalt

    try:
        await release()
    except _basalt.BasaltLifecycleError as exc:
        if exc.code == _basalt.CODE_NOT_CONFIGURED:
            # A host that has never run basalt must still be able to run Strata.
            # "Not configured" is not a failure to release; there is nothing to evict.
            return
        raise StrataLifecycleError(
            f"the Basalt engine did not release ({exc}) — refusing to start Strata next to it",
            code=CODE_UNLOAD_FAILED,
        ) from exc
    except FileNotFoundError:
        # The same absent-configuration case reached through the port resolution,
        # which resolves base_url() before it can report the typed error.
        return
    except Exception as exc:  # a half-stopped engine racing Strata for the memory
        raise StrataLifecycleError(
            f"the Basalt engine did not release ({exc}) — refusing to start Strata next to it",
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
    global _launch_build, _owns_engine
    try:
        await proc.stop()
    except Exception as exc:  # noqa: BLE001 — reported to the caller, not hidden
        logger.error("strata: stopping the unready engine failed: %r", exc)
        return exc
    _owns_engine = False  # the group is gone, so there is no handle left to lose
    _launch_build = None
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


async def ensure_strata(
    model: str | None = None, *, wait_budget: float | None = None
) -> dict:
    """Start the Strata engine on demand and refresh the idle timer.

    ``model`` is the optional target from ``POST /strata/ensure``'s body: the bare
    catalog name or the exported ``<name>@strata`` form. ``None`` means "the
    catalog's only strata-capable model"; the resolution rules — and the typed
    refusals for an unknown or ambiguous model — are the module docstring's.

    Idempotent: a ready engine (ours, adopted after a caretaker restart, or
    started by hand) is taken as-is. When this caretaker started it, the returned
    ``model``/``profile`` describe that engine's start target; when it was adopted,
    they are ``None`` with ``profile_source: "unknown"``, because its launch
    configuration is not knowable here. A profile is a start input, so switching it
    is a release followed by an ensure; a request for another model while this
    caretaker's own engine is warm is refused with :data:`CODE_START_CONFLICT`.

    The target is resolved *before* the readiness probe, so a malformed or
    unservable model id is a typed refusal on a warm engine exactly as on a cold
    one — the answer no longer depends on whether the engine happens to be up.

    A cold start resolves and generates its profile, validates the launch spec,
    unloads llama-server (see the module docstring), spawns through the adapter,
    and returns only once the adapter reports readiness. Raises
    :class:`StrataLifecycleError` with a typed code when any of that cannot be
    completed — including the model resolution, which runs *before* the unload so
    a refused start never costs this host its chat engine. A start that misses its
    wake budget is stopped again before the error is raised.

    ``wait_budget`` is the whole admission allowance of this request
    (caretaker#65), and **one** budget covers every lock it must take: this
    surface's own lock, basalt's (the eviction), and the llama lifecycle lock.
    A queued request therefore waits its budget in total, never a fresh budget
    per stage — the second waiter behind a switch would otherwise wait its own
    budget on the surface lock *and* another on the llama lock. Lock waits that
    outlive the budget raise :class:`~caretaker.manager_llamacpp.LifecycleBusyError`,
    which escapes unwrapped (a *busy* answer, not a start failure) and which the
    route turns into ``409 lifecycle_busy`` with ``Retry-After``. ``None`` keeps
    the historical unbounded wait for callers without a client deadline.
    """
    budget = AdmissionBudget(wait_budget, operation="ensure_strata")
    async with budget.hold(
        _lifecycle_lock,
        holder="another strata lifecycle operation",
        lock_label="strata lifecycle lock",
    ):
        return await _ensure_locked(model, budget=budget)


async def _ensure_locked(
    model: str | None = None, *, budget: AdmissionBudget | None = None
) -> dict:
    global _launch_build, _owns_engine
    # Resolve before every short-cut: a request the surface cannot honour must get
    # the same typed answer on a warm engine as on a cold one. The old order
    # returned from the readiness probe first, turning `@strata`, a foreign engine
    # suffix and an unservable model into a 200 whenever the engine happened to be
    # up. A refusal here touches no engine, and a failed generation writes nothing.
    target = _resolve_target(model)
    proc = _process_or_new()
    if await proc.health_ok():
        # The health probe is the contract, not the pid: this may be our child,
        # an engine started elsewhere, or one adopted after a caretaker restart.
        # Its identity is only known when this caretaker started it (see
        # ``_running_target``); ``_profile_report`` reports "unknown" otherwise.
        # Refused before the timer is refreshed: a request that was not served must
        # not count as use of the engine.
        _refuse_target_switch(target)
        _mark_used()
        return {**_snapshot(up=True), "ok": True, "already_running": True}

    # Which adapter launches the target is the next question, and the answer can
    # still refuse (a profile change while this caretaker owns an engine): that
    # refusal must also cost no engine.
    proc = _process_for(target)

    # Validate everything that can be validated before the unload: a start that
    # was never going to happen must not cost this host its chat engine. An
    # invalid idle budget is *not* checked here — it is not used by a start, and
    # failing a healthy ensure over an unused knob would be needless.
    try:
        wake_timeout = _wake_timeout()
        _preflight_launch(proc)
    except StrataConfigError as exc:
        raise StrataLifecycleError(str(exc), code=CODE_NOT_CONFIGURED) from exc

    # Both evictions run here, after the launch spec is validated and while
    # ``_lifecycle_lock`` is held — deliberately, because getting this wrong costs
    # the host a working engine for a start that was never going to happen.
    #
    # ORDER MATTERS: basalt's admission is established BEFORE llama-server is
    # unloaded (caretaker#65 review 3). Both evictions are destructive, so a busy
    # basalt lock must answer "not started, retry" while the serving llama model is
    # still up — the earlier order unloaded llama first and refused afterwards.
    # ⚠ ONE LEG OF A CYCLE, unchanged: this block holds ``_lifecycle_lock`` and takes
    # basalt's ``_lock``. Do NOT make basalt evict strata in return until the ordering
    # lock agreed in caretaker#74 exists: basalt's ensure would then hold its lock and
    # ask for this one, and two concurrent ensures would deadlock the control API.
    # The reverse direction is safe today only because basalt *refuses* to start next
    # to a warm strata (a typed refusal that takes no lock). Holding basalt's lock
    # across the llama unload adds no cycle: ``ensure_basalt`` already does.
    async with _admit_basalt_eviction(budget) as release_basalt:
        await _unload_llama(budget)
        await _release_basalt(release_basalt)

    # Which build this start runs is decided now, before the spawn: the readiness
    # wait below can take a minute, and an upgrade landing in it must not be
    # frozen onto the process that is already starting.
    launch_build = _launch_identity(target)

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
    _launch_build = launch_build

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


@contextlib.asynccontextmanager
async def admit_release(
    wait_budget: float | None = None,
) -> AsyncIterator[Callable[[], Awaitable[dict]]]:
    """Reserve the Strata release, then hand the release itself back.

    Split out of :func:`release_strata` for the cross-engine eviction
    (caretaker#65): ``basalt`` must establish this reservation **before** it
    stops a warm Strata, because the stop is destructive — a busy basalt lock has
    to refuse while Strata is still serving. The caller runs the returned
    callable inside the reservation and drops it straight after the stop, so the
    following (long) start does not hold Strata's lifecycle lock.

    ``wait_budget`` bounds the wait for the lifecycle lock; past it the admission
    raises :class:`~caretaker.manager_llamacpp.LifecycleBusyError` and nothing has
    been stopped. ``None`` keeps the historical unbounded wait.
    """
    async with AdmissionBudget(wait_budget, operation="release_strata").hold(
        _lifecycle_lock,
        holder="another strata lifecycle operation",
        lock_label="strata lifecycle lock",
    ):

        async def _release() -> dict:
            """Stop the engine now; the lifecycle lock is held by ``admit_release``.

            Deliberately *not* shielded here: the same stop backs ``release_strata`` and
            the shutdown drain, and an un-cancellable await would make their timeouts
            unbounded. A caller that must survive a cancellation (basalt's eviction,
            caretaker#92) shields this call on its own side, where it knows the stop has
            begun.
            """
            return await _stop_locked()

        yield _release


async def release_strata(*, wait_budget: float | None = None) -> dict:
    """Stop the Strata engine (freeing its VRAM); idempotent and lock-serialized.

    Waits for an in-flight ensure instead of racing it: stopping an engine that
    is still being launched is answered by the adapter with a conflict, and a
    conflict tells the caller nothing about the engine. ``stop()`` drains the
    process group within the adapter's own budget.

    ``wait_budget`` bounds that wait (caretaker#65). ``basalt`` passes what is
    left of its ensure's admission budget, so a release it asks for as part of a
    start cannot wait for longer than the caller allows; past it the release
    raises :class:`~caretaker.manager_llamacpp.LifecycleBusyError` instead of
    queueing. ``None`` (the release route, the idle watcher, the Comfy eviction
    hook) keeps the historical wait. A caller with its own destructive step to run
    first uses :func:`admit_release` directly.

    The reply carries ``released`` (caretaker#119): True only when this call
    actually stopped a tracked engine; an already-down engine is an idempotent
    no-op with ``released: False``.
    """
    async with admit_release(wait_budget) as release:
        return await release()


async def _stop_locked() -> dict:
    """Stop the engine and report the truth; the caller holds the lifecycle lock."""
    global _launch_build, _owns_engine
    proc = _process_or_new()
    released = False
    try:
        released = bool(await proc.stop())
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
    _launch_build = None
    return {"ok": True, "released": released, **_snapshot(up=False)}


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
    """Report readiness, the idle timer, the pid and the installed engine build.

    Readiness is the adapter's own verdict — the ready file's ``api_state`` and
    ``model_state``, or ``GET /v1/models``; Strata serves no ``/health``, so
    "up" *is* "ready". The probe also finds an engine this caretaker did not
    spawn (adopted after a restart), which bare bookkeeping would report as down.

    ``component``/``version``/``build_id`` name the engine build behind the
    running process (caretaker#80) so a benchmark row can copy ``{engine,
    version}`` at generation time and stay interpretable across an engine
    upgrade. A running engine reports the build it was launched with; a down
    engine reports what its next start would use (see
    :func:`_reported_engine_build`). Every field is ``None`` when it cannot be
    established — a diagnostic about the engine never fails the route.
    """
    proc = _process_or_new()
    snapshot = _snapshot(up=await proc.health_ok())
    snapshot.update(_reported_engine_build(snapshot))
    return snapshot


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
    global _launch_build, _process, _process_profile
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
    # well, so a later startup in this process cannot inherit a stale handle —
    # together with the profile it was built for, or the next start would treat a
    # fresh adapter as the one of a previous target.
    _process = None
    _process_profile = None
    _launch_build = None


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
