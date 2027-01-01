"""Strata engine adapter — the ``ServerProcess`` implementation for Strata.

Caretaker is "one controller, many engines": it owns the lifecycle contract
(start, stop, readiness, crash introspection) and nothing about how a
particular engine launches. This module is the Strata side of that seam,
sibling to the llama.cpp processes in :mod:`caretaker.manager_llamacpp` — it is not a
consumer module: it adds no control endpoint, and ``caretaker.server`` keeps
talking to ``ServerProcess`` only. The profile is a *start* parameter, because
``strata serve`` requires ``--profile CONFIG.json``: switching profiles is a
restart, never a runtime call. It is also the one launch input that differs per
model, so ``StrataServerProcess(profile=...)`` overrides the process-wide
``CARETAKER_STRATA_PROFILE`` for its own starts; host/port/engine/parallel stay
process-global.

Launch contract (see issue #36 for the measured ``strata serve --help``):
``strata serve --profile CONFIG.json [--engine ...] [--host ...] [--port ...]
[--ready-file ...]``, plus optional ``CARETAKER_STRATA_EXTRA_ARGS``. Strata
exposes no ``/health``: readiness is the ``--ready-file`` payload (whose
``api_state`` and ``model_state`` are deliberately separate) or
``GET /v1/models``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import shlex
import signal
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import httpx

from .manager_llamacpp import DEFAULT_HEALTH_TIMEOUT, ServerProcess

logger = logging.getLogger("caretaker.manager_strata")

# The two states Strata reports separately in its ready file. They are not
# redundant: ``api_state`` is the HTTP layer (port bound, serving) and
# ``model_state`` is the model behind it, so "api up, model still loading" is a
# real and frequent state. Only both at ``ready`` means the engine is usable.
READY_STATE = "ready"
READY_STATE_FIELDS = ("api_state", "model_state")

# Flags the env contract owns. A repeat in EXTRA_ARGS would change what the engine
# binds while readiness keeps probing the contract's value — an engine on 11500
# probed on 11460 is either permanently not-ready or trusting a stranger. Each of these has
# its own variable, so an override is a configuration error, not a clever escape.
CONTRACT_FLAGS = {
    "--profile": "CARETAKER_STRATA_PROFILE",
    "--engine": "CARETAKER_STRATA_ENGINE",
    "--host": "CARETAKER_STRATA_HOST",
    "--port": "CARETAKER_STRATA_PORT",
    "--parallel": "CARETAKER_STRATA_PARALLEL",
    "--ready-file": "CARETAKER_STRATA_READY_FILE",
}

# Defaults that match this host: the control-tree binary, and port 11460 — the
# reserved Strata port (8080/8081, the distribution defaults, are taken).
DEFAULT_STRATA_BIN = "/home/flip/strata/control/bin/strata"
DEFAULT_STRATA_HOST = "127.0.0.1"
DEFAULT_STRATA_PORT = 11460
DEFAULT_STRATA_ENGINE = "strata"

# Measured: ``--parallel 3`` makes every single request ~3x slower for ~25% more
# total throughput, so 1 is the right default for interactive use.
DEFAULT_STRATA_PARALLEL = 1

# Strata's own ``--shutdown-timeout`` default is 30 s: the host drains its
# in-flight work before exiting. The stop budget must outlive that drain, or
# caretaker would SIGKILL a shutdown it deliberately asked for; hence 35 s
# instead of ``DirectServerProcess``'s 5 s.
DEFAULT_STRATA_STOP_TIMEOUT = 35.0

# Strata's OpenAI-compatible model listing is its readiness probe: there is no
# ``/health`` endpoint in the distribution.
READY_PATH = "/v1/models"

# The measured ``strata serve --help`` (issue #36) spells ``--engine`` as a closed
# choice: ``{strata,mock}``. The CLI refuses anything else, so caretaker refuses it
# before a spawn — a consumer would otherwise unload its own engine for a launch
# that cannot start and then wait out its whole readiness budget for it.
KNOWN_ENGINES = ("strata", "mock")

# SIGKILL is unblockable, so the group dies near-instantly; this only bounds
# the reap so a wedged kernel state cannot hang ``stop()`` forever.
SIGKILL_REAP_TIMEOUT = 5.0

# How often ``stop()`` asks whether the process group still exists.
GROUP_POLL_INTERVAL = 0.05

# How much of the engine's own output caretaker keeps. A refused start explains
# itself in one line and can still exit 0 (issue #41), so that line is the only
# evidence "why" exists — it must not be discarded. Per stream, not one shared
# buffer: a chatty stderr must not evict the single stdout line that carries the
# reason. Non-empty lines only and a fixed length, so normal logging cannot grow it.
OUTPUT_TAIL_LINES = 40
# What an error message or log entry quotes: enough to name the reason, never a dump.
OUTPUT_DETAIL_LINES = 3
# …and a hard character budget on top of that, so one pathological line cannot
# turn a single log entry or 503 message into kilobytes.
OUTPUT_DETAIL_CHARS = 512
# How the selected lines are joined; its length is part of that budget.
DETAIL_SEPARATOR = " | "
# Read chunk for draining a child's pipe, and the cap for one line that never
# ends: bounded work per iteration, and a pathological line cannot grow the buffer.
OUTPUT_READ_CHUNK = 65536
OUTPUT_LINE_LIMIT = 4096
# How long output capture is given to reach EOF on its own before it is cancelled:
# a reader needs a few loop iterations to consume what the kernel already buffered,
# and cancelling first would discard exactly the refusal line this capture exists
# for. Bounded, because a worker that outlived its leader can hold the pipe open.
OUTPUT_DRAIN_GRACE = 1.0

# How many unexpected serving-engine deaths the adapter keeps in ``exit_history``
# (caretaker#73). A bounded stream, not a log: the latest ten deaths are enough to
# see a repeating crash pattern, and the oldest drops out so a long-lived caretaker
# cannot grow without limit. ``last_exit`` always names the newest record.
EXIT_HISTORY_LIMIT = 10

# How long ``stop()`` lets an in-flight death-VRAM probe finish before cancelling
# it. Same rationale as OUTPUT_DRAIN_GRACE: a release/reload right after a crash
# must not turn a prompt nvidia-smi reading into a cancellation reason, because
# that figure is exactly what issue #73 asks for. Bounded at one second so a slow
# or wedged probe delays stop() by at most this plus the probe's own bounded reap
# (``caretaker.strata.PROBE_REAP_TIMEOUT``), never indefinitely.
EXIT_VRAM_STOP_GRACE = 1.0

# The child streams captured, in the order they are attached. ``PIPE`` keeps them
# readable; DEVNULL would be the discard this capture replaces.
OUTPUT_STREAMS = ("stdout", "stderr")


class StrataAlreadyRunningError(RuntimeError):
    """A start was refused because a previous process group may still be running.

    Overwriting the handle would orphan that group: the second launch can fail on
    the port the first one owns, and every later ``stop()`` would then target the
    dead one — leaving the engine nobody tracks. Stop first; that is what the
    handle is for.
    """


class StrataConfigError(ValueError):
    """A required Strata launch value is missing or unusable.

    Raised from ``start()`` *before* anything is spawned, so a misconfigured
    launch never leaves a half-started engine behind.
    """


@dataclass(frozen=True)
class _TailLine:
    """One non-empty line the engine wrote, with the order it arrived in.

    The sequence is what makes two per-stream buffers readable as one transcript:
    a stdout refusal and a stderr complaint keep their relative order even though
    each stream has its own bounded buffer.
    """

    sequence: int
    stream: str
    text: str


@dataclass(frozen=True)
class _LaunchSpec:
    """The resolved ``strata serve`` argv inputs.

    Built from the env contract plus an optional per-start profile override:
    the profile is the one launch input that differs per model, everything else
    stays process-global.
    """

    binary: str
    profile: str
    host: str
    port: int
    engine: str
    parallel: int
    ready_file: str | None
    extra_args: tuple[str, ...]

    def argv(self) -> list[str]:
        """Return the exact argv list — no shell, no string interpolation."""
        argv = [
            self.binary,
            "serve",
            "--profile",
            self.profile,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--engine",
            self.engine,
            "--parallel",
            str(self.parallel),
        ]
        if self.ready_file:
            # Passing this is what makes the ready-file probe meaningful: the
            # file only appears because the engine was told where to write it.
            argv.extend(["--ready-file", self.ready_file])
        argv.extend(self.extra_args)
        return argv


def _env(name: str, default: str = "") -> str:
    """Read an env var, treating whitespace-only as unset so ``default`` applies."""
    return os.environ.get(name, "").strip() or default


def _env_int(name: str, default: int) -> int:
    """Read an integer env var, rejecting non-numeric values instead of guessing."""
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw, 10)
    except ValueError as exc:
        raise StrataConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    """Read a float env var, rejecting non-numeric values instead of guessing."""
    raw = _env(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise StrataConfigError(f"{name} must be a number, got {raw!r}") from exc


def _reject_contract_overrides(extra_args: tuple[str, ...]) -> None:
    """Refuse EXTRA_ARGS that repeat a flag the env contract owns."""
    for token in extra_args:
        flag = token.split("=", 1)[0]
        if flag in CONTRACT_FLAGS:
            raise StrataConfigError(
                f"CARETAKER_STRATA_EXTRA_ARGS must not set {flag}: the env contract owns it "
                f"(use {CONTRACT_FLAGS[flag]}), and an override here would launch one "
                "endpoint while readiness probes another"
            )


def _launch_spec(profile: str | None = None) -> _LaunchSpec:
    """Resolve the env contract into a launch spec, or fail with a typed error.

    ``profile`` overrides ``CARETAKER_STRATA_PROFILE`` for this start only: it is
    the single per-model input (host/port bind one engine at a time, the engine
    lives inside the profile, and parallelism is a capacity choice). ``None`` —
    and a blank value, matching the env contract's whitespace-is-unset rule —
    keeps the pre-existing env behavior.

    Only presence of the profile is validated here: whether the ``CONFIG.json``
    behind it parses is Strata's own verdict, and caretaker must not
    second-guess a path it does not own.
    """
    resolved_profile = (profile or "").strip() or _env("CARETAKER_STRATA_PROFILE")
    if not resolved_profile:
        raise StrataConfigError(
            "CARETAKER_STRATA_PROFILE is required (or pass profile= to "
            "StrataServerProcess): `strata serve` takes a CONFIG.json profile and "
            "cannot start without one"
        )

    port = _env_int("CARETAKER_STRATA_PORT", DEFAULT_STRATA_PORT)
    if not 1 <= port <= 65535:
        raise StrataConfigError(f"CARETAKER_STRATA_PORT must be 1-65535, got {port}")

    parallel = _env_int("CARETAKER_STRATA_PARALLEL", DEFAULT_STRATA_PARALLEL)
    if parallel < 1:
        raise StrataConfigError(f"CARETAKER_STRATA_PARALLEL must be positive, got {parallel}")

    extra_raw = _env("CARETAKER_STRATA_EXTRA_ARGS")
    try:
        extra_args = tuple(shlex.split(extra_raw)) if extra_raw else ()
    except ValueError as exc:
        # Unbalanced quoting is a configuration error like any other, not a bare
        # ValueError escaping through start().
        raise StrataConfigError(
            f"CARETAKER_STRATA_EXTRA_ARGS is not parseable as an argv list "
            f"({exc}): {extra_raw!r}"
        ) from exc
    _reject_contract_overrides(extra_args)
    return _LaunchSpec(
        binary=_env("CARETAKER_STRATA_BIN", DEFAULT_STRATA_BIN),
        profile=resolved_profile,
        host=_env("CARETAKER_STRATA_HOST", DEFAULT_STRATA_HOST),
        port=port,
        engine=_env("CARETAKER_STRATA_ENGINE", DEFAULT_STRATA_ENGINE),
        parallel=parallel,
        ready_file=_env("CARETAKER_STRATA_READY_FILE") or None,
        extra_args=extra_args,
    )


def _stop_timeout() -> float:
    """Resolve the SIGTERM drain budget, honoring env at call time."""
    timeout = _env_float("CARETAKER_STRATA_STOP_TIMEOUT", DEFAULT_STRATA_STOP_TIMEOUT)
    if not math.isfinite(timeout) or timeout <= 0:
        # ``inf`` would drain forever (no SIGKILL escalation) and ``nan`` compares
        # False against everything, so both slip past a plain ``<= 0`` test.
        raise StrataConfigError(
            f"CARETAKER_STRATA_STOP_TIMEOUT must be finite and positive, got {timeout}"
        )
    return timeout


def _resolve_ready_file(ready_file: str) -> Path:
    """Resolve a configured ready-file path — the one place ``~`` expansion happens.

    Every consumer of the path must resolve it identically: the readiness probe
    (``_ready_from_file``), ``start()``'s stale-file removal and the launch
    preflight. ``expanduser`` raises ``RuntimeError`` for an unknown ``~user``,
    and that is a configuration error — ``start()`` cannot disown the file, so it
    refuses to launch — never a probe miss. Centralising it is what keeps those
    three from drifting into different notions of "the path".
    """
    try:
        return Path(ready_file).expanduser()
    except (OSError, RuntimeError) as exc:
        raise StrataConfigError(
            f"the Strata ready file {ready_file!r} is not a resolvable path ({exc})"
        ) from exc


def _validate_launch(profile: str | None = None) -> _LaunchSpec:
    """Resolve every launch input ``start()`` can reject before spawning, or raise.

    ``profile`` is the per-start override forwarded to :func:`_launch_spec`;
    everything else stays process-global.

    Both ``build_argv()`` and ``start()`` call this first, and nothing else
    validates a launch input: one entry point means a new check cannot be added
    where only one of the two sees it. That matters because a consumer dry-runs
    the launch *before* it unloads its own engine, so a refusal that first lands
    inside ``start()`` arrives after the unload it was supposed to prevent.

    Validation stays side-effect free — it resolves the ready-file path but never
    unlinks it, because a dry run may not mutate the filesystem. The unlink itself
    remains ``start()``'s authoritative gate.
    """
    spec = _launch_spec(profile)
    # The engine is a closed enum the CLI owns (see KNOWN_ENGINES): refusing it
    # here keeps a consumer's unload from happening for a value ``strata serve``
    # would reject only after the spawn, where the caller would learn about it as
    # a wake timeout instead of a configuration error.
    if spec.engine not in KNOWN_ENGINES:
        raise StrataConfigError(
            "CARETAKER_STRATA_ENGINE must be one of "
            f"{', '.join(KNOWN_ENGINES)}, got {spec.engine!r}"
        )
    # A stop budget this adapter would reject: every stop() would raise on the bad
    # value, so an engine launched under it is worse than no engine at all.
    _stop_timeout()
    # start() unlinks the previous instance's ready file before spawning, so a path
    # it cannot resolve is a pre-spawn refusal — and must be refused here too.
    if spec.ready_file:
        _resolve_ready_file(spec.ready_file)
    return spec


def _base_url() -> str:
    """Resolve the Strata endpoint: explicit ``CARETAKER_STRATA_URL``, else host/port."""
    explicit = _env("CARETAKER_STRATA_URL")
    if explicit:
        return explicit.rstrip("/")
    host = _env("CARETAKER_STRATA_HOST", DEFAULT_STRATA_HOST)
    port = _env_int("CARETAKER_STRATA_PORT", DEFAULT_STRATA_PORT)
    if ":" in host and not host.startswith("["):
        # An IPv6 literal needs brackets before a port: http://::1:11460 is an
        # invalid URL (httpx rejects the "port"), http://[::1]:11460 is not.
        host = f"[{host}]"
    return f"http://{host}:{port}"


def _ready_from_file(path: str) -> bool:
    """Return True only when Strata's ready file says both layers are ready.

    The measured payload (issue #36) carries ``api_state`` and ``model_state``
    as distinct fields, deliberately: the HTTP layer binds the port long before
    the model finishes loading. "The file exists" is therefore not readiness —
    reporting ready here would let ``ensure`` skip a model that is still
    loading. Anything the probe cannot read as ready (missing file, empty file,
    undecodable bytes, invalid JSON, a missing field, a different string) is not
    ready; this is a probe, so it returns ``False`` and never raises.
    """
    try:
        payload = json.loads(_resolve_ready_file(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return False
        return all(payload.get(field) == READY_STATE for field in READY_STATE_FIELDS)
    except Exception:  # noqa: BLE001 - a probe answers "not ready", never raises
        # Deliberately the whole ``Exception`` range, not one tuple entry per
        # round: a path that cannot be resolved (``~user`` → StrataConfigError),
        # ``PermissionError``/``IsADirectoryError`` on the read, invalid UTF-8
        # (``UnicodeDecodeError``), ``MemoryError`` on a huge file and
        # ``RecursionError`` from ``json.loads`` on a payload nested past the
        # recursion limit are all the same answer. The boundary is ``Exception``
        # and must stay there: ``asyncio.CancelledError``, ``KeyboardInterrupt``
        # and ``SystemExit`` are ``BaseException`` and have to keep propagating —
        # a probe that swallowed them would disguise a cancellation as "not
        # ready" and hide a shutdown.
        return False


class StrataServerProcess(ServerProcess):
    """Start and stop the Strata API layer as a ``ServerProcess``.

    The engine runs in its own session/process group (``start_new_session``) so
    ``stop()`` terminates the whole tree, workers included, exactly like
    ``DirectServerProcess``. Readiness reads the ready file's ``api_state`` and
    ``model_state`` (no HTTP) when one is configured *and* this adapter holds the
    child handle, and otherwise probes ``GET /v1/models``; the distribution has no
    ``/health``.

    One CLI starts both layers: ``strata serve --profile CONFIG.json`` brings up
    the engine child, the port binding and the ready file, so there is no second
    entry point to launch. ``profile`` is the per-start override of
    ``CARETAKER_STRATA_PROFILE``: the profile is the only input a per-model
    caretaker needs to vary, while the endpoint stays one engine at a time.

    Lifecycle invariant: ``_engine_down`` is set *before* the first await of any
    transition that makes this adapter's engine unusable — a launch attempt or a
    stop — and is cleared only by a spawn that actually landed. ``_proc`` is
    dropped only once the tracked group is confirmed gone, and a cancelled spawn
    that already produced a child keeps its handle (down) instead of discarding
    it. Together that makes ``stop()`` retryable while a handle exists: a
    cancelled or failed drain leaves the engine down with the handle in place, so
    the next ``stop()`` finishes the job (a second signal is harmless), a
    ``stop()`` on a cleared handle is a no-op, and a cancelled launch is not a
    way to orphan a process group. A reaped leader's pid can be reused by a
    stranger's group, so every group signal is gated on ``_owns_group()``:
    ownership is certain while the leader is unreaped, and after the reap a pid
    with no process behind it is our own leftover workers. ``_launching``/
    ``_stopping`` additionally keep the two operations from interleaving across
    their awaits.

    This adapter pins no GPU, because Strata's placement is not predictable:
    measured, an unlooped run put everything on the 3060 and ``--loop on`` put
    everything on the 5060 Ti, while the ``split_engine``/``gpu`` roles were
    ignored. The lease should therefore be computed on total free VRAM across
    both cards, or the controller sets ``CUDA_VISIBLE_DEVICES`` in the start
    environment — a controller decision this adapter deliberately does not make.

    Crash introspection (``restart_count``/``is_failed``/``crash_error``/
    ``service_exit_code``) stays on the ``ServerProcess`` defaults on purpose:
    those answer from systemd and journald, and this engine is a bare child
    process with neither — the ABC defaults are the honest answer, and
    inventing a private log scraper would claim evidence caretaker does not
    have.

    Output capture (issue #41): the child's stdout and stderr are piped and
    drained into a fixed-length ring buffer per stream, so a refused start can be
    explained by what the engine actually said. That matters because ``strata
    serve`` refuses with *exit code 0* and puts the reason on stdout only — the
    exit code proves nothing, and discarding the line turns a configuration
    fault into a wake timeout. The readers are tasks of their own (an unread
    ``PIPE`` would block the child), they never raise into the lifecycle, and
    ``last_output_tail()``/``last_output_detail()`` expose the result.
    """

    def __init__(self, profile: str | None = None) -> None:
        # Per-start profile override — the one launch input that differs per
        # model. ``None`` (or blank) keeps the ``CARETAKER_STRATA_PROFILE``
        # behavior, so a process-wide profile still works unchanged.
        self._profile_override = profile
        self._proc: asyncio.subprocess.Process | None = None
        # True while this adapter has no usable engine of its own: set when it
        # stops one, and from the moment a launch begins (a launch that fails must
        # not leave a stale ready file speaking for it). Without it, clearing
        # _proc would erase the only record that the engine is gone.
        self._engine_down = False
        self._launching = False
        self._stopping = False
        # Monotone lifecycle counter: start() and stop() bump it before their
        # first await, so a probe can tell that the engine generation it started
        # against is gone — even when the replacement is healthy again.
        self._generation = 0
        # The last non-empty lines the engine wrote, per stream, and the tasks
        # draining its pipes. Both belong to one process generation: ``start()``
        # clears the buffer and attaches fresh readers, ``stop()`` ends them.
        self._tail: dict[str, deque[_TailLine]] = {
            name: deque(maxlen=OUTPUT_TAIL_LINES) for name in OUTPUT_STREAMS
        }
        self._tail_sequence = 0
        # The unfinished line of each stream: read, not yet terminated by a newline.
        # Published here because a descendant can hold a pipe open forever, and the
        # refusal the leader wrote may be exactly that fragment — it must reach the
        # error message before the reader is ever cancelled.
        self._pending: dict[str, bytes] = {name: b"" for name in OUTPUT_STREAMS}
        self._readers: list[asyncio.Task[None]] = []
        # The handle whose exit was already reported, so a probe loop and a stop
        # that follows it log the reason once instead of once per call. Identity,
        # not the generation: a stop advances the counter, and the same failed
        # launch must not be reported twice because of it.
        self._reported_exit: asyncio.subprocess.Process | None = None
        #: The last process that was SERVING and then went away without being asked
        #: to stop — ``None`` until one does. Deliberately separate from
        #: ``_reported_exit``: that one reports a start that never reached readiness,
        #: and conflating the two is how a death after readiness went unrecorded.
        self._unexpected_exit: asyncio.subprocess.Process | None = None
        #: The pending "record this death after the drain grace" callback, cancelled as
        #: soon as the record lands.
        self._exit_record_handle: asyncio.TimerHandle | None = None
        #: The newest unexpected-death record (see ``_record_unexpected_exit`` for
        #: its fields), exposed through /status so a consumer can tell a crash from
        #: a count.
        self.last_exit: dict | None = None
        #: Every unexpected-death record, oldest first, bounded by
        #: ``EXIT_HISTORY_LIMIT``. The record object is shared with ``last_exit``
        #: and updated in place when its async free-VRAM measurement lands.
        self._exit_history: deque[dict] = deque(maxlen=EXIT_HISTORY_LIMIT)
        #: In-flight best-effort free-VRAM measurements for death records. Kept
        #: until done so ``stop()`` can cancel and await them and no task outlives
        #: the adapter (see ``_schedule_exit_vram_measurement``).
        self._exit_vram_tasks: set[asyncio.Task[None]] = set()
        #: The death record each in-flight measurement updates, keyed by task.
        #: Lets cancellation (even before the task's first step) still write the
        #: documented unmeasured shape onto the right record.
        self._exit_vram_records: dict[asyncio.Task[None], dict] = {}
        self._exit_drain_deadline: float | None = None
        # The handle that was once observed serving. Its exit is a shutdown, not a
        # failed start, and must not be reported as one.
        self._ready_proc: asyncio.subprocess.Process | None = None

    @property
    def exit_history(self) -> list[dict]:
        """Return the bounded stream of unexpected serving-engine deaths
        (caretaker#73), oldest first.

        One record per generation for a process that had reached readiness and then
        went away unasked — the same four guards as ``last_exit``: the handle is
        still ours, the child has an exit status, it is the one that had become
        ready, and ``_stopping`` is false. A deliberate stop and a start that never
        became ready are never appended. The newest record is last and is the same
        record ``last_exit`` names; it is updated in place when its free-VRAM
        measurement lands. Capped at ``EXIT_HISTORY_LIMIT`` (10) entries, so the
        oldest drops out first. In memory only: a caretaker restart clears it, and
        a new engine generation does not.

        Each record is ``{"event": "engine_exit", "at", "returncode", "signal",
        "exit_code", "detail", "vram_at_exit"}``: ``at`` is ISO-8601 UTC, ``detail``
        the bounded output tail (or ``None``), ``signal``/``exit_code`` are derived
        from ``returncode`` (negative -> signal, non-negative -> exit code, the
        other ``None``), and ``vram_at_exit`` is the measurement shape
        ``_measure_free_vram`` returns (``at``, ``cards``, ``total_free_mb``,
        ``reason``) or ``None`` while the bounded async probe is still pending. A
        failed, timed-out or cancelled probe stores the unmeasured shape with a
        ``reason`` and null numbers, never a guessed number.

        When the probe lands a measurement successfully, the adapter also journals
        one bounded ``engine_exit`` evidence line (caretaker#118) because this stream
        is in memory only and a caretaker restart clears it; the record shape here
        is unchanged (the pid is carried into the probe's log context, not stored).
        """
        return list(self._exit_history)

    def build_argv(self) -> list[str]:
        """Return the argv ``start()`` would exec, or raise for anything ``start()``
        would reject before spawning."""
        return _validate_launch(self._profile_override).argv()

    def last_output_tail(self, *, limit: int = OUTPUT_TAIL_LINES) -> list[str]:
        """Return the last non-empty lines the engine wrote, oldest first.

        This is the evidence a refused start leaves behind. ``strata serve`` can
        decline *with exit code 0* and put the reason on stdout only (measured in
        issue #41: "needs a newer engine than the one installed"), so an exit code
        proves nothing and the child's own lines are the only answer to "why did it
        not come up". Bounded three ways — ``OUTPUT_TAIL_LINES`` per stream,
        non-empty lines only, and ``limit`` here — because Strata logs heavily
        during normal operation and a consumer reading this must never receive a
        transcript. Ordered by arrival across both streams. Empty means the engine
        said nothing, or a start has just cleared the buffer: it is never output
        from a previous generation.
        """
        if limit < 1:
            return []
        return [line.text for line in self._tail_lines()[-limit:]]

    def _tail_lines(self) -> list[_TailLine]:
        """Every recorded line, plus each stream's unfinished fragment as its newest.

        A line is only recorded once its newline arrives, so the engine's last words
        can still be sitting in a reader's pending buffer when the exit is reported —
        and a refusal written without a trailing newline is exactly that. Treating
        the fragment as the stream's newest line keeps it visible to the accessors
        without inventing a record that the newline would later duplicate.
        """
        lines = [line for bucket in self._tail.values() for line in bucket]
        sequence = self._tail_sequence
        for name, fragment in self._pending.items():
            text = fragment[-OUTPUT_LINE_LIMIT:].decode("utf-8", errors="replace").strip()
            if text:
                sequence += 1
                lines.append(_TailLine(sequence, name, text))
        return sorted(lines, key=lambda line: line.sequence)

    def last_output_detail(self) -> str:
        """Return the tail as one bounded line for an error message or log entry.

        The shape ``strata_wake_timeout``/``strata_start_failed`` need: at most
        ``OUTPUT_DETAIL_LINES`` non-empty lines, hard-capped at
        ``OUTPUT_DETAIL_CHARS``, so the operator reads the engine's own reason
        instead of a timeout with no cause. Empty when there is none.

        The budget is spent by recency, with a slot reserved for every stream that
        said anything: a chatty stderr that logs three lines must not be able to
        hide the single stdout line carrying the refusal — that line is the whole
        reason this detail exists. The character budget is applied from the **end**
        for the same reason: when a long progress line and the refusal that follows
        it do not both fit, the newest output is what survives.
        """
        merged = self._tail_lines()
        if not merged:
            return ""
        streams = len({line.stream for line in merged})
        # With two noisy streams and a three-line budget, the loudest may take two.
        loudest = max(1, OUTPUT_DETAIL_LINES - (streams - 1))
        picked: list[_TailLine] = []
        per_stream: dict[str, int] = {}
        for line in reversed(merged):
            if len(picked) >= OUTPUT_DETAIL_LINES:
                break
            if per_stream.get(line.stream, 0) >= loudest:
                continue
            picked.append(line)
            per_stream[line.stream] = per_stream.get(line.stream, 0) + 1
        picked.reverse()
        # The character budget is shared out over the selected lines *before* they
        # are joined: slicing the joined string would drop whole lines, and the
        # line it drops can be the refusal this detail exists to carry. Each line
        # keeps its own newest bytes, where a reason written at the end lands.
        share = max(
            1,
            (OUTPUT_DETAIL_CHARS - (len(picked) - 1) * len(DETAIL_SEPARATOR)) // len(picked),
        )
        return DETAIL_SEPARATOR.join(line.text[-share:] for line in picked)

    async def start(self) -> None:
        """Spawn ``strata serve`` in its own session; the argv comes from the env contract.

        The spawn is shielded: a cancellation cannot discard a child that already
        exists (asyncio's own cleanup SIGKILLs the direct child only, so a
        supervisor that forked workers would leave them in a group no handle can
        reach). When the cancellation wins the await, the handle is still taken
        from the spawn and installed — the engine stays down, because this start
        never returned — so ``stop()`` can reap the group instead.
        """
        # Every input this method could reject before spawning, validated first —
        # and by the same function the dry run uses, so the two cannot diverge.
        spec = _validate_launch(self._profile_override)
        # Never overwrite a handle that may still own a running group — and do it
        # before the cleanup below, so a refused start leaves the running engine's
        # ready file alone.
        self._guard_single_instance()
        argv = spec.argv()
        # Reserve the launch before the first await: spawn suspends, so two
        # concurrent start() calls would otherwise both pass the guard and
        # overwrite each other's handle, orphaning one process group.
        self._launching = True
        self._generation += 1         # the engine this probe may see is now gone
        self._engine_down = True      # nothing of ours is usable until the spawn lands
        try:
            # A ready file left by a previous instance still reports THAT
            # instance's api_state/model_state. Until the replacement rewrites it
            # the probe would read it as the replacement's own readiness — so it
            # must go, and if it cannot go, the replacement must not start.
            self._clear_ready_file(spec.ready_file, strict=True)
            # The refused launch above is the last word the *previous* generation
            # gets: only now, immediately before the spawn, is it safe to end its
            # readers and drop its lines, so the tail can never quote an instance
            # this start replaced.
            await self._reset_output_capture()
            spawn = asyncio.ensure_future(
                asyncio.create_subprocess_exec(
                    *argv,
                    # PIPE, not DEVNULL: the child's own lines are the only place a
                    # refusal with exit code 0 explains itself. A PIPE nobody reads
                    # would block the child on a full kernel buffer, so a reader task
                    # is attached to each stream the moment the spawn lands.
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
            )
            try:
                proc = await asyncio.shield(spawn)
            except asyncio.CancelledError:
                proc = await self._spawned_handle(spawn)
                if proc is not None:
                    # Adopted, but down: this start never returned, so nothing
                    # vouches for the engine. The handle is what makes the group
                    # reachable for stop() instead of leaking it untracked.
                    self._proc = proc
                    # An adopted child holds the same pipes: without a reader a
                    # chatty engine would block in write() before this stop() ever
                    # gets to reap it.
                    self._attach_output_capture(proc)
                    logger.warning(
                        "strata: start cancelled after spawning pid %s; the engine "
                        "is down and stop() can still reap its group",
                        proc.pid,
                    )
                raise
        finally:
            self._launching = False
        self._proc = proc
        self._engine_down = False
        self._attach_output_capture(proc)
        logger.info("strata: started pid %s (%s)", proc.pid, argv[0])

    @staticmethod
    async def _spawned_handle(
        spawn: asyncio.Future[asyncio.subprocess.Process],
    ) -> asyncio.subprocess.Process | None:
        """Wait out a shielded spawn and return the handle it produced, if any.

        Only the outer await is cancellable — ``start()`` shielded the task — so
        every cancellation is re-awaited instead of discarding a child that may
        already exist. ``None`` means the spawn itself failed while the
        cancellation was in flight: there is no child to adopt.
        """
        while True:
            try:
                return await asyncio.shield(spawn)
            except asyncio.CancelledError:
                if spawn.cancelled():
                    # The task itself was cancelled (loop teardown), not the
                    # await: there is no handle coming, and re-awaiting would
                    # spin forever.
                    return None
                # Our cancellation, not the spawn's: its result is still owed.
                continue
            except Exception:  # noqa: BLE001 - the spawn produced no child
                return None

    def _attach_output_capture(self, proc: asyncio.subprocess.Process) -> None:
        """Attach one reader per piped stream the child was spawned with.

        ``PIPE`` is only safe with a reader: the kernel buffer is finite, so a
        child that logs more than it holds blocks in ``write()`` before it ever
        binds a port — turning "the engine refused" into "the start hung", the
        opposite of what this capture is for. The tasks are tracked so ``stop()``
        can end them; a stream that is not piped contributes no reader.
        """
        for name in OUTPUT_STREAMS:
            stream = getattr(proc, name, None)
            if stream is None:
                continue
            self._readers.append(asyncio.create_task(self._capture_stream(stream, name)))

    async def _capture_stream(self, stream: asyncio.StreamReader, name: str) -> None:
        """Drain one stream into the ring buffer until EOF; never break the lifecycle.

        It runs as its own task because the caller must not wait for output, and it
        ends at EOF (the child closed its end) or when ``stop()`` cancels it. Every
        read error is logged and swallowed: a reader that raised would either leave
        an exception nobody observes or turn a capture problem into a failed start.
        Reading in chunks — rather than ``readline`` — means a line longer than the
        stream's own limit is data, not an exception.
        """
        pending = b""
        try:
            while True:
                chunk = await stream.read(OUTPUT_READ_CHUNK)
                if not chunk:
                    break
                pending += chunk
                *lines, pending = pending.split(b"\n")
                for raw in lines:
                    self._record_line(name, raw)
                if len(pending) > OUTPUT_LINE_LIMIT:
                    # A line that never ends must not grow the buffer unbounded;
                    # its newest bytes are the part that carries the reason.
                    pending = pending[-OUTPUT_LINE_LIMIT:]
                # Publish the unfinished line: while this reader is blocked on a pipe
                # a descendant keeps open, the fragment is all the engine has said,
                # and the exit report must be able to quote it.
                self._pending[name] = pending
            # A last line without its newline is still a line the engine wrote.
            self._record_line(name, pending)
            self._pending[name] = b""
        except asyncio.CancelledError:
            # Text already read is evidence even without its newline. A stop that
            # cancels this reader must not throw away the fragment it is holding —
            # a refusal written without a trailing newline would otherwise vanish.
            self._record_line(name, pending)
            self._pending[name] = b""
            raise
        except Exception as exc:  # noqa: BLE001 - a reader must never break a start
            self._record_line(name, pending)
            self._pending[name] = b""
            logger.warning(
                "strata: stopped capturing pid output on %s (%r); the lifecycle "
                "is unaffected",
                name,
                exc,
            )
        finally:
            # An exit report deferred while this stream was still open is due now:
            # this reader was the only thing still missing, and a stop that follows
            # (the wake budget expiring) would otherwise drop the reason when it
            # clears the handle. ``reader`` excludes this task, which is not
            # finished until this block returns.
            self._report_exited_child(reader=asyncio.current_task())  # type: ignore[arg-type]
            # The same deferral applies to a *death*: a probe that lands between the
            # exit and the last flush would otherwise record an empty reason and
            # checkpoint it, so the final output could never be folded in.
            self._record_unexpected_exit(reader=asyncio.current_task())  # type: ignore[arg-type]

    def _record_line(self, name: str, raw: bytes) -> None:
        """Keep one non-empty line, capped at ``OUTPUT_LINE_LIMIT`` bytes.

        The cap applies to every line, not only to the unfinished remainder the
        reader accumulates: a *newline-terminated* 60 KiB line arrives here whole,
        and 40 of those per stream would make the "fixed length" buffer a lie.
        The newest bytes are kept, because that is where a reason written at the
        end of a long line lands.
        """
        text = raw[-OUTPUT_LINE_LIMIT:].decode("utf-8", errors="replace").strip()
        if not text:
            return
        self._tail_sequence += 1
        self._tail[name].append(_TailLine(self._tail_sequence, name, text))

    async def _reset_output_capture(self) -> None:
        """End the previous generation's readers and drop its lines.

        Called immediately before a spawn, never earlier: a refused launch leaves
        the previous tail intact, because that is still the last thing the engine
        said.
        """
        await self._stop_output_capture()
        if self._proc is not None:
            # The previous generation's pipes belong to the handle the guard just
            # let us replace; nothing will read them again.
            self._close_child_pipes(self._proc)
        for bucket in self._tail.values():
            bucket.clear()
        for name in OUTPUT_STREAMS:
            self._pending[name] = b""
        self._tail_sequence = 0
        self._exit_drain_deadline = None

    async def _stop_output_capture(self) -> None:
        """Cancel and await every reader; nothing may outlive the generation.

        A child that already closed its end has nothing left to read, so this is a
        no-op for the common case and the guarantee for the rest: an orphaned
        reader would keep a closed pipe open and, worse, append a replaced
        generation's lines to the new one's tail.

        Readers stay registered until they are *actually* finished. Ending a
        generation is an await, so this stop (or the caller) can be cancelled
        half-way; clearing the list up front would then forget a reader nobody can
        find again — and a descendant that outlived its leader can hold the pipe
        open, so that reader would go on appending an old generation's lines. A
        cancelled stop leaves the handle too, so the next ``stop()`` finishes what
        this one started.
        """
        if not self._readers:
            return
        try:
            # Give the readers ``OUTPUT_DRAIN_GRACE`` to finish on their own first:
            # the child's last line can already be in the kernel buffer with EOF
            # behind it, and cancelling before it is read would throw away the very
            # evidence this capture keeps — a stop is exactly when an operator
            # wants to read it. Done readers cost nothing (``wait`` returns at once).
            _, pending = await asyncio.wait(self._readers, timeout=OUTPUT_DRAIN_GRACE)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.wait(pending)
        finally:
            if all(task.done() for task in self._readers):
                self._readers = []


    @staticmethod
    def _close_child_pipes(proc: asyncio.subprocess.Process) -> None:
        """Close the pipe transports a cancelled reader does not close itself.

        Cancelling a reader ends the *task*, not asyncio's read-pipe transport: while
        a descendant that outlived the group still holds the write end, that
        descriptor stays open in the event loop, and every restart would add one
        more. ``_transport`` is the only handle asyncio exposes (``Process`` has no
        public accessor); a double without one simply has no pipes to close.
        """
        transport = getattr(proc, "_transport", None)
        if transport is None:
            return
        for fd in (1, 2):
            pipe = transport.get_pipe_transport(fd)
            if pipe is not None:
                pipe.close()

    def _record_unexpected_exit(
        self, *, reader: asyncio.Task[None] | None = None
    ) -> None:
        """Record a process that had reached readiness and then went away unasked.

        ``_report_exited_child`` deliberately skips a process that had become ready —
        calling that "exited before it was ready" would print a wrong diagnosis on
        every normal stop. The cost of that correctness was that a *serving* engine
        could vanish with no record at all: measured 2026-12-11, four times in one day,
        each leaving only a gap in the log and a consumer unable to tell a crash from an
        idle release.

        Four conditions, all required, and each one is a real case:

        - the handle is still ours (a deliberate stop clears ``_proc`` before this can
          run, so a stop we asked for is never a death);
        - the child has an exit status;
        - that child is the one that had become ready;
        - ``_stopping`` is false — mid-stop the status can be set while ``_proc`` is
          still held, and reporting that would blame the engine for our own SIGTERM.

        The record (caretaker#73) is appended to ``last_exit`` and the bounded
        ``exit_history`` exactly once per generation, with ``event: "engine_exit"``,
        ``at``, raw ``returncode``, derived ``signal``/``exit_code``, ``detail`` and a
        ``vram_at_exit`` placeholder. The free-VRAM measurement is scheduled as a
        bounded task so this synchronous probe/finalizer path never waits on
        nvidia-smi; the task updates the record in place when it lands, and journals
        one bounded evidence line for a landed measurement (caretaker#118) so the
        figure survives an in-memory record cleared by a caretaker restart.
        """
        proc = self._proc
        if proc is None or proc.returncode is None:
            return
        if proc is not self._ready_proc:
            return
        if self._stopping:
            return
        if self._unexpected_exit is proc:
            return
        if any(not task.done() for task in self._readers if task is not reader):
            # A probe can land between "the child exited" and "its streams drained the
            # last bytes". Recording now would checkpoint an empty reason that no later
            # probe could improve — the reader finalizer calls this again when it
            # finishes. Bounded, because a surviving worker can hold the pipe open
            # indefinitely and a record that never comes is worse than a short one.
            if self._exit_drain_deadline is None:
                self._exit_drain_deadline = time.monotonic() + OUTPUT_DRAIN_GRACE
                # The deadline must *act*, not only be compared: a surviving worker can
                # keep a pipe open past the grace, in which case no reader finalizer
                # will ever complete this record and no further probe may come either.
                # Scheduling the retry makes the record land within the grace regardless.
                self._exit_record_handle = asyncio.get_running_loop().call_later(
                    OUTPUT_DRAIN_GRACE, self._record_unexpected_exit
                )
            if time.monotonic() < self._exit_drain_deadline:
                return
        self._unexpected_exit = proc
        if self._exit_record_handle is not None:
            self._exit_record_handle.cancel()
            self._exit_record_handle = None
        detail = self.last_output_detail()
        returncode = proc.returncode
        record = {
            # The structured marker from issue #73, additive to the #78 shape so
            # existing consumers that read only ``at``/``returncode``/``detail``
            # keep working.
            "event": "engine_exit",
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "returncode": returncode,
            # Explicit derivations: a negative wait status is a signal death, so
            # SIGKILL is ``signal: 9`` with ``exit_code: null``; a non-negative
            # status is the exit code with ``signal: null``.
            "signal": -returncode if returncode < 0 else None,
            "exit_code": returncode if returncode >= 0 else None,
            "detail": detail or None,
            # Filled by the bounded async probe; None means "not measured yet"
            # (a failed/timed-out/cancelled probe records the unmeasured shape
            # with a reason instead of leaving this None forever).
            "vram_at_exit": None,
        }
        self.last_exit = record
        self._exit_history.append(record)
        self._schedule_exit_vram_measurement(record, proc.pid)
        logger.warning(
            "strata: pid %s was serving and exited with %s%s",
            proc.pid,
            (
                f"signal {record['signal']}"
                if record["signal"] is not None
                else f"code {record['exit_code']}"
            ),
            f": {detail}" if detail else "",
        )

    def _schedule_exit_vram_measurement(self, record: dict, pid: int) -> None:
        """Start the bounded free-VRAM probe for one death record, off the caller's path.

        ``_record_unexpected_exit`` runs synchronously inside ``health_ok()`` and the
        reader finalizer, so it must never await nvidia-smi. The task is retained in
        ``_exit_vram_tasks`` until it finishes (a done callback discards it and
        consumes its result), so ``stop()`` can cancel and await what is still pending
        and no pending task can outlive the adapter unnoticed.

        ``pid`` is the dead process the record belongs to; it is carried into the
        landed-measurement evidence line (caretaker#118) without widening the record
        shape.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # A synchronous caller outside a loop cannot get an async measurement;
            # say so on the record instead of leaving a silent None.
            record["vram_at_exit"] = {
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "cards": None,
                "total_free_mb": None,
                "reason": "no running event loop to measure free VRAM",
            }
            return
        try:
            task = loop.create_task(self._measure_exit_vram(record, pid))
        except Exception as exc:  # noqa: BLE001 — evidence must not break the probe
            record["vram_at_exit"] = {
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "cards": None,
                "total_free_mb": None,
                "reason": f"could not schedule the free-VRAM measurement ({exc})",
            }
            return
        self._exit_vram_tasks.add(task)
        self._exit_vram_records[task] = record
        task.add_done_callback(self._exit_vram_task_done)

    def _record_unmeasured_exit_vram(self, record: dict, reason: str) -> None:
        """Write the documented unmeasured shape onto a record that has none yet.

        Only fills ``vram_at_exit`` while it is still ``None``: a completed
        measurement or the probe's own failure/cancellation reason is never
        overwritten by a later cleanup pass. The lazy import mirrors
        :meth:`_measure_exit_vram` (``caretaker.strata`` imports this module at top
        level), with a literal fallback if the import itself is unavailable.
        """
        if record.get("vram_at_exit") is not None:
            return
        try:
            from . import strata as strata_module
            vram = strata_module._unmeasured_vram(
                strata_module._vram_stamp(), reason, context="at exit"
            )
        except Exception:  # noqa: BLE001 — evidence must not break on an import
            vram = {
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "cards": None,
                "total_free_mb": None,
                "reason": reason,
            }
        record["vram_at_exit"] = vram

    def _exit_vram_task_done(self, task: asyncio.Task[None]) -> None:
        """Forget a finished exit-VRAM task and consume its result.

        ``_measure_exit_vram`` records its own failure as a reason and only re-raises
        cancellation, but retrieving the exception here is what keeps an unexpected
        failure from becoming "Task exception was never retrieved". A task cancelled
        before its first step never ran the probe's own cancellation handler, so the
        record would keep a silent ``None``; it is filled in here as well, and the
        reason it writes covers that case explicitly.
        """
        self._exit_vram_tasks.discard(task)
        record = self._exit_vram_records.pop(task, None)
        if task.cancelled():
            if record is not None:
                self._record_unmeasured_exit_vram(
                    record,
                    "exit free-VRAM measurement was cancelled before it finished",
                )
            return
        exc = task.exception()
        if record is not None and exc is not None:
            self._record_unmeasured_exit_vram(record, f"measurement failed ({exc})")

    async def _measure_exit_vram(self, record: dict, pid: int) -> None:
        """Measure free VRAM for one death record without blocking the recorder.

        ``caretaker.strata._measure_free_vram`` is the existing bounded probe (its own
        nvidia-smi timeout and child reap). It is imported lazily because
        ``caretaker.strata`` imports this module at top level, so a module-level
        import here would be circular. Every failure — import, probe error, or
        cancellation by ``stop()`` — is written to the record as the documented
        unmeasured shape (null numbers plus a ``reason``), never a guessed number.
        Cancellation is re-raised after the reason is recorded so the task still ends
        cancelled.

        A landed measurement (``reason`` is null) also emits exactly one bounded
        ``engine_exit`` WARNING with the full record evidence and ``pid`` (caretaker
        #118), so the journal keeps the figure after the in-memory record is cleared
        by a restart. Pending, cancelled, failed and unmeasured results never take
        that path: they keep the existing ``_unmeasured_vram`` reason logging and
        must not look like a reading. Logging is wrapped so it can never fail the
        probe or the lifecycle.

        The probe runs with ``_vram_probe_context`` set to ``"at exit"`` so its
        own failure log names the exit instead of the pre-unload path
        (caretaker#123); the call stays zero-argument for existing test doubles.
        """
        try:
            from . import strata as strata_module
        except Exception as exc:  # noqa: BLE001 — evidence must not break on an import
            record["vram_at_exit"] = {
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "cards": None,
                "total_free_mb": None,
                "reason": f"free-VRAM measurement unavailable ({exc})",
            }
            return
        try:
            token = strata_module._vram_probe_context.set("at exit")
            try:
                measurement = await strata_module._measure_free_vram()
            finally:
                strata_module._vram_probe_context.reset(token)
            if not isinstance(measurement, dict):
                raise TypeError(
                    f"measurement returned {type(measurement).__name__}, not a dict"
                )
        except asyncio.CancelledError:
            record["vram_at_exit"] = strata_module._unmeasured_vram(
                strata_module._vram_stamp(),
                "exit free-VRAM measurement was cancelled before it finished",
                context="at exit",
            )
            raise
        except Exception as exc:  # noqa: BLE001 — diagnostics never break the lifecycle
            record["vram_at_exit"] = strata_module._unmeasured_vram(
                strata_module._vram_stamp(),
                f"measurement failed ({exc})",
                context="at exit",
            )
            return
        record["vram_at_exit"] = measurement
        if measurement.get("reason") is None:
            try:
                self._log_exit_vram_evidence(record, pid)
            except Exception:  # a log line must not fail the probe
                logger.debug(
                    "strata: could not journal the landed exit-VRAM evidence",
                    exc_info=True,
                )

    def _log_exit_vram_evidence(self, record: dict, pid: int) -> None:
        """Emit one bounded line with the landed ``engine_exit`` evidence (caretaker#118).

        The in-memory ``last_exit``/``exit_history`` record is cleared by a restart,
        so this line is the journal's copy: record timestamp, pid, derived signal or
        exit code with the raw returncode, the already-bounded output ``detail``, and
        the measurement's own timestamp/cards/total/reason as compact JSON. It is
        called only for a landed measurement; other outcomes keep their existing
        reason logging and never emit this success-style line.
        """
        vram = record.get("vram_at_exit")
        try:
            rendered_vram = json.dumps(
                vram, sort_keys=True, separators=(",", ":"), default=str
            )
        except Exception:  # noqa: BLE001 — evidence must not break the probe
            rendered_vram = str(vram)
        if record.get("signal") is not None:
            outcome = f"signal={record['signal']} returncode={record['returncode']}"
        else:
            outcome = (
                f"exit_code={record.get('exit_code')} "
                f"returncode={record.get('returncode')}"
            )
        logger.warning(
            "strata: engine_exit pid=%s at=%s %s detail=%r vram_at_exit=%s",
            pid,
            record.get("at"),
            outcome,
            record.get("detail"),
            rendered_vram,
        )

    def _abandon_exit_vram_tasks(self, tasks: list[asyncio.Task[None]]) -> None:
        """Forget ended exit-VRAM tasks, filling any record that has no result yet.

        Only a task that ended without leaving a ``vram_at_exit`` value gets the
        documented unmeasured shape here: a landed measurement (or a reason the
        probe/cancellation handler already wrote) is never overwritten. Cancelled
        tasks — including one cancelled before its first step — get the cancellation
        reason; an unexpected non-cancelled failure gets the failure reason.
        """
        for task in tasks:
            record = self._exit_vram_records.get(task)
            if record is not None:
                if task.cancelled():
                    reason = "exit free-VRAM measurement was cancelled before it finished"
                else:
                    exc = task.exception() if task.done() else None
                    reason = (
                        f"measurement failed ({exc})"
                        if exc is not None
                        else "exit free-VRAM measurement ended without a result"
                    )
                self._record_unmeasured_exit_vram(record, reason)
            self._exit_vram_records.pop(task, None)
            self._exit_vram_tasks.discard(task)

    async def _stop_exit_vram_tasks(self) -> None:
        """Let pending exit-VRAM probes finish briefly, then cancel and await survivors.

        Called from ``stop()`` so no measurement outlives the adapter (or its event
        loop). A release/reload right after a crash must not discard the death
        figure issue #73 asks for, so pending probes first get ``EXIT_VRAM_STOP_GRACE``
        (one second, the same bounded-grace rationale as output capture). Probes that
        finish within it keep their real measurement; survivors are cancelled and
        get the unmeasured cancellation shape (a task cancelled before its first step
        never runs the probe's own handler, so the record tracked per task is filled
        in here). Bounded: at most the grace plus the probe's own bounded reap, never
        an open-ended wait. A stop that is itself cancelled cancels and awaits the
        probes immediately, then re-raises.
        """
        pending = [task for task in self._exit_vram_tasks if not task.done()]
        if not pending:
            return
        try:
            await asyncio.wait(pending, timeout=EXIT_VRAM_STOP_GRACE)
        except asyncio.CancelledError:
            for task in pending:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            self._abandon_exit_vram_tasks(pending)
            raise
        survivors = [task for task in pending if not task.done()]
        for task in survivors:
            task.cancel()
        if survivors:
            await asyncio.gather(*survivors, return_exceptions=True)
        self._abandon_exit_vram_tasks(pending)

    def _report_exited_child(self, *, reader: asyncio.Task[None] | None = None) -> None:
        """Log why a tracked child that exited before readiness never came up.

        The consumer reports ``strata_wake_timeout`` — "too slow" — for a start
        that was actually refused, and the exit code can be 0. The child's own last
        lines are the only evidence; this puts them in the log once per generation
        instead of once per probe.

        A probe can land between "the child exited" and "its readers drained its
        last line". Reporting then would quote *nothing* (or a startup line) and
        still mark the generation reported, so the refusal would never reach the log
        — the exact defect this capture exists to fix. While another reader is still
        open the report waits, bounded, and the last reader that finishes calls this
        again as ``reader`` — the task it runs in is not finished by definition, so
        it must not count itself as still pending.
        """
        proc = self._proc
        if proc is None or proc.returncode is None:
            return
        if proc is self._ready_proc:
            # It was serving before it exited: this is a shutdown, and calling it
            # "exited before it was ready" would be a wrong diagnosis on every
            # normal stop.
            return
        if proc is self._reported_exit:
            return
        if any(not task.done() for task in self._readers if task is not reader):
            # A reader has not reached EOF yet, so the refusal may still be on its
            # way — and reporting a *startup* line now would mark the generation
            # reported and suppress the refusal for good. Wait, but only for a
            # bounded price: a worker that outlived its leader can hold the pipe
            # open indefinitely, and a report that never comes is worse.
            if self._exit_drain_deadline is None:
                self._exit_drain_deadline = time.monotonic() + OUTPUT_DRAIN_GRACE
            if time.monotonic() < self._exit_drain_deadline:
                return
        detail = self.last_output_detail()
        self._reported_exit = proc
        logger.warning(
            "strata: pid %s exited with code %s before it was ready%s",
            proc.pid,
            proc.returncode,
            f": {detail}" if detail else "",
        )

    async def health_ok(self, url: str | None = None) -> bool:
        """Return True when Strata reports ready.

        A configured ``CARETAKER_STRATA_READY_FILE`` is authoritative for an engine
        this adapter started (``self._proc`` is set) and costs no network call: the
        file must parse and say ``api_state == "ready"`` *and* ``model_state ==
        "ready"``. A missing, empty, malformed or still-loading file is ``False`` —
        no HTTP fallback, because the engine told us its own state and guessing past
        it would hide a load in progress. With no ready file configured — or no child
        handle to vouch for it — ``GET /v1/models`` is the probe (200 = ready), which
        is live and cannot be imitated by a file a killed engine left behind. Never
        ``/health``, which Strata does not serve. ``url`` overrides the env-derived
        base, so a caller that injected its own endpoint (``Caretaker.server_url``)
        stays authoritative. An engine this adapter is stopping or has stopped is
        never ready, whatever file or listener still answers for it.
        """
        if self._engine_unusable():
            # Say *why* it is not ready while there is still someone to tell: a
            # refused start has exited by now and its reason is in the tail.
            self._report_exited_child()
            # A process that WAS ready and then vanished is the other case, and the
            # one that used to pass in silence.
            self._record_unexpected_exit()
            return False
        ready_file = _env("CARETAKER_STRATA_READY_FILE")
        # Only a handle this adapter owns may speak through the file; the payload's
        # pid is no witness (unattributed, and a pid can be reused), so probe live.
        if ready_file and self._proc is not None:
            return _ready_from_file(ready_file) and self._mark_ready()
        try:
            generation = self._generation
            async with httpx.AsyncClient(timeout=DEFAULT_HEALTH_TIMEOUT) as client:
                resp = await client.get(f"{url.rstrip('/') if url else _base_url()}{READY_PATH}")
            # The request is an await: a stop, or a stop followed by a replacement
            # start, can complete while it is in flight. A buffered 200 then
            # describes an engine of an earlier generation, and with the
            # replacement alive the down/exit re-check below cannot see that —
            # so the generation must not have moved either.
            if self._generation != generation:
                return False
            if self._engine_unusable():
                return False
            return resp.status_code == 200 and self._mark_ready()
        except Exception:  # noqa: BLE001 - unreachable/!200 is "not ready", not an error
            return False

    def _mark_ready(self) -> bool:
        """Record which handle was just observed serving, and answer True.

        Kept per handle (identity, not pid) so a replacement generation is never
        covered by the previous one's readiness.
        """
        self._ready_proc = self._proc
        return True

    def _engine_unusable(self) -> bool:
        """True when this adapter has no engine it can vouch for as ready.

        A draining engine belongs here: its tracked child is still alive and the
        ready file still says ready, but the engine is on its way out, so vouching
        for it would let a consumer's ``ensure`` take the idempotent fast path
        against an engine that is seconds from gone.
        """
        proc = self._proc
        # Down state, a stop in progress, or a tracked child that exited: a ready
        # file or a buffered 200 left behind still says "ready", and that is the
        # stale state a probe must not trust.
        return (
            self._stopping
            or self._engine_down
            or (proc is not None and proc.returncode is not None)
        )

    async def stop(self) -> bool:
        """Drain the engine's process group, then sweep whatever outlived it.

        Two phases over ONE group-wide budget, because ``start_new_session`` makes
        this a *group* stop and a group can outlive its leader: the leader is
        drained (SIGTERM, then SIGKILL), and the group is swept afterwards with
        whatever budget is left — an exited leader is not an exited engine, and a
        leader that leaves in 100 ms must not shorten its workers' drain. Every
        signal that can arrive after a reap — the escalation and the sweep's own
        pair — re-checks ``_owns_group()`` first, so a group id the kernel handed
        to a stranger is never signalled.
        Success
        is reported only once the group is gone; a surviving group raises and
        keeps the handle, so a later ``stop()`` can retry instead of reporting a
        stop that never happened. The engine is marked down as soon as the
        shutdown begins, so a drain abandoned by cancellation cannot be reported
        ready again — the retained handle is what lets the next ``stop()`` finish
        it.

        Returns whether a tracked engine handle was drained (caretaker#119): False
        is the already-down no-op with nothing owned to release, which the Comfy
        evict gate must not count as an eviction.
        """
        if self._launching:
            raise StrataAlreadyRunningError(
                "strata: a launch is in progress; wait for it before stopping"
            )
        proc = self._proc
        if proc is None:
            await self._stop_exit_vram_tasks()
            return False
        if self._stopping:
            raise StrataAlreadyRunningError("strata: a stop is already in progress")
        timeout = _stop_timeout()
        # One budget for the whole group, not one per phase: a leader that exits
        # in 100 ms has not spent the 35 s its workers may still need to drain.
        deadline = time.monotonic() + timeout
        # Marked before the first await: this stop holds the lifecycle, and a
        # concurrent start() must not install a replacement the sweep would then
        # clear, nor delete the replacement's ready file.
        self._stopping = True
        # Down from the moment the shutdown begins, not when it completes: the
        # SIGTERM below goes out before the next await, so a cancelled or failed
        # drain cannot undo it, and a ready file or buffered 200 that outlives it
        # must not be trusted. ``finally`` releases ``_stopping`` only after the
        # bounded probe cleanup; the down state does not depend on it. The handle
        # is kept until the group is confirmed gone, so a second stop() retries
        # what this one abandoned.
        self._engine_down = True
        self._generation += 1         # a probe in flight now describes a dead engine
        try:
            if proc.returncode is None:
                self._signal_group(proc, signal.SIGTERM)
                logger.info(
                    "strata: SIGTERM to group of pid %s; drain budget %.1fs",
                    proc.pid,
                    timeout,
                )
                try:
                    await asyncio.wait_for(proc.wait(), timeout=timeout)
                    logger.info("strata: leader exited on SIGTERM within the drain budget")
                except TimeoutError:
                    # The one group signal that skipped the ownership re-check. A
                    # reap is what frees the pid, so the leader can be gone — and a
                    # stranger's session leader can hold the id — exactly when the
                    # drain deadline expires. Skip only a *provably* foreign group;
                    # an unclear owner escalates, because an engine left running
                    # holds its VRAM while a stranger's group loses nothing important.
                    if self._owns_group(proc):
                        self._signal_group(proc, signal.SIGKILL)
                        logger.warning(
                            "strata: SIGTERM drain exceeded %.1fs; SIGKILL to group of pid %s",
                            timeout,
                            proc.pid,
                        )
                        try:
                            await asyncio.wait_for(proc.wait(), timeout=SIGKILL_REAP_TIMEOUT)
                        except TimeoutError as exc:
                            # Keep the handle: a later stop() must be able to retry, and
                            # callers must not read "we waited" as "it is gone".
                            logger.error("strata: leader %s survived SIGKILL", proc.pid)
                            raise TimeoutError(
                                f"strata: pid {proc.pid} did not exit after SIGKILL"
                            ) from exc
                    else:
                        logger.warning(
                            "strata: pid %s was recycled by an unrelated process "
                            "group; not escalating to SIGKILL",
                            proc.pid,
                        )

            await self._sweep_group(proc, deadline)
            # The group is confirmed gone, so its pipes are at EOF (or never will
            # be): the readers end here, and only here — a stop that raised above
            # keeps the handle for a retry and with it the readers that keep a
            # surviving child from blocking on a full pipe.
            await self._stop_output_capture()
            # The readers can finish before the exit is observable (EOF on the pipes
            # first, ``returncode`` a moment later), and their finalizer had nothing
            # to report at that point. Now the tail is complete and the handle is
            # still ours: this is the last chance to put the reason in the log.
            self._report_exited_child()
            self._close_child_pipes(proc)
            self._clear_ready_file(_env("CARETAKER_STRATA_READY_FILE") or None, strict=False)
            # Last step: only a confirmed-dead group may drop the handle. Until
            # here (including every cancelled or failed attempt above) it stays,
            # so the engine is down *and* stoppable rather than neither.
            self._proc = None
        finally:
            try:
                # No pending death-VRAM probe may outlive the adapter: cancel and
                # await it here (a record's reason is written before the task ends).
                # Keep ``_stopping`` true until this cleanup finishes: a failed or
                # cancelled stop retains the handle for retry, and a health probe or
                # reader finalizer landing during the grace must not record that
                # deliberate stop as an unexpected engine death.
                await self._stop_exit_vram_tasks()
            finally:
                self._stopping = False
        return True

    async def _sweep_group(self, proc: asyncio.subprocess.Process, deadline: float) -> None:
        """Terminate what the leader left behind, within what is left of the budget."""
        if not self._group_alive(proc.pid):
            return
        if not self._owns_group(proc):
            # The reaped leader's pid now belongs to an unrelated session leader:
            # signalling that group would hit strangers. Nothing of ours is left.
            logger.warning(
                "strata: pid %s was recycled by an unrelated process group; "
                "not signalling it",
                proc.pid,
            )
            return
        remaining = max(0.0, deadline - time.monotonic())
        logger.info(
            "strata: group of pid %s outlived its leader; SIGTERM, %.1fs of budget left",
            proc.pid,
            remaining,
        )
        self._signal_group(proc, signal.SIGTERM)
        if await self._await_group_exit(proc, remaining):
            logger.info("strata: remainder of group %s exited on SIGTERM", proc.pid)
            return
        self._signal_group(proc, signal.SIGKILL)
        logger.warning("strata: remainder of group %s survived SIGTERM; SIGKILL", proc.pid)
        if await self._await_group_exit(proc, SIGKILL_REAP_TIMEOUT):
            logger.warning("strata: remainder of group %s exited on SIGKILL", proc.pid)
            return
        logger.error("strata: group of pid %s survived SIGKILL", proc.pid)
        raise TimeoutError(
            f"strata: process group {proc.pid} did not exit after SIGKILL"
        )

    def _guard_single_instance(self) -> None:
        """Refuse a start while another launch is in flight or a group may still run."""
        if self._launching:
            raise StrataAlreadyRunningError(
                "strata: another launch is already in progress on this adapter"
            )
        if self._stopping:
            raise StrataAlreadyRunningError(
                "strata: a stop is in progress; wait for it before starting another instance"
            )
        proc = self._proc
        if proc is None:
            return
        if proc.returncode is None or (
            self._group_alive(proc.pid) and self._owns_group(proc)
        ):
            raise StrataAlreadyRunningError(
                f"strata: pid {proc.pid} is still tracked (group {proc.pid}); "
                "stop it before starting another instance"
            )
        # The tracked child exited and its group is empty: nothing is leaked. The
        # exited handle is kept on purpose — health_ok() uses it to stay "not
        # ready" if the launch below fails, and only a successful spawn replaces
        # it (a failed restart must not erase the evidence that the engine is gone).

    @staticmethod
    def _clear_ready_file(ready_file: str | None, *, strict: bool) -> None:
        """Remove a ready file this adapter owns; a stale "ready" outliving its engine lies.

        ``strict`` is for ``start()``: readiness that cannot be disowned must block
        the start, or the probe would report the previous instance's states for the
        replacement. ``stop()`` only warns — the process is already gone, and the
        next ``start()`` is the gate that refuses to inherit the file.
        """
        if not ready_file:
            return
        try:
            _resolve_ready_file(ready_file).unlink(missing_ok=True)
        except (OSError, StrataConfigError) as exc:
            if strict:
                raise StrataConfigError(
                    f"cannot remove the stale Strata ready file {ready_file!r} ({exc}); "
                    "it would report a previous instance's readiness"
                ) from exc
            logger.warning("strata: cannot remove ready file %s: %s", ready_file, exc)

    @staticmethod
    def _group_alive(group: int) -> bool:
        """Return True while any process of the group still exists.

        ``send a 0 signal`` is a pure existence probe: it delivers nothing. It
        also answers for a group whose leader is gone, which is the case the sweep
        exists for.
        """
        try:
            os.killpg(group, 0)
        except ProcessLookupError:
            return False
        except Exception:  # noqa: BLE001 - EPERM means "exists"; assume alive otherwise
            return True
        return True

    @classmethod
    async def _await_group_exit(
        cls, proc: asyncio.subprocess.Process, timeout: float
    ) -> bool:
        """Poll until the group is gone; True when it disappeared in time.

        A group id whose process was recycled mid-drain is gone for our purposes:
        waiting on the stranger's group would only make a later SIGKILL land on
        it.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not cls._group_alive(proc.pid):
                return True
            if not cls._owns_group(proc):
                return True     # the id was recycled: our group is gone
            await asyncio.sleep(min(GROUP_POLL_INTERVAL, max(0.001, deadline - time.monotonic())))
        return not cls._group_alive(proc.pid) or not cls._owns_group(proc)

    @staticmethod
    def _owns_group(proc: asyncio.subprocess.Process) -> bool:
        """Return True when group ``proc.pid`` cannot be a recycled stranger's.

        While the tracked leader is unreaped (alive or a zombie) its pid is
        reserved, so the group id is ours by construction. Once it is reaped the
        id can be handed to an unrelated session leader — and a live process with
        that pid is the one thing that cannot be true of our leftover workers: a
        live group keeps its id allocated, so no process can hold it. A group id
        with no process behind it is therefore our own remainder.

        This is what keeps a crash followed by pid reuse from turning the sweep
        into SIGTERM/SIGKILL against an unrelated process group.
        """
        if proc.returncode is None:
            return True
        try:
            os.kill(proc.pid, 0)
        except ProcessLookupError:
            return True     # no process holds the id: an existing group is ours
        except OSError:
            return False    # EPERM: a live stranger holds the id
        return False        # a live process holds it: the group id was recycled

    @staticmethod
    def _signal_group(proc: asyncio.subprocess.Process, sig: signal.Signals) -> None:
        """Signal the whole process group, tolerating an already-gone group.

        ``start()`` passes ``start_new_session=True``, so the child's PID *is*
        its process-group id. Signalling that id directly matters: once the
        leader exits, asyncio reaps it and ``os.getpgid(pid)`` raises
        ``ProcessLookupError`` — which would leave surviving workers
        unsignalled. A live group keeps its pid allocated, so the direct id
        cannot reach a recycled stranger *while the group exists*; once it is
        gone the id can be reused, which is why the callers check
        ``_owns_group()`` first.
        """
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        except Exception:  # noqa: BLE001 - degrade to the single process we own
            try:
                proc.kill() if sig == signal.SIGKILL else proc.terminate()
            except ProcessLookupError:
                pass
