"""Strata engine adapter — the ``ServerProcess`` implementation for Strata.

Caretaker is "one controller, many engines": it owns the lifecycle contract
(start, stop, readiness, crash introspection) and nothing about how a
particular engine launches. This module is the Strata side of that seam,
sibling to the llama.cpp processes in :mod:`caretaker.manager_llamacpp` — it is not a
consumer module: it adds no control endpoint, and ``caretaker.server`` keeps
talking to ``ServerProcess`` only. The profile is a *start* parameter, because
``strata serve`` requires ``--profile CONFIG.json``: switching profiles is a
restart, never a runtime call.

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
class _LaunchSpec:
    """The resolved ``strata serve`` argv inputs, built from the env contract."""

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


def _launch_spec() -> _LaunchSpec:
    """Resolve the env contract into a launch spec, or fail with a typed error.

    Only presence of ``CARETAKER_STRATA_PROFILE`` is validated here: whether the
    ``CONFIG.json`` behind it parses is Strata's own verdict, and caretaker must
    not second-guess a path it does not own.
    """
    profile = _env("CARETAKER_STRATA_PROFILE")
    if not profile:
        raise StrataConfigError(
            "CARETAKER_STRATA_PROFILE is required: `strata serve` takes a "
            "CONFIG.json profile and cannot start without one"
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
        profile=profile,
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


def _validate_launch() -> _LaunchSpec:
    """Resolve every launch input ``start()`` can reject before spawning, or raise.

    Both ``build_argv()`` and ``start()`` call this first, and nothing else
    validates a launch input: one entry point means a new check cannot be added
    where only one of the two sees it. That matters because a consumer dry-runs
    the launch *before* it unloads its own engine, so a refusal that first lands
    inside ``start()`` arrives after the unload it was supposed to prevent.

    Validation stays side-effect free — it resolves the ready-file path but never
    unlinks it, because a dry run may not mutate the filesystem. The unlink itself
    remains ``start()``'s authoritative gate.
    """
    spec = _launch_spec()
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
    entry point to launch.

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
    """

    def __init__(self) -> None:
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

    def build_argv(self) -> list[str]:
        """Return the argv ``start()`` would exec, or raise for anything ``start()``
        would reject before spawning."""
        return _validate_launch().argv()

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
        spec = _validate_launch()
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
            spawn = asyncio.ensure_future(
                asyncio.create_subprocess_exec(
                    *argv,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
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
            return False
        ready_file = _env("CARETAKER_STRATA_READY_FILE")
        # Only a handle this adapter owns may speak through the file; the payload's
        # pid is no witness (unattributed, and a pid can be reused), so probe live.
        if ready_file and self._proc is not None:
            return _ready_from_file(ready_file)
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
            return resp.status_code == 200
        except Exception:  # noqa: BLE001 - unreachable/!200 is "not ready", not an error
            return False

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

    async def stop(self) -> None:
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
        """
        if self._launching:
            raise StrataAlreadyRunningError(
                "strata: a launch is in progress; wait for it before stopping"
            )
        proc = self._proc
        if proc is None:
            return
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
        # must not be trusted. ``finally`` releases ``_stopping`` only; the down
        # state does not depend on it. The handle is kept until the group is
        # confirmed gone, so a second stop() retries what this one abandoned.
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
            self._clear_ready_file(_env("CARETAKER_STRATA_READY_FILE") or None, strict=False)
            # Last step: only a confirmed-dead group may drop the handle. Until
            # here (including every cancelled or failed attempt above) it stays,
            # so the engine is down *and* stoppable rather than neither.
            self._proc = None
        finally:
            self._stopping = False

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