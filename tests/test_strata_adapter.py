"""Strata adapter contract — hermetic: no Strata binary, GPU, model or port.

``caretaker.manager_strata`` is the ``ServerProcess`` seam for the Strata engine.
Everything here pins its observable contract without launching anything: the
argv comes from an env contract, readiness is the ready file's two states or a
``/v1/models`` probe, and ``stop()`` drains (SIGTERM) before it kills (SIGKILL).

The lane is deliberately fake-only. The measured launch spec behind it
(``strata serve --help``, issue #36) says ``--profile CONFIG.json`` is required,
readiness has no ``/health`` (the ready file reports ``api_state`` and
``model_state`` separately, so only both at ``ready`` counts), and the host
drains for up to 30 s on SIGTERM — facts that decide the shape of this adapter
and are all reachable through the env contract, a scripted child process and a
ready-file fixture. A live run against a real Strata is *not* covered here and
is not claimed.

Same discipline as the rest of the suite: the autouse ``io_guard`` fixture
conftest installs forbids real process and socket I/O, and every test below
replaces the touched primitive (``create_subprocess_exec``, ``killpg``/
``getpgid``, ``httpx.AsyncClient``) so nothing escapes to the host.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import httpx
import pytest
from caretaker import manager_strata, strata
from caretaker.manager_llamacpp import DirectServerProcess, SystemdServerProcess
from caretaker.manager_strata import (
    StrataAlreadyRunningError,
    StrataConfigError,
    StrataServerProcess,
)

# Captured before any test patches the module, so fakes can still build a real
# client with a MockTransport (the same pattern as ``tests/test_backend_auth.py``).
_REAL_ASYNC_CLIENT = httpx.AsyncClient

# Every value the adapter reads. A test that inherits one of these from the host
# shell would be measuring the machine, not the adapter.
_STRATA_ENV = (
    "CARETAKER_STRATA_BIN",
    "CARETAKER_STRATA_PROFILE",
    "CARETAKER_STRATA_HOST",
    "CARETAKER_STRATA_PORT",
    "CARETAKER_STRATA_ENGINE",
    "CARETAKER_STRATA_PARALLEL",
    "CARETAKER_STRATA_EXTRA_ARGS",
    "CARETAKER_STRATA_READY_FILE",
    "CARETAKER_STRATA_URL",
    "CARETAKER_STRATA_STOP_TIMEOUT",
)

# The argv the default env contract must produce on this host (port 11460 is the
# reserved Strata port; 8080/8081 are taken).
DEFAULT_ARGV = [
    "/home/flip/strata/control/bin/strata",
    "serve",
    "--profile",
    "/etc/strata/CONFIG.json",
    "--host",
    "127.0.0.1",
    "--port",
    "11460",
    "--engine",
    "strata",
    "--parallel",
    "1",
]

JSON = {"Content-Type": "application/json"}


@pytest.fixture(autouse=True)
def clean_strata_env(monkeypatch):
    """Start every test from an empty env contract."""
    for name in _STRATA_ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


# --------------------------------------------------------------------------- fakes
class _FakeChild:
    """Minimal stand-in for ``asyncio.subprocess.Process``."""

    # A child spawned without pipes has neither stream; the adapter must attach
    # no reader for it (and the pre-#41 doubles had no such attribute at all).
    stdout: asyncio.StreamReader | None = None
    stderr: asyncio.StreamReader | None = None

    def __init__(self, pid: int = 4242, returncode: int | None = None) -> None:
        self.pid = pid
        self.returncode = returncode
        self.terminate_calls = 0
        self.kill_calls = 0

    def terminate(self) -> None:
        self.terminate_calls += 1

    def kill(self) -> None:
        self.kill_calls += 1

    async def communicate(self) -> tuple[bytes, bytes]:
        return b"", b""

    async def wait(self) -> int | None:
        return self.returncode


class _StubbornChild(_FakeChild):
    """Ignores SIGTERM; ``wait()`` only returns once the test's killpg releases it."""

    def __init__(self, pid: int = 4242) -> None:
        super().__init__(pid)
        self._released = asyncio.Event()

    def release(self) -> None:
        self._released.set()

    async def wait(self) -> int | None:
        await self._released.wait()
        return self.returncode


class _ReapedDuringDrainChild(_FakeChild):
    """The leader is reaped while ``stop()`` is still waiting out its drain.

    A race the adapter has to survive: ``asyncio.wait_for`` expires on a child the
    event loop has *already* reaped, so by the time the escalation runs the group
    id is free for reuse. ``wait()`` therefore never returns before the deadline,
    while ``returncode`` already reports the exit — the shape that reap produces.
    A later ``wait()`` (the SIGKILL reap) returns at once.
    """

    async def wait(self) -> int | None:
        if self.returncode is None:
            self.returncode = -signal.SIGTERM   # reaped: the pid is free from here
            await asyncio.sleep(0.2)            # ... but after the drain deadline
        return self.returncode


class _GatedTransport(httpx.AsyncBaseTransport):
    """Holds the probe open until the test releases it, so a stop can overtake it."""

    def __init__(self, gate: asyncio.Event, response: httpx.Response) -> None:
        self.gate = gate
        self.response = response
        self.requests: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(str(request.url))
        await self.gate.wait()
        return self.response


def _deny_unlink(monkeypatch):
    """Simulate an unwritable parent directory: the file stays readable, unlink fails.

    A chmod would be bypassed when the suite runs as root, and a directory in
    place of the file would stop it being readable JSON — this reproduces the
    shape the readiness hole needs: readable stale states, refused removal.
    """
    def unlink(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "unlink", unlink)


@contextmanager
def caplog_at_warning():
    """Collect WARNING records from this module for one block."""
    records: list[logging.LogRecord] = []

    class _Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _Collector(level=logging.WARNING)
    logger = logging.getLogger("caretaker.manager_strata")
    logger.addHandler(handler)
    try:
        yield records
    finally:
        logger.removeHandler(handler)


class _GroupRecorder:
    """Records group signals and answers ``killpg(group, 0)`` liveness probes.

    ``group_alive`` is what ``stop()``'s sweep asks about: a leader can be gone
    while workers in its group still live, so liveness has to be a separate,
    scriptable fact. Signals are recorded with a monotonic timestamp; nothing
    here ever touches a real pid.
    """

    def __init__(
        self,
        *,
        release_leader_on: set[int] | None = None,
        group_alive: bool = False,
        group_dies_on: set[int] | None = None,
        group_drains_after: float | None = None,
        leader: _StubbornChild | None = None,
    ) -> None:
        self.leader = leader
        self.release_leader_on = release_leader_on or set()
        self.group_alive = group_alive
        self.group_dies_on = {signal.SIGKILL} if group_dies_on is None else group_dies_on
        # A worker that needs N seconds to drain after its SIGTERM: liveness
        # probes report "alive" until then, so a sweep has to wait it out.
        self.group_drains_at = (
            None if group_drains_after is None else time.monotonic() + group_drains_after
        )
        self.signals: list[tuple[int, int, float]] = []
        self.probes: list[int] = []

    def killpg(self, pgid: int, sig: int) -> None:
        if sig == 0:
            self.probes.append(pgid)
            if not self.group_alive:
                raise ProcessLookupError("no such process group")
            if self.group_drains_at is not None and time.monotonic() >= self.group_drains_at:
                self.group_alive = False
                raise ProcessLookupError("the workers have drained")
            return
        self.signals.append((pgid, sig, time.monotonic()))
        if sig in self.release_leader_on and self.leader is not None:
            self.leader.release()
        if sig in self.group_dies_on:
            self.group_alive = False


def _record_signals(
    monkeypatch,
    child: _StubbornChild,
    release_on: set[int],
    *,
    group_alive: bool = False,
    group_dies_on: set[int] | None = None,
    group_drains_after: float | None = None,
) -> _GroupRecorder:
    """Install the recorder; ``getpgid`` must never be consulted (see stop())."""
    recorder = _GroupRecorder(
        leader=child,
        release_leader_on=release_on,
        group_alive=group_alive,
        group_dies_on=group_dies_on,
        group_drains_after=group_drains_after,
    )

    def getpgid(pid: int) -> int:
        raise AssertionError("the group id is the child's pid; getpgid would fail once reaped")

    def kill(pid: int, sig: int) -> None:
        # No process holds a fake child's pid: an existing group behind it can
        # only be our own leftover workers, never a recycled stranger.
        raise ProcessLookupError("no such process")

    monkeypatch.setattr(os, "getpgid", getpgid)
    monkeypatch.setattr(os, "killpg", recorder.killpg)
    monkeypatch.setattr(os, "kill", kill)
    return recorder


def _capture_spawn(monkeypatch, child: _FakeChild | None = None):
    """Replace ``create_subprocess_exec`` and record every argv/kwargs it saw."""
    calls: list[tuple[tuple, dict]] = []
    spawned_child = child or _FakeChild()

    async def fake_exec(*args, **kwargs):
        calls.append((args, kwargs))
        return spawned_child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    return calls, spawned_child


def _fake_http(monkeypatch, handler):
    """Serve health probes from a MockTransport and record the requested paths."""
    probes: list[str] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        probes.append(request.url.path)
        return handler(request)

    monkeypatch.setattr(
        manager_strata.httpx,
        "AsyncClient",
        lambda **kwargs: _REAL_ASYNC_CLIENT(
            transport=httpx.MockTransport(wrapped), **kwargs
        ),
    )
    return probes


def _scripted_stream(payload: bytes | str = b"") -> asyncio.StreamReader:
    """A finished stream: the payload is buffered, then EOF.

    A real child's pipe *is* an ``asyncio.StreamReader``, so feeding one directly
    makes the capture observable without a process, a file descriptor or a thread.
    """
    reader = asyncio.StreamReader()
    reader.feed_data(payload.encode() if isinstance(payload, str) else payload)
    reader.feed_eof()
    return reader


def _as_stream(value: object) -> asyncio.StreamReader:
    """Wrap a payload as a finished stream; a stream (or a double) is used as given."""
    if isinstance(value, (bytes, str)):
        return _scripted_stream(value)
    return value                      # type: ignore[return-value]


class _ScriptedChild(_FakeChild):
    """A child whose streams carry exactly what the test wrote."""

    def __init__(
        self,
        *,
        stdout: object = b"",
        stderr: object = b"",
        pid: int = 4310,
        returncode: int | None = None,
    ) -> None:
        super().__init__(pid=pid, returncode=returncode)
        self.stdout = _as_stream(stdout)
        self.stderr = _as_stream(stderr)


class _BrokenStream:
    """A stream whose read fails; capture must log that, never fail the start."""

    async def read(self, size: int) -> bytes:
        raise OSError(5, "Input/output error")


class _IdleStream:
    """Never produces data and never EOFs, so only a cancellation ends its reader."""

    def __init__(self) -> None:
        self.entered = False
        self.cancelled = False

    async def read(self, size: int) -> bytes:
        self.entered = True
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return b""                      # unreachable: the wait never returns


class _FragmentStream:
    """Yields one unterminated fragment, then blocks: only a cancellation ends it."""

    def __init__(self, fragment: bytes) -> None:
        self.fragment = fragment
        self.sent = False
        self.cancelled = False

    async def read(self, size: int) -> bytes:
        if not self.sent:
            self.sent = True
            return self.fragment        # deliberately no newline
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return b""                      # unreachable: the wait never returns


class _FakePipe:
    """Records a close() the way asyncio's read-pipe transport would."""

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeTransport:
    """The part of an asyncio subprocess transport this adapter touches."""

    def __init__(self, pipes: dict[int, _FakePipe]) -> None:
        self.pipes = pipes

    def get_pipe_transport(self, fd: int):
        return self.pipes.get(fd)


async def _drain_capture(process: StrataServerProcess, *, rounds: int = 500) -> None:
    """Yield until every attached reader reached EOF (readers are tasks, not calls)."""
    for _ in range(rounds):
        if all(task.done() for task in process._readers):
            return
        await asyncio.sleep(0)
    raise AssertionError("the output readers never reached EOF")


async def _await_exit_vram(process: StrataServerProcess) -> None:
    """Wait until every scheduled exit-VRAM measurement has landed.

    The death record is created synchronously; the free-VRAM probe runs as a
    bounded task so a probe/finalizer never waits on nvidia-smi. Tests await that
    task so no measurement outlives its test (and no assertion races it).
    ``getattr`` keeps the helper harmless on a base without the seam.
    """
    for _ in range(20):
        tasks = [task for task in getattr(process, "_exit_vram_tasks", ()) if not task.done()]
        if not tasks:
            return
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.sleep(0)
    raise AssertionError("the exit free-VRAM measurements never finished")


def _exit_vram_completion_lines(records: list[logging.LogRecord]) -> list[logging.LogRecord]:
    """The landed exit-VRAM evidence lines from a list of captured log records."""
    return [
        record
        for record in records
        if "engine_exit" in record.getMessage() and "vram_at_exit" in record.getMessage()
    ]


@asynccontextmanager
async def _piped_stdout(total_bytes: int):
    """A real OS pipe as a child's stdout, plus a writer thread that must drain it.

    The kernel pipe buffer is finite (64 KiB on this host), so a writer that
    outruns its reader blocks in ``write()`` exactly like a child that logs more
    than the buffer holds. ``written`` is set only after every byte went through —
    that is the evidence a reader was draining. No process is started and no
    port is bound; the pipe and the thread belong to the test.
    """
    read_fd, write_fd = os.pipe()
    reader = asyncio.StreamReader()
    # ``connect_read_pipe`` returns ``(transport, protocol)``, not the transport.
    transport, _ = await asyncio.get_running_loop().connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(reader), os.fdopen(read_fd, "rb", buffering=0)
    )
    written = threading.Event()

    def write_everything() -> None:
        try:
            with os.fdopen(write_fd, "wb", buffering=0) as writer:
                line = b"x" * 4095 + b"\n"
                for _ in range(total_bytes // len(line)):
                    writer.write(line)
            written.set()
        except BrokenPipeError:
            # Only reachable when the reader went away, which is the symptom under
            # test: the thread ends here instead of wedging at interpreter exit.
            return

    thread = threading.Thread(target=write_everything, daemon=True)
    thread.start()
    try:
        yield reader, written
    finally:
        if not written.is_set():
            transport.close()          # unblock a writer nobody drained
        # Never a bare ``thread.join``: it would block the loop for as long as
        # the writer is stuck, which is the very symptom under test.
        await asyncio.to_thread(thread.join, 5.0)


# --------------------------------------------------------------- 1. argv building
async def test_minimal_env_builds_the_measured_argv(clean_strata_env):
    """Defaults on this host, and no flag the env contract did not ask for."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    calls, _ = _capture_spawn(clean_strata_env)

    process = StrataServerProcess()
    assert process.build_argv() == DEFAULT_ARGV

    await process.start()
    assert len(calls) == 1
    assert list(calls[0][0]) == DEFAULT_ARGV


async def test_extra_args_are_shlex_split_and_appended(clean_strata_env):
    """``EXTRA_ARGS`` is a shell-ish string, but it never becomes a shell argv."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/srv/strata/prod.json")
    clean_strata_env.setenv("CARETAKER_STRATA_BIN", "/usr/local/bin/strata")
    clean_strata_env.setenv("CARETAKER_STRATA_HOST", "192.0.2.10")
    clean_strata_env.setenv("CARETAKER_STRATA_PORT", "11500")
    clean_strata_env.setenv("CARETAKER_STRATA_ENGINE", "mock")
    clean_strata_env.setenv(
        "CARETAKER_STRATA_EXTRA_ARGS", '--output json --queue-timeout 30 "extra flag"'
    )
    calls, _ = _capture_spawn(clean_strata_env)

    process = StrataServerProcess()
    await process.start()

    assert list(calls[0][0]) == [
        "/usr/local/bin/strata",
        "serve",
        "--profile",
        "/srv/strata/prod.json",
        "--host",
        "192.0.2.10",
        "--port",
        "11500",
        "--engine",
        "mock",
        "--parallel",
        "1",
        "--output",
        "json",
        "--queue-timeout",
        "30",
        "extra flag",
    ]


async def test_parallel_override_is_passed_through(clean_strata_env):
    """Slots are a start parameter: ``--parallel`` follows the env contract."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    clean_strata_env.setenv("CARETAKER_STRATA_PARALLEL", "3")
    calls, _ = _capture_spawn(clean_strata_env)

    await StrataServerProcess().start()

    argv = list(calls[0][0])
    assert argv[argv.index("--parallel") + 1] == "3"
    assert argv[: argv.index("--parallel")] == DEFAULT_ARGV[: DEFAULT_ARGV.index("--parallel")]


@pytest.mark.parametrize(
    "value",
    ["--port 11500", "--port=11500", "--host 0.0.0.0", "--ready-file /tmp/x", "--profile /x"],
)
async def test_extra_args_cannot_override_a_contract_owned_flag(clean_strata_env, value):
    """An override here would launch one endpoint while readiness probes another."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    clean_strata_env.setenv("CARETAKER_STRATA_EXTRA_ARGS", value)
    calls, _ = _capture_spawn(clean_strata_env)

    with pytest.raises(StrataConfigError, match="env contract owns it"):
        await StrataServerProcess().start()
    assert calls == []


async def test_extra_args_may_set_flags_the_contract_does_not_own(clean_strata_env):
    """Everything the contract leaves alone still passes through untouched."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    clean_strata_env.setenv(
        "CARETAKER_STRATA_EXTRA_ARGS", "--shutdown-timeout 20 --quiet"
    )
    calls, _ = _capture_spawn(clean_strata_env)

    await StrataServerProcess().start()

    assert list(calls[0][0])[-3:] == ["--shutdown-timeout", "20", "--quiet"]


@pytest.mark.parametrize("value", ['--output "json', "it's", '--x "a b'])
async def test_malformed_extra_args_raise_a_typed_error(clean_strata_env, value):
    """Unbalanced quoting is a config error, not a bare ValueError from shlex."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    clean_strata_env.setenv("CARETAKER_STRATA_EXTRA_ARGS", value)
    calls, _ = _capture_spawn(clean_strata_env)

    with pytest.raises(StrataConfigError, match="CARETAKER_STRATA_EXTRA_ARGS"):
        await StrataServerProcess().start()
    assert calls == []


@pytest.mark.parametrize("value", ["0", "-2", "abc", "1.5"])
async def test_invalid_parallel_raises_a_typed_error_and_never_spawns(
    clean_strata_env, value
):
    """Only a positive integer slot count is accepted; anything else fails early."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    clean_strata_env.setenv("CARETAKER_STRATA_PARALLEL", value)
    calls, _ = _capture_spawn(clean_strata_env)

    with pytest.raises(StrataConfigError, match="CARETAKER_STRATA_PARALLEL"):
        await StrataServerProcess().start()
    assert calls == []


async def test_ready_file_is_handed_to_the_engine(clean_strata_env, tmp_path):
    """The probe is only meaningful if the engine is told where to write the file."""
    ready = tmp_path / "strata.ready.json"
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", str(ready))
    calls, _ = _capture_spawn(clean_strata_env)

    await StrataServerProcess().start()

    argv = list(calls[0][0])
    assert argv[argv.index("--ready-file") + 1] == str(ready)
    assert argv[: argv.index("--ready-file")] == DEFAULT_ARGV


async def test_missing_profile_raises_a_typed_error_and_never_spawns(clean_strata_env):
    """``--profile`` is mandatory, so a missing one fails before anything is spawned."""
    calls, _ = _capture_spawn(clean_strata_env)

    with pytest.raises(StrataConfigError, match="CARETAKER_STRATA_PROFILE is required"):
        await StrataServerProcess().start()

    assert calls == []
    assert isinstance(StrataConfigError("x"), ValueError)


async def test_blank_profile_is_treated_as_missing(clean_strata_env):
    """A whitespace-only value is not a profile path."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "   ")
    calls, _ = _capture_spawn(clean_strata_env)

    with pytest.raises(StrataConfigError):
        await StrataServerProcess().start()
    assert calls == []


def test_a_per_start_profile_override_wins_over_the_env_profile(clean_strata_env):
    """Per-model config: only the profile differs per start, so only it is overridable.

    The rest of the argv stays the process-global env contract — host/port bind
    one engine at a time, ``engine`` lives inside the profile, and ``parallel``
    is a capacity choice, not a model property.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/OTHER.json")
    override = "/var/lib/caretaker/strata/qwen4-gguf.profile.json"

    argv = StrataServerProcess(profile=override).build_argv()

    expected = list(DEFAULT_ARGV)
    expected[expected.index("--profile") + 1] = override
    assert argv == expected


async def test_a_per_start_profile_override_reaches_the_spawned_argv(clean_strata_env):
    """The dry run and the real launch must resolve the same profile."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/OTHER.json")
    override = "/var/lib/caretaker/strata/qwen4-gguf.profile.json"
    calls, _ = _capture_spawn(clean_strata_env)

    await StrataServerProcess(profile=override).start()

    assert len(calls) == 1
    argv = list(calls[0][0])
    expected = list(DEFAULT_ARGV)
    expected[expected.index("--profile") + 1] = override
    assert argv == expected


async def test_a_blank_profile_override_falls_back_to_the_env(clean_strata_env):
    """Whitespace is "unset" for the override too: it must never reach the argv."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    calls, _ = _capture_spawn(clean_strata_env)

    await StrataServerProcess(profile="   ").start()

    assert list(calls[0][0]) == DEFAULT_ARGV


async def test_a_missing_profile_names_both_the_argument_and_the_env(
    clean_strata_env,
):
    """No override and no env is the same typed error, now naming both routes."""
    calls, _ = _capture_spawn(clean_strata_env)

    with pytest.raises(StrataConfigError, match="CARETAKER_STRATA_PROFILE is required") as excinfo:
        await StrataServerProcess(profile=None).start()

    message = str(excinfo.value)
    assert "profile=" in message, "the per-start route must be named in the error"
    assert calls == []


async def test_blank_overrides_fall_back_to_the_documented_defaults(clean_strata_env):
    """Whitespace is "unset": a blank BIN/HOST/ENGINE must not reach the argv."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    for name in ("CARETAKER_STRATA_BIN", "CARETAKER_STRATA_HOST", "CARETAKER_STRATA_ENGINE"):
        clean_strata_env.setenv(name, "   ")
    calls, _ = _capture_spawn(clean_strata_env)

    await StrataServerProcess().start()

    assert list(calls[0][0]) == DEFAULT_ARGV


async def test_unknown_engine_is_rejected_before_spawning(clean_strata_env):
    """``--engine`` is a closed enum: the measured CLI takes ``strata`` or ``mock``.

    Anything else is rejected by ``strata serve`` itself *after* the spawn, so a
    consumer would unload its own engine, launch, and then wait out its whole
    wake budget for an engine that cannot start. The value has no separate
    meaning to caretaker, so it belongs in the same pre-spawn validation the dry
    run and ``start()`` share — both must refuse it without spawning.

    Measured: ``strata serve --help`` prints ``--engine {strata,mock}``.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    clean_strata_env.setenv("CARETAKER_STRATA_ENGINE", "bogus")
    calls, _ = _capture_spawn(clean_strata_env)

    with pytest.raises(StrataConfigError, match="CARETAKER_STRATA_ENGINE"):
        StrataServerProcess().build_argv()
    assert calls == [], "a preflight never spawns"

    with pytest.raises(StrataConfigError, match="CARETAKER_STRATA_ENGINE"):
        await StrataServerProcess().start()
    assert calls == [], "the launch path must refuse the same value before spawning"


@pytest.mark.parametrize("port", ["eighty eighty", "0", "70000"])
async def test_invalid_port_raises_a_typed_error_and_never_spawns(clean_strata_env, port):
    """An override is validated, not interpolated blindly into the argv."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    clean_strata_env.setenv("CARETAKER_STRATA_PORT", port)
    calls, _ = _capture_spawn(clean_strata_env)

    with pytest.raises(StrataConfigError, match="CARETAKER_STRATA_PORT"):
        await StrataServerProcess().start()
    assert calls == []


async def test_start_spawns_its_own_session_and_never_a_shell(clean_strata_env):
    """killpg only works on a group we own, and argv must stay a list."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    calls, _ = _capture_spawn(clean_strata_env)

    await StrataServerProcess().start()

    args, kwargs = calls[0]
    assert isinstance(args, tuple) and all(isinstance(part, str) for part in args)
    assert kwargs["start_new_session"] is True
    # PIPE, not DEVNULL: a refused start explains itself on the child's own
    # streams (issue #41), so both must be readable.
    assert kwargs["stdout"] is asyncio.subprocess.PIPE
    assert kwargs["stderr"] is asyncio.subprocess.PIPE


# ---------------------------------------------------------------- 2. readiness
# The measured ready-file payload (issue #36). ``api_state`` and
# ``model_state`` are separate on purpose: the HTTP layer binds its port long
# before the model finishes loading, so "the file exists" proves nothing.
READY_PAYLOAD = {
    "api_state": "ready",
    "api_url": "http://127.0.0.1:11460",
    "bound_host": "127.0.0.1",
    "bound_port": 11460,
    "model_state": "ready",
    "pid": 3188335,
    "schema_version": 1,
    "instance_id": "0b6f0c1e-6c2a-4b7f-9a11-2f0a3d5c7e91",
    "model_id": "qwen4-35b-a3b-compact",
    "created_at": 1765111111.5,
}


def _write_ready_file(tmp_path, payload: object) -> str:
    """Write a ready file and return the value the env contract should hold."""
    path = tmp_path / "strata.ready.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


async def test_ready_file_with_both_states_ready_is_ready_without_any_http(
    clean_strata_env, tmp_path
):
    """Both layers ready is the only ready state, and it costs no HTTP call."""
    clean_strata_env.setenv(
        "CARETAKER_STRATA_READY_FILE", _write_ready_file(tmp_path, READY_PAYLOAD)
    )
    probes = _fake_http(clean_strata_env, lambda request: httpx.Response(200))

    process = StrataServerProcess()
    process._proc = _FakeChild()      # the child whose engine wrote this file

    assert await process.health_ok() is True
    assert probes == []


async def test_a_fresh_adapter_does_not_trust_a_ready_file_it_did_not_earn(
    clean_strata_env, tmp_path
):
    """A "ready" file left by a killed engine must not vouch for the next adapter.

    A fresh instance has ``_proc is None`` and ``_engine_down is False``, so the
    payload alone would be the verdict — and a consumer's ``ensure`` would take its
    idempotent fast path and never start an engine. With no handle, readiness is the
    live probe, which a leftover file cannot imitate.
    """
    clean_strata_env.setenv(
        "CARETAKER_STRATA_READY_FILE", _write_ready_file(tmp_path, READY_PAYLOAD)
    )
    probes = _fake_http(
        clean_strata_env,
        lambda request: (_ for _ in ()).throw(httpx.ConnectError("connection refused")),
    )

    assert await StrataServerProcess().health_ok() is False
    assert probes == ["/v1/models"], "the live probe decides, not the leftover file"


async def test_a_ready_file_is_authoritative_for_an_engine_that_has_a_handle(
    clean_strata_env, tmp_path
):
    """The mirror case: a tracked live child makes the file authoritative, no HTTP."""
    clean_strata_env.setenv(
        "CARETAKER_STRATA_READY_FILE", _write_ready_file(tmp_path, READY_PAYLOAD)
    )
    probes = _fake_http(clean_strata_env, lambda request: httpx.Response(200))

    process = StrataServerProcess()
    process._proc = _FakeChild()

    assert await process.health_ok() is True
    assert probes == []


async def test_ready_file_with_the_model_still_loading_is_not_ready(
    clean_strata_env, tmp_path
):
    """The case that matters: API layer up, model loading ⇒ NOT ready.

    Treating the file's mere existence as readiness would report ready here and
    let ``ensure`` hand traffic to an engine that cannot serve it yet.
    """
    payload = {**READY_PAYLOAD, "model_state": "loading"}
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", _write_ready_file(tmp_path, payload))
    probes = _fake_http(clean_strata_env, lambda request: httpx.Response(200))

    process = StrataServerProcess()
    process._proc = _FakeChild()

    assert await process.health_ok() is False
    assert probes == [], "a configured ready file must answer, not be raced by HTTP"


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"api_state": "ready", "model_state": "loading"}, id="model-loading"),
        pytest.param({"api_state": "starting", "model_state": "ready"}, id="api-starting"),
        pytest.param({"api_state": "ready"}, id="model-state-missing"),
        pytest.param({"model_state": "ready"}, id="api-state-missing"),
        pytest.param({"api_state": "ready", "model_state": "Ready"}, id="not-literal-ready"),
        pytest.param({"api_state": "ready", "model_state": None}, id="model-state-null"),
        pytest.param({}, id="empty-object"),
    ],
)
async def test_ready_file_without_both_states_ready_is_not_ready(
    clean_strata_env, tmp_path, payload
):
    """Unknown is not ready: a missing or differently-spelled state is a No."""
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", _write_ready_file(tmp_path, payload))
    probes = _fake_http(clean_strata_env, lambda request: httpx.Response(200))

    process = StrataServerProcess()
    process._proc = _FakeChild()

    assert await process.health_ok() is False
    assert probes == []


@pytest.mark.parametrize("raw", ["", "   ", "{not json", "[]", "null", '"ready"'])
async def test_unparseable_ready_file_is_not_ready_and_never_raises(
    clean_strata_env, tmp_path, raw
):
    """A probe returns False; a half-written file must not blow up ``ensure``."""
    path = tmp_path / "strata.ready.json"
    path.write_text(raw, encoding="utf-8")
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", str(path))

    process = StrataServerProcess()
    process._proc = _FakeChild()

    assert await process.health_ok() is False


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param("[" * 200_000 + "]" * 200_000, id="nested-past-the-recursion-limit"),
        pytest.param(b"\xff\xfe\x00ready", id="invalid-utf8"),
    ],
)
async def test_a_ready_file_that_cannot_be_decoded_is_not_ready(
    clean_strata_env, tmp_path, raw
):
    """The parse is part of the probe: a decode failure is a No, not an exception.

    ``json.loads`` raises ``RecursionError`` (a ``RuntimeError``) on a payload
    nested past the recursion limit; the old ``(OSError, ValueError)`` tuple let it
    escape ``health_ok()``. Invalid UTF-8 (``UnicodeDecodeError``) is the same
    class of failure and is pinned here next to it: whatever the file holds, a
    probe answers "not ready".
    """
    path = tmp_path / "strata.ready.json"
    path.write_bytes(raw if isinstance(raw, bytes) else raw.encode())
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", str(path))

    process = StrataServerProcess()
    process._proc = _FakeChild()

    assert await process.health_ok() is False


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(PermissionError(13, "Permission denied"), id="permission-denied"),
        pytest.param(IsADirectoryError(21, "Is a directory"), id="path-is-a-directory"),
        pytest.param(MemoryError(), id="file-too-large-to-read"),
    ],
)
async def test_a_ready_file_that_cannot_be_read_is_not_ready(
    clean_strata_env, tmp_path, monkeypatch, failure
):
    """The read side of the same class: exhausted memory and a bad path are a No."""
    path = tmp_path / "strata.ready.json"
    path.write_text(json.dumps(READY_PAYLOAD), encoding="utf-8")
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", str(path))

    def read_text(self, *args, **kwargs):
        raise failure

    monkeypatch.setattr(Path, "read_text", read_text)

    process = StrataServerProcess()
    process._proc = _FakeChild()

    assert await process.health_ok() is False


@pytest.mark.parametrize(
    "stop",
    [
        pytest.param(KeyboardInterrupt(), id="keyboard-interrupt"),
        pytest.param(SystemExit(1), id="system-exit"),
        pytest.param(asyncio.CancelledError(), id="cancelled"),
    ],
)
async def test_the_ready_file_probe_lets_base_exceptions_propagate(
    clean_strata_env, tmp_path, monkeypatch, stop
):
    """The probe's boundary is ``Exception``, never ``BaseException``.

    Swallowing these would turn a cancelled task into a "not ready" answer and
    hide a Ctrl-C: cancellation and shutdown must reach the caller untouched.
    """
    path = tmp_path / "strata.ready.json"
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", str(path))

    def read_text(self, *args, **kwargs):
        raise stop

    monkeypatch.setattr(Path, "read_text", read_text)

    process = StrataServerProcess()
    process._proc = _FakeChild()

    with pytest.raises(type(stop)):
        await process.health_ok()


async def test_missing_ready_file_is_not_ready_and_uses_no_http(clean_strata_env, tmp_path):
    """Configured but not written yet means "not started", not "probing elsewhere"."""
    clean_strata_env.setenv(
        "CARETAKER_STRATA_READY_FILE", str(tmp_path / "absent" / "ready.json")
    )
    probes = _fake_http(clean_strata_env, lambda request: httpx.Response(200))

    process = StrataServerProcess()
    process._proc = _FakeChild()

    assert await process.health_ok() is False
    assert probes == []


async def test_no_ready_file_configured_probes_models_and_never_health(clean_strata_env):
    """With no ready file the HTTP probe is the fallback: Strata has no ``/health``."""
    probes = _fake_http(
        clean_strata_env,
        lambda request: httpx.Response(200, json={"object": "list"}, headers=JSON),
    )

    assert await StrataServerProcess().health_ok() is True
    assert probes == ["/v1/models"]
    assert "/health" not in probes


@pytest.mark.parametrize("status", [204, 401, 503])
async def test_non_200_is_not_ready(clean_strata_env, status):
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    _fake_http(clean_strata_env, lambda request: httpx.Response(status))

    assert await StrataServerProcess().health_ok() is False


async def test_connection_error_is_not_ready(clean_strata_env):
    """A refused port is an outage, not an exception leaking into the caller."""
    clean_strata_env.setenv("CARETAKER_STRATA_URL", "http://127.0.0.1:11460")
    probes = _fake_http(
        clean_strata_env,
        lambda request: (_ for _ in ()).throw(httpx.ConnectError("connection refused")),
    )

    assert await StrataServerProcess().health_ok() is False
    assert probes == ["/v1/models"]


async def test_a_probe_endpoint_that_cannot_be_resolved_is_not_ready(clean_strata_env):
    """Resolving the endpoint is inside the probe guard: bad config is a No too."""
    clean_strata_env.setenv("CARETAKER_STRATA_PORT", "soon")
    probes = _fake_http(clean_strata_env, lambda request: httpx.Response(200))

    assert await StrataServerProcess().health_ok() is False
    assert probes == [], "an unusable endpoint must not send a request"


async def test_endpoint_derives_from_host_and_port_when_no_url_is_set(clean_strata_env):
    """The env contract's host/port are what the probe targets by default."""
    clean_strata_env.setenv("CARETAKER_STRATA_HOST", "192.0.2.10")
    clean_strata_env.setenv("CARETAKER_STRATA_PORT", "11500")
    seen: list[str] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200)

    _fake_http(clean_strata_env, record)

    assert await StrataServerProcess().health_ok() is True
    assert seen == ["http://192.0.2.10:11500/v1/models"]


async def test_explicit_url_overrides_the_env_contract(clean_strata_env):
    """An injected endpoint (``Caretaker.server_url``) stays authoritative."""
    clean_strata_env.setenv("CARETAKER_STRATA_URL", "http://127.0.0.1:11460")
    seen: list[str] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200)

    _fake_http(clean_strata_env, record)

    assert await StrataServerProcess().health_ok("http://192.0.2.20:9999") is True
    assert seen == ["http://192.0.2.20:9999/v1/models"]


async def test_a_tracked_child_that_exited_is_never_ready(
    clean_strata_env, tmp_path
):
    """A dead engine can leave a "ready" file behind; the tracked exit wins.

    This is the stale-readiness case: SIGKILL the group and the file still says
    both states are ready, so the probe must consult the child it owns.
    """
    clean_strata_env.setenv(
        "CARETAKER_STRATA_READY_FILE", _write_ready_file(tmp_path, READY_PAYLOAD)
    )
    probes = _fake_http(clean_strata_env, lambda request: httpx.Response(200))

    process = StrataServerProcess()
    process._proc = _FakeChild(returncode=-signal.SIGKILL)

    assert await process.health_ok() is False
    assert probes == [], "a departed child is not ready, with or without a probe"


async def test_a_tracked_child_that_exited_is_not_ready_on_the_http_path(clean_strata_env):
    """Same rule without a ready file: a 200 from a stale listener cannot win."""
    probes = _fake_http(
        clean_strata_env,
        lambda request: httpx.Response(200, json={"object": "list"}, headers=JSON),
    )

    process = StrataServerProcess()
    process._proc = _FakeChild(returncode=1)

    assert await process.health_ok() is False
    assert probes == []


async def test_a_probe_overtaken_by_a_stop_is_not_ready(clean_strata_env, monkeypatch):
    """A 200 that arrives after the engine is gone must not report it as ready."""
    gate = asyncio.Event()
    transport = _GatedTransport(gate, httpx.Response(200, json={"object": "list"}))
    monkeypatch.setattr(
        manager_strata.httpx,
        "AsyncClient",
        lambda **kwargs: _REAL_ASYNC_CLIENT(transport=transport, **kwargs),
    )
    child = _StubbornChild()
    _record_signals(monkeypatch, child, release_on={signal.SIGTERM})

    process = StrataServerProcess()
    process._proc = child
    probe = asyncio.create_task(process.health_ok())
    for _ in range(20):
        await asyncio.sleep(0)
        if transport.requests:
            break

    await process.stop()             # completes while the probe is in flight
    gate.set()

    assert await probe is False, "the response describes an engine that is gone"


async def test_a_probe_overtaken_by_a_stop_and_restart_is_not_ready(
    clean_strata_env, monkeypatch
):
    """A buffered 200 from engine A must not report its replacement B as ready.

    The stop() above is caught by the re-check because it leaves nothing tracked
    and marks the adapter down. This is the harder shape: the probe starts
    against A, A is stopped, B is started, and only then does A's response
    arrive. The tracked child (B) is alive and ``_engine_down`` is clear, so the
    process/down re-check alone cannot tell that the 200 belongs to a generation
    that is gone.
    """
    gate = asyncio.Event()
    transport = _GatedTransport(gate, httpx.Response(200, json={"object": "list"}))
    monkeypatch.setattr(
        manager_strata.httpx,
        "AsyncClient",
        lambda **kwargs: _REAL_ASYNC_CLIENT(transport=transport, **kwargs),
    )
    old_child = _StubbornChild(pid=4242)
    _record_signals(monkeypatch, old_child, release_on={signal.SIGTERM})

    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    replacement = _FakeChild(pid=5252)
    calls, _ = _capture_spawn(clean_strata_env, replacement)

    process = StrataServerProcess()
    process._proc = old_child
    probe = asyncio.create_task(process.health_ok())
    for _ in range(20):
        await asyncio.sleep(0)
        if transport.requests:
            break
    assert transport.requests, "the probe must be in flight before the restart"

    await process.stop()             # engine A is gone ...
    await process.start()            # ... and B is up, still loading
    assert len(calls) == 1
    assert process._proc is replacement
    assert replacement.returncode is None

    gate.set()
    assert await probe is False, "the buffered 200 came from the stopped engine"


async def test_a_probe_overtaken_by_a_child_crash_is_not_ready(
    clean_strata_env, monkeypatch
):
    """A crash needs no start/stop: the generation is unchanged, the exit is not.

    Kept separate from the restart race so the process/exit re-check stays pinned
    on its own — the generation counter must not be the only guard.
    """
    gate = asyncio.Event()
    transport = _GatedTransport(gate, httpx.Response(200, json={"object": "list"}))
    monkeypatch.setattr(
        manager_strata.httpx,
        "AsyncClient",
        lambda **kwargs: _REAL_ASYNC_CLIENT(transport=transport, **kwargs),
    )

    child = _FakeChild()
    process = StrataServerProcess()
    process._proc = child
    probe = asyncio.create_task(process.health_ok())
    for _ in range(20):
        await asyncio.sleep(0)
        if transport.requests:
            break
    assert transport.requests

    child.returncode = 1             # the tracked engine died mid-probe
    gate.set()

    assert await probe is False, "a 200 buffered before the crash is stale"


async def test_ready_file_path_that_cannot_be_expanded_is_not_ready(clean_strata_env):
    """``~missing-user/...`` raises RuntimeError from expanduser; a probe must not."""
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", "~no-such-user-zz/ready.json")

    process = StrataServerProcess()
    process._proc = _FakeChild()

    assert await process.health_ok() is False


async def test_an_unexpandable_ready_file_path_blocks_the_start(clean_strata_env):
    """The same unresolvable path must fail the strict cleanup, not silently pass."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", "~no-such-user-zz/ready.json")
    calls, _ = _capture_spawn(clean_strata_env)

    with pytest.raises(StrataConfigError, match="ready file"):
        await StrataServerProcess().start()
    assert calls == []


async def test_ipv6_host_still_produces_a_valid_probe_url(clean_strata_env):
    """``::1`` needs brackets: ``http://::1:11460`` is an invalid URL."""
    clean_strata_env.setenv("CARETAKER_STRATA_HOST", "::1")
    seen: list[str] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200)

    _fake_http(clean_strata_env, record)

    assert await StrataServerProcess().health_ok() is True
    assert seen == ["http://[::1]:11460/v1/models"]


# --------------------------------------------------------------------- 3. stop
async def test_stop_drains_then_kills_only_after_the_budget(
    clean_strata_env, caplog, monkeypatch
):
    """A child that ignores SIGTERM gets the full budget before SIGKILL.

    The budget is shortened to 0.2 s here; the assertion is the order and the
    elapsed time, not the number.
    """
    budget = 0.2
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", str(budget))
    child = _StubbornChild()
    recorder = _record_signals(monkeypatch, child, release_on={signal.SIGKILL})

    process = StrataServerProcess()
    process._proc = child

    started = time.monotonic()
    with caplog.at_level(logging.INFO, logger="caretaker.manager_strata"):
        await process.stop()
    elapsed = time.monotonic() - started

    assert [sig for _, sig, _ in recorder.signals] == [signal.SIGTERM, signal.SIGKILL]
    # The known group id (the child's pid, via start_new_session) is what gets
    # signalled — never a getpgid() lookup that dies with the leader.
    assert [pgid for pgid, _, _ in recorder.signals] == [child.pid, child.pid]
    term_at, kill_at = recorder.signals[0][2], recorder.signals[1][2]
    assert kill_at - term_at >= budget, "SIGKILL arrived before the drain budget expired"
    assert elapsed >= budget
    assert elapsed < budget + 5.0, "stop() did not return promptly after SIGKILL"
    assert process._proc is None
    assert "SIGTERM" in caplog.text
    assert "SIGKILL" in caplog.text


async def test_stop_is_clean_when_sigterm_is_honored(clean_strata_env, caplog, monkeypatch):
    """A cooperating engine (Strata's own drain) is never SIGKILLed."""
    child = _StubbornChild()
    recorder = _record_signals(monkeypatch, child, release_on={signal.SIGTERM})

    process = StrataServerProcess()
    process._proc = child

    with caplog.at_level(logging.INFO, logger="caretaker.manager_strata"):
        await process.stop()

    assert [sig for _, sig, _ in recorder.signals] == [signal.SIGTERM]
    assert "SIGKILL" not in caplog.text
    assert process._proc is None


async def test_stop_sweeps_workers_that_outlive_a_cooperating_leader(
    clean_strata_env, caplog, monkeypatch
):
    """A leader that exits on SIGTERM is not an exited engine: sweep its group.

    Reproduced shape: the leader exits promptly while a worker stays in the
    session/group, so ``proc.wait()`` returns and only the group tells the truth.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", "0.3")
    monkeypatch.setattr(manager_strata, "GROUP_POLL_INTERVAL", 0.01)
    child = _StubbornChild()
    recorder = _record_signals(
        monkeypatch, child, release_on={signal.SIGTERM}, group_alive=True
    )

    process = StrataServerProcess()
    process._proc = child

    with caplog.at_level(logging.INFO, logger="caretaker.manager_strata"):
        await process.stop()

    # Phase 1 SIGNTERM to the leader, then the sweep's SIGTERM and SIGKILL.
    assert [sig for _, sig, _ in recorder.signals] == [
        signal.SIGTERM,
        signal.SIGTERM,
        signal.SIGKILL,
    ]
    assert recorder.probes, "the sweep must check whether the group is gone"
    assert recorder.group_alive is False
    assert process._proc is None
    assert "outlived its leader" in caplog.text


async def test_sweep_stops_when_the_remainder_drains_on_sigterm(
    clean_strata_env, caplog, monkeypatch
):
    """Workers that exit on the sweep's SIGTERM are never SIGKILLed."""
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", "1.0")
    monkeypatch.setattr(manager_strata, "GROUP_POLL_INTERVAL", 0.01)
    child = _FakeChild(returncode=0)
    recorder = _record_signals(
        monkeypatch,
        child,  # type: ignore[arg-type]
        release_on=set(),
        group_alive=True,
        group_dies_on={signal.SIGTERM},
    )

    process = StrataServerProcess()
    process._proc = child

    with caplog.at_level(logging.INFO, logger="caretaker.manager_strata"):
        await process.stop()

    assert [sig for _, sig, _ in recorder.signals] == [signal.SIGTERM]
    assert recorder.group_alive is False
    assert process._proc is None
    assert "exited on SIGTERM" in caplog.text


async def test_sweep_gives_surviving_workers_what_is_left_of_the_budget(
    clean_strata_env, monkeypatch
):
    """A leader that leaves in 100 ms must not shorten its workers' drain.

    Budget 0.6 s, the worker needs 0.25 s: the sweep has to wait that out and
    must not escalate. A fixed short grace would kill a healthy drain here.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", "0.6")
    monkeypatch.setattr(manager_strata, "GROUP_POLL_INTERVAL", 0.01)
    child = _StubbornChild()
    recorder = _record_signals(
        monkeypatch,
        child,
        release_on={signal.SIGTERM},
        group_alive=True,
        group_dies_on=set(),            # nothing kills it: it drains on its own
        group_drains_after=0.25,
    )

    process = StrataServerProcess()
    process._proc = child

    started = time.monotonic()
    await process.stop()
    elapsed = time.monotonic() - started

    assert [sig for _, sig, _ in recorder.signals] == [signal.SIGTERM, signal.SIGTERM]
    assert elapsed >= 0.25, "the sweep must wait for the worker to drain"
    assert process._proc is None


async def test_sweep_escalates_only_when_the_shared_budget_is_spent(
    clean_strata_env, monkeypatch
):
    """A worker that never drains is killed at the group deadline, not earlier or later.

    With the old fixed 5 s sweep grace this takes ~5 s; the assertion below
    fails on anything that does not use the remaining group budget.
    """
    budget = 0.3
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", str(budget))
    monkeypatch.setattr(manager_strata, "GROUP_POLL_INTERVAL", 0.01)
    child = _StubbornChild()
    recorder = _record_signals(
        monkeypatch,
        child,
        release_on={signal.SIGTERM},
        group_alive=True,               # the worker never leaves
    )

    process = StrataServerProcess()
    process._proc = child

    started = time.monotonic()
    await process.stop()
    elapsed = time.monotonic() - started

    assert [sig for _, sig, _ in recorder.signals] == [
        signal.SIGTERM,
        signal.SIGTERM,
        signal.SIGKILL,
    ]
    kill_at = recorder.signals[-1][2]
    assert kill_at - started >= budget * 0.9, "the sweep escalated before the budget"
    assert elapsed < budget + 2.0, "the sweep invented a longer grace than the budget"
    assert recorder.group_alive is False


async def test_a_second_start_is_refused_while_the_first_is_alive(
    clean_strata_env, tmp_path
):
    """Overwriting the handle would orphan the group; the start must be refused."""
    ready = tmp_path / "strata.ready.json"
    ready.write_text(json.dumps(READY_PAYLOAD), encoding="utf-8")
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", str(ready))
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    calls, _ = _capture_spawn(clean_strata_env)

    process = StrataServerProcess()
    first = _FakeChild(pid=5100)                 # alive: returncode is None
    process._proc = first

    with pytest.raises(StrataAlreadyRunningError, match="still tracked"):
        await process.start()

    assert calls == [], "a refused start must not spawn"
    assert process._proc is first, "the running handle must survive the refusal"
    assert ready.exists(), "a refused start must not touch the running engine's files"


async def test_a_second_start_is_refused_while_workers_of_an_exited_leader_live(
    clean_strata_env, monkeypatch
):
    """An exited leader is not an exited group: its workers still cannot be overwritten."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    calls, _ = _capture_spawn(clean_strata_env)
    process = StrataServerProcess()
    first = _FakeChild(pid=5101, returncode=0)
    process._proc = first
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: None)   # group still alive
    monkeypatch.setattr(os, "kill", lambda pid, sig: (_ for _ in ()).throw(ProcessLookupError()))

    with pytest.raises(StrataAlreadyRunningError, match="still tracked"):
        await process.start()

    assert calls == []
    assert process._proc is first


async def test_a_recycled_group_does_not_block_a_start(clean_strata_env, monkeypatch):
    """A stranger's group behind our old pid is not "still tracked" of ours."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    calls, spawned = _capture_spawn(clean_strata_env)
    process = StrataServerProcess()
    process._proc = _FakeChild(pid=5103, returncode=1)

    monkeypatch.setattr(os, "killpg", lambda pgid, sig: None)   # a group exists
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)      # a live stranger holds the pid

    await process.start()

    assert len(calls) == 1
    assert process._proc is spawned


async def test_a_second_start_is_allowed_once_the_group_is_gone(
    clean_strata_env, monkeypatch
):
    """A crashed leader whose group is empty leaks nothing: a restart may proceed."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    calls, spawned = _capture_spawn(clean_strata_env)
    process = StrataServerProcess()
    process._proc = _FakeChild(pid=5102, returncode=1)

    def killpg(pgid: int, sig: int) -> None:
        raise ProcessLookupError("the group is empty")

    monkeypatch.setattr(os, "killpg", killpg)

    await process.start()

    assert len(calls) == 1
    assert process._proc is spawned


async def test_concurrent_starts_cannot_both_spawn(clean_strata_env, monkeypatch):
    """Spawn suspends: without a reservation both callers pass the guard and one
    handle is lost. The fake spawn here yields, which a synchronous one cannot."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    gate = asyncio.Event()
    calls: list[tuple] = []

    async def yielding_exec(*args, **kwargs):
        calls.append(args)
        await gate.wait()
        return _FakeChild(pid=6000)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", yielding_exec)

    process = StrataServerProcess()
    first = asyncio.create_task(process.start())
    for _ in range(20):
        await asyncio.sleep(0)
        if calls:
            break

    with pytest.raises(StrataAlreadyRunningError, match="in progress"):
        await process.start()

    gate.set()
    await first

    assert len(calls) == 1, "only one spawn may win the reservation"
    assert process._proc is not None and process._proc.pid == 6000
    assert process._launching is False


async def test_stop_is_refused_while_a_launch_is_in_flight(clean_strata_env, monkeypatch):
    """A stop during a suspended spawn would report success before anything runs."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    gate = asyncio.Event()
    calls: list[tuple] = []

    async def yielding_exec(*args, **kwargs):
        calls.append(args)
        await gate.wait()
        return _FakeChild(pid=6200)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", yielding_exec)
    process = StrataServerProcess()
    launch = asyncio.create_task(process.start())
    for _ in range(20):
        await asyncio.sleep(0)
        if calls:
            break

    with pytest.raises(StrataAlreadyRunningError, match="launch is in progress"):
        await process.stop()

    gate.set()
    await launch
    assert process._proc is not None and process._proc.pid == 6200


async def test_a_cancelled_launch_retains_a_child_it_already_spawned(
    clean_strata_env, monkeypatch
):
    """A cancellation must not lose a child that already exists.

    ``create_subprocess_exec`` is shielded: asyncio's own cancellation cleanup
    SIGKILLs the direct child only, so a supervisor that had already forked
    workers would leave them in a group no handle can reach. The spawn is
    awaited to its result, the handle is adopted (the engine stays down — this
    start never returned), a second start is refused while the group is tracked
    and ``stop()`` can still sweep it.

    The fake creates its child before the cancellation and returns it only
    afterwards, so the whole window the shield exists for is exercised; the old
    fake suspended before creating anything and could not see this.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    gate = asyncio.Event()
    child = _FakeChild(pid=6300)
    calls: list[tuple] = []

    async def spawning_exec(*args, **kwargs):
        calls.append(args)             # the child exists from this point on
        await gate.wait()
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawning_exec)
    recorder = _record_signals(monkeypatch, child, release_on={signal.SIGTERM})

    process = StrataServerProcess()
    launch = asyncio.create_task(process.start())
    for _ in range(20):
        await asyncio.sleep(0)
        if calls:
            break
    assert calls, "the spawn must be in flight before the cancellation"

    launch.cancel()
    await asyncio.sleep(0)             # deliver the cancellation, not the result
    launch.cancel()                    # a second cancel must keep the handle too
    await asyncio.sleep(0)
    gate.set()

    with pytest.raises(asyncio.CancelledError):
        await launch

    assert process._launching is False, "the reservation is released, not stuck"
    assert process._proc is child, "a spawned child must never become untracked"
    assert process._engine_down is True, "a cancelled start vouches for nothing"
    assert await process.health_ok() is False, "a cancelled launch is never ready"
    with pytest.raises(StrataAlreadyRunningError, match="still tracked"):
        await process.start()

    await process.stop()               # the retained handle is what allows this
    assert process._proc is None
    assert process._engine_down is True
    assert [sig for _, sig, _ in recorder.signals] == [signal.SIGTERM]


async def test_a_cancelled_launch_without_a_child_stays_startable(
    clean_strata_env, monkeypatch
):
    """When the spawn produced no child there is nothing to adopt, and nothing leaks."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    gate = asyncio.Event()
    calls: list[tuple] = []
    child = _FakeChild(pid=6301)

    async def failing_then_ok_exec(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            await gate.wait()
            raise OSError("exec failed")
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", failing_then_ok_exec)
    process = StrataServerProcess()
    launch = asyncio.create_task(process.start())
    for _ in range(20):
        await asyncio.sleep(0)
        if calls:
            break
    assert calls, "the launch must be suspended in the spawn"

    launch.cancel()
    await asyncio.sleep(0)
    gate.set()

    with pytest.raises(asyncio.CancelledError):
        await launch

    assert process._launching is False, "the reservation is released, not stuck"
    assert process._proc is None, "no child was produced, so no handle is adopted"
    assert process._engine_down is True
    assert await process.health_ok() is False, "a cancelled launch is never ready"

    await process.start()              # the next launch is not blocked by this one
    assert process._proc is child
    assert process._engine_down is False, "only a landed spawn clears the down state"


async def test_the_spawn_settler_does_not_spin_on_a_cancelled_spawn(clean_strata_env):
    """Loop teardown cancels the spawn task itself; re-awaiting it would spin forever."""
    async def never_finishes() -> None:
        await asyncio.sleep(3600)

    spawn = asyncio.create_task(never_finishes())
    spawn.cancel()
    await asyncio.sleep(0)

    assert await StrataServerProcess._spawned_handle(spawn) is None


async def test_start_is_refused_while_a_stop_is_in_flight(clean_strata_env, monkeypatch):
    """A start during a drain must not install a handle the sweep would then clear."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", "5")
    child = _StubbornChild()
    recorder = _record_signals(monkeypatch, child, release_on=set())
    calls, _ = _capture_spawn(clean_strata_env)

    process = StrataServerProcess()
    process._proc = child
    stopping = asyncio.create_task(process.stop())
    for _ in range(20):
        await asyncio.sleep(0)
        if process._stopping and recorder.signals:
            break

    with pytest.raises(StrataAlreadyRunningError, match="stop is in progress"):
        await process.start()

    child.release()                     # let the drain finish
    await stopping

    assert calls == [], "no spawn may happen while the stop holds the lifecycle"
    assert process._proc is None
    assert process._engine_down is True


async def test_a_second_stop_is_refused_while_the_first_drains(clean_strata_env, monkeypatch):
    """One lifecycle operation at a time: a second stop cannot race the first."""
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", "5")
    child = _StubbornChild()
    recorder = _record_signals(monkeypatch, child, release_on=set())

    process = StrataServerProcess()
    process._proc = child
    first = asyncio.create_task(process.stop())
    for _ in range(20):
        await asyncio.sleep(0)
        if process._stopping and recorder.signals:
            break

    with pytest.raises(StrataAlreadyRunningError, match="stop is already in progress"):
        await process.stop()

    child.release()
    await first
    assert process._proc is None


async def test_a_cancelled_stop_leaves_the_engine_down_and_retryable(
    clean_strata_env, tmp_path, monkeypatch
):
    """A drain that cannot be undone is down, and the handle makes it retryable.

    Cancelling the stop task after SIGTERM must not resurrect readiness: the
    signal is out and the engine is seconds from gone, whatever its unchanged
    ready file says. The handle has to survive so a second ``stop()`` can finish
    the bookkeeping the cancelled one abandoned.
    """
    ready = tmp_path / "strata.ready.json"
    ready.write_text(json.dumps(READY_PAYLOAD), encoding="utf-8")
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", str(ready))
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", "5")
    child = _StubbornChild()
    recorder = _record_signals(monkeypatch, child, release_on=set())

    process = StrataServerProcess()
    process._proc = child
    assert await process.health_ok() is True, "the engine is ready before the stop"

    stopping = asyncio.create_task(process.stop())
    for _ in range(20):
        await asyncio.sleep(0)
        if process._stopping and recorder.signals:
            break
    assert [sig for _, sig, _ in recorder.signals] == [signal.SIGTERM], (
        "the cancellation must land after SIGTERM, during the drain"
    )

    stopping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopping

    assert process._stopping is False, "finally still releases the lifecycle lock"
    assert process._proc is child, "the handle must survive so stop() can be retried"
    assert await process.health_ok() is False, (
        "the SIGTERM is out and cannot be undone: the engine is down"
    )

    child.release()                  # the abandoned drain finishes on its own
    await process.stop()             # the retry completes the bookkeeping

    assert process._proc is None
    assert process._engine_down is True
    assert [sig for _, sig, _ in recorder.signals] == [signal.SIGTERM, signal.SIGTERM]
    probes = _fake_http(clean_strata_env, lambda request: httpx.Response(200))
    assert await process.health_ok() is False
    assert probes == []
    assert not ready.exists(), "the retry removes the ready file it owns"


async def test_a_probe_during_the_drain_is_never_ready(
    clean_strata_env, tmp_path, monkeypatch
):
    """A draining engine is not one this adapter can vouch for.

    The tracked child is still alive while ``stop()`` drains, so neither the
    down state nor the exit check can see it, and the ready file still says both
    states are ready. A consumer that asks during the drain must not be told
    "ready" and take its idempotent fast path while the engine is seconds from
    gone; after the stop it is down, so it stays not-ready.
    """
    ready = tmp_path / "strata.ready.json"
    ready.write_text(json.dumps(READY_PAYLOAD), encoding="utf-8")
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", str(ready))
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", "5")
    child = _StubbornChild()
    recorder = _record_signals(monkeypatch, child, release_on=set())

    process = StrataServerProcess()
    process._proc = child
    # The mirror: the same file and the same live child are ready with no stop.
    assert await process.health_ok() is True

    stopping = asyncio.create_task(process.stop())
    for _ in range(20):
        await asyncio.sleep(0)
        if process._stopping and recorder.signals:
            break
    assert process._stopping is True, "the drain must be in progress"
    assert process._proc is not None and process._proc.returncode is None

    assert await process.health_ok() is False, "a shutting-down engine is not ready"

    child.release()                 # let the drain finish
    await stopping

    assert await process.health_ok() is False, "a stopped engine is not ready either"


async def test_a_failed_restart_still_denies_readiness(
    clean_strata_env, tmp_path, monkeypatch
):
    """A dead leader plus a denied cleanup: the restart aborts and readiness stays No.

    Dropping the exited handle before the cleanup would leave a readable "ready"
    file with no child to contradict it — the adapter would report ready without
    anything running.
    """
    ready = tmp_path / "strata.ready.json"
    ready.write_text(json.dumps(READY_PAYLOAD), encoding="utf-8")
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", str(ready))
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    calls, _ = _capture_spawn(clean_strata_env)
    def killpg(pgid: int, sig: int) -> None:
        raise ProcessLookupError("the group is empty")   # nothing left of the old engine

    monkeypatch.setattr(os, "killpg", killpg)
    _deny_unlink(monkeypatch)

    process = StrataServerProcess()
    old = _FakeChild(pid=6100, returncode=0)
    process._proc = old

    with pytest.raises(StrataConfigError, match="ready file"):
        await process.start()

    assert calls == []
    assert process._proc is old, "the exited handle must survive a failed restart"
    assert await process.health_ok() is False


async def test_start_discards_a_previous_instances_ready_file(clean_strata_env, tmp_path):
    """A stale ready file reports the OLD instance; the replacement must not inherit it."""
    ready = tmp_path / "strata.ready.json"
    ready.write_text(json.dumps(READY_PAYLOAD), encoding="utf-8")
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", str(ready))
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    calls, _ = _capture_spawn(clean_strata_env)

    process = StrataServerProcess()
    await process.start()

    assert not ready.exists(), "the previous instance's readiness must not survive a start"
    assert len(calls) == 1
    # the freshly tracked (still loading) child is not ready, with no HTTP guess
    probes = _fake_http(clean_strata_env, lambda request: httpx.Response(200))
    assert await process.health_ok() is False
    assert probes == []


async def test_start_refuses_when_stale_readiness_cannot_be_removed(
    clean_strata_env, tmp_path, monkeypatch
):
    """A stale ready file that cannot be removed must block the start, not be inherited."""
    ready = tmp_path / "strata.ready.json"
    ready.write_text(json.dumps(READY_PAYLOAD), encoding="utf-8")
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", str(ready))
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    calls, _ = _capture_spawn(clean_strata_env)
    _deny_unlink(monkeypatch)

    process = StrataServerProcess()
    with pytest.raises(StrataConfigError, match="ready file"):
        await process.start()

    assert calls == [], "an engine must not start while stale readiness survives it"
    # The failed launch must not leave the stale file speaking as its readiness.
    probes = _fake_http(clean_strata_env, lambda request: httpx.Response(200))
    assert await process.health_ok() is False
    assert probes == []


async def test_stop_survives_a_denied_cleanup_and_still_denies_readiness(
    clean_strata_env, tmp_path, monkeypatch
):
    """A stop must not fail on cleanup, but the stale file must not resurrect readiness.

    The file stays readable JSON with both states "ready"; clearing ``_proc``
    without recording the stop would leave the probe reading it as ready.
    """
    ready = tmp_path / "strata.ready.json"
    ready.write_text(json.dumps(READY_PAYLOAD), encoding="utf-8")
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", str(ready))
    child = _StubbornChild()
    _record_signals(monkeypatch, child, release_on={signal.SIGTERM})
    _deny_unlink(monkeypatch)

    process = StrataServerProcess()
    process._proc = child

    with caplog_at_warning() as records:
        await process.stop()

    assert process._proc is None
    assert any("cannot remove ready file" in r.message for r in records)
    probes = _fake_http(clean_strata_env, lambda request: httpx.Response(200))
    assert await process.health_ok() is False, "a stopped engine is not ready"
    assert probes == []


async def test_a_restart_clears_the_down_state(clean_strata_env, tmp_path):
    """Readiness comes back only from a newly started instance and its own file."""
    ready = tmp_path / "strata.ready.json"
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", str(ready))
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    _capture_spawn(clean_strata_env)

    process = StrataServerProcess()
    process._engine_down = True
    await process.start()

    assert process._engine_down is False
    assert await process.health_ok() is False, "no file yet: still loading"
    ready.write_text(json.dumps(READY_PAYLOAD), encoding="utf-8")
    assert await process.health_ok() is True


@pytest.mark.parametrize("value", ["0", "nan", "soon"])
async def test_invalid_stop_budget_blocks_the_start(clean_strata_env, value):
    """An engine this adapter cannot stop must not be launched in the first place."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", value)
    calls, _ = _capture_spawn(clean_strata_env)

    with pytest.raises(StrataConfigError, match="CARETAKER_STRATA_STOP_TIMEOUT"):
        await StrataServerProcess().start()
    assert calls == []


@pytest.mark.parametrize("value", ["0", "-1", "abc"])
async def test_build_argv_rejects_a_stop_budget_start_would_refuse(clean_strata_env, value):
    """A dry run must refuse what ``start()`` refuses before it spawns.

    A consumer preflights the launch with ``build_argv()`` before it unloads the
    host's own engine, so a stop budget ``start()`` rejects must fail here and not
    after the unload.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", value)
    calls, _ = _capture_spawn(clean_strata_env)

    with pytest.raises(StrataConfigError, match="CARETAKER_STRATA_STOP_TIMEOUT"):
        StrataServerProcess().build_argv()
    assert calls == []


async def test_build_argv_rejects_an_unresolvable_ready_file(clean_strata_env):
    """The preflight covers the ready-file path ``start()`` expands to unlink it.

    ``expanduser`` raises for an unknown ``~user``, and ``start()`` hits that
    while removing the previous instance's ready file — its *first* pre-spawn
    step, but one that runs after a consumer already unloaded its own engine.
    A dry run that accepts a launch ``start()`` refuses is not a preflight, so
    the path must fail here, and neither entry point may spawn.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", "~no-such-user-zz/ready.json")
    calls, _ = _capture_spawn(clean_strata_env)

    with pytest.raises(StrataConfigError, match="ready file"):
        StrataServerProcess().build_argv()
    assert calls == [], "a preflight never spawns"

    with pytest.raises(StrataConfigError, match="ready file"):
        await StrataServerProcess().start()
    assert calls == [], "the launch path must refuse the same path before spawning"


async def test_stop_discards_the_ready_file_it_owns(clean_strata_env, tmp_path, monkeypatch):
    """After a clean stop the engine is gone, so its ready file must be gone too."""
    ready = tmp_path / "strata.ready.json"
    ready.write_text(json.dumps(READY_PAYLOAD), encoding="utf-8")
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", str(ready))
    child = _StubbornChild()
    _record_signals(monkeypatch, child, release_on={signal.SIGTERM})

    process = StrataServerProcess()
    process._proc = child
    await process.stop()

    assert not ready.exists()
    probes = _fake_http(clean_strata_env, lambda request: httpx.Response(503))
    assert await process.health_ok() is False
    assert probes == []


async def test_stop_sweeps_a_group_whose_leader_already_exited(
    clean_strata_env, caplog, monkeypatch
):
    """A crashed leader must not skip shutdown of the workers still holding resources."""
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", "0.3")
    monkeypatch.setattr(manager_strata, "GROUP_POLL_INTERVAL", 0.01)
    child = _FakeChild(returncode=1)  # the leader is already gone
    recorder = _record_signals(
        monkeypatch, child, release_on=set(), group_alive=True  # type: ignore[arg-type]
    )

    process = StrataServerProcess()
    process._proc = child

    with caplog.at_level(logging.INFO, logger="caretaker.manager_strata"):
        released = await process.stop()

    assert [sig for _, sig, _ in recorder.signals] == [signal.SIGTERM, signal.SIGKILL]
    assert process._proc is None
    assert released is True


@pytest.mark.parametrize(
    "holds_pid",
    [
        pytest.param(lambda pid, sig: None, id="same-uid"),
        pytest.param(
            lambda pid, sig: (_ for _ in ()).throw(PermissionError(1, "not permitted")),
            id="other-uid",
        ),
    ],
)
async def test_stop_does_not_signal_a_recycled_group(
    clean_strata_env, monkeypatch, holds_pid
):
    """A reaped leader's pid can come back as an unrelated session leader.

    Our group is gone by then; the live group behind the id is a stranger's. The
    sweep must recognise that — a live process now holds the pid (ours is reaped
    and a live group keeps its id reserved), which cannot be true of our own
    leftover workers — and must not SIGTERM/SIGKILL it, while the stop still
    completes.
    """
    child = _FakeChild(pid=4444, returncode=0)   # the leader was reaped
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", "0.3")
    signals: list[tuple[int, int]] = []

    def killpg(pgid: int, sig: int) -> None:
        if sig != 0:
            signals.append((pgid, sig))

    monkeypatch.setattr(os, "killpg", killpg)    # a group with that id exists
    monkeypatch.setattr(os, "kill", holds_pid)   # a live stranger holds the pid

    process = StrataServerProcess()
    process._proc = child

    with caplog_at_warning() as records:
        await process.stop()

    assert signals == [], "a recycled group must never be signalled"
    assert any("recycled" in r.message for r in records)
    assert process._proc is None
    assert process._engine_down is True


async def test_a_sweep_stops_waiting_when_the_group_id_is_recycled_mid_drain(
    clean_strata_env, monkeypatch
):
    """The id can be reused while the sweep polls; that must end the wait, not the stranger."""
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", "0.3")
    monkeypatch.setattr(manager_strata, "GROUP_POLL_INTERVAL", 0.01)
    child = _FakeChild(returncode=0)
    recorder = _record_signals(
        monkeypatch, child, release_on=set(), group_alive=True  # type: ignore[arg-type]
    )
    kill_calls: list[int] = []

    def kill(pid: int, sig: int) -> None:
        kill_calls.append(pid)
        if len(kill_calls) > 1:
            return                          # a live process holds the id: recycled
        raise ProcessLookupError("no such process")

    monkeypatch.setattr(os, "kill", kill)

    process = StrataServerProcess()
    process._proc = child

    await process.stop()

    assert [sig for _, sig, _ in recorder.signals] == [signal.SIGTERM], (
        "the sweep must not escalate against a group it no longer owns"
    )
    assert process._proc is None
    assert process._engine_down is True


async def test_the_sigkill_escalation_skips_a_group_recycled_during_the_drain(
    clean_strata_env, monkeypatch
):
    """A drain that outlives the leader must not SIGKILL the id's new owner.

    The escalation was the one group signal without the ownership re-check the
    sweep does. A reap is exactly what frees the pid, so the leader can be gone —
    and a stranger's session leader can hold the id — precisely when the drain
    deadline expires. SIGKILL there hits processes caretaker does not own, and
    since the reaped leader is already gone, nothing of ours is left to escalate
    against either.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", "0.05")
    monkeypatch.setattr(manager_strata, "SIGKILL_REAP_TIMEOUT", 0.05)
    child = _ReapedDuringDrainChild(pid=5150)
    recorder = _record_signals(monkeypatch, child, release_on=set())
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)   # a live stranger holds it

    process = StrataServerProcess()
    process._proc = child

    with caplog_at_warning() as records:
        await process.stop()

    assert [sig for _, sig, _ in recorder.signals] == [signal.SIGTERM], (
        "the escalation must not signal a group the reap handed to a stranger"
    )
    assert any("recycled" in r.message for r in records)
    assert process._proc is None
    assert process._engine_down is True


async def test_the_sigkill_escalation_still_kills_a_group_that_was_not_recycled(
    clean_strata_env, monkeypatch
):
    """The guard may only skip a *provably* foreign group: unclear is not foreign.

    The same reap-during-drain race, but no live process took the pid, so the id
    can still be our own leftover workers. Skipping there would leave an engine
    holding its VRAM — the failure the escalation exists to prevent — so this is
    the side that must keep signalling.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", "0.05")
    monkeypatch.setattr(manager_strata, "SIGKILL_REAP_TIMEOUT", 0.05)
    child = _ReapedDuringDrainChild(pid=5151)
    # ``_record_signals`` already answers os.kill with ProcessLookupError: no
    # process holds the reaped pid, so an existing group behind it is our own.
    recorder = _record_signals(monkeypatch, child, release_on=set())

    process = StrataServerProcess()
    process._proc = child

    await process.stop()

    assert [sig for _, sig, _ in recorder.signals] == [signal.SIGTERM, signal.SIGKILL]
    assert process._proc is None


async def test_stop_without_a_started_process_is_a_noop(clean_strata_env, monkeypatch):
    """Stopping something we never started must not signal anything."""

    def killpg(pgid, sig):  # pragma: no cover - the test fails if this runs
        raise AssertionError("no signal may be sent without a child")

    monkeypatch.setattr(os, "killpg", killpg)
    assert await StrataServerProcess().stop() is False


async def test_default_drain_budget_outlives_stratas_thirty_second_drain(
    clean_strata_env, monkeypatch
):
    """The *effective* unconfigured budget must exceed Strata's 30 s drain."""
    budgets: list[float | None] = []

    async def recording_wait_for(awaitable, timeout=None):
        budgets.append(timeout)
        return await awaitable

    child = _StubbornChild()
    _record_signals(monkeypatch, child, release_on={signal.SIGTERM})
    monkeypatch.setattr(asyncio, "wait_for", recording_wait_for)

    process = StrataServerProcess()
    process._proc = child
    await process.stop()

    assert budgets == [35.0]
    assert budgets[0] > 30.0, "the SIGTERM budget must outlive Strata's own drain"


@pytest.mark.parametrize("value", ["0", "-1", "soon", "inf", "nan"])
async def test_invalid_stop_timeout_is_a_typed_error(clean_strata_env, monkeypatch, value):
    """Bad configuration surfaces as a typed error, not a silent 0 s kill."""
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", value)
    child = _FakeChild()
    calls: list[int] = []
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: calls.append(sig))

    process = StrataServerProcess()
    process._proc = child

    with pytest.raises(StrataConfigError, match="CARETAKER_STRATA_STOP_TIMEOUT"):
        await process.stop()
    assert calls == []


async def test_signal_group_falls_back_to_the_single_process(clean_strata_env):
    """Without a usable process group, signal the one process we own — never give up."""
    child = _StubbornChild()

    def killpg(pgid: int, sig: int) -> None:
        raise PermissionError("killpg not permitted here")

    clean_strata_env.setattr(os, "killpg", killpg)

    process = StrataServerProcess()
    process._signal_group(child, signal.SIGTERM)
    process._signal_group(child, signal.SIGKILL)

    assert child.terminate_calls == 1
    assert child.kill_calls == 1


async def test_signal_group_ignores_an_already_gone_group(clean_strata_env):
    """A group that already vanished is done, not an error."""
    child = _FakeChild()

    def killpg(pgid: int, sig: int) -> None:
        raise ProcessLookupError("gone")

    clean_strata_env.setattr(os, "killpg", killpg)
    StrataServerProcess._signal_group(child, signal.SIGTERM)

    assert child.terminate_calls == 0


async def test_group_alive_treats_an_unanswerable_probe_as_alive(clean_strata_env):
    """EPERM means "it exists but not mine"; an unanswerable probe must not claim death."""
    child = _FakeChild()

    def killpg(pgid: int, sig: int) -> None:
        raise PermissionError("operation not permitted")

    clean_strata_env.setattr(os, "killpg", killpg)

    assert StrataServerProcess._group_alive(child.pid) is True


async def test_signal_group_tolerates_a_process_that_already_exited(clean_strata_env):
    """The single-process fallback may also find nothing left to signal."""

    class _VanishedChild(_FakeChild):
        def terminate(self) -> None:
            raise ProcessLookupError("already reaped")

    def killpg(pgid: int, sig: int) -> None:
        raise PermissionError("killpg not permitted here")

    clean_strata_env.setattr(os, "killpg", killpg)
    StrataServerProcess._signal_group(_VanishedChild(), signal.SIGTERM)


async def test_a_leader_that_survives_sigkill_raises_and_keeps_the_handle(
    clean_strata_env, monkeypatch
):
    """Bounded waiting must not read as termination: it fails loudly, handle intact."""
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", "0.05")
    monkeypatch.setattr(manager_strata, "SIGKILL_REAP_TIMEOUT", 0.05)

    class _UndyingChild(_FakeChild):
        async def wait(self) -> None:  # never returns, whatever we send
            await asyncio.sleep(3600)

    process = StrataServerProcess()
    child = _UndyingChild()
    process._proc = child
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: None)

    with pytest.raises(TimeoutError, match="did not exit after SIGKILL"):
        await asyncio.wait_for(process.stop(), timeout=2.0)

    assert process._proc is child, "a surviving process must stay stoppable"
    assert process._engine_down is True, "a failed kill is still a shutdown"
    assert await process.health_ok() is False, "an engine we cannot kill is not ready"


async def test_a_group_that_survives_the_sweep_raises_and_keeps_the_handle(
    clean_strata_env, monkeypatch
):
    """The sweep is bounded too, and a group that outlives it is a failure."""
    clean_strata_env.setenv("CARETAKER_STRATA_STOP_TIMEOUT", "0.2")
    monkeypatch.setattr(manager_strata, "SIGKILL_REAP_TIMEOUT", 0.05)
    monkeypatch.setattr(manager_strata, "GROUP_POLL_INTERVAL", 0.01)
    child = _FakeChild(returncode=0)
    recorder = _record_signals(
        monkeypatch,
        child,  # type: ignore[arg-type]
        release_on=set(),
        group_alive=True,
        group_dies_on=set(),  # nothing ever kills it
    )

    process = StrataServerProcess()
    process._proc = child

    with pytest.raises(TimeoutError, match="did not exit after SIGKILL"):
        await asyncio.wait_for(process.stop(), timeout=2.0)

    assert [sig for _, sig, _ in recorder.signals] == [signal.SIGTERM, signal.SIGKILL]
    assert process._proc is child
    assert process._engine_down is True, "a sweep that failed is still a shutdown"


# ------------------------------------------------- 4. crash introspection defaults
async def test_crash_introspection_stays_on_the_abc_defaults(clean_strata_env):
    """No systemd/journald behind a bare child ⇒ the honest defaults, unclaimed."""
    process = StrataServerProcess()

    assert await process.restart_count() == 0
    assert await process.is_failed() is False
    assert await process.crash_error() == "Unknown error (no crash-log source available)"
    assert await process.service_exit_code() is None
    assert await process.service_signal() is None


# --------------------------------------- 5. the existing backends are unchanged
async def test_direct_server_process_stop_keeps_its_own_five_second_budget(monkeypatch):
    """Adding a longer Strata budget must not leak into ``DirectServerProcess``."""
    budgets: list[float | None] = []
    signals: list[int] = []

    async def recording_wait_for(awaitable, timeout=None):
        budgets.append(timeout)
        return await awaitable

    child = _FakeChild()
    monkeypatch.setattr(os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: signals.append(sig))
    monkeypatch.setattr(asyncio, "wait_for", recording_wait_for)

    process = DirectServerProcess(binary="/bin/true")
    process._proc = child
    await process.stop()

    assert budgets == [5.0]
    assert signals == [signal.SIGTERM]


async def test_systemd_server_process_stop_still_only_calls_systemctl(monkeypatch):
    """The systemd path owns no signals and no drain budget of its own."""
    calls, _ = _capture_spawn(monkeypatch, _FakeChild(returncode=0))
    signals: list[int] = []
    monkeypatch.setattr(os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: signals.append(sig))

    await SystemdServerProcess(service="llama-server").stop()

    assert list(calls[0][0]) == ["sudo", "systemctl", "stop", "llama-server"]
    assert signals == []

async def test_ready_file_is_authoritative_over_an_explicit_url(clean_strata_env, tmp_path):
    """A configured ready file answers first: no probe, whatever url was injected."""
    payload = {**READY_PAYLOAD, "model_state": "loading"}
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", _write_ready_file(tmp_path, payload))
    probes = _fake_http(clean_strata_env, lambda request: httpx.Response(200))

    process = StrataServerProcess()
    process._proc = _FakeChild()

    assert await process.health_ok("http://192.0.2.20:9999") is False
    assert probes == []


# ------------------------------------- 6. child output capture (issue #41)
# ``strata serve`` can refuse to start **with exit code 0** and put the only
# explanation on stdout: "[strata] Qwen4-35B-A3B needs a newer engine than the
# one installed. Run `strata update` …". Discarding that line (the pre-#41
# ``stdout=DEVNULL, stderr=DEVNULL``) leaves caretaker with "the process ended
# without becoming ready", which the consumer reports as a wake timeout — the
# wrong diagnosis at the wrong moment. The tail is the evidence; these tests pin
# that it is captured, bounded, drained continuously, and never leaks across
# generations.
async def test_both_streams_are_captured_in_arrival_order(clean_strata_env):
    """stdout and stderr both reach the tail; blank lines carry nothing and are dropped."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    child = _ScriptedChild(
        stdout="  loading engine  \n\n   \nready: no\n",
        stderr="warn: engine component too old\n",
        returncode=0,
    )
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()
    await _drain_capture(process)

    tail = process.last_output_tail()
    assert sorted(tail) == sorted(
        ["loading engine", "ready: no", "warn: engine component too old"]
    ), "every non-empty line is kept, stripped, and blanks are not lines"
    assert "" not in tail


async def test_the_tail_keeps_only_the_last_lines_of_each_stream(clean_strata_env):
    """1,000 lines in, a fixed number out: Strata logs heavily, the buffer must not grow."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    thousands = "".join(f"out {i}\n" for i in range(1000))
    child = _ScriptedChild(
        stdout=thousands, stderr="".join(f"err {i}\n" for i in range(1000))
    )
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()
    await _drain_capture(process)

    tail = process.last_output_tail(limit=10**6)
    bounded = manager_strata.OUTPUT_TAIL_LINES
    assert len(tail) == 2 * bounded
    assert [line for line in tail if line.startswith("out ")] == [
        f"out {i}" for i in range(1000 - bounded, 1000)
    ]
    assert [line for line in tail if line.startswith("err ")] == [
        f"err {i}" for i in range(1000 - bounded, 1000)
    ]
    # The consumer-facing form is shorter still: a reason, not a transcript.
    assert process.last_output_detail().count(" | ") == manager_strata.OUTPUT_DETAIL_LINES - 1


async def test_a_chatty_stderr_cannot_evict_the_stdout_refusal(clean_strata_env):
    """The per-stream buffer choice, measured: the reason survives a noisy neighbour."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    refusal = "[strata] Qwen4-35B-A3B needs a newer engine than the one installed."
    child = _ScriptedChild(
        stdout=f"{refusal}\n",
        stderr="".join(f"engine log line {i}\n" for i in range(500)),
    )
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()
    await _drain_capture(process)

    assert refusal in process.last_output_tail(limit=10**6), (
        "one shared ring buffer would have pushed the refusal out 500 stderr lines ago"
    )


async def test_a_refused_start_with_exit_code_zero_keeps_its_reason(clean_strata_env):
    """The measured defect: exit code 0, one line on stdout, no listener.

    Nothing but the child's own line says *why*; the exit code says "fine".
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    refusal = (
        "[strata] Qwen4-35B-A3B needs a newer engine than the one installed. "
        "Run `strata update` (or Download / repair in the app) to fetch the engine for it."
    )
    child = _ScriptedChild(stdout=f"{refusal}\n", returncode=0)
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()
    await _drain_capture(process)

    assert process.last_output_tail() == [refusal]
    assert process.last_output_detail() == refusal
    assert await process.health_ok() is False, "an exited engine is not ready"
    assert process.last_output_tail() == [refusal], "the probe does not consume it"


async def test_the_refusal_is_logged_once_so_the_timeout_has_a_cause(
    clean_strata_env,
):
    """A wake timeout must not be the only record: the exit reason is logged once."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    refusal = "[strata] Qwen4-35B-A3B needs a newer engine than the one installed."
    child = _ScriptedChild(stdout=f"{refusal}\n", returncode=0)
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()

    # The last reader reports the exit as soon as it has the evidence, so the
    # drain — not a later poll — is when the reason reaches the log.
    with caplog_at_warning() as records:
        await _drain_capture(process)
        for _ in range(3):                 # a probe loop must not repeat it
            assert await process.health_ok() is False

    reported = [r for r in records if "before it was ready" in r.getMessage()]
    assert len(reported) == 1, "one report per generation, not one per probe"
    assert refusal in reported[0].getMessage()
    assert "exited with code 0" in reported[0].getMessage()


async def test_an_exit_without_output_is_reported_without_a_detail(clean_strata_env):
    """Silence is a legal answer: the log line must not quote a fake reason."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    _capture_spawn(clean_strata_env, _ScriptedChild(returncode=1))
    _fake_http(clean_strata_env, lambda request: httpx.Response(503))

    process = StrataServerProcess()
    await process.start()

    with caplog_at_warning() as records:
        await _drain_capture(process)  # its streams are at EOF: it truly said nothing
        assert await process.health_ok() is False

    assert process.last_output_detail() == ""
    reported = [r for r in records if "before it was ready" in r.getMessage()]
    assert len(reported) == 1
    assert reported[0].getMessage().endswith("exited with code 1 before it was ready")


async def test_a_line_longer_than_the_cap_is_kept_but_bounded(clean_strata_env):
    """A newline-less flood is data, not an exception, and never an unbounded buffer."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    cap = manager_strata.OUTPUT_LINE_LIMIT
    child = _ScriptedChild(stdout="z" * (cap * 3))       # one line, no newline at all
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()
    await _drain_capture(process)

    assert process.last_output_tail() == ["z" * cap], "the newest bytes, capped"
    assert len(process.last_output_detail()) == manager_strata.OUTPUT_DETAIL_CHARS, (
        "the consumer-facing form has its own character budget"
    )


async def test_a_terminated_line_longer_than_the_cap_is_bounded_too(clean_strata_env):
    """The cap must hold for complete lines, not only for the unfinished remainder.

    A newline-terminated 60 KiB line reaches the recorder whole; without a cap on
    every line, a "fixed length" buffer of 40 entries would hold megabytes.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    cap = manager_strata.OUTPUT_LINE_LIMIT
    child = _ScriptedChild(stdout="y" * (cap * 15) + "\n")     # newline-terminated
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()
    await _drain_capture(process)

    assert process.last_output_tail() == ["y" * cap], "the newest bytes, capped"


async def test_the_detail_budget_keeps_the_newest_output(clean_strata_env):
    """A long progress line must not push the refusal out of the message budget."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    progress = "download progress " + "=" * 1200
    refusal = "[strata] the installed engine component is too old"
    _capture_spawn(clean_strata_env, _ScriptedChild(stdout=f"{progress}\n{refusal}\n"))

    process = StrataServerProcess()
    await process.start()
    await _drain_capture(process)

    detail = process.last_output_detail()
    assert len(detail) <= manager_strata.OUTPUT_DETAIL_CHARS
    assert detail.endswith(refusal), "the reason is the newest output, so it survives"
    assert "download progress" not in detail, "the budget was spent from the end"


async def test_an_exit_is_reported_after_its_output_arrives_not_before(
    clean_strata_env,
):
    """A probe can land between the exit and the readers' last line.

    Reporting then would quote nothing and mark the generation reported, so the
    refusal would never reach the log — the defect this capture exists to fix.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    refusal = "[strata] Qwen4-35B-A3B needs a newer engine than the one installed."
    stream = asyncio.StreamReader()          # no data and no EOF yet
    child = _ScriptedChild(stdout=stream, stderr=None, returncode=0)
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()
    await asyncio.sleep(0)
    assert any(not task.done() for task in process._readers), "the reader is waiting"

    with caplog_at_warning() as early:
        assert await process.health_ok() is False
    assert not [r for r in early if "before it was ready" in r.getMessage()], (
        "there is nothing to quote yet, so nothing may be reported yet"
    )

    stream.feed_data(f"{refusal}\n".encode())
    stream.feed_eof()

    with caplog_at_warning() as late:
        await _drain_capture(process)
        assert await process.health_ok() is False

    reported = [r for r in late if "before it was ready" in r.getMessage()]
    assert len(reported) == 1, "the reason is reported once, with the reason"
    assert refusal in reported[0].getMessage()


async def test_a_startup_line_does_not_suppress_the_refusal_that_follows(
    clean_strata_env,
):
    """A partial tail is not the reason yet: reporting it would hide the real one.

    The child exits while a startup line is already captured and the refusal is
    still on its way. Reporting now marks the generation reported, so the refusal
    never reaches the log — the defect this capture exists to fix, one round later.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    stream = asyncio.StreamReader()
    stream.feed_data(b"loading engine 0.1.0\n")        # the startup line, no EOF
    child = _ScriptedChild(stdout=stream, stderr=None, returncode=0)
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()
    for _ in range(50):
        if process.last_output_tail():
            break
        await asyncio.sleep(0)
    assert process.last_output_tail() == ["loading engine 0.1.0"]
    assert any(not task.done() for task in process._readers), "the refusal is still coming"

    with caplog_at_warning() as early:
        assert await process.health_ok() is False
    assert not [r for r in early if "before it was ready" in r.getMessage()], (
        "a partial tail may not be marked reported: the refusal is still in flight"
    )

    stream.feed_data(b"[strata] needs a newer engine than the one installed\n")
    stream.feed_eof()

    with caplog_at_warning() as late:
        await _drain_capture(process)
        assert await process.health_ok() is False

    reported = [r for r in late if "before it was ready" in r.getMessage()]
    assert len(reported) == 1, "the reason is reported once, and it is the reason"
    assert "needs a newer engine" in reported[0].getMessage()


async def test_the_deferred_report_is_bounded_by_the_drain_grace(
    clean_strata_env, monkeypatch
):
    """A worker that holds the pipe open must not silence the report forever."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    monkeypatch.setattr(manager_strata, "OUTPUT_DRAIN_GRACE", 0.05)
    child = _ScriptedChild(stdout=_IdleStream(), stderr=None, returncode=0)
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()
    await asyncio.sleep(0)

    with caplog_at_warning() as records:
        assert await process.health_ok() is False       # inside the grace: deferred
        await asyncio.sleep(0.1)
        assert await process.health_ok() is False       # grace spent: reported

    reported = [r for r in records if "before it was ready" in r.getMessage()]
    assert len(reported) == 1, "a reader that never reaches EOF must not suppress it"


async def test_stop_keeps_the_last_line_the_child_wrote_before_it_exited(
    clean_strata_env, monkeypatch
):
    """A stop right after a fast exit must not discard the line that explains it."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    child = _ScriptedChild(stdout="[strata] refused: needs a newer engine\n", returncode=0)
    _capture_spawn(clean_strata_env, child)
    _record_signals(monkeypatch, child, release_on=set())

    process = StrataServerProcess()
    await process.start()          # the readers have not consumed anything yet
    await process.stop()

    assert process.last_output_tail() == ["[strata] refused: needs a newer engine"]
    assert process._readers == [], "the readers are still ended, just after the drain"


async def test_a_chatty_stderr_cannot_hide_the_refusal_from_the_detail(
    clean_strata_env,
):
    """The detail is the message an operator reads, so each stream keeps a slot.

    Three stderr lines *after* a stdout refusal would fill a plain "last three
    lines" budget with stderr and leave the refusal out of the log entry.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    refusal = "[strata] Qwen4-35B-A3B needs a newer engine than the one installed."
    child = _ScriptedChild(
        stdout=f"{refusal}\n",
        stderr="engine log 1\nengine log 2\nengine log 3\n",
        returncode=0,
    )
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()

    with caplog_at_warning() as records:
        await _drain_capture(process)
        assert await process.health_ok() is False

    detail = process.last_output_detail()
    assert detail.count(" | ") == manager_strata.OUTPUT_DETAIL_LINES - 1
    assert refusal in detail, "the reason survives the noise"
    assert detail.endswith("engine log 3"), "and the newest line is still the last one"
    reported = [r for r in records if "before it was ready" in r.getMessage()]
    assert len(reported) == 1 and refusal in reported[0].getMessage()


async def test_a_fragment_read_before_a_cancel_is_still_evidence(
    clean_strata_env, monkeypatch
):
    """A refusal written without a newline must survive the reader's cancellation."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    fragment = _FragmentStream(b"[strata] refused: needs a newer engine")
    child = _ScriptedChild(stdout=fragment, stderr=None, pid=4360, returncode=0)
    _capture_spawn(clean_strata_env, child)
    _record_signals(monkeypatch, child, release_on=set())

    process = StrataServerProcess()
    await process.start()
    for _ in range(20):
        await asyncio.sleep(0)
        if fragment.sent:
            break
    assert fragment.sent, "the reader read the fragment before the stop"

    # The reader is blocked on a pipe that never EOFs (an escaped descendant holds
    # it): the drain grace expires and the reader is cancelled while it holds the
    # fragment it already read.
    monkeypatch.setattr(manager_strata, "OUTPUT_DRAIN_GRACE", 0.01)
    await process.stop()

    assert fragment.cancelled is True
    assert process.last_output_tail() == ["[strata] refused: needs a newer engine"], (
        "the fragment was already read, so cancelling must record it"
    )


async def test_the_detail_keeps_every_selected_stream_when_the_lines_are_long(
    clean_strata_env,
):
    """The character budget is shared per line, not sliced off the joined text.

    Two 300-character stderr lines would otherwise push the short stdout refusal
    out of a 512-character slice — the reserved line slot would be honoured and
    then thrown away by the slicing.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    refusal = "[strata] needs a newer engine"
    child = _ScriptedChild(
        stdout=f"{refusal}\n",
        stderr=f"err-a {'a' * 300}\nerr-b {'b' * 300}\n",
        returncode=0,
    )
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()
    await _drain_capture(process)

    detail = process.last_output_detail()
    assert len(detail) <= manager_strata.OUTPUT_DETAIL_CHARS
    assert refusal in detail, "a reserved slot must survive the character budget"
    assert detail.endswith("b" * 160), "each line keeps its own newest bytes"


async def test_a_stop_closes_the_pipe_transports_its_readers_left_open(
    clean_strata_env, monkeypatch
):
    """Cancelling a reader ends the task, not asyncio's read-pipe transport.

    A descendant that outlived the group keeps the write end open, so the read end
    would stay in the event loop — one more descriptor per restart.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    monkeypatch.setattr(manager_strata, "OUTPUT_DRAIN_GRACE", 0.01)
    out_pipe = _FakePipe()
    child = _ScriptedChild(stdout=_IdleStream(), stderr=None, pid=4370, returncode=0)
    child._transport = _FakeTransport({1: out_pipe})   # fd 2 has no pipe: skipped
    _capture_spawn(clean_strata_env, child)
    _record_signals(monkeypatch, child, release_on=set())

    process = StrataServerProcess()
    await process.start()
    await asyncio.sleep(0)
    assert process._readers

    await process.stop()

    assert out_pipe.closed is True, "the pipe must not outlive the generation that read it"
    assert process._readers == []


async def test_an_unterminated_fragment_reaches_the_exit_report(
    clean_strata_env, monkeypatch
):
    """A refusal without its newline must reach the log, not only the buffer.

    The leader writes, exits, and a descendant keeps the pipe open: no EOF ever
    arrives, so the fragment stays in the reader's pending buffer. When the drain
    deadline is spent the report must quote it instead of logging an empty reason —
    and a later stop must not be the first place it becomes visible.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    monkeypatch.setattr(manager_strata, "OUTPUT_DRAIN_GRACE", 0.05)
    fragment = _FragmentStream(b"[strata] refused: needs a newer engine")
    child = _ScriptedChild(stdout=fragment, stderr=None, pid=4380, returncode=0)
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()
    for _ in range(20):
        await asyncio.sleep(0)
        if fragment.sent:
            break
    assert fragment.sent, "the reader read the fragment, and is now blocked"

    with caplog_at_warning() as records:
        assert await process.health_ok() is False       # inside the grace: deferred
        await asyncio.sleep(0.1)
        assert await process.health_ok() is False       # grace spent: reported

    reported = [r for r in records if "before it was ready" in r.getMessage()]
    assert len(reported) == 1
    assert "needs a newer engine" in reported[0].getMessage(), (
        "the fragment is the only thing the engine said, so it is the reason"
    )
    assert process.last_output_tail() == ["[strata] refused: needs a newer engine"]


async def test_a_deferred_exit_is_reported_when_its_readers_finish_in_cleanup(
    clean_strata_env, monkeypatch
):
    """One poll, then the budget expires: the reason must still reach the log.

    A single readiness poll can observe the exit before the readers have consumed
    the refusal, which defers the report. If nothing polls again and the consumer
    stops the engine, the deferred report must land as the readers finish — not
    vanish with the handle.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    refusal = "[strata] Qwen4-35B-A3B needs a newer engine than the one installed."
    child = _ScriptedChild(stdout=f"{refusal}\n", returncode=0)
    _capture_spawn(clean_strata_env, child)
    _record_signals(monkeypatch, child, release_on=set())

    process = StrataServerProcess()
    await process.start()             # the readers have not consumed anything yet

    with caplog_at_warning() as records:
        assert await process.health_ok() is False        # deferred: readers pending
        await process.stop()                             # the wake budget expired

    reported = [r for r in records if "before it was ready" in r.getMessage()]
    assert len(reported) == 1, "the deferred report must not die with the handle"
    assert refusal in reported[0].getMessage()


async def test_a_ready_engine_that_is_stopped_is_not_reported_as_a_failed_start(
    clean_strata_env, monkeypatch, tmp_path
):
    """A normal shutdown must not be diagnosed as "exited before it was ready"."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    ready = tmp_path / "strata.ready.json"
    clean_strata_env.setenv("CARETAKER_STRATA_READY_FILE", str(ready))
    child = _ScriptedChild(stdout="shutting down\n", pid=4390)   # no returncode yet
    _capture_spawn(clean_strata_env, child)
    _record_signals(monkeypatch, child, release_on={signal.SIGTERM})

    process = StrataServerProcess()
    await process.start()             # start() removes a stale ready file first
    ready.write_text(json.dumps(READY_PAYLOAD), encoding="utf-8")
    assert await process.health_ok() is True, "it served before the stop"

    child.returncode = 0              # it exits on the SIGTERM the stop sends
    with caplog_at_warning() as records:
        await process.stop()

    assert not [r for r in records if "before it was ready" in r.getMessage()], (
        "a deliberate stop of a ready engine is not a failed start"
    )


async def test_a_refusal_is_reported_when_the_readers_finish_before_the_exit(
    clean_strata_env, monkeypatch
):
    """EOF can arrive before ``returncode`` does: cleanup is the last chance.

    Both readers then have nothing to report when they finish (the exit is not
    observable yet) and no poll sees it either, so the stop has to publish the
    refusal it drained instead of dropping it with the handle.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    refusal = "[strata] Qwen4-35B-A3B needs a newer engine than the one installed."
    child = _ScriptedChild(stdout=f"{refusal}\n")        # no returncode yet
    _capture_spawn(clean_strata_env, child)
    _record_signals(monkeypatch, child, release_on={signal.SIGTERM})

    process = StrataServerProcess()
    await process.start()
    with caplog_at_warning() as early:
        await _drain_capture(process)     # readers finish; the exit is not visible
    assert not [r for r in early if "before it was ready" in r.getMessage()]

    child.returncode = 0                  # the exit becomes observable afterwards
    with caplog_at_warning() as late:
        await process.stop()

    reported = [r for r in late if "before it was ready" in r.getMessage()]
    assert len(reported) == 1, "cleanup must not drop the diagnosis it drained"
    assert refusal in reported[0].getMessage()


async def test_one_failed_launch_is_reported_once_even_after_a_stop(
    clean_strata_env, monkeypatch
):
    """A poll and the stop that follows it must not report the same launch twice."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    monkeypatch.setattr(manager_strata, "OUTPUT_DRAIN_GRACE", 0.05)
    fragment = _FragmentStream(b"[strata] refused: needs a newer engine")
    child = _ScriptedChild(stdout=fragment, stderr=None, pid=4395, returncode=0)
    _capture_spawn(clean_strata_env, child)
    _record_signals(monkeypatch, child, release_on=set())

    process = StrataServerProcess()
    await process.start()
    for _ in range(20):
        await asyncio.sleep(0)
        if fragment.sent:
            break

    with caplog_at_warning() as records:
        assert await process.health_ok() is False       # deferred
        await asyncio.sleep(0.1)
        assert await process.health_ok() is False       # grace spent: reported once
        await process.stop()                            # cancelling the reader again

    reported = [r for r in records if "before it was ready" in r.getMessage()]
    assert len(reported) == 1, "the stop must recognise the launch it already logged"


async def test_a_reader_error_is_logged_and_never_breaks_the_lifecycle(clean_strata_env):
    """A capture problem is a logging problem: the start must be unaffected."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    child = _ScriptedChild(stdout="kept line\n", returncode=0, stderr=_BrokenStream())
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    with caplog_at_warning() as records:
        await process.start()
        await _drain_capture(process)

    assert process.last_output_tail() == ["kept line"], "the other stream still captured"
    assert process._engine_down is False, "the start itself succeeded"
    assert any("stopped capturing pid output" in r.getMessage() for r in records)


async def test_a_child_that_writes_more_than_the_pipe_buffer_is_never_blocked(
    clean_strata_env,
):
    """The reason the readers are tasks, measured against a real kernel pipe.

    The writer thread writes far more than the 64 KiB pipe buffer and can only
    finish if something drains it. With no reader the child blocks in ``write()``
    before it ever binds a port — a refused start turned into a started-forever.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    total = 512 * 1024
    async with _piped_stdout(total) as (stream, written):
        child = _ScriptedChild(stdout=stream, pid=4320, returncode=0)
        _capture_spawn(clean_strata_env, child)

        process = StrataServerProcess()
        await asyncio.wait_for(process.start(), timeout=10)
        drained = await asyncio.to_thread(written.wait, 10)
        assert drained, "the child blocked in write(): nothing drained its pipe"
        await _drain_capture(process)

    tail = process.last_output_tail(limit=10**6)
    assert len(tail) == manager_strata.OUTPUT_TAIL_LINES, "bounded, not 128 lines"
    assert all(line.startswith("x" * 100) for line in tail)


async def test_stop_cancels_the_readers_it_started(clean_strata_env, monkeypatch):
    """A reader that is still waiting for data must not outlive the stop."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    monkeypatch.setattr(manager_strata, "OUTPUT_DRAIN_GRACE", 0.01)
    stream = _IdleStream()
    child = _ScriptedChild(stdout=stream, stderr=None, pid=4330, returncode=0)
    _capture_spawn(clean_strata_env, child)
    _record_signals(monkeypatch, child, release_on=set())

    process = StrataServerProcess()
    await process.start()
    await asyncio.sleep(0)
    assert len(process._readers) == 1 and stream.entered

    await process.stop()

    assert process._readers == [], "no reader may survive the generation it read"
    assert stream.cancelled is True, "the reader was cancelled, not abandoned"


async def test_a_cancelled_stop_keeps_the_readers_registered_for_the_retry(
    clean_strata_env, monkeypatch
):
    """Ending a generation is an await: a cancellation must not forget a reader.

    If the drain grace is interrupted, clearing ``_readers`` up front would lose
    the only handle on a reader that a surviving descendant can keep alive — and
    that reader would go on appending an old generation's lines. The cancelled
    stop keeps the handle for a retry, so it must keep the readers too.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    monkeypatch.setattr(manager_strata, "OUTPUT_DRAIN_GRACE", 5.0)
    stream = _IdleStream()
    child = _ScriptedChild(stdout=stream, stderr=None, pid=4350, returncode=0)
    _capture_spawn(clean_strata_env, child)
    _record_signals(monkeypatch, child, release_on=set())

    process = StrataServerProcess()
    await process.start()
    await asyncio.sleep(0)
    assert len(process._readers) == 1 and stream.entered

    stopping = asyncio.create_task(process.stop())
    for _ in range(20):
        await asyncio.sleep(0)
        if process._stopping:
            break
    stopping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopping

    assert process._readers, "a reader nobody can find again may outlive its generation"
    assert process._proc is child, "the cancelled stop keeps the handle for a retry"

    monkeypatch.setattr(manager_strata, "OUTPUT_DRAIN_GRACE", 0.01)
    await process.stop()               # the retry finishes what the cancellation began

    assert process._readers == []
    assert stream.cancelled is True, "the retry ends the reader it inherited"
    assert process._proc is None


async def test_a_new_start_clears_the_tail_of_the_previous_generation(
    clean_strata_env, monkeypatch
):
    """A ready file is not the only stale witness: the previous tail must not speak either."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    first = _ScriptedChild(stdout="fatal: the old generation said this\n", returncode=0)
    _capture_spawn(clean_strata_env, first)
    _record_signals(monkeypatch, first, release_on=set())

    process = StrataServerProcess()
    await process.start()
    await _drain_capture(process)
    assert process.last_output_tail() == ["fatal: the old generation said this"]

    await process.stop()
    assert process.last_output_tail() == [
        "fatal: the old generation said this"
    ], "stopping keeps the evidence; only a new generation drops it"

    second = _ScriptedChild(stdout="", pid=4331)
    _capture_spawn(clean_strata_env, second)

    await process.start()
    assert process.last_output_tail() == [], "a new generation starts from an empty tail"
    await _drain_capture(process)


async def test_a_cancelled_start_still_drains_the_child_it_adopted(
    clean_strata_env, monkeypatch
):
    """An adopted child holds the same pipes; without a reader it would block."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    gate = asyncio.Event()
    child = _ScriptedChild(stdout="adopted child said this\n", pid=4340, returncode=0)
    calls: list[tuple] = []

    async def spawning_exec(*args, **kwargs):
        calls.append(args)                 # the child exists from this point on
        await gate.wait()
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawning_exec)
    _record_signals(monkeypatch, child, release_on=set())

    process = StrataServerProcess()
    launch = asyncio.create_task(process.start())
    for _ in range(20):
        await asyncio.sleep(0)
        if calls:
            break

    launch.cancel()
    await asyncio.sleep(0)
    gate.set()

    with pytest.raises(asyncio.CancelledError):
        await launch

    assert process._readers, "the adopted child's pipe must be drained too"
    await _drain_capture(process)
    assert process.last_output_tail() == ["adopted child said this"]

    await process.stop()
    assert process._readers == []


def test_the_tail_accessors_are_bounded_and_never_negative(clean_strata_env):
    """``limit`` is a bound, not a promise: a non-positive one returns nothing."""
    process = StrataServerProcess()

    assert process.last_output_tail() == [], "a fresh adapter has no output"
    assert process.last_output_detail() == ""
    assert process.last_output_tail(limit=0) == []
    assert process.last_output_tail(limit=-3) == []


# ── a serving engine that vanishes must leave a record ──


async def test_a_serving_engine_that_dies_records_why(clean_strata_env):
    """The defect this exists for: five starts, one recorded terminus, in one day.

    ``_report_exited_child`` skips a process that had become ready on purpose — calling
    that "exited before it was ready" would be a wrong diagnosis on every normal stop.
    The cost was that a *serving* engine could vanish silently, which is exactly what
    happened four times on 2026-12-11.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    reason = "strata: CUDA error: out of memory"
    child = _ScriptedChild(stdout=f"{reason}\n", returncode=1)
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()
    # Pretend it had reached readiness: that is the branch the record is about.
    process._ready_proc = process._proc

    # The reader's own finalizer completes the record as soon as the tail is in hand —
    # no health probe needed, and no chance of checkpointing an empty reason that a
    # later probe could not improve.
    await _drain_capture(process)
    await _await_exit_vram(process)

    assert process.last_exit is not None
    assert process.last_exit["returncode"] == 1
    assert reason in (process.last_exit["detail"] or "")
    assert process.last_exit["at"].endswith("Z")

    # A probe afterwards must neither clear it nor append a second record.
    before = dict(process.last_exit)
    assert await process.health_ok() is False
    assert process.last_exit == before


async def test_a_deliberate_stop_is_not_recorded_as_a_death(clean_strata_env):
    """Our own SIGTERM must never be reported as the engine dying."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    child = _ScriptedChild(returncode=0)
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()
    process._ready_proc = process._proc

    child.returncode = 0
    process._stopping = True
    await process.health_ok()
    process._stopping = False

    assert process.last_exit is None, "a stop we asked for is not a death"


async def test_a_start_that_never_became_ready_is_not_recorded_as_a_death(
    clean_strata_env,
):
    """The before-ready path owns that case; two records for one exit would lie."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    _capture_spawn(clean_strata_env, _ScriptedChild(returncode=1))

    process = StrataServerProcess()
    await process.start()

    # The report can land at drain time or at the probe; the window has to cover both.
    with caplog_at_warning() as records:
        await _drain_capture(process)
        assert await process.health_ok() is False

    assert process.last_exit is None
    # The before-ready reporter owns this branch, and it must actually have spoken:
    # an assertion that only says "no death record" would pass on a silent implementation.
    reported = [r for r in records if "before it was ready" in r.getMessage()]
    assert len(reported) == 1, "the before-ready path must report the exit it owns"


async def test_the_exit_is_recorded_once_per_generation(clean_strata_env):
    """A probe loop must not append a record per call."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    child = _ScriptedChild(returncode=2)
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()
    process._ready_proc = process._proc
    await _drain_capture(process)
    await _await_exit_vram(process)

    child.returncode = 2
    await process.health_ok()
    first = dict(process.last_exit)
    for _ in range(3):
        await process.health_ok()

    assert process.last_exit == first


async def test_the_reason_is_not_checkpointed_before_the_streams_drain(clean_strata_env):
    """The review finding on #78, pinned: a probe before the drain must not seal an empty reason.

    The child writes its refusal and exits; a status probe can arrive before the reader
    has consumed those bytes. Recording at that moment would store ``detail: null`` and
    mark the generation done, so the real reason could never be folded in — the engine
    would die for a reason nobody could read, which is the defect this feature exists to
    end.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    reason = "[strata] Qwen4-35B-A3B needs a newer engine than the one installed."
    gate = asyncio.Event()

    class _GatedChild(_ScriptedChild):
        """Writes its output, then waits to be released before the reader can finish."""

        async def wait(self) -> int:  # type: ignore[override]
            await gate.wait()
            return self.returncode

    child = _GatedChild(stdout=f"{reason}\n", returncode=1)
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()
    process._ready_proc = process._proc

    # A probe lands while the reader is still holding the pipe: nothing is sealed.
    assert await process.health_ok() is False
    assert process.last_exit is None, "an undrained tail must not be checkpointed"

    gate.set()
    await _drain_capture(process)
    await _await_exit_vram(process)

    assert process.last_exit is not None, "the finalizer completes the record"
    assert reason in (process.last_exit["detail"] or "")


async def test_a_pipe_held_open_still_produces_the_record(clean_strata_env):
    """Review finding on #78: the grace must ACT, not only be compared.

    A surviving worker can hold an output pipe open past `OUTPUT_DRAIN_GRACE`: no reader
    finalizer will ever complete the record, and no further status probe may arrive. A
    deadline that is only compared in the probe therefore leaves `last_exit` absent
    forever — the silent death this feature exists to end, one level down.
    """
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    reason = "strata: CUDA error: out of memory"
    child = _ScriptedChild(stdout=f"{reason}\n", returncode=1)
    _capture_spawn(clean_strata_env, child)

    process = StrataServerProcess()
    await process.start()
    process._ready_proc = process._proc
    # A reader that never finishes: the pipe stays open, exactly like a surviving worker.
    stuck = asyncio.get_running_loop().create_future()
    process._readers.append(type("_T", (), {"done": lambda self: False})()) if False else None
    process._readers.append(stuck)  # type: ignore[arg-type]

    assert await process.health_ok() is False
    assert process.last_exit is None, "deferred while the grace runs"

    # The scheduled callback must fire on its own, with no further probe or finalizer.
    for _ in range(60):
        if process.last_exit is not None:
            break
        await asyncio.sleep(0.05)

    assert process.last_exit is not None, "the grace expired without producing a record"
    assert process.last_exit["returncode"] == 1
    await _await_exit_vram(process)


# ── issue #73: signal / exit code, free VRAM at death, bounded exit history ──


async def _die_as_serving(
    process: StrataServerProcess, monkeypatch, child, *, await_vram: bool = True
) -> None:
    """Spawn ``child`` as the engine, mark it ready, then let it exit and await VRAM."""
    _capture_spawn(monkeypatch, child)
    await process.start()
    process._ready_proc = process._proc
    await _drain_capture(process)
    if await_vram:
        await _await_exit_vram(process)


async def test_an_unexpected_death_records_signal_and_exit_code(clean_strata_env):
    """A signal death reports ``signal = -returncode`` and ``exit_code = null``."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    child = _ScriptedChild(
        stdout="strata: CUDA error: out of memory\n", returncode=-signal.SIGKILL
    )
    process = StrataServerProcess()
    await _die_as_serving(process, clean_strata_env, child)

    record = process.last_exit
    assert record is not None
    assert record["event"] == "engine_exit"
    assert record["returncode"] == -signal.SIGKILL
    assert record["signal"] == signal.SIGKILL
    assert record["exit_code"] is None
    assert record["at"].endswith("Z")
    assert record["detail"] is not None


async def test_an_unexpected_death_records_exit_code_for_a_non_negative_returncode(
    clean_strata_env,
):
    """A normal exit status reports ``exit_code = returncode`` and ``signal = null``."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    child = _ScriptedChild(stdout="strata: refusing to start\n", returncode=1)
    process = StrataServerProcess()
    await _die_as_serving(process, clean_strata_env, child)

    record = process.last_exit
    assert record is not None
    assert record["returncode"] == 1
    assert record["exit_code"] == 1
    assert record["signal"] is None


async def test_the_death_record_keeps_the_free_vram_measurement(
    clean_strata_env, monkeypatch
):
    """``vram_at_exit`` carries the measurement shape the pre-unload probe returns."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    reading = {
        "at": "2026-12-31T00:00:00Z",
        "cards": [{"index": 0, "free_mb": 4567}, {"index": 1, "free_mb": 123}],
        "total_free_mb": 4690,
        "reason": None,
    }

    async def probe() -> dict:
        return dict(reading)

    monkeypatch.setattr(strata, "_measure_free_vram", probe)
    child = _ScriptedChild(returncode=-signal.SIGKILL)
    process = StrataServerProcess()
    await _die_as_serving(process, clean_strata_env, child)

    assert process.last_exit is not None
    assert process.last_exit["vram_at_exit"] == reading
    await process._stop_exit_vram_tasks()
    assert process.last_exit["vram_at_exit"] == reading, (
        "cleanup must not overwrite a measurement that already landed"
    )


async def test_the_death_record_does_not_wait_for_the_free_vram_probe(
    clean_strata_env, monkeypatch
):
    """The record lands synchronously; the probe is a bounded task that updates it."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    gate = asyncio.Event()
    started = asyncio.Event()

    async def probe() -> dict:
        started.set()
        await gate.wait()
        return {
            "at": "2026-12-31T00:00:00Z",
            "cards": [{"index": 0, "free_mb": 8000}],
            "total_free_mb": 8000,
            "reason": None,
        }

    monkeypatch.setattr(strata, "_measure_free_vram", probe)
    process = StrataServerProcess()
    await _die_as_serving(
        process, clean_strata_env, _ScriptedChild(returncode=1), await_vram=False
    )
    await asyncio.wait_for(started.wait(), timeout=1)

    assert process.last_exit is not None, "a gated probe must not block the record"
    assert process.last_exit["exit_code"] == 1
    assert process.last_exit["vram_at_exit"] is None, "pending, not a fake number"

    gate.set()
    await _await_exit_vram(process)
    assert process.last_exit["vram_at_exit"]["total_free_mb"] == 8000


@pytest.mark.parametrize("mode", ["unmeasured", "raises"])
async def test_a_failed_free_vram_measurement_is_reported_as_a_reason(
    clean_strata_env, monkeypatch, mode
):
    """Failure is a visible reason with null numbers, never a guessed reading."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")

    if mode == "unmeasured":

        async def probe() -> dict:
            return {
                "at": "2026-12-31T00:00:00Z",
                "cards": None,
                "total_free_mb": None,
                "reason": "nvidia-smi did not answer within 2s",
            }

    else:

        async def probe() -> dict:
            raise RuntimeError("nvidia-smi could not be run here")

    monkeypatch.setattr(strata, "_measure_free_vram", probe)
    process = StrataServerProcess()
    await _die_as_serving(process, clean_strata_env, _ScriptedChild(returncode=1))

    vram = process.last_exit["vram_at_exit"]
    assert vram is not None
    assert vram["cards"] is None
    assert vram["total_free_mb"] is None
    assert vram["reason"]
    assert vram["at"].endswith("Z")
    if mode == "unmeasured":
        assert vram["reason"] == "nvidia-smi did not answer within 2s"
    else:
        assert "nvidia-smi could not be run here" in vram["reason"]


async def test_stop_ends_a_pending_free_vram_measurement_cleanly(
    clean_strata_env, monkeypatch
):
    """A stop gives the probe its bounded grace, then cancels and records why."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    gate = asyncio.Event()
    started = asyncio.Event()

    async def probe() -> dict:
        started.set()
        await gate.wait()
        return {"at": "2026-12-31T00:00:00Z", "cards": None, "total_free_mb": None,
                "reason": None}

    monkeypatch.setattr(strata, "_measure_free_vram", probe)
    child = _ScriptedChild(stdout="died\n", returncode=1)
    _capture_spawn(clean_strata_env, child)
    process = StrataServerProcess()
    await process.start()
    process._ready_proc = process._proc
    await _drain_capture(process)
    await asyncio.wait_for(started.wait(), timeout=1)
    _record_signals(clean_strata_env, child, release_on=set())

    started_at = time.monotonic()
    await process.stop()
    elapsed = time.monotonic() - started_at

    assert elapsed >= 0.9, (
        "the stop must wait out the bounded grace instead of cancelling at once"
    )
    assert manager_strata.EXIT_VRAM_STOP_GRACE == 1.0
    assert elapsed < manager_strata.EXIT_VRAM_STOP_GRACE + 2.0, (
        "the grace wait is bounded"
    )
    assert process._exit_vram_tasks == set()
    assert process.last_exit is not None
    vram = process.last_exit["vram_at_exit"]
    assert vram is not None
    assert vram["cards"] is None and vram["total_free_mb"] is None
    assert "cancel" in vram["reason"].lower()


async def test_a_prompt_probe_that_lands_during_the_stop_grace_keeps_its_measurement(
    clean_strata_env, monkeypatch
):
    """A death followed by a stop keeps the reading a prompt probe lands in the grace."""
    reading = {
        "at": "2026-12-31T00:00:00Z",
        "cards": [{"index": 0, "free_mb": 4321}],
        "total_free_mb": 4321,
        "reason": None,
    }

    async def probe() -> dict:
        await asyncio.sleep(0.05)
        return dict(reading)

    monkeypatch.setattr(strata, "_measure_free_vram", probe)
    process = StrataServerProcess()
    child = _ScriptedChild(pid=4901, returncode=1)
    process._proc = child
    process._ready_proc = child
    process._record_unexpected_exit()

    await process._stop_exit_vram_tasks()

    assert manager_strata.EXIT_VRAM_STOP_GRACE == 1.0
    assert process._exit_vram_tasks == set()
    assert process._exit_vram_records == {}
    assert process.last_exit is not None
    assert process.last_exit["vram_at_exit"] == reading, (
        "a probe that lands inside the stop grace must keep its real measurement"
    )


async def test_a_probe_cancelled_before_it_starts_still_records_a_reason(
    clean_strata_env, monkeypatch
):
    """Cancelled before its first step, the probe never runs — the record still says why."""
    probe_started = asyncio.Event()

    async def probe() -> dict:
        probe_started.set()
        await asyncio.Event().wait()
        return {
            "at": "2026-12-31T00:00:00Z",
            "cards": [{"index": 0, "free_mb": 8000}],
            "total_free_mb": 8000,
            "reason": None,
        }

    monkeypatch.setattr(strata, "_measure_free_vram", probe)
    process = StrataServerProcess()
    child = _ScriptedChild(pid=4801, returncode=1)
    process._proc = child
    process._ready_proc = child
    process._record_unexpected_exit()
    assert process.last_exit is not None
    assert process.last_exit["vram_at_exit"] is None

    # Cancel the scheduled task before its coroutine body ever executes: no yield
    # between scheduling and cancel, so the probe's own handler cannot run.
    pending = list(process._exit_vram_tasks)
    assert len(pending) == 1
    pending[0].cancel()
    await _await_exit_vram(process)

    assert not probe_started.is_set(), "the probe must not have entered its body"
    assert process._exit_vram_tasks == set()
    assert process._exit_vram_records == {}
    vram = process.last_exit["vram_at_exit"]
    assert vram is not None
    assert vram["cards"] is None
    assert vram["total_free_mb"] is None
    assert vram["at"].endswith("Z")
    assert "cancel" in vram["reason"].lower()


async def test_a_failed_stop_during_the_probe_grace_is_not_recorded_as_a_death(
    clean_strata_env, monkeypatch
):
    """A stop awaiting the probe grace stays marked in progress, so it is not a death."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    monkeypatch.setattr(manager_strata, "EXIT_VRAM_STOP_GRACE", 0.2)
    gate = asyncio.Event()
    started = asyncio.Event()

    async def probe() -> dict:
        started.set()
        await gate.wait()
        return {
            "at": "2026-12-31T00:00:00Z",
            "cards": [{"index": 0, "free_mb": 8000}],
            "total_free_mb": 8000,
            "reason": None,
        }

    monkeypatch.setattr(strata, "_measure_free_vram", probe)
    process = StrataServerProcess()
    first = _ScriptedChild(pid=4811, returncode=1)
    process._proc = first
    process._ready_proc = first
    process._record_unexpected_exit()
    assert len(process.exit_history) == 1
    await asyncio.wait_for(started.wait(), timeout=1)

    # A second serving generation is being deliberately stopped (its handle has an
    # exit status) while the first generation's probe is still pending.
    second = _ScriptedChild(pid=4812, returncode=-signal.SIGTERM)
    process._proc = second
    process._ready_proc = second

    async def failing_sweep(proc, deadline) -> None:
        raise RuntimeError("sweep failed")

    monkeypatch.setattr(process, "_sweep_group", failing_sweep)

    stopping = asyncio.create_task(process.stop())
    for _ in range(3):
        await asyncio.sleep(0)
    assert not stopping.done(), "the failed stop must be inside the bounded probe grace"

    # A health probe or reader finalizer lands while stop() is still on the stack.
    process._record_unexpected_exit()
    appended = len(process.exit_history)
    stopping_during = process._stopping

    gate.set()  # let the pending probe land so stop can finish its cleanup
    with pytest.raises(RuntimeError, match="sweep failed"):
        await stopping
    await _await_exit_vram(process)

    assert appended == 1, "a deliberate stop must not be appended as an engine death"
    assert stopping_during is True, "the stop stays marked in progress during the grace"
    assert process._stopping is False, "the failed stop still resets the flag"
    assert process._proc is second, "the failed stop keeps the handle for a retry"
    assert len(process.exit_history) == 1


async def test_cancelling_a_stop_during_the_probe_grace_still_resets_the_flag(
    clean_strata_env, monkeypatch
):
    """Cancellation while stop() awaits the probe grace must reset ``_stopping``."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    monkeypatch.setattr(manager_strata, "EXIT_VRAM_STOP_GRACE", 0.2)
    gate = asyncio.Event()
    started = asyncio.Event()

    async def probe() -> dict:
        started.set()
        await gate.wait()
        return {
            "at": "2026-12-31T00:00:00Z",
            "cards": [{"index": 0, "free_mb": 8000}],
            "total_free_mb": 8000,
            "reason": None,
        }

    monkeypatch.setattr(strata, "_measure_free_vram", probe)
    process = StrataServerProcess()
    first = _ScriptedChild(pid=4821, returncode=1)
    process._proc = first
    process._ready_proc = first
    process._record_unexpected_exit()
    await asyncio.wait_for(started.wait(), timeout=1)

    second = _ScriptedChild(pid=4822, returncode=-signal.SIGTERM)
    process._proc = second
    process._ready_proc = second

    async def failing_sweep(proc, deadline) -> None:
        raise RuntimeError("sweep failed")

    monkeypatch.setattr(process, "_sweep_group", failing_sweep)

    stopping = asyncio.create_task(process.stop())
    for _ in range(3):
        await asyncio.sleep(0)
    assert not stopping.done(), "the stop must be inside the bounded probe grace"

    stopping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopping

    await _await_exit_vram(process)

    assert process._stopping is False, "cancellation during the probe wait resets the flag"
    assert process._proc is second, "the cancelled stop keeps the handle for a retry"
    assert process._exit_vram_tasks == set()
    assert process._exit_vram_records == {}
    assert len(process.exit_history) == 1
    vram = process.last_exit["vram_at_exit"]
    assert vram is not None and vram["cards"] is None
    assert "cancel" in vram["reason"].lower()


async def test_exit_history_records_every_unexpected_death_in_order(
    clean_strata_env,
):
    """One record per serving death, oldest first; ``last_exit`` is the newest."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    process = StrataServerProcess()
    first = _ScriptedChild(stdout="first crash\n", returncode=1, pid=4501)
    await _die_as_serving(process, clean_strata_env, first)

    assert len(process.exit_history) == 1
    assert process.exit_history[-1] == process.last_exit

    second = _ScriptedChild(stdout="second crash\n", returncode=2, pid=4502)
    _record_signals(clean_strata_env, first, release_on=set())
    _capture_spawn(clean_strata_env, second)
    await process.start()
    process._ready_proc = process._proc
    assert len(process.exit_history) == 1, "a new generation must not clear the history"
    await _drain_capture(process)
    await _await_exit_vram(process)

    history = process.exit_history
    assert len(history) == 2
    assert "first crash" in (history[0]["detail"] or "")
    assert "second crash" in (history[1]["detail"] or "")
    assert history[0]["exit_code"] == 1
    assert history[1]["exit_code"] == 2
    assert process.last_exit == history[-1], "last_exit is the newest record"
    assert process.last_exit is not process.exit_history[0]


async def test_exit_history_appends_once_per_generation_and_is_bounded(
    clean_strata_env,
):
    """The stream is capped at ``EXIT_HISTORY_LIMIT`` (pinned at 10), newest kept."""
    assert manager_strata.EXIT_HISTORY_LIMIT == 10
    process = StrataServerProcess()
    child = _ScriptedChild(pid=4600, returncode=1)
    process._proc = child
    process._ready_proc = child
    process._record_unexpected_exit()
    process._record_unexpected_exit()
    await _await_exit_vram(process)
    assert len(process.exit_history) == 1, "the same handle is recorded once"

    for code in range(2, 13):
        child = _ScriptedChild(pid=4600 + code, returncode=code)
        process._proc = child
        process._ready_proc = child
        process._record_unexpected_exit()
        await _await_exit_vram(process)

    history = process.exit_history
    assert len(history) == 10, "the history cap bounds the stream"
    assert [record["exit_code"] for record in history] == list(range(3, 13))
    assert process.last_exit == history[-1]
    assert process.last_exit["exit_code"] == 12


async def test_exit_history_excludes_deliberate_stops_and_pre_ready_failures(
    clean_strata_env,
):
    """The same four guards that protect ``last_exit`` protect the stream."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    child = _ScriptedChild(returncode=0, pid=4701)
    _capture_spawn(clean_strata_env, child)
    process = StrataServerProcess()
    await process.start()
    process._ready_proc = process._proc
    child.returncode = 0
    process._stopping = True
    await process.health_ok()
    process._stopping = False
    assert process.last_exit is None, "a stop we asked for is not a death"
    assert process.exit_history == []

    _capture_spawn(clean_strata_env, _ScriptedChild(returncode=1, pid=4702))
    unready = StrataServerProcess()
    await unready.start()
    await _drain_capture(unready)
    assert await unready.health_ok() is False
    assert unready.last_exit is None
    assert unready.exit_history == []


async def test_snapshot_exposes_the_death_record_and_exit_history(
    clean_strata_env, monkeypatch
):
    """``/strata/status`` (through ``_snapshot``) carries the new fields additively."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    process = StrataServerProcess()
    child = _ScriptedChild(stdout="died\n", returncode=-signal.SIGKILL, pid=4710)
    await _die_as_serving(process, clean_strata_env, child)
    monkeypatch.setattr(strata, "_process", process)

    status = strata._snapshot(up=False)

    record = status["last_exit"]
    assert record == process.last_exit
    assert record["signal"] == signal.SIGKILL
    assert record["exit_code"] is None
    assert record["vram_at_exit"]["total_free_mb"] == 8000
    assert status["exit_history"] == process.exit_history
    assert status["exit_history"] == [record]


def test_snapshot_reports_an_empty_exit_history_without_an_adapter(
    clean_strata_env, monkeypatch
):
    """The direct snapshot contract is a list even when no adapter exists."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    monkeypatch.setattr(strata, "_process", None)

    status = strata._snapshot(up=False)

    assert status["last_exit"] is None
    assert status["exit_history"] == []
    assert isinstance(status["exit_history"], list)


# ── issue #118: journal the landed exit-VRAM measurement ──


@pytest.mark.parametrize(
    ("returncode", "outcome"),
    [
        (-signal.SIGKILL, "signal=9 returncode=-9"),
        (1, "exit_code=1 returncode=1"),
    ],
)
async def test_the_landed_exit_vram_measurement_is_journaled_once(
    clean_strata_env, monkeypatch, caplog, returncode, outcome
):
    """The success evidence is one bounded line, and cleanup never repeats it."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    reading = {
        "at": "2026-12-31T00:00:00Z",
        "cards": [{"index": 0, "free_mb": 4567}, {"index": 1, "free_mb": 123}],
        "total_free_mb": 4690,
        "reason": None,
    }
    detail = "strata: CUDA error: out of memory"

    async def probe() -> dict:
        return dict(reading)

    monkeypatch.setattr(strata, "_measure_free_vram", probe)
    child = _ScriptedChild(stdout=f"{detail}\n", pid=4901, returncode=returncode)
    process = StrataServerProcess()
    with caplog.at_level(logging.INFO):
        await _die_as_serving(process, clean_strata_env, child)

    record = process.last_exit
    assert record is not None
    assert record["vram_at_exit"] == reading
    lines = _exit_vram_completion_lines(caplog.records)
    assert len(lines) == 1, "one landed probe must emit one evidence line"
    line = lines[0]
    assert line.name == "caretaker.manager_strata"
    assert line.levelno == logging.WARNING
    message = line.getMessage()
    assert "engine_exit" in message
    assert "pid=4901" in message
    assert f"at={record['at']}" in message
    assert outcome in message
    assert record["detail"] in message
    assert reading["at"] in message
    assert '"free_mb":4567' in message
    assert '"total_free_mb":4690' in message
    assert '"reason":null' in message

    # A second await/cleanup must not emit another line for the same measurement.
    await _await_exit_vram(process)
    await process._stop_exit_vram_tasks()
    assert _exit_vram_completion_lines(caplog.records) == lines


@pytest.mark.parametrize("mode", ["unmeasured", "raises"])
async def test_a_failed_exit_vram_probe_never_emits_a_completion_line(
    clean_strata_env, monkeypatch, caplog, mode
):
    """Failure keeps the existing reason path; it never looks like a reading."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    reason = "nvidia-smi did not answer within 2s"

    if mode == "unmeasured":

        async def probe() -> dict:
            return strata._unmeasured_vram("2026-12-31T00:00:00Z", reason)

    else:

        async def probe() -> dict:
            raise RuntimeError("nvidia-smi could not be run here")

    monkeypatch.setattr(strata, "_measure_free_vram", probe)
    child = _ScriptedChild(stdout="died\n", pid=4903, returncode=1)
    process = StrataServerProcess()
    with caplog.at_level(logging.INFO):
        await _die_as_serving(process, clean_strata_env, child)

    record = process.last_exit
    assert record is not None
    vram = record["vram_at_exit"]
    assert vram is not None
    assert vram["cards"] is None and vram["total_free_mb"] is None
    expected_reason = (
        reason if mode == "unmeasured" else "nvidia-smi could not be run here"
    )
    assert expected_reason in vram["reason"]
    assert _exit_vram_completion_lines(caplog.records) == []
    reason_logs = [r for r in caplog.records if expected_reason in r.getMessage()]
    assert len(reason_logs) == 1, "the existing unmeasured reason path still logs once"


async def test_cancelling_the_exit_vram_probe_before_it_starts_keeps_only_the_cancel_reason(
    clean_strata_env, caplog
):
    """A probe cancelled before its first step never produces a success-style line."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    process = StrataServerProcess()
    child = _ScriptedChild(pid=4904, returncode=1)
    process._proc = child
    process._ready_proc = child

    with caplog.at_level(logging.INFO):
        process._record_unexpected_exit()
        assert process.last_exit is not None
        assert process.last_exit["vram_at_exit"] is None
        pending = list(process._exit_vram_tasks)
        assert len(pending) == 1
        pending[0].cancel()
        await _await_exit_vram(process)

    vram = process.last_exit["vram_at_exit"]
    assert vram is not None
    assert "cancel" in vram["reason"].lower()
    assert process._exit_vram_tasks == set()
    assert process._exit_vram_records == {}
    assert _exit_vram_completion_lines(caplog.records) == []


async def test_stopping_a_gated_exit_vram_probe_keeps_only_the_cancel_reason(
    clean_strata_env, monkeypatch, caplog
):
    """A stop that cancels the gated probe records why; it never fakes a reading."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    monkeypatch.setattr(manager_strata, "EXIT_VRAM_STOP_GRACE", 0.05)
    gate = asyncio.Event()
    started = asyncio.Event()

    async def probe() -> dict:
        started.set()
        await gate.wait()
        return {
            "at": "2026-12-31T00:00:00Z",
            "cards": [{"index": 0, "free_mb": 8000}],
            "total_free_mb": 8000,
            "reason": None,
        }

    monkeypatch.setattr(strata, "_measure_free_vram", probe)
    child = _ScriptedChild(stdout="died\n", pid=4905, returncode=1)
    _capture_spawn(clean_strata_env, child)
    process = StrataServerProcess()
    await process.start()
    process._ready_proc = process._proc
    await _drain_capture(process)
    await asyncio.wait_for(started.wait(), timeout=1)
    _record_signals(clean_strata_env, child, release_on=set())

    with caplog.at_level(logging.INFO):
        await process.stop()

    assert process.last_exit is not None
    vram = process.last_exit["vram_at_exit"]
    assert vram is not None and vram["cards"] is None
    assert "cancel" in vram["reason"].lower()
    assert process._exit_vram_tasks == set()
    assert process._exit_vram_records == {}
    assert _exit_vram_completion_lines(caplog.records) == []


async def test_no_exit_vram_completion_line_is_emitted_while_the_probe_is_pending(
    clean_strata_env, monkeypatch, caplog
):
    """Pending is not evidence: the line appears only once the probe lands."""
    clean_strata_env.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    gate = asyncio.Event()
    started = asyncio.Event()
    reading = {
        "at": "2026-12-31T00:00:00Z",
        "cards": [{"index": 0, "free_mb": 8000}],
        "total_free_mb": 8000,
        "reason": None,
    }

    async def probe() -> dict:
        started.set()
        await gate.wait()
        return dict(reading)

    monkeypatch.setattr(strata, "_measure_free_vram", probe)
    process = StrataServerProcess()
    with caplog.at_level(logging.INFO):
        await _die_as_serving(
            process,
            clean_strata_env,
            _ScriptedChild(pid=4902, returncode=1),
            await_vram=False,
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        assert process.last_exit is not None
        assert process.last_exit["vram_at_exit"] is None
        assert _exit_vram_completion_lines(caplog.records) == []

        gate.set()
        await _await_exit_vram(process)
        assert len(_exit_vram_completion_lines(caplog.records)) == 1
