"""Strata engine surface (``caretaker/strata.py``) — hermetic: no Strata, no port, no GPU.

``caretaker/strata.py`` owns *when* a Strata engine runs; ``caretaker/manager_strata``
(PR #37) owns *how* it is launched and stopped. This lane is fake-only: the
module's ``_process_factory`` is replaced with a process double, the injected
manager accessor with a manager double, and no test spawns a process, opens a
socket or touches the GPU — the autouse ``io_guard`` fixture fails loudly if one
tries.

Two invariants carry a real cost, so they are pinned hardest:

- **Exclusivity is unconditional.** ``llama-server`` is unloaded before every
  cold start, and a failed unload refuses the start. Measured: llama-server dies
  with a CUDA0 allocation error while Strata holds its ~11 GB, so the overlap is
  not a policy choice — there is no env flag here that turns the unload off.
- **A start that never becomes ready is stopped again.** A failed ensure must not
  leave 11-15 GB held by an engine nobody has a handle on.

What stays unproven here: no real engine is started, no VRAM is measured, and no
route from the gateway/Guardian side exists yet.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from pathlib import Path

import pytest
from caretaker import server, strata
from caretaker.manager_llamacpp import LifecycleBusyError
from caretaker.manager_strata import (
    StrataAlreadyRunningError,
    StrataConfigError,
    StrataServerProcess,
)
from caretaker.strata import StrataLifecycleError
from fastapi.testclient import TestClient

#: The engine inputs a startable Strata entry must carry, imported from the file
#: that owns the engine's shape (see :data:`STRATA_ENGINE_INPUTS`): a lifecycle
#: test still resolves a real profile, so its catalog entry has to be one the
#: generator accepts.
from test_strata_profile import STRATA_ENGINE_INPUTS

AUTH = {"Authorization": "Bearer test-secret"}

ROUTES = (
    ("get", "/strata/status"),
    ("post", "/strata/ensure"),
    ("post", "/strata/release"),
)


# ----------------------------------------------------------------- the doubles


class _FakeEngine:
    """Stand-in for :class:`~caretaker.manager_strata.StrataServerProcess`.

    ``health`` is a script: each probe takes the next value and the last value
    repeats forever, so a test states exactly how many probes see "not ready".
    ``start()``/``stop()`` record attempts before raising, because "the attempt
    happened" and "it succeeded" are different facts for these tests.
    """

    def __init__(
        self,
        health: tuple[bool, ...] = (False, True),
        pid: int | None = 4242,
        start_error: BaseException | None = None,
        stop_error: BaseException | None = None,
        build_argv_error: BaseException | None = None,
        start_gate: asyncio.Event | None = None,
        health_gate: asyncio.Event | None = None,
        health_gate_from: int = 1,
        health_delay: float = 0.0,
        health_delay_after: int = 0,
        stop_is_noop: bool = False,
        stop_released: bool = True,
        stop_gate: asyncio.Event | None = None,
        events: list[str] | None = None,
    ) -> None:
        self._health = list(health) or [False]
        self.pid = pid
        self.start_error = start_error
        self.stop_error = stop_error
        self.build_argv_error = build_argv_error
        self.start_gate = start_gate
        self.health_gate = health_gate
        self.health_gate_from = health_gate_from
        self.health_delay = health_delay
        self.health_delay_after = health_delay_after
        self.stop_is_noop = stop_is_noop
        self.stop_released = stop_released
        self.stop_gate = stop_gate
        self.events = events if events is not None else []
        self.health_calls = 0
        self.starts = 0
        self.stops = 0
        # Set as soon as ``stop()`` is entered, before any gate/error: a test
        # that needs "the drain has started its stop" waits on this observable
        # fact instead of a fixed wall-clock margin.
        self.stop_started = asyncio.Event()
        # Reaching the end of ``stop()`` is what "the drain completed" means: a
        # cancellation or a failure can leave ``stops`` at 1 with the engine
        # still up, which is exactly the difference these tests pin.
        self.drains = 0

    def set_health(self, *health: bool) -> None:
        """Replace the probe script (the last value repeats forever)."""
        self._health = list(health) or [False]

    async def health_ok(self, url: str | None = None) -> bool:
        self.events.append("health")
        self.health_calls += 1
        if self.health_delay and self.health_calls > self.health_delay_after:
            await asyncio.sleep(self.health_delay)
        if self.health_gate is not None and self.health_calls >= self.health_gate_from:
            await self.health_gate.wait()
        if len(self._health) > 1:
            return self._health.pop(0)
        return self._health[0]

    def build_argv(self) -> list[str]:
        self.events.append("build_argv")
        if self.build_argv_error is not None:
            raise self.build_argv_error
        return ["strata", "serve", "--profile", "config.json"]

    async def start(self) -> None:
        self.events.append("start")
        self.starts += 1
        if self.start_gate is not None:
            await self.start_gate.wait()
        if self.start_error is not None:
            raise self.start_error

    async def stop(self) -> bool:
        self.events.append("stop")
        self.stops += 1
        self.stop_started.set()
        if self.stop_gate is not None:
            await self.stop_gate.wait()
        if self.stop_error is not None:
            raise self.stop_error
        if self.stop_is_noop:
            # An adopted engine: the adapter has no child handle to signal, so
            # the engine keeps serving (a real, un-stoppable state).
            return False
        # A stopped engine is a gone engine: the probe must say so from here on.
        self._health = [False]
        self.drains += 1
        return self.stop_released


class _BareEngine:
    """A process double without ``build_argv``: the pre-flight is optional."""

    def __init__(self, health: tuple[bool, ...] = (False, True)) -> None:
        self._health = list(health)
        self.starts = 0

    async def health_ok(self, url: str | None = None) -> bool:
        if len(self._health) > 1:
            return self._health.pop(0)
        return self._health[0]

    async def start(self) -> None:
        self.starts += 1

    async def stop(self) -> bool:
        self._health = [False]
        return True


# One strata-capable model, so a body-less ensure resolves without a fixture per
# test. Resolution itself is ``tests/test_strata_model_targets.py``'s lane; this
# file pins the lifecycle, where "which model" must simply not be an obstacle.
_CATALOG: dict = {
    "qwen4-35b-a3b": {
        "kind": "strata",
        "engine": "strata",
        "strata": {
            "model": "Qwen4-35B-A3B-UD-Q4_K_XL",
            "data_dir": "/srv/strata/qwen4",
            **STRATA_ENGINE_INPUTS,
            "gpu": [0],
            "layer_split": 1.0,
        },
    }
}


class _FakeManager:
    """Stand-in for ``Caretaker``: admission/unload plus the model catalog to resolve."""

    def __init__(
        self,
        error: BaseException | None = None,
        events: list[str] | None = None,
        models: dict | None = None,
    ) -> None:
        self.error = error
        self.events = events if events is not None else []
        self.models = _CATALOG if models is None else models
        self.unloads = 0

    @contextlib.asynccontextmanager
    async def admit_unload(self, *, wait_budget: float | None = None):
        """Mirror ``Caretaker.admit_unload``: reserve, then hand back "unload now"."""

        async def _unload_now() -> None:
            self.events.append("unload")
            self.unloads += 1
            if self.error is not None:
                raise self.error

        yield _unload_now

    async def unload(self, *, wait_budget: float | None = None) -> None:
        async with self.admit_unload(wait_budget=wait_budget) as unload_now:
            await unload_now()


# ----------------------------------------------------------------- fixtures


@pytest.fixture(autouse=True)
def _surface_reset(monkeypatch, tmp_path):
    """A clean surface per test: no timer, no process double, no watcher task.

    The lifecycle lock is replaced too: an asyncio primitive binds to the first
    event loop that *contends* on it, and pytest-asyncio hands every async test
    a fresh loop — a shared lock would raise "bound to a different event loop"
    in whichever contended test ran second. ``READY_POLL_SECONDS`` is shrunk so
    the readiness lane never waits a real second per probe.
    """
    monkeypatch.setattr(strata, "_last_use_monotonic", None)
    monkeypatch.setattr(strata, "_watcher_task", None)
    monkeypatch.setattr(strata, "_process", None)
    monkeypatch.setattr(strata, "_process_profile", None, raising=False)
    monkeypatch.setattr(strata, "_resolved_target", None, raising=False)
    monkeypatch.setattr(strata, "_owns_engine", False, raising=False)
    monkeypatch.setattr(strata, "_launch_build", None, raising=False)
    monkeypatch.setattr(strata, "_lifecycle_lock", asyncio.Lock())
    monkeypatch.setattr(strata, "READY_POLL_SECONDS", 0.001)
    monkeypatch.delenv("CARETAKER_STRATA_IDLE_SECONDS", raising=False)
    monkeypatch.delenv("CARETAKER_STRATA_WAKE_TIMEOUT", raising=False)
    monkeypatch.delenv("CARETAKER_STRATA_PROFILE", raising=False)
    # A start generates its profile into the state dir. Point that at the test's
    # own directory so a suite run never writes into the operator's home.
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    yield


@pytest.fixture
def engine(monkeypatch) -> _FakeEngine:
    """Inject the process double the surface drives."""
    fake = _FakeEngine()
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake)
    return fake


@pytest.fixture
def api(monkeypatch):
    """Route lane: a configured key and a manager injected through ``server.init``.

    Injecting through ``server.init`` exercises the real wiring: the accessor
    ``server`` handed to ``strata.init`` at import time resolves the singleton.
    """
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    fake = _FakeManager()
    server.init(fake)
    yield fake
    server.init(None)


def _client() -> TestClient:
    # No context manager: the routes under test need no lifespan (the watcher's
    # arming and the watchdog are covered by their own lanes).
    return TestClient(server.app)


async def _run_watcher(seconds: float) -> None:
    """Run the idle watcher for a bounded slice of real time, then cancel it."""
    task = asyncio.create_task(strata._idle_watcher_loop())
    try:
        await asyncio.sleep(seconds)
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


def _patch_basalt_admission(monkeypatch, release):
    """Stand in for ``basalt.admit_release``: hold nothing, yield this release.

    The cross-engine eviction admits basalt's lock BEFORE llama is unloaded
    (caretaker#65), so the seam these tests own is the admission, not the release.
    """
    from caretaker import basalt as basalt_mod

    @contextlib.asynccontextmanager
    async def _admit(wait_budget=None):
        yield release

    monkeypatch.setattr(basalt_mod, "admit_release", _admit)


# ------------------------------------------------------- exclusivity (hard rule)


async def _noop(*_args: object, **_kwargs: object) -> None:
    """Await-free stand-in for a lifecycle call the test is not about.

    Permissive signature: it replaces both ``_release_basalt(budget)`` and the
    engine surfaces that take a request-scoped admission budget (caretaker#65).
    """


async def test_ensure_unloads_llama_before_starting_strata(monkeypatch):
    """A cold start unloads llama-server first — always, and before the spawn."""
    order: list[str] = []
    fake_engine = _FakeEngine(health=(False, True), events=order)
    fake_manager = _FakeManager(events=order)
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: fake_manager)

    result = await strata.ensure_strata()

    assert result["ok"] is True
    assert fake_manager.unloads == 1
    assert order.index("unload") < order.index("start")
    # The launch spec is validated BEFORE the unload, so a config error cannot
    # cost the host its chat engine for a start that was never going to happen.
    assert order.index("build_argv") < order.index("unload")


async def test_exclusivity_has_no_env_flag_to_turn_it_off(monkeypatch):
    """There is no opt-out: the TTS-style switch means nothing here.

    ``CARETAKER_TTS_STOP_LLAMA=0`` makes TTS coordination optional because that
    engine's overlap is merely a VRAM budget; for Strata the overlap is measured
    broken, so no value of any such flag may skip the unload.
    """
    fake_engine = _FakeEngine(health=(False, True))
    fake_manager = _FakeManager()
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: fake_manager)
    monkeypatch.setenv("CARETAKER_TTS_STOP_LLAMA", "0")
    monkeypatch.setenv("CARETAKER_STRATA_STOP_LLAMA", "0")

    await strata.ensure_strata()

    assert fake_manager.unloads == 1
    assert fake_engine.starts == 1


async def test_ensure_refuses_to_start_when_the_unload_fails(monkeypatch):
    """A half-stopped llama-server is worse than a refused start."""
    fake_engine = _FakeEngine(health=(False, True))
    fake_manager = _FakeManager(error=RuntimeError("lifecycle lock held"))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: fake_manager)

    with pytest.raises(StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value.code == strata.CODE_UNLOAD_FAILED
    assert "did not unload" in str(info.value)
    assert fake_engine.starts == 0
    assert strata._last_use_monotonic is None


async def test_a_busy_llama_admission_refuses_before_the_vram_diagnostic(monkeypatch):
    """The llama lifecycle reservation precedes the diagnostics-only VRAM probe.

    The probe gates nothing and may spend its whole timeout. A request refused for
    a busy lifecycle lock must not pay that diagnostic first (caretaker#93 item 3).
    """
    fake_engine = _FakeEngine(health=(False, True))
    measured: list[str] = []

    async def _measure() -> dict:
        measured.append("measure")
        return {
            "at": "1970-01-01T00:00:00Z",
            "cards": [{"index": 0, "free_mb": 8000}],
            "total_free_mb": 8000,
            "reason": None,
        }

    class _BusyManager:
        models = _CATALOG

        @contextlib.asynccontextmanager
        async def admit_unload(self, *, wait_budget: float | None = None):
            raise LifecycleBusyError(
                "busy",
                holder="switch_model qwen4-35b-a3b",
                wait_budget=wait_budget or 0.0,
            )
            yield  # pragma: no cover - the admission refuses before yielding

        async def unload(self, *, wait_budget: float | None = None) -> None:
            async with self.admit_unload(wait_budget=wait_budget):
                pass  # pragma: no cover - the admission refuses before yielding

    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _BusyManager())
    monkeypatch.setattr(strata, "_measure_free_vram", _measure)

    with pytest.raises(LifecycleBusyError) as caught:
        await strata.ensure_strata()

    assert caught.value.holder == "switch_model qwen4-35b-a3b"
    assert measured == [], "the diagnostics-only VRAM probe ran before admission"
    assert fake_engine.starts == 0


async def test_a_non_busy_admission_error_is_wrapped_as_unload_failed(monkeypatch):
    """Admission failures other than busy keep the existing typed unload refusal."""
    fake_engine = _FakeEngine(health=(False, True))
    measured: list[str] = []

    async def _measure() -> dict:
        measured.append("measure")
        return {
            "at": "1970-01-01T00:00:00Z",
            "cards": [{"index": 0, "free_mb": 8000}],
            "total_free_mb": 8000,
            "reason": None,
        }

    class _BrokenAdmissionManager:
        models = _CATALOG

        @contextlib.asynccontextmanager
        async def admit_unload(self, *, wait_budget: float | None = None):
            raise RuntimeError("lifecycle guard broke")
            yield  # pragma: no cover - the admission fails before yielding

        async def unload(self, *, wait_budget: float | None = None) -> None:
            async with self.admit_unload(wait_budget=wait_budget):
                pass  # pragma: no cover - the admission fails before yielding

    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _BrokenAdmissionManager())
    monkeypatch.setattr(strata, "_measure_free_vram", _measure)

    with pytest.raises(StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value.code == strata.CODE_UNLOAD_FAILED
    assert "did not unload" in str(info.value)
    assert measured == []
    assert fake_engine.starts == 0


async def test_ensure_refuses_to_start_without_a_manager_accessor(monkeypatch):
    """No accessor means no proof that llama-server is gone, so no start."""
    fake_engine = _FakeEngine(health=(False, True))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", None)

    with pytest.raises(StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value.code == strata.CODE_UNLOAD_FAILED
    assert fake_engine.starts == 0


# ------------------------------------------------------------------ ensure lane


async def test_ensure_returns_only_after_the_probe_is_ready(monkeypatch):
    """Not-ready probes are polled until the adapter says ready, then reported."""
    fake_engine = _FakeEngine(health=(False, False, False, True))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())

    result = await strata.ensure_strata()

    assert result["up"] is True
    assert result["already_running"] is False
    assert fake_engine.starts == 1
    assert fake_engine.health_calls == 4  # one pre-check + three polls


async def test_ensure_takes_a_ready_engine_as_is(monkeypatch):
    """An engine already serving (ours, adopted, or started by hand) is enough."""
    order: list[str] = []
    fake_engine = _FakeEngine(health=(True,), events=order)
    fake_manager = _FakeManager(events=order)
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: fake_manager)

    result = await strata.ensure_strata()

    assert result["ok"] is True
    assert result["already_running"] is True
    assert result["up"] is True
    assert fake_engine.starts == 0
    assert fake_manager.unloads == 0
    assert strata._last_use_monotonic is not None


async def test_ensure_wake_timeout_stops_the_engine_and_raises(monkeypatch):
    """An engine that never gets ready must not be left holding VRAM."""
    fake_engine = _FakeEngine(health=(False,))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())
    monkeypatch.setenv("CARETAKER_STRATA_WAKE_TIMEOUT", "0.05")

    with pytest.raises(StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value.code == strata.CODE_WAKE_TIMEOUT
    assert "did not become ready within 0.05s" in str(info.value)
    assert fake_engine.starts == 1
    assert fake_engine.stops == 1
    assert strata._last_use_monotonic is None


async def test_ensure_timeout_reports_a_stop_that_failed(monkeypatch):
    """"We tried to stop it" is not "it is gone": the error says which."""
    fake_engine = _FakeEngine(health=(False,), stop_error=RuntimeError("group survived"))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())
    monkeypatch.setenv("CARETAKER_STRATA_WAKE_TIMEOUT", "0.02")

    with pytest.raises(StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value.code == strata.CODE_WAKE_TIMEOUT
    assert "stopping it also failed" in str(info.value)
    assert "may still hold VRAM" in str(info.value)
    assert fake_engine.stops == 1


async def test_cancelled_ensure_stops_the_engine_it_started(monkeypatch):
    """Cancellation while waiting for readiness must not leave a live engine.

    No ensure marks the engine used on that path, so the idle watcher would never
    release it: the engine would hold its VRAM until something else killed it.
    """
    gate = asyncio.Event()
    fake_engine = _FakeEngine(health=(False, True), health_gate=gate, health_gate_from=2)
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())

    task = asyncio.create_task(strata.ensure_strata())
    await asyncio.sleep(0.01)  # started, now suspended in the readiness wait
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert fake_engine.starts == 1
    assert fake_engine.stops == 1
    assert strata._last_use_monotonic is None


async def test_cancelled_ensure_drains_an_engine_it_had_already_spawned(monkeypatch):
    """A cancellation during the *spawn* is drained, not just one during readiness.

    ``start()`` adopts a child it already spawned, leaves the engine down and
    re-raises the cancellation. That is the same state the readiness cancellation
    handles — a live process group, no idle timer armed — so it has to be drained
    here too, or neither the watcher nor the shutdown hook would ever touch it.
    """
    gate = asyncio.Event()
    fake_engine = _FakeEngine(health=(False, True), start_gate=gate)
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())

    task = asyncio.create_task(strata.ensure_strata())
    await asyncio.sleep(0.01)  # suspended inside start(), spawn already landed
    assert fake_engine.starts == 1
    assert fake_engine.stops == 0
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert fake_engine.drains == 1
    assert strata._last_use_monotonic is None


async def test_cancelled_ensure_reports_a_stop_it_could_not_finish(monkeypatch, caplog):
    """A cancelled start whose engine will not stop says so before re-raising."""
    gate = asyncio.Event()
    fake_engine = _FakeEngine(
        health=(False, True),
        health_gate=gate,
        health_gate_from=2,
        stop_error=RuntimeError("group survived"),
    )
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())

    with caplog.at_level("ERROR", logger="caretaker.strata"):
        task = asyncio.create_task(strata.ensure_strata())
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert any("could not be stopped" in r.getMessage() for r in caplog.records)


async def test_cancellation_during_the_timeout_drain_still_stops_the_engine(monkeypatch):
    """The wake-timeout cleanup is protected too, not just the readiness wait.

    The deadline expiring and the caller giving up are the same moment: an ensure
    cancelled while ``_abandon_start()`` drains must still finish that drain. The
    adapter keeps its handle and marks the engine down, but no idle timer is
    armed on this path, so a worker that ignores SIGTERM would sit on its VRAM
    with nothing left to retry it.
    """
    gate = asyncio.Event()
    fake_engine = _FakeEngine(health=(False,), stop_gate=gate)
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())
    monkeypatch.setenv("CARETAKER_STRATA_WAKE_TIMEOUT", "0.02")

    task = asyncio.create_task(strata.ensure_strata())
    try:
        # The wake budget only starts inside ``_wait_until_ready``: profile
        # generation, the two eviction admissions and the launch identity run
        # before it, and under load that setup alone can outlast a fixed sleep.
        # Wait for the stop the timeout drain actually calls instead of a
        # wall-clock margin; the gate then holds the drain in flight.
        await asyncio.wait_for(fake_engine.stop_started.wait(), timeout=5.0)
        assert fake_engine.stops == 1
        task.cancel()
        await asyncio.sleep(0)  # deliver the cancellation into the running drain
        gate.set()  # the drain is allowed to finish now
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        # Every exit — an assertion failure included — must release the gate and
        # reap the task: a stop blocked on the gate keeps its shielded drain
        # alive forever, which used to hang a single-test run instead of failing.
        gate.set()
        if not task.done():
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    assert fake_engine.drains == 1
    assert strata._last_use_monotonic is None


async def test_ensure_wake_timeout_bounds_a_slow_probe(monkeypatch):
    """A probe that outlives the budget cannot turn into a late success."""
    fake_engine = _FakeEngine(health=(False, True), health_delay=0.3, health_delay_after=1)
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())
    monkeypatch.setenv("CARETAKER_STRATA_WAKE_TIMEOUT", "0.05")

    started = time.monotonic()
    with pytest.raises(StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value.code == strata.CODE_WAKE_TIMEOUT
    assert fake_engine.stops == 1
    # The slow probe was cut off by the budget instead of awaited to completion.
    assert time.monotonic() - started < 0.3


async def test_ensure_serializes_two_concurrent_cold_starts(monkeypatch):
    """Two ensures on a down engine start exactly one process."""
    gate = asyncio.Event()
    fake_engine = _FakeEngine(health=(False, True), start_gate=gate)
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())
    # This test is about lock serialisation, not eviction: a real release probe would
    # insert an await before start() and change the interleaving under test.
    monkeypatch.setattr(strata, "_release_basalt", _noop)

    first = asyncio.create_task(strata.ensure_strata())
    await asyncio.sleep(0)  # first holds the lock, blocked inside start()
    second = asyncio.create_task(strata.ensure_strata())
    await asyncio.sleep(0)
    assert fake_engine.starts == 1

    gate.set()
    await first
    result = await second

    assert fake_engine.starts == 1
    assert result["already_running"] is True


async def test_ensure_maps_an_adapter_config_error(monkeypatch):
    """A missing profile is a config problem the gateway can name."""
    fake_engine = _FakeEngine(
        health=(False,), start_error=StrataConfigError("CARETAKER_STRATA_PROFILE is required")
    )
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())

    with pytest.raises(StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value.code == strata.CODE_NOT_CONFIGURED
    assert "CARETAKER_STRATA_PROFILE" in str(info.value)
    assert fake_engine.stops == 0  # the adapter spawns nothing on a config error


async def test_ensure_maps_a_start_conflict(monkeypatch):
    """A process group that may still run is a conflict, not a spawn failure."""
    fake_engine = _FakeEngine(
        health=(False,),
        start_error=StrataAlreadyRunningError("strata: pid 99 is still tracked"),
    )
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())

    with pytest.raises(StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value.code == strata.CODE_START_CONFLICT


async def test_ensure_maps_a_spawn_failure(monkeypatch):
    """An unusable binary surfaces as a start failure, not a traceback."""
    fake_engine = _FakeEngine(
        health=(False,), start_error=FileNotFoundError("no such binary")
    )
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())

    with pytest.raises(StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value.code == strata.CODE_START_FAILED
    assert "spawn failed" in str(info.value)


async def test_ensure_preflight_config_error_keeps_llama_running(monkeypatch):
    """A launch spec the adapter rejects never costs the host its chat engine."""
    fake_engine = _FakeEngine(
        health=(False,), build_argv_error=StrataConfigError("CARETAKER_STRATA_PORT must be 1-65535")
    )
    fake_manager = _FakeManager()
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: fake_manager)

    with pytest.raises(StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value.code == strata.CODE_NOT_CONFIGURED
    assert fake_manager.unloads == 0
    assert fake_engine.starts == 0


async def test_ensure_rejects_an_unknown_engine_before_unloading_llama(monkeypatch):
    """``--engine`` is a closed enum, and the unload must not happen before it.

    The measured CLI accepts exactly ``strata`` and ``mock`` (``strata serve
    --help``); any other value is rejected by the engine *after* the spawn, so
    the surface would unload llama-server, launch, and then wait out its whole
    wake budget for a start that cannot happen. The real adapter is used on
    purpose: the pre-flight is what has to refuse it, so a double's opinion
    would prove nothing here.
    """
    spawned: list[str] = []

    async def _never_ready(self, url: str | None = None) -> bool:
        return False

    async def _record_spawn(self) -> None:
        spawned.append("start")

    monkeypatch.setattr(StrataServerProcess, "health_ok", _never_ready)
    monkeypatch.setattr(StrataServerProcess, "start", _record_spawn)
    monkeypatch.setattr(strata, "_process", StrataServerProcess())
    fake_manager = _FakeManager()
    monkeypatch.setattr(strata, "_manager_getter", lambda: fake_manager)
    monkeypatch.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")
    monkeypatch.setenv("CARETAKER_STRATA_ENGINE", "bogus")
    # Only reached when the pre-flight misses the value (the old behaviour): the
    # readiness wait must not sit out the 120 s default before the test fails.
    monkeypatch.setenv("CARETAKER_STRATA_WAKE_TIMEOUT", "0.02")

    with pytest.raises(StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value.code == strata.CODE_NOT_CONFIGURED
    assert "CARETAKER_STRATA_ENGINE" in str(info.value)
    assert fake_manager.unloads == 0
    assert spawned == []


async def test_ensure_accepts_a_double_without_build_argv(monkeypatch):
    """The pre-flight is optional: a process object without it still starts."""
    fake_engine = _BareEngine(health=(False, True))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())

    result = await strata.ensure_strata()

    assert result["up"] is True
    assert fake_engine.starts == 1


# --------------------------------------------------------- release/status lane


async def test_release_stops_the_engine_and_status_reports_down(monkeypatch):
    """Release drains the engine; both the reply and a fresh probe say down."""
    fake_engine = _FakeEngine(health=(True,))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())
    await strata.ensure_strata()
    assert (await strata.status_strata())["up"] is True

    result = await strata.release_strata()

    assert result["ok"] is True
    assert result["up"] is False
    assert result["released"] is True
    assert fake_engine.stops == 1
    assert (await strata.status_strata())["up"] is False


async def test_release_is_idempotent_when_the_engine_is_down(monkeypatch):
    """A release on a stopped engine is a clean no-op, not an error."""
    fake_engine = _FakeEngine(health=(False,), stop_released=False)
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)

    result = await strata.release_strata()

    assert result["ok"] is True
    assert result["up"] is False
    assert result["released"] is False


async def test_release_reports_an_adopted_engine_as_a_failed_stop(monkeypatch):
    """An engine this caretaker cannot stop is not a release: no false ``ok``.

    ``stop()`` on an adopted engine is a no-op (no child handle), so a
    still-serving engine must be a typed failure — otherwise the reply claims a
    release that freed nothing and the watcher repeats it forever.
    """
    fake_engine = _FakeEngine(health=(True,), stop_is_noop=True)
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)

    with pytest.raises(StrataLifecycleError) as info:
        await strata.release_strata()

    assert info.value.code == strata.CODE_STOP_FAILED
    assert "still serves after the stop" in str(info.value)
    assert fake_engine.stops == 1


async def test_idle_release_rechecks_the_timer_under_the_lock(monkeypatch):
    """An ensure that lands while the watcher waits for the lock still wins.

    The lock has to be taken by the helper itself, so the release is queued
    behind a lock this test holds and the timer is refreshed *before* that lock
    is released. With the helper not acquiring the lock, the release would read
    the expired timer straight away, stop the engine while "blocked", and fail
    both assertions below.
    """
    fake_engine = _FakeEngine(health=(True,))
    monkeypatch.setattr(strata, "_process", fake_engine)
    monkeypatch.setattr(strata, "_last_use_monotonic", time.monotonic() - 5)
    monkeypatch.setenv("CARETAKER_STRATA_IDLE_SECONDS", "0.2")

    async with strata._lifecycle_lock:
        pending = asyncio.create_task(strata._release_if_idle())
        await asyncio.sleep(0.01)  # queued behind the lock this test holds
        assert pending.done() is False
        assert fake_engine.stops == 0
        strata._mark_used()  # a concurrent ensure refreshes the timer

    assert await pending is None
    assert fake_engine.stops == 0


async def test_idle_release_is_a_no_op_without_a_timer(monkeypatch):
    """No ensure ever armed a timer, so there is nothing to release."""
    fake_engine = _FakeEngine(health=(True,))
    monkeypatch.setattr(strata, "_process", fake_engine)
    monkeypatch.setattr(strata, "_last_use_monotonic", None)
    monkeypatch.setenv("CARETAKER_STRATA_IDLE_SECONDS", "0.2")

    assert await strata._release_if_idle() is None
    assert fake_engine.stops == 0


async def test_idle_release_stops_an_engine_that_is_still_idle(monkeypatch):
    """With the timer still expired under the lock, the release goes through."""
    fake_engine = _FakeEngine(health=(True,))
    monkeypatch.setattr(strata, "_process", fake_engine)
    monkeypatch.setattr(strata, "_last_use_monotonic", time.monotonic() - 5)
    monkeypatch.setenv("CARETAKER_STRATA_IDLE_SECONDS", "0.2")

    result = await strata._release_if_idle()

    assert result is not None
    assert result["ok"] is True
    assert result["released"] is True
    assert fake_engine.stops == 1


async def test_release_maps_a_failed_stop(monkeypatch):
    """A stop that cannot complete is a typed failure, never a silent 200."""
    fake_engine = _FakeEngine(health=(True,), stop_error=RuntimeError("group survived"))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)

    with pytest.raises(StrataLifecycleError) as info:
        await strata.release_strata()

    assert info.value.code == strata.CODE_STOP_FAILED
    assert "did not stop" in str(info.value)


async def test_release_maps_an_unusable_stop_budget(monkeypatch):
    """The adapter resolves its stop budget in ``stop()``; a bad one is config."""
    fake_engine = _FakeEngine(
        health=(True,), stop_error=StrataConfigError("CARETAKER_STRATA_STOP_TIMEOUT must be finite")
    )
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)

    with pytest.raises(StrataLifecycleError) as info:
        await strata.release_strata()

    assert info.value.code == strata.CODE_NOT_CONFIGURED


async def test_status_reports_the_documented_shape(monkeypatch):
    """Status carries readiness, pid, configuration and the idle bookkeeping."""
    fake_engine = _FakeEngine(health=(True,), pid=4242)
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setenv("CARETAKER_STRATA_PROFILE", "/home/flip/strata/config.json")
    monkeypatch.setattr(strata, "_last_use_monotonic", time.monotonic() - 5)

    status = await strata.status_strata()

    assert status["engine"] == "strata"
    assert status["up"] is True
    assert status["pid"] == 4242
    assert status["configured"] is True
    assert status["idle_seconds"] == 600
    assert status["idle_error"] is None
    assert status["idle_for_seconds"] >= 5
    assert status["last_use_epoch"] is not None


async def test_status_reports_an_unusable_idle_budget_instead_of_failing(monkeypatch):
    """The status route must not 503 on the very knob it exists to diagnose."""
    fake_engine = _FakeEngine(health=(True,))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setenv("CARETAKER_STRATA_IDLE_SECONDS", "soon")

    status = await strata.status_strata()

    assert status["up"] is True
    assert status["idle_seconds"] is None
    assert "CARETAKER_STRATA_IDLE_SECONDS" in status["idle_error"]


async def test_status_reports_no_pid_when_the_double_offers_none(monkeypatch):
    """``pid`` is reported only when the process object exposes one."""
    fake_engine = _FakeEngine(health=(True,), pid=None)
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)

    assert (await strata.status_strata())["pid"] is None


# ------------------------------------------------------------- knobs, watcher


def test_idle_seconds_contract(monkeypatch):
    """Default 600, ``0`` disables, fractions are honored, junk is rejected."""
    assert strata._idle_seconds() == 600
    monkeypatch.setenv("CARETAKER_STRATA_IDLE_SECONDS", "0")
    assert strata._idle_seconds() == 0
    monkeypatch.setenv("CARETAKER_STRATA_IDLE_SECONDS", "0.2")
    assert strata._idle_seconds() == 0.2
    for bad in ("-1", "inf", "nan", "soon"):
        monkeypatch.setenv("CARETAKER_STRATA_IDLE_SECONDS", bad)
        with pytest.raises(StrataConfigError):
            strata._idle_seconds()


def test_wake_timeout_contract(monkeypatch):
    """Default 120 s; a zero, negative, infinite or unparseable budget is config."""
    assert strata._wake_timeout() == 120
    monkeypatch.setenv("CARETAKER_STRATA_WAKE_TIMEOUT", "30")
    assert strata._wake_timeout() == 30
    for bad in ("0", "-5", "inf", "nan", "soon"):
        monkeypatch.setenv("CARETAKER_STRATA_WAKE_TIMEOUT", bad)
        with pytest.raises(StrataConfigError):
            strata._wake_timeout()


def test_watch_interval_follows_the_budget():
    """A short budget is honored; a disabled one idles at the maximum tick."""
    assert strata._watch_interval(600) == strata.IDLE_WATCH_MAX_TICK
    assert strata._watch_interval(0.2) == pytest.approx(0.02)
    assert strata._watch_interval(0) == strata.IDLE_WATCH_MAX_TICK
    assert strata._watch_interval(0.0001) == strata.IDLE_WATCH_MIN_TICK


async def test_watcher_releases_an_idle_engine(monkeypatch):
    """An idle engine is stopped by the watcher (no Strata setting does this)."""
    fake_engine = _FakeEngine(health=(True,))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_process", fake_engine)
    monkeypatch.setattr(strata, "_last_use_monotonic", time.monotonic() - 5)
    monkeypatch.setenv("CARETAKER_STRATA_IDLE_SECONDS", "0.2")

    await _run_watcher(0.15)

    assert fake_engine.stops == 1
    assert fake_engine.health_calls >= 1  # the verdict was probed, not assumed


async def test_watcher_does_nothing_when_idle_is_disabled(monkeypatch):
    """``CARETAKER_STRATA_IDLE_SECONDS=0`` means the engine stays up."""
    fake_engine = _FakeEngine(health=(True,))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_process", fake_engine)
    monkeypatch.setattr(strata, "_last_use_monotonic", time.monotonic() - 5)
    monkeypatch.setenv("CARETAKER_STRATA_IDLE_SECONDS", "0")

    await _run_watcher(0.1)

    assert fake_engine.stops == 0


async def test_watcher_releases_a_dead_leader_with_surviving_workers(monkeypatch):
    """A not-ready engine can still hold VRAM: cleanup is not gated on readiness.

    When a previously ready Strata leader exits, its workers can outlive it and
    keep their allocation. ``health_ok()`` is ``False`` in exactly that state
    (the tracked child exited) while the adapter's ``stop()`` is what sweeps the
    surviving group — gating the release on readiness would leak that VRAM.
    """
    fake_engine = _FakeEngine(health=(False,))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_process", fake_engine)
    monkeypatch.setattr(strata, "_last_use_monotonic", time.monotonic() - 5)
    monkeypatch.setenv("CARETAKER_STRATA_IDLE_SECONDS", "0.2")

    await _run_watcher(0.15)

    assert fake_engine.stops == 1


async def test_a_successful_release_disarms_the_idle_timer(monkeypatch):
    """After the engine is gone there is no idle session left to expire."""
    fake_engine = _FakeEngine(health=(True,))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_last_use_monotonic", time.monotonic() - 5)

    await strata.release_strata()

    assert strata._last_use_monotonic is None


async def test_watcher_builds_no_process_when_none_exists(monkeypatch):
    """Without an ensure the watcher must not even build the adapter.

    ``_process_factory`` is left as the real adapter here on purpose: building
    it is harmless, but *probing* it would open a socket, which the autouse
    ``io_guard`` fails the test on. So this pins "the watcher touches no GPU and
    no network while Strata never ran".
    """
    monkeypatch.setattr(strata, "_last_use_monotonic", time.monotonic() - 5)
    monkeypatch.setenv("CARETAKER_STRATA_IDLE_SECONDS", "0.2")

    await _run_watcher(0.1)

    assert strata._process is None


async def test_watcher_warns_once_when_the_release_is_refused(monkeypatch, caplog):
    """An engine the caretaker cannot stop is reported once, not every tick."""
    fake_engine = _FakeEngine(health=(True,), stop_is_noop=True)
    monkeypatch.setattr(strata, "_process", fake_engine)
    monkeypatch.setattr(strata, "_last_use_monotonic", time.monotonic() - 5)
    monkeypatch.setenv("CARETAKER_STRATA_IDLE_SECONDS", "0.2")

    with caplog.at_level("WARNING", logger="caretaker.strata"):
        await _run_watcher(0.2)

    refused = [r for r in caplog.records if "idle release refused" in r.getMessage()]
    assert len(refused) == 1
    assert fake_engine.stops >= 2  # the watcher did keep trying


async def test_watcher_survives_an_unusable_idle_budget(monkeypatch):
    """A bad knob logs and is retried: a watcher that dies holds 15 GB forever."""
    monkeypatch.setenv("CARETAKER_STRATA_IDLE_SECONDS", "soon")
    task = asyncio.create_task(strata._idle_watcher_loop())
    try:
        await asyncio.sleep(0.05)
        assert task.done() is False
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def test_watcher_cancellation_is_not_swallowed(monkeypatch):
    """Shutdown must cancel the watcher even while a release is in flight.

    ``except Exception`` in the loop must not swallow ``CancelledError``: a
    watcher that survives cancellation keeps a shutdown (and a test run) hanging.
    """
    gate = asyncio.Event()
    fake_engine = _FakeEngine(health=(True,), stop_gate=gate)
    monkeypatch.setattr(strata, "_process", fake_engine)
    monkeypatch.setattr(strata, "_last_use_monotonic", time.monotonic() - 5)
    monkeypatch.setenv("CARETAKER_STRATA_IDLE_SECONDS", "0.2")

    task = asyncio.create_task(strata._idle_watcher_loop())
    await asyncio.sleep(0.01)  # the watcher is now suspended inside stop()
    assert fake_engine.stops == 1
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


async def test_init_async_arms_one_watcher_and_shutdown_cancels_it(monkeypatch):
    """Startup arms exactly one watcher; shutdown leaves none behind."""
    await strata.init_async()
    task = strata._watcher_task
    assert task is not None

    await strata.init_async()  # idempotent: a second startup adds no task
    assert strata._watcher_task is task

    await strata.shutdown_async()
    assert strata._watcher_task is None
    assert task.cancelled() is True

    await strata.shutdown_async()  # a second shutdown is a no-op
    assert strata._watcher_task is None


# ------------------------------------------------- shutdown drain (owned engine)


async def test_shutdown_releases_the_engine_this_caretaker_started(monkeypatch):
    """A restart must not turn our own engine into one nobody can stop.

    The child handle and the idle timer live in this process. After a restart the
    replacement recognises readiness through the probe, but ``stop()`` has no
    child to sign for — so neither ``/strata/release`` nor the idle watcher could
    ever reclaim that VRAM. Draining before the handle goes away is what keeps a
    clean restart from losing ownership of an engine this caretaker spawned.
    """
    fake_engine = _FakeEngine(health=(False, True))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())

    await strata.ensure_strata()
    assert fake_engine.starts == 1  # spawned by this caretaker, not adopted
    assert strata._process is fake_engine

    await strata.shutdown_async()

    assert fake_engine.stops == 1
    assert fake_engine.drains == 1
    assert strata._last_use_monotonic is None
    assert strata._process is None


async def test_shutdown_without_an_engine_is_a_no_op(monkeypatch):
    """Nothing was ever ensured: no adapter is built, nothing is stopped."""
    await strata.shutdown_async()

    assert strata._process is None
    assert strata._last_use_monotonic is None


async def test_shutdown_leaves_an_adopted_engine_alone(monkeypatch):
    """Adoption stays correct for a stranger's engine: draining it is not ours."""
    fake_engine = _FakeEngine(health=(True,))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())

    result = await strata.ensure_strata()
    assert result["already_running"] is True

    await strata.shutdown_async()

    assert fake_engine.stops == 0


async def test_shutdown_drain_failure_does_not_break_the_shutdown(monkeypatch, caplog):
    """A failed drain is logged and swallowed: a shutdown never turns into a crash."""
    fake_engine = _FakeEngine(
        health=(False, True), stop_error=RuntimeError("group survived")
    )
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())
    await strata.ensure_strata()

    with caplog.at_level("WARNING", logger="caretaker.strata"):
        await strata.shutdown_async()  # must not raise

    assert any("could not release" in r.getMessage() for r in caplog.records)
    assert strata._process is fake_engine  # the handle is kept for a retry


async def test_shutdown_survives_an_unexpected_drain_error(monkeypatch, caplog):
    """An error outside the typed lifecycle contract is swallowed as well."""
    fake_engine = _FakeEngine(health=(False, True))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())
    await strata.ensure_strata()

    async def _boom() -> dict:
        raise RuntimeError("adapter exploded")

    monkeypatch.setattr(strata, "release_strata", _boom)
    with caplog.at_level("WARNING", logger="caretaker.strata"):
        await strata.shutdown_async()  # must not raise

    assert any("shutdown release failed" in r.getMessage() for r in caplog.records)


async def test_shutdown_drain_is_bounded(monkeypatch, caplog):
    """A stop that never returns cannot hold the shutdown open."""
    fake_engine = _FakeEngine(health=(False, True))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())
    await strata.ensure_strata()
    fake_engine.stop_gate = asyncio.Event()  # the drain now hangs
    monkeypatch.setattr(strata, "SHUTDOWN_DRAIN_TIMEOUT", 0.05, raising=False)

    started = time.monotonic()
    with caplog.at_level("WARNING", logger="caretaker.strata"):
        await strata.shutdown_async()
    elapsed = time.monotonic() - started

    assert elapsed < 1.0
    assert any("shutdown drain exceeded" in r.getMessage() for r in caplog.records)
    assert strata._process is fake_engine  # still running, but we are on our way out


# --------------------------------------------------------------- the API routes


def test_route_status_200(engine, api):
    """``GET /strata/status`` reports the flat status body."""
    engine.set_health(True)

    resp = _client().get("/strata/status", headers=AUTH)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["engine"] == "strata"
    assert body["up"] is True


def test_route_ensure_200_when_ready(engine, api):
    """``POST /strata/ensure`` answers 200 with the status once ready.

    The unload is asserted on the manager the ``api`` fixture injected through
    ``server.init``: that is the wiring this lane claims to exercise, so replacing
    ``strata._manager_getter`` here would let the test pass with
    ``_strata.init(lambda: _manager())`` removed from ``server.py`` while a
    production cold ensure fails with ``strata_unload_failed``.
    """
    resp = _client().post("/strata/ensure", headers=AUTH)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ok"] is True
    assert body["up"] is True
    assert "detail" not in body
    assert api.unloads == 1


def test_route_ensure_503_carries_the_typed_code(engine, api, monkeypatch):
    """A failed start is 503 with a flat machine-readable code (no wrapper)."""
    engine.set_health(False)
    monkeypatch.setenv("CARETAKER_STRATA_WAKE_TIMEOUT", "0.02")

    resp = _client().post("/strata/ensure", headers=AUTH)

    assert resp.status_code == 503, resp.text
    body = resp.json()
    assert body["error"] == strata.CODE_WAKE_TIMEOUT
    assert body["message"]
    assert "detail" not in body
    assert engine.stops == 1
    assert api.unloads == 1


def test_route_release_200(engine, api):
    """``POST /strata/release`` stops the engine and reports it down."""
    assert _client().post("/strata/ensure", headers=AUTH).status_code == 200

    resp = _client().post("/strata/release", headers=AUTH)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ok"] is True
    assert body["up"] is False
    assert body["released"] is True
    assert engine.stops == 1


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_route_rejects_a_wrong_key(method, path, engine, api):
    """Same auth gate as every other control route: 401 on a bad key."""
    resp = _client().request(method, path, headers={"Authorization": "Bearer wrong"})
    assert resp.status_code == 401, resp.text


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_route_requires_a_configured_key(method, path, engine, api, monkeypatch):
    """No ``CARETAKER_KEY`` at all is a 503, exactly like the other routes."""
    monkeypatch.delenv("CARETAKER_KEY")
    resp = _client().request(method, path, headers=AUTH)
    assert resp.status_code == 503, resp.text


# ------------------------------------------------- manager accessor failures


def _raising(error: BaseException):
    """An accessor that fails the way a broken caretaker singleton does."""

    def _raise():
        raise error

    return _raise


async def test_ensure_maps_a_raising_manager_accessor(monkeypatch):
    """A manager accessor that raises is a typed refusal, never a leaked 500.

    Resolution runs first, so the failure surfaces while the catalog is read; the
    accessor is the one place that failure becomes a lifecycle error.
    """
    fake_engine = _FakeEngine(health=(False, True))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(
        strata, "_manager_getter", _raising(RuntimeError("models config is unreadable"))
    )

    with pytest.raises(StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value.code == strata.CODE_MANAGER_UNAVAILABLE
    assert "models config is unreadable" in str(info.value)
    assert fake_engine.starts == 0


async def test_ensure_maps_a_raising_manager_accessor_under_the_env_override(monkeypatch):
    """The override skips the catalog, so the accessor is next reached by the unload.

    Before the fix, ``_unload_llama()`` resolved ``_manager()`` outside its
    exception handler, so this leaked as an HTTP 500 instead of a typed body.
    """
    fake_engine = _FakeEngine(health=(False, True))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(
        strata, "_manager_getter", _raising(RuntimeError("manager init failed"))
    )
    monkeypatch.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/CONFIG.json")

    with pytest.raises(StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value.code == strata.CODE_MANAGER_UNAVAILABLE
    assert "manager init failed" in str(info.value)
    assert fake_engine.starts == 0


def test_route_ensure_maps_a_raising_manager_accessor_to_503(api, monkeypatch):
    """The route reports the typed code at the top level, not a FastAPI 500."""
    monkeypatch.setattr(
        strata, "_manager_getter", _raising(RuntimeError("manager init failed"))
    )

    resp = _client().post("/strata/ensure", headers=AUTH)

    assert resp.status_code == 503, resp.text
    body = resp.json()
    assert body["error"] == strata.CODE_MANAGER_UNAVAILABLE
    assert "manager init failed" in body["message"]
    assert "detail" not in body


async def test_status_stays_answerable_with_a_raising_manager_accessor(monkeypatch):
    """The diagnostic route must not 500 on the failure it should help diagnose."""
    fake_engine = _FakeEngine(health=(True,))
    monkeypatch.setattr(strata, "_process", fake_engine)
    monkeypatch.setattr(
        strata, "_manager_getter", _raising(RuntimeError("manager init failed"))
    )

    status = await strata.status_strata()

    assert status["up"] is True
    assert status["model"] is None
    assert status["candidates"] == []
    assert status["configured"] is False


async def test_a_typed_error_from_the_manager_accessor_passes_through(monkeypatch):
    """Preserve existing lifecycle errors: a typed one is not re-wrapped."""
    original = StrataLifecycleError("engine busy", code=strata.CODE_START_CONFLICT)
    fake_engine = _FakeEngine(health=(False, True))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", _raising(original))

    with pytest.raises(StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value is original
    assert fake_engine.starts == 0

async def test_ensure_releases_basalt_before_starting_strata(monkeypatch):
    """Switching @basalt -> @strata must evict basalt, not leave it resident.

    Strata can start next to a warm basalt, so this is the silent-degradation case:
    measured, strata then allocates 15.4 GiB instead of 24.2 and serves ~66 tok/s
    instead of ~127. Nothing fails, so nothing tells the caller it paid half price
    for a model nobody is routing to.
    """
    order: list[str] = []
    fake_engine = _FakeEngine(health=(False, True), events=order)
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager(events=order))

    async def _release() -> dict:
        order.append("basalt_release")
        return {"ok": True}

    _patch_basalt_admission(monkeypatch, _release)

    await strata.ensure_strata()

    assert "basalt_release" in order, "basalt was left resident next to strata"
    assert order.index("basalt_release") < order.index("start")
    # llama goes first: it is the engine that cannot share at all.
    assert order.index("unload") < order.index("basalt_release")


async def test_ensure_refuses_to_start_when_the_basalt_release_fails(monkeypatch):
    """A basalt engine that will not stop is worse than a refused start."""
    fake_engine = _FakeEngine(health=(False, True))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())

    async def _release() -> dict:
        raise RuntimeError("SIGKILL never reached the tree")

    _patch_basalt_admission(monkeypatch, _release)

    with pytest.raises(StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value.code == strata.CODE_UNLOAD_FAILED
    assert "Basalt" in str(info.value)
    assert fake_engine.starts == 0, "a doomed start must not be attempted"


async def test_a_host_without_basalt_still_starts_strata(monkeypatch):
    """Absent configuration is not a failed release.

    Every test in this file runs without a basalt installation, so this is also the
    case that keeps the rest of the suite honest: if an unconfigured basalt could
    block a strata start, no host in that state could ever run strata.
    """
    fake_engine = _FakeEngine(health=(False, True))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())

    # The real release reports ``basalt_not_configured`` on this unconfigured
    # install; that is exactly the case that must not block a strata start.
    from caretaker import basalt as basalt_mod

    async def _release() -> dict:
        raise basalt_mod.BasaltLifecycleError("no config", code=basalt_mod.CODE_NOT_CONFIGURED)

    _patch_basalt_admission(monkeypatch, _release)

    result = await strata.ensure_strata()

    assert result["ok"] is True
    assert fake_engine.starts == 1


# ------------------------------------------------ which engine build serves (#80)
#
# ``/strata/status`` said ``"engine": "strata"`` and nothing else, so a benchmark
# row could not tell an engine upgrade from a hardware effect. The build comes
# from what is on disk: the component the profile names, resolved against the
# installed packages exactly as strata resolves it (newest, unless a rollback
# pinned a folder). These tests pin that resolution and its fail-open edges.


def _write_component(
    components: Path,
    folder: str,
    *,
    shape: str | None = "q4_lite",
    component_id: str = "strata-q4-lite",
    version: str = "0.1.81",
    build_id: str | None = "release-0.1.81-cuda13-13.0",
) -> Path:
    """One installed engine package, laid out exactly as strata installs it."""
    engine = components / "engine" if shape is None else components / "shapes" / shape / "engine"
    package = engine / folder
    package.mkdir(parents=True)
    manifest: dict = {"id": component_id, "version": version}
    if build_id is not None:
        manifest["build_id"] = build_id
    (package / "engine-component.json").write_text(json.dumps(manifest), encoding="utf-8")
    return package


def _write_profile(
    tmp_path: Path, exe: str | None = "component:strata-q4-lite/strata"
) -> Path:
    """A generated run profile, as this caretaker would write it."""
    profile = tmp_path / "operator-state" / "qwen4-35b-a3b.profile.json"
    profile.parent.mkdir(parents=True, exist_ok=True)
    document: dict = {"model_name": "qwen4-35b-a3b"}
    if exe is not None:
        document["exe"] = exe
    profile.write_text(json.dumps(document), encoding="utf-8")
    return profile


async def test_status_reports_the_installed_engine_build(tmp_path, monkeypatch):
    """The report names the build the resolved component would run (caretaker#80)."""
    components = tmp_path / "components"
    _write_component(components, "0.1.81-linux-x86_64-cuda-cuda13")
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(components))
    monkeypatch.setenv("CARETAKER_STRATA_PROFILE", str(_write_profile(tmp_path)))

    status = await strata.status_strata()

    assert status["engine"] == "strata"
    assert status["component"] == "strata-q4-lite"
    assert status["version"] == "0.1.81"
    assert status["build_id"] == "release-0.1.81-cuda13-13.0"


async def test_the_newest_installed_build_wins(tmp_path, monkeypatch):
    """Numeric version order, exactly like strata's ``_version_key`` (0.1.81 > 0.1.9)."""
    components = tmp_path / "components"
    _write_component(
        components,
        "0.1.9-linux-x86_64-cuda-cuda13",
        version="0.1.9",
        build_id="release-0.1.9-cuda13-13.0",
    )
    _write_component(components, "0.1.81-linux-x86_64-cuda-cuda13")
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(components))
    monkeypatch.setenv("CARETAKER_STRATA_PROFILE", str(_write_profile(tmp_path)))

    status = await strata.status_strata()

    assert status["version"] == "0.1.81"
    assert status["build_id"] == "release-0.1.81-cuda13-13.0"


async def test_a_pinned_build_overrides_the_newest(tmp_path, monkeypatch):
    """A manual rollback pins a folder; the report must follow it, not upgrade it."""
    components = tmp_path / "components"
    _write_component(
        components,
        "0.1.76-linux-x86_64-cuda-cuda13",
        version="0.1.76",
        build_id="release-0.1.76-cuda13-13.0",
    )
    _write_component(components, "0.1.81-linux-x86_64-cuda-cuda13")
    state = components / "shapes" / "q4_lite" / ".updates" / "state.json"
    state.parent.mkdir(parents=True)
    state.write_text(
        json.dumps({"engine": {"pinned": "0.1.76-linux-x86_64-cuda-cuda13"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(components))
    monkeypatch.setenv("CARETAKER_STRATA_PROFILE", str(_write_profile(tmp_path)))

    status = await strata.status_strata()

    assert status["version"] == "0.1.76"
    assert status["build_id"] == "release-0.1.76-cuda13-13.0"


async def test_a_pin_naming_no_installed_folder_falls_back_to_newest(tmp_path, monkeypatch):
    """A stale pin must not hide the engine: strata falls through, and so does this."""
    components = tmp_path / "components"
    _write_component(components, "0.1.81-linux-x86_64-cuda-cuda13")
    state = components / "shapes" / "q4_lite" / ".updates" / "state.json"
    state.parent.mkdir(parents=True)
    state.write_text(
        json.dumps({"engine": {"pinned": "0.1.50-linux-x86_64-cuda-cuda13"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(components))
    monkeypatch.setenv("CARETAKER_STRATA_PROFILE", str(_write_profile(tmp_path)))

    assert (await strata.status_strata())["version"] == "0.1.81"


@pytest.mark.parametrize(
    "manifest",
    [
        None,  # no manifest at all
        "{not json",  # unreadable manifest
        json.dumps({"id": "strata-engine", "version": "9.9.9"}),  # another component
    ],
)
async def test_an_unusable_component_folder_reports_none(
    tmp_path, monkeypatch, manifest
):
    """A missing/malformed/foreign manifest is ``None``, and the route still answers."""
    components = tmp_path / "components"
    package = _write_component(components, "0.1.81-linux-x86_64-cuda-cuda13")
    if manifest is None:
        (package / "engine-component.json").unlink()
    else:
        (package / "engine-component.json").write_text(manifest, encoding="utf-8")
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(components))
    monkeypatch.setenv("CARETAKER_STRATA_PROFILE", str(_write_profile(tmp_path)))

    status = await strata.status_strata()

    assert status["engine"] == "strata"
    assert status["component"] == "strata-q4-lite"
    assert status["version"] is None
    assert status["build_id"] is None


async def test_a_missing_component_folder_reports_none(tmp_path, monkeypatch):
    """A host without an installed component still gets an answerable report."""
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(tmp_path / "absent"))
    monkeypatch.setenv("CARETAKER_STRATA_PROFILE", str(_write_profile(tmp_path)))

    status = await strata.status_strata()

    assert status["version"] is None
    assert status["build_id"] is None


async def test_a_plain_path_exe_names_no_component(tmp_path, monkeypatch):
    """A hand-written profile pointing at a binary cannot be versioned from disk."""
    components = tmp_path / "components"
    _write_component(components, "0.1.81-linux-x86_64-cuda-cuda13")
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(components))
    monkeypatch.setenv(
        "CARETAKER_STRATA_PROFILE",
        str(_write_profile(tmp_path, exe="/home/flip/strata/engine/strata")),
    )

    status = await strata.status_strata()

    assert status["component"] is None
    assert status["version"] is None
    assert status["build_id"] is None


async def test_a_profile_without_an_exe_borrows_no_other_configs_build(
    tmp_path, monkeypatch
):
    """The file the engine reads is the source; the catalog is only a fallback.

    An *existing* profile that names no component is not silently resolved from a
    catalog entry, even though the model is known: that version would describe a
    config the engine did not read, which is exactly the wrong fact for a
    benchmark row. Only a profile that cannot be read at all falls back.
    """
    components = tmp_path / "components"
    _write_component(components, "0.1.81-linux-x86_64-cuda-cuda13")
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(components))
    profile = _write_profile(tmp_path, exe=None)
    # The resolved target makes the model available to the report — the exact
    # situation in which the catalog fallback used to answer for the profile.
    monkeypatch.setattr(
        strata,
        "_resolved_target",
        strata._StartTarget(model="qwen4-35b-a3b", profile=profile, source="model"),
    )
    entry = {
        **_CATALOG["qwen4-35b-a3b"],
        "strata": {
            **_CATALOG["qwen4-35b-a3b"]["strata"],
            "exe": "component:strata-q4-lite/strata",
        },
    }
    monkeypatch.setattr(
        strata, "_manager_getter", lambda: _FakeManager(models={"qwen4-35b-a3b": entry})
    )

    status = await strata.status_strata()

    assert status["model"] == "qwen4-35b-a3b"
    assert status["profile"] == str(profile)
    assert status["version"] is None


async def test_the_catalog_exe_resolves_while_no_profile_exists(tmp_path, monkeypatch):
    """A cold caretaker has no generated profile; the catalog still names the component."""
    components = tmp_path / "components"
    _write_component(components, "0.1.81-linux-x86_64-cuda-cuda13")
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(components))
    entry = {
        **_CATALOG["qwen4-35b-a3b"],
        "strata": {
            **_CATALOG["qwen4-35b-a3b"]["strata"],
            "exe": "component:strata-q4-lite/strata",
        },
    }
    monkeypatch.setattr(
        strata, "_manager_getter", lambda: _FakeManager(models={"qwen4-35b-a3b": entry})
    )

    status = await strata.status_strata()

    assert status["profile"] is not None
    assert not Path(status["profile"]).exists()  # the predicted profile is not written
    assert status["version"] == "0.1.81"
    assert status["build_id"] == "release-0.1.81-cuda13-13.0"


async def test_an_adopted_engine_reports_no_build(tmp_path, monkeypatch):
    """An unknown model cannot borrow the catalog's build for a stranger's engine."""
    components = tmp_path / "components"
    _write_component(components, "0.1.81-linux-x86_64-cuda-cuda13")
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(components))
    fake_engine = _FakeEngine(health=(True,))
    monkeypatch.setattr(strata, "_process", fake_engine)
    entry = {
        **_CATALOG["qwen4-35b-a3b"],
        "strata": {
            **_CATALOG["qwen4-35b-a3b"]["strata"],
            "exe": "component:strata-q4-lite/strata",
        },
    }
    monkeypatch.setattr(
        strata, "_manager_getter", lambda: _FakeManager(models={"qwen4-35b-a3b": entry})
    )

    status = await strata.status_strata()

    assert status["up"] is True
    assert status["profile_source"] == "unknown"
    assert status["component"] is None
    assert status["version"] is None


async def test_an_upgrade_does_not_relabel_a_running_engine(tmp_path, monkeypatch):
    """The report describes the process, not the folder an upgrade just filled.

    A model upgrade stages the new package before the engine restarts. Re-resolving
    on every status read would report 0.1.81 for a process still serving 0.1.76 —
    the exact confusion caretaker#80 exists to remove.
    """
    components = tmp_path / "components"
    _write_component(
        components,
        "0.1.76-linux-x86_64-cuda-cuda13",
        version="0.1.76",
        build_id="release-0.1.76-cuda13-13.0",
    )
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(components))
    entry = {
        **_CATALOG["qwen4-35b-a3b"],
        "strata": {
            **_CATALOG["qwen4-35b-a3b"]["strata"],
            "exe": "component:strata-q4-lite/strata",
        },
    }
    fake_engine = _FakeEngine(health=(False, True))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(
        strata, "_manager_getter", lambda: _FakeManager(models={"qwen4-35b-a3b": entry})
    )

    await strata.ensure_strata()
    assert strata._launch_build["version"] == "0.1.76"

    # The upgrade lands while the engine keeps serving.
    _write_component(components, "0.1.81-linux-x86_64-cuda-cuda13")

    status = await strata.status_strata()

    assert status["up"] is True
    assert status["version"] == "0.1.76"
    assert status["build_id"] == "release-0.1.76-cuda13-13.0"

    # A restart drops the frozen build; from then on the newest is what runs.
    await strata.release_strata()
    assert strata._launch_build is None
    assert (await strata.status_strata())["version"] == "0.1.81"


async def test_a_failed_readiness_probe_does_not_swap_in_a_newer_build(
    tmp_path, monkeypatch
):
    """Ownership, not readiness, decides which identity is reported.

    A probe failure is not a restart: the process this caretaker launched may
    still be loading or briefly unreachable. Falling back to the installed set
    there would report the package an upgrade just staged for the old process.
    """
    components = tmp_path / "components"
    _write_component(
        components,
        "0.1.76-linux-x86_64-cuda-cuda13",
        version="0.1.76",
        build_id="release-0.1.76-cuda13-13.0",
    )
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(components))
    entry = {
        **_CATALOG["qwen4-35b-a3b"],
        "strata": {
            **_CATALOG["qwen4-35b-a3b"]["strata"],
            "exe": "component:strata-q4-lite/strata",
        },
    }
    fake_engine = _FakeEngine(health=(False, True))
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(
        strata, "_manager_getter", lambda: _FakeManager(models={"qwen4-35b-a3b": entry})
    )
    await strata.ensure_strata()
    _write_component(components, "0.1.81-linux-x86_64-cuda-cuda13")

    fake_engine.set_health(False)  # a temporary probe failure, not a restart
    status = await strata.status_strata()

    assert status["up"] is False
    assert status["version"] == "0.1.76"
    assert status["build_id"] == "release-0.1.76-cuda13-13.0"


async def test_an_upgrade_during_the_start_is_not_frozen_onto_it(tmp_path, monkeypatch):
    """The identity is read before the spawn, not after the (slow) readiness wait.

    A cold start takes a minute here. If the capture ran after readiness, the
    package an upgrade installed *during that wait* would be frozen onto the
    process that is already starting from the old one.
    """
    components = tmp_path / "components"
    _write_component(
        components,
        "0.1.76-linux-x86_64-cuda-cuda13",
        version="0.1.76",
        build_id="release-0.1.76-cuda13-13.0",
    )
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(components))
    entry = {
        **_CATALOG["qwen4-35b-a3b"],
        "strata": {
            **_CATALOG["qwen4-35b-a3b"]["strata"],
            "exe": "component:strata-q4-lite/strata",
        },
    }
    gate = asyncio.Event()
    fake_engine = _FakeEngine(health=(False, True), health_gate=gate, health_gate_from=2)
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(
        strata, "_manager_getter", lambda: _FakeManager(models={"qwen4-35b-a3b": entry})
    )

    ensure = asyncio.create_task(strata.ensure_strata())
    try:
        # Wait until the start is parked on its readiness probe; a start that
        # fails or finishes early must fail this test, not hang it.
        for _ in range(5000):
            if fake_engine.health_calls >= 2 or ensure.done():
                break
            await asyncio.sleep(0)
        assert fake_engine.health_calls >= 2, "the start never reached its readiness probe"
        _write_component(components, "0.1.81-linux-x86_64-cuda-cuda13")
        gate.set()
        await ensure
    finally:
        if not ensure.done():
            ensure.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await ensure

    assert strata._launch_build["version"] == "0.1.76"
    assert (await strata.status_strata())["version"] == "0.1.76"


def test_the_route_reports_the_build_and_keeps_its_status_contract(
    api, tmp_path, monkeypatch
):
    """``/strata/status`` stays 200 and carries the build next to the old keys."""
    components = tmp_path / "components"
    _write_component(components, "0.1.81-linux-x86_64-cuda-cuda13")
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(components))
    monkeypatch.setenv("CARETAKER_STRATA_PROFILE", str(_write_profile(tmp_path)))

    response = _client().get("/strata/status", headers=AUTH)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["engine"] == "strata"
    assert body["version"] == "0.1.81"
    assert body["build_id"] == "release-0.1.81-cuda13-13.0"
    assert body["component"] == "strata-q4-lite"


@pytest.mark.skipif(os.name == "nt", reason="the Windows folder rule is not exercised here")
def test_the_components_dir_rule_matches_strata(tmp_path, monkeypatch):
    """Same rule as strata's ``handover.components_dir``: explicit, then XDG, then home."""
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(tmp_path / "explicit"))
    assert strata._components_dir() == tmp_path / "explicit"

    monkeypatch.delenv("STRATA_COMPONENTS_DIR")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    assert strata._components_dir() == tmp_path / "data" / "strata" / "components"

    monkeypatch.delenv("XDG_DATA_HOME")
    assert strata._components_dir() == (
        Path.home() / ".local" / "share" / "strata" / "components"
    )
