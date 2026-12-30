"""A concurrent ensure is refused, bounded and typed — never an unbounded queue.

Measured 2026-12-09 (caretaker#65): one model switch held the llama lifecycle
lock for ~127 s, and every ``/strata/ensure`` issued in that window waited in
silence until the caller's own deadline expired. The caller reported "caretaker
alive but unresponsive", then a model load crash; caretaker's journal showed the
switch and no hint that requests were waiting on it.

These pins cover the three surfaces that wait on that lock:

* ``POST /ensure`` — ``switch_model`` holds it for the whole switch;
* ``POST /strata/ensure`` and ``POST /basalt/ensure`` — their cold start unloads
  llama-server first, so they wait on the same lock through ``unload()``.

What is pinned:

1. A request that would wait past its budget is refused with the typed
   ``409 lifecycle_busy`` — fast, naming the operation in flight, with
   ``Retry-After`` — and nothing was attempted.
2. A request whose wait fits its budget is still served normally: the bound must
   never turn a legitimate short overlap into a failure.
3. The internal callers without a budget (the Comfy eviction hook, the watchdog)
   keep the historical unbounded wait.
4. The wait and the refusal are logged, so the journal carries the signal.

The route pins hold the *real* manager's lifecycle lock and call the route in
the same event loop (``httpx.ASGITransport``), which is the shape of the
incident: a switch in flight, an ensure arriving behind it.

Everything here is hermetic: a real ``Caretaker`` backed by ``FakeServerProcess``
on a tmp deployment, process doubles for the other engines, no backend, no
engine, no socket (the autouse ``io_guard`` fails closed on one).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from caretaker import basalt as basalt_mod
from caretaker import server, strata
from caretaker.manager_llamacpp import (
    AdmissionBudget,
    Caretaker,
    LifecycleBusyError,
)

from test_phase_a import FakeServerProcess, _make_manager
from test_phase_a import patch_paths as patch_paths  # noqa: PLC0414 - fixture reuse
from test_strata_profile import STRATA_ENGINE_INPUTS

AUTH = {"Authorization": "Bearer test-secret"}

MODEL = {"path": "/home/flip/models/minimal.gguf", "context": 4096}

#: One complete strata-capable entry: a lifecycle test still resolves a real
#: profile, so the catalog has to be one the generator accepts.
STRATA_CATALOG: dict[str, Any] = {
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

SWITCH_HOLDER = "switch_model qwen4-35b-a3b"


# --------------------------------------------------------------------- helpers
@contextlib.asynccontextmanager
async def _holding(
    mgr: Caretaker, operation: str = SWITCH_HOLDER
) -> AsyncIterator[None]:
    """Hold the manager's lifecycle lock as ``operation``, exactly as a switch does.

    The guard (not the bare lock) is used so the holder is recorded: that is the
    state the refusal and the log lines have to name.
    """
    guard = mgr._hold_lifecycle(operation)
    await guard.__aenter__()
    try:
        yield
    finally:
        await guard.__aexit__(None, None, None)


async def _release_after(seconds: float, event: asyncio.Event) -> None:
    """Let a held lifecycle operation finish ``seconds`` from now."""
    await asyncio.sleep(seconds)
    event.set()


@contextlib.asynccontextmanager
async def _client() -> AsyncIterator[httpx.AsyncClient]:
    """Call the real ASGI app in THIS event loop, so a held lock is really held.

    ``TestClient`` runs the app in a portal thread with its own event loop, which
    cannot share an ``asyncio.Lock``; the incident is a same-loop concurrency
    story, so the lock is taken here and the request is made here.
    """
    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://caretaker") as client:
        yield client


def _manager(tmp_path: Path, models: dict[str, Any] | None = None) -> tuple[Caretaker, FakeServerProcess]:
    """A real manager on a fake backend, with the lifecycle I/O stubbed."""
    proc = FakeServerProcess()
    mgr = _make_manager(
        tmp_path,
        process=proc,
        models=models or {"minimal": dict(MODEL)},
        health_polls=3,
        health_interval=0.0,
    )
    return mgr, proc


# -------------------------------------------------------------------- fixtures
@pytest.fixture(autouse=True)
def control_key(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The routes' auth gate, and no injected manager left behind for other tests."""
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    yield
    server.init(None)


@pytest.fixture
def strata_surface(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """A clean Strata surface whose engine is never ready and is never spawned."""
    monkeypatch.setattr(strata, "_process", None)
    monkeypatch.setattr(strata, "_process_profile", None, raising=False)
    monkeypatch.setattr(strata, "_resolved_target", None, raising=False)
    monkeypatch.setattr(strata, "_owns_engine", False, raising=False)
    monkeypatch.setattr(strata, "_launch_build", None, raising=False)
    monkeypatch.setattr(strata, "_last_use_monotonic", None)
    monkeypatch.setattr(strata, "_watcher_task", None, raising=False)
    # A lifecycle lock per test: an asyncio primitive binds to the first loop
    # that CONTENDS on it, and pytest-asyncio hands every test a fresh loop.
    monkeypatch.setattr(strata, "_lifecycle_lock", asyncio.Lock())
    monkeypatch.setattr(strata, "READY_POLL_SECONDS", 0.001)
    monkeypatch.delenv("CARETAKER_STRATA_IDLE_SECONDS", raising=False)
    monkeypatch.delenv("CARETAKER_STRATA_WAKE_TIMEOUT", raising=False)
    monkeypatch.delenv("CARETAKER_STRATA_PROFILE", raising=False)
    # Profile generation writes into the state dir; keep it out of the operator's.
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))

    class _NeverStartedEngine:
        """The engine a busy start must never reach."""

        starts = 0

        async def health_ok(self, url: str | None = None) -> bool:
            return False

        def build_argv(self) -> list[str]:
            return ["strata", "serve", "--profile", "config.json"]

        async def start(self) -> None:
            type(self).starts += 1
            raise AssertionError("the busy refusal must come before any spawn")

        async def stop(self) -> None:
            return None

    engine = _NeverStartedEngine()
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: engine)
    return engine


@pytest.fixture
def basalt_surface(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A basalt surface that would start here, minus the engine itself.

    The installation and the port probes are answered for the test: the subject
    is the llama lifecycle wait in front of the start, not basalt's own launch
    validation (which ``test_basalt_lifecycle.py`` owns).
    """
    monkeypatch.setattr(basalt_mod, "_lock", asyncio.Lock())
    for name in ("_process", "_pgid", "_capture_task", "_launch_version"):
        monkeypatch.setattr(basalt_mod, name, None)
    for name in ("_anchor_seen", "_owns_engine", "_ready", "_launch_version_known"):
        monkeypatch.setattr(basalt_mod, name, False)
    # #92 replaced the ``_served_model`` bookkeeping with the live engine payload, so
    # only the idle clock is reset here.
    monkeypatch.setattr(basalt_mod, "_last_use", None)
    monkeypatch.setattr(basalt_mod, "base_url", lambda: "http://127.0.0.1:11470")
    # Alias validation reads the config before any probe; declare the aliases these
    # tests request so the surface remains hermetic.
    config = tmp_path / "basalt_config.json"
    config.write_text(
        json.dumps(
            {
                "version": 2,
                "models": [
                    {"alias": "qwen4-35b-a3b", "model": "qwen4-35b-a3b.basalt"},
                    {
                        "alias": "qwen4-35b-a3b-abliterated",
                        "model": "qwen4-35b-a3b-abliterated.basalt",
                    },
                ],
                "server": {"host": "127.0.0.1", "port": 11470},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", str(config))

    async def _not_serving() -> bool:
        return False

    async def _port_silent() -> bool:
        return False

    monkeypatch.setattr(basalt_mod, "_serving", _not_serving)
    monkeypatch.setattr(basalt_mod, "_port_answers", _port_silent)
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)


# ------------------------------------------------- the manager's admission policy
async def test_switch_model_refuses_after_its_budget_instead_of_queueing(
    tmp_path: Path, patch_paths: None
) -> None:
    """The 2026-12-09 shape: the lock is held, so the ensure is refused, fast.

    ``proc.events`` is the "nothing was attempted" assertion: a refusal must cost
    no llama lifecycle action at all (an unbounded wait would have started the
    switch when the lock finally came free).
    """
    mgr, proc = _manager(tmp_path)

    async with _holding(mgr):
        started = time.monotonic()
        with pytest.raises(LifecycleBusyError) as caught:
            await mgr.switch_model("minimal", wait_budget=0.05)
        elapsed = time.monotonic() - started

    exc = caught.value
    assert exc.holder == SWITCH_HOLDER
    assert exc.wait_budget == 0.05
    assert SWITCH_HOLDER in str(exc)
    assert 0.04 <= elapsed < 2.0, f"the wait must be bounded, waited {elapsed:.3f}s"
    assert proc.events == []
    assert proc.stop_calls == 0
    assert mgr.current_model is None


async def test_a_zero_budget_refuses_a_held_lock_and_still_serves_a_free_one(
    tmp_path: Path, patch_paths: None
) -> None:
    """``0`` = never queue. A FREE lock must not be misreported as busy.

    ``asyncio.wait_for(coro, 0)`` cancels the wrapped acquire before it runs, so a
    zero budget needs its own non-blocking path; this pins that it was taken.
    """
    mgr, proc = _manager(tmp_path)

    async with _holding(mgr):
        started = time.monotonic()
        with pytest.raises(LifecycleBusyError):
            await mgr.switch_model("minimal", wait_budget=0)
        assert time.monotonic() - started < 0.05

    assert await mgr.switch_model("minimal", wait_budget=0) is True
    assert "start" in proc.events


async def test_a_wait_that_fits_its_budget_is_still_served(
    tmp_path: Path, patch_paths: None
) -> None:
    """The bound must not turn a legitimate short overlap into a failure.

    A concurrent no-op verify overlaps a request by milliseconds; refusing that
    would make this change a regression for every caller.
    """
    mgr, proc = _manager(tmp_path)
    release = asyncio.Event()

    async def _holder() -> None:
        async with _holding(mgr):
            await release.wait()

    holder_task = asyncio.create_task(_holder())
    releaser = asyncio.create_task(_release_after(0.05, release))
    for _ in range(500):
        if mgr._lifecycle_lock.locked():
            break
        await asyncio.sleep(0)
    assert mgr._lifecycle_lock.locked(), "the holder must own the lock before the request"

    try:
        assert await mgr.switch_model("minimal", wait_budget=5.0) is True
    finally:
        await holder_task
        await releaser

    assert "start" in proc.events


async def test_unload_refuses_after_its_budget(
    tmp_path: Path, patch_paths: None
) -> None:
    """The engine surfaces' path: their llama unload waits on the same lock."""
    mgr, proc = _manager(tmp_path)

    async with _holding(mgr):
        with pytest.raises(LifecycleBusyError) as caught:
            await mgr.unload(wait_budget=0.02)

    assert caught.value.holder == SWITCH_HOLDER
    assert proc.events == []
    assert mgr.is_unloaded is True


async def test_internal_callers_without_a_budget_keep_the_historical_wait(
    tmp_path: Path, patch_paths: None
) -> None:
    """The Comfy eviction hook and the watchdog have no client deadline to protect."""
    mgr, proc = _manager(tmp_path)
    release = asyncio.Event()

    async def _holder() -> None:
        async with _holding(mgr):
            await release.wait()

    holder_task = asyncio.create_task(_holder())
    releaser = asyncio.create_task(_release_after(0.05, release))
    for _ in range(500):
        if mgr._lifecycle_lock.locked():
            break
        await asyncio.sleep(0)
    assert mgr._lifecycle_lock.locked()

    try:
        await mgr.unload()  # no budget: waits for the operation, as before
    finally:
        await holder_task
        await releaser

    assert proc.stop_calls == 1
    assert mgr.is_unloaded is True


async def test_the_wait_and_the_refusal_are_logged(
    tmp_path: Path, patch_paths: None, caplog: pytest.LogCaptureFixture
) -> None:
    """The journal must carry the signal the incident was missing entirely."""
    mgr, _proc = _manager(tmp_path)

    async with _holding(mgr):
        with caplog.at_level(logging.INFO, logger="caretaker.manager"):
            with pytest.raises(LifecycleBusyError):
                await mgr.switch_model("minimal", wait_budget=0.02)

    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "is waiting for switch_model qwen4-35b-a3b" in message for message in messages
    ), messages
    assert any(
        "gave up after a 0.02s budget" in message
        and "switch_model qwen4-35b-a3b" in message
        for message in messages
    ), messages


# ------------------------------------------------------ the control-API surfaces
async def test_api_ensure_refuses_fast_while_a_switch_holds_the_lock(
    tmp_path: Path, patch_paths: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``POST /ensure`` answers a typed 409 instead of queueing behind the switch."""
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "0.05")
    mgr, proc = _manager(tmp_path)
    server.init(mgr)

    async with _holding(mgr), _client() as client:
        started = time.monotonic()
        resp = await client.post("/ensure", json={"model": "minimal"}, headers=AUTH)
        elapsed = time.monotonic() - started

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == "lifecycle_busy"
    assert body["holder"] == SWITCH_HOLDER
    assert SWITCH_HOLDER in body["message"]
    assert body["retry_after_seconds"] == server.BUSY_RETRY_AFTER_SECONDS
    assert resp.headers["Retry-After"] == str(server.BUSY_RETRY_AFTER_SECONDS)
    assert "detail" not in body  # repo contract: flat, top-level error bodies
    assert elapsed < 1.0, f"the refusal must be fast, took {elapsed:.3f}s"
    assert proc.events == []


async def test_api_ensure_refuses_an_unlabeled_holder_too(
    tmp_path: Path, patch_paths: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A raw holder is still refused; the body says so instead of inventing a name."""
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "0.05")
    mgr, _proc = _manager(tmp_path)
    server.init(mgr)

    async with mgr._lifecycle_lock, _client() as client:
        resp = await client.post("/ensure", json={"model": "minimal"}, headers=AUTH)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == "lifecycle_busy"
    assert body["holder"] is None
    assert "another lifecycle operation" in body["message"]


async def test_api_ensure_still_answers_200_with_the_unchanged_shape(
    tmp_path: Path, patch_paths: None
) -> None:
    """No lifecycle operation running: the 200 contract is untouched (add-only)."""
    mgr, _proc = _manager(tmp_path)
    server.init(mgr)

    async with _client() as client:
        resp = await client.post("/ensure", json={"model": "minimal"}, headers=AUTH)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert set(body) == {
        "ok",
        "loaded_model",
        "fresh_load",
        "vision_enabled",
        "launched_context",
        "needs_reload",
    }
    assert body["ok"] is True
    assert body["loaded_model"] == "minimal"
    assert body["fresh_load"] is True
    assert body["vision_enabled"] is False
    assert body["needs_reload"] is False


async def test_api_strata_ensure_refuses_fast_while_the_llama_lifecycle_is_busy(
    tmp_path: Path,
    patch_paths: None,
    monkeypatch: pytest.MonkeyPatch,
    strata_surface: Any,
) -> None:
    """A Strata cold start unloads llama-server first, so it waits on that lock."""
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "0.05")
    mgr, _proc = _manager(tmp_path, models=dict(STRATA_CATALOG))
    server.init(mgr)

    async with _holding(mgr), _client() as client:
        started = time.monotonic()
        resp = await client.post("/strata/ensure", headers=AUTH)
        elapsed = time.monotonic() - started

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == "lifecycle_busy"
    assert body["holder"] == SWITCH_HOLDER
    assert resp.headers["Retry-After"] == str(server.BUSY_RETRY_AFTER_SECONDS)
    assert elapsed < 1.0, f"the refusal must be fast, took {elapsed:.3f}s"
    assert strata_surface.starts == 0


async def test_api_strata_ensure_refuses_busy_before_the_vram_diagnostic(
    tmp_path: Path,
    patch_paths: None,
    monkeypatch: pytest.MonkeyPatch,
    strata_surface: Any,
) -> None:
    """A busy llama lifecycle lock is answered before the diagnostics-only probe.

    The VRAM probe can spend its own timeout (2 s default, 30 s configured) and
    never gates a start. A request that will be refused for a busy lifecycle must
    not wait for that probe first (caretaker#93 item 3).
    """
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "0.05")
    measured: list[str] = []

    async def _slow_probe() -> dict:
        measured.append("measure")
        await asyncio.sleep(2.0)
        return {
            "at": "1970-01-01T00:00:00Z",
            "cards": [{"index": 0, "free_mb": 8000}],
            "total_free_mb": 8000,
            "reason": None,
        }

    monkeypatch.setattr(strata, "_measure_free_vram", _slow_probe)
    mgr, _proc = _manager(tmp_path, models=dict(STRATA_CATALOG))
    server.init(mgr)

    async with _holding(mgr), _client() as client:
        started = time.monotonic()
        resp = await client.post("/strata/ensure", headers=AUTH)
        elapsed = time.monotonic() - started

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == "lifecycle_busy"
    assert body["holder"] == SWITCH_HOLDER
    assert resp.headers["Retry-After"] == str(server.BUSY_RETRY_AFTER_SECONDS)
    assert elapsed < 1.0, (
        f"the busy refusal must come before the probe, took {elapsed:.3f}s"
    )
    assert measured == [], "the diagnostics-only VRAM probe ran before admission"
    assert strata_surface.starts == 0


async def test_api_basalt_ensure_refuses_fast_while_the_llama_lifecycle_is_busy(
    tmp_path: Path,
    patch_paths: None,
    monkeypatch: pytest.MonkeyPatch,
    basalt_surface: None,
) -> None:
    """Same shape for the other engine that unloads llama-server before its start."""
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "0.05")
    mgr, _proc = _manager(tmp_path)
    server.init(mgr)

    async with _holding(mgr), _client() as client:
        started = time.monotonic()
        resp = await client.post("/basalt/ensure", headers=AUTH)
        elapsed = time.monotonic() - started

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == "lifecycle_busy"
    assert body["holder"] == SWITCH_HOLDER
    assert resp.headers["Retry-After"] == str(server.BUSY_RETRY_AFTER_SECONDS)
    assert elapsed < 1.0, f"the refusal must be fast, took {elapsed:.3f}s"


async def test_strata_ensure_hands_its_budget_to_the_llama_unload(
    monkeypatch: pytest.MonkeyPatch, strata_surface: Any
) -> None:
    """The surface forwards the ensure's budget, and the refusal escapes unwrapped.

    ``strata._unload_llama`` wraps any unload failure into ``strata_unload_failed``;
    a *busy* lock is not that, so it must reach the route as itself (409, not 503).
    """
    seen: list[float | None] = []

    class _Manager:
        models = STRATA_CATALOG

        @contextlib.asynccontextmanager
        async def admit_unload(self, *, wait_budget: float | None = None):
            seen.append(wait_budget)
            raise LifecycleBusyError(
                "busy", holder=SWITCH_HOLDER, wait_budget=wait_budget or 0.0
            )
            yield  # pragma: no cover - the admission refuses before yielding

        async def unload(self, *, wait_budget: float | None = None) -> None:
            async with self.admit_unload(wait_budget=wait_budget):
                pass  # pragma: no cover - the admission refuses before yielding

    monkeypatch.setattr(strata, "_manager_getter", lambda: _Manager())

    with pytest.raises(LifecycleBusyError):
        await strata.ensure_strata(wait_budget=12.5)

    # Only what is LEFT of the request's budget reaches the llama stage: the
    # surface lock has already spent part of it (caretaker#65 review).
    assert len(seen) == 1
    assert seen[0] is not None
    assert 12.0 <= seen[0] < 12.5


async def test_basalt_ensure_hands_its_budget_to_the_llama_unload(
    monkeypatch: pytest.MonkeyPatch, basalt_surface: None
) -> None:
    """Same pass-through for the basalt start, with the same unwrapped refusal."""
    seen: list[float | None] = []

    class _Manager:
        def admit_unload(self, *, wait_budget: float | None = None):
            seen.append(wait_budget)
            raise LifecycleBusyError(
                "busy", holder=SWITCH_HOLDER, wait_budget=wait_budget or 0.0
            )

    monkeypatch.setattr(basalt_mod, "_manager_getter", lambda: _Manager())

    with pytest.raises(LifecycleBusyError):
        await basalt_mod.ensure_basalt(wait_budget=12.5)

    # Only what is LEFT of the request's budget reaches the llama stage.
    assert len(seen) == 1
    assert seen[0] is not None
    assert 12.0 <= seen[0] < 12.5


async def test_a_waited_acquisition_names_the_operation_it_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patch_paths: None, caplog
) -> None:
    """The "acquired after N s" log must name the holder it waited for.

    The holder is cleared before the previous operation releases and set again only
    after a new one acquires, so resolving it *after* the wait always logged "None
    released it" (caretaker#65 review 15). The label is snapshotted before the wait.
    """
    manager, _proc = _manager(tmp_path)

    async def slow_switch() -> None:
        async with manager._hold_lifecycle("switch_model model-a"):
            await asyncio.sleep(0.15)

    holder_task = asyncio.create_task(slow_switch())
    await asyncio.sleep(0.02)  # the holder is in place
    try:
        with caplog.at_level(logging.INFO, logger="caretaker.manager"):
            # A bounded wait is what logs; ``None`` is the historical unbounded path.
            await manager._hold_lifecycle(
                "ensure model-b", wait_budget=5.0
            ).__aenter__()
    finally:
        await holder_task

    messages = [r.getMessage() for r in caplog.records]
    acquired = [m for m in messages if "acquired the" in m]
    assert acquired, messages
    assert "switch_model model-a" in acquired[0], acquired[0]
    assert "None" not in acquired[0], acquired[0]


# ------------------------------------------------------------------- the knob
def test_the_shipped_budget_answers_before_a_callers_control_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default must let the typed 409 out before the client gives up (round 11).

    A caller's ordinary control call uses a 5 s timeout, so a default at or above it
    would make a concurrent ensure wait past the client's own deadline — the
    transport error this knob exists to remove. Deployments with a verified longer
    activation budget raise the knob explicitly instead.
    """
    monkeypatch.delenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", raising=False)

    budget = server.lifecycle_wait_seconds()

    assert budget == 2.0
    assert budget < 5.0, "the shipped budget must fit inside a 5 s control timeout"


# ------------------------------------------------------------------- the knob
def test_lifecycle_wait_budget_is_read_at_call_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unset → the shipped default; a valid override is honoured, ``0`` included."""
    monkeypatch.delenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", raising=False)
    assert server.lifecycle_wait_seconds() == server.DEFAULT_LIFECYCLE_WAIT_SECONDS

    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "150")
    assert server.lifecycle_wait_seconds() == 150.0

    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "0")
    assert server.lifecycle_wait_seconds() == 0


@pytest.mark.parametrize("raw", ["soon", "nan", "inf", "-1"])
def test_an_unusable_wait_budget_falls_back_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, raw: str
) -> None:
    """A budget that silently became infinite would restore the unbounded wait."""
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", raw)

    with caplog.at_level(logging.WARNING, logger="caretaker.server"):
        value = server.lifecycle_wait_seconds()

    assert value == server.DEFAULT_LIFECYCLE_WAIT_SECONDS
    assert any(
        "CARETAKER_LIFECYCLE_WAIT_SECONDS" in record.getMessage()
        for record in caplog.records
    )


# ------------------------------- one budget per request, however many locks it takes
# Review round 1 (verified-bug): a cold engine ensure takes its own surface lock
# *and* the llama lock. Bounding only the llama wait gave every queued request a
# fresh budget per stage, so the N-th waiter behind one switch waited ~N * budget
# (surface lock: unbounded; then a full llama budget). The pins below hold the
# whole request to one budget.

async def test_the_admission_budget_is_spent_by_whatever_it_waits_on() -> None:
    """``remaining()`` is a deadline, not a per-stage allowance."""
    budget = AdmissionBudget(1.0, operation="test")
    first = budget.remaining()
    await asyncio.sleep(0.05)
    second = budget.remaining()

    assert first is not None and second is not None
    assert second < first
    assert second >= 0.0
    # ``None`` is the unbounded internal caller: it never expires.
    assert AdmissionBudget(None, operation="test").remaining() is None


async def test_an_expired_budget_still_takes_a_free_lock() -> None:
    """``0`` refuses a HELD lock and never a free one (the ``wait_for(coro, 0)`` trap)."""
    budget = AdmissionBudget(0, operation="test")
    lock = asyncio.Lock()

    await budget.acquire(lock, holder=None, lock_label="test lock")
    lock.release()

    await lock.acquire()
    try:
        with pytest.raises(LifecycleBusyError) as caught:
            await budget.acquire(lock, holder=None, lock_label="test lock")
    finally:
        lock.release()

    assert caught.value.holder is None
    assert "test lock" in str(caught.value)


async def test_a_queued_strata_ensure_is_refused_within_its_budget(
    strata_surface: Any,
) -> None:
    """Queueing on the SURFACE lock is admission too, and it is bounded.

    Before the fix this call waited on ``strata._lifecycle_lock`` with no timeout
    at all; the test's own ``wait_for`` is the guard that turns that into a
    failure instead of a hang.
    """
    async with strata._lifecycle_lock:
        started = time.monotonic()
        with pytest.raises(LifecycleBusyError) as caught:
            await asyncio.wait_for(strata.ensure_strata(wait_budget=0.05), timeout=1.0)
        elapsed = time.monotonic() - started

    assert elapsed < 0.5, f"the surface-lock wait must be bounded, took {elapsed:.3f}s"
    assert caught.value.holder == "another strata lifecycle operation"
    assert "strata lifecycle lock" in str(caught.value)


async def test_only_the_remaining_budget_reaches_the_llama_stage(
    monkeypatch: pytest.MonkeyPatch, strata_surface: Any
) -> None:
    """A surface-lock wait is charged to the request instead of granted on top."""
    seen: list[float | None] = []

    class _Manager:
        models = STRATA_CATALOG

        @contextlib.asynccontextmanager
        async def admit_unload(self, *, wait_budget: float | None = None):
            seen.append(wait_budget)
            raise LifecycleBusyError(
                "busy", holder=SWITCH_HOLDER, wait_budget=wait_budget or 0.0
            )
            yield  # pragma: no cover - the admission refuses before yielding

        async def unload(self, *, wait_budget: float | None = None) -> None:
            async with self.admit_unload(wait_budget=wait_budget):
                pass  # pragma: no cover - the admission refuses before yielding

    monkeypatch.setattr(strata, "_manager_getter", lambda: _Manager())
    release = asyncio.Event()

    async def _holder() -> None:
        async with strata._lifecycle_lock:
            await release.wait()

    holder_task = asyncio.create_task(_holder())
    for _ in range(500):
        if strata._lifecycle_lock.locked():
            break
        await asyncio.sleep(0)
    releaser = asyncio.create_task(_release_after(0.15, release))

    try:
        with pytest.raises(LifecycleBusyError):
            await strata.ensure_strata(wait_budget=1.0)
    finally:
        await holder_task
        await releaser

    # A FRESH budget would arrive as exactly 1.0 — the defect. The surface wait
    # must have consumed ~0.15 of it.
    assert len(seen) == 1
    assert seen[0] is not None
    assert 0.5 <= seen[0] < 0.95, seen


async def test_concurrent_strata_ensures_share_one_budget(
    tmp_path: Path,
    patch_paths: None,
    monkeypatch: pytest.MonkeyPatch,
    strata_surface: Any,
) -> None:
    """Five ensures queued behind one switch finish inside ONE budget, not five.

    Before the fix the N-th waiter spent a full budget on the surface lock and
    then received another full budget for the llama lock: request five answered
    at ~5x the budget. Every request here must be answered inside the budget.
    """
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "0.1")
    mgr, _proc = _manager(tmp_path, models=dict(STRATA_CATALOG))
    server.init(mgr)

    async with _holding(mgr), _client() as client:
        started = time.monotonic()
        responses = await asyncio.gather(
            *(client.post("/strata/ensure", headers=AUTH) for _ in range(5))
        )
        elapsed = time.monotonic() - started

    assert [response.status_code for response in responses] == [409] * 5, [
        response.text for response in responses
    ]
    assert {response.json()["error"] for response in responses} == {"lifecycle_busy"}
    assert elapsed < 0.3, (
        f"5 queued ensures must share one 0.1s budget, took {elapsed:.3f}s"
    )
    assert strata_surface.starts == 0


async def test_concurrent_basalt_ensures_share_one_budget(
    tmp_path: Path,
    patch_paths: None,
    monkeypatch: pytest.MonkeyPatch,
    basalt_surface: None,
) -> None:
    """The same for the other engine surface: one budget for the whole queue."""
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "0.1")
    mgr, _proc = _manager(tmp_path)
    server.init(mgr)

    async with _holding(mgr), _client() as client:
        started = time.monotonic()
        responses = await asyncio.gather(
            *(client.post("/basalt/ensure", headers=AUTH) for _ in range(5))
        )
        elapsed = time.monotonic() - started

    assert [response.status_code for response in responses] == [409] * 5, [
        response.text for response in responses
    ]
    assert {response.json()["error"] for response in responses} == {"lifecycle_busy"}
    assert elapsed < 0.3, (
        f"5 queued ensures must share one 0.1s budget, took {elapsed:.3f}s"
    )


async def test_ensure_strata_keeps_llama_when_basalt_lock_is_busy(
    tmp_path: Path, patch_paths: None, monkeypatch: pytest.MonkeyPatch, strata_surface: Any
) -> None:
    """A busy refusal must cost no engine (caretaker#65 review 3).

    The order was: unload llama-server (the serving chat model), then find
    basalt's lock busy, then answer ``409 lifecycle_busy`` for a start that never
    happened. Both evictions are destructive, so the basalt admission must come
    first — the backend here must still be serving, untouched.
    """
    monkeypatch.setattr(basalt_mod, "_lock", asyncio.Lock())
    proc = FakeServerProcess()  # health_ok True: an actively serving backend
    mgr = _make_manager(
        tmp_path,
        process=proc,
        models=dict(STRATA_CATALOG),
        health_polls=3,
        health_interval=0.0,
    )
    monkeypatch.setattr(strata, "_manager_getter", lambda: mgr)

    async with basalt_mod._lock:  # another basalt operation owns that surface
        started = time.monotonic()
        with pytest.raises(LifecycleBusyError) as caught:
            await strata.ensure_strata(wait_budget=0.05)
        elapsed = time.monotonic() - started

    assert caught.value.holder == "another basalt lifecycle operation"
    assert "basalt lifecycle lock" in str(caught.value)
    assert elapsed < 1.0, f"the admission must be bounded, took {elapsed:.3f}s"
    assert proc.stop_calls == 0, "the refusal unloaded the serving llama model"
    assert proc.events == [], proc.events
    assert strata_surface.starts == 0


async def test_the_basalt_eviction_admission_gets_the_remaining_budget(
    monkeypatch: pytest.MonkeyPatch, strata_surface: Any
) -> None:
    """The eviction admission is charged to the request, not granted on top."""
    seen: list[float | None] = []

    class _Manager:
        models = STRATA_CATALOG

        async def unload(self, *, wait_budget: float | None = None) -> None:
            return None

    @contextlib.asynccontextmanager
    async def _busy_admission(wait_budget: float | None = None):
        seen.append(wait_budget)
        raise LifecycleBusyError(
            "basalt busy",
            holder="another basalt lifecycle operation",
            wait_budget=wait_budget or 0.0,
        )
        yield {}  # pragma: no cover - unreachable, the admission refused

    monkeypatch.setattr(strata, "_manager_getter", lambda: _Manager())
    monkeypatch.setattr(basalt_mod, "admit_release", _busy_admission)

    with pytest.raises(LifecycleBusyError) as caught:
        await strata.ensure_strata(wait_budget=5.0)

    # Not wrapped into ``strata_unload_failed``, and not a fresh budget.
    assert caught.value.holder == "another basalt lifecycle operation"
    assert len(seen) == 1
    assert seen[0] is not None
    assert seen[0] < 5.0


async def test_a_basalt_ensure_charges_the_strata_eviction_to_the_budget(
    monkeypatch: pytest.MonkeyPatch, basalt_surface: None
) -> None:
    """Same for the basalt start's strata eviction."""
    seen: list[float | None] = []

    async def _up() -> dict:
        return {"up": True}

    @contextlib.asynccontextmanager
    async def _busy_admission(wait_budget: float | None = None):
        seen.append(wait_budget)
        raise LifecycleBusyError(
            "strata busy",
            holder="another strata lifecycle operation",
            wait_budget=wait_budget or 0.0,
        )
        yield {}  # pragma: no cover - unreachable, the reservation refused

    monkeypatch.setattr(strata, "status_strata", _up)
    monkeypatch.setattr(strata, "admit_release", _busy_admission)

    with pytest.raises(LifecycleBusyError) as caught:
        await basalt_mod.ensure_basalt(wait_budget=5.0)

    assert caught.value.holder == "another strata lifecycle operation"
    assert len(seen) == 1
    assert seen[0] is not None
    assert seen[0] < 5.0


def _patch_manager_admission(monkeypatch: pytest.MonkeyPatch, order=None) -> None:
    """Stand-in for ``Caretaker.admit_unload``: admits, unloads nothing."""

    class _Admission:
        async def __aenter__(self):
            if order is not None:
                order.append("llama_admit")

            async def _unload() -> None:
                return None

            return _unload

        async def __aexit__(self, *_exc: object) -> None:
            return None

    class _Manager:
        def admit_unload(self, *, wait_budget: float | None = None) -> _Admission:
            return _Admission()

        async def unload(self, *, wait_budget: float | None = None) -> None:
            # The pre-reservation entry point, kept so the regression pins below also
            # exercise the older wiring they are supposed to fail on.
            return None

    monkeypatch.setattr(basalt_mod, "_manager", lambda: _Manager())


async def test_a_state_change_after_the_shortcuts_still_refuses_before_the_unload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, basalt_surface: None
) -> None:
    """Reconciliation can turn a "serving" shortcut into a cold start (review round 10).

    ``_evicted_for_start`` saw ``_serving()`` true and skipped the persistent
    refusals; the body's reconciliation then found the tree gone. Without asking again
    the cold path would unload llama and try to launch onto an occupied port.
    """
    proc = FakeServerProcess()
    mgr = _make_manager(tmp_path, process=proc)
    monkeypatch.setattr(basalt_mod, "_manager", lambda: mgr)
    unloaded: list[float | None] = []
    state = {"serving": True}

    async def _serving() -> bool:
        return state["serving"]

    def _reconcile() -> None:
        # What the real one does when the launcher's group is gone: nothing of ours is
        # left, so the next probe cannot report a serving engine.
        state["serving"] = False

    async def _occupied() -> bool:
        return True  # somebody else serves the port from here on

    async def _unload(budget=None, *, unload=None) -> None:
        unloaded.append(budget)
        raise RuntimeError("the unload must not run")

    monkeypatch.setattr(basalt_mod, "_serving", _serving)
    monkeypatch.setattr(basalt_mod, "_reconcile_exited_tree", _reconcile)
    monkeypatch.setattr(basalt_mod, "_port_answers", _occupied)
    monkeypatch.setattr(basalt_mod, "_unload_llama", _unload)

    async def _down() -> dict:
        return {"up": False}

    monkeypatch.setattr(strata, "status_strata", _down)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as caught:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=5.0)

    assert caught.value.code == basalt_mod.CODE_FOREIGN_ENGINE
    assert unloaded == [], "llama was unloaded for a start that could not happen"
    assert proc.stop_calls == 0


async def test_an_owned_orphan_is_cleaned_before_the_port_is_called_foreign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, basalt_surface: None
) -> None:
    """Our own exited launcher's descendants answer the port; that is not "foreign".

    Calling it foreign in the preflight keeps the orphan resident and every later
    ensure repeats the same refusal — so the cleanup runs first, behind its llama
    admission, and the port is asked again afterwards (caretaker#65 review 9).
    """
    proc = FakeServerProcess()
    mgr = _make_manager(tmp_path, process=proc)
    monkeypatch.setattr(basalt_mod, "_manager", lambda: mgr)
    cleaned: list[str] = []

    async def _cleanup(reason: str) -> bool:
        cleaned.append(reason)
        monkeypatch.setattr(basalt_mod, "_owns_engine", False)
        return True

    async def _answers() -> bool:
        return True  # the surviving descendant still answers

    monkeypatch.setattr(basalt_mod, "_stop_tree", _cleanup)
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: True)
    monkeypatch.setattr(basalt_mod, "_port_answers", _answers)

    class _DeadLauncher:
        returncode = 1
        pid = 4242

    monkeypatch.setattr(basalt_mod, "_process", _DeadLauncher())
    monkeypatch.setattr(basalt_mod, "_pgid", 4242)
    monkeypatch.setattr(basalt_mod, "_owns_engine", True)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as caught:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=5.0)

    assert cleaned == ["launcher exited while its engine survived"], cleaned
    # Only after the cleanup does the still-answering port become foreign.
    assert caught.value.code == basalt_mod.CODE_FOREIGN_ENGINE


async def test_a_foreign_engine_without_an_owned_orphan_refuses_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, basalt_surface: None
) -> None:
    """The retained half of the rule: nothing of ours to clean up, so refuse at once."""
    proc = FakeServerProcess()
    mgr = _make_manager(tmp_path, process=proc)
    monkeypatch.setattr(basalt_mod, "_manager", lambda: mgr)
    cleaned: list[str] = []

    async def _cleanup(reason: str) -> bool:
        cleaned.append(reason)
        return True

    async def _answers() -> bool:
        return True

    monkeypatch.setattr(basalt_mod, "_stop_tree", _cleanup)
    monkeypatch.setattr(basalt_mod, "_port_answers", _answers)
    monkeypatch.setattr(basalt_mod, "_owns_engine", False)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as caught:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=5.0)

    assert caught.value.code == basalt_mod.CODE_FOREIGN_ENGINE
    assert cleaned == []
    assert proc.stop_calls == 0


async def test_an_impossible_start_refuses_before_strata_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, basalt_surface: None
) -> None:
    """A persistent conflict must not cost the Strata engine, nor hide behind ``busy``.

    The occupied port is a refusal that will still be true after a retry, so it is
    answered under ``_lock`` before any admission and before the Strata stop
    (caretaker#65 review 8).
    """
    proc = FakeServerProcess()
    mgr = _make_manager(tmp_path, process=proc)
    monkeypatch.setattr(basalt_mod, "_manager", lambda: mgr)
    stopped: list[dict] = []

    @contextlib.asynccontextmanager
    async def _admission(wait_budget: float | None = None):
        async def _stop() -> dict:
            stopped.append({"ok": True})
            return {"ok": True}

        yield _stop

    async def _occupied() -> bool:
        return True

    async def _up() -> dict:
        return {"up": True}

    monkeypatch.setattr(basalt_mod, "_port_answers", _occupied)
    monkeypatch.setattr(strata, "status_strata", _up)
    monkeypatch.setattr(strata, "admit_release", _admission)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as caught:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=5.0)

    assert caught.value.code == basalt_mod.CODE_FOREIGN_ENGINE
    assert stopped == [], "the refusal stopped the serving Strata engine"
    assert proc.stop_calls == 0


async def test_cancelling_the_request_while_it_drains_the_probe_propagates() -> None:
    """A cancellation during the drain must not be reported as ``busy``.

    The drain awaits the withdrawn probe; the probe's own CancelledError is expected
    and swallowed, but a cancellation of the *requesting* task arriving in that window
    must still propagate (caretaker#65 review 8).
    """
    lock = asyncio.Lock()
    await lock.acquire()  # another operation holds it, so the probe queues
    budget = AdmissionBudget(0, operation="test")

    task = asyncio.create_task(budget.acquire(lock, holder=None, lock_label="test lock"))
    await asyncio.sleep(0)  # the request is at its decision point
    asyncio.get_running_loop().call_soon(task.cancel)  # lands while it drains
    with pytest.raises(asyncio.CancelledError):
        await task

    assert lock.locked(), "the holder lost the lock"
    lock.release()
    await asyncio.sleep(0)
    assert not lock.locked(), "a cancelled probe acquired the lock afterwards"


async def test_a_spent_budget_still_assumes_a_warm_strata_needs_evicting(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """A zero budget must not turn a warm Strata into a 503 that no retry gets past.

    With nothing left to probe with, the preflight assumes the eviction may be needed
    and lets the reservations decide; skipping it would answer the typed conflict
    instead of evicting an engine that the request has to replace anyway
    (caretaker#65 review 7).
    """
    probes: list[int] = []

    async def _up() -> dict:
        probes.append(1)
        return {"up": True}

    async def _not_serving() -> bool:
        return False

    monkeypatch.setattr(strata, "status_strata", _up)
    monkeypatch.setattr(basalt_mod, "_serving", _not_serving)
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)

    budget = AdmissionBudget(0, operation="ensure_basalt")
    assert await basalt_mod._strata_eviction_needed(budget) is True
    assert probes == [], "the preflight probed with a budget it did not have"

    async def _down() -> dict:
        raise strata.StrataLifecycleError("strata api is down", code=strata.CODE_STOP_FAILED)

    monkeypatch.setattr(strata, "status_strata", _down)
    assert await basalt_mod._strata_eviction_needed(budget) is True


async def test_a_busy_llama_lock_does_not_mask_a_launch_config_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, basalt_surface: None
) -> None:
    """Nothing is destroyed yet, so a persistent refusal must win over ``busy``.

    The llama admission is deferred until an orphan cleanup or the unload itself: a
    launch spec that cannot work is refused with its own typed error even while a
    switch holds the lifecycle lock (caretaker#65 review 7).
    """
    proc = FakeServerProcess()
    mgr = _make_manager(tmp_path, process=proc)
    monkeypatch.setattr(basalt_mod, "_manager", lambda: mgr)

    def _bad_launch() -> None:
        raise basalt_mod.BasaltLifecycleError(
            "no model", code=basalt_mod.CODE_NOT_CONFIGURED
        )

    monkeypatch.setattr(basalt_mod, "_validate_launch", _bad_launch)

    async def _down() -> dict:
        return {"up": False}

    monkeypatch.setattr(strata, "status_strata", _down)

    holder = mgr._hold_lifecycle("switch_model model-a")
    await holder.__aenter__()
    try:
        with pytest.raises(basalt_mod.BasaltLifecycleError) as caught:
            await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=0.5)
    finally:
        await holder.__aexit__(None, None, None)

    assert caught.value.code == basalt_mod.CODE_NOT_CONFIGURED
    assert proc.stop_calls == 0


async def test_a_busy_llama_lock_refuses_before_the_orphan_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, basalt_surface: None
) -> None:
    """No Strata to evict, but a dead launcher's group still holds VRAM.

    That cleanup is a stop too, so the llama admission has to be held before it
    (caretaker#65 review 6): a busy lifecycle must refuse with the orphan tree
    still there instead of answering 409 after an actual stop.
    """
    proc = FakeServerProcess()
    mgr = _make_manager(tmp_path, process=proc)
    monkeypatch.setattr(basalt_mod, "_manager", lambda: mgr)
    cleaned: list[str] = []

    async def _cleanup(reason: str) -> bool:
        cleaned.append(reason)
        # What the real ``_stop_tree`` does to the module state: the tree is gone, so
        # the "already owns a tree" refusal below must not fire.
        monkeypatch.setattr(basalt_mod, "_owns_engine", False)
        return True

    monkeypatch.setattr(basalt_mod, "_stop_tree", _cleanup)
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: True)

    class _DeadLauncher:
        """What ``_reconcile_exited_tree`` reads: the launcher ended, the group lives."""

        returncode = 1
        pid = 4242

    monkeypatch.setattr(basalt_mod, "_process", _DeadLauncher())
    monkeypatch.setattr(basalt_mod, "_pgid", 4242)
    monkeypatch.setattr(basalt_mod, "_owns_engine", True)

    async def _down() -> dict:
        return {"up": False}

    monkeypatch.setattr(strata, "status_strata", _down)

    holder = mgr._hold_lifecycle("switch_model model-a")
    await holder.__aenter__()
    try:
        with pytest.raises(LifecycleBusyError) as caught:
            await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=0.05)
    finally:
        await holder.__aexit__(None, None, None)

    assert caught.value.holder == "switch_model model-a"
    assert cleaned == [], "the refusal stopped the orphaned tree first"
    assert proc.stop_calls == 0


async def test_a_finished_ensure_under_the_lock_skips_the_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, basalt_surface: None
) -> None:
    """An earlier ensure can finish starting while this request waits for ``_lock``.

    The preflight decided to evict on stale information; reserving llama and
    stopping Strata then answers 409 for an engine that is already ready
    (caretaker#65 review 6). The readiness re-check under the lock skips both.
    """
    proc = FakeServerProcess()
    mgr = _make_manager(tmp_path, process=proc)
    monkeypatch.setattr(basalt_mod, "_manager", lambda: mgr)
    stopped: list[dict] = []

    @contextlib.asynccontextmanager
    async def _admission(wait_budget: float | None = None):
        async def _stop() -> dict:
            stopped.append({"ok": True})
            return {"ok": True}

        yield _stop

    monkeypatch.setattr(strata, "admit_release", _admission)

    probes: list[bool] = []

    async def _serving() -> bool:
        # False for the preflight, True once the lock is held: the earlier ensure won.
        probes.append(len(probes) > 0)
        return probes[-1]

    monkeypatch.setattr(basalt_mod, "_serving", _serving)
    monkeypatch.setattr(basalt_mod, "_owns_engine", True)
    # An owned serving tree has a live launcher handle and latched KV evidence; the
    # ensure revalidates both after its awaited probes (caretaker#94 item 1).
    class _LiveLauncher:
        pid = 4242
        returncode = None

    monkeypatch.setattr(basalt_mod, "_process", _LiveLauncher())
    monkeypatch.setattr(basalt_mod, "_anchor_seen", True)

    async def _up() -> dict:
        return {"up": True}

    monkeypatch.setattr(strata, "status_strata", _up)

    # The warm branch then asks the engine which model it serves (#92): answer it
    # without a network probe, so this pin stays about the skipped eviction.
    async def _probe_loaded_model(deadline):
        return "qwen4-35b-a3b", True

    monkeypatch.setattr(basalt_mod, "_probe_loaded_model", _probe_loaded_model)

    # A busy llama lock would refuse the start for an engine that is already serving.
    holder = mgr._hold_lifecycle("switch_model model-a")
    await holder.__aenter__()
    try:
        # A real allowance: a spent one now skips the re-check by design (review 13), and
        # this pin is about the decision that the re-check makes.
        result = await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=5.0)
    finally:
        await holder.__aexit__(None, None, None)

    assert result["ok"] is True
    assert stopped == [], "the stale eviction stopped the engine anyway"
    assert proc.stop_calls == 0


async def test_a_spent_budget_does_not_probe_strata(
    monkeypatch: pytest.MonkeyPatch, basalt_surface: None
) -> None:
    """The preflight probe is charged to the request, so a spent budget refuses first.

    A 0.1 s budget must not spend the adapter's own probe timeout before the
    reservations even start (caretaker#65 review 6); the in-lock backstop still
    answers with the typed conflict.
    """
    probes: list[int] = []

    async def _up() -> dict:
        probes.append(1)
        return {"up": True}

    monkeypatch.setattr(strata, "status_strata", _up)
    _patch_manager_admission(monkeypatch)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as caught:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=0)

    assert caught.value.code == basalt_mod.CODE_START_CONFLICT
    # Only the in-lock backstop probed; the preflight spent nothing it did not have.
    assert len(probes) == 1, probes


async def test_a_busy_llama_lock_refuses_before_strata_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, basalt_surface: None
) -> None:
    """Review round 5: the last refusable admission, one link further down.

    Rounds 3 and 4 fixed the refusals that came after an eviction. The remaining
    one was the llama lifecycle: a warm Strata was stopped and *then* the unload's
    bounded admission failed, so `409 lifecycle_busy` again answered a request
    that had already cost the host its serving engine.
    """
    proc = FakeServerProcess()  # health_ok True: an actively serving backend
    mgr = _make_manager(tmp_path, process=proc)
    monkeypatch.setattr(basalt_mod, "_manager", lambda: mgr)
    stopped: list[dict] = []

    async def _up() -> dict:
        return {"up": True}

    @contextlib.asynccontextmanager
    async def _admission(wait_budget: float | None = None):
        async def _stop() -> dict:
            stopped.append({"ok": True})
            return {"ok": True}

        yield _stop

    async def _noop() -> None:
        return None

    # The in-lock backstop is not the subject here: with a strata that reports "up"
    # for the whole test it would refuse before the unload was ever reached, and the
    # ordering this pin is about would go unexercised.
    monkeypatch.setattr(basalt_mod, "_refuse_if_strata_warm", _noop)
    monkeypatch.setattr(strata, "status_strata", _up)
    monkeypatch.setattr(strata, "admit_release", _admission)

    holder = mgr._hold_lifecycle("switch_model model-a")
    await holder.__aenter__()
    try:
        started = time.monotonic()
        with pytest.raises(LifecycleBusyError) as caught:
            await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=0.05)
        elapsed = time.monotonic() - started
    finally:
        await holder.__aexit__(None, None, None)

    assert caught.value.holder == "switch_model model-a"
    assert "lifecycle lock" in str(caught.value)
    assert elapsed < 1.0, f"the admission must be bounded, took {elapsed:.3f}s"
    assert stopped == [], "the refusal stopped the serving Strata engine"
    assert proc.stop_calls == 0, "the refusal unloaded llama-server"


async def test_the_llama_unload_reservation_is_charged_to_the_budget(
    monkeypatch: pytest.MonkeyPatch, basalt_surface: None
) -> None:
    """The llama reservation takes the request's remaining budget, not a fresh one."""
    seen: list[float | None] = []

    class _Manager:
        def admit_unload(self, *, wait_budget: float | None = None):
            seen.append(wait_budget)
            raise LifecycleBusyError(
                "unload busy",
                holder="switch_model model-a",
                wait_budget=wait_budget or 0.0,
            )

    async def _up() -> dict:
        return {"up": True}

    @contextlib.asynccontextmanager
    async def _admission(wait_budget: float | None = None):
        async def _stop() -> dict:
            return {"ok": True}

        yield _stop

    monkeypatch.setattr(basalt_mod, "_manager", lambda: _Manager())
    monkeypatch.setattr(strata, "status_strata", _up)
    monkeypatch.setattr(strata, "admit_release", _admission)

    with pytest.raises(LifecycleBusyError) as caught:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=5.0)

    assert caught.value.holder == "switch_model model-a"
    assert len(seen) == 1
    assert seen[0] is not None
    assert seen[0] < 5.0


async def test_a_busy_basalt_lock_refuses_before_strata_is_stopped(
    monkeypatch: pytest.MonkeyPatch, basalt_surface: None
) -> None:
    """The mirror of the llama case: a warm Strata must not be evicted for nothing.

    Round 3 fixed the strata→basalt direction. The mirror is the same defect: the
    strata eviction ran first and only then did the bounded ``_lock`` acquisition
    fail, so ``409 lifecycle_busy`` answered a request that had already stopped
    the serving engine. Both reservations now come first (caretaker#65 review 4).
    """
    monkeypatch.setattr(basalt_mod, "_lock", asyncio.Lock())
    stopped: list[dict] = []

    async def _up() -> dict:
        return {"up": True}

    @contextlib.asynccontextmanager
    async def _admission(wait_budget: float | None = None):
        yield _stop

    async def _stop(*_args: object, **_kwargs: object) -> dict:
        stopped.append({"ok": True})
        return {"ok": True}

    monkeypatch.setattr(strata, "status_strata", _up)
    monkeypatch.setattr(strata, "admit_release", _admission)
    # The plain release seam is patched as well: this pin is about the ORDER (nothing
    # destructive before the admission), so it has to fail for that reason on any
    # wiring — including one that stops Strata through the release itself.
    monkeypatch.setattr(strata, "release_strata", _stop)

    async with basalt_mod._lock:  # another basalt operation owns that surface
        started = time.monotonic()
        with pytest.raises(LifecycleBusyError) as caught:
            await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=0.05)
        elapsed = time.monotonic() - started

    assert caught.value.holder == "another basalt lifecycle operation"
    assert "basalt lifecycle lock" in str(caught.value)
    assert elapsed < 1.0, f"the admission must be bounded, took {elapsed:.3f}s"
    assert stopped == [], "the refusal stopped the serving Strata engine"


# ------------------------------------- review round 2: fairness and holder identity
# Two more verified findings on the admission guard itself: an expired budget
# could still enter a blocking acquire (asyncio locks are fair: unlocked does
# not mean free), and the refusal named the holder from request entry instead of
# the operation holding the lock at refusal time.

async def test_an_expired_budget_never_queues_behind_an_awakened_waiter() -> None:
    """Unlocked is not free: a woken waiter may already own the lock.

    ``Lock.release()`` sets the lock unlocked and only *schedules* the woken
    waiter, so a request that arrives in that window sees an unlocked lock that
    already has a queued owner. A plain ``acquire()`` then waits for that
    owner's whole operation — unbounded — which is exactly what an expired
    budget must never do.
    """
    lock = asyncio.Lock()
    await lock.acquire()  # "A" holds it
    waiter_holds = asyncio.Event()

    async def _waiter() -> None:
        async with lock:  # queued behind A; inherits priority when A releases
            waiter_holds.set()
            await asyncio.sleep(0.6)  # a long operation, bounded by this test

    waiter_task = asyncio.create_task(_waiter())
    await asyncio.sleep(0)  # let the waiter enqueue
    lock.release()  # A releases: unlocked NOW, but the waiter already has priority

    budget = AdmissionBudget(0, operation="test")
    started = time.monotonic()
    try:
        with pytest.raises(LifecycleBusyError) as caught:
            await budget.acquire(lock, holder=None, lock_label="test lock")
        elapsed = time.monotonic() - started
    finally:
        await waiter_task

    assert elapsed < 0.5, (
        f"an expired budget inherited the waiter's wait ({elapsed:.3f}s)"
    )
    assert caught.value.holder is None
    assert waiter_holds.is_set(), "the waiter must have taken the lock"


async def test_an_expired_budget_refuses_even_when_the_awakened_waiter_is_quick() -> None:
    """``wait_budget=0`` must never queue, not even behind a 10 ms operation.

    A bounded slice is not enough (review round 6): ``Lock.release()`` leaves the
    lock unlocked while the woken waiter already has priority, so a bounded
    ``acquire()`` queues behind that waiter and then *succeeds* once it is done —
    a zero budget that silently waited. The acquisition is now decided in a single
    loop turn, so there is no window to lose.
    """
    lock = asyncio.Lock()
    await lock.acquire()  # "A" holds it
    waiter_ran = asyncio.Event()

    async def _waiter() -> None:
        async with lock:  # queued behind A; inherits priority when A releases
            waiter_ran.set()
            await asyncio.sleep(0.01)  # short: 10 ms

    waiter_task = asyncio.create_task(_waiter())
    await asyncio.sleep(0)  # let the waiter enqueue
    lock.release()  # unlocked NOW, but the waiter already has priority

    budget = AdmissionBudget(0, operation="test")
    started = time.monotonic()
    try:
        with pytest.raises(LifecycleBusyError):
            await budget.acquire(lock, holder=None, lock_label="test lock")
        elapsed = time.monotonic() - started
    finally:
        await waiter_task

    assert waiter_ran.is_set(), "the waiter never ran: the window was not exercised"
    assert elapsed < 0.05, f"an expired budget waited {elapsed * 1000:.1f}ms"


async def test_cancelling_the_request_after_its_probe_took_a_free_lock_releases_it() -> None:
    """The probe is an independent task, so it can outlive the request (review round 7).

    Cancelled at the decision point, it may already hold the lock — that needed no
    wait — and nobody would ever release it: every later lifecycle operation would
    then queue for a release that never comes. The probe is collected and the lock
    handed back before the cancellation propagates.
    """
    lock = asyncio.Lock()
    budget = AdmissionBudget(0, operation="test")
    baseline = asyncio.all_tasks()

    task = asyncio.create_task(budget.acquire(lock, holder=None, lock_label="test lock"))
    await asyncio.sleep(0)  # the request is now at its one-turn decision point
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not lock.locked(), "the cancelled request kept a lock nobody will release"
    assert not (asyncio.all_tasks() - baseline), "the probe task was left uncollected"
    async with asyncio.timeout(1.0):
        await lock.acquire()  # a later request is served instead of parked forever
    lock.release()


async def test_cancelling_a_queued_probe_leaves_the_lock_for_the_next_request() -> None:
    """A queued probe must be withdrawn, not left to acquire the lock later."""
    lock = asyncio.Lock()
    await lock.acquire()  # another operation holds it
    budget = AdmissionBudget(0, operation="test")
    baseline = asyncio.all_tasks()

    task = asyncio.create_task(budget.acquire(lock, holder=None, lock_label="test lock"))
    await asyncio.sleep(0)  # cancel while the request sits at its decision point
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert lock.locked(), "the holder lost the lock"
    assert not (asyncio.all_tasks() - baseline), "the probe task was left uncollected"
    lock.release()
    await asyncio.sleep(0)
    assert not lock.locked(), "a cancelled request acquired the lock afterwards"
    async with asyncio.timeout(1.0):
        await lock.acquire()
    lock.release()


async def test_the_refusal_names_the_operation_holding_the_lock_at_refusal_time(
    tmp_path: Path, patch_paths: None
) -> None:
    """A holder handoff while the request stays queued must be named correctly.

    ``switch_model model-a`` holds the lock when the request arrives; it finishes
    and the earlier waiter ``switch_model model-b`` takes over before the budget
    expires. Naming ``A`` — the snapshot from request entry — would tell the
    caller that an operation which is already gone is in its way.
    """
    mgr, _proc = _manager(tmp_path)

    holder_a = mgr._hold_lifecycle("switch_model model-a")
    await holder_a.__aenter__()
    b_holds = asyncio.Event()
    b_done = asyncio.Event()

    async def _hold_b() -> None:
        async with mgr._hold_lifecycle("switch_model model-b"):
            b_holds.set()
            await b_done.wait()

    b_task = asyncio.create_task(_hold_b())
    await asyncio.sleep(0)  # B queues behind A
    request = asyncio.create_task(mgr.switch_model("minimal", wait_budget=0.4))
    await asyncio.sleep(0)  # the request queues behind B

    try:
        await holder_a.__aexit__(None, None, None)  # A finishes: B takes over
        await asyncio.wait_for(b_holds.wait(), timeout=1.0)
        with pytest.raises(LifecycleBusyError) as caught:
            await request
    finally:
        b_done.set()
        await b_task

    assert caught.value.holder == "switch_model model-b"
    assert "switch_model model-b" in str(caught.value)
