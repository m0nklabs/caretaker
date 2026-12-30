"""Engine exclusivity is symmetric: llama ``/ensure`` must clear the other engine.

Regression for caretaker#54. Measured on this host, 2026-12-09 01:50Z, with a
Strata engine serving ``qwen4`` holding both GPUs (9045 + 15169 MiB):

    POST /ensure {"model":"llama-3.2-3b"}  ->  503
      {"error":"model_load_failed",
       "message":"… failed to fit params to free device memory: n_gpu_layers
                  already set by user to 99, abort"}

    POST /strata/release {}                ->  200, VRAM 407 MiB
    POST /ensure {"model":"llama-3.2-3b"}  ->  200 {"ok":true,"fresh_load":true}

The Strata surface already stops ``llama-server`` before it starts
(``strata._unload_llama``); the llama surface did not do the reverse, so the
same request produced a backend-internal parameter-fitting error instead of
either the swap caretaker owns or a typed refusal naming the running engine.

Three behaviours are pinned here:

- **Owned engine → swap.** An engine this process started is stopped *before*
  the llama load, and the swap is logged.
- **Foreign engine → typed refusal.** An engine this process did not start is
  never touched, and the refusal names the engine, the model and the action the
  caller must take. The code is distinct from ``model_load_failed``.
- **Unknown ownership → refusal.** Ownership that cannot be established is
  treated as foreign: never stop what this process cannot sign for.

The fakes have no GPU to exhaust, so the pre-fix failure mode here is the llama
load *starting while the other engine still holds the device* — the same order
that produces the 503 above in production. ``test_phase_a.FakeServerProcess``
records the events; :class:`_FakeStrataEngine` records the other engine's and
shares one ordered list, so "who started first" is asserted directly.

Everything is hermetic: no engine is started, no socket is opened and no VRAM is
measured (the autouse ``io_guard`` fixture in ``conftest.py`` fails closed on
any real I/O).
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import signal
import time
from collections import deque
from pathlib import Path
from typing import Any

import httpx
import pytest
from caretaker import basalt as basalt_mod
from caretaker import strata
from caretaker.manager_llamacpp import Caretaker
from caretaker.server import app, init
from fastapi.testclient import TestClient

from test_phase_a import (
    SLOTS,
    FakeServerProcess,
    _make_manager,
)

#: The engine inputs a startable Strata entry must carry (owned by
#: ``test_strata_profile``): the mirror-direction pin drives a real ensure, so
#: its catalog entry has to be one the profile generator accepts.
from test_strata_profile import STRATA_ENGINE_INPUTS

AUTH_HEADER = {"Authorization": "Bearer test-secret"}
NAME = "llama-3.2-3b"
LLAMA_PATH = "/home/flip/models/llama-3.2-3b-Q4_K_M.gguf"
STRATA_DATA_DIR = "/srv/strata/models/qwen4"
STRATA_MODEL = "qwen4-35b-a3b"

#: The refusal code this lane pins, spelled out rather than imported: the body is
#: the client contract, and the requirement is that it is NOT ``model_load_failed``.
REFUSAL_CODE = "strata_engine_running"
STOP_FAILED_CODE = "strata_engine_stop_failed"

#: The Basalt lane pins (caretaker#97): the same contract, naming the other engine.
BASALT_REFUSAL_CODE = "basalt_engine_running"
BASALT_STOP_FAILED_CODE = "basalt_engine_stop_failed"
BASALT_MODEL = "nemochonk-nano-95b-a7b-heretic"

FLAT_LLAMA: dict[str, Any] = {"path": LLAMA_PATH, "context": 4096}
FLAT_STRATA: dict[str, Any] = {
    "kind": "strata",
    "engine": "strata",
    "strata": {
        "model": "Qwen4-35B-A3B-UD-Q4_K_XL",
        "data_dir": STRATA_DATA_DIR,
        **STRATA_ENGINE_INPUTS,
        "gpu": [0],
        "layer_split": 1.0,
    },
}


# ------------------------------------------------------------------ the doubles
class _FakeStrataEngine:
    """Stand-in for ``StrataServerProcess``: the second engine on the same GPU.

    ``up`` is the readiness truth the surface's probe reports. ``stop()`` is a
    real stop only for an engine this process holds a handle on; an adopted or
    foreign engine keeps serving (``stop_works=False``), which is exactly the
    state ``strata._stop_locked`` refuses to report as released.
    """

    def __init__(
        self,
        events: list[str],
        *,
        up: bool = True,
        stop_works: bool = True,
    ) -> None:
        self.events = events
        self.up = up
        self.stop_works = stop_works
        self.stop_calls = 0
        self.probes = 0
        self.starts = 0
        self.pid = 4242

    async def health_ok(self, url: str | None = None) -> bool:
        self.probes += 1
        return self.up

    async def start(self) -> None:
        self.events.append("strata_start")
        self.starts += 1
        self.up = True

    async def stop(self) -> None:
        self.events.append("strata_stop")
        self.stop_calls += 1
        if self.stop_works:
            self.up = False


class _StrataManagerStub:
    """Manager double for the Strata surface: admission/unload plus a catalog."""

    def __init__(self, events: list[str], models: dict[str, Any]) -> None:
        self.events = events
        self.models = models
        self.unloads = 0

    @contextlib.asynccontextmanager
    async def admit_unload(self, *, wait_budget: float | None = None):
        async def _unload_now() -> None:
            self.events.append("unload")
            self.unloads += 1

        yield _unload_now

    async def unload(self, *, wait_budget: float | None = None) -> None:
        # The real ``Caretaker.unload`` takes the ensure's admission budget
        # (caretaker#65); a double that cannot accept it is a stale double.
        async with self.admit_unload(wait_budget=wait_budget) as unload_now:
            await unload_now()


class _FakeBasaltProcess:
    """Minimal stand-in for the Basalt launcher handle ``_stop_tree`` reaps."""

    def __init__(self, *, pid: int = 5151) -> None:
        self.pid = pid
        self.returncode: int | None = None

    async def wait(self) -> int:
        self.returncode = 0
        return 0


class _FakeBasaltEngine:
    """The Basalt surface's state: is it up, and what does stopping do."""

    def __init__(
        self, events: list[str], *, up: bool, stop_works: bool, ready: bool
    ) -> None:
        self.events = events
        self.up = up
        self.stop_works = stop_works
        self.ready = ready
        self.signals: list[int] = []


def _basalt_payload(*, ready: bool) -> dict:
    return {
        "object": "list",
        "data": [
            {
                "id": BASALT_MODEL,
                "object": "model",
                "status": {"value": "ready" if ready else "loading"},
            }
        ],
    }


def _add_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the status snapshot report an unreadable config alongside its state.

    The real snapshot reports ``config_error`` when the JSON config cannot be
    read (e.g. it vanished or rotated while the tree runs); wrapping the live
    answer makes that state reproducible without touching the filesystem.
    """
    real_status = basalt_mod.status_basalt

    async def _status_with_config_error():
        snapshot = await real_status()
        snapshot["config_error"] = "basalt config vanished (simulated)"
        return snapshot

    monkeypatch.setattr(basalt_mod, "status_basalt", _status_with_config_error)


# ------------------------------------------------------------------- fixtures
@pytest.fixture(autouse=True)
def _isolated_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep deployment-file writes and env-dependent paths in the tmp dir."""
    monkeypatch.setenv("CARETAKER_LLAMA_SLOTS_DIR", SLOTS)
    monkeypatch.setenv("CARETAKER_SERVER_URL", "http://127.0.0.1:11440")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    import caretaker.manager_llamacpp as manager_mod

    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_ARGS_FILE", tmp_path / "current_model.args")
    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_ENV_FILE", tmp_path / "current_model.env")
    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_SIG_FILE", tmp_path / "current_model.sig")


@pytest.fixture(autouse=True)
def _strata_surface_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """A clean Strata surface per test: no adapter, no ownership, no idle timer.

    The lifecycle lock is replaced: it binds to the first loop that contends on
    it, and pytest-asyncio hands every test a fresh one.
    """
    monkeypatch.setattr(strata, "_process", None)
    monkeypatch.setattr(strata, "_process_profile", None, raising=False)
    monkeypatch.setattr(strata, "_resolved_target", None, raising=False)
    monkeypatch.setattr(strata, "_owns_engine", False, raising=False)
    monkeypatch.setattr(strata, "_last_use_monotonic", None)
    monkeypatch.setattr(strata, "_watcher_task", None, raising=False)
    monkeypatch.setattr(strata, "_lifecycle_lock", asyncio.Lock())
    monkeypatch.delenv("CARETAKER_STRATA_PROFILE", raising=False)


@pytest.fixture
def strata_engine(monkeypatch: pytest.MonkeyPatch):
    """Install the second engine and return it.

    ``owned`` is what the surface records about the child handle it holds:
    ``True`` (this process started it), ``False`` (started outside caretaker)
    and ``"missing"`` (the evidence cannot be read at all).
    """

    def install(
        events: list[str],
        *,
        up: bool = True,
        owned: bool | str = True,
        stop_works: bool = True,
    ) -> _FakeStrataEngine:
        engine = _FakeStrataEngine(events, up=up, stop_works=stop_works)
        monkeypatch.setattr(strata, "_process", engine)
        if owned == "missing":
            # Ownership cannot be established: the record is absent, which is
            # what a future surface rename looks like from here.
            monkeypatch.delattr(strata, "_owns_engine", raising=False)
        else:
            monkeypatch.setattr(strata, "_owns_engine", owned)
        return engine

    return install


@pytest.fixture
def injection_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configure the control key and reset the server singleton after each test."""
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    yield
    init(None)


@pytest.fixture
def basalt_engine(monkeypatch: pytest.MonkeyPatch):
    """Install the Basalt engine with the module state its real surface reads.

    Mirrors the doubles in ``test_basalt_lifecycle.py``: the readiness payload,
    the process handle and the group probes are answered for the test, so the
    real ``status_basalt()`` / ``admit_release()`` / ``_release_locked()`` path
    runs without a process, a socket or a GPU. ``owned=True`` is a tree this
    caretaker started, ``owned=False`` an external one; ``owned="probe-fails"``
    makes the status probe raise, and ``owned="no-record"`` returns a snapshot
    whose ownership record cannot be read.
    """

    def install(
        events: list[str],
        *,
        up: bool = True,
        owned: bool | str = True,
        stop_works: bool = True,
        ready: bool | None = None,
    ) -> _FakeBasaltEngine:
        engine = _FakeBasaltEngine(
            events,
            up=up,
            stop_works=stop_works,
            ready=up if ready is None else ready,
        )
        monkeypatch.setattr(basalt_mod, "_lock", asyncio.Lock())
        monkeypatch.setattr(basalt_mod, "_process", None)
        monkeypatch.setattr(basalt_mod, "_pgid", None)
        monkeypatch.setattr(basalt_mod, "_anchor_seen", engine.ready)
        monkeypatch.setattr(basalt_mod, "_owns_engine", False)
        monkeypatch.setattr(basalt_mod, "_ready", False)
        monkeypatch.setattr(basalt_mod, "_tail", deque())
        monkeypatch.setattr(basalt_mod, "_last_use", None)
        monkeypatch.setattr(basalt_mod, "_capture_task", None)
        monkeypatch.setattr(basalt_mod, "_launch_version", None)
        monkeypatch.setattr(basalt_mod, "_launch_version_known", False)
        monkeypatch.setattr(basalt_mod, "stop_timeout", lambda: 0.05)
        monkeypatch.setattr(basalt_mod, "kill_timeout", lambda: 0.05)
        monkeypatch.setattr(basalt_mod, "base_url", lambda: "http://127.0.0.1:11470")

        async def _models_payload():
            if not engine.up:
                return None
            return _basalt_payload(ready=engine.ready)

        async def _port_answers():
            return engine.up

        def _group_alive():
            return engine.up

        def _signal_group(sig):
            engine.signals.append(sig)
            if engine.stop_works and engine.up:
                # A tree that stops normally is gone on the first SIGTERM.
                engine.up = False
                events.append("basalt_stop")

        monkeypatch.setattr(basalt_mod, "_models_payload", _models_payload)
        monkeypatch.setattr(basalt_mod, "_port_answers", _port_answers)
        monkeypatch.setattr(basalt_mod, "_group_alive", _group_alive)
        monkeypatch.setattr(basalt_mod, "_signal_group", _signal_group)

        if owned is True:
            proc = _FakeBasaltProcess()
            monkeypatch.setattr(basalt_mod, "_process", proc)
            monkeypatch.setattr(basalt_mod, "_pgid", proc.pid)
            monkeypatch.setattr(basalt_mod, "_owns_engine", True)
        elif owned == "probe-fails":

            async def _raising_status():
                raise RuntimeError("basalt status probe exploded")

            monkeypatch.setattr(basalt_mod, "status_basalt", _raising_status)
        elif owned == "no-record":

            async def _missing_owned():
                return {
                    "up": engine.up,
                    "ready": engine.ready,
                    "owned": None,
                    "model": BASALT_MODEL,
                    "pid": None,
                    "config_error": None,
                }

            monkeypatch.setattr(basalt_mod, "status_basalt", _missing_owned)
        return engine

    return install


def _manager(
    tmp_path: Path,
    models: dict[str, Any],
    *,
    process: FakeServerProcess | None = None,
) -> tuple[Caretaker, FakeServerProcess]:
    """A fake-backed manager whose first switch is a real (fresh) load."""
    proc = process or FakeServerProcess()
    mgr = _make_manager(tmp_path, process=proc, models=models, health_polls=3, health_interval=0.0)
    mgr.current_model = None
    return mgr, proc


def _share_events(llama: FakeServerProcess, events: list[str]) -> None:
    """Record the llama backend's start/stop in the same ordered list."""
    llama.events = events


def _llama_actions(events: list[str]) -> list[str]:
    """The llama backend's own start/stop entries from the shared ordered list."""
    return [event for event in events if event in {"start", "stop"}]


def _post(path: str, model: str | None = None) -> Any:
    """Drive one route.

    No context manager: the startup/shutdown hooks belong to their own lanes
    (Comfy's poller and the llama watchdog would open real sockets here).
    """
    body = {} if model is None else {"model": model}
    return TestClient(app).post(path, json=body, headers=AUTH_HEADER)


@contextlib.asynccontextmanager
async def _async_client():
    """Call the real app in THIS event loop, so a held basalt lock is really held."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://caretaker") as client:
        yield client


# ------------------------------------------- owned engine: swap, then the load
def test_api_ensure_stops_an_owned_strata_engine_before_loading_llama(
    tmp_path: Path,
    strata_engine,
    injection_reset: None,
) -> None:
    """RED on 7c26549: llama-server started while the engine still held the GPU.

    The engine this caretaker started is stopped first, logged, and only then
    does the llama load run — the mirror of ``STOP_LLAMA`` in the other
    direction. ``up_at_llama_start`` is the production-order assertion: on the
    unfixed head it is ``[True]``, which is the 503 in the issue's trace.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = strata_engine(events, owned=True)
    up_at_llama_start: list[bool] = []
    real_start = llama.start

    async def _recording_start() -> None:
        up_at_llama_start.append(engine.up)
        await real_start()

    llama.start = _recording_start  # type: ignore[method-assign]
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 200, resp.text
    assert resp.json()["ok"] is True
    assert resp.json()["fresh_load"] is True
    # The swap happened, and it happened first.
    assert engine.stop_calls == 1
    assert "strata_stop" in events
    assert events.index("strata_stop") < events.index("start")
    # The engine was gone by the time llama-server started: no overlap.
    assert up_at_llama_start == [False]
    # Ownership was surrendered by the stop, so nothing drains a dead handle.
    assert strata._owns_engine is False
    assert mgr.current_model == NAME


def test_owned_swap_is_logged(
    tmp_path: Path,
    strata_engine,
    injection_reset: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The unload is reported, not silent: an operator must be able to read it."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    strata_engine(events, owned=True)
    init(mgr)

    with caplog.at_level("INFO", logger="caretaker.manager"):
        resp = _post("/ensure", NAME)

    assert resp.status_code == 200, resp.text
    assert any(
        "strata" in record.getMessage().lower()
        and "llama" in record.getMessage().lower()
        for record in caplog.records
    ), [r.getMessage() for r in caplog.records]


# ------------------------------------- foreign engine: typed refusal, untouched
def test_api_ensure_refuses_a_foreign_strata_engine_with_a_typed_error(
    tmp_path: Path,
    strata_engine,
    injection_reset: None,
) -> None:
    """An externally started engine is never killed, and no llama action runs."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = strata_engine(events, owned=False)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == REFUSAL_CODE
    # Distinguishable from a load that llama-server itself refused.
    assert body["error"] != "model_load_failed"
    assert body["engine"] == "strata"
    assert body["model"] == NAME
    assert "strata" in body["message"].lower()
    assert body["action"]
    # The foreign engine is untouched and still serving.
    assert engine.stop_calls == 0
    assert engine.up is True
    # Nothing of the llama lifecycle ran: no stop, no args write, no start.
    assert _llama_actions(events) == []
    assert llama.stop_calls == 0
    assert mgr.current_model is None


# ------------------------------- unreadable ownership: refused, never assumed
def test_api_ensure_refuses_when_strata_ownership_cannot_be_determined(
    tmp_path: Path,
    strata_engine,
    injection_reset: None,
) -> None:
    """Fail-safe direction: no ownership evidence means "not mine", so refuse.

    The alternative — assuming ownership when the record is unreadable — would
    kill a process this caretaker never started, which is the one outcome the
    issue forbids outright.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = strata_engine(events, owned="missing")
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == REFUSAL_CODE
    assert body["ownership"] == "unknown"
    assert engine.stop_calls == 0
    assert _llama_actions(events) == []
    assert mgr.current_model is None


# --------------------------------------- a stop that did not free the GPU
def test_api_ensure_refuses_when_the_owned_stop_leaves_the_engine_up(
    tmp_path: Path,
    strata_engine,
    injection_reset: None,
) -> None:
    """A stop that did not take must not be followed by a doomed llama load."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = strata_engine(events, owned=True, stop_works=False)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == STOP_FAILED_CODE
    assert body["error"] != "model_load_failed"
    assert engine.stop_calls == 1
    assert engine.up is True
    # The doomed load was refused before it touched the llama engine.
    assert _llama_actions(events) == []
    assert llama.stop_calls == 0
    assert mgr.current_model is None


# ------------------------------------- the mirror direction stays green
def test_api_strata_ensure_still_unloads_llama_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """``POST /strata/ensure`` still stops llama-server first and reports ok.

    The llama side gained an arbitration step; this pin proves the other
    direction's ``STOP_LLAMA`` rule is untouched and still drives the *real*
    manager's unload before the engine spawns.
    """
    events: list[str] = []
    engine = _FakeStrataEngine(events, up=False)
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: engine)
    mgr = _StrataManagerStub(events, {STRATA_MODEL: FLAT_STRATA})
    init(mgr)

    resp = _post("/strata/ensure", STRATA_MODEL)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ok"] is True
    assert mgr.unloads == 1
    assert "unload" in events
    assert events.index("unload") < events.index("strata_start")
    assert engine.starts == 1


# ------------------------------- the probe itself cannot answer: still refuse
def test_api_ensure_refuses_when_the_strata_probe_cannot_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """An unreadable probe is "unknown", and unknown never means "free".

    The surface is left with neither a handle nor its accessor, which is what a
    future refactor looks like from here: the readiness question cannot be put
    at all, so the GPU cannot be proven free.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    monkeypatch.setattr(strata, "_process", None)
    monkeypatch.delattr(strata, "_process_or_new", raising=False)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == REFUSAL_CODE
    assert body["ownership"] == "unknown"
    assert _llama_actions(events) == []
    assert mgr.current_model is None


# ------------------------ a device conflict never outranks "no such model"
def test_api_ensure_keeps_the_unknown_model_404_when_an_engine_is_up(
    tmp_path: Path,
    strata_engine,
    injection_reset: None,
) -> None:
    """The arbitration must not turn a typo into "the GPU is busy".

    ``404 model_not_found`` is the precise answer for an id the catalog does not
    carry; refusing it with a device conflict would send the caller to free an
    engine over a misspelled model. The engine must not even be probed.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = strata_engine(events, owned=False)
    init(mgr)

    resp = _post("/ensure", "no-such-model")

    assert resp.status_code == 404, resp.text
    assert resp.json()["error"] == "model_not_found"
    assert engine.stop_calls == 0
    assert engine.probes == 0, "an unknown model is answered without touching the GPU"
    assert _llama_actions(events) == []


# ------------------- under the lock: refuse, never stop (no lock inversion)
def test_api_ensure_refuses_an_owned_engine_that_appeared_after_the_swap(
    tmp_path: Path,
    strata_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """The second gate: an engine that comes up mid-flight is refused, not killed.

    ``switch_model`` arbitrates before the lifecycle lock; a concurrent
    ``/strata/ensure`` can still put the engine back on the GPU before the load
    runs. The under-lock gate cannot stop it — taking the Strata lifecycle lock
    while holding this one is the inversion that deadlocks the two surfaces — so
    it refuses with the retry action instead. ``stop_calls == 0`` is that
    property, and the action tells the caller a retry will swap it (this
    caretaker owns it).
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = strata_engine(events, owned=True)

    async def _skip_arbitration(self: Caretaker, model_name: str) -> None:
        """The pre-lock swap already ran and found nothing: simulate that window."""

    monkeypatch.setattr(Caretaker, "_arbitrate_strata_engine", _skip_arbitration)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == REFUSAL_CODE
    assert body["ownership"] == "owned"
    assert "retry" in body["action"].lower()
    assert engine.stop_calls == 0, "the locked gate must never stop the other engine"
    assert engine.up is True
    assert _llama_actions(events) == []
    assert mgr.current_model is None


# --------------------- the watchdog is a caller too: it backs off, no traceback
async def test_watchdog_restart_defers_while_a_foreign_engine_holds_the_gpu(
    tmp_path: Path,
    strata_engine,
) -> None:
    """A background recovery must not restart llama onto an occupied device.

    The watchdog reaches ``_switch_model_locked`` directly, so the under-lock
    gate is what protects it. The refusal is a host-state answer, not a crash:
    the tick backs off exactly like a failed load, keeps the retry target and
    never raises into the loop.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    await mgr.switch_model(NAME)  # a healthy backend first: the crash comes later
    assert mgr.current_model == NAME
    engine = strata_engine(events, owned=False)  # then an external engine takes the GPU
    llama._health_ok = False  # the backend dies *after* the load
    mgr._watchdog_backoff = 1.0
    starts_before = events.count("start")

    restarted = await mgr._watchdog_tick()

    assert restarted is False, "no restart while the other engine holds the GPU"
    assert events.count("start") == starts_before
    assert engine.stop_calls == 0, "a foreign engine is never killed by the watchdog"
    assert mgr._watchdog_backoff == 2.0, "the tick backs off like a failed load"
    assert mgr._watchdog_retry_model == NAME, "the retry target survives for the next tick"


def test_api_ensure_refuses_when_the_owned_release_raises(
    tmp_path: Path,
    strata_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """An unexpected release failure is still a refusal, not a doomed load.

    The surface's own typed error is the common case; anything else (a bug, a
    surface change) must land in the same place: the engine may still hold the
    GPU, so the load does not run and the caller gets the stop-failed code.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    strata_engine(events, owned=True)

    @contextlib.asynccontextmanager
    async def _exploding_admission(wait_budget: float | None = None):
        # The arbitration uses the reserved release under its admission (the
        # lock-order fix), not release_strata(); inject the failure there.
        async def _release() -> dict:
            raise RuntimeError("release path blew up")

        yield _release

    monkeypatch.setattr(strata, "admit_release", _exploding_admission)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == STOP_FAILED_CODE
    assert "release path blew up" in body["message"]
    assert _llama_actions(events) == []
    assert mgr.current_model is None


# --------- review finding: an owned child that is not ready still holds VRAM
def test_api_ensure_releases_an_owned_engine_that_is_not_ready(
    tmp_path: Path,
    strata_engine,
    injection_reset: None,
) -> None:
    """Readiness is not a footprint witness (review finding, PR-Piet).

    An engine this process started can hold its packs on the device while
    reporting not-ready — mid-load, or wedged. Classifying that as "absent"
    because the readiness probe said no would put llama-server on top of it,
    which is the very collision caretaker#54 is about. Ownership, not
    readiness, decides: the child is released first either way.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = strata_engine(events, owned=True, up=False)  # ours, not answering
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 200, resp.text
    assert resp.json()["fresh_load"] is True
    assert engine.stop_calls == 1, "an owned child is released even while not ready"
    assert "strata_stop" in events
    assert events.index("strata_stop") < events.index("start")
    assert mgr.current_model == NAME


# --------- review finding: a rejected entry must not cost the host its engine
@pytest.mark.parametrize("owned", [True, False], ids=["owned-engine", "foreign-engine"])
def test_api_ensure_leaves_strata_alone_for_an_entry_it_cannot_launch(
    owned: bool,
    tmp_path: Path,
    strata_engine,
    injection_reset: None,
) -> None:
    """The launch spec is validated BEFORE the other engine is touched.

    An entry this engine cannot launch (here: no GGUF ``path``) is refused by
    ``_switch_model_locked``. If the arbitration got there first it would either
    take a serving engine offline for a request that can never succeed, or mask
    the configuration error with an engine conflict — so the refusal has to win.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {"broken": {"context": 4096}})
    _share_events(llama, events)
    engine = strata_engine(events, owned=owned)
    init(mgr)

    resp = _post("/ensure", "broken")

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == "model_entry_not_launchable", body
    assert body["error"] != REFUSAL_CODE, "a configuration error is not a device conflict"
    assert body["model"] == "broken"
    assert engine.stop_calls == 0, "a doomed request must not take the engine offline"
    assert engine.up is True
    assert _llama_actions(events) == []


# ------------------------------------- caretaker#97: the Basalt direction
# Measured 2026-12-25 14:38Z: caretaker's own basalt engine held 13,840 MiB on
# the 5060 Ti while the llama surface had no probe for it, so the next llama
# load died inside llama.cpp with ``cudaMalloc failed: out of memory`` (503),
# and POST /basalt/release freed the GPU. The llama -> Basalt direction mirrors
# the Strata lane above: an owned engine is swapped out, a foreign or
# unreadable one is refused with a typed 409, and a busy admission takes
# nothing down.
def test_api_ensure_stops_an_owned_basalt_engine_before_loading_llama(
    tmp_path: Path,
    basalt_engine,
    injection_reset: None,
) -> None:
    """RED before #97: llama-server started while the basalt engine held the GPU."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=True)
    up_at_llama_start: list[bool] = []
    real_start = llama.start

    async def _recording_start() -> None:
        up_at_llama_start.append(engine.up)
        await real_start()

    llama.start = _recording_start  # type: ignore[method-assign]
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 200, resp.text
    assert resp.json()["ok"] is True
    assert resp.json()["fresh_load"] is True
    # The swap happened, and it happened first.
    assert "basalt_stop" in events
    assert events.index("basalt_stop") < events.index("start")
    # The engine was gone by the time llama-server started: no overlap.
    assert up_at_llama_start == [False]
    assert engine.signals, "the stop signalled the basalt tree"
    assert mgr.current_model == NAME


def test_owned_basalt_swap_is_logged(
    tmp_path: Path,
    basalt_engine,
    injection_reset: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The Basalt unload is reported, not silent: an operator must be able to read it."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    basalt_engine(events, owned=True)
    init(mgr)

    with caplog.at_level("INFO", logger="caretaker.manager"):
        resp = _post("/ensure", NAME)

    assert resp.status_code == 200, resp.text
    assert any(
        "basalt" in record.getMessage().lower()
        and "llama" in record.getMessage().lower()
        for record in caplog.records
    ), [r.getMessage() for r in caplog.records]


def test_api_ensure_releases_an_owned_basalt_engine_that_is_not_ready(
    tmp_path: Path,
    basalt_engine,
    injection_reset: None,
) -> None:
    """Readiness is not a footprint witness: an owned tree holds VRAM while loading."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=True, up=True, ready=False)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 200, resp.text
    assert resp.json()["fresh_load"] is True
    assert "basalt_stop" in events
    assert events.index("basalt_stop") < events.index("start")
    assert engine.up is False
    assert mgr.current_model == NAME


def test_api_ensure_refuses_a_foreign_basalt_engine_with_a_typed_error(
    tmp_path: Path,
    basalt_engine,
    injection_reset: None,
) -> None:
    """An externally started basalt engine is never killed, and no llama action runs."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=False)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == BASALT_REFUSAL_CODE
    assert body["error"] != "model_load_failed"
    assert body["engine"] == "basalt"
    assert body["model"] == NAME
    assert body["ownership"] == "foreign"
    assert "basalt" in body["message"].lower()
    assert body["action"]
    # The foreign engine is untouched and still serving.
    assert engine.signals == []
    assert engine.up is True
    # Nothing of the llama lifecycle ran: no stop, no args write, no start.
    assert _llama_actions(events) == []
    assert llama.stop_calls == 0
    assert mgr.current_model is None


@pytest.mark.parametrize(
    "owned",
    ["probe-fails", "no-record"],
    ids=["status-probe-raises", "ownership-record-unreadable"],
)
def test_api_ensure_refuses_when_basalt_ownership_cannot_be_determined(
    owned: str,
    tmp_path: Path,
    basalt_engine,
    injection_reset: None,
) -> None:
    """Fail-safe: unreadable ownership never means "the GPU is free"."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=owned)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == BASALT_REFUSAL_CODE
    assert body["engine"] == "basalt"
    assert body["ownership"] == "unknown"
    assert body["action"]
    assert engine.signals == []
    assert engine.up is True
    assert _llama_actions(events) == []
    assert mgr.current_model is None


def test_api_ensure_refuses_when_the_owned_basalt_stop_fails(
    tmp_path: Path,
    basalt_engine,
    injection_reset: None,
) -> None:
    """A stop that did not take must not be followed by a doomed llama load."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=True, stop_works=False)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == BASALT_STOP_FAILED_CODE
    assert body["error"] != "model_load_failed"
    assert body["engine"] == "basalt"
    assert body["ownership"] == "owned"
    assert body["action"]
    assert engine.up is True
    # The doomed load was refused before it touched the llama engine.
    assert _llama_actions(events) == []
    assert llama.stop_calls == 0
    assert mgr.current_model is None


def test_api_ensure_refuses_when_the_owned_basalt_release_leaves_the_engine_up(
    tmp_path: Path,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """A release callable that returns success over a serving engine is not enough."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=True)

    @contextlib.asynccontextmanager
    async def _lying_release(wait_budget: float | None = None):
        async def _release() -> dict:
            # Returns "ok" without stopping anything: the engine keeps serving.
            return {"ok": True, "up": False}

        yield _release

    monkeypatch.setattr(basalt_mod, "admit_release", _lying_release)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == BASALT_STOP_FAILED_CODE
    assert body["engine"] == "basalt"
    assert body["ownership"] == "owned"
    assert body["action"]
    assert engine.up is True
    assert _llama_actions(events) == []
    assert mgr.current_model is None


def test_api_ensure_loads_normally_when_basalt_is_not_configured(
    tmp_path: Path,
    injection_reset: None,
) -> None:
    """A host that never configured Basalt must still load llama normally."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 200, resp.text
    assert resp.json()["ok"] is True
    assert resp.json()["fresh_load"] is True
    assert mgr.current_model == NAME
    assert "start" in events


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: basalt_mod.BasaltLifecycleError(
            "basalt config is not readable", code=basalt_mod.CODE_NOT_CONFIGURED
        ),
        lambda: FileNotFoundError("no basalt installation"),
    ],
    ids=["not-configured", "missing-installation"],
)
def test_api_ensure_loads_normally_when_the_basalt_probe_reports_no_installation(
    exc_factory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """Both not-configured shapes the probe can raise let the llama load proceed."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)

    async def _unconfigured():
        raise exc_factory()

    monkeypatch.setattr(basalt_mod, "status_basalt", _unconfigured)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 200, resp.text
    assert resp.json()["fresh_load"] is True
    assert mgr.current_model == NAME
    assert "start" in events


def test_api_ensure_loads_normally_when_basalt_is_absent(
    tmp_path: Path,
    basalt_engine,
    injection_reset: None,
) -> None:
    """Configured but down: nothing on the device, so the normal load runs."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=False, up=False)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 200, resp.text
    assert resp.json()["fresh_load"] is True
    assert engine.signals == []
    assert "start" in events
    assert mgr.current_model == NAME


async def test_api_ensure_refuses_a_busy_basalt_admission_without_touching_anything(
    tmp_path: Path,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """A busy basalt admission answers 409 lifecycle_busy before any destructive step.

    The held lock is a real one in this event loop (ASGITransport), like the
    2026-12-09 incident shape. Nothing may be taken down: the basalt engine is
    untouched and no llama stop/start ran.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=True)
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "0.05")
    init(mgr)

    async with basalt_mod._lock, _async_client() as client:
        # Another basalt operation owns that surface while the request arrives.
        resp = await client.post("/ensure", json={"model": NAME}, headers=AUTH_HEADER)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == "lifecycle_busy"
    assert resp.headers.get("Retry-After")
    assert engine.signals == [], "the refusal must not signal the basalt engine"
    assert engine.up is True
    assert _llama_actions(events) == []
    assert llama.stop_calls == 0
    assert mgr.current_model is None


def test_api_ensure_refuses_an_owned_basalt_engine_that_appeared_after_the_swap(
    tmp_path: Path,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """The under-lock gate refuses, never stops (that would invert the lock order)."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=True)

    async def _skip_arbitration(self: Caretaker, model_name: str) -> None:
        """The pre-lock decision already ran and found nothing: simulate that window."""

    monkeypatch.setattr(Caretaker, "_arbitrate_basalt_engine", _skip_arbitration)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == BASALT_REFUSAL_CODE
    assert body["engine"] == "basalt"
    assert body["ownership"] == "owned"
    assert "retry" in body["action"].lower()
    assert engine.signals == [], "the locked gate must never stop the other engine"
    assert engine.up is True
    assert _llama_actions(events) == []
    assert mgr.current_model is None


async def test_watchdog_restart_defers_while_a_foreign_basalt_engine_holds_the_gpu(
    tmp_path: Path,
    basalt_engine,
) -> None:
    """A background recovery must not restart llama onto an occupied device."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    await mgr.switch_model(NAME)  # a healthy backend first: the crash comes later
    assert mgr.current_model == NAME
    engine = basalt_engine(events, owned=False)  # then an external engine takes the GPU
    llama._health_ok = False  # the backend dies *after* the load
    mgr._watchdog_backoff = 1.0
    starts_before = events.count("start")

    restarted = await mgr._watchdog_tick()

    assert restarted is False, "no restart while the other engine holds the GPU"
    assert events.count("start") == starts_before
    assert engine.signals == [], "a foreign engine is never killed by the watchdog"
    assert mgr._watchdog_backoff == 2.0, "the tick backs off like a failed load"
    assert mgr._watchdog_retry_model == NAME, "the retry target survives for the next tick"


# ------------------------- review 5055670164: evidence beats configuration state
# An engine that holds the GPU must never be reclassified as "absent" because
# its config became unreadable, and a release that cannot resolve its config is
# a failed stop rather than a no-op: either would put llama on top of a running
# Basalt tree, which is the cudaMalloc OOM #97 exists to prevent.
def test_api_ensure_stops_an_owned_basalt_engine_whose_config_reads_as_unreadable(
    tmp_path: Path,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """owned + config_error is still owned: the tree is stopped before llama loads."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=True, up=True)
    _add_config_error(monkeypatch)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 200, resp.text
    assert resp.json()["fresh_load"] is True
    assert "basalt_stop" in events
    assert events.index("basalt_stop") < events.index("start")
    assert engine.up is False
    assert mgr.current_model == NAME


def test_api_ensure_refuses_when_an_owned_basalt_engine_with_a_config_error_cannot_stop(
    tmp_path: Path,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """owned + config_error, failed stop: typed refusal, never a silent pass."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    basalt_engine(events, owned=True, up=True, stop_works=False)
    _add_config_error(monkeypatch)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == BASALT_STOP_FAILED_CODE
    assert body["engine"] == "basalt"
    assert body["ownership"] == "owned"
    assert body["action"]
    assert _llama_actions(events) == []
    assert mgr.current_model is None


def test_api_ensure_refuses_a_foreign_basalt_engine_whose_config_reads_as_unreadable(
    tmp_path: Path,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """A serving foreign engine stays foreign even with config_error set.

    The pre-review probe classified any snapshot with ``config_error`` as
    absent before consulting ``up``; a port that answers despite an unreadable
    config must refuse, not wave the llama load through.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=False, up=True)
    _add_config_error(monkeypatch)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == BASALT_REFUSAL_CODE
    assert body["engine"] == "basalt"
    assert body["ownership"] == "foreign"
    assert body["action"]
    assert engine.signals == []
    assert engine.up is True
    assert _llama_actions(events) == []
    assert mgr.current_model is None


def test_api_ensure_refuses_unreadable_ownership_despite_a_config_error(
    tmp_path: Path,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """Something serving + unreadable ownership is the fail-safe refusal."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned="no-record", up=True)
    _add_config_error(monkeypatch)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == BASALT_REFUSAL_CODE
    assert body["engine"] == "basalt"
    assert body["ownership"] == "unknown"
    assert body["action"]
    assert engine.signals == []
    assert engine.up is True
    assert _llama_actions(events) == []
    assert mgr.current_model is None


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: basalt_mod.BasaltLifecycleError(
            "basalt config vanished", code=basalt_mod.CODE_NOT_CONFIGURED
        ),
        lambda: FileNotFoundError("basalt binary vanished"),
    ],
    ids=["not-configured", "missing-file"],
)
def test_api_ensure_refuses_when_the_owned_basalt_release_cannot_resolve_its_install(
    exc_factory,
    tmp_path: Path,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """Once the engine is known-owned, CODE_NOT_CONFIGURED is a failed stop."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=True, up=True)

    @contextlib.asynccontextmanager
    async def _broken_release(wait_budget: float | None = None):
        async def _release() -> dict:
            raise exc_factory()

        yield _release

    monkeypatch.setattr(basalt_mod, "admit_release", _broken_release)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == BASALT_STOP_FAILED_CODE
    assert body["error"] != "model_load_failed"
    assert body["engine"] == "basalt"
    assert body["ownership"] == "owned"
    assert body["action"]
    assert engine.up is True
    assert _llama_actions(events) == []
    assert llama.stop_calls == 0
    assert mgr.current_model is None


def test_api_ensure_loads_normally_for_a_not_up_basalt_snapshot_with_a_config_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """A not-up snapshot with config_error is still absent: not configured loads normally."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)

    async def _unconfigured_snapshot():
        return {
            "up": False,
            "ready": False,
            "owned": False,
            "model": None,
            "pid": None,
            "config_error": "basalt config vanished (simulated)",
        }

    monkeypatch.setattr(basalt_mod, "status_basalt", _unconfigured_snapshot)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 200, resp.text
    assert resp.json()["fresh_load"] is True
    assert mgr.current_model == NAME
    assert "start" in events


# --------------------------- review 5055705742: a raising probe with a live tree
# `status_basalt()` catches its config/version failures today (so neither raise
# escapes with live state), but the probe's absent/unknown split must not depend
# on that: a status raise while `_owns_engine`/`_process` still exists is
# `unknown` and refuses, never the not-configured `absent`.
@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: basalt_mod.BasaltLifecycleError(
            "basalt config vanished", code=basalt_mod.CODE_NOT_CONFIGURED
        ),
        lambda: FileNotFoundError("basalt installation vanished"),
    ],
    ids=["not-configured", "missing-file"],
)
def test_api_ensure_refuses_when_the_basalt_probe_raises_with_a_live_owned_tree(
    exc_factory,
    tmp_path: Path,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """Live ownership/process state turns a raising status probe into unknown."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=True, up=True)

    async def _raising():
        raise exc_factory()

    monkeypatch.setattr(basalt_mod, "status_basalt", _raising)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == BASALT_REFUSAL_CODE
    assert body["engine"] == "basalt"
    assert body["ownership"] == "unknown"
    assert body["action"]
    assert engine.signals == []
    assert engine.up is True
    assert _llama_actions(events) == []
    assert mgr.current_model is None


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: basalt_mod.BasaltLifecycleError(
            "basalt config vanished", code=basalt_mod.CODE_NOT_CONFIGURED
        ),
        lambda: FileNotFoundError("basalt installation vanished"),
    ],
    ids=["not-configured", "missing-file"],
)
def test_api_ensure_loads_normally_when_a_status_raise_has_no_ownership_state(
    exc_factory,
    tmp_path: Path,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """The same raise without an ownership/process record is still absent."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=False, up=False)

    async def _raising():
        raise exc_factory()

    monkeypatch.setattr(basalt_mod, "status_basalt", _raising)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 200, resp.text
    assert resp.json()["fresh_load"] is True
    assert engine.signals == []
    assert "start" in events
    assert mgr.current_model == NAME


# ------------------------ review 5055705745: decisions before destructive stops
# Both peer probes/refusals are read-only and complete before either owned
# engine is stopped, so a foreign/unreadable Basalt refusal can no longer cost
# the host its Strata engine.
def test_api_ensure_refuses_a_foreign_basalt_without_stopping_owned_strata(
    tmp_path: Path,
    strata_engine,
    basalt_engine,
    injection_reset: None,
) -> None:
    """Owned strata + foreign basalt: 409 basalt_engine_running, strata untouched."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    strata_fake = strata_engine(events, owned=True)
    basalt_fake = basalt_engine(events, owned=False, up=True)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == BASALT_REFUSAL_CODE
    assert body["engine"] == "basalt"
    assert body["ownership"] == "foreign"
    assert body["action"]
    # The refusal was decided before any destructive step: strata still serves.
    assert "strata_stop" not in events
    assert strata_fake.stop_calls == 0
    assert strata_fake.up is True
    assert basalt_fake.signals == []
    assert basalt_fake.up is True
    assert _llama_actions(events) == []
    assert mgr.current_model is None


async def test_api_ensure_busy_strata_admission_with_both_owned_keeps_both_serving(
    tmp_path: Path,
    strata_engine,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """A busy Strata admission refuses before anything is stopped or released.

    Strata's lifecycle lock is reserved first (the shared order); when it is
    busy past the budget the answer is 409 lifecycle_busy with both engines
    still serving and basalt's lock never entered.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    strata_fake = strata_engine(events, owned=True)
    basalt_fake = basalt_engine(events, owned=True, up=True)
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "0.05")
    init(mgr)

    async with strata._lifecycle_lock, _async_client() as client:
        resp = await client.post("/ensure", json={"model": NAME}, headers=AUTH_HEADER)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == "lifecycle_busy"
    assert resp.headers.get("Retry-After")
    assert "strata_stop" not in events
    assert "basalt_stop" not in events
    assert strata_fake.stop_calls == 0
    assert strata_fake.up is True
    assert basalt_fake.signals == []
    assert basalt_fake.up is True
    assert _llama_actions(events) == []
    assert mgr.current_model is None


# ------------------------------ review 5055766419: the Basalt gate needs pins
# _arbitrate_basalt_engine repeats the Strata gate (llama-owned, launchable
# entry). An entry it must not handle may never cost the host its owned Basalt
# engine — and the locked path's own refusal has to stay the answer.
def test_api_ensure_refuses_a_non_llama_entry_without_touching_an_owned_basalt_engine(
    tmp_path: Path,
    basalt_engine,
    injection_reset: None,
) -> None:
    """Owned basalt + a Strata entry: the locked path's 409, basalt untouched."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {STRATA_MODEL: FLAT_STRATA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=True, up=True)
    init(mgr)

    resp = _post("/ensure", STRATA_MODEL)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == "model_engine_not_served"
    assert body["engine"] == "strata"
    assert body["model"] == STRATA_MODEL
    assert engine.signals == [], "a foreign engine's entry must not cost the host its engine"
    assert engine.up is True
    assert _llama_actions(events) == []
    assert mgr.current_model is None


def test_api_ensure_refuses_an_unlaunchable_llama_entry_without_touching_owned_basalt(
    tmp_path: Path,
    basalt_engine,
    injection_reset: None,
) -> None:
    """Owned basalt + an unlaunchable llama entry: 409 not-launchable, basalt untouched."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {"broken": {"context": 4096}})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=True, up=True)
    init(mgr)

    resp = _post("/ensure", "broken")

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == "model_entry_not_launchable"
    assert body["model"] == "broken"
    assert engine.signals == [], "a doomed request must not take the engine offline"
    assert engine.up is True
    assert _llama_actions(events) == []
    assert mgr.current_model is None


# --------------------------- review 5055811959: re-probe under the held admission
# Two concurrent `/ensure` requests both decide "owned" from probes taken before
# the admission; only the first may stop the engine. The second must re-probe
# under the held admission, see nothing left to release, skip the release and
# still load llama — never a spurious `basalt_engine_stop_failed` from calling
# the reserved release on an engine that is already gone.
async def test_two_concurrent_ensures_stop_an_owned_basalt_engine_once(
    tmp_path: Path,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """Exactly one stop; the stale second decision skips the release and loads."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=True, up=True)
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "5")
    real_admit = basalt_mod.admit_release
    attempts = 0
    second_at_admission = asyncio.Event()

    @contextlib.asynccontextmanager
    async def _barrier_admission(wait_budget: float | None = None):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            # Hold the first requester before its admission so the second
            # request's own pre-lock probe also reads the engine as owned.
            await asyncio.wait_for(second_at_admission.wait(), timeout=2.0)
        elif attempts == 2:
            second_at_admission.set()
        async with real_admit(wait_budget) as release:
            yield release

    monkeypatch.setattr(basalt_mod, "admit_release", _barrier_admission)
    init(mgr)

    async with _async_client() as client:
        responses = await asyncio.gather(
            client.post("/ensure", json={"model": NAME}, headers=AUTH_HEADER),
            client.post("/ensure", json={"model": NAME}, headers=AUTH_HEADER),
        )

    assert [response.status_code for response in responses] == [200, 200], [
        response.text for response in responses
    ]
    assert all(response.json()["ok"] is True for response in responses)
    assert attempts == 2, "both requests reached the admission on an owned probe"
    assert events.count("basalt_stop") == 1, "the engine is stopped exactly once"
    assert len(engine.signals) == 1
    assert engine.up is False
    assert mgr.current_model == NAME


async def test_two_concurrent_ensures_stop_an_owned_strata_engine_once(
    tmp_path: Path,
    strata_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """The Strata lane has the same stale-probe guard: exactly one stop, both 200."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = strata_engine(events, owned=True)
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "5")
    real_admit = strata.admit_release
    attempts = 0
    second_at_admission = asyncio.Event()

    @contextlib.asynccontextmanager
    async def _barrier_admission(wait_budget: float | None = None):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            await asyncio.wait_for(second_at_admission.wait(), timeout=2.0)
        elif attempts == 2:
            second_at_admission.set()
        async with real_admit(wait_budget) as release:
            yield release

    monkeypatch.setattr(strata, "admit_release", _barrier_admission)
    init(mgr)

    async with _async_client() as client:
        responses = await asyncio.gather(
            client.post("/ensure", json={"model": NAME}, headers=AUTH_HEADER),
            client.post("/ensure", json={"model": NAME}, headers=AUTH_HEADER),
        )

    assert [response.status_code for response in responses] == [200, 200], [
        response.text for response in responses
    ]
    assert all(response.json()["ok"] is True for response in responses)
    assert attempts == 2
    assert events.count("strata_stop") == 1, "the engine is stopped exactly once"
    assert engine.stop_calls == 1
    assert engine.up is False
    assert mgr.current_model == NAME


# ------------------------ review 5055811969: one wait budget for the whole path
async def test_switch_model_spends_one_wait_budget_across_peer_and_lifecycle_waits(
    tmp_path: Path,
    strata_engine,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """The peer admissions and the lifecycle wait share one deadline.

    A held Strata admission succeeds after 0.3 s; the held llama lifecycle lock
    then refuses with what is left of the 0.6 s budget — total elapsed stays
    near one budget instead of three, and the 409 message reports the remaining
    wait budget rather than the original one.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    strata_engine(events, owned=True)
    basalt_engine(events, owned=True, up=True)
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "0.6")
    init(mgr)

    holder_ready = asyncio.Event()

    async def _hold_strata_then_release() -> None:
        async with strata._lifecycle_lock:
            holder_ready.set()
            await asyncio.sleep(0.3)

    async with mgr._lifecycle_lock:  # a switch in flight holds the llama lock
        holder = asyncio.create_task(_hold_strata_then_release())
        try:
            await holder_ready.wait()  # the strata admission really has to wait
            started = time.monotonic()
            async with _async_client() as client:
                resp = await client.post(
                    "/ensure", json={"model": NAME}, headers=AUTH_HEADER
                )
        finally:
            await holder
    elapsed = time.monotonic() - started

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == "lifecycle_busy"
    assert resp.headers.get("Retry-After")
    assert "lifecycle lock" in body["message"]
    # Total wait across strata admission + basalt admission + lifecycle lock is
    # bounded by the single ~0.6s budget, not 0.3 + 0.6 + 0.6. The lower bound
    # pins that the strata admission really waited; the upper wall-clock bound
    # is deliberately loose for loaded CI runners (review 5055866533) — the
    # robust detector for the shared budget is the reported remaining budget.
    assert 0.35 <= elapsed < 2.0, f"waited {elapsed:.3f}s"
    match = re.search(r"wait budget ([0-9.]+)s", body["message"])
    assert match is not None, body["message"]
    reported = float(match.group(1))
    # A fresh-budget regression reports ~0.6s; the upper bound leaves headroom
    # for a loaded runner delaying the request before the Strata admission,
    # which shrinks that wait and raises the reported remainder (review 5056511202).
    assert 0.05 < reported < 0.55, (
        f"the 409 must report the remaining budget, not the original 0.6s: {reported}"
    )


def test_api_ensure_refuses_unknown_basalt_without_stopping_owned_strata(
    tmp_path: Path,
    strata_engine,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """Owned strata + unreadable basalt ownership: 409 unknown, strata untouched."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    strata_fake = strata_engine(events, owned=True)
    basalt_engine(events, owned=True, up=True)

    async def _raising():
        raise RuntimeError("basalt status probe exploded")

    monkeypatch.setattr(basalt_mod, "status_basalt", _raising)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == BASALT_REFUSAL_CODE
    assert body["engine"] == "basalt"
    assert body["ownership"] == "unknown"
    assert body["action"]
    assert "strata_stop" not in events
    assert strata_fake.stop_calls == 0
    assert strata_fake.up is True
    assert _llama_actions(events) == []
    assert mgr.current_model is None


def test_api_ensure_stops_both_owned_peer_engines_before_loading_llama(
    tmp_path: Path,
    strata_engine,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """No refusal stands: both owned engines are stopped before the llama start.

    Also pins the shared lock order (caretaker#97 review 5055766397): strata's
    lifecycle lock is reserved first and basalt's module lock second — the
    order ``strata.ensure_strata`` already takes them — and both are free again
    for a following operation.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    strata_fake = strata_engine(events, owned=True)
    basalt_fake = basalt_engine(events, owned=True, up=True)

    real_strata_admit = strata.admit_release

    @contextlib.asynccontextmanager
    async def _recording_strata_admit(wait_budget: float | None = None):
        events.append("strata_admit")
        async with real_strata_admit(wait_budget) as release:
            yield release

    real_basalt_admit = basalt_mod.admit_release

    @contextlib.asynccontextmanager
    async def _recording_basalt_admit(wait_budget: float | None = None):
        events.append("basalt_admit")
        async with real_basalt_admit(wait_budget) as release:
            yield release

    monkeypatch.setattr(strata, "admit_release", _recording_strata_admit)
    monkeypatch.setattr(basalt_mod, "admit_release", _recording_basalt_admit)
    init(mgr)

    resp = _post("/ensure", NAME)

    assert resp.status_code == 200, resp.text
    assert resp.json()["fresh_load"] is True
    # Both locks are reserved in the strata-path order before any stop runs.
    assert "strata_admit" in events
    assert "basalt_admit" in events
    assert events.index("strata_admit") < events.index("basalt_admit")
    assert events.index("basalt_admit") < events.index("strata_stop")
    assert "strata_stop" in events
    assert "basalt_stop" in events
    assert events.index("strata_stop") < events.index("start")
    assert events.index("basalt_stop") < events.index("start")
    assert strata_fake.up is False
    assert basalt_fake.up is False
    assert mgr.current_model == NAME
    # The swap released both admissions: the shared locks are free again and a
    # subsequent operation is served normally.
    assert strata._lifecycle_lock.locked() is False
    assert basalt_mod._lock.locked() is False
    second = _post("/ensure", NAME)
    assert second.status_code == 200, second.text
    assert second.json()["ok"] is True


async def test_api_ensure_busy_basalt_admission_keeps_owned_strata_serving(
    tmp_path: Path,
    strata_engine,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """The Basalt admission is reserved before the owned Strata stop.

    A busy Basalt lock must answer 409 lifecycle_busy with the serving Strata
    engine untouched — the reservation before the destructive step.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    strata_fake = strata_engine(events, owned=True)
    basalt_fake = basalt_engine(events, owned=True, up=True)
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "0.05")
    init(mgr)

    async with basalt_mod._lock, _async_client() as client:
        resp = await client.post("/ensure", json={"model": NAME}, headers=AUTH_HEADER)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == "lifecycle_busy"
    assert resp.headers.get("Retry-After")
    assert "strata_stop" not in events
    assert strata_fake.stop_calls == 0
    assert strata_fake.up is True
    assert basalt_fake.signals == []
    assert basalt_fake.up is True
    assert _llama_actions(events) == []
    assert mgr.current_model is None


# ------------------------ review 5055866541: Strata release failure unwinds basalt
async def test_strata_release_failure_with_both_owned_unwinds_the_basalt_admission(
    tmp_path: Path,
    strata_engine,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """A Strata release failure under the reserved Basalt admission unwinds cleanly.

    Both peers are owned; the admissions are reserved (strata then basalt), the
    strata release raises, and the AsyncExitStack must free the Basalt admission
    too: 409 strata_engine_stop_failed, the Basalt engine still serving, both
    peer locks free (a later POST /basalt/release acquires the lock without
    hanging and stops the engine), no llama start.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    strata_engine(events, owned=True)
    basalt_fake = basalt_engine(events, owned=True, up=True)
    init(mgr)

    async def _failing_stop_locked() -> dict:
        raise strata.StrataLifecycleError(
            "strata did not stop: simulated", code=strata.CODE_STOP_FAILED
        )

    monkeypatch.setattr(strata, "_stop_locked", _failing_stop_locked)

    async with _async_client() as client:
        resp = await client.post("/ensure", json={"model": NAME}, headers=AUTH_HEADER)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == STOP_FAILED_CODE
    assert body["engine"] == "strata"
    assert body["ownership"] == "owned"
    assert body["action"]
    assert "strata did not stop: simulated" in body["message"]
    # The Basalt engine is still serving and untouched by the failed Strata stop.
    assert basalt_fake.up is True
    assert basalt_fake.signals == []
    assert "basalt_stop" not in events
    assert "strata_stop" not in events
    assert _llama_actions(events) == []
    assert mgr.current_model is None
    # Both peer locks were unwound by the exit stack.
    assert strata._lifecycle_lock.locked() is False
    assert basalt_mod._lock.locked() is False
    async with _async_client() as client:
        released = await asyncio.wait_for(
            client.post("/basalt/release", headers=AUTH_HEADER), timeout=2.0
        )
    assert released.status_code == 200, released.text
    assert basalt_fake.up is False


# ------------------------ review 5055932141: probe time is not admission budget
async def test_slow_basalt_probe_does_not_eat_the_admission_budget(
    tmp_path: Path,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """The deadline starts after the read-only probes, not before them.

    ``status_basalt()`` is slowed to 0.3 s while another basalt operation holds
    the module lock: the admission must still wait its full 0.5 s budget before
    refusing ``lifecycle_busy`` (and report ~0.5 s, not ~0.2 s), so a slow peer
    probe can never shrink the budget that decides whether a stop is safe.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=True, up=True)
    real_status = basalt_mod.status_basalt

    async def _slow_status():
        await asyncio.sleep(0.3)
        return await real_status()

    monkeypatch.setattr(basalt_mod, "status_basalt", _slow_status)
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "0.5")
    init(mgr)

    started = time.monotonic()
    async with basalt_mod._lock, _async_client() as client:
        resp = await client.post("/ensure", json={"model": NAME}, headers=AUTH_HEADER)
    elapsed = time.monotonic() - started

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == "lifecycle_busy"
    assert resp.headers.get("Retry-After")
    match = re.search(r"wait budget ([0-9.]+)s", body["message"])
    assert match is not None, body["message"]
    reported = float(match.group(1))
    assert reported > 0.4, (
        f"the 0.3s probe must not be charged to the 0.5s admission budget: {reported}"
    )
    assert elapsed >= 0.7, f"probe + admission wait took only {elapsed:.3f}s"
    assert engine.signals == []
    assert engine.up is True
    assert _llama_actions(events) == []
    assert mgr.current_model is None


# ------------------------ review 5055932164: re-probe refuses foreign/unknown
async def test_concurrent_ensure_reprobe_refuses_a_foreign_basalt_engine(
    tmp_path: Path,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """The under-admission re-probe refuses a foreign engine, never skips it.

    Both requests read ``owned`` before the admission; the first stops the tree
    and, once its admission is done, a foreign basalt engine answers on the
    port. The waiting request's re-probe under the held admission must raise
    409 ``basalt_engine_running`` with ``ownership: "foreign"`` — a regression
    that treated the non-owned probe as "nothing left to stop" would load llama
    next to the foreign engine.
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=True, up=True)
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "5")
    real_admit = basalt_mod.admit_release
    attempts = 0
    second_at_admission = asyncio.Event()

    @contextlib.asynccontextmanager
    async def _admission(wait_budget: float | None = None):
        nonlocal attempts
        attempts += 1
        first = attempts == 1
        if first:
            await asyncio.wait_for(second_at_admission.wait(), timeout=2.0)
        elif attempts == 2:
            second_at_admission.set()
        ctx = real_admit(wait_budget)
        release = await ctx.__aenter__()
        stops_before = events.count("basalt_stop")
        try:
            yield release
        finally:
            if events.count("basalt_stop") > stops_before:
                # The first request stopped and verified its own engine. A
                # foreign engine now answers for the request still waiting on
                # the admission (set before the lock is released).
                engine.up = True
            await ctx.__aexit__(None, None, None)

    monkeypatch.setattr(basalt_mod, "admit_release", _admission)
    init(mgr)

    async with _async_client() as client:
        responses = await asyncio.gather(
            client.post("/ensure", json={"model": NAME}, headers=AUTH_HEADER),
            client.post("/ensure", json={"model": NAME}, headers=AUTH_HEADER),
        )

    assert attempts == 2, "both requests reached the admission on an owned probe"
    for response in responses:
        assert response.status_code == 409, response.text
        body = response.json()
        assert body["error"] == BASALT_REFUSAL_CODE
        assert body["engine"] == "basalt"
        assert body["ownership"] == "foreign"
    assert events.count("basalt_stop") == 1
    assert _llama_actions(events) == []
    assert engine.up is True, "the foreign engine still serves, untouched"
    assert mgr.current_model is None


async def test_concurrent_ensure_reprobe_refuses_a_foreign_strata_engine(
    tmp_path: Path,
    strata_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """The same foreign re-probe pin for the Strata lane."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = strata_engine(events, owned=True)
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "5")
    real_admit = strata.admit_release
    attempts = 0
    second_at_admission = asyncio.Event()

    @contextlib.asynccontextmanager
    async def _admission(wait_budget: float | None = None):
        nonlocal attempts
        attempts += 1
        first = attempts == 1
        if first:
            await asyncio.wait_for(second_at_admission.wait(), timeout=2.0)
        elif attempts == 2:
            second_at_admission.set()
        ctx = real_admit(wait_budget)
        release = await ctx.__aenter__()
        stops_before = events.count("strata_stop")
        try:
            yield release
        finally:
            if events.count("strata_stop") > stops_before:
                # A foreign Strata engine answers for the waiter's re-probe.
                strata._owns_engine = False
                engine.up = True
            await ctx.__aexit__(None, None, None)

    monkeypatch.setattr(strata, "admit_release", _admission)
    init(mgr)

    async with _async_client() as client:
        responses = await asyncio.gather(
            client.post("/ensure", json={"model": NAME}, headers=AUTH_HEADER),
            client.post("/ensure", json={"model": NAME}, headers=AUTH_HEADER),
        )

    assert attempts == 2
    for response in responses:
        assert response.status_code == 409, response.text
        body = response.json()
        assert body["error"] == REFUSAL_CODE
        assert body["engine"] == "strata"
        assert body["ownership"] == "foreign"
    assert events.count("strata_stop") == 1
    assert _llama_actions(events) == []
    assert engine.up is True, "the foreign engine still serves, untouched"
    assert mgr.current_model is None


# ------------------------ review 5056465503: stop time is not an admission wait
async def test_slow_peer_stop_outliving_the_budget_still_takes_a_free_lifecycle_lock(
    tmp_path: Path,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """A stop that outlives the wait budget must not 409 on a FREE lifecycle lock.

    The owned Basalt tree ignores SIGTERM and dies only on SIGKILL after the
    0.35 s stop timeout — longer than the 0.15 s wait budget. The budget is then
    spent (<= 0 left), but the llama lifecycle lock is free and unwaited:
    ``AdmissionBudget.acquire``'s expired-budget probe path still takes it, so
    the switch succeeds and llama loads (review 5056465503).
    """
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=True, up=True)

    def _wedged_signal_group(sig) -> None:
        engine.signals.append(sig)
        if sig == signal.SIGKILL:
            engine.up = False
            events.append("basalt_stop")

    monkeypatch.setattr(basalt_mod, "stop_timeout", lambda: 0.35)
    monkeypatch.setattr(basalt_mod, "kill_timeout", lambda: 0.05)
    monkeypatch.setattr(basalt_mod, "_signal_group", _wedged_signal_group)
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "0.15")
    init(mgr)

    async with _async_client() as client:
        resp = await client.post("/ensure", json={"model": NAME}, headers=AUTH_HEADER)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ok"] is True
    assert body["loaded_model"] == NAME
    assert engine.up is False
    assert engine.signals == [signal.SIGTERM, signal.SIGKILL]
    assert events.count("basalt_stop") == 1
    assert "start" in events, "the free lifecycle lock was taken and llama loaded"
    assert mgr.current_model == NAME


async def test_slow_peer_stop_with_a_busy_lifecycle_lock_still_refuses_lifecycle_busy(
    tmp_path: Path,
    basalt_engine,
    monkeypatch: pytest.MonkeyPatch,
    injection_reset: None,
) -> None:
    """The same slow stop with a HELD lifecycle lock still refuses at 0 remaining."""
    events: list[str] = []
    mgr, llama = _manager(tmp_path, {NAME: FLAT_LLAMA})
    _share_events(llama, events)
    engine = basalt_engine(events, owned=True, up=True)

    def _wedged_signal_group(sig) -> None:
        engine.signals.append(sig)
        if sig == signal.SIGKILL:
            engine.up = False
            events.append("basalt_stop")

    monkeypatch.setattr(basalt_mod, "stop_timeout", lambda: 0.35)
    monkeypatch.setattr(basalt_mod, "kill_timeout", lambda: 0.05)
    monkeypatch.setattr(basalt_mod, "_signal_group", _wedged_signal_group)
    monkeypatch.setenv("CARETAKER_LIFECYCLE_WAIT_SECONDS", "0.15")
    init(mgr)

    async with mgr._lifecycle_lock, _async_client() as client:
        resp = await client.post("/ensure", json={"model": NAME}, headers=AUTH_HEADER)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == "lifecycle_busy"
    assert resp.headers.get("Retry-After")
    assert "wait budget 0s" in body["message"], body["message"]
    assert engine.up is False, "the owned peer stop did run before the refusal"
    assert events.count("basalt_stop") == 1
    assert _llama_actions(events) == []
    assert mgr.current_model is None
