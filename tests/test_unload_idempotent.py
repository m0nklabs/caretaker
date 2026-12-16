"""Issue #29 — ``POST /unload`` idempotency decided from the backend's real state.

The unload guard must not trust the ``is_unloaded`` bookkeeping flag alone:

* a fresh daemon / a backend that is not running is a no-op 200, and the
  bookkeeping converges to unloaded;
* a fresh daemon's ``GET /status`` never reports the self-contradictory
  ``is_unloaded: false`` + ``backend_alive: false`` pair;
* ``systemctl stop`` on a unit that is not loaded (rc=5, "Unit ... not loaded")
  is already stopped, while any other stop failure stays a real 500.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from caretaker.manager_llamacpp import SystemdServerProcess
from caretaker.server import app, init

from test_phase_a import FakeServerProcess, _FakeProc, _make_manager

AUTH = {"Authorization": "Bearer test-secret"}


@pytest.fixture
def isolated_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate the manager's deployment files + env to a per-test tmp dir."""
    monkeypatch.setenv("CARETAKER_LLAMA_SLOTS_DIR", "/usr/local/share/caretaker/fixture_slots")
    monkeypatch.setenv("CARETAKER_SERVER_URL", "http://127.0.0.1:11440")
    import caretaker.manager_llamacpp as manager_mod

    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_ARGS_FILE", tmp_path / "current_model.args")
    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_ENV_FILE", tmp_path / "current_model.env")
    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_SIG_FILE", tmp_path / "current_model.sig")


@pytest.fixture
def injection_reset(monkeypatch: pytest.MonkeyPatch, isolated_api_lifespan):
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    yield
    init(None)


class _StopRaisingFake(FakeServerProcess):
    """Running fake whose ``stop()`` raises a scripted error."""

    def __init__(self, error: BaseException) -> None:
        super().__init__(health_ok=True)
        self._stop_error = error

    async def stop(self) -> None:
        self.events.append("stop")
        self.stop_calls += 1
        raise self._stop_error


# ── fresh start: status + no-op unload from real state ──────────────────


def test_fresh_daemon_status_does_not_contradict_unloaded_and_backend_alive(
    tmp_path: Path, isolated_paths: None
) -> None:
    mgr = _make_manager(tmp_path, process=FakeServerProcess(health_ok=False))

    health = mgr.health()

    assert health["is_unloaded"] is True
    assert health["backend_alive"] is False
    assert health["loaded_model"] is None
    assert health["needs_reload"] is True


def test_api_status_fresh_daemon_is_consistent(
    tmp_path: Path, isolated_paths: None, injection_reset
) -> None:
    mgr = _make_manager(tmp_path, process=FakeServerProcess(health_ok=False))
    init(mgr)
    client = TestClient(app)

    resp = client.get("/status", headers=AUTH)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["is_unloaded"] is True
    assert body["backend_alive"] is False


def test_api_unload_with_nothing_loaded_returns_200_twice(
    tmp_path: Path, isolated_paths: None, injection_reset
) -> None:
    """Nothing ever loaded: both calls are no-op 200, no stop is attempted."""
    proc = FakeServerProcess(health_ok=False)
    mgr = _make_manager(tmp_path, process=proc)
    init(mgr)
    client = TestClient(app)

    first = client.post("/unload", headers=AUTH)
    second = client.post("/unload", headers=AUTH)

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json() == {"ok": True, "is_unloaded": True}
    assert second.json() == {"ok": True, "is_unloaded": True}
    assert proc.stop_calls == 0
    assert mgr.is_unloaded is True
    assert mgr.current_model is None
    health = mgr.health()
    assert health["is_unloaded"] is True
    assert health["backend_alive"] is False


async def test_unload_converges_bookkeeping_when_backend_is_not_running(
    tmp_path: Path, isolated_paths: None
) -> None:
    """The guard checks the real probe even when ``is_unloaded`` is False."""
    proc = FakeServerProcess(health_ok=False)
    mgr = _make_manager(
        tmp_path,
        process=proc,
        vram_limit_mb=500,
        models={"minimal": {"path": "/home/flip/models/minimal.gguf", "size_mb": 300}},
    )
    assert mgr.vram is not None
    await mgr.vram.acquire("minimal", 300)
    mgr.current_model = "minimal"
    mgr.is_unloaded = False
    mgr._loaded_at = 1234.0
    mgr.launched_context = 8192

    await mgr.unload()

    assert proc.stop_calls == 0
    assert mgr.is_unloaded is True
    assert mgr.current_model is None
    assert mgr._loaded_at is None
    assert mgr.launched_context is None
    assert "minimal" not in mgr.vram.active_counts
    health = mgr.health()
    assert health["is_unloaded"] is True
    assert health["backend_alive"] is False


# ── running backend: still stopped ──────────────────────────────────────


def test_api_unload_with_running_backend_still_stops_it(
    tmp_path: Path, isolated_paths: None, injection_reset
) -> None:
    proc = FakeServerProcess()
    mgr = _make_manager(tmp_path, process=proc)
    init(mgr)
    client = TestClient(app)

    ensure = client.post("/ensure", json={"model": "minimal"}, headers=AUTH)
    assert ensure.status_code == 200, ensure.text
    assert proc.stop_calls == 1
    assert mgr.current_model == "minimal"
    assert mgr.is_unloaded is False

    unload = client.post("/unload", headers=AUTH)

    assert unload.status_code == 200, unload.text
    assert unload.json() == {"ok": True, "is_unloaded": True}
    assert proc.stop_calls == 2
    assert mgr.current_model is None
    assert mgr.is_unloaded is True
    health = mgr.health()
    assert health["is_unloaded"] is True
    assert health["backend_alive"] is False


# ── not-loaded stop is success; other failures stay 500 ─────────────────


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError(
            "systemctl stop llama-server failed (rc=5): Failed to stop "
            "llama-server.service: Unit llama-server.service not loaded."
        ),
        OSError("Unit llama-server.service not loaded."),
    ],
)
def test_api_unload_treats_not_loaded_stop_error_as_already_stopped(
    tmp_path: Path, isolated_paths: None, injection_reset, error: BaseException
) -> None:
    proc = _StopRaisingFake(error)
    mgr = _make_manager(tmp_path, process=proc)
    mgr.current_model = "minimal"
    mgr.is_unloaded = False
    mgr._loaded_at = 1.0
    init(mgr)
    client = TestClient(app)

    resp = client.post("/unload", headers=AUTH)

    assert resp.status_code == 200, resp.text
    assert resp.json() == {"ok": True, "is_unloaded": True}
    assert proc.stop_calls == 1
    assert mgr.is_unloaded is True
    assert mgr.current_model is None


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("systemctl stop llama-server failed (rc=3): sudo: a password is required"),
        OSError("sudo: a password is required"),
        RuntimeError(
            "systemctl stop llama-server failed (rc=5): Failed to stop "
            "llama-server.service: Access denied"
        ),
    ],
)
def test_api_unload_genuine_stop_failure_stays_500(
    tmp_path: Path, isolated_paths: None, injection_reset, error: BaseException
) -> None:
    proc = _StopRaisingFake(error)
    mgr = _make_manager(tmp_path, process=proc)
    mgr.current_model = "minimal"
    mgr.is_unloaded = False
    mgr._loaded_at = 1.0
    init(mgr)
    client = TestClient(app)

    resp = client.post("/unload", headers=AUTH)

    assert resp.status_code == 500, resp.text
    body = resp.json()
    assert body["error"] == "unload_failed"
    assert str(error) in body["message"]
    # A failed stop must not mark the running backend as unloaded.
    assert mgr.is_unloaded is False
    assert mgr.current_model == "minimal"
    assert mgr._loaded_at == 1.0


async def test_systemd_stop_treats_rc5_unit_not_loaded_as_already_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_exec(*args, **kwargs):
        return _FakeProc(
            5,
            b"Failed to stop llama-server.service: "
            b"Unit llama-server.service not loaded.\n",
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    proc = SystemdServerProcess(service="llama-server")

    await proc.stop()  # must not raise


async def test_systemd_stop_rc5_other_message_still_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_exec(*args, **kwargs):
        return _FakeProc(
            5,
            b"Failed to stop llama-server.service: Access denied\n",
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    proc = SystemdServerProcess(service="llama-server")

    with pytest.raises(RuntimeError, match="systemctl stop llama-server failed"):
        await proc.stop()
