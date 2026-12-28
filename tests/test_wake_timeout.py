"""llama readiness budget expiry is a wake timeout, not a load failure (caretaker#226).

A cold llama start that is still loading when the readiness budget runs out
used to reach the client as ``503 model_load_failed`` (with crash details built
from a backend that never crashed), so a slow wake looked like a broken
engine. These tests pin the split between the two cases on both layers:

* manager: a stalled start (process alive/unknown, no crash evidence) raises
  :class:`ModelWakeTimeout`, a :class:`ModelLoadError` subclass; a backend that
  crashed, died on its own, exited non-zero, failed or crash-looped still
  raises plain :class:`ModelLoadError` with its crash record — both on the
  primary switch and on the bounded post-mismatch retry;
* control API: ``POST /ensure`` maps :class:`ModelWakeTimeout` to
  ``503 {"error": "model_wake_timeout", "message": ..., "crash_details": null}``
  while a real load failure keeps ``model_load_failed`` + ``crash_details``
  and every other typed code keeps its existing status and body.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

# Ensure tests/ is importable even when not running under pytest's prepend mode.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from caretaker.manager_llamacpp import (
    CrashRecord,
    LifecycleBusyError,
    ModelLoadError,
    ModelMismatchError,
    ModelWakeTimeout,
    StrataEngineConflictError,
)
from caretaker.server import app, init
from caretaker.vram import VramLimitExceededError

from test_phase_a import SLOTS, FakeServerProcess, _make_manager

AUTH_HEADER = {"Authorization": "Bearer test-secret"}


@pytest.fixture
def isolated_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate the manager's deployment files + env to a per-test tmp dir."""
    monkeypatch.setenv("CARETAKER_LLAMA_SLOTS_DIR", SLOTS)
    monkeypatch.setenv("CARETAKER_SERVER_URL", "http://127.0.0.1:11440")
    import caretaker.manager_llamacpp as manager_mod

    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_ARGS_FILE", tmp_path / "current_model.args")
    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_ENV_FILE", tmp_path / "current_model.env")
    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_SIG_FILE", tmp_path / "current_model.sig")


@pytest.fixture
def injection_reset(monkeypatch: pytest.MonkeyPatch, isolated_api_lifespan: Any) -> Any:
    """Configure the control key + reset the server singleton after each API test."""
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    yield
    init(None)


def _client() -> TestClient:
    return TestClient(app)


# --------------------------------------------------------------- manager fakes
class _ScriptedProcess(FakeServerProcess):
    """A backend whose liveness, exit status and restart count are scripted.

    The defaults model a *stalled* start: the process is alive (``running=True``)
    and has no exit status to report, because it is still loading. Crash cases
    script the death evidence the readiness wait must recognise.
    """

    def __init__(
        self,
        *,
        running: bool | None = True,
        exit_code: int | None = None,
        signal_name: str | None = None,
        is_failed: bool = False,
        restart_counts: tuple[int, ...] = (0,),
        health_ok: bool = False,
    ) -> None:
        super().__init__(
            health_ok=health_ok,
            restart_count=restart_counts[0],
            is_failed=is_failed,
            running=running,
        )
        self._scripted_exit_code = exit_code
        self._scripted_signal = signal_name
        self._restart_counts = restart_counts
        self._restart_reads = 0

    async def restart_count(self) -> int:
        index = min(self._restart_reads, len(self._restart_counts) - 1)
        self._restart_reads += 1
        return self._restart_counts[index]

    async def service_exit_code(self) -> int | None:
        return self._scripted_exit_code

    async def service_signal(self) -> str | None:
        return self._scripted_signal


# --------------------------------------------------------------- manager layer
@pytest.mark.parametrize(
    ("process", "is_wake_timeout"),
    [
        pytest.param(
            _ScriptedProcess(running=True, exit_code=None),
            True,
            id="alive-still-loading",
        ),
        pytest.param(
            _ScriptedProcess(running=None, exit_code=None),
            True,
            id="unknown-liveness-no-crash-evidence",
        ),
        pytest.param(
            _ScriptedProcess(running=False, exit_code=None),
            False,
            id="process-died-on-its-own",
        ),
        pytest.param(
            _ScriptedProcess(running=False, exit_code=0),
            False,
            id="process-exited-zero",
        ),
        pytest.param(
            _ScriptedProcess(running=None, exit_code=1),
            False,
            id="exited-nonzero",
        ),
        pytest.param(
            _ScriptedProcess(running=None, exit_code=None, signal_name="SIGKILL"),
            False,
            id="unknown-liveness-signal-death",
        ),
        pytest.param(
            _ScriptedProcess(running=None, exit_code=0, signal_name="SIGKILL"),
            False,
            id="unknown-liveness-signal-death-with-zero-exit-status",
        ),
        pytest.param(
            _ScriptedProcess(running=None, exit_code=None, is_failed=True),
            False,
            id="service-failed",
        ),
        pytest.param(
            _ScriptedProcess(running=True, exit_code=None, restart_counts=(0, 4)),
            False,
            id="crash-looping",
        ),
    ],
)
async def test_switch_model_separates_wake_timeout_from_load_failure(
    tmp_path: Path,
    isolated_paths: None,
    process: _ScriptedProcess,
    is_wake_timeout: bool,
) -> None:
    """Stalled-but-alive → ModelWakeTimeout; any crash evidence → ModelLoadError."""
    mgr = _make_manager(tmp_path, process=process, health_polls=3, health_interval=0.0)

    caught: ModelLoadError | None = None
    try:
        await mgr.switch_model("minimal")
    except ModelLoadError as exc:
        caught = exc

    assert caught is not None
    if is_wake_timeout:
        assert isinstance(caught, ModelWakeTimeout)
        assert caught.crash_record is None, "a wake timeout is not a crash"
        assert mgr.crash_history == [], "a timeout must not record a phantom crash"
        assert mgr.last_crash is None
        assert "wake budget expired" in str(caught)
        assert "failed to load" not in str(caught)
    else:
        assert not isinstance(caught, ModelWakeTimeout), (
            "a crashed/dead backend must keep the model_load_failed contract"
        )
        assert caught.crash_record is not None
        assert caught.crash_record.model == "minimal"
        assert mgr.crash_history, "a crash is still crash-recorded"
    # Both paths clear the active-model bookkeeping and stop the backend.
    assert mgr.current_model is None
    assert process.events == ["stop", "start", "stop"]


async def test_wait_for_health_result_keeps_truthiness_and_reason(
    tmp_path: Path, isolated_paths: None
) -> None:
    """The richer result is truthy only when healthy, matching the old bool API."""
    healthy_mgr = _make_manager(
        tmp_path, process=FakeServerProcess(health_ok=True), health_polls=3, health_interval=0.0
    )
    healthy = await healthy_mgr._wait_for_health("minimal")
    assert bool(healthy) is True
    assert healthy.healthy and not healthy.crashed and not healthy.timed_out

    stalled_mgr = _make_manager(
        tmp_path,
        process=_ScriptedProcess(running=True, exit_code=None),
        health_polls=2,
        health_interval=0.0,
    )
    stalled = await stalled_mgr._wait_for_health("minimal")
    assert not stalled
    assert stalled.timed_out and not stalled.crashed and not stalled.healthy


async def test_systemd_probes_can_report_signal_while_liveness_and_exit_code_are_unknown(
    tmp_path: Path, isolated_paths: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Confirm the review's hypothetical: the systemd probes are independent calls.

    A probe split — ``is-active`` answering an unmodelled state (``failed`` →
    ``is_running() is None``), the ``is-failed`` and ``ExecMainStatus`` probes
    unavailable (``False`` / ``None``), while ``show -p ExecMainCode -p
    ExecMainStatus`` succeeds — lets ``SystemdServerProcess`` report SIGKILL
    with unknown liveness and no exit code. The readiness-wait crash check must
    treat that as a failed load, not a wake timeout.
    """
    from caretaker.manager_llamacpp import SystemdServerProcess

    class _Result:
        def __init__(self, stdout: bytes, stderr: bytes = b"") -> None:
            self._stdout = stdout
            self._stderr = stderr

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._stdout, self._stderr

    async def _systemctl(*args: str, **kwargs: object) -> _Result:
        argv = list(args)
        if "is-active" in argv:
            return _Result(b"failed\n")
        if "is-failed" in argv:
            raise OSError("is-failed probe unavailable")
        if "--property=ExecMainStatus" in argv:
            raise OSError("ExecMainStatus probe unavailable")
        if "-p" in argv and "ExecMainCode" in argv:
            return _Result(b"ExecMainCode=2\nExecMainStatus=9\n")
        if "--property=NRestarts" in argv:
            return _Result(b"NRestarts=0\n")
        raise AssertionError(f"unexpected systemctl call: {argv}")

    monkeypatch.setattr("asyncio.create_subprocess_exec", _systemctl)
    proc = SystemdServerProcess(service="llama-server")

    assert await proc.is_running() is None
    assert await proc.is_failed() is False
    assert await proc.service_exit_code() is None
    assert await proc.service_signal() == "SIGKILL"

    mgr = _make_manager(tmp_path, process=proc, health_polls=1, health_interval=0.0)
    assert await mgr._health_wait_shows_crash("minimal", 0, 3) is True


async def test_retry_verified_start_wake_timeout_is_typed(
    tmp_path: Path, isolated_paths: None
) -> None:
    """The bounded post-mismatch retry that stalls raises ModelWakeTimeout."""

    class _HealthyOnceThenStalled(_ScriptedProcess):
        def __init__(self) -> None:
            super().__init__(running=True, exit_code=None)
            self._health_reads = 0

        async def health_ok(self, url: str = "") -> bool:
            self._health_reads += 1
            return self._health_reads == 1

    proc = _HealthyOnceThenStalled()
    mgr = _make_manager(tmp_path, process=proc, health_polls=3, health_interval=0.0)
    # The first /props verification mismatches, forcing the single bounded
    # stop/start retry; that retried start is alive but never becomes healthy.
    mgr._fetch_props = AsyncMock(
        return_value={"model_path": "/home/flip/models/some-other-model.gguf"}
    )

    with pytest.raises(ModelWakeTimeout) as excinfo:
        await mgr.switch_model("minimal")

    assert excinfo.value.crash_record is None
    assert mgr.crash_history == []
    assert mgr.current_model is None
    assert proc.events.count("start") == 2, "initial start + exactly one bounded retry"


# ------------------------------------------------------------ control API layer
class _RaisingManager:
    """Manager double whose ``switch_model`` raises a scripted exception."""

    current_model: str | None = None
    current_vision_enabled = False
    launched_context: int | None = None

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    async def switch_model(self, *args: Any, **kwargs: Any) -> bool:
        raise self._exc


def test_api_ensure_maps_wake_timeout_to_503_model_wake_timeout(
    injection_reset: Any,
) -> None:
    """ModelWakeTimeout → 503 model_wake_timeout with a flat body and null crash details."""
    init(_RaisingManager(ModelWakeTimeout("Model 'minimal' did not become healthy")))
    with _client() as client:
        resp = client.post("/ensure", json={"model": "minimal"}, headers=AUTH_HEADER)

    assert resp.status_code == 503, resp.text
    assert resp.json() == {
        "error": "model_wake_timeout",
        "message": "Model 'minimal' did not become healthy",
        "crash_details": None,
    }


def test_api_ensure_maps_load_error_to_model_load_failed_with_crash_details(
    injection_reset: Any,
) -> None:
    """A plain ModelLoadError keeps its model_load_failed body + crash_details."""
    crash = CrashRecord(
        timestamp="2026-12-14T02:00:00+00:00",
        model="minimal",
        error_message="cudaMalloc failed",
        exit_code=1,
    )
    exc = ModelLoadError("Model 'minimal' failed to load: cudaMalloc failed", crash_record=crash)
    init(_RaisingManager(exc))
    with _client() as client:
        resp = client.post("/ensure", json={"model": "minimal"}, headers=AUTH_HEADER)

    assert resp.status_code == 503, resp.text
    body = resp.json()
    assert body == {
        "error": "model_load_failed",
        "message": str(exc),
        "crash_details": crash.to_dict(),
    }
    assert body["crash_details"]["model"] == "minimal"


@pytest.mark.parametrize(
    ("exc", "status_code", "expected_error"),
    [
        pytest.param(
            VramLimitExceededError("model exceeds the VRAM budget"),
            503,
            "vram_limit_exceeded",
            id="vram-limit",
        ),
        pytest.param(
            ModelMismatchError("minimal", "/a/minimal.gguf", "/b/other.gguf"),
            503,
            "model_mismatch",
            id="model-mismatch",
        ),
        pytest.param(
            StrataEngineConflictError(
                "strata holds the GPU",
                model="minimal",
                engine="strata",
                action="release strata",
            ),
            409,
            "strata_engine_running",
            id="engine-conflict",
        ),
        pytest.param(
            LifecycleBusyError("busy", holder="switch_model minimal", wait_budget=2.0),
            409,
            "lifecycle_busy",
            id="lifecycle-busy",
        ),
    ],
)
def test_api_ensure_keeps_other_typed_codes_unchanged(
    injection_reset: Any,
    exc: BaseException,
    status_code: int,
    expected_error: str,
) -> None:
    """`/ensure`'s new wake-timeout branch must not shadow any existing mapping."""
    init(_RaisingManager(exc))
    with _client() as client:
        resp = client.post("/ensure", json={"model": "minimal"}, headers=AUTH_HEADER)

    assert resp.status_code == status_code, resp.text
    body = resp.json()
    assert body["error"] == expected_error
    assert body["message"] == str(exc)
    if expected_error == "vram_limit_exceeded":
        assert body["crash_details"] is None


def test_api_ensure_stalled_start_returns_model_wake_timeout(
    tmp_path: Path, isolated_paths: None, injection_reset: Any
) -> None:
    """End to end: a real manager's stalled llama start answers model_wake_timeout."""
    proc = _ScriptedProcess(running=True, exit_code=None)
    mgr = _make_manager(tmp_path, process=proc, health_polls=3, health_interval=0.0)
    init(mgr)
    with _client() as client:
        resp = client.post("/ensure", json={"model": "minimal"}, headers=AUTH_HEADER)

    assert resp.status_code == 503, resp.text
    body = resp.json()
    assert set(body) == {"error", "message", "crash_details"}
    assert body["error"] == "model_wake_timeout"
    assert body["crash_details"] is None
    assert "wake budget expired" in body["message"]
    assert "failed to load" not in body["message"]
    assert mgr.current_model is None
    assert mgr.crash_history == []


def test_api_ensure_crashed_start_keeps_model_load_failed(
    tmp_path: Path, isolated_paths: None, injection_reset: Any
) -> None:
    """End to end: a backend that dies on its own still answers model_load_failed."""
    proc = _ScriptedProcess(running=False, exit_code=None)
    mgr = _make_manager(tmp_path, process=proc, health_polls=3, health_interval=0.0)
    init(mgr)
    with _client() as client:
        resp = client.post("/ensure", json={"model": "minimal"}, headers=AUTH_HEADER)

    assert resp.status_code == 503, resp.text
    body = resp.json()
    assert body["error"] == "model_load_failed"
    assert body["crash_details"] is not None
    assert body["crash_details"]["model"] == "minimal"
    assert mgr.current_model is None
    assert mgr.crash_history


def test_api_ensure_signal_killed_start_keeps_model_load_failed(
    tmp_path: Path, isolated_paths: None, injection_reset: Any
) -> None:
    """A signal-killed start with unknown liveness stays model_load_failed."""
    proc = _ScriptedProcess(running=None, exit_code=None, signal_name="SIGKILL")
    mgr = _make_manager(tmp_path, process=proc, health_polls=3, health_interval=0.0)
    init(mgr)
    with _client() as client:
        resp = client.post("/ensure", json={"model": "minimal"}, headers=AUTH_HEADER)

    assert resp.status_code == 503, resp.text
    body = resp.json()
    assert body["error"] == "model_load_failed"
    assert body["error"] != "model_wake_timeout"
    assert body["crash_details"] is not None
    assert body["crash_details"]["signal"] == "SIGKILL"
    assert mgr.current_model is None
    assert mgr.crash_history
