"""ComfyUI async /free drain before llama-server start (caretaker#103).

ComfyUI's ``POST /free`` only sets prompt-queue flags; its prompt worker
applies them after the currently running prompt finishes, so HTTP 200 frees
nothing while a prompt executes. On 2026-12-27 caretaker started llama-server
1 s after /free while ComfyUI was mid-prompt, causing eight CUDA OOM crashes.

These pins cover the bounded queue-drain wait, the VRAM-release stability
probe, budget-expiry refusal without a crash record (before llama-server
starts), the unreachable fast path and the
``CARETAKER_LLAMA_GPU_WAIT_SECONDS`` knob.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import yaml
from caretaker import manager_llamacpp as manager_mod
from caretaker import server
from caretaker.manager_llamacpp import Caretaker, ModelLoadError
from fastapi.testclient import TestClient

from test_phase_a import FakeServerProcess, _stub_props_ok

AUTH = {"Authorization": "Bearer test-secret"}
COMFY_URL = "http://comfy.test:8189"


def _busy_queue(running: int = 1, pending: int = 0) -> dict:
    return {
        "queue_running": [{"prompt_id": f"running-{i}"} for i in range(running)],
        "queue_pending": [{"prompt_id": f"pending-{i}"} for i in range(pending)],
    }


def _idle_queue() -> dict:
    return {"queue_running": [], "queue_pending": []}


class _ComfyFake:
    """MockTransport handler for ComfyUI ``GET /queue`` and ``POST /free``."""

    def __init__(
        self,
        queue_responses: list,
        *,
        free_status: int = 200,
    ) -> None:
        self.queue_responses = list(queue_responses)
        self.free_status = free_status
        self.requests: list[tuple[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append((request.method, request.url.path))
        if request.url.path == "/queue":
            response = self._next_queue_response()
            if isinstance(response, Exception):
                raise response
            if isinstance(response, httpx.Response):
                return httpx.Response(
                    response.status_code,
                    content=response.content,
                    headers=response.headers,
                )
            return httpx.Response(200, json=response)
        if request.url.path == "/free":
            return httpx.Response(self.free_status, json={})
        raise AssertionError(f"unexpected ComfyUI request: {request.method} {request.url}")

    def _next_queue_response(self):
        if not self.queue_responses:
            return _idle_queue()
        if len(self.queue_responses) > 1:
            return self.queue_responses.pop(0)
        return self.queue_responses[0]


def _install_comfy_http(monkeypatch: pytest.MonkeyPatch, fake: _ComfyFake) -> None:
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        manager_mod.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(fake), **kwargs),
    )


def _install_vram_snapshots(
    monkeypatch: pytest.MonkeyPatch, readings: list[tuple[int, ...] | None]
) -> list[int]:
    """Replay nvidia-smi free-memory readings; the final reading repeats."""
    calls: list[int] = []
    pending = list(readings)

    async def fake_snapshot() -> tuple[int, ...] | None:
        calls.append(1)
        if not pending:
            return readings[-1] if readings else None
        if len(pending) > 1:
            return pending.pop(0)
        return pending[0]

    monkeypatch.setattr(manager_mod, "_gpu_free_memory_snapshot", fake_snapshot)
    return calls


@pytest.fixture(autouse=True)
def _isolated_fast_drain(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate deployment files/env and keep poll/settle bounds fast and deterministic."""
    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_ARGS_FILE", tmp_path / "current_model.args")
    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_ENV_FILE", tmp_path / "current_model.env")
    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_SIG_FILE", tmp_path / "current_model.sig")
    monkeypatch.setenv("CARETAKER_COMFYUI_URL", COMFY_URL)
    monkeypatch.setenv("CARETAKER_LLAMA_SLOTS_DIR", "/usr/local/share/caretaker/fixture_slots")
    monkeypatch.setenv("CARETAKER_SERVER_URL", "http://127.0.0.1:11440")
    monkeypatch.delenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", raising=False)
    monkeypatch.setattr(manager_mod, "COMFY_QUEUE_POLL_INTERVAL_S", 0.01)
    monkeypatch.setattr(manager_mod, "COMFY_FREE_SETTLE_S", 0.0)
    monkeypatch.setattr(manager_mod, "GPU_VRAM_STABLE_POLL_INTERVAL_S", 0.01)
    monkeypatch.setattr(manager_mod, "GPU_VRAM_STABLE_MAX_WAIT_S", 0.5)


def _make_manager(
    tmp_path: Path,
    *,
    process: FakeServerProcess | None = None,
    vram_limit_mb: int | None = None,
) -> Caretaker:
    cfg = tmp_path / "models.local.settings.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "minimal": {
                        "path": "/home/flip/models/minimal.gguf",
                        "size_mb": 1024,
                    }
                },
                "aliases": {},
            }
        ),
        encoding="utf-8",
    )
    mgr = Caretaker(
        config_path=str(cfg),
        server_process=process or FakeServerProcess(),
        health_polls=3,
        health_interval=0.0,
        vram_limit_mb=vram_limit_mb,
    )
    _stub_props_ok(mgr)
    mgr._save_context = AsyncMock(return_value=None)
    mgr._load_context = AsyncMock(return_value=None)
    # The real _free_gpu_memory stays in place; the blocking consumer report is stubbed.
    mgr._log_gpu_processes = lambda: None
    return mgr


# ------------------------------------------------------------ queue drain flow
async def test_busy_comfy_queue_drains_then_starts_llama_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Busy queue → POST /free → poll until empty → POST /free → VRAM stable → start."""
    monkeypatch.setenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", "5")
    comfy = _ComfyFake([_busy_queue(1, 0), _busy_queue(1, 0), _idle_queue()])
    _install_comfy_http(monkeypatch, comfy)
    snapshots = _install_vram_snapshots(monkeypatch, [(2000,), (6000,), (6000,)])
    process = FakeServerProcess()
    mgr = _make_manager(tmp_path, process=process)

    await mgr.switch_model("minimal")

    assert mgr.current_model == "minimal"
    assert process.events == ["stop", "start"]
    assert comfy.requests == [
        ("GET", "/queue"),   # initial probe: busy
        ("POST", "/free"),   # flag for the running prompt's worker
        ("GET", "/queue"),   # poll 1: still busy
        ("GET", "/queue"),   # poll 2: drained
        ("POST", "/free"),   # idle worker applies flags at once
    ]
    assert snapshots == [1, 1, 1]  # three readings: 2000 → 6000 → 6000 (stable)
    assert mgr.last_crash is None


async def test_busy_pending_only_queue_also_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Either queue list non-empty counts as busy."""
    monkeypatch.setenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", "5")
    comfy = _ComfyFake([_busy_queue(0, 2), _idle_queue()])
    _install_comfy_http(monkeypatch, comfy)
    snapshots = _install_vram_snapshots(monkeypatch, [(4000,), (4000,)])
    mgr = _make_manager(tmp_path)

    await mgr._free_gpu_memory()

    assert comfy.requests == [
        ("GET", "/queue"),
        ("POST", "/free"),
        ("GET", "/queue"),
        ("POST", "/free"),
    ]
    assert snapshots == [1, 1]


async def test_drain_after_n_polls_returns_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Polling stops as soon as both lists are empty (no extra polls)."""
    comfy = _ComfyFake(
        [_busy_queue(2, 1), _busy_queue(2, 1), _idle_queue()]
    )
    _install_comfy_http(monkeypatch, comfy)
    mgr = _make_manager(tmp_path)

    result = await mgr._wait_for_comfyui_drain(
        COMFY_URL, budget=1.0, initial=(2, 1)
    )

    assert result == (0, 0)
    assert comfy.requests == [("GET", "/queue")] * 3


async def test_budget_expiry_refuses_before_start_without_crash_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Budget expiry → ModelLoadError, no llama-server start, no crash record, retry works."""
    monkeypatch.setenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", "0.05")
    comfy = _ComfyFake([_busy_queue(2, 1)])
    _install_comfy_http(monkeypatch, comfy)
    snapshots = _install_vram_snapshots(monkeypatch, [(4000,), (4000,)])
    process = FakeServerProcess()
    mgr = _make_manager(tmp_path, process=process, vram_limit_mb=4000)
    real_start = mgr._start_backend
    start_calls: list[int] = []

    async def spy_start(*args, **kwargs):
        start_calls.append(1)
        return await real_start(*args, **kwargs)

    mgr._start_backend = spy_start

    with pytest.raises(ModelLoadError) as excinfo:
        await mgr.switch_model("minimal")

    error = excinfo.value
    assert "ComfyUI" in str(error) and "busy" in str(error)
    assert error.crash_record is None
    assert start_calls == []
    assert process.events == ["stop"]  # old backend stopped, new one never started
    assert mgr.last_crash is None
    assert mgr.crash_history == []
    assert mgr.current_model is None
    assert mgr._loaded_at is None
    assert mgr._switch_in_progress is False
    assert mgr.vram is not None and mgr.vram.active_sizes == {}
    assert snapshots == []  # never reached the VRAM stability probe

    # A later ensure retries normally and succeeds once ComfyUI is idle.
    comfy.queue_responses = [_idle_queue()]
    await mgr.switch_model("minimal")
    assert mgr.current_model == "minimal"
    assert start_calls == [1]
    assert process.events.count("start") == 1
    assert mgr.last_crash is None
    assert snapshots == [1, 1]


def test_api_ensure_503_model_load_failed_then_retry_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_api_lifespan
) -> None:
    """The refusal carries the gateway's 503 model_load_failed contract, no crash record."""
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    monkeypatch.setenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", "0.05")
    comfy = _ComfyFake([_busy_queue(1, 0)])
    _install_comfy_http(monkeypatch, comfy)
    snapshots = _install_vram_snapshots(monkeypatch, [(4000,), (4000,)])
    process = FakeServerProcess()
    mgr = _make_manager(tmp_path, process=process)
    server.init(mgr)
    try:
        with TestClient(server.app) as client:
            response = client.post("/ensure", json={"model": "minimal"}, headers=AUTH)
            assert response.status_code == 503, response.text
            body = response.json()
            assert body["error"] == "model_load_failed"
            assert "ComfyUI" in body["message"] and "busy" in body["message"]
            assert body["crash_details"] is None
            assert mgr.last_crash is None
            assert mgr.crash_history == []
            assert "start" not in process.events
            assert snapshots == []

            comfy.queue_responses = [_idle_queue()]
            retry = client.post("/ensure", json={"model": "minimal"}, headers=AUTH)
            assert retry.status_code == 200, retry.text
            assert retry.json()["ok"] is True
            assert retry.json()["loaded_model"] == "minimal"
            assert process.events.count("start") == 1
            assert mgr.last_crash is None
    finally:
        server.init(None)


@pytest.mark.parametrize(
    "unreachable_error",
    [
        httpx.ConnectError("Synthetic ComfyUI offline"),
        httpx.ConnectTimeout("Synthetic ComfyUI connect timeout"),
    ],
    ids=["connect-error", "connect-timeout"],
)
async def test_unreachable_comfy_takes_fast_path_without_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    unreachable_error: Exception,
) -> None:
    """Unreachable ComfyUI: log 'not running', no /free, no wait, normal start."""
    comfy = _ComfyFake([unreachable_error])
    _install_comfy_http(monkeypatch, comfy)
    snapshots = _install_vram_snapshots(monkeypatch, [(4000,), (4000,)])
    process = FakeServerProcess()
    mgr = _make_manager(tmp_path, process=process)
    caplog.set_level(logging.INFO, logger="caretaker.manager")

    started = time.monotonic()
    await mgr.switch_model("minimal")
    elapsed = time.monotonic() - started

    assert mgr.current_model == "minimal"
    assert process.events == ["stop", "start"]
    assert comfy.requests == [("GET", "/queue")]
    assert snapshots == []
    assert "ComfyUI not running" in caplog.text
    assert elapsed < 1.0


@pytest.mark.parametrize(
    "initial_failure",
    [
        httpx.Response(500, json={"error": "internal"}),
        httpx.Response(200, content=b"not json"),
        httpx.ReadTimeout("Synthetic queue read timeout"),
    ],
    ids=["http-500", "malformed-json", "read-timeout"],
)
async def test_initial_unreadable_queue_falls_back_to_legacy_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    initial_failure: httpx.Response | Exception,
) -> None:
    """An unreadable initial /queue is not proof ComfyUI is gone: post /free + settle."""
    monkeypatch.setenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", "5")
    monkeypatch.setattr(manager_mod, "COMFY_FREE_SETTLE_S", 0.25)
    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(manager_mod.asyncio, "sleep", fake_sleep)
    comfy = _ComfyFake([initial_failure])
    _install_comfy_http(monkeypatch, comfy)
    snapshots = _install_vram_snapshots(monkeypatch, [(4000,), (4000,)])
    mgr = _make_manager(tmp_path)

    await mgr._free_gpu_memory()

    assert comfy.requests == [("GET", "/queue"), ("POST", "/free")]
    assert snapshots == []
    assert sleeps == [0.25]


@pytest.mark.parametrize(
    "mid_drain_failure",
    [
        httpx.Response(500, json={"error": "internal"}),
        httpx.ReadTimeout("Synthetic queue read timeout"),
    ],
    ids=["http-500", "read-timeout"],
)
async def test_unreadable_mid_drain_refuses_instead_of_starting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mid_drain_failure: httpx.Response | Exception,
) -> None:
    """An unreadable probe mid-drain never counts as drained: refuse at the deadline."""
    monkeypatch.setenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", "0.05")
    comfy = _ComfyFake([_busy_queue(1, 0), mid_drain_failure])
    _install_comfy_http(monkeypatch, comfy)
    snapshots = _install_vram_snapshots(monkeypatch, [(4000,), (4000,)])
    process = FakeServerProcess()
    mgr = _make_manager(tmp_path, process=process, vram_limit_mb=4000)

    with pytest.raises(ModelLoadError) as excinfo:
        await mgr.switch_model("minimal")

    error = excinfo.value
    assert "ComfyUI" in str(error) and "busy" in str(error)
    assert error.crash_record is None
    assert "start" not in process.events
    assert process.events == ["stop"]
    assert mgr.current_model is None
    assert mgr.last_crash is None
    assert mgr.crash_history == []
    assert mgr.vram is not None and mgr.vram.active_sizes == {}
    assert snapshots == []
    # The initial busy probe, the first /free, then repeated unreadable probes.
    assert comfy.requests[:2] == [("GET", "/queue"), ("POST", "/free")]
    assert len(comfy.requests) >= 3


async def test_comfy_stopping_mid_drain_proceeds_without_stability_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ComfyUI that vanishes mid-drain has released its VRAM: proceed."""
    monkeypatch.setenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", "5")
    comfy = _ComfyFake([_busy_queue(1, 0), httpx.ConnectError("ComfyUI stopped")])
    _install_comfy_http(monkeypatch, comfy)
    snapshots = _install_vram_snapshots(monkeypatch, [(4000,), (4000,)])
    mgr = _make_manager(tmp_path)

    await mgr._free_gpu_memory()

    assert comfy.requests == [
        ("GET", "/queue"),
        ("POST", "/free"),
        ("GET", "/queue"),
    ]
    assert snapshots == []


async def test_idle_free_http_error_skips_stability_wait_but_proceeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    comfy = _ComfyFake([_idle_queue()], free_status=500)
    _install_comfy_http(monkeypatch, comfy)
    snapshots = _install_vram_snapshots(monkeypatch, [(4000,), (4000,)])
    mgr = _make_manager(tmp_path)

    await mgr._free_gpu_memory()

    assert comfy.requests == [("GET", "/queue"), ("POST", "/free")]
    assert snapshots == []


# ------------------------------------------------------------------ env knob
def test_gpu_wait_seconds_env_knob(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", raising=False)
    assert manager_mod._llama_gpu_wait_seconds() == manager_mod.DEFAULT_LLAMA_GPU_WAIT_SECONDS
    assert manager_mod.DEFAULT_LLAMA_GPU_WAIT_SECONDS == 60

    monkeypatch.setenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", "")
    assert manager_mod._llama_gpu_wait_seconds() == 60
    monkeypatch.setenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", "7")
    assert manager_mod._llama_gpu_wait_seconds() == 7
    monkeypatch.setenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", " 2.5 ")
    assert manager_mod._llama_gpu_wait_seconds() == 2.5
    monkeypatch.setenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", "0")
    assert manager_mod._llama_gpu_wait_seconds() == 0

    with caplog.at_level(logging.WARNING, logger="caretaker.manager"):
        for bad in ("soon", "-1", "inf", "nan", "-inf"):
            monkeypatch.setenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", bad)
            assert manager_mod._llama_gpu_wait_seconds() == 60
    assert caplog.text.count("CARETAKER_LLAMA_GPU_WAIT_SECONDS") == 5


def test_gpu_wait_seconds_rejects_out_of_range_values(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Huge finite values (1e9/1e300) would hang /ensure: fall back to the default."""
    with caplog.at_level(logging.WARNING, logger="caretaker.manager"):
        for huge in ("3601", "1e9", "1e300"):
            monkeypatch.setenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", huge)
            assert manager_mod._llama_gpu_wait_seconds() == 60
    assert caplog.text.count("CARETAKER_LLAMA_GPU_WAIT_SECONDS") == 3
    monkeypatch.setenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", "3600")
    assert manager_mod._llama_gpu_wait_seconds() == 3600


async def test_zero_knob_disables_drain_wait_and_keeps_legacy_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``0`` restores today's POST /free + 1 s sleep (no /queue, no nvidia-smi wait)."""
    monkeypatch.setenv("CARETAKER_LLAMA_GPU_WAIT_SECONDS", "0")
    monkeypatch.setattr(manager_mod, "COMFY_FREE_SETTLE_S", 1.0)
    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(manager_mod.asyncio, "sleep", fake_sleep)
    comfy = _ComfyFake([_busy_queue(1, 0)])
    _install_comfy_http(monkeypatch, comfy)
    snapshots = _install_vram_snapshots(monkeypatch, [(4000,), (4000,)])
    mgr = _make_manager(tmp_path)

    await mgr._free_gpu_memory()

    assert comfy.requests == [("POST", "/free")]
    assert snapshots == []
    assert sleeps == [1.0]


# -------------------------------------------------------- VRAM stability probe
async def test_vram_stability_waits_for_two_equal_readings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    snapshots = _install_vram_snapshots(monkeypatch, [(1000,), (3000,), (3000,)])
    mgr = _make_manager(tmp_path)
    caplog.set_level(logging.INFO, logger="caretaker.manager")

    await mgr._wait_for_gpu_memory_stable()

    assert snapshots == [1, 1, 1]
    assert "GPU memory release visible" in caplog.text


async def test_vram_stability_wait_is_capped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[int] = []
    counter = iter(range(1000, 100000, 100))

    async def fake_snapshot() -> tuple[int, ...]:
        calls.append(1)
        return (next(counter),)

    monkeypatch.setattr(manager_mod, "_gpu_free_memory_snapshot", fake_snapshot)
    monkeypatch.setattr(manager_mod, "GPU_VRAM_STABLE_MAX_WAIT_S", 0.05)
    monkeypatch.setattr(manager_mod, "GPU_VRAM_STABLE_POLL_INTERVAL_S", 0.01)
    mgr = _make_manager(tmp_path)
    caplog.set_level(logging.WARNING, logger="caretaker.manager")

    started = time.monotonic()
    await mgr._wait_for_gpu_memory_stable()
    elapsed = time.monotonic() - started

    assert 0.04 <= elapsed < 1.0
    assert len(calls) >= 2
    assert "did not stabilise" in caplog.text


async def test_vram_stability_rejects_early_plateau_before_settle_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Equal readings within the settle window are not a release; a later jump waits."""
    monkeypatch.setattr(manager_mod, "COMFY_FREE_SETTLE_S", 0.05)
    monkeypatch.setattr(manager_mod, "GPU_VRAM_STABLE_POLL_INTERVAL_S", 0.01)
    snapshots = _install_vram_snapshots(monkeypatch, [(1000,), (1000,), (8000,)])
    mgr = _make_manager(tmp_path)
    caplog.set_level(logging.INFO, logger="caretaker.manager")

    started = time.monotonic()
    await mgr._wait_for_gpu_memory_stable()
    elapsed = time.monotonic() - started

    # The 1000 → 1000 plateau must not be accepted; the jump to 8000 is waited for.
    assert len(snapshots) >= 3
    assert elapsed >= 0.045
    assert "GPU memory release visible (free MiB: [8000])" in caplog.text


async def test_vram_stability_falls_back_to_settle_when_probe_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(manager_mod, "COMFY_FREE_SETTLE_S", 0.75)
    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(manager_mod.asyncio, "sleep", fake_sleep)
    _install_vram_snapshots(monkeypatch, [None])
    mgr = _make_manager(tmp_path)

    await mgr._wait_for_gpu_memory_stable()

    assert sleeps == [0.75]


# ------------------------------------------------- nvidia-smi probe and parser
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("8000\n", (8000,)),
        ("8000\n12000\n\n", (8000, 12000)),
        (" 8000 \n", (8000,)),
        ("", None),
        ("\n\n", None),
        ("not-a-number\n", None),
        ("8000\n-1\n", None),
    ],
)
def test_parse_free_memory_mb(text: str, expected: tuple[int, ...] | None) -> None:
    assert manager_mod._parse_free_memory_mb(text) == expected


class _FakeProbeProc:
    def __init__(self, stdout: bytes, returncode: int = 0, *, hang: bool = False) -> None:
        self._stdout = stdout
        self.returncode = returncode
        self._hang = hang
        self.killed = False

    async def communicate(self) -> tuple[bytes, bytes]:
        if self._hang:
            await asyncio.sleep(10)
        return self._stdout, b""

    def kill(self) -> None:
        self.killed = True

    async def wait(self) -> int:
        return 0


async def test_gpu_free_memory_snapshot_reads_nvidia_smi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, ...]] = []

    async def fake_exec(*argv, **kwargs):
        seen.append(argv)
        return _FakeProbeProc(b"3000\n7000\n")

    monkeypatch.setattr(manager_mod.asyncio, "create_subprocess_exec", fake_exec)

    assert await manager_mod._gpu_free_memory_snapshot() == (3000, 7000)
    assert seen == [
        ("nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits")
    ]


async def test_gpu_free_memory_snapshot_returns_none_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def failing_exec(*argv, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(manager_mod.asyncio, "create_subprocess_exec", failing_exec)
    assert await manager_mod._gpu_free_memory_snapshot() is None

    async def nonzero_exec(*argv, **kwargs):
        return _FakeProbeProc(b"8000\n", returncode=1)

    monkeypatch.setattr(manager_mod.asyncio, "create_subprocess_exec", nonzero_exec)
    assert await manager_mod._gpu_free_memory_snapshot() is None


async def test_gpu_free_memory_snapshot_times_out_and_reaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc = _FakeProbeProc(b"", hang=True)

    async def hanging_exec(*argv, **kwargs):
        return proc

    monkeypatch.setattr(manager_mod.asyncio, "create_subprocess_exec", hanging_exec)
    monkeypatch.setattr(manager_mod, "GPU_VRAM_PROBE_TIMEOUT_S", 0.01)

    assert await manager_mod._gpu_free_memory_snapshot() is None
    assert proc.killed is True
