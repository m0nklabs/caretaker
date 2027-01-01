"""The free-VRAM measurement behind the strata unload (caretaker#39) — hermetic.

``POST /strata/ensure`` unloads llama-server unconditionally before a cold start,
and the free VRAM at that moment cannot be reconstructed afterwards: the unload
frees exactly the memory the number describes. The surface therefore measures it
first and reports it as ``vram_before_unload`` — per card and in total — so an
operator can see afterwards why a start did or did not have room.

This lane pins the *measurement*, never a policy. Four properties carry the
weight, and each has its own test below:

- the number is taken **before** the unload (afterwards it is gone);
- a failed measurement is ``null`` **with a reason** — never a guess;
- the measurement gates **nothing**: no threshold, no refusal, no extra wait;
- a wedged or cancelled probe leaves **no child** behind.

Nothing here spawns ``nvidia-smi``. The autouse ``no_vram_probe`` fixture in
``tests/conftest.py`` answers with a standing reading for every other lane; the
probe's own tests replace ``asyncio.create_subprocess_exec`` with a child double
(``test_strata_adapter.py`` does the same for the launch adapter).
"""

from __future__ import annotations

import asyncio
import logging
import signal
import time

import pytest
from caretaker import server, strata
from caretaker.manager_strata import StrataServerProcess
from fastapi.testclient import TestClient

# The surface's own doubles, so this lane drives the same fake engine/manager the
# lifecycle lane does instead of growing a second, subtly different pair.
from test_strata_surface import AUTH, _FakeEngine, _FakeManager

#: The real probe, captured before the suite's autouse answer is installed.
_REAL_MEASURE_FREE_VRAM = strata._measure_free_vram


# --------------------------------------------------------------- the doubles


class _ProbeChild:
    """Stand-in for the ``asyncio.subprocess.Process`` the probe spawns.

    ``silent`` is the wedged-probe case: ``communicate()`` only returns once the
    probe itself kills the child, which is how a timeout and a cancellation are
    told apart from a child that merely left something to read. ``stubborn`` is the
    unkillable case: ``kill()`` records the signal but the child never exits, the
    shape a process stuck in uninterruptible GPU-driver I/O has.
    """

    pid = 4310

    def __init__(
        self,
        stdout: bytes = b"4165\n3476\n",
        returncode: int = 0,
        *,
        silent: bool = False,
        stubborn: bool = False,
    ) -> None:
        self._stdout = stdout
        self.returncode = returncode
        self.silent = silent
        self.stubborn = stubborn
        self.kills = 0
        self.waits = 0
        self._killed = asyncio.Event()
        #: Set once ``wait()`` is in flight, so a test can land a cancellation
        #: inside the cleanup instead of inside ``communicate()``.
        self.wait_started = asyncio.Event()

    async def communicate(self) -> tuple[bytes, bytes]:
        if self.silent:
            await self._killed.wait()  # only our own kill ends a wedged probe
        return self._stdout, b""

    def kill(self) -> None:
        self.kills += 1
        self.returncode = -signal.SIGKILL
        if not self.stubborn:  # an unkillable child ignores the signal for good
            self._killed.set()

    async def wait(self) -> int | None:
        self.waits += 1
        self.wait_started.set()
        if (self.silent or self.stubborn) and not self._killed.is_set():
            await self._killed.wait()
        return self.returncode


class _Spawner:
    """Route ``asyncio.create_subprocess_exec`` to one child and record the argv."""

    def __init__(self, monkeypatch) -> None:
        self.calls: list[tuple[tuple, dict]] = []
        self._monkeypatch = monkeypatch

    def __call__(self, child: _ProbeChild) -> _ProbeChild:
        async def _exec(*argv, **kwargs):
            self.calls.append((argv, kwargs))
            return child

        self._monkeypatch.setattr(asyncio, "create_subprocess_exec", _exec)
        return child


# --------------------------------------------------------------- fixtures


@pytest.fixture(autouse=True)
def _surface_reset(monkeypatch, tmp_path):
    """A clean surface per test: no engine, no timer, no measurement, fresh lock.

    The lifecycle lock is replaced because an ``asyncio.Lock`` binds to the first
    loop that contends on it and pytest-asyncio hands every test a fresh loop.
    ``XDG_STATE_HOME`` keeps the profile a start generates out of the operator's
    home.
    """
    monkeypatch.setattr(strata, "_last_use_monotonic", None)
    monkeypatch.setattr(strata, "_watcher_task", None)
    monkeypatch.setattr(strata, "_process", None)
    monkeypatch.setattr(strata, "_process_profile", None, raising=False)
    monkeypatch.setattr(strata, "_resolved_target", None, raising=False)
    monkeypatch.setattr(strata, "_owns_engine", False, raising=False)
    monkeypatch.setattr(strata, "_launch_build", None, raising=False)
    monkeypatch.setattr(strata, "_last_vram_measurement", None)
    monkeypatch.setattr(strata, "_lifecycle_lock", asyncio.Lock())
    monkeypatch.setattr(strata, "READY_POLL_SECONDS", 0.001)
    monkeypatch.delenv("CARETAKER_STRATA_IDLE_SECONDS", raising=False)
    monkeypatch.delenv("CARETAKER_STRATA_WAKE_TIMEOUT", raising=False)
    monkeypatch.delenv("CARETAKER_STRATA_PROFILE", raising=False)
    monkeypatch.delenv("CARETAKER_STRATA_VRAM_PROBE_TIMEOUT", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))


@pytest.fixture(autouse=True)
def _real_probe(monkeypatch):
    """This lane pins the probe itself, so undo the suite's standing answer."""
    monkeypatch.setattr(strata, "_measure_free_vram", _REAL_MEASURE_FREE_VRAM)


@pytest.fixture
def spawner(monkeypatch) -> _Spawner:
    return _Spawner(monkeypatch)


@pytest.fixture
def engine(monkeypatch) -> _FakeEngine:
    fake = _FakeEngine()
    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake)
    return fake


@pytest.fixture
def api(monkeypatch):
    """Route lane: a configured key and a manager injected through ``server.init``."""
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    fake = _FakeManager()
    server.init(fake)
    yield fake
    server.init(None)


def _client() -> TestClient:
    # No context manager: these routes need no lifespan (the watcher's arming is
    # covered by its own lane).
    return TestClient(server.app)


def _reading(**overrides) -> dict:
    """A measurement record, overridable per field."""
    record = {
        "at": "2026-12-17T18:00:00Z",
        "cards": [{"index": 0, "free_mb": 4165}, {"index": 1, "free_mb": 3476}],
        "total_free_mb": 7641,
        "reason": None,
    }
    record.update(overrides)
    return record


# ------------------------------------------------------------- the probe lane


async def test_the_probe_reports_every_card_and_the_total(spawner):
    """One line of ``nvidia-smi`` output per card, indexed in output order."""
    child = spawner(_ProbeChild(stdout=b"4165\n3476\n"))

    measurement = await strata._measure_free_vram()

    assert measurement["cards"] == [
        {"index": 0, "free_mb": 4165},
        {"index": 1, "free_mb": 3476},
    ]
    assert measurement["total_free_mb"] == 7641
    assert measurement["reason"] is None
    assert measurement["at"].endswith("Z")
    assert child.kills == 0


async def test_the_probe_asks_nvidia_smi_for_free_memory_only(spawner):
    """The command the issue names, with no extra flags and no shell."""
    spawner(_ProbeChild())

    await strata._measure_free_vram()

    argv, kwargs = spawner.calls[0]
    assert argv == (
        "nvidia-smi",
        "--query-gpu=memory.free",
        "--format=csv,noheader,nounits",
    )
    assert kwargs == {
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.DEVNULL,
    }


@pytest.mark.parametrize(
    ("stdout", "cards", "total"),
    [
        (b"4165\n", [{"index": 0, "free_mb": 4165}], 4165),
        (
            b"  4165  \n\n3476\n",
            [{"index": 0, "free_mb": 4165}, {"index": 1, "free_mb": 3476}],
            7641,
        ),
        (b"0\n0\n", [{"index": 0, "free_mb": 0}, {"index": 1, "free_mb": 0}], 0),
    ],
)
async def test_the_parser_reads_the_lines_it_is_given(stdout, cards, total, spawner):
    """Whitespace and blank lines are noise; ``0`` is a real reading, not a gap."""
    spawner(_ProbeChild(stdout=stdout))

    measurement = await strata._measure_free_vram()

    assert measurement["cards"] == cards
    assert measurement["total_free_mb"] == total


async def test_a_non_zero_exit_is_a_reason_not_a_number(spawner):
    """``nvidia-smi`` failing is reported; nothing is invented for the missing cards."""
    spawner(_ProbeChild(stdout=b"", returncode=9))

    measurement = await strata._measure_free_vram()

    assert measurement["cards"] is None
    assert measurement["total_free_mb"] is None
    assert "status 9" in measurement["reason"]


@pytest.mark.parametrize(
    ("stdout", "fragment"),
    [
        (b"[N/A]\n", "non-numeric"),
        (b"4165\nnot-a-number\n3476\n", "non-numeric"),
        (b"-1\n", "negative"),
        (b"", "no GPU"),
        (b"\n\n", "no GPU"),
    ],
)
async def test_unusable_output_is_a_reason_not_a_partial_total(stdout, fragment, spawner):
    """A half-read card list cannot be summed honestly, so it is not summed at all."""
    spawner(_ProbeChild(stdout=stdout))

    measurement = await strata._measure_free_vram()

    assert measurement["cards"] is None
    assert measurement["total_free_mb"] is None
    assert fragment in measurement["reason"]


async def test_a_host_without_nvidia_smi_reports_why(monkeypatch):
    """The tool being absent is an ordinary host state, not an exception path."""
    async def _missing(*argv, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _missing)

    measurement = await strata._measure_free_vram()

    assert measurement["cards"] is None
    assert "could not run nvidia-smi" in measurement["reason"]


# --------------------------------------------------- failure context (#123)


async def test_a_failed_pre_unload_probe_keeps_its_current_wording(spawner, caplog):
    """The default probe failure still says "before the unload" (#123)."""
    spawner(_ProbeChild(stdout=b"", returncode=9))

    with caplog.at_level(logging.INFO, logger="caretaker.strata"):
        await strata._record_vram_before_unload()

    record = strata._last_vram_measurement
    assert record is not None
    assert record["cards"] is None
    assert record["total_free_mb"] is None
    assert "status 9" in record["reason"]
    lines = [
        r.getMessage() for r in caplog.records if "was not measured" in r.getMessage()
    ]
    assert len(lines) == 1
    assert "free VRAM before the unload was not measured" in lines[0]
    assert "at exit" not in lines[0]


async def test_a_failed_exit_probe_logs_the_exit_context(spawner, caplog):
    """A real probe failure at engine exit says "at exit" (#123).

    ``_measure_exit_vram`` calls the real ``_measure_free_vram`` laid bare by
    the ``_real_probe`` fixture; only the ``nvidia-smi`` child is mocked, so
    the failure log comes from the real probe and the assertion is not vacuous.
    """
    spawner(_ProbeChild(stdout=b"", returncode=9))
    process = StrataServerProcess()
    record: dict = {}

    with caplog.at_level(logging.INFO, logger="caretaker.strata"):
        await process._measure_exit_vram(record, 4903)

    vram = record["vram_at_exit"]
    assert vram is not None
    assert vram["cards"] is None
    assert vram["total_free_mb"] is None
    assert vram["reason"] == "nvidia-smi exited with status 9"
    lines = [
        r.getMessage() for r in caplog.records if "was not measured" in r.getMessage()
    ]
    assert len(lines) == 1
    assert "free VRAM at exit was not measured" in lines[0]
    assert "status 9" in lines[0]
    assert "before the unload" not in lines[0]


async def test_the_exit_probe_context_does_not_leak_after_the_probe(spawner, caplog):
    """The exit context is scoped to the probe call, not the whole task."""
    spawner(_ProbeChild(stdout=b"", returncode=9))
    process = StrataServerProcess()
    record: dict = {}
    with caplog.at_level(logging.INFO, logger="caretaker.strata"):
        await process._measure_exit_vram(record, 4903)
    assert record["vram_at_exit"] is not None

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="caretaker.strata"):
        await strata._record_vram_before_unload()

    lines = [
        r.getMessage() for r in caplog.records if "was not measured" in r.getMessage()
    ]
    assert len(lines) == 1
    assert "free VRAM before the unload was not measured" in lines[0]
    assert "at exit" not in lines[0]


async def test_a_wedged_probe_times_out_and_is_reaped(spawner, monkeypatch):
    """The probe sits in front of an unload, so its own budget has to end it."""
    monkeypatch.setenv("CARETAKER_STRATA_VRAM_PROBE_TIMEOUT", "0.01")
    child = spawner(_ProbeChild(silent=True))

    started = time.monotonic()
    measurement = await strata._measure_free_vram()
    elapsed = time.monotonic() - started

    assert elapsed < 1.0, "the probe must not hang the ensure it precedes"
    assert measurement["cards"] is None
    assert "did not answer within 0.01s" in measurement["reason"]
    assert child.kills == 1, "the timed-out child must be killed"
    assert child.waits >= 1, "and reaped, or it leaks a zombie per start"


async def test_a_cancelled_probe_leaves_no_child_running(spawner):
    """A cancelled request must not strand the child it spawned."""
    child = spawner(_ProbeChild(silent=True))
    task = asyncio.create_task(strata._measure_free_vram())
    for _ in range(100):  # let the probe reach communicate()
        if spawner.calls:
            break
        await asyncio.sleep(0)
    assert spawner.calls, "the probe never spawned its child"

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert task.cancelled()
    assert child.kills == 1, "a cancelled probe must still kill its child"
    assert child.waits >= 1


async def test_a_child_that_ignores_sigkill_does_not_stall_the_probe(spawner, monkeypatch):
    """A D-state ``nvidia-smi`` must not hold the lifecycle lock open (PR #87 review, 1).

    ``kill()`` only *sends* SIGKILL: a process wedged in uninterruptible GPU-driver
    I/O stays until that call returns, so an unbounded ``wait()`` in the cleanup
    would outlive the probe's own timeout and sit in front of ``manager.unload()``.
    """
    monkeypatch.setenv("CARETAKER_STRATA_VRAM_PROBE_TIMEOUT", "0.01")
    monkeypatch.setattr(strata, "PROBE_REAP_TIMEOUT", 0.01)
    child = spawner(_ProbeChild(silent=True, stubborn=True))

    started = time.monotonic()
    measurement = await strata._measure_free_vram()
    elapsed = time.monotonic() - started

    assert elapsed < 1.0, "the cleanup must not wait for an unkillable child"
    assert child.kills == 1
    assert measurement["cards"] is None
    assert "did not answer within" in measurement["reason"]


async def test_a_cancellation_during_the_timeout_cleanup_is_not_swallowed(
    spawner, monkeypatch
):
    """A cancelled request must not continue into the unload (PR #87 review, 2).

    The existing cancellation test lands inside ``communicate()``. This one lands
    inside the *cleanup* that follows a timeout: swallowing it there would return
    a failure record and let ``_record_vram_before_unload`` proceed into an unload
    and a start as if the caller had not cancelled.
    """
    monkeypatch.setenv("CARETAKER_STRATA_VRAM_PROBE_TIMEOUT", "0.01")
    # Keep the reap window open, so the cancellation lands in the cleanup itself.
    monkeypatch.setattr(strata, "PROBE_REAP_TIMEOUT", 30.0)
    child = spawner(_ProbeChild(silent=True, stubborn=True))
    task = asyncio.create_task(strata._measure_free_vram())
    await asyncio.wait_for(child.wait_started.wait(), timeout=5.0)  # the reap is in flight

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert task.cancelled(), "the cancellation must reach the caller"
    assert child.kills == 1


async def test_the_cleanup_is_bounded_when_the_child_never_exits(monkeypatch):
    """The reap gives up on its own budget and leaves the exit to the child watcher."""
    child = _ProbeChild(stubborn=True)
    monkeypatch.setattr(strata, "PROBE_REAP_TIMEOUT", 0.01)

    started = time.monotonic()
    await strata._discard_probe_child(child)  # must return, not hang
    elapsed = time.monotonic() - started

    assert elapsed < 1.0
    assert child.kills == 1
    assert child.waits == 1, "the child was waited for — just not without a bound"


async def test_an_unexpected_error_becomes_a_reason_not_a_refusal(monkeypatch):
    """The recording wrapper never lets a diagnostic failure reach the caller."""
    async def _boom() -> dict:
        raise RuntimeError("driver reset mid-probe")

    monkeypatch.setattr(strata, "_measure_free_vram", _boom)

    await strata._record_vram_before_unload()  # must not raise

    record = strata._last_vram_measurement
    assert record["cards"] is None
    assert record["total_free_mb"] is None
    assert "driver reset mid-probe" in record["reason"]


# ------------------------------------------------------------ the knob lane


@pytest.mark.parametrize("raw", ["soon", "0", "-1", "nan", "inf", "300"])
def test_an_unusable_probe_timeout_falls_back_to_the_default(raw, monkeypatch):
    """A typo in the knob costs a warning, never a failed start."""
    monkeypatch.setenv("CARETAKER_STRATA_VRAM_PROBE_TIMEOUT", raw)

    assert strata._vram_probe_timeout() == strata.DEFAULT_VRAM_PROBE_TIMEOUT


def test_a_probe_timeout_above_the_ceiling_cannot_hold_the_lock(monkeypatch):
    """The ceiling is the "a diagnostic blocks nothing" rule, applied to the knob."""
    monkeypatch.setenv("CARETAKER_STRATA_VRAM_PROBE_TIMEOUT", "300")

    assert strata._vram_probe_timeout() == strata.DEFAULT_VRAM_PROBE_TIMEOUT
    assert strata.DEFAULT_VRAM_PROBE_TIMEOUT <= strata.MAX_VRAM_PROBE_TIMEOUT


def test_the_probe_timeout_default_is_short(monkeypatch):
    """The probe precedes an unload; a long default would hide inside a start."""
    assert 0 < strata.DEFAULT_VRAM_PROBE_TIMEOUT <= 5

    assert strata._vram_probe_timeout() == strata.DEFAULT_VRAM_PROBE_TIMEOUT
    monkeypatch.setenv("CARETAKER_STRATA_VRAM_PROBE_TIMEOUT", "0.5")
    assert strata._vram_probe_timeout() == 0.5


# ------------------------------------------------------------- the ensure lane


async def test_ensure_reports_the_vram_measured_before_the_unload(monkeypatch):
    """The number is taken before the unload, and the ensure body carries it."""
    order: list[str] = []
    fake_engine = _FakeEngine(health=(False, True), events=order)
    fake_manager = _FakeManager(events=order)
    reading = _reading()

    async def _measure() -> dict:
        order.append("measure")
        return reading

    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: fake_manager)
    monkeypatch.setattr(strata, "_measure_free_vram", _measure)

    result = await strata.ensure_strata()

    assert result["ok"] is True
    assert result["already_running"] is False
    assert result["vram_before_unload"] == reading
    assert order.index("measure") < order.index("unload")
    assert fake_manager.unloads == 1
    assert fake_engine.starts == 1


async def test_a_failed_measurement_does_not_refuse_the_start(monkeypatch):
    """The unload and the start happen either way; only the diagnostics differ."""
    order: list[str] = []
    fake_engine = _FakeEngine(health=(False, True), events=order)
    fake_manager = _FakeManager(events=order)
    failure = {
        "at": "2026-12-17T18:00:00Z",
        "cards": None,
        "total_free_mb": None,
        "reason": "nvidia-smi did not answer within 2s",
    }

    async def _measure() -> dict:
        return failure

    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: fake_manager)
    monkeypatch.setattr(strata, "_measure_free_vram", _measure)

    result = await strata.ensure_strata()

    assert result["ok"] is True
    assert result["already_running"] is False
    assert result["vram_before_unload"] == failure
    assert fake_manager.unloads == 1
    assert fake_engine.starts == 1


async def test_a_measurement_of_zero_free_memory_still_starts(monkeypatch):
    """Nothing branches on the number: a full GPU is reported, not refused.

    This is the pin against the one mistake that would turn diagnostics into
    policy — a ``total_free_mb`` threshold somewhere in the ensure path.
    """
    order: list[str] = []
    fake_engine = _FakeEngine(health=(False, True), events=order)
    fake_manager = _FakeManager(events=order)
    full = _reading(cards=[{"index": 0, "free_mb": 0}], total_free_mb=0)

    async def _measure() -> dict:
        return full

    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: fake_manager)
    monkeypatch.setattr(strata, "_measure_free_vram", _measure)

    result = await strata.ensure_strata()

    assert result["ok"] is True
    assert result["vram_before_unload"] == full
    assert fake_engine.starts == 1


async def test_a_warm_engine_takes_no_probe(monkeypatch):
    """A warm ensure unloads nothing, so there is no moment to measure."""
    order: list[str] = []
    fake_engine = _FakeEngine(health=(True,), events=order)
    fake_manager = _FakeManager(events=order)

    async def _unexpected() -> dict:
        raise AssertionError("a warm ensure must not measure: it unloads nothing")

    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: fake_manager)
    monkeypatch.setattr(strata, "_measure_free_vram", _unexpected)

    result = await strata.ensure_strata()

    assert result["ok"] is True
    assert result["already_running"] is True
    assert result["vram_before_unload"] is None
    assert fake_manager.unloads == 0


async def test_status_is_null_until_a_measurement_is_taken(engine):
    """The clear "never measured" state, not a zero that reads as a reading."""
    engine.set_health(True)

    status = await strata.status_strata()

    assert status["vram_before_unload"] is None


async def test_status_reports_the_last_measurement(monkeypatch):
    """``/strata/status`` is read after the fact, so it keeps the last number."""
    fake_engine = _FakeEngine(health=(False, True))
    reading = _reading()

    async def _measure() -> dict:
        return reading

    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())
    monkeypatch.setattr(strata, "_measure_free_vram", _measure)
    await strata.ensure_strata()

    fake_engine.set_health(True)
    status = await strata.status_strata()

    assert status["up"] is True
    assert status["vram_before_unload"] == reading


async def test_a_warm_ensure_reports_the_last_measurement(monkeypatch):
    """An idempotent ensure keeps the number that explains the start before it."""
    fake_engine = _FakeEngine(health=(False, True))
    reading = _reading()

    async def _measure() -> dict:
        return reading

    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: fake_engine)
    monkeypatch.setattr(strata, "_manager_getter", lambda: _FakeManager())
    monkeypatch.setattr(strata, "_measure_free_vram", _measure)
    await strata.ensure_strata()

    fake_engine.set_health(True)
    second = await strata.ensure_strata()

    assert second["already_running"] is True
    assert second["vram_before_unload"] == reading


# -------------------------------------------------------------- the route lane


def test_route_ensure_carries_the_measurement(engine, api, monkeypatch):
    """``POST /strata/ensure`` answers 200 with the number, and existing keys stay."""
    reading = _reading()

    async def _measure() -> dict:
        return reading

    monkeypatch.setattr(strata, "_measure_free_vram", _measure)

    resp = _client().post("/strata/ensure", headers=AUTH)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ok"] is True
    assert body["already_running"] is False
    assert body["up"] is True
    assert body["vram_before_unload"] == reading
    # The response keys the gateway already consumes keep their meaning.
    assert body["engine"] == "strata"
    assert "model" in body and "profile_source" in body
    assert api.unloads == 1


def test_route_status_carries_the_last_measurement(engine, api, monkeypatch):
    """The status read after a start repeats the number the start measured."""
    reading = _reading()

    async def _measure() -> dict:
        return reading

    monkeypatch.setattr(strata, "_measure_free_vram", _measure)
    assert _client().post("/strata/ensure", headers=AUTH).status_code == 200

    engine.set_health(True)
    resp = _client().get("/strata/status", headers=AUTH)

    assert resp.status_code == 200, resp.text
    assert resp.json()["vram_before_unload"] == reading


def test_route_status_is_null_before_any_start(engine, api):
    """Before an unload there is nothing to report, and the body says so."""
    engine.set_health(True)

    resp = _client().get("/strata/status", headers=AUTH)

    assert resp.status_code == 200, resp.text
    assert resp.json()["vram_before_unload"] is None
