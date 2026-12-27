"""Pins for the basalt engine surface: readiness, the two-process lifecycle, refusals.

Two of these encode measurements rather than intentions, and are the reason the file
exists at all:

* the port answers while the engine is still loading, so a port probe must never be
  accepted as readiness;
* a stop during placement is acknowledged and then ignored while the child finishes
  loading, so a stop that the tree outlives has to be reported as a failure instead of
  a release.

Everything here is hermetic: no basalt binary, no GPU, no socket. The engine's HTTP
answer is injected, and the process object is a double, so a failing assertion means
the *logic* changed and not that a host is in a different state.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import signal
from pathlib import Path

import httpx
import pytest
from caretaker import basalt as basalt_mod
from caretaker import server
from caretaker.manager_llamacpp import LifecycleBusyError
from fastapi.testclient import TestClient

#: The undecorated resolver, captured before the fixture replaces it with a constant.
_REAL_BASE_URL = basalt_mod.base_url

#: The real version probe, captured before the conftest stub replaces it: one test
#: exercises the timeout/kill path itself instead of faking its result. ``getattr``
#: keeps this module importable on a checkout that predates the seam.
_REAL_VERSION_PROBE = getattr(basalt_mod, "_version_probe", None)


class _FakeProcess:
    """Minimal stand-in for ``asyncio.subprocess.Process``."""

    def __init__(self, *, exits: bool = False, pid: int = 4242) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.stdout = None  # no output capture in these tests
        self._exits = exits

    async def wait(self) -> int:
        if not self._exits:
            await asyncio.Event().wait()  # never completes: the tree outlives its budget
        self.returncode = 0
        return 0


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch, tmp_path):
    """Reset the module between tests; nothing here may leak across them."""
    basalt_mod._process = None
    basalt_mod._pgid = None
    basalt_mod._anchor_seen = False
    basalt_mod._owns_engine = False
    basalt_mod._ready = False
    basalt_mod._last_use = None
    basalt_mod._watcher_task = None
    basalt_mod._capture_task = None
    basalt_mod._launch_version = None
    basalt_mod._launch_version_known = False
    basalt_mod._tail.clear()
    monkeypatch.setattr(basalt_mod, "stop_timeout", lambda: 0.05)
    monkeypatch.setattr(basalt_mod, "kill_timeout", lambda: 0.05)
    # The surface reports the engine's URL in its refusals; discovery from the JSON
    # config is covered separately, so the fixtures here fix it instead of shipping a
    # config file that would hide a derivation bug behind test data.
    monkeypatch.setattr(basalt_mod, "base_url", lambda: "http://127.0.0.1:11470")
    # Alias validation reads the config before any probe, so the hermetic default
    # declares the aliases the existing ensure tests request. Tests that exercise
    # config discovery or a missing config set CARETAKER_BASALT_CONFIG themselves.
    config = _write_config(tmp_path / "basalt_config.json")
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", str(config))
    yield
    basalt_mod._process = None
    basalt_mod._pgid = None
    basalt_mod._anchor_seen = False
    basalt_mod._owns_engine = False
    basalt_mod._tail.clear()


_CONFIG_ALIASES = (
    "qwen4-35b-a3b",
    "qwen4-35b-a3b-abliterated",
    "nemochonk-nano-95b-a7b-heretic",
)


def _write_config(
    path: Path, *, aliases: tuple[str, ...] = _CONFIG_ALIASES, models: list | None = None
) -> Path:
    """Write a Basalt config declaring ``aliases``; return its path."""
    entries = [{"alias": alias, "model": f"{alias}.basalt"} for alias in aliases]
    if models:
        entries.extend(models)
    path.write_text(
        json.dumps(
            {
                "version": 2,
                "models": entries,
                "server": {"host": "127.0.0.1", "port": 11470},
            }
        ),
        encoding="utf-8",
    )
    return path


def _payload(status: str | None) -> dict:
    entry: dict = {"id": "Qwen4-35B-A3B", "object": "model"}
    if status is not None:
        entry["status"] = {"value": status}
    return {"object": "list", "data": [entry]}


# ── readiness ────────────────────────────────────────────────────────


async def test_port_answering_loading_is_not_ready(monkeypatch):
    """The measured lie: the port serves long before the weights are resident."""

    async def loading():
        return _payload("loading")

    monkeypatch.setattr(basalt_mod, "_models_payload", loading)
    basalt_mod._tail.append("[server] ready    http://127.0.0.1:11470/v1")
    basalt_mod._tail.append("[server] loading model weights [===>   ]  12.0/30.3 GiB")

    assert await basalt_mod._serving() is False


async def test_ready_status_still_needs_the_kv_anchor(monkeypatch):
    """A status alone is not enough on a cold start; the KV stage must be logged."""

    async def ready():
        return _payload("ready")

    monkeypatch.setattr(basalt_mod, "_models_payload", ready)
    basalt_mod._tail.append("[server] loaded   30.3GiB 30.0s  cuda1=13.2GiB")

    assert await basalt_mod._serving() is False

    basalt_mod._tail.append("[server] kv       0.1GiB cuda1 slots=1x262144")

    assert await basalt_mod._serving() is True


async def test_ready_status_accepts_the_v010_weights_anchor(monkeypatch):
    """Basalt v0.10 Mistral 5 ends the load with ``[server] weights  loaded``, no KV line."""

    async def ready():
        return _payload("ready")

    monkeypatch.setattr(basalt_mod, "_models_payload", ready)

    assert await basalt_mod._serving() is False

    basalt_mod._tail.append("[server] weights  loaded, ctx=262144 images=on")

    assert await basalt_mod._serving() is True


class _LineStream:
    """Minimal ``asyncio.StreamReader`` stand-in: yields pre-encoded lines, then EOF."""

    def __init__(self, lines: list[bytes]) -> None:
        self._lines = list(lines)

    async def readline(self) -> bytes:
        return self._lines.pop(0) if self._lines else b""


async def test_weights_anchor_is_latched_by_capture_output(monkeypatch):
    """The production latch, not just the tail fallback, carries weights readiness."""

    async def ready():
        return _payload("ready")

    monkeypatch.setattr(basalt_mod, "_models_payload", ready)
    proc = _FakeProcess()
    basalt_mod._process = proc

    # Ready status plus the non-anchor loading progress line is still not readiness:
    # "[server] loading model weights" has no "[server] weights" prefix and must not latch.
    await basalt_mod._capture_output(
        _LineStream(
            [
                b"[server] ready    http://127.0.0.1:11470/v1\n",
                b"[server] loading model weights [===>   ]  12.0/30.3 GiB\n",
            ]
        ),
        proc,
    )
    assert basalt_mod._anchor_seen is False
    assert await basalt_mod._serving() is False

    # The final weights line latches inside _capture_output ...
    await basalt_mod._capture_output(
        _LineStream([b"[server] weights  loaded, ctx=262144 images=on\n"]), proc
    )
    assert basalt_mod._anchor_seen is True

    # ... and the latch, unlike the bounded tail, survives eviction of that line.
    basalt_mod._tail.clear()
    assert await basalt_mod._serving() is True


async def test_missing_status_does_not_read_as_ready(monkeypatch):
    """An engine that does not say must not be taken as ready on the strength of a 200."""

    async def no_status():
        return _payload(None)

    monkeypatch.setattr(basalt_mod, "_models_payload", no_status)

    assert await basalt_mod._serving() is False


# ── the stop contract ────────────────────────────────────────────────


async def test_a_tree_that_outlives_graceful_and_force_fails_the_stop(monkeypatch):
    """E7/E8: if the group survives both signals the VRAM is still held — not a 200."""

    signals: list[int] = []
    monkeypatch.setattr(basalt_mod, "_signal_group", lambda sig: signals.append(sig))
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: True)
    basalt_mod._process = _FakeProcess(exits=False)
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod._stop_tree("test")

    assert excinfo.value.code == basalt_mod.CODE_STOP_FAILED
    # graceful, then the force escalation — never a single signal and a shrug.
    assert len(signals) == 2


async def test_a_tree_that_exits_within_budget_is_released(monkeypatch):
    """Steady state: one signal, the group ends, the handle is dropped."""

    signals: list[int] = []
    monkeypatch.setattr(basalt_mod, "_signal_group", lambda sig: signals.append(sig))
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    basalt_mod._process = _FakeProcess(exits=True)
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True

    assert await basalt_mod._stop_tree("test") is True
    assert len(signals) == 1
    assert basalt_mod._process is None
    assert basalt_mod._pgid is None
    assert basalt_mod._owns_engine is False


async def test_a_dead_launcher_whose_group_survives_is_still_signalled(monkeypatch):
    """The launcher is not the VRAM holder — a leaked descendant must still be stopped.

    This is the case a handle-based stop reports as success while ~14 GB stays pinned:
    the launcher exited, so "nothing to do" is exactly the wrong answer.
    """

    signals: list[int] = []
    monkeypatch.setattr(basalt_mod, "_signal_group", lambda sig: signals.append(sig))
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)

    dead = _FakeProcess(exits=True)
    dead.returncode = 1  # already exited, e.g. after a crash
    basalt_mod._process = dead
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True

    assert await basalt_mod._stop_tree("launcher exited") is True
    assert signals, "a dead launcher must not make the stop a no-op: the group is the tree"


# ── refusals ─────────────────────────────────────────────────────────


async def test_foreign_engine_is_refused_on_release(monkeypatch):
    """Something answers and we hold no handle: report it, never claim a release."""

    async def serves():
        return True

    monkeypatch.setattr(basalt_mod, "_port_serves", serves)
    monkeypatch.setattr(basalt_mod, "_port_answers", serves)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.release_basalt()

    assert excinfo.value.code == basalt_mod.CODE_FOREIGN_ENGINE


async def test_foreign_engine_is_refused_on_ensure(monkeypatch):
    """A second start would spawn a second tree; a foreign one is not ours to replace."""

    async def no_serving():
        return False

    async def serves():
        return True

    monkeypatch.setattr(basalt_mod, "_serving", no_serving)
    monkeypatch.setattr(basalt_mod, "_port_serves", serves)
    monkeypatch.setattr(basalt_mod, "_port_answers", serves)
    _patch_manager_admission(monkeypatch)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert excinfo.value.code == basalt_mod.CODE_FOREIGN_ENGINE


async def test_start_is_refused_next_to_a_warm_strata_engine(monkeypatch):
    """Strata needs both cards: basalt refuses instead of racing it for VRAM."""

    async def no_serving():
        return False

    async def no_serves():
        return False

    async def warm_strata():
        return {"up": True, "pid": 999}

    monkeypatch.setattr(basalt_mod, "_serving", no_serving)
    monkeypatch.setattr(basalt_mod, "_port_serves", no_serves)
    monkeypatch.setattr(basalt_mod, "_port_answers", no_serves)
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)

    from caretaker import strata as strata_mod

    monkeypatch.setattr(strata_mod, "status_strata", warm_strata)
    _patch_manager_admission(monkeypatch)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert excinfo.value.code == basalt_mod.CODE_START_CONFLICT


async def test_second_start_while_the_first_tree_is_not_ready_is_refused(monkeypatch):
    """E7: the dying/loading tree is at its allocation peak — never start beside it."""

    async def no_serving():
        return False

    async def loading():
        return _payload("loading")

    monkeypatch.setattr(basalt_mod, "_serving", no_serving)
    monkeypatch.setattr(basalt_mod, "_models_payload", loading)
    _patch_manager_admission(monkeypatch)
    basalt_mod._process = _FakeProcess()
    basalt_mod._owns_engine = True

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert excinfo.value.code == basalt_mod.CODE_START_CONFLICT


# ── lifecycle wiring ─────────────────────────────────────────────────


async def test_idle_watcher_releases_once_the_budget_is_spent(monkeypatch):
    """The watcher must fire on its own; a start that is never released leaks VRAM."""
    released: list[int] = []

    async def fake_release():
        released.append(1)
        return {"ok": True}

    monkeypatch.setattr(basalt_mod, "idle_seconds", lambda: 0.2)
    # The watcher calls the re-checking variant, not the plain release: that is what
    # keeps a queued stop from killing an engine an ensure refreshed in the meantime.
    monkeypatch.setattr(basalt_mod, "_release_if_idle", fake_release)
    basalt_mod._owns_engine = True
    basalt_mod._last_use = basalt_mod.time.monotonic() - 10

    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(basalt_mod._idle_watcher_loop(), timeout=1.5)

    assert released, "the watcher never released an engine past its idle budget"


async def test_idle_watch_is_inert_without_ownership(monkeypatch):
    """A foreign engine has no timer: the watcher must not touch it.

    The release is recorded rather than raised on: the watcher catches broad exceptions
    by design, so an exception-based assertion here would be swallowed and the test
    would pass whether or not the behaviour held.
    """
    called: list[int] = []

    async def record_release():
        called.append(1)
        return {"ok": True}

    monkeypatch.setattr(basalt_mod, "idle_seconds", lambda: 0.2)
    # Patch what the watcher *calls* (the re-checking variant), and give it an expired
    # clock so only the ownership check can refuse: a regression that lets a foreign
    # engine through would then record a release and fail this test.
    monkeypatch.setattr(basalt_mod, "_release_if_idle", record_release)
    basalt_mod._owns_engine = False
    basalt_mod._last_use = basalt_mod.time.monotonic() - 10

    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(basalt_mod._idle_watcher_loop(), timeout=1.0)

    assert called == [], "a foreign engine must never be released by the watcher"


async def test_shutdown_drains_an_owned_engine(monkeypatch):
    """A restart that drops the handle turns our own engine into a stranger's."""
    stopped: list[str] = []

    async def fake_stop(reason: str) -> bool:
        stopped.append(reason)
        return True

    monkeypatch.setattr(basalt_mod, "_stop_tree", fake_stop)
    basalt_mod._process = _FakeProcess()
    basalt_mod._owns_engine = True

    await basalt_mod.shutdown_async()

    assert stopped == ["caretaker shutdown"]
    assert basalt_mod._owns_engine is False


async def test_shutdown_never_raises_when_the_engine_will_not_stop(monkeypatch):
    """A failing drain is logged; it must not turn a shutdown into a crash."""

    async def boom(reason: str) -> bool:
        raise basalt_mod.BasaltLifecycleError("still running", code=basalt_mod.CODE_STOP_FAILED)

    monkeypatch.setattr(basalt_mod, "_stop_tree", boom)
    basalt_mod._process = _FakeProcess()
    basalt_mod._owns_engine = True

    await basalt_mod.shutdown_async()  # must not raise


# ── configuration discovery ──────────────────────────────────────────
#
# The port is read from the engine's own config so there is exactly one source of
# truth for it; these two tests keep that derivation honest instead of trusting it.


async def test_base_url_is_derived_from_the_engine_config(tmp_path, monkeypatch):
    monkeypatch.setattr(basalt_mod, "base_url", _REAL_BASE_URL)
    config = tmp_path / "basalt_config.json"
    config.write_text(
        '{"version": 2, "models": [], "server": {"host": "127.0.0.1", "port": 11555}}',
        encoding="utf-8",
    )
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", str(config))
    monkeypatch.delenv("CARETAKER_BASALT_BASE_URL", raising=False)

    assert basalt_mod.base_url() == "http://127.0.0.1:11555"


async def test_an_explicit_base_url_wins_over_the_config(tmp_path, monkeypatch):
    monkeypatch.setattr(basalt_mod, "base_url", _REAL_BASE_URL)
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", str(tmp_path / "absent.json"))
    monkeypatch.setenv("CARETAKER_BASALT_BASE_URL", "http://127.0.0.1:1234/")

    assert basalt_mod.base_url() == "http://127.0.0.1:1234"


async def test_a_missing_config_is_a_configuration_error_not_a_crash(monkeypatch):
    monkeypatch.setattr(basalt_mod, "base_url", _REAL_BASE_URL)
    monkeypatch.delenv("CARETAKER_BASALT_BASE_URL", raising=False)
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", "/nonexistent/basalt_config.json")

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        basalt_mod.base_url()

    assert excinfo.value.code == basalt_mod.CODE_NOT_CONFIGURED


def _documented_installation(tmp_path) -> tuple[Path, Path]:
    """A tree in the documented layout: ``<root>/bin/basalt`` beside the config and venv.

    Only ``CARETAKER_BASALT_BIN`` points into it, so what the tests below exercise is
    the *derived* defaults rather than an environment that configured everything.
    """
    root = tmp_path.resolve() / "basalt"
    (root / "bin").mkdir(parents=True)
    binary = root / "bin" / "basalt"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)
    (root / "model.basalt").write_text("", encoding="utf-8")
    (root / "basalt_config.json").write_text(
        json.dumps(
            {
                "version": 2,
                "models": [{"model": "model.basalt"}],
                "server": {"host": "127.0.0.1", "port": 11555},
            }
        ),
        encoding="utf-8",
    )
    (root / ".venv" / "lib" / "python3.14" / "site-packages").mkdir(parents=True)
    return root, binary


def _only_the_binary_is_configured(monkeypatch, binary: Path) -> None:
    """The zero-config case: ``BIN`` names an installation, nothing else is set."""
    monkeypatch.setenv("CARETAKER_BASALT_BIN", str(binary))
    for name in (
        "CARETAKER_BASALT_CWD",
        "CARETAKER_BASALT_CONFIG",
        "CARETAKER_BASALT_PYTHONPATH",
        "CARETAKER_BASALT_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)


def test_the_documented_layout_needs_no_environment_help(tmp_path, monkeypatch):
    """A zero-config launch must find ``<root>/basalt_config.json`` (caretaker#68).

    The defect this pins: the config default was ``<root>/bin/basalt_config.json``,
    which the documented layout does not have, so a correctly installed host read
    ``basalt_not_configured`` from ``/basalt/status``. The whole preflight — binary,
    working directory, import path, config, port — has to pass with ``BIN`` alone.
    """
    monkeypatch.setattr(basalt_mod, "base_url", _REAL_BASE_URL)
    root, binary = _documented_installation(tmp_path)
    _only_the_binary_is_configured(monkeypatch, binary)

    assert basalt_mod.working_dir() == root
    assert basalt_mod.config_path() == root / "basalt_config.json"
    assert basalt_mod.config_path().is_file(), "the default config must exist in this layout"
    assert basalt_mod.base_url() == "http://127.0.0.1:11555"
    # The import-path default hangs off the same root and was equally wrong under bin/.
    assert basalt_mod.python_path().split(":") == [
        str(root / ".venv" / "lib" / "python3.14" / "site-packages")
    ]

    basalt_mod._validate_launch()  # a wrong default raises basalt_not_configured here


def test_the_status_route_reports_no_config_error_for_the_documented_layout(
    tmp_path, monkeypatch
):
    """The route the defect was reported on: ``config_error`` must be absent (#68)."""
    monkeypatch.setattr(basalt_mod, "base_url", _REAL_BASE_URL)
    monkeypatch.setattr(basalt_mod, "_models_payload", _no_payload)
    root, binary = _documented_installation(tmp_path)
    _only_the_binary_is_configured(monkeypatch, binary)
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")

    response = TestClient(server.app).get(
        "/basalt/status", headers={"Authorization": "Bearer test-secret"}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["config_error"] is None
    assert body["base_url"] == "http://127.0.0.1:11555"
    assert body["config"] == str(root / "basalt_config.json")
    assert body["up"] is False


def test_a_cwd_override_moves_the_derived_config_default(tmp_path, monkeypatch):
    """``CWD`` is the engine's home, so the derived config follows it until it is set.

    One notion of "where this installation lives" is what deriving the config from the
    working directory buys: moving the engine's tree moves its config with it, instead
    of leaving a stale path behind. An explicit ``CONFIG`` still wins over both.
    """
    root, binary = _documented_installation(tmp_path)
    _only_the_binary_is_configured(monkeypatch, binary)
    elsewhere = tmp_path.resolve() / "elsewhere"
    elsewhere.mkdir()
    moved = elsewhere / "basalt_config.json"
    moved.write_text('{"server": {"port": 11566}}', encoding="utf-8")

    monkeypatch.setenv("CARETAKER_BASALT_CWD", str(elsewhere))
    assert basalt_mod.working_dir() == elsewhere
    assert basalt_mod.config_path() == moved

    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", str(root / "basalt_config.json"))
    assert basalt_mod.config_path() == root / "basalt_config.json"


# ── the findings a review caught, pinned so they stay caught ─────────


async def test_a_failed_status_is_not_readiness(monkeypatch):
    """An allowlist, not a denylist: an unrecognised status must not read as ready."""

    async def failed():
        return _payload("failed")

    monkeypatch.setattr(basalt_mod, "_models_payload", failed)
    basalt_mod._anchor_seen = True  # even with the KV evidence latched

    assert await basalt_mod._serving() is False


async def test_readiness_survives_the_eviction_of_its_anchor(monkeypatch):
    """The anchor is evidence, not diagnostics: 200 later lines must not undo it."""

    async def ready():
        return _payload("ready")

    monkeypatch.setattr(basalt_mod, "_models_payload", ready)
    basalt_mod._anchor_seen = True
    for index in range(300):
        basalt_mod._tail.append(f"[server] tick {index}")

    assert not basalt_mod._tail_has(basalt_mod.SERVING_ANCHOR)
    assert await basalt_mod._serving() is True


async def test_a_crashed_tree_is_dropped_instead_of_blocking_the_next_start(monkeypatch):
    """A dead launcher whose group is gone must not read as "still starting"."""
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    dead = _FakeProcess(exits=True)
    dead.returncode = 1
    basalt_mod._process = dead
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True

    basalt_mod._reconcile_exited_tree()

    assert basalt_mod._process is None
    assert basalt_mod._pgid is None
    assert basalt_mod._owns_engine is False


async def test_a_dead_launcher_with_a_living_group_keeps_its_ownership(monkeypatch):
    """The other half: if the group survives, the VRAM is still held — do not forget it."""
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: True)
    dead = _FakeProcess(exits=True)
    dead.returncode = 1
    basalt_mod._process = dead
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True

    basalt_mod._reconcile_exited_tree()

    assert basalt_mod._pgid == 4242
    assert basalt_mod._owns_engine is True


async def test_a_cancelled_ensure_drains_the_tree_it_spawned(monkeypatch):
    """Cancellation is the one exit a caller will never come back to clean up."""
    stopped: list[str] = []

    async def spawn(*args, **kwargs):
        return _FakeProcess(exits=False)

    async def no_serving():
        return False

    async def no_serves():
        return False

    async def never_ready(*args, **kwargs):
        await asyncio.sleep(3600)
        return False

    async def fake_stop(reason: str) -> bool:
        stopped.append(reason)
        return True

    async def no_op_async(*_args: object, **_kwargs: object) -> None:
        # Stands in for ``_refuse_if_strata_warm()`` and for ``_unload_llama()``,
        # which now takes the ensure's llama-unload budget (caretaker#65).
        return None

    monkeypatch.setattr(basalt_mod.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(basalt_mod, "_serving", no_serving)
    monkeypatch.setattr(basalt_mod, "_port_serves", no_serves)
    monkeypatch.setattr(basalt_mod, "_port_answers", no_serves)
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)
    monkeypatch.setattr(basalt_mod, "_wait_until_ready", never_ready)
    monkeypatch.setattr(basalt_mod, "_refuse_if_strata_warm", no_op_async)
    monkeypatch.setattr(basalt_mod, "_unload_llama", no_op_async)
    _patch_manager_admission(monkeypatch)
    monkeypatch.setattr(basalt_mod, "_stop_tree", fake_stop)

    task = asyncio.create_task(basalt_mod.ensure_basalt("qwen4-35b-a3b"))
    for _ in range(50):
        await asyncio.sleep(0.01)
        if basalt_mod._process is not None:
            break
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    assert stopped == ["ensure was cancelled"]


async def test_status_reports_a_broken_config_instead_of_raising(monkeypatch):
    """An optional third engine must be able to say why it is unusable."""

    async def no_serves():
        return False

    monkeypatch.setattr(basalt_mod, "base_url", _REAL_BASE_URL)
    monkeypatch.setattr(basalt_mod, "_port_serves", no_serves)
    monkeypatch.setattr(basalt_mod, "_port_answers", no_serves)
    monkeypatch.delenv("CARETAKER_BASALT_BASE_URL", raising=False)
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", "/nonexistent/basalt_config.json")

    snapshot = await basalt_mod.status_basalt()

    assert snapshot["base_url"] is None
    assert "not readable" in (snapshot["config_error"] or "")


async def test_an_import_path_for_another_interpreter_is_refused(tmp_path, monkeypatch):
    """A 3.13 site-packages under a 3.14 interpreter fails *inside* the engine."""
    good = tmp_path / "python3.14" / "site-packages"
    good.mkdir(parents=True)
    monkeypatch.setenv("CARETAKER_BASALT_PYTHONPATH", str(good))
    basalt_mod._validate_python_path()  # must not raise

    bad = tmp_path / "python3.13" / "site-packages"
    bad.mkdir(parents=True)
    monkeypatch.setenv("CARETAKER_BASALT_PYTHONPATH", str(bad))

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        basalt_mod._validate_python_path()

    assert excinfo.value.code == basalt_mod.CODE_NOT_CONFIGURED


# ── the second review round: an invalid knob, a stale timer, a stale verdict ──


async def test_an_invalid_timeout_is_refused_before_anything_is_spawned(tmp_path, monkeypatch):
    """A bad budget must be found before llama is unloaded, not after the tree exists.

    Everything else about this launch is deliberately *valid* — a real executable, an
    import path for the right interpreter, a config whose model exists — so the budget is
    the only thing that can fail. A test that passed because the binary was missing would
    still pass after the budget check was deleted.
    """
    binary = tmp_path / "basalt"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)
    model = tmp_path / "model.basalt"
    model.write_text("", encoding="utf-8")
    config = tmp_path / "basalt_config.json"
    config.write_text(
        json.dumps(
            {
                "models": [{"alias": "qwen4-35b-a3b", "model": str(model)}],
                "server": {"host": "127.0.0.1", "port": 11470},
            }
        ),
        encoding="utf-8",
    )
    site_packages = tmp_path / "python3.14" / "site-packages"
    site_packages.mkdir(parents=True)
    monkeypatch.setenv("CARETAKER_BASALT_BIN", str(binary))
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", str(config))
    monkeypatch.setenv("CARETAKER_BASALT_PYTHONPATH", str(site_packages))

    spawned: list[int] = []

    async def spawn(*args, **kwargs):
        spawned.append(1)
        return _FakeProcess()

    async def no_serving():
        return False

    async def no_serves():
        return False

    async def no_op_async(*_args: object, **_kwargs: object) -> None:
        # Stands in for ``_refuse_if_strata_warm()`` and for ``_unload_llama()``,
        # which now takes the ensure's llama-unload budget (caretaker#65).
        return None

    monkeypatch.setattr(basalt_mod.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(basalt_mod, "_serving", no_serving)
    monkeypatch.setattr(basalt_mod, "_port_serves", no_serves)
    monkeypatch.setattr(basalt_mod, "_port_answers", no_serves)
    monkeypatch.setattr(basalt_mod, "_refuse_if_strata_warm", no_op_async)
    monkeypatch.setattr(basalt_mod, "_unload_llama", no_op_async)
    _patch_manager_admission(monkeypatch)

    # Everything about this launch is valid, so this must not raise.
    basalt_mod._validate_launch()

    # Now the budget alone is broken. Synchronous, because _validate_launch resolves the
    # budgets without awaiting them.
    monkeypatch.setattr(basalt_mod, "ready_timeout", _raising_timeout_sync)
    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        basalt_mod._validate_launch()
    assert excinfo.value.code == basalt_mod.CODE_NOT_CONFIGURED

    # And the ensure path refuses without ever spawning a tree.
    with pytest.raises(basalt_mod.BasaltLifecycleError):
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")
    assert spawned == [], "an invalid budget must not leave a tree behind"


def _raising_timeout_sync() -> float:
    raise basalt_mod.BasaltLifecycleError(
        "CARETAKER_BASALT_READY_TIMEOUT must be a number",
        code=basalt_mod.CODE_NOT_CONFIGURED,
    )


async def test_the_idle_release_rechecks_after_waiting_for_the_lock(monkeypatch):
    """A queued release must not tear down an engine an ensure just refreshed.

    The watcher decides outside the lock; the ensure holds it while it starts and resets
    the clock. Acting on the stale decision is a fresh engine killed by an old timer.
    """
    released: list[int] = []

    async def fake_release_locked():
        released.append(1)
        return {"ok": True}

    monkeypatch.setattr(basalt_mod, "_release_locked", fake_release_locked)
    monkeypatch.setattr(basalt_mod, "idle_seconds", lambda: 60.0)
    basalt_mod._owns_engine = True
    basalt_mod._process = _FakeProcess()
    # The ensure refreshed the clock microseconds ago, so the engine is NOT idle.
    basalt_mod._last_use = basalt_mod.time.monotonic()

    assert await basalt_mod._release_if_idle() is None
    assert released == [], "the re-check must refuse to release a freshly used engine"

    # Once the budget really has passed, the same call does release.
    basalt_mod._last_use = basalt_mod.time.monotonic() - 120
    assert await basalt_mod._release_if_idle() is not None
    assert released == [1]


async def test_status_reports_a_failed_engine_even_after_a_successful_start(monkeypatch):
    """Readiness is a probe, not a memory of the last ensure that went well."""

    async def failed():
        return _payload("failed")

    monkeypatch.setattr(basalt_mod, "_models_payload", failed)
    basalt_mod._ready = True  # what a successful ensure left behind
    basalt_mod._anchor_seen = True

    snapshot = await basalt_mod.status_basalt()

    assert snapshot["up"] is True  # the port answers; that is all "up" claims
    assert snapshot["ready"] is False, "the status route must not repeat a stale success"


# ── the fourth review round ──────────────────────────────────────────


class _FakeResponse:
    def __init__(self, status: int, payload: object) -> None:
        self.status_code = status
        self._payload = payload

    def json(self) -> object:
        if self._payload is None:
            raise ValueError("not JSON")
        return self._payload


def _fake_client(monkeypatch, *, status: int = 200, payload: object = None, exc=None):
    class _Client:
        def __init__(self, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url):
            if exc is not None:
                raise exc
            return _FakeResponse(status, payload)

    monkeypatch.setattr(basalt_mod.httpx, "AsyncClient", _Client)


async def test_a_busy_port_counts_as_busy_even_without_a_basalt_answer(monkeypatch):
    """A 404 or a non-JSON body still occupies the port; starting there is the trap."""
    _fake_client(monkeypatch, status=404, payload=None)

    assert await basalt_mod._port_answers() is True
    assert await basalt_mod._models_payload() is None


async def test_a_crashed_tree_does_not_vouch_for_a_foreign_engine(monkeypatch):
    """Reconcile first: a dead tree's anchor must not make a stranger look like ours."""

    async def serves():
        return True

    monkeypatch.setattr(basalt_mod, "_serving", serves)
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    dead = _FakeProcess(exits=True)
    dead.returncode = 1
    basalt_mod._process = dead
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True
    basalt_mod._anchor_seen = True

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert excinfo.value.code == basalt_mod.CODE_FOREIGN_ENGINE


async def test_a_cancelled_release_still_finishes_its_cleanup(monkeypatch):
    """Cancelling the caller must not leave SIGTERM sent and SIGKILL never reached."""
    finished: list[int] = []

    async def slow_release_locked():
        await asyncio.sleep(0.2)
        finished.append(1)
        return {"ok": True}

    monkeypatch.setattr(basalt_mod, "_release_locked", slow_release_locked)

    task = asyncio.create_task(basalt_mod.release_basalt())
    await asyncio.sleep(0.05)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    assert finished == [1], "the stop must run to completion even when the caller is cancelled"


async def test_a_start_that_cannot_be_cleaned_up_reports_the_stop_failure(monkeypatch):
    """Never mask "the tree is still holding VRAM" behind a milder "not ready"."""

    async def spawn(*args, **kwargs):
        return _FakeProcess(exits=False)

    async def no_serving():
        return False

    async def no_serves():
        return False

    async def never_ready(*args, **kwargs):
        return False

    async def failing_stop(reason: str) -> bool:
        raise basalt_mod.BasaltLifecycleError(
            "the group survived", code=basalt_mod.CODE_STOP_FAILED
        )

    async def no_op_async(*_args: object, **_kwargs: object) -> None:
        # Stands in for ``_refuse_if_strata_warm()`` and for ``_unload_llama()``,
        # which now takes the ensure's llama-unload budget (caretaker#65).
        return None

    monkeypatch.setattr(basalt_mod.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(basalt_mod, "_serving", no_serving)
    monkeypatch.setattr(basalt_mod, "_port_serves", no_serves)
    monkeypatch.setattr(basalt_mod, "_port_answers", no_serves)
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)
    monkeypatch.setattr(basalt_mod, "_wait_until_ready", never_ready)
    monkeypatch.setattr(basalt_mod, "_refuse_if_strata_warm", no_op_async)
    monkeypatch.setattr(basalt_mod, "_unload_llama", no_op_async)
    _patch_manager_admission(monkeypatch)
    monkeypatch.setattr(basalt_mod, "_stop_tree", failing_stop)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert excinfo.value.code == basalt_mod.CODE_STOP_FAILED
    assert "still held" in str(excinfo.value)


async def test_a_relative_model_path_resolves_against_the_engine_directory(tmp_path, monkeypatch):
    """A relative path in the config means "relative to basalt", never to caretaker."""
    engine_dir = tmp_path / "basalt-home"
    engine_dir.mkdir()
    model = engine_dir / "model.basalt"
    model.write_text("", encoding="utf-8")
    binary = engine_dir / "basalt"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)
    config = engine_dir / "basalt_config.json"
    config.write_text(
        json.dumps({"models": [{"model": "model.basalt"}], "server": {"port": 11470}}),
        encoding="utf-8",
    )
    site_packages = engine_dir / "python3.14" / "site-packages"
    site_packages.mkdir(parents=True)
    monkeypatch.setenv("CARETAKER_BASALT_BIN", str(binary))
    monkeypatch.setenv("CARETAKER_BASALT_CWD", str(engine_dir))
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", str(config))
    monkeypatch.setenv("CARETAKER_BASALT_PYTHONPATH", str(site_packages))

    basalt_mod._validate_launch()  # resolves model.basalt against the engine directory

    (engine_dir / "model.basalt").unlink()
    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        basalt_mod._validate_launch()
    assert excinfo.value.code == basalt_mod.CODE_NOT_CONFIGURED
    assert "resolved to" in str(excinfo.value)


# ── the fifth review round ───────────────────────────────────────────


async def test_cancellation_during_the_timeout_cleanup_still_escalates(monkeypatch):
    """A cancel while the failed start is being stopped must not skip the SIGKILL step."""
    finished: list[int] = []

    async def spawn(*args, **kwargs):
        return _FakeProcess(exits=False)

    async def no_serving():
        return False

    async def no_serves():
        return False

    async def never_ready(*args, **kwargs):
        return False

    async def slow_stop(reason: str) -> bool:
        await asyncio.sleep(0.2)
        finished.append(1)
        return True

    async def no_op_async(*_args: object, **_kwargs: object) -> None:
        # Stands in for ``_refuse_if_strata_warm()`` and for ``_unload_llama()``,
        # which now takes the ensure's llama-unload budget (caretaker#65).
        return None

    monkeypatch.setattr(basalt_mod.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(basalt_mod, "_serving", no_serving)
    monkeypatch.setattr(basalt_mod, "_port_serves", no_serves)
    monkeypatch.setattr(basalt_mod, "_port_answers", no_serves)
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)
    monkeypatch.setattr(basalt_mod, "_wait_until_ready", never_ready)
    monkeypatch.setattr(basalt_mod, "_refuse_if_strata_warm", no_op_async)
    monkeypatch.setattr(basalt_mod, "_unload_llama", no_op_async)
    _patch_manager_admission(monkeypatch)
    monkeypatch.setattr(basalt_mod, "_stop_tree", slow_stop)

    task = asyncio.create_task(basalt_mod.ensure_basalt("qwen4-35b-a3b"))
    await asyncio.sleep(0.05)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, basalt_mod.BasaltLifecycleError):
        await task

    assert finished == [1], "the cleanup must finish before the lock is handed back"


async def test_a_config_without_a_port_is_refused_before_anything_is_unloaded(tmp_path, monkeypatch):
    """A missing server.port must read as a configuration error, not as "never ready"."""
    binary = tmp_path / "basalt"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)
    model = tmp_path / "model.basalt"
    model.write_text("", encoding="utf-8")
    config = tmp_path / "basalt_config.json"
    config.write_text(json.dumps({"models": [{"model": str(model)}]}), encoding="utf-8")
    site_packages = tmp_path / "python3.14" / "site-packages"
    site_packages.mkdir(parents=True)
    monkeypatch.setenv("CARETAKER_BASALT_BIN", str(binary))
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", str(config))
    monkeypatch.setenv("CARETAKER_BASALT_PYTHONPATH", str(site_packages))
    monkeypatch.delenv("CARETAKER_BASALT_BASE_URL", raising=False)
    monkeypatch.setattr(basalt_mod, "base_url", _REAL_BASE_URL)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        basalt_mod._validate_launch()

    assert excinfo.value.code == basalt_mod.CODE_NOT_CONFIGURED
    assert "server" in str(excinfo.value)


async def test_an_unversioned_import_path_is_refused(tmp_path, monkeypatch):
    """`/opt/packages` says nothing about which interpreter built its extensions."""
    unversioned = tmp_path / "packages"
    unversioned.mkdir()
    monkeypatch.setenv("CARETAKER_BASALT_PYTHONPATH", str(unversioned))

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        basalt_mod._validate_python_path()

    assert excinfo.value.code == basalt_mod.CODE_NOT_CONFIGURED
    assert "versioned" in str(excinfo.value)


async def test_release_refuses_when_a_listener_answers_without_a_basalt_body(monkeypatch):
    """A 500 or a non-JSON body is still a listener: reporting a release would be a lie."""
    _fake_client(monkeypatch, status=500, payload=None)
    basalt_mod._owns_engine = False
    basalt_mod._process = None

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.release_basalt()

    assert excinfo.value.code == basalt_mod.CODE_FOREIGN_ENGINE


# ── the sixth review round ───────────────────────────────────────────


async def test_cancellation_while_cleaning_a_dead_launcher_still_escalates(monkeypatch):
    """The dead-launcher branch is a stop too: cancel it and the VRAM stays held."""
    finished: list[int] = []

    async def no_serving():
        return False

    async def no_serves():
        return False

    async def slow_stop(reason: str) -> bool:
        await asyncio.sleep(0.2)
        finished.append(1)
        return True

    monkeypatch.setattr(basalt_mod, "_serving", no_serving)
    monkeypatch.setattr(basalt_mod, "_port_answers", no_serves)
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: True)
    monkeypatch.setattr(basalt_mod, "_stop_tree", slow_stop)
    # The persistent-conflict refusals now run before the cleanup, so this test needs
    # the same launch double the other start tests use.
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)
    _patch_manager_admission(monkeypatch)

    dead = _FakeProcess(exits=True)
    dead.returncode = 1
    basalt_mod._process = dead
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True

    task = asyncio.create_task(basalt_mod.ensure_basalt("qwen4-35b-a3b"))
    await asyncio.sleep(0.05)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, basalt_mod.BasaltLifecycleError):
        await task

    assert finished == [1], "the dead-launcher cleanup must finish before the lock returns"


async def test_a_missing_working_directory_is_refused_before_unloading(tmp_path, monkeypatch):
    """A bad cwd fails subprocess creation — after llama is already gone."""
    binary = tmp_path / "basalt"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)
    model = tmp_path / "model.basalt"
    model.write_text("", encoding="utf-8")
    config = tmp_path / "basalt_config.json"
    config.write_text(
        json.dumps({"models": [{"model": str(model)}], "server": {"port": 11470}}),
        encoding="utf-8",
    )
    site_packages = tmp_path / "python3.14" / "site-packages"
    site_packages.mkdir(parents=True)
    monkeypatch.setenv("CARETAKER_BASALT_BIN", str(binary))
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", str(config))
    monkeypatch.setenv("CARETAKER_BASALT_PYTHONPATH", str(site_packages))
    monkeypatch.setattr(basalt_mod, "base_url", _REAL_BASE_URL)
    monkeypatch.delenv("CARETAKER_BASALT_BASE_URL", raising=False)

    basalt_mod._validate_launch()  # a real directory works

    monkeypatch.setenv("CARETAKER_BASALT_CWD", str(tmp_path / "absent"))
    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        basalt_mod._validate_launch()
    assert excinfo.value.code == basalt_mod.CODE_NOT_CONFIGURED
    assert "CWD" in str(excinfo.value)


# ── the seventh review round ─────────────────────────────────────────


async def test_a_second_cancellation_does_not_escape_the_drain(monkeypatch):
    """Cancel twice and the cleanup must still finish with the lock held."""
    finished: list[int] = []

    async def spawn(*args, **kwargs):
        return _FakeProcess(exits=False)

    async def no_serving():
        return False

    async def no_serves():
        return False

    async def never_ready(*args, **kwargs):
        await asyncio.sleep(3600)
        return False

    async def slow_stop(reason: str) -> bool:
        await asyncio.sleep(0.25)
        finished.append(1)
        return True

    async def no_op_async(*_args: object, **_kwargs: object) -> None:
        # Stands in for ``_refuse_if_strata_warm()`` and for ``_unload_llama()``,
        # which now takes the ensure's llama-unload budget (caretaker#65).
        return None

    monkeypatch.setattr(basalt_mod.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(basalt_mod, "_serving", no_serving)
    monkeypatch.setattr(basalt_mod, "_port_serves", no_serves)
    monkeypatch.setattr(basalt_mod, "_port_answers", no_serves)
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)
    monkeypatch.setattr(basalt_mod, "_wait_until_ready", never_ready)
    monkeypatch.setattr(basalt_mod, "_refuse_if_strata_warm", no_op_async)
    monkeypatch.setattr(basalt_mod, "_unload_llama", no_op_async)
    _patch_manager_admission(monkeypatch)
    monkeypatch.setattr(basalt_mod, "_stop_tree", slow_stop)

    task = asyncio.create_task(basalt_mod.ensure_basalt("qwen4-35b-a3b"))
    await asyncio.sleep(0.05)
    task.cancel()      # first: interrupts the readiness wait
    await asyncio.sleep(0.05)
    task.cancel()      # second: tries to interrupt the cleanup
    with contextlib.suppress(asyncio.CancelledError, basalt_mod.BasaltLifecycleError):
        await task

    assert finished == [1], "the drain must survive repeated cancellation"


def test_a_relative_binary_and_config_resolve_to_absolutes(monkeypatch, tmp_path):
    """Preflight and launch must agree on which files they mean."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("CARETAKER_BASALT_BIN", "bin/basalt")
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", "bin/basalt_config.json")

    assert basalt_mod.binary_path().is_absolute()
    assert basalt_mod.binary_path() == (tmp_path / "bin" / "basalt").resolve()
    assert basalt_mod.config_path().is_absolute()
    assert basalt_mod.config_path() == (tmp_path / "bin" / "basalt_config.json").resolve()


async def test_a_config_that_is_not_utf8_reports_instead_of_raising(tmp_path, monkeypatch):
    """Broken bytes are a configuration diagnosis, not an unhandled 500."""
    config = tmp_path / "basalt_config.json"
    config.write_bytes(b"\xff\xfe\x00not utf-8")
    monkeypatch.setattr(basalt_mod, "base_url", _REAL_BASE_URL)
    monkeypatch.delenv("CARETAKER_BASALT_BASE_URL", raising=False)
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", str(config))

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        basalt_mod.base_url()
    assert excinfo.value.code == basalt_mod.CODE_NOT_CONFIGURED
    assert "UTF-8" in str(excinfo.value)

    async def no_serves():
        return False

    monkeypatch.setattr(basalt_mod, "_port_serves", no_serves)
    snapshot = await basalt_mod.status_basalt()
    assert snapshot["base_url"] is None
    assert "UTF-8" in (snapshot["config_error"] or "")


# ── the eighth review round ──────────────────────────────────────────


async def test_a_third_cancellation_during_recovery_still_finishes_the_cleanup(monkeypatch):
    """Each extra cancellation must be absorbed, not passed into the running stop."""
    finished: list[int] = []

    async def slow_coro():
        await asyncio.sleep(0.3)
        finished.append(1)
        return True

    task = asyncio.create_task(basalt_mod._await_shielded(slow_coro()))
    for _ in range(3):
        await asyncio.sleep(0.05)
        task.cancel()

    with contextlib.suppress(asyncio.CancelledError):
        await task

    assert finished == [1], "repeated cancellation must not cut the cleanup short"


def test_python_path_entries_become_absolute(monkeypatch, tmp_path):
    """A relative entry would be validated here and imported in the engine's directory."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "python3.14" / "site-packages").mkdir(parents=True)
    monkeypatch.setenv("CARETAKER_BASALT_PYTHONPATH", "python3.14/site-packages")

    entries = basalt_mod.python_path().split(":")
    assert entries and all(Path(entry).is_absolute() for entry in entries), entries


async def test_status_does_not_let_a_dead_tree_vouch_for_a_stranger(monkeypatch):
    """A crashed owner keeps its anchor; status must reconcile before using it."""

    async def ready_payload():
        return _payload("ready")

    monkeypatch.setattr(basalt_mod, "_models_payload", ready_payload)
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    dead = _FakeProcess(exits=True)
    dead.returncode = 1
    basalt_mod._process = dead
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True
    basalt_mod._anchor_seen = True

    snapshot = await basalt_mod.status_basalt()

    assert snapshot["up"] is True        # something answers
    assert snapshot["owned"] is False    # but it is not ours any more
    assert snapshot["ready"] is False    # and a dead tree's anchor does not vouch for it


# ── the ninth review round ───────────────────────────────────────────


async def test_status_ignores_a_dead_trees_kv_line(monkeypatch):
    """The latch is not the only leftover: the raw KV line must not vouch either."""

    async def ready_payload():
        return _payload("ready")

    monkeypatch.setattr(basalt_mod, "_models_payload", ready_payload)
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    dead = _FakeProcess(exits=True)
    dead.returncode = 1
    basalt_mod._process = dead
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True
    basalt_mod._anchor_seen = True
    basalt_mod._tail.append("[server] kv       0.1GiB cuda1 slots=1x262144")

    snapshot = await basalt_mod.status_basalt()

    assert snapshot["up"] is True
    assert snapshot["ready"] is False, "a dead tree's output must not vouch for a stranger"
    assert basalt_mod._tail_has(basalt_mod.SERVING_ANCHOR) is False


def test_a_nested_versioned_path_with_the_wrong_inner_version_is_refused(tmp_path, monkeypatch):
    """The nearest versioned directory decides: an outer match proves nothing."""
    nested = tmp_path / "python3.14" / "archive" / "python3.13" / "site-packages"
    nested.mkdir(parents=True)
    monkeypatch.setenv("CARETAKER_BASALT_PYTHONPATH", str(nested))

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        basalt_mod._validate_python_path()

    assert excinfo.value.code == basalt_mod.CODE_NOT_CONFIGURED
    assert "python3.13" in str(excinfo.value)


# ── the tenth review round ───────────────────────────────────────────


class _FakeStream:
    """A stream that yields the given lines and then EOF."""

    def __init__(self, lines: list[bytes]) -> None:
        self._lines = list(lines)

    async def readline(self) -> bytes:
        if self._lines:
            return self._lines.pop(0)
        return b""


async def test_output_from_a_dropped_tree_does_not_restore_readiness(monkeypatch):
    """Buffered output from a dead tree must not vouch for a replacement."""
    stale = _FakeProcess()
    stream = _FakeStream([b"[server] kv       0.1GiB cuda1 slots=1x262144\n"])
    basalt_mod._process = _FakeProcess(pid=9999)  # a different, current process
    basalt_mod._anchor_seen = False
    basalt_mod._tail.clear()

    await basalt_mod._capture_output(stream, stale)

    assert basalt_mod._anchor_seen is False
    assert basalt_mod._tail_has(basalt_mod.SERVING_ANCHOR) is False


async def test_reconciliation_stops_the_reader(monkeypatch):
    """A capture task left running after the tree is dropped can still write."""
    started = asyncio.Event()

    async def slow_reader():
        started.set()
        await asyncio.sleep(3600)

    task = asyncio.create_task(slow_reader())
    await started.wait()
    basalt_mod._capture_task = task

    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    dead = _FakeProcess(exits=True)
    dead.returncode = 1
    basalt_mod._process = dead
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True

    basalt_mod._reconcile_exited_tree()

    assert basalt_mod._capture_task is None
    assert task.cancelled() or task.cancelling()


async def test_an_ipv6_host_becomes_a_valid_url(tmp_path, monkeypatch):
    """`http://::1:11470` is not a URL; the bracket is what makes it one."""
    config = tmp_path / "basalt_config.json"
    config.write_text(
        json.dumps({"models": [], "server": {"host": "::1", "port": 11470}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(basalt_mod, "base_url", _REAL_BASE_URL)
    monkeypatch.delenv("CARETAKER_BASALT_BASE_URL", raising=False)
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", str(config))

    assert basalt_mod.base_url() == "http://[::1]:11470"


# ── the eleventh review round ────────────────────────────────────────


async def test_a_listener_that_stalls_counts_as_occupied(monkeypatch):
    """Accepting and then not answering is still occupying the port."""
    _fake_client(monkeypatch, exc=basalt_mod.httpx.ReadTimeout("read timed out"))

    assert await basalt_mod._port_answers() is True


async def test_a_refused_connection_counts_as_free(monkeypatch):
    """The other half: a refused connection really does mean nothing is there."""
    _fake_client(monkeypatch, exc=basalt_mod.httpx.ConnectError("refused"))

    assert await basalt_mod._port_answers() is False


async def test_release_reconciles_before_deciding_who_owns_the_port(monkeypatch):
    """A dead handle plus a stranger must read as foreign, not as a failed stop."""

    async def answers():
        return True

    monkeypatch.setattr(basalt_mod, "_port_answers", answers)
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    dead = _FakeProcess(exits=True)
    dead.returncode = 1
    basalt_mod._process = dead
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.release_basalt()

    assert excinfo.value.code == basalt_mod.CODE_FOREIGN_ENGINE

# ── sibling eviction: strata goes when basalt is asked for ──


def _patch_manager_admission(monkeypatch, order=None):
    """Stand-in for ``Caretaker.admit_unload`` (caretaker#65 review 5).

    The basalt ensure reserves the llama unload before it stops a warm Strata, so
    the reservation is on the path of every start now; this double admits it
    without touching a real manager.
    """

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


def _patch_a_start(monkeypatch, order):
    """Make a full cold start succeed with the real helper names this file uses."""
    proc = _FakeProcess()

    async def spawn(*a, **kw):
        order.append("start")
        return proc

    async def serves(_url=None):
        return False

    async def answers(_url=None):
        return False

    async def ready(*a, **kw):
        # A real readiness wait only returns after the KV/weights anchor latched, and
        # the ensure revalidation checks that anchor half of the serving predicate.
        basalt_mod._anchor_seen = True
        return True

    async def loaded_model():
        return "qwen4-35b-a3b"

    async def probe_loaded_model(deadline):
        return "qwen4-35b-a3b", True

    async def noop(*a, **kw):
        return None

    # `_serving` is what both this eviction and the in-lock readiness branch call, and
    # it performs a live probe the IO guard forbids.
    monkeypatch.setattr(basalt_mod, "_serving", serves)
    monkeypatch.setattr(basalt_mod, "_port_serves", serves)
    monkeypatch.setattr(basalt_mod, "_port_answers", answers)
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)
    monkeypatch.setattr(basalt_mod, "_wait_until_ready", ready)
    monkeypatch.setattr(basalt_mod, "_current_loaded_model", loaded_model)
    monkeypatch.setattr(basalt_mod, "_probe_loaded_model", probe_loaded_model)
    monkeypatch.setattr(basalt_mod, "_refuse_if_strata_warm", noop)
    monkeypatch.setattr(basalt_mod, "_unload_llama", noop)

    _patch_manager_admission(monkeypatch, order)
    monkeypatch.setattr(basalt_mod.asyncio, "create_subprocess_exec", spawn)


def _strata(monkeypatch, order, *, up=True, probe=None):
    from caretaker import strata as strata_mod

    async def status_strata():
        return {"up": up}

    @contextlib.asynccontextmanager
    async def admit_release(wait_budget=None):
        # The eviction reserves strata's lifecycle lock BEFORE it stops anything
        # (caretaker#65 review 4); the reservation takes the ensure's remaining
        # admission budget (pinned in tests/test_lifecycle_busy.py).
        async def _release() -> dict:
            if probe is not None:
                probe()
            order.append("strata_release")
            return {"ok": True}

        yield _release

    monkeypatch.setattr(strata_mod, "status_strata", status_strata)
    monkeypatch.setattr(strata_mod, "admit_release", admit_release)


async def test_ensure_releases_strata_before_starting_basalt(monkeypatch):
    """The operator's direction: after a strata session, @basalt must work again.

    Strata answers `ensure` while warm, so without this the basalt ensure refuses with
    a conflict and the route stays 503 until strata idles out (ten minutes).
    """
    order: list[str] = []
    _patch_a_start(monkeypatch, order)
    _strata(monkeypatch, order)

    await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert "strata_release" in order
    assert order.index("strata_release") < order.index("start")


async def test_the_strata_reservation_is_taken_before_the_basalt_lock(monkeypatch):
    """The anti-deadlock property, asserted instead of written in a comment.

    Strata's ensure holds ITS lifecycle lock, then takes this module's, then the
    llama lifecycle lock. So this eviction must take the strata reservation FIRST
    and this module's lock second — and the destructive stop then runs with both
    held. Any other order is the cycle.
    """
    order: list[str] = []
    seen: list[tuple[str, bool]] = []

    @contextlib.asynccontextmanager
    async def _admit(wait_budget=None):
        # Recorded as the reservation is taken: this module's lock must not be held
        # yet, because strata's lock has to be acquired first.
        seen.append(("admit", basalt_mod._lock.locked()))

        async def _release() -> dict:
            # The destructive stop runs with BOTH reservations held.
            seen.append(("stop", basalt_mod._lock.locked()))
            order.append("strata_release")
            return {"ok": True}

        yield _release

    from caretaker import strata as strata_mod

    async def status_strata():
        return {"up": True}

    _patch_a_start(monkeypatch, order)
    monkeypatch.setattr(strata_mod, "status_strata", status_strata)
    monkeypatch.setattr(strata_mod, "admit_release", _admit)

    await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert seen == [("admit", False), ("stop", True)], seen


async def test_a_serving_basalt_does_not_evict_strata(monkeypatch):
    """A no-op request must not cost production its other engine."""
    order: list[str] = []
    _patch_a_start(monkeypatch, order)
    _strata(monkeypatch, order)

    async def serves(_url=None):
        return True

    async def loaded_model():
        return "qwen4-35b-a3b"

    monkeypatch.setattr(basalt_mod, "_serving", serves)
    monkeypatch.setattr(basalt_mod, "_port_serves", serves)
    monkeypatch.setattr(basalt_mod, "_port_answers", serves)
    monkeypatch.setattr(basalt_mod, "_current_loaded_model", loaded_model)
    monkeypatch.setattr(basalt_mod, "_owns_engine", True, raising=False)
    # An owned serving tree has a live launcher handle and latched KV evidence.
    basalt_mod._process = _FakeProcess()
    basalt_mod._anchor_seen = True

    await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert "strata_release" not in order


async def test_an_invalid_launch_spec_does_not_evict_strata(monkeypatch):
    """A config error must not destroy a working engine for a start that cannot happen."""
    order: list[str] = []
    _patch_a_start(monkeypatch, order)
    _strata(monkeypatch, order)

    def bad():
        raise basalt_mod.BasaltLifecycleError("no model", code=basalt_mod.CODE_NOT_CONFIGURED)

    monkeypatch.setattr(basalt_mod, "_validate_launch", bad)

    with pytest.raises(basalt_mod.BasaltLifecycleError):
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert "strata_release" not in order


# ── issue #93 item 1: reconcile the orphan state before the preflight decides ──
#
# A launcher that exited with its process group already gone used to stay
# ``_orphan_cleanup_due()`` until the ensure body reconciled. The in-lock preflight in
# ``_evicted_for_start`` therefore skipped the occupied-port probe, reserved the llama
# unload and stopped a warm Strata engine; only afterwards did the body reconcile, see
# a foreign engine on the port and raise ``basalt_foreign_engine`` — with Strata already
# gone. Reconciling under ``_lock`` before classifying the orphan makes the port refusal
# win before any destructive step, while a launcher whose group still survives keeps the
# existing cleanup-then-recheck path unchanged.


async def test_a_gone_orphan_with_a_foreign_port_refuses_before_evicting_strata(
    monkeypatch,
):
    """The issue's ordering defect: the foreign refusal must precede every stop."""
    order: list[str] = []
    _patch_a_start(monkeypatch, order)
    _strata(monkeypatch, order, up=True)

    async def foreign_answers() -> bool:
        return True  # a foreign engine occupies the port

    async def not_our_serving_tree() -> bool:
        return False

    async def unload(*args, **kwargs) -> None:
        order.append("llama_unload")

    async def stop_tree(reason: str) -> bool:
        order.append("orphan_stop")
        return True

    monkeypatch.setattr(basalt_mod, "_port_answers", foreign_answers)
    monkeypatch.setattr(basalt_mod, "_serving", not_our_serving_tree)
    monkeypatch.setattr(basalt_mod, "_port_serves", not_our_serving_tree)
    monkeypatch.setattr(basalt_mod, "_unload_llama", unload)
    monkeypatch.setattr(basalt_mod, "_stop_tree", stop_tree)
    # The launcher exited and its whole group is gone: the orphan is an empty handle.
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    dead = _FakeProcess(exits=True)
    dead.returncode = 1
    basalt_mod._process = dead
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert excinfo.value.code == basalt_mod.CODE_FOREIGN_ENGINE
    assert "strata_release" not in order, "a refused start must leave the warm Strata serving"
    assert "llama_admit" not in order, "a refused start must not reserve the llama unload"
    assert "llama_unload" not in order
    assert "orphan_stop" not in order
    assert "start" not in order
    assert order == []
    assert basalt_mod._process is None, "the gone orphan handle must be reconciled away"
    assert basalt_mod._owns_engine is False
    assert basalt_mod._lock.locked() is False


async def test_a_living_orphan_group_is_still_cleaned_before_the_start(monkeypatch):
    """The reconcile is a no-op while the group survives: stop, re-check, then start."""
    order: list[str] = []
    _patch_a_start(monkeypatch, order)
    _strata(monkeypatch, order, up=False)
    port_free = {"value": False}

    async def surviving_descendant_answers() -> bool:
        # Our own descendant still answers the port until the orphan cleanup stops it.
        return not port_free["value"]

    async def unload(*args, **kwargs) -> None:
        order.append("llama_unload")

    async def stop_tree(reason: str) -> bool:
        order.append(f"orphan_stop:{reason}")
        # What the real ``_stop_tree`` does to the module state and the port.
        port_free["value"] = True
        basalt_mod._owns_engine = False
        basalt_mod._process = None
        basalt_mod._pgid = None
        return True

    monkeypatch.setattr(basalt_mod, "_port_answers", surviving_descendant_answers)
    monkeypatch.setattr(basalt_mod, "_unload_llama", unload)
    monkeypatch.setattr(basalt_mod, "_stop_tree", stop_tree)
    # The launcher exited but its group survives, so the orphan cleanup is due.
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: True)
    dead = _FakeProcess(exits=True)
    dead.returncode = 1
    basalt_mod._process = dead
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert result["ok"] is True
    stop = "orphan_stop:launcher exited while its engine survived"
    assert order == ["llama_admit", stop, "llama_unload", "start"], order
    assert order.index("llama_admit") < order.index(stop) < order.index("start")


async def test_a_normal_cold_start_without_an_orphan_still_spawns(monkeypatch):
    """No orphan and no occupied port: the reconcile is inert and the cold start runs."""
    order: list[str] = []
    _patch_a_start(monkeypatch, order)
    _strata(monkeypatch, order, up=False)

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert result["ok"] is True
    assert order == ["llama_admit", "start"], order
    assert basalt_mod._process is not None, "the cold start must have spawned a tree"
    assert basalt_mod._owns_engine is True


async def test_the_preflight_reconciles_a_gone_orphan_before_classifying_the_port(
    monkeypatch,
):
    """Direct pin: a stale exited handle is dropped before the occupied-port check."""

    async def answers() -> bool:
        return True

    monkeypatch.setattr(basalt_mod, "_port_answers", answers)
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    dead = _FakeProcess(exits=True)
    dead.returncode = 1
    basalt_mod._process = dead
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True

    async with basalt_mod._lock:
        with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
            await basalt_mod._refuse_impossible_start()

    assert excinfo.value.code == basalt_mod.CODE_FOREIGN_ENGINE
    assert basalt_mod._process is None
    assert basalt_mod._owns_engine is False
    assert basalt_mod._lock.locked() is False


async def test_the_preflight_keeps_a_living_orphans_port_refusal_deferred(monkeypatch):
    """Direct pin: a surviving group keeps the port check deferred for its cleanup."""

    async def answers() -> bool:
        return True

    monkeypatch.setattr(basalt_mod, "_port_answers", answers)
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: True)
    dead = _FakeProcess(exits=True)
    dead.returncode = 1
    basalt_mod._process = dead
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True

    async with basalt_mod._lock:
        assert await basalt_mod._refuse_impossible_start() is False

    assert basalt_mod._owns_engine is True
    assert basalt_mod._process is dead
    assert basalt_mod._pgid == 4242
    assert basalt_mod._lock.locked() is False


async def test_the_preflight_requires_the_basalt_lifecycle_lock():
    """Direct pin: the state mutation must never run without the module lock held."""
    assert basalt_mod._lock.locked() is False

    with pytest.raises(RuntimeError, match="basalt lock") as excinfo:
        await basalt_mod._refuse_impossible_start()

    # A programming invariant, not a typed lifecycle refusal: it must not surface as
    # a 503 ``basalt_*`` answer.
    assert type(excinfo.value) is RuntimeError
    assert basalt_mod._lock.locked() is False


# ── which build serves (caretaker #80) ───────────────────────────────
#
# ``/basalt/status`` named the binary but not its build, so a benchmark row could
# not tell v0.7.2 from v0.7.3 under the same ``"engine": "basalt"`` label. The
# binary is the only authority on its own version, so the route asks it — with a
# short budget, off the event loop, and fail-open: an unreadable build is
# ``version: null``, never an error on the diagnostic route.


async def _no_payload():
    """``/v1/models`` that answers nothing: the engine is down in these tests."""


async def test_status_reports_the_binary_version(monkeypatch):
    """The report carries the build the binary names for itself."""
    probed: list[tuple[Path, float]] = []

    async def version_probe(binary, timeout):
        probed.append((binary, timeout))
        return "v0.7.3\n"

    monkeypatch.setattr(basalt_mod, "_version_probe", version_probe)
    monkeypatch.setattr(basalt_mod, "_models_payload", _no_payload)

    snapshot = await basalt_mod.status_basalt()

    assert snapshot["version"] == "v0.7.3"
    assert probed == [(basalt_mod.binary_path(), basalt_mod.version_timeout())]
    assert 2.0 <= probed[0][1] <= 3.0, "the probe must have a short budget"


@pytest.mark.parametrize(
    "failure",
    [OSError("no such binary"), TimeoutError("the probe never answered")],
    ids=["missing-binary", "timeout"],
)
async def test_a_failing_version_probe_reports_none(monkeypatch, failure):
    """A probe failure is an unknown build, not a broken status route."""

    async def version_probe(binary, timeout):
        raise failure

    monkeypatch.setattr(basalt_mod, "_version_probe", version_probe)
    monkeypatch.setattr(basalt_mod, "_models_payload", _no_payload)

    snapshot = await basalt_mod.status_basalt()

    assert snapshot["version"] is None
    assert snapshot["up"] is False
    assert snapshot["binary"] == str(basalt_mod.binary_path())


async def test_a_wedged_version_probe_is_killed_and_reported_as_unknown(monkeypatch):
    """The route may not wait on a binary whose ``--version`` never returns."""
    killed: list[int] = []

    class _Wedged:
        returncode: int | None = None

        async def communicate(self):
            await asyncio.Event().wait()  # never completes

        def kill(self) -> None:
            killed.append(1)

        async def wait(self) -> int:
            self.returncode = -signal.SIGKILL
            return self.returncode

    async def spawn(*args, **kwargs):
        return _Wedged()

    monkeypatch.setattr(basalt_mod, "_version_probe", _REAL_VERSION_PROBE)
    monkeypatch.setattr(basalt_mod.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(basalt_mod, "version_timeout", lambda: 0.02)
    monkeypatch.setattr(basalt_mod, "_models_payload", _no_payload)

    snapshot = await basalt_mod.status_basalt()

    assert snapshot["version"] is None
    assert killed == [1], "the timed-out probe must be killed, not abandoned"


async def test_a_running_engine_reports_the_build_it_was_launched_with(monkeypatch):
    """Replacing the binary during an upgrade must not relabel the serving process."""
    probed: list[str] = []

    async def launch_probe(binary, timeout):
        probed.append("launch")
        return "v0.7.2\n"

    monkeypatch.setattr(basalt_mod, "_version_probe", launch_probe)
    order: list[str] = []
    _patch_a_start(monkeypatch, order)
    _strata(monkeypatch, order)

    await basalt_mod.ensure_basalt("qwen4-35b-a3b")
    assert basalt_mod._launch_version == "v0.7.2"

    async def ready_payload():
        return _payload("ready")

    async def replacement_probe(binary, timeout):
        probed.append("status")
        return "v0.7.3\n"

    monkeypatch.setattr(basalt_mod, "_models_payload", ready_payload)
    monkeypatch.setattr(basalt_mod, "_version_probe", replacement_probe)

    snapshot = await basalt_mod.status_basalt()

    assert snapshot["up"] is True
    assert snapshot["version"] == "v0.7.2"
    assert probed == ["launch"], "a running engine must not be asked again"


async def test_an_adopted_running_engine_reports_no_version(monkeypatch):
    """Its build is as unknowable as its model: the installed newest is not proof."""
    probed: list[int] = []

    async def ready_payload():
        return _payload("ready")

    async def probe(binary, timeout):
        probed.append(1)
        return "v0.7.3\n"

    monkeypatch.setattr(basalt_mod, "_models_payload", ready_payload)
    monkeypatch.setattr(basalt_mod, "_version_probe", probe)

    snapshot = await basalt_mod.status_basalt()

    assert snapshot["up"] is True
    assert snapshot["version"] is None
    assert probed == [], "an adopted engine has no launch record to ask about"


async def test_a_release_drops_the_frozen_build(monkeypatch):
    """Once the engine is gone, the next start's build is the fact that matters."""

    async def launch_probe(binary, timeout):
        return "v0.7.2\n"

    monkeypatch.setattr(basalt_mod, "_version_probe", launch_probe)
    order: list[str] = []
    _patch_a_start(monkeypatch, order)
    _strata(monkeypatch, order)
    await basalt_mod.ensure_basalt("qwen4-35b-a3b")
    assert basalt_mod._launch_version == "v0.7.2"

    monkeypatch.setattr(basalt_mod, "_signal_group", lambda sig: None)
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    await basalt_mod.release_basalt()

    assert basalt_mod._launch_version is None
    assert basalt_mod._launch_version_known is False

    async def down_payload():
        return None

    async def next_probe(binary, timeout):
        return "v0.7.3\n"

    monkeypatch.setattr(basalt_mod, "_models_payload", down_payload)
    monkeypatch.setattr(basalt_mod, "_version_probe", next_probe)

    assert (await basalt_mod.status_basalt())["version"] == "v0.7.3"


async def test_a_readiness_hiccup_reports_the_launched_build(monkeypatch):
    """Ownership, not readiness, decides: an unreachable engine is not a restart.

    The configured binary may already have been replaced by an upgrade, so asking
    it here would report the replacement for a process that still serves the old
    build.
    """

    async def launch_probe(binary, timeout):
        return "v0.7.2\n"

    monkeypatch.setattr(basalt_mod, "_version_probe", launch_probe)
    order: list[str] = []
    _patch_a_start(monkeypatch, order)
    _strata(monkeypatch, order)
    await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    async def down_payload():
        return None

    async def replacement_probe(binary, timeout):
        return "v0.7.3\n"

    monkeypatch.setattr(basalt_mod, "_models_payload", down_payload)
    monkeypatch.setattr(basalt_mod, "_version_probe", replacement_probe)

    snapshot = await basalt_mod.status_basalt()

    assert snapshot["up"] is False
    assert snapshot["version"] == "v0.7.2"


async def test_an_upgrade_during_the_start_is_not_frozen_onto_it(monkeypatch):
    """The build is read before the spawn, not after the (slow) readiness wait."""
    answers = {"value": "v0.7.2\n"}

    async def probe(binary, timeout):
        return answers["value"]

    monkeypatch.setattr(basalt_mod, "_version_probe", probe)
    order: list[str] = []
    _patch_a_start(monkeypatch, order)
    _strata(monkeypatch, order)

    async def spawn(*args, **kwargs):
        # The upgrade lands while the engine is starting.
        answers["value"] = "v0.7.3\n"
        return _FakeProcess()

    monkeypatch.setattr(basalt_mod.asyncio, "create_subprocess_exec", spawn)

    await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert basalt_mod._launch_version == "v0.7.2"


async def test_cancelling_the_version_probe_kills_and_reaps_the_child(monkeypatch):
    """A caller that goes away must not leave the probe process running."""
    killed: list[int] = []
    reaped: list[int] = []

    class _Wedged:
        returncode: int | None = None

        async def communicate(self):
            await asyncio.Event().wait()  # never completes: the caller is cancelled

        def kill(self) -> None:
            killed.append(1)

        async def wait(self) -> int:
            reaped.append(1)
            self.returncode = -signal.SIGKILL
            return self.returncode

    async def spawn(*args, **kwargs):
        return _Wedged()

    monkeypatch.setattr(basalt_mod, "_version_probe", _REAL_VERSION_PROBE)
    monkeypatch.setattr(basalt_mod.asyncio, "create_subprocess_exec", spawn)

    task = asyncio.create_task(basalt_mod._version_probe(Path("/bin/basalt"), 30.0))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert killed == [1], "a cancelled probe must be killed, not orphaned"
    assert reaped == [1], "and reaped, so nothing is left to wait on"


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("v0.7.3\n", "v0.7.3"),
        ("0.7.3", "v0.7.3"),
        ("basalt v0.7.3 (abc1234)\n", "v0.7.3"),
        ("\n\n  v0.7.3  \n", "v0.7.3"),
        ("", None),
        ("no version here", None),
        (None, None),
    ],
)
def test_version_output_is_normalised_to_one_leading_v(output, expected):
    """Documented normalisation: the first version token of the first non-empty line."""
    assert basalt_mod._parse_version(output) == expected


def test_the_status_route_carries_the_build(monkeypatch):
    """``/basalt/status`` stays 200 and exposes the build over HTTP."""

    async def version_probe(binary, timeout):
        return "v0.7.3\n"

    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    monkeypatch.setattr(basalt_mod, "_version_probe", version_probe)
    monkeypatch.setattr(basalt_mod, "_models_payload", _no_payload)

    response = TestClient(server.app).get(
        "/basalt/status", headers={"Authorization": "Bearer test-secret"}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["version"] == "v0.7.3"
    assert body["binary"] == str(basalt_mod.binary_path())


# ── the router's model switch (caretaker #91) ────────────────────────
#
# Basalt's router config declares two models; after a swap the loaded one is
# not necessarily ``entries[0]`` of ``/v1/models``. ``ensure`` must read every
# entry for readiness, switch through the engine's own ``/v1/load`` when the
# requested model differs, and report the model the engine really serves.


def _multi_payload(models: list[tuple[str, str]]) -> dict:
    return {
        "object": "list",
        "data": [
            {"id": model_id, "object": "model", "status": {"value": status}}
            for model_id, status in models
        ],
    }


async def _owned_serving_engine(
    monkeypatch, models: list[tuple[str, str]]
) -> dict:
    """Mock the engine HTTP/state for an owned, serving basalt tree."""
    state: dict = {"payload": _multi_payload(models), "loads": []}

    async def models_payload():
        return state["payload"]

    async def engine_load(model, timeout):
        state["loads"].append((model, timeout))
        for entry in state["payload"]["data"]:
            entry["status"] = {
                "value": "loaded" if entry["id"] == model else "unloaded"
            }

    monkeypatch.setattr(basalt_mod, "_models_payload", models_payload, raising=False)
    monkeypatch.setattr(basalt_mod, "_engine_load", engine_load, raising=False)
    basalt_mod._owns_engine = True
    basalt_mod._process = _FakeProcess()
    basalt_mod._pgid = 4242
    basalt_mod._anchor_seen = True
    return state


def _mock_engine_http(monkeypatch, handler) -> None:
    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        return real_client(
            transport=httpx.MockTransport(handler), trust_env=False, **kwargs
        )

    monkeypatch.setattr(basalt_mod.httpx, "AsyncClient", factory)


class _FakeClock:
    """A deterministic monotonic clock for basalt's own idle bookkeeping."""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def monotonic(self) -> float:
        return self.now


def test_status_verdict_reads_every_entry_not_only_the_first():
    """The router lists every model; a loaded second entry is still ready."""
    payload = _multi_payload(
        [
            ("qwen4-35b-a3b", "unloaded"),
            ("qwen4-35b-a3b-abliterated", "loaded"),
        ]
    )
    assert basalt_mod._status_verdict(payload) is True
    assert (
        basalt_mod._status_verdict(
            _multi_payload([("qwen4-35b-a3b", "loading"), ("other", "unloaded")])
        )
        is False
    )


def test_normalise_model_strips_only_the_basalt_suffix():
    assert basalt_mod._normalise_model("qwen4-35b-a3b@basalt") == "qwen4-35b-a3b"
    assert basalt_mod._normalise_model("  qwen4-35b-a3b  ") == "qwen4-35b-a3b"
    assert (
        basalt_mod._normalise_model("qwen4-35b-a3b@llama")
        == "qwen4-35b-a3b@llama"
    )
    assert basalt_mod._normalise_model(None) is None


async def test_is_serving_handles_a_loaded_second_entry(monkeypatch):
    async def payload():
        return _multi_payload(
            [
                ("qwen4-35b-a3b", "unloaded"),
                ("qwen4-35b-a3b-abliterated", "loaded"),
            ]
        )

    monkeypatch.setattr(basalt_mod, "_models_payload", payload)
    basalt_mod._anchor_seen = True

    assert await basalt_mod._serving() is True


async def test_a_swapped_engine_is_serving_and_does_not_hit_start_conflict(
    monkeypatch,
):
    """After a swap, own tree + second entry loaded must be a 200, not 503."""
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "unloaded"),
            ("qwen4-35b-a3b-abliterated", "loaded"),
        ],
    )

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert result["ok"] is True
    assert result["ready"] is True
    assert result["model"] == "qwen4-35b-a3b-abliterated"
    assert state["loads"] == []


async def test_ensure_switches_a_serving_engine_to_the_requested_model(monkeypatch):
    """A different model triggers the engine's load endpoint and reports it."""
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert [model for model, _ in state["loads"]] == ["qwen4-35b-a3b-abliterated"]
    assert state["loads"][0][1] > 0
    statuses = {
        entry["id"]: entry["status"]["value"] for entry in state["payload"]["data"]
    }
    assert statuses == {
        "qwen4-35b-a3b": "unloaded",
        "qwen4-35b-a3b-abliterated": "loaded",
    }
    assert result["ok"] is True
    assert result["model"] == "qwen4-35b-a3b-abliterated"


async def test_ensure_switches_away_from_a_second_entry_model(monkeypatch):
    """The issue's live state: entry 1 loaded, request entry 0."""
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "unloaded"),
            ("qwen4-35b-a3b-abliterated", "loaded"),
        ],
    )

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert [model for model, _ in state["loads"]] == ["qwen4-35b-a3b"]
    assert result["ok"] is True
    assert result["model"] == "qwen4-35b-a3b"


async def test_ensure_same_model_is_idempotent_and_makes_no_load_call(monkeypatch):
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "unloaded"),
            ("qwen4-35b-a3b-abliterated", "loaded"),
        ],
    )

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")
    assert result["ok"] is True
    assert result["model"] == "qwen4-35b-a3b-abliterated"
    assert state["loads"] == []

    again = await basalt_mod.ensure_basalt(None)
    assert again["ok"] is True
    assert again["model"] == "qwen4-35b-a3b-abliterated"
    assert state["loads"] == []


async def test_ensure_normalises_an_engine_suffix_before_compare_and_load(
    monkeypatch,
):
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )

    same = await basalt_mod.ensure_basalt("qwen4-35b-a3b@basalt")
    assert same["model"] == "qwen4-35b-a3b"
    assert state["loads"] == []

    switched = await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated@basalt")
    assert [model for model, _ in state["loads"]] == ["qwen4-35b-a3b-abliterated"]
    assert switched["model"] == "qwen4-35b-a3b-abliterated"


async def test_status_reports_the_model_actually_loaded(monkeypatch):
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    # A request named the other model, so the engine swapped on its own.
    state["payload"] = _multi_payload(
        [
            ("qwen4-35b-a3b", "unloaded"),
            ("qwen4-35b-a3b-abliterated", "loaded"),
        ]
    )

    snapshot = await basalt_mod.status_basalt()

    assert snapshot["up"] is True
    assert snapshot["ready"] is True
    assert snapshot["model"] == "qwen4-35b-a3b-abliterated"


async def test_status_falls_back_to_health_when_the_listing_omits_the_loaded_id(
    monkeypatch,
):
    async def payload():
        return {
            "object": "list",
            "data": [{"object": "model", "status": {"value": "loaded"}}],
        }

    async def health():
        return {"status": "ok", "loaded": True, "model": "qwen4-35b-a3b"}

    monkeypatch.setattr(basalt_mod, "_models_payload", payload)
    monkeypatch.setattr(basalt_mod, "_health_payload", health)
    basalt_mod._anchor_seen = True

    snapshot = await basalt_mod.status_basalt()

    assert snapshot["ready"] is True
    assert snapshot["model"] == "qwen4-35b-a3b"


async def test_ensure_asks_the_engine_to_load_the_bare_model_over_http(monkeypatch):
    state = {
        "payload": _multi_payload(
            [
                ("qwen4-35b-a3b", "loaded"),
                ("qwen4-35b-a3b-abliterated", "unloaded"),
            ]
        ),
        "requests": [],
    }

    def handler(request):
        state["requests"].append((request.method, request.url.path, request.content))
        if request.method == "GET" and request.url.path == "/v1/models":
            return httpx.Response(200, json=state["payload"])
        if request.method == "POST" and request.url.path == "/v1/load":
            body = json.loads(request.content)
            for entry in state["payload"]["data"]:
                entry["status"] = {
                    "value": "loaded" if entry["id"] == body["model"] else "unloaded"
                }
            return httpx.Response(
                200, json={"status": "loaded", "model": body["model"]}
            )
        if request.method == "GET" and request.url.path == "/health":
            loaded = [
                entry["id"]
                for entry in state["payload"]["data"]
                if entry["status"]["value"] == "loaded"
            ]
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "loaded": bool(loaded),
                    "model": loaded[0] if loaded else None,
                },
            )
        return httpx.Response(404, json={"error": {"message": "not found"}})

    _mock_engine_http(monkeypatch, handler)
    basalt_mod._owns_engine = True
    basalt_mod._process = _FakeProcess()
    basalt_mod._pgid = 4242
    basalt_mod._anchor_seen = True

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated@basalt")

    load_bodies = [
        json.loads(content)
        for method, path, content in state["requests"]
        if method == "POST" and path == "/v1/load"
    ]
    assert load_bodies == [{"model": "qwen4-35b-a3b-abliterated"}]
    assert result["ok"] is True
    assert result["model"] == "qwen4-35b-a3b-abliterated"


async def test_a_refused_engine_load_is_a_typed_failure(monkeypatch):
    state = {
        "payload": _multi_payload(
            [
                ("qwen4-35b-a3b", "loaded"),
                ("qwen4-35b-a3b-abliterated", "unloaded"),
            ]
        ),
        "requests": [],
    }

    def handler(request):
        state["requests"].append((request.method, request.url.path, request.content))
        if request.method == "GET" and request.url.path == "/v1/models":
            return httpx.Response(200, json=state["payload"])
        if request.method == "POST" and request.url.path == "/v1/load":
            return httpx.Response(404, json={"error": {"message": "model not found"}})
        return httpx.Response(404, json={"error": {"message": "not found"}})

    _mock_engine_http(monkeypatch, handler)
    basalt_mod._owns_engine = True
    basalt_mod._process = _FakeProcess()
    basalt_mod._pgid = 4242
    basalt_mod._anchor_seen = True

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert excinfo.value.code == "basalt_model_load_failed"
    assert "404" in str(excinfo.value)
    assert "model not found" in str(excinfo.value)
    assert [
        (method, path)
        for method, path, _ in state["requests"]
        if method == "POST" and path == "/v1/load"
    ] == [("POST", "/v1/load")]
    assert basalt_mod._ready is False


async def test_an_unreachable_engine_load_is_a_typed_failure(monkeypatch):
    def handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    _mock_engine_http(monkeypatch, handler)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod._engine_load("qwen4-35b-a3b", 1.0)

    assert excinfo.value.code == "basalt_model_load_failed"


async def test_ensure_switch_is_bounded_by_the_ready_timeout(monkeypatch):
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 0.05)

    async def claims_success_but_keeps_old_model(model, timeout):
        state["loads"].append((model, timeout))

    monkeypatch.setattr(
        basalt_mod, "_engine_load", claims_success_but_keeps_old_model
    )

    started = basalt_mod.time.monotonic()
    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")
    elapsed = basalt_mod.time.monotonic() - started

    assert excinfo.value.code == "basalt_not_ready"
    assert elapsed < 1.0
    assert state["loads"], "the engine load was attempted"
    assert 0 < state["loads"][0][1] <= 0.05


async def test_switch_confirmation_probe_is_bounded_by_the_remaining_deadline(
    monkeypatch,
):
    """A slow confirmation probe must not outlive the wake budget."""
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 0.1)

    async def slow_load(model, timeout):
        state["loads"].append((model, timeout))
        await asyncio.sleep(0.08)

    probes: list[str] = []

    async def probe():
        probes.append("call")
        await asyncio.sleep(1.0)
        return "qwen4-35b-a3b-abliterated"

    monkeypatch.setattr(basalt_mod, "_engine_load", slow_load)
    monkeypatch.setattr(basalt_mod, "_current_loaded_model", probe)

    started = basalt_mod.time.monotonic()
    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")
    elapsed = basalt_mod.time.monotonic() - started

    assert excinfo.value.code == basalt_mod.CODE_NOT_READY
    assert len(probes) == 1, "the bounded confirmation probe was attempted"
    assert 0.08 <= elapsed < 0.5, "confirmation cannot run past the deadline"


def _patch_cold_start(monkeypatch, state: dict) -> None:
    """Make a cold start spawn a fake tree whose default model becomes ready."""

    async def models_payload():
        return state["payload"]

    async def spawn(*args, **kwargs):
        state["spawned"] = True
        state["payload"] = _multi_payload(
            [
                ("qwen4-35b-a3b", "loaded"),
                ("qwen4-35b-a3b-abliterated", "unloaded"),
            ]
        )
        return _FakeProcess(exits=True)

    async def ready_now(*args, **kwargs):
        basalt_mod._anchor_seen = True
        return True

    async def no_op(*args, **kwargs):
        return None

    async def no_answers(*args, **kwargs):
        return False

    monkeypatch.setattr(basalt_mod, "_models_payload", models_payload, raising=False)
    monkeypatch.setattr(basalt_mod.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(basalt_mod, "_wait_until_ready", ready_now)
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)
    monkeypatch.setattr(basalt_mod, "_refuse_if_strata_warm", no_op)
    monkeypatch.setattr(basalt_mod, "_unload_llama", no_op)
    monkeypatch.setattr(basalt_mod, "_port_answers", no_answers)
    # The llama unload is reserved before it runs (caretaker#65), so every cold start
    # needs the admission seam alongside the #92 doubles above.
    _patch_manager_admission(monkeypatch)


async def test_a_cold_start_switch_failure_stops_the_spawned_tree(monkeypatch):
    """A failed model selection must not leave the ready tree owning VRAM."""
    state: dict = {"payload": None}
    _patch_cold_start(monkeypatch, state)
    signals: list[int] = []
    monkeypatch.setattr(basalt_mod, "_signal_group", lambda sig: signals.append(sig))
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)

    async def refuse(model, timeout):
        raise basalt_mod.BasaltLifecycleError(
            f"basalt could not load model {model!r}: engine answered HTTP 404 "
            "(model not found)",
            code=basalt_mod.CODE_MODEL_LOAD_FAILED,
        )

    monkeypatch.setattr(basalt_mod, "_engine_load", refuse)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert excinfo.value.code == basalt_mod.CODE_MODEL_LOAD_FAILED
    assert state.get("spawned") is True
    assert signals == [signal.SIGTERM], "the newly spawned tree was stopped"
    assert basalt_mod._owns_engine is False
    assert basalt_mod._process is None


async def test_a_cold_start_switch_failure_that_cannot_stop_reports_stop_failure(
    monkeypatch,
):
    state: dict = {"payload": None}
    _patch_cold_start(monkeypatch, state)

    async def refuse(model, timeout):
        raise basalt_mod.BasaltLifecycleError(
            "engine refused the load", code=basalt_mod.CODE_MODEL_LOAD_FAILED
        )

    async def cannot_stop(reason):
        raise basalt_mod.BasaltLifecycleError(
            "basalt did not stop", code=basalt_mod.CODE_STOP_FAILED
        )

    monkeypatch.setattr(basalt_mod, "_engine_load", refuse)
    monkeypatch.setattr(basalt_mod, "_stop_tree", cannot_stop)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert excinfo.value.code == basalt_mod.CODE_STOP_FAILED
    assert "engine refused the load" in str(excinfo.value)
    assert "basalt did not stop" in str(excinfo.value)
    assert basalt_mod._owns_engine is True


@pytest.mark.parametrize("stage", ["probe", "load"])
async def test_a_cancelled_cold_start_during_model_selection_drains_the_tree(
    monkeypatch, stage
):
    state: dict = {"payload": None}
    _patch_cold_start(monkeypatch, state)
    signals: list[int] = []
    monkeypatch.setattr(basalt_mod, "_signal_group", lambda sig: signals.append(sig))
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    started = asyncio.Event()

    async def hang_probe(deadline):
        started.set()
        await asyncio.Event().wait()

    async def hang_load(model, timeout):
        started.set()
        await asyncio.Event().wait()

    if stage == "probe":
        monkeypatch.setattr(basalt_mod, "_probe_loaded_model", hang_probe)
    else:
        monkeypatch.setattr(basalt_mod, "_engine_load", hang_load)

    task = asyncio.create_task(
        basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")
    )
    await asyncio.wait_for(started.wait(), timeout=1.0)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    assert task.cancelled()
    assert signals == [signal.SIGTERM], "the newly spawned tree was stopped"
    assert basalt_mod._owns_engine is False
    assert basalt_mod._process is None


async def test_a_cold_start_also_loads_the_requested_model(monkeypatch):
    """The engine's start default is not the request: switch after readiness."""
    state: dict = {"payload": None, "loads": []}

    async def models_payload():
        return state["payload"]

    async def engine_load(model, timeout):
        state["loads"].append((model, timeout))
        state["payload"] = _multi_payload(
            [("qwen4-35b-a3b", "unloaded"), (model, "loaded")]
        )

    async def spawn(*args, **kwargs):
        state["payload"] = _multi_payload(
            [
                ("qwen4-35b-a3b", "loaded"),
                ("qwen4-35b-a3b-abliterated", "unloaded"),
            ]
        )
        return _FakeProcess()

    async def ready_now(*args, **kwargs):
        basalt_mod._anchor_seen = True
        return True

    async def no_op(*args, **kwargs):
        return None

    async def no_answers(*args, **kwargs):
        return False

    monkeypatch.setattr(basalt_mod, "_models_payload", models_payload, raising=False)
    monkeypatch.setattr(basalt_mod, "_engine_load", engine_load, raising=False)
    monkeypatch.setattr(basalt_mod.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(basalt_mod, "_wait_until_ready", ready_now)
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)
    monkeypatch.setattr(basalt_mod, "_refuse_if_strata_warm", no_op)
    monkeypatch.setattr(basalt_mod, "_unload_llama", no_op)
    monkeypatch.setattr(basalt_mod, "_port_answers", no_answers)
    _patch_manager_admission(monkeypatch)

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert [model for model, _ in state["loads"]] == ["qwen4-35b-a3b-abliterated"]
    assert result["ok"] is True
    assert result["model"] == "qwen4-35b-a3b-abliterated"


async def test_a_slow_warm_switch_refreshes_last_use_after_the_load(monkeypatch):
    """A 41 s swap with a 30 s idle budget must not be released on return."""
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    clock = _FakeClock()
    monkeypatch.setattr(basalt_mod, "time", clock)
    monkeypatch.setattr(basalt_mod, "idle_seconds", lambda: 30.0)
    basalt_mod._last_use = None

    async def slow_load(model, timeout):
        state["loads"].append((model, timeout))
        clock.now += 41.0
        for entry in state["payload"]["data"]:
            entry["status"] = {
                "value": "loaded" if entry["id"] == model else "unloaded"
            }

    monkeypatch.setattr(basalt_mod, "_engine_load", slow_load)

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert result["ok"] is True
    assert result["model"] == "qwen4-35b-a3b-abliterated"
    assert basalt_mod._last_use == clock.now
    assert basalt_mod._idle_expired(30.0) is False
    assert await basalt_mod._release_if_idle() is None


async def test_a_warm_same_model_ensure_refreshes_last_use_after_its_probe(
    monkeypatch,
):
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    clock = _FakeClock()
    monkeypatch.setattr(basalt_mod, "time", clock)
    monkeypatch.setattr(basalt_mod, "idle_seconds", lambda: 30.0)
    basalt_mod._last_use = None

    async def slow_probe(deadline):
        clock.now += 40.0
        return "qwen4-35b-a3b", True

    monkeypatch.setattr(basalt_mod, "_probe_loaded_model", slow_probe)

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert result["model"] == "qwen4-35b-a3b"
    assert state["loads"] == []
    assert basalt_mod._last_use == clock.now
    assert basalt_mod._idle_expired(30.0) is False
    assert await basalt_mod._release_if_idle() is None


async def test_a_slow_cold_start_switch_refreshes_last_use_after_the_load(
    monkeypatch,
):
    state: dict = {"payload": None}
    _patch_cold_start(monkeypatch, state)
    clock = _FakeClock()
    monkeypatch.setattr(basalt_mod, "time", clock)
    monkeypatch.setattr(basalt_mod, "idle_seconds", lambda: 30.0)
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 240.0)
    basalt_mod._last_use = None

    async def slow_load(model, timeout):
        state["loads"] = [(model, timeout)]
        clock.now += 41.0
        state["payload"] = _multi_payload(
            [("qwen4-35b-a3b", "unloaded"), (model, "loaded")]
        )

    monkeypatch.setattr(basalt_mod, "_engine_load", slow_load)

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert result["ok"] is True
    assert result["model"] == "qwen4-35b-a3b-abliterated"
    assert basalt_mod._last_use == clock.now
    assert basalt_mod._idle_expired(30.0) is False
    assert await basalt_mod._release_if_idle() is None


async def test_a_cold_start_initial_probe_is_bounded_by_the_remaining_deadline(
    monkeypatch,
):
    """A slow initial model probe must not outlive the cold-start budget."""
    state: dict = {"payload": None}
    _patch_cold_start(monkeypatch, state)
    signals: list[int] = []
    monkeypatch.setattr(basalt_mod, "_signal_group", lambda sig: signals.append(sig))
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 0.05)

    async def slow_probe(deadline):
        await asyncio.sleep(1.0)
        return "qwen4-35b-a3b", True

    monkeypatch.setattr(basalt_mod, "_probe_loaded_model", slow_probe)

    started = basalt_mod.time.monotonic()
    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")
    elapsed = basalt_mod.time.monotonic() - started

    assert excinfo.value.code == basalt_mod.CODE_NOT_READY
    assert elapsed < 0.5, "the initial probe cannot run past the deadline"
    assert signals == [signal.SIGTERM], "the spawned tree was drained"
    assert basalt_mod._owns_engine is False
    assert basalt_mod._process is None


async def test_a_cold_start_initial_probe_after_the_deadline_is_refused(
    monkeypatch,
):
    """Even the matching model is not success when reported after the budget."""
    state: dict = {"payload": None}
    _patch_cold_start(monkeypatch, state)
    clock = _FakeClock()
    monkeypatch.setattr(basalt_mod, "time", clock)
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 240.0)
    signals: list[int] = []
    monkeypatch.setattr(basalt_mod, "_signal_group", lambda sig: signals.append(sig))
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)

    async def late_probe(deadline):
        clock.now += 241.0
        return "qwen4-35b-a3b", True

    monkeypatch.setattr(basalt_mod, "_probe_loaded_model", late_probe)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert excinfo.value.code == basalt_mod.CODE_NOT_READY
    assert "only after" in str(excinfo.value)
    assert signals == [signal.SIGTERM], "the spawned tree was drained"
    assert basalt_mod._owns_engine is False
    assert basalt_mod._process is None


async def test_a_warm_initial_probe_is_bounded_by_the_ready_timeout(monkeypatch):
    """The warm loaded-model probe must not run past the wake budget."""
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 0.05)

    async def slow_probe(deadline):
        await asyncio.sleep(1.0)
        return "qwen4-35b-a3b", True

    monkeypatch.setattr(basalt_mod, "_probe_loaded_model", slow_probe)

    started = basalt_mod.time.monotonic()
    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")
    elapsed = basalt_mod.time.monotonic() - started

    assert excinfo.value.code == basalt_mod.CODE_NOT_READY
    assert elapsed < 0.5, "the warm initial probe cannot run past the deadline"
    assert state["loads"] == [], "no load may be attempted after a timed-out probe"


async def test_a_concurrent_ensure_fails_fast_with_a_typed_busy_answer(
    monkeypatch,
):
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    clock = _FakeClock()
    monkeypatch.setattr(basalt_mod, "time", clock)
    # A fresh lock: the module-level one is bound to whichever loop first made it wait,
    # and pytest-asyncio hands every test a new loop.
    monkeypatch.setattr(basalt_mod, "_lock", asyncio.Lock())
    lock = basalt_mod._lock
    real_acquire = lock.acquire
    lock_acquires: list[int] = []

    async def spy_acquire():
        lock_acquires.append(1)
        return await real_acquire()

    monkeypatch.setattr(lock, "acquire", spy_acquire)
    load_started = asyncio.Event()
    release_load = asyncio.Event()

    async def slow_load(model, timeout):
        state["loads"].append((model, timeout))
        load_started.set()
        await release_load.wait()
        for entry in state["payload"]["data"]:
            entry["status"] = {
                "value": "loaded" if entry["id"] == model else "unloaded"
            }

    monkeypatch.setattr(basalt_mod, "_engine_load", slow_load)
    first = asyncio.create_task(
        basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")
    )
    try:
        await asyncio.wait_for(load_started.wait(), timeout=1.0)
        assert lock.locked() is True
        assert len(lock_acquires) == 1
        loop = asyncio.get_running_loop()
        started = loop.time()
        # caretaker#90 replaced #92's fail-fast with one admission budget: a request
        # that may not queue at all (``wait_budget=0``) is the same contract, and the
        # answer is the one typed busy shape every surface uses.
        with pytest.raises(LifecycleBusyError) as excinfo:
            await asyncio.wait_for(
                basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=0), timeout=0.5
            )
        elapsed = loop.time() - started

        assert "basalt lifecycle lock" in str(excinfo.value)
        assert elapsed < 0.2, "the busy answer must not wait for the lock"
        assert lock.locked() is True

        release_load.set()
        result = await asyncio.wait_for(first, timeout=1.0)
        assert result["ok"] is True
        assert result["model"] == "qwen4-35b-a3b-abliterated"
        assert lock.locked() is False

        later = await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")
        assert later["ok"] is True
        assert later["model"] == "qwen4-35b-a3b-abliterated"
        # One extra probe acquire came from the refused request: an expired budget
        # decides in one loop turn and then *drains* that probe, so it must not be
        # holding the lock now (the release below would hang if it did).
        assert lock.locked() is False
    finally:
        release_load.set()
        if not first.done():
            first.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await first


async def test_a_zero_wake_budget_on_a_free_lock_is_not_busy(monkeypatch):
    """Budget exhaustion is not contention: fail-fast admission only refuses a held lock."""
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 0.0)

    async def immediate_probe(deadline):
        return "qwen4-35b-a3b", True

    monkeypatch.setattr(basalt_mod, "_probe_loaded_model", immediate_probe)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert excinfo.value.code == basalt_mod.CODE_NOT_READY
    assert state["loads"] == []
    assert basalt_mod._lock.locked() is False


def test_the_basalt_ensure_route_answers_a_busy_lock_as_409(monkeypatch):
    """One busy shape for every surface: 409 lifecycle_busy + Retry-After (caretaker#65)."""

    async def busy(model=None, *, wait_budget=None):
        raise LifecycleBusyError(
            "ensure_basalt was not started: another lifecycle operation holds the "
            "basalt lifecycle lock",
            holder="switch_model model-a",
            wait_budget=wait_budget,
        )

    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    monkeypatch.setattr(basalt_mod, "ensure_basalt", busy)

    response = TestClient(server.app).post(
        "/basalt/ensure",
        headers={"Authorization": "Bearer test-secret"},
        json={"model": "qwen4-35b-a3b"},
    )

    assert response.status_code == 409, response.text
    assert response.headers.get("Retry-After") == "5"
    body = response.json()
    assert body["error"] == "lifecycle_busy"
    assert body["holder"] == "switch_model model-a"
    assert "basalt lifecycle lock" in body["message"]


async def test_two_slow_preflight_probes_do_not_spend_two_budgets(monkeypatch):
    """The allowance is refreshed between probes, so they cannot add up (review 13)."""
    from caretaker import strata as strata_mod

    order: list[str] = []
    _patch_a_start(monkeypatch, order)

    async def slow_serving():
        await asyncio.sleep(5.0)
        return False

    async def slow_strata():
        await asyncio.sleep(5.0)
        return {"up": True}

    async def stop_locked():
        order.append("strata_release")
        return {"ok": True}

    class _HeldLlama:
        def admit_unload(self, *, wait_budget: float | None = None):
            raise LifecycleBusyError(
                "unload was not started: switch_model model-a holds the lifecycle lock",
                holder="switch_model model-a",
                wait_budget=wait_budget,
            )

    monkeypatch.setattr(basalt_mod, "_serving", slow_serving)
    monkeypatch.setattr(basalt_mod, "_manager", lambda: _HeldLlama())
    monkeypatch.setattr(strata_mod, "status_strata", slow_strata)
    monkeypatch.setattr(strata_mod, "_stop_locked", stop_locked)
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 240.0)
    monkeypatch.setattr(basalt_mod, "_lock", asyncio.Lock())

    started = basalt_mod.time.monotonic()
    with pytest.raises(LifecycleBusyError):
        await asyncio.wait_for(
            basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=0.3), timeout=3.0
        )
    elapsed = basalt_mod.time.monotonic() - started

    assert elapsed < 0.8, f"the two probes spent {elapsed:.2f}s of a 0.3s budget"
    assert order == [], "nothing may be stopped, unloaded or started"


async def test_an_inconclusive_readiness_probe_still_answers_busy(monkeypatch):
    """A slow probe with a held llama lock is busy, never basalt_not_ready (review 13)."""
    from caretaker import strata as strata_mod

    order: list[str] = []
    _patch_a_start(monkeypatch, order)

    async def slow_serving():
        await asyncio.sleep(5.0)
        return False

    async def up():
        return {"up": True}

    async def stop_locked():
        order.append("strata_release")
        return {"ok": True}

    class _HeldLlama:
        """A llama lifecycle that holds its lock: ``admit_unload`` refuses at once."""

        def admit_unload(self, *, wait_budget: float | None = None):
            raise LifecycleBusyError(
                "unload was not started: switch_model model-a holds the lifecycle lock",
                holder="switch_model model-a",
                wait_budget=wait_budget,
            )

    monkeypatch.setattr(basalt_mod, "_serving", slow_serving)
    monkeypatch.setattr(basalt_mod, "_manager", lambda: _HeldLlama())
    monkeypatch.setattr(strata_mod, "status_strata", up)
    monkeypatch.setattr(strata_mod, "_stop_locked", stop_locked)
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 240.0)
    monkeypatch.setattr(basalt_mod, "_lock", asyncio.Lock())

    with pytest.raises(LifecycleBusyError) as caught:
        await asyncio.wait_for(
            basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=0.2), timeout=3.0
        )

    assert caught.value.holder == "switch_model model-a"
    assert order == [], "the refusal must not stop or start anything"


async def test_a_served_ensure_never_takes_the_llama_reservation(monkeypatch):
    """The idempotent answer must not queue on the llama lock either (review 17)."""
    from caretaker import strata as strata_mod

    state = await _owned_serving_engine(monkeypatch, [("qwen4-35b-a3b", "loaded")])
    monkeypatch.setattr(basalt_mod, "_lock", asyncio.Lock())
    admissions: list[float | None] = []

    class _Recorder:
        def admit_unload(self, *, wait_budget: float | None = None):
            admissions.append(wait_budget)
            raise AssertionError("a served ensure must not reserve the llama unload")

    async def down():
        return {"up": False}

    async def stop_locked():
        raise AssertionError("a served ensure must not stop Strata")

    monkeypatch.setattr(basalt_mod, "_manager", lambda: _Recorder())
    monkeypatch.setattr(strata_mod, "status_strata", down)
    monkeypatch.setattr(strata_mod, "_stop_locked", stop_locked)
    monkeypatch.setattr(strata_mod, "_lifecycle_lock", asyncio.Lock())

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=0)

    assert result["ok"] is True
    assert result["model"] == "qwen4-35b-a3b"
    assert admissions == [], admissions
    assert state["loads"] == []


async def test_the_eviction_entry_point_accepts_a_missing_deadline(monkeypatch):
    """A caller with a budget and no wake deadline must not raise TypeError.

    The re-check combined both bounds with ``min(deadline, ...)``, so the documented
    default (``deadline=None``) crashed as soon as a finite allowance was left; only
    ``ensure_basalt`` always passing a float kept it hidden (review 16).
    """
    from caretaker import strata as strata_mod
    from caretaker.manager_llamacpp import AdmissionBudget

    _patch_manager_admission(monkeypatch)
    probes: list[int] = []
    stops: list[int] = []

    async def serving():
        probes.append(1)
        return False

    async def up():
        return {"up": True}

    async def stop_locked():
        stops.append(1)
        return {"ok": True}

    monkeypatch.setattr(basalt_mod, "_serving", serving)
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)
    monkeypatch.setattr(basalt_mod, "_port_answers", lambda *a, **k: asyncio.sleep(0, result=False))
    monkeypatch.setattr(strata_mod, "status_strata", up)
    monkeypatch.setattr(strata_mod, "_stop_locked", stop_locked)
    monkeypatch.setattr(strata_mod, "_lifecycle_lock", asyncio.Lock())
    monkeypatch.setattr(basalt_mod, "_lock", asyncio.Lock())

    async with basalt_mod._evicted_for_start(
        AdmissionBudget(1.0, operation="x")
    ) as unload:
        # The preflight and the in-lock re-check both probed; the reservation and the
        # stop happened, so the yield is the real llama unload callable.
        assert len(probes) == 2
        assert stops == [1]
        assert unload is not None


async def test_a_zero_budget_does_not_refuse_our_own_serving_tree(monkeypatch):
    """``wait_budget=0`` must not turn a served model into basalt_start_conflict.

    With a spent allowance the preflight cannot probe, so the readiness re-check is
    skipped and the owned-tree refusal would fire for a tree that is serving exactly
    the requested model (review 15). The refusal probes it under the wake deadline
    instead.
    """
    from caretaker import strata as strata_mod

    state = await _owned_serving_engine(
        monkeypatch,
        [("qwen4-35b-a3b", "loaded")],
    )
    monkeypatch.setattr(basalt_mod, "_lock", asyncio.Lock())
    # A spent allowance makes the preflight inconclusive, so the eviction branch is
    # entered: its admissions and its stop must not reach a real manager or adapter.
    _patch_manager_admission(monkeypatch)
    stopped: list[int] = []

    async def down():
        return {"up": False}

    async def stop_locked():
        stopped.append(1)
        return {"ok": True}

    monkeypatch.setattr(strata_mod, "status_strata", down)
    monkeypatch.setattr(strata_mod, "_stop_locked", stop_locked)
    monkeypatch.setattr(strata_mod, "_lifecycle_lock", asyncio.Lock())

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=0)

    assert result["ok"] is True
    assert result["model"] == "qwen4-35b-a3b"
    assert state["loads"] == [], "a served model must not be reloaded"
    # The served answer must cost nothing: no Strata stop, no llama reservation — the
    # latter would answer 409 against a busy lifecycle for a request that is a no-op
    # (review 17).
    assert stopped == [], "a served model must not evict Strata"

    # The same tree, once it is no longer serving, is still refused as a conflict.
    async def down():
        return False

    monkeypatch.setattr(basalt_mod, "_serving", down)
    with pytest.raises(basalt_mod.BasaltLifecycleError) as caught:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=0)

    assert caught.value.code == basalt_mod.CODE_START_CONFLICT


async def test_a_cold_start_reserves_strata_even_when_it_reports_down(monkeypatch):
    """A Strata that says "up: false" may still be loading, so reserve it anyway.

    Without the reservation this request queues only on basalt's own lock and can
    start on the same two cards while Strata is still allocating them (review 14).
    """
    from caretaker import strata as strata_mod

    order: list[str] = []
    _patch_a_start(monkeypatch, order)
    reservations: list[float | None] = []
    real_admission = strata_mod.admit_release

    @contextlib.asynccontextmanager
    async def spy_admission(wait_budget=None):
        reservations.append(wait_budget)
        async with real_admission(wait_budget) as release:
            yield release

    async def down():
        return {"up": False}

    async def stop_locked():
        order.append("strata_release")
        return {"ok": True}

    monkeypatch.setattr(strata_mod, "admit_release", spy_admission)
    monkeypatch.setattr(strata_mod, "status_strata", down)
    monkeypatch.setattr(strata_mod, "_stop_locked", stop_locked)
    monkeypatch.setattr(strata_mod, "_lifecycle_lock", asyncio.Lock())

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=60)

    assert result["ok"] is True
    assert len(reservations) == 1, "the Strata reservation must be taken on a cold start"
    assert reservations[0] is not None and 0 < reservations[0] <= 60
    assert "strata_release" not in order, "nothing was up, so nothing is stopped"
    assert strata_mod._lifecycle_lock.locked() is False


async def test_a_strata_probe_past_the_wake_deadline_is_not_ready(monkeypatch):
    """An expired wake deadline is reported as not-ready, not swallowed as inconclusive."""
    from caretaker import strata as strata_mod

    order: list[str] = []
    _patch_a_start(monkeypatch, order)

    async def slow_strata():
        await asyncio.sleep(1.0)
        return {"up": True}

    monkeypatch.setattr(strata_mod, "status_strata", slow_strata)
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 0.1)

    started = basalt_mod.time.monotonic()
    with pytest.raises(basalt_mod.BasaltLifecycleError) as caught:
        await asyncio.wait_for(basalt_mod.ensure_basalt("qwen4-35b-a3b"), timeout=3.0)
    elapsed = basalt_mod.time.monotonic() - started

    assert caught.value.code == basalt_mod.CODE_NOT_READY
    assert "wake deadline" in str(caught.value)
    assert elapsed < 0.8, f"the probe was not bounded by the deadline ({elapsed:.2f}s)"
    assert order == []


async def test_a_spent_wake_budget_leaves_strata_serving(monkeypatch):
    """The clock is checked after admission and before the only destructive step.

    The orphan path is the one where nothing else would catch it: the port refusal is
    deferred for our own orphan, so without this check the Strata stop runs and the
    request then dies on its own deadline with the other engine already gone
    (review 14).
    """
    from caretaker import strata as strata_mod

    order: list[str] = []
    _patch_a_start(monkeypatch, order)

    async def up():
        return {"up": True}

    async def stop_locked():
        order.append("strata_release")
        return {"ok": True}

    monkeypatch.setattr(strata_mod, "status_strata", up)
    monkeypatch.setattr(strata_mod, "_stop_locked", stop_locked)
    monkeypatch.setattr(strata_mod, "_lifecycle_lock", asyncio.Lock())
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 0.1)
    # An owned launcher that exited: its group survives, so the orphan cleanup (and the
    # deferred port refusal) are in play.
    dead = _FakeProcess(exits=True)
    dead.returncode = 1
    monkeypatch.setattr(basalt_mod, "_process", dead)
    monkeypatch.setattr(basalt_mod, "_pgid", 4242)
    monkeypatch.setattr(basalt_mod, "_owns_engine", True)
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: True)

    async def hold_briefly():
        # Spend the wake deadline while the request waits for the module lock.
        await basalt_mod._lock.acquire()
        await asyncio.sleep(0.25)
        basalt_mod._lock.release()

    holder = asyncio.create_task(hold_briefly())
    await asyncio.sleep(0.02)
    try:
        with pytest.raises(basalt_mod.BasaltLifecycleError) as caught:
            await asyncio.wait_for(
                basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=1.0), timeout=3.0
            )
    finally:
        await holder

    assert caught.value.code == basalt_mod.CODE_NOT_READY
    assert order == [], "Strata was stopped for a start that could no longer happen"
    assert strata_mod._lifecycle_lock.locked() is False
    assert basalt_mod._lock.locked() is False


async def test_a_slow_readiness_probe_cannot_delay_the_busy_answer(monkeypatch):
    """A held lock must be answered from the budget, not after a slow /v1/models.

    The Strata preflight only decides which reservations to take, so its probe is
    bounded by the admission budget — with a readiness deadline of 240 s and a slow
    engine the caller would otherwise wait far past its own 5 s timeout and never see
    ``lifecycle_busy`` (review 12).
    """
    order: list[str] = []
    _patch_a_start(monkeypatch, order)
    probes: list[str] = []

    async def slow_serving():
        probes.append("serving")
        await asyncio.sleep(30.0)
        return True

    async def up():
        return {"up": True}

    from caretaker import strata as strata_mod

    monkeypatch.setattr(basalt_mod, "_serving", slow_serving)
    monkeypatch.setattr(strata_mod, "status_strata", up)
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 240.0)
    monkeypatch.setattr(basalt_mod, "_lock", asyncio.Lock())

    await basalt_mod._lock.acquire()  # another ensure is switching right now
    try:
        started = basalt_mod.time.monotonic()
        with pytest.raises(LifecycleBusyError):
            await asyncio.wait_for(
                basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=0.2),
                timeout=3.0,
            )
        elapsed = basalt_mod.time.monotonic() - started
    finally:
        basalt_mod._lock.release()

    assert elapsed < 1.0, f"the busy answer waited {elapsed:.2f}s on the readiness probe"
    assert probes == [], "the readiness probe must be skipped while the lock is held"
    assert order == [], "nothing may be stopped, unloaded or started"


async def test_a_held_module_lock_answers_the_typed_busy_without_touching_anything(
    monkeypatch,
):
    """A held module lock is one more admission: bounded, typed, and non-destructive.

    #92 refused before its preflight; #90 deliberately runs the Strata admission
    first to keep the Strata → Basalt → llama lock order, and charges the module lock
    to the same budget — so what must hold is that the answer is still the typed busy
    and that nothing was stopped, unloaded or spawned.
    """
    order: list[str] = []
    _patch_a_start(monkeypatch, order)
    _strata(monkeypatch, order)
    monkeypatch.setattr(basalt_mod, "_lock", asyncio.Lock())

    await basalt_mod._lock.acquire()
    try:
        started = basalt_mod.time.monotonic()
        with pytest.raises(LifecycleBusyError) as excinfo:
            await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=0)
        elapsed = basalt_mod.time.monotonic() - started
    finally:
        basalt_mod._lock.release()

    assert "basalt lifecycle lock" in str(excinfo.value)
    assert elapsed < 0.5, "the busy answer must not wait for the lock"
    assert order == [], "nothing may be stopped, unloaded or started for a busy answer"
    assert basalt_mod._process is None


async def test_cold_readiness_is_bounded_by_what_preparation_left(monkeypatch):
    """The readiness wait gets the remaining shared deadline, not a fresh budget."""
    state: dict = {"payload": None}
    _patch_cold_start(monkeypatch, state)
    clock = _FakeClock()
    monkeypatch.setattr(basalt_mod, "time", clock)
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 10.0)
    signals: list[int] = []
    monkeypatch.setattr(basalt_mod, "_signal_group", lambda sig: signals.append(sig))
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    waited: list[float | None] = []

    async def slow_prep(*args, **kwargs):
        clock.now += 6.0

    async def capture_wait(timeout=None):
        waited.append(timeout)
        return False

    monkeypatch.setattr(basalt_mod, "_unload_llama", slow_prep)
    monkeypatch.setattr(basalt_mod, "_wait_until_ready", capture_wait)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert excinfo.value.code == basalt_mod.CODE_NOT_READY
    assert waited == [pytest.approx(4.0, abs=0.05)]
    assert "within 10s" in str(excinfo.value)
    assert signals == [signal.SIGTERM], "the spawned tree was drained"
    assert basalt_mod._owns_engine is False
    assert basalt_mod._process is None


async def test_wait_until_ready_stays_inside_its_remaining_budget(monkeypatch):
    """A slow readiness probe and the poll sleep are both bounded by the timeout."""
    calls: list[int] = []

    async def slow_serving():
        calls.append(1)
        await asyncio.sleep(1.0)
        return True

    monkeypatch.setattr(basalt_mod, "_serving", slow_serving)

    started = basalt_mod.time.monotonic()
    ready = await basalt_mod._wait_until_ready(0.05)
    elapsed = basalt_mod.time.monotonic() - started

    assert ready is False
    assert elapsed < 0.3, "readiness cannot outlive the remaining budget"
    assert calls == [1]


async def test_a_held_strata_lock_is_bounded_by_the_admission_budget(monkeypatch):
    """A busy Strata lock is one more admission: typed busy, nothing stopped (caretaker#65)."""
    from caretaker import strata as strata_mod

    order: list[str] = []
    _patch_a_start(monkeypatch, order)

    async def up():
        return {"up": True}

    async def stop_locked():
        order.append("strata_release")
        return {"ok": True}

    # The real ``admit_release`` runs here: this pin is that the *reservation* is what
    # a busy Strata lock refuses on, before anything is stopped.
    monkeypatch.setattr(strata_mod, "status_strata", up)
    monkeypatch.setattr(strata_mod, "_stop_locked", stop_locked)
    # A fresh lock: the module-level one is bound to whichever loop first made it wait.
    monkeypatch.setattr(strata_mod, "_lifecycle_lock", asyncio.Lock())

    await strata_mod._lifecycle_lock.acquire()
    try:
        started = basalt_mod.time.monotonic()
        with pytest.raises(LifecycleBusyError):
            await asyncio.wait_for(
                basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=0), timeout=1.0
            )
        elapsed = basalt_mod.time.monotonic() - started
    finally:
        strata_mod._lifecycle_lock.release()

    assert elapsed < 0.5, "wait_budget=0 must decide in one turn"
    assert order == [], "the blocked ensure must not stop or start anything"
    assert basalt_mod._lock.locked() is False

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=60)
    assert result["ok"] is True
    # The llama reservation precedes the stop by design (caretaker#65 review 5), so the
    # full order is the evidence: admit llama, stop Strata, then start.
    assert order == ["llama_admit", "strata_release", "start"], order


async def test_a_strata_stop_once_started_is_not_cancelled_midway(monkeypatch):
    """Once the destructive Strata stop begins, cancellation waits for it to finish."""
    from caretaker import strata as strata_mod

    order: list[str] = []
    _patch_a_start(monkeypatch, order)
    stop_started = asyncio.Event()
    release_stop = asyncio.Event()

    async def up():
        return {"up": True}

    async def slow_stop():
        stop_started.set()
        await release_stop.wait()
        order.append("strata_release")
        return {"ok": True}

    monkeypatch.setattr(strata_mod, "status_strata", up)
    monkeypatch.setattr(strata_mod, "_stop_locked", slow_stop)

    task = asyncio.create_task(
        basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=60)
    )
    try:
        await asyncio.wait_for(stop_started.wait(), timeout=1.0)
        task.cancel()
        await asyncio.sleep(0.02)
        assert task.done() is False, "the stop must finish before cancellation propagates"
        assert strata_mod._lifecycle_lock.locked() is True
        # #90 holds the module lock across the stop (the reservation is taken under it),
        # so the assertion is the mirror of #92's: the lock is still held, not released.
        assert basalt_mod._lock.locked() is True
    finally:
        release_stop.set()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert order == ["llama_admit", "strata_release"]
    assert strata_mod._lifecycle_lock.locked() is False
    assert basalt_mod._lock.locked() is False


async def test_the_in_lock_readiness_probe_is_bounded_by_the_remaining_deadline(
    monkeypatch,
):
    """A stalled /v1/models in the lock answers basalt_not_ready, not conflict."""
    from caretaker import strata as strata_mod

    state: dict = {"payload": None}
    _patch_cold_start(monkeypatch, state)
    calls: list[int] = []

    async def serving():
        calls.append(1)
        if len(calls) == 1:
            return False
        await asyncio.sleep(1.0)
        return False

    async def status_strata():
        return {"up": False}

    monkeypatch.setattr(basalt_mod, "_serving", serving)
    monkeypatch.setattr(strata_mod, "status_strata", status_strata)
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 0.1)

    started = basalt_mod.time.monotonic()
    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")
    elapsed = basalt_mod.time.monotonic() - started

    assert excinfo.value.code == basalt_mod.CODE_NOT_READY
    assert elapsed < 0.5
    assert len(calls) == 2, "preflight passed; the in-lock probe was bounded"
    assert state.get("spawned") is not True
    assert basalt_mod._process is None
    assert basalt_mod._lock.locked() is False


async def test_the_in_lock_port_probe_is_bounded_by_the_remaining_deadline(
    monkeypatch,
):
    """A stalled port probe is bounded and reported as not ready, not foreign."""
    from caretaker import strata as strata_mod

    state: dict = {"payload": None}
    _patch_cold_start(monkeypatch, state)

    async def no_serving():
        return False

    async def slow_port_answers():
        await asyncio.sleep(1.0)
        return True

    async def status_strata():
        return {"up": False}

    monkeypatch.setattr(basalt_mod, "_serving", no_serving)
    monkeypatch.setattr(basalt_mod, "_port_answers", slow_port_answers)
    monkeypatch.setattr(strata_mod, "status_strata", status_strata)
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 0.1)

    started = basalt_mod.time.monotonic()
    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")
    elapsed = basalt_mod.time.monotonic() - started

    assert excinfo.value.code == basalt_mod.CODE_NOT_READY
    assert elapsed < 0.5
    assert state.get("spawned") is not True
    assert basalt_mod._process is None
    assert basalt_mod._lock.locked() is False


@pytest.mark.parametrize("consumer", ["unload", "launch_probe"])
async def test_an_exhausted_budget_is_refused_before_spawning_basalt(
    monkeypatch, consumer
):
    """Preparation that spends the budget refuses typed, without a spawn or stop."""
    from caretaker import strata as strata_mod

    state: dict = {"payload": None}
    _patch_cold_start(monkeypatch, state)
    clock = _FakeClock()
    monkeypatch.setattr(basalt_mod, "time", clock)
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 10.0)
    stops: list[str] = []
    signals: list[int] = []

    async def prepare(*args, **kwargs):
        if consumer == "unload":
            clock.now += 10.0

    async def launch_identity():
        if consumer == "launch_probe":
            clock.now += 10.0
        return "v0.7.2"

    async def fake_stop(reason: str) -> bool:
        stops.append(reason)
        return True

    async def status_strata():
        return {"up": False}

    monkeypatch.setattr(basalt_mod, "_unload_llama", prepare)
    monkeypatch.setattr(basalt_mod, "_launch_identity", launch_identity)
    monkeypatch.setattr(basalt_mod, "_stop_tree", fake_stop)
    monkeypatch.setattr(basalt_mod, "_signal_group", lambda sig: signals.append(sig))
    monkeypatch.setattr(strata_mod, "status_strata", status_strata)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert excinfo.value.code == basalt_mod.CODE_NOT_READY
    assert "before the spawn" in str(excinfo.value)
    assert state.get("spawned") is not True
    assert basalt_mod._process is None
    assert basalt_mod._owns_engine is False
    assert basalt_mod._lock.locked() is False
    assert stops == []
    assert signals == []


async def test_cancellation_wins_when_the_shielded_strata_stop_fails(
    monkeypatch, caplog
):
    """A failed shielded stop must not let a cancelled ensure continue to start."""
    from caretaker import strata as strata_mod

    caplog.set_level(logging.ERROR, logger="caretaker.basalt")
    order: list[str] = []
    _patch_a_start(monkeypatch, order)
    stop_started = asyncio.Event()
    release_stop = asyncio.Event()

    async def up():
        return {"up": True}

    async def failing_stop():
        stop_started.set()
        await release_stop.wait()
        raise strata_mod.StrataLifecycleError(
            "strata did not stop: its group survived",
            code=strata_mod.CODE_STOP_FAILED,
        )

    async def fail_unload(*args, **kwargs):
        order.append("llama_unload")

    monkeypatch.setattr(strata_mod, "status_strata", up)
    monkeypatch.setattr(strata_mod, "_stop_locked", failing_stop)
    monkeypatch.setattr(basalt_mod, "_unload_llama", fail_unload)

    task = asyncio.create_task(
        basalt_mod.ensure_basalt("qwen4-35b-a3b", wait_budget=60)
    )
    try:
        await asyncio.wait_for(stop_started.wait(), timeout=1.0)
        task.cancel()
        await asyncio.sleep(0.02)
        assert task.done() is False, "the stop must finish before cancellation propagates"
        assert strata_mod._lifecycle_lock.locked() is True
        # #90 holds the module lock across the stop; the reservation lives under it.
        assert basalt_mod._lock.locked() is True
    finally:
        release_stop.set()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert "shielded cleanup failed" in caplog.text
    assert "strata did not stop" in caplog.text
    assert order == ["llama_admit"], (
        "the cancelled ensure must not unload llama or start basalt"
    )
    assert basalt_mod._process is None
    assert basalt_mod._owns_engine is False
    assert basalt_mod._lock.locked() is False
    assert strata_mod._lifecycle_lock.locked() is False


@pytest.mark.parametrize(
    "final_payload",
    [None, _multi_payload([("qwen4-35b-a3b", "unloaded")])],
    ids=["unreachable", "unloaded"],
)
async def test_a_warm_ensure_refuses_when_the_final_probe_lost_readiness(
    monkeypatch, final_payload
):
    """The readiness gate passing must not hide a final probe that says down."""
    state = await _owned_serving_engine(
        monkeypatch,
        [("qwen4-35b-a3b", "loaded")],
    )
    calls = 0

    async def payloads():
        nonlocal calls
        calls += 1
        if calls <= 2:
            return state["payload"]
        return final_payload

    monkeypatch.setattr(basalt_mod, "_models_payload", payloads)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt()

    assert excinfo.value.code == basalt_mod.CODE_NOT_READY
    assert "final model probe" in str(excinfo.value)
    assert calls >= 3, "the final probe observed the lost readiness"
    assert state["loads"] == []
    assert basalt_mod._ready is False


@pytest.mark.parametrize(
    "final_payload",
    [None, _multi_payload([("qwen4-35b-a3b", "unloaded")])],
    ids=["unreachable", "unloaded"],
)
async def test_a_cold_start_refuses_and_drains_when_the_final_probe_lost_readiness(
    monkeypatch, final_payload
):
    """Cold-start validation failures take the existing cleanup path."""
    state: dict = {"payload": None}
    _patch_cold_start(monkeypatch, state)
    signals: list[int] = []
    monkeypatch.setattr(basalt_mod, "_signal_group", lambda sig: signals.append(sig))
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)

    async def spawn_final_unready(*args, **kwargs):
        state["spawned"] = True
        state["payload"] = final_payload
        return _FakeProcess(exits=True)

    monkeypatch.setattr(
        basalt_mod.asyncio, "create_subprocess_exec", spawn_final_unready
    )

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt()

    assert excinfo.value.code == basalt_mod.CODE_NOT_READY
    assert "final model probe" in str(excinfo.value)
    assert state.get("spawned") is True
    assert signals == [signal.SIGTERM], "the spawned tree was drained"
    assert basalt_mod._owns_engine is False
    assert basalt_mod._process is None
    assert basalt_mod._ready is False


async def test_a_warm_ready_listing_without_a_model_id_still_returns_ok(monkeypatch):
    """A ready listing that cannot name the model is ready, not a failure."""
    state = await _owned_serving_engine(
        monkeypatch,
        [("qwen4-35b-a3b", "loaded")],
    )
    state["payload"] = {
        "object": "list",
        "data": [{"object": "model", "status": {"value": "loaded"}}],
    }

    async def health_without_model():
        return {"status": "ok", "loaded": False}

    monkeypatch.setattr(basalt_mod, "_health_payload", health_without_model)

    result = await basalt_mod.ensure_basalt()

    assert result["ok"] is True
    assert result["ready"] is True
    assert result["model"] is None
    assert state["loads"] == []


async def test_a_cold_ready_listing_without_a_model_id_still_returns_ok(monkeypatch):
    """The cold-start final probe accepts a ready listing with no model id."""
    state: dict = {"payload": None}
    _patch_cold_start(monkeypatch, state)

    async def spawn_no_id(*args, **kwargs):
        state["spawned"] = True
        state["payload"] = {
            "object": "list",
            "data": [{"object": "model", "status": {"value": "loaded"}}],
        }
        return _FakeProcess(exits=True)

    monkeypatch.setattr(basalt_mod.asyncio, "create_subprocess_exec", spawn_no_id)

    async def health_without_model():
        return {"status": "ok", "loaded": False}

    monkeypatch.setattr(basalt_mod, "_health_payload", health_without_model)

    result = await basalt_mod.ensure_basalt()

    assert result["ok"] is True
    assert result["ready"] is True
    assert result["model"] is None


async def test_a_warm_same_model_ready_listing_without_id_uses_health_without_reload(
    monkeypatch,
):
    """A ready listing without an id resolves through /health; no reload."""
    state = await _owned_serving_engine(
        monkeypatch,
        [("qwen4-35b-a3b", "loaded")],
    )
    state["payload"] = {
        "object": "list",
        "data": [{"object": "model", "status": {"value": "loaded"}}],
    }

    async def health():
        return {"status": "ok", "loaded": True, "model": "qwen4-35b-a3b"}

    async def redundant_load(model, timeout):
        state["loads"].append((model, timeout))
        raise AssertionError("the already-loaded model must not be reloaded")

    monkeypatch.setattr(basalt_mod, "_health_payload", health)
    monkeypatch.setattr(basalt_mod, "_engine_load", redundant_load)

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert result["ok"] is True
    assert result["ready"] is True
    assert result["model"] == "qwen4-35b-a3b"
    assert state["loads"] == []


async def test_a_cold_same_model_ready_listing_without_id_uses_health_without_reload(
    monkeypatch,
):
    """Cold start treats the /health-identified default as already requested."""
    state: dict = {"payload": None}
    _patch_cold_start(monkeypatch, state)
    monkeypatch.setattr(basalt_mod, "_signal_group", lambda sig: None)
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)

    async def spawn_no_id(*args, **kwargs):
        state["spawned"] = True
        state["payload"] = {
            "object": "list",
            "data": [{"object": "model", "status": {"value": "loaded"}}],
        }
        return _FakeProcess(exits=True)

    async def health():
        return {"status": "ok", "loaded": True, "model": "qwen4-35b-a3b"}

    async def redundant_load(model, timeout):
        state["loads"] = [(model, timeout)]
        raise AssertionError("the already-loaded model must not be reloaded")

    monkeypatch.setattr(basalt_mod.asyncio, "create_subprocess_exec", spawn_no_id)
    monkeypatch.setattr(basalt_mod, "_health_payload", health)
    monkeypatch.setattr(basalt_mod, "_engine_load", redundant_load)

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert result["ok"] is True
    assert result["model"] == "qwen4-35b-a3b"
    assert state.get("loads", []) == []


async def test_a_slow_health_probe_on_the_final_model_probe_is_bounded(monkeypatch):
    """A stalled /health fallback cannot outlive the final probe deadline."""
    state = await _owned_serving_engine(
        monkeypatch,
        [("qwen4-35b-a3b", "loaded")],
    )
    state["payload"] = {
        "object": "list",
        "data": [{"object": "model", "status": {"value": "loaded"}}],
    }

    async def slow_health():
        await asyncio.sleep(1.0)
        return {"status": "ok", "loaded": True, "model": "qwen4-35b-a3b"}

    async def redundant_load(model, timeout):
        state["loads"].append((model, timeout))
        raise AssertionError("must not reload after a bounded health probe")

    monkeypatch.setattr(basalt_mod, "_health_payload", slow_health)
    monkeypatch.setattr(basalt_mod, "_engine_load", redundant_load)
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 0.05)

    started = basalt_mod.time.monotonic()
    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")
    elapsed = basalt_mod.time.monotonic() - started

    assert excinfo.value.code == basalt_mod.CODE_NOT_READY
    assert elapsed < 0.5
    assert state["loads"] == []
    assert basalt_mod._ready is False


async def test_a_cold_slow_health_probe_is_bounded_and_drains_the_tree(monkeypatch):
    """A stalled /health fallback on cold start is bounded and drains the tree."""
    state: dict = {"payload": None}
    _patch_cold_start(monkeypatch, state)
    signals: list[int] = []
    monkeypatch.setattr(basalt_mod, "_signal_group", lambda sig: signals.append(sig))
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)

    async def spawn_no_id(*args, **kwargs):
        state["spawned"] = True
        state["payload"] = {
            "object": "list",
            "data": [{"object": "model", "status": {"value": "loaded"}}],
        }
        return _FakeProcess(exits=True)

    async def slow_health():
        await asyncio.sleep(1.0)
        return {"status": "ok", "loaded": True, "model": "qwen4-35b-a3b"}

    async def redundant_load(model, timeout):
        state["loads"] = [(model, timeout)]
        raise AssertionError("must not reload after a bounded health probe")

    monkeypatch.setattr(basalt_mod.asyncio, "create_subprocess_exec", spawn_no_id)
    monkeypatch.setattr(basalt_mod, "_health_payload", slow_health)
    monkeypatch.setattr(basalt_mod, "_engine_load", redundant_load)
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 0.05)

    started = basalt_mod.time.monotonic()
    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")
    elapsed = basalt_mod.time.monotonic() - started

    assert excinfo.value.code == basalt_mod.CODE_NOT_READY
    assert elapsed < 0.5
    assert state.get("spawned") is True
    assert signals == [signal.SIGTERM], "the spawned tree was drained"
    assert basalt_mod._owns_engine is False
    assert basalt_mod._process is None
    assert state.get("loads", []) == []


# ── issue #94 item 2: validate the alias before the destructive preparation ──
#
# An ensure for an alias the config does not declare used to evict a warm Strata
# engine, unload llama-server and start a tree, only to discover the typo through
# /v1/load and stop the new tree — leaving the host without its previous engine.


async def test_an_unknown_alias_is_refused_before_any_probe_eviction_or_unload(
    monkeypatch,
):
    """A misspelled alias costs no warm Strata engine and no llama process."""
    touched: list[str] = []
    from caretaker import strata as strata_mod

    async def status_strata():
        touched.append("strata_probe")
        return {"up": True}

    @contextlib.asynccontextmanager
    async def admit_release(wait_budget=None):
        touched.append("strata_admit")

        async def _release() -> dict:
            touched.append("strata_release")
            return {"ok": True}

        yield _release

    monkeypatch.setattr(strata_mod, "status_strata", status_strata)
    monkeypatch.setattr(strata_mod, "admit_release", admit_release)

    class _Manager:
        def admit_unload(self, *, wait_budget=None):
            class _Admission:
                async def __aenter__(self):
                    touched.append("llama_admit")

                    async def _unload() -> None:
                        touched.append("llama_unload")

                    return _unload

                async def __aexit__(self, *_exc: object) -> None:
                    return None

            return _Admission()

        async def unload(self, *, wait_budget=None) -> None:
            touched.append("llama_unload")

    monkeypatch.setattr(basalt_mod, "_manager", lambda: _Manager())

    async def probe():
        touched.append("serving_probe")
        return False

    async def spawn(*args, **kwargs):
        touched.append("spawn")
        raise AssertionError("an unknown alias must never spawn a tree")

    async def engine_load(*args, **kwargs):
        touched.append("engine_load")

    async def models_payload():
        touched.append("models_payload")

    monkeypatch.setattr(basalt_mod, "_serving", probe)
    monkeypatch.setattr(basalt_mod, "_port_answers", probe)
    monkeypatch.setattr(basalt_mod, "_models_payload", models_payload)
    monkeypatch.setattr(basalt_mod, "_engine_load", engine_load)
    monkeypatch.setattr(
        basalt_mod, "_validate_launch", lambda: touched.append("validate_launch")
    )
    monkeypatch.setattr(basalt_mod.asyncio, "create_subprocess_exec", spawn)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("no-such-alias")

    assert excinfo.value.code == basalt_mod.CODE_UNKNOWN_MODEL
    assert excinfo.value.code == "basalt_unknown_model"
    assert "no-such-alias" in str(excinfo.value)
    assert "qwen4-35b-a3b" in str(excinfo.value)
    assert touched == [], f"nothing may be touched: {touched}"
    assert basalt_mod._lock.locked() is False
    assert basalt_mod._owns_engine is False
    assert basalt_mod._process is None


async def test_an_unknown_alias_leaves_an_owned_serving_engine_untouched(monkeypatch):
    """The served model stays loaded: no /v1/load, no stop, no restart."""
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 0.05)
    process = basalt_mod._process

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("no-such-alias")

    assert excinfo.value.code == basalt_mod.CODE_UNKNOWN_MODEL
    assert state["loads"] == []
    assert {
        entry["id"]: entry["status"]["value"] for entry in state["payload"]["data"]
    } == {
        "qwen4-35b-a3b": "loaded",
        "qwen4-35b-a3b-abliterated": "unloaded",
    }
    assert basalt_mod._owns_engine is True
    assert basalt_mod._process is process


async def test_a_known_alias_and_its_basalt_suffix_still_ensure_and_switch(monkeypatch):
    """The validated path keeps the pre-existing idempotent and switch behaviour."""
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )

    same = await basalt_mod.ensure_basalt("qwen4-35b-a3b@basalt")
    assert same["ok"] is True
    assert same["model"] == "qwen4-35b-a3b"
    assert state["loads"] == []

    switched = await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated@basalt")
    assert switched["ok"] is True
    assert switched["model"] == "qwen4-35b-a3b-abliterated"
    assert [model for model, _ in state["loads"]] == ["qwen4-35b-a3b-abliterated"]


async def test_an_alias_from_the_config_document_is_accepted(tmp_path, monkeypatch):
    """The config is the source: adding an alias entry makes it requestable."""
    config = _write_config(
        tmp_path / "custom_config.json",
        aliases=("qwen4-35b-a3b",),
        models=[{"alias": "fresh-alias", "model": "fresh-alias.basalt"}],
    )
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", str(config))
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("fresh-alias", "unloaded"),
        ],
    )

    result = await basalt_mod.ensure_basalt("fresh-alias")

    assert result["ok"] is True
    assert result["model"] == "fresh-alias"
    assert [model for model, _ in state["loads"]] == ["fresh-alias"]


async def test_an_alias_absent_from_the_config_document_is_refused(
    tmp_path, monkeypatch
):
    """An alias the config does not declare is refused, even one used elsewhere."""
    config = _write_config(
        tmp_path / "custom_config.json", aliases=("qwen4-35b-a3b",)
    )
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", str(config))
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert excinfo.value.code == basalt_mod.CODE_UNKNOWN_MODEL
    assert "configured aliases: qwen4-35b-a3b" in str(excinfo.value)
    assert state["loads"] == []
    assert basalt_mod._configured_aliases() == {"qwen4-35b-a3b"}


async def test_a_model_on_an_unconfigured_host_stays_basalt_not_configured(
    monkeypatch,
):
    """A missing config keeps its existing typed refusal, before any probe."""
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", "/nonexistent/basalt_config.json")
    touched: list[str] = []

    async def probe():
        touched.append("probe")
        return False

    monkeypatch.setattr(basalt_mod, "_serving", probe)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert excinfo.value.code == basalt_mod.CODE_NOT_CONFIGURED
    assert excinfo.value.code == "basalt_not_configured"
    assert touched == []


def test_configured_aliases_reads_only_non_empty_string_aliases(tmp_path, monkeypatch):
    config = tmp_path / "basalt_config.json"
    config.write_text(
        json.dumps(
            {
                "models": [
                    {"alias": "good-alias", "model": "a.basalt"},
                    {"alias": "  padded  ", "model": "b.basalt"},
                    "not-a-dict",
                    {"model": "no-alias"},
                    {"alias": ""},
                    {"alias": "   "},
                    {"alias": 7},
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", str(config))

    assert basalt_mod._configured_aliases() == {"good-alias", "padded"}

    malformed = tmp_path / "malformed_config.json"
    malformed.write_text(
        json.dumps({"models": {"alias": "not-a-list"}}), encoding="utf-8"
    )
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", str(malformed))
    assert basalt_mod._configured_aliases() == set()


def test_configured_aliases_raises_not_configured_for_a_missing_config(monkeypatch):
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", "/nonexistent/basalt_config.json")

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        basalt_mod._configured_aliases()

    assert excinfo.value.code == basalt_mod.CODE_NOT_CONFIGURED


def test_the_ensure_route_refuses_an_unknown_alias_with_a_typed_503(monkeypatch):
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")

    response = TestClient(server.app).post(
        "/basalt/ensure",
        headers={"Authorization": "Bearer test-secret"},
        json={"model": "no-such-alias"},
    )

    assert response.status_code == 503
    body = response.json()
    assert body["error"] == "basalt_unknown_model"
    assert "no-such-alias" in body["message"]
    assert "qwen4-35b-a3b" in body["message"]


# ── issue #94 item 3: recover an owned router whose every model is unloaded ──
#
# A failed warm ``POST /v1/load`` can leave an owned router alive with every
# ``/v1/models`` entry ``unloaded``. The next ensure must load a model on that
# same router through its own ``POST /v1/load`` — no second spawn, no llama
# unload and no Strata eviction — instead of refusing ``basalt_start_conflict``.
# Only that positively observed state is recoverable.


def _forbid_recovery_destruction(monkeypatch) -> None:
    """Fail the test if a recovery touches llama, Strata or a second spawn."""
    from caretaker import strata as strata_mod

    class _NoManager:
        def __getattr__(self, name):
            raise AssertionError(
                f"recovery must not touch the llama manager ({name})"
            )

    async def no_spawn(*args, **kwargs):
        raise AssertionError("recovery must not spawn a second basalt tree")

    async def no_strata_stop():
        raise AssertionError("recovery must not evict or release Strata")

    monkeypatch.setattr(basalt_mod, "_manager", lambda: _NoManager())
    monkeypatch.setattr(basalt_mod.asyncio, "create_subprocess_exec", no_spawn)
    monkeypatch.setattr(basalt_mod, "_lock", asyncio.Lock())
    monkeypatch.setattr(strata_mod, "_stop_locked", no_strata_stop)
    monkeypatch.setattr(strata_mod, "_lifecycle_lock", asyncio.Lock())


async def test_an_owned_unloaded_router_loads_the_requested_alias_and_reports_ready(
    monkeypatch,
):
    """The issue's recoverable state: warm router, all entries unloaded, ensure(alias)."""
    from caretaker import strata as strata_mod

    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "unloaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    process = basalt_mod._process
    _forbid_recovery_destruction(monkeypatch)

    # A warm Strata engine must survive a recovery on our own router: there is
    # nothing to evict because the router already holds its VRAM.
    async def warm_strata():
        return {"up": True}

    monkeypatch.setattr(strata_mod, "status_strata", warm_strata)
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert result["ok"] is True
    assert result["ready"] is True
    assert result["model"] == "qwen4-35b-a3b-abliterated"
    assert [model for model, _ in state["loads"]] == ["qwen4-35b-a3b-abliterated"]
    assert state["loads"][0][1] > 0
    assert {
        entry["id"]: entry["status"]["value"] for entry in state["payload"]["data"]
    } == {
        "qwen4-35b-a3b": "unloaded",
        "qwen4-35b-a3b-abliterated": "loaded",
    }
    assert basalt_mod._owns_engine is True
    assert basalt_mod._process is process

    snapshot = await basalt_mod.status_basalt()
    assert snapshot["up"] is True
    assert snapshot["ready"] is True
    assert snapshot["owned"] is True
    assert snapshot["model"] == "qwen4-35b-a3b-abliterated"


async def test_a_failed_warm_load_leaves_the_router_owned_and_the_next_ensure_recovers(
    monkeypatch,
):
    """The issue's exact scenario: failed /v1/load leaves all entries unloaded."""
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    process = basalt_mod._process
    attempted: list[str] = []

    async def flaky_load(model, timeout):
        attempted.append(model)
        state["loads"].append((model, timeout))
        if len(attempted) == 1:
            # The router unloaded the old model before its attempt failed, so the
            # tree is still alive and owned but no model is loaded any more.
            for entry in state["payload"]["data"]:
                entry["status"] = {"value": "unloaded"}
            raise basalt_mod.BasaltLifecycleError(
                f"basalt could not load model {model!r}: engine answered HTTP "
                "500 (load failed)",
                code=basalt_mod.CODE_MODEL_LOAD_FAILED,
            )
        for entry in state["payload"]["data"]:
            entry["status"] = {
                "value": "loaded" if entry["id"] == model else "unloaded"
            }

    monkeypatch.setattr(basalt_mod, "_engine_load", flaky_load)
    _forbid_recovery_destruction(monkeypatch)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert excinfo.value.code == basalt_mod.CODE_MODEL_LOAD_FAILED
    assert basalt_mod._owns_engine is True
    assert basalt_mod._process is process
    assert all(
        entry["status"]["value"] == "unloaded"
        for entry in state["payload"]["data"]
    )
    failed_snapshot = await basalt_mod.status_basalt()
    assert failed_snapshot["owned"] is True
    assert failed_snapshot["up"] is True
    assert failed_snapshot["ready"] is False
    assert failed_snapshot["model"] is None

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert result["ok"] is True
    assert result["ready"] is True
    assert result["model"] == "qwen4-35b-a3b-abliterated"
    assert attempted == ["qwen4-35b-a3b-abliterated", "qwen4-35b-a3b-abliterated"]
    assert basalt_mod._owns_engine is True
    assert basalt_mod._process is process
    recovered = await basalt_mod.status_basalt()
    assert recovered["up"] is True
    assert recovered["ready"] is True
    assert recovered["owned"] is True
    assert recovered["model"] == "qwen4-35b-a3b-abliterated"


@pytest.mark.parametrize(
    "models",
    [
        [("qwen4-35b-a3b", "loading")],
        [("qwen4-35b-a3b", "starting")],
        [("qwen4-35b-a3b", "unloaded"), ("qwen4-35b-a3b-abliterated", "loading")],
    ],
    ids=["loading", "starting", "unloaded-and-loading"],
)
async def test_an_owned_router_that_is_loading_or_starting_is_still_refused(
    monkeypatch, models
):
    """E7: only `every entry unloaded` is recoverable; allocating is not."""
    state = await _owned_serving_engine(monkeypatch, models)
    process = basalt_mod._process
    _forbid_recovery_destruction(monkeypatch)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert excinfo.value.code == basalt_mod.CODE_START_CONFLICT
    assert state["loads"] == []
    assert basalt_mod._owns_engine is True
    assert basalt_mod._process is process


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {"object": "list", "data": []},
        {"object": "list", "data": [{"id": "qwen4-35b-a3b", "object": "model"}]},
        _multi_payload(
            [("qwen4-35b-a3b", "unloaded"), ("qwen4-35b-a3b-abliterated", "unreadable")]
        ),
    ],
    ids=["unreachable", "empty-listing", "statusless-entry", "unreadable-entry"],
)
async def test_an_unreachable_or_unreadable_owned_router_is_still_refused(
    monkeypatch, payload
):
    """Without the positive all-unloaded observation, the start conflict stands."""
    state = await _owned_serving_engine(
        monkeypatch, [("qwen4-35b-a3b", "unloaded")]
    )
    state["payload"] = payload
    process = basalt_mod._process
    _forbid_recovery_destruction(monkeypatch)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert excinfo.value.code == basalt_mod.CODE_START_CONFLICT
    assert state["loads"] == []
    assert basalt_mod._owns_engine is True
    assert basalt_mod._process is process


async def test_a_plain_ensure_on_a_recoverable_router_refuses_ambiguous_aliases(
    monkeypatch,
):
    """No requested model and several configured aliases: do not invent a choice."""
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "unloaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    process = basalt_mod._process
    _forbid_recovery_destruction(monkeypatch)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt()

    assert excinfo.value.code == basalt_mod.CODE_START_CONFLICT
    assert "request a model to load" in str(excinfo.value)
    assert "qwen4-35b-a3b" in str(excinfo.value)
    assert state["loads"] == []
    assert basalt_mod._owns_engine is True
    assert basalt_mod._process is process


async def test_a_plain_ensure_recovers_a_router_with_one_configured_alias(
    monkeypatch, tmp_path
):
    """One configured alias is unambiguous: the plain ensure loads that alias."""
    config = _write_config(tmp_path / "single_alias.json", aliases=("only-alias",))
    monkeypatch.setenv("CARETAKER_BASALT_CONFIG", str(config))
    state = await _owned_serving_engine(monkeypatch, [("only-alias", "unloaded")])
    process = basalt_mod._process
    _forbid_recovery_destruction(monkeypatch)

    result = await basalt_mod.ensure_basalt()

    assert result["ok"] is True
    assert result["ready"] is True
    assert result["model"] == "only-alias"
    assert [model for model, _ in state["loads"]] == ["only-alias"]
    assert basalt_mod._owns_engine is True
    assert basalt_mod._process is process


async def test_recovery_with_a_zero_wait_budget_does_not_become_a_conflict(
    monkeypatch,
):
    """A spent admission allowance still recovers: no lock or llama wait is needed."""
    from caretaker import strata as strata_mod

    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "unloaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    process = basalt_mod._process
    _forbid_recovery_destruction(monkeypatch)

    async def down():
        return {"up": False}

    monkeypatch.setattr(strata_mod, "status_strata", down)

    result = await basalt_mod.ensure_basalt(
        "qwen4-35b-a3b-abliterated", wait_budget=0
    )

    assert result["ok"] is True
    assert result["ready"] is True
    assert result["model"] == "qwen4-35b-a3b-abliterated"
    assert [model for model, _ in state["loads"]] == ["qwen4-35b-a3b-abliterated"]
    assert basalt_mod._owns_engine is True
    assert basalt_mod._process is process


async def test_recovery_with_an_exhausted_wake_deadline_refuses_not_ready_untouched(
    monkeypatch,
):
    """An expired ensure deadline refuses honestly before any eviction or load."""
    from caretaker import strata as strata_mod

    state = await _owned_serving_engine(
        monkeypatch, [("qwen4-35b-a3b", "unloaded")]
    )
    process = basalt_mod._process
    _forbid_recovery_destruction(monkeypatch)

    async def warm_strata():
        return {"up": True}

    monkeypatch.setattr(strata_mod, "status_strata", warm_strata)
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)
    monkeypatch.setattr(basalt_mod, "ready_timeout", lambda: 0.0)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert excinfo.value.code == basalt_mod.CODE_NOT_READY
    assert state["loads"] == []
    assert basalt_mod._owns_engine is True
    assert basalt_mod._process is process


# ── issue #94 item 1: revalidate ownership and serving after awaited probes ──
#
# A probe awaits, and a concurrent /basalt/status reconciles an exited tree without
# taking the module lock. When the owned tree exits mid-probe and a replacement
# answers with a loaded listing, the ensure must neither switch that foreign engine
# nor report it as its own ready/owned success.


async def test_a_tree_that_exits_during_the_model_probe_is_not_switched(monkeypatch):
    """A replacement engine's loaded listing must not receive POST /v1/load."""
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    calls = {"n": 0}

    async def models_payload():
        calls["n"] += 1
        if calls["n"] == 3:
            # Call 1 is the eviction preflight and call 2 the body's serving probe;
            # call 3 is the model probe. While it awaits, the owned tree exits and a
            # concurrent status read drops its ownership and KV anchor, and a
            # replacement engine answers with its own loaded listing.
            basalt_mod._process.returncode = 1
            basalt_mod._reconcile_exited_tree()
            return _multi_payload(
                [
                    ("qwen4-35b-a3b", "loaded"),
                    ("qwen4-35b-a3b-abliterated", "unloaded"),
                ]
            )
        return state["payload"]

    monkeypatch.setattr(basalt_mod, "_models_payload", models_payload)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert excinfo.value.code == basalt_mod.CODE_FOREIGN_ENGINE
    assert state["loads"] == [], "a foreign engine must never be switched"
    assert basalt_mod._owns_engine is False
    assert basalt_mod._process is None
    assert basalt_mod._lock.locked() is False


async def test_a_tree_that_exits_during_the_model_probe_never_reports_success(
    monkeypatch,
):
    """A replacement loaded listing must not become ok/ready with owned=False."""
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    calls = {"n": 0}

    async def models_payload():
        calls["n"] += 1
        if calls["n"] == 3:
            basalt_mod._process.returncode = 1
            basalt_mod._reconcile_exited_tree()
            return _multi_payload(
                [
                    ("qwen4-35b-a3b", "loaded"),
                    ("qwen4-35b-a3b-abliterated", "unloaded"),
                ]
            )
        return state["payload"]

    monkeypatch.setattr(basalt_mod, "_models_payload", models_payload)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt()

    assert excinfo.value.code == basalt_mod.CODE_FOREIGN_ENGINE
    assert state["loads"] == []
    assert basalt_mod._owns_engine is False
    assert basalt_mod._process is None
    assert basalt_mod._ready is False


async def test_a_router_that_exits_during_the_recovery_probe_is_not_loaded(
    monkeypatch,
):
    """The all-unloaded verdict must not send /v1/load to a replacement engine."""
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "unloaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    calls = {"n": 0}

    async def models_payload():
        calls["n"] += 1
        if calls["n"] == 4:
            # Calls 1-3 are the eviction preflight, the body's serving probe and the
            # owned-router readiness probe. Call 4 is the recovery listing probe: the
            # owned tree exits while it awaits, a concurrent status reconcile drops its
            # ownership/anchor, and a replacement router answers all-unloaded.
            basalt_mod._process.returncode = 1
            basalt_mod._reconcile_exited_tree()
            return _multi_payload(
                [
                    ("qwen4-35b-a3b", "unloaded"),
                    ("qwen4-35b-a3b-abliterated", "unloaded"),
                ]
            )
        return state["payload"]

    monkeypatch.setattr(basalt_mod, "_models_payload", models_payload)
    _forbid_recovery_destruction(monkeypatch)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert excinfo.value.code == basalt_mod.CODE_FOREIGN_ENGINE
    assert state["loads"] == [], "a replacement router must never be loaded"
    assert basalt_mod._owns_engine is False
    assert basalt_mod._process is None


async def test_a_serving_owned_tree_is_still_answered_with_its_pid_and_ownership(
    monkeypatch,
):
    """Happy-path pin: an owned, live, serving tree keeps its idempotent 200."""
    state = await _owned_serving_engine(monkeypatch, [("qwen4-35b-a3b", "loaded")])
    process = basalt_mod._process

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert result["ok"] is True
    assert result["ready"] is True
    assert result["owned"] is True
    assert result["pid"] == process.pid
    assert result["model"] == "qwen4-35b-a3b"
    assert state["loads"] == []


async def test_a_live_owned_serving_tree_still_switches_and_reports_owned(
    monkeypatch,
):
    """Happy-path pin: a genuine switch still calls /v1/load and reports ownership."""
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    process = basalt_mod._process

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert result["ok"] is True
    assert result["ready"] is True
    assert result["owned"] is True
    assert result["pid"] == process.pid
    assert result["model"] == "qwen4-35b-a3b-abliterated"
    assert [model for model, _ in state["loads"]] == ["qwen4-35b-a3b-abliterated"]


async def test_reassert_owned_tree_accepts_a_live_owned_anchored_tree():
    basalt_mod._owns_engine = True
    basalt_mod._process = _FakeProcess()
    basalt_mod._anchor_seen = True

    basalt_mod._reassert_owned_tree("unit", require_anchor=True)

    assert basalt_mod._owns_engine is True


async def test_reassert_owned_tree_refuses_a_gone_tree_as_foreign(monkeypatch):
    """Launcher exited and group gone: reconcile drops it and the probe is foreign."""
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    dead = _FakeProcess(exits=True)
    dead.returncode = 1
    basalt_mod._process = dead
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True
    basalt_mod._anchor_seen = True

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        basalt_mod._reassert_owned_tree("unit")

    assert excinfo.value.code == basalt_mod.CODE_FOREIGN_ENGINE
    assert basalt_mod._process is None
    assert basalt_mod._owns_engine is False
    assert basalt_mod._anchor_seen is False


async def test_reassert_owned_tree_refuses_a_surviving_orphan_as_start_conflict(
    monkeypatch,
):
    """Our own group still survives: it is not a stranger, but not a live tree either."""
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: True)
    dead = _FakeProcess(exits=True)
    dead.returncode = 1
    basalt_mod._process = dead
    basalt_mod._pgid = 4242
    basalt_mod._owns_engine = True
    basalt_mod._anchor_seen = True

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        basalt_mod._reassert_owned_tree("unit")

    assert excinfo.value.code == basalt_mod.CODE_START_CONFLICT
    assert basalt_mod._process is dead
    assert basalt_mod._owns_engine is True


async def test_reassert_owned_tree_requires_the_kv_anchor_only_when_serving():
    basalt_mod._owns_engine = True
    basalt_mod._process = _FakeProcess()
    basalt_mod._anchor_seen = False
    basalt_mod._tail.clear()

    # Ownership alone is enough before a switch of an alive owned tree.
    basalt_mod._reassert_owned_tree("unit")

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        basalt_mod._reassert_owned_tree("unit", require_anchor=True)

    assert excinfo.value.code == basalt_mod.CODE_START_CONFLICT
    assert "KV anchor" in str(excinfo.value)


def test_serving_evidence_reads_the_kv_anchor_or_a_retained_line():
    basalt_mod._anchor_seen = True
    assert basalt_mod._serving_evidence() is True

    basalt_mod._anchor_seen = False
    basalt_mod._tail.append("[server] kv       0.1GiB cuda1 slots=1x262144")
    assert basalt_mod._serving_evidence() is True

    basalt_mod._tail.clear()
    assert basalt_mod._serving_evidence() is False


async def test_an_owned_unloaded_router_without_an_anchor_still_recovers(
    monkeypatch,
):
    """Recovery is for a not-serving router: a missing KV anchor must not block it.

    An owned, launcher-alive router resting with every model ``unloaded`` may never
    have latched an anchor (an initial warm load that failed, with a cold-start stop
    that also failed, leaves the handle owned). #94 item 3 exists to recover exactly
    that state through ``/v1/load``.
    """
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "unloaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    process = basalt_mod._process
    basalt_mod._anchor_seen = False
    basalt_mod._tail.clear()
    _forbid_recovery_destruction(monkeypatch)

    result = await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert result["ok"] is True
    assert result["ready"] is True
    assert result["owned"] is True
    assert result["pid"] == process.pid
    assert result["model"] == "qwen4-35b-a3b-abliterated"
    assert [model for model, _ in state["loads"]] == ["qwen4-35b-a3b-abliterated"]
    assert basalt_mod._owns_engine is True
    assert basalt_mod._process is process
    assert basalt_mod._anchor_seen is False


async def test_a_live_serving_path_still_requires_the_kv_anchor(monkeypatch):
    """The serving-path anchor gate stays: a live tree without evidence is refused."""
    state = await _owned_serving_engine(monkeypatch, [("qwen4-35b-a3b", "loaded")])
    process = basalt_mod._process
    basalt_mod._anchor_seen = False
    basalt_mod._tail.clear()

    async def serving_without_evidence():
        # A serving answer with no KV evidence is not the full serving predicate.
        return True

    monkeypatch.setattr(basalt_mod, "_serving", serving_without_evidence)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert excinfo.value.code == basalt_mod.CODE_START_CONFLICT
    assert "KV anchor" in str(excinfo.value)
    assert state["loads"] == []
    assert basalt_mod._owns_engine is True
    assert basalt_mod._process is process


async def test_a_tree_that_exits_during_final_confirmation_is_not_ready_not_foreign(
    monkeypatch,
):
    """A dead tree with no confirmed model id is ``basalt_not_ready``, not foreign."""
    state = await _owned_serving_engine(
        monkeypatch,
        [
            ("qwen4-35b-a3b", "loaded"),
            ("qwen4-35b-a3b-abliterated", "unloaded"),
        ],
    )
    monkeypatch.setattr(basalt_mod, "_group_alive", lambda: False)
    calls = {"n": 0}

    async def models_payload():
        calls["n"] += 1
        if calls["n"] == 5:
            # The final confirmation listing is ready without a model id, so the probe
            # falls back to /health. Meanwhile the owned tree exits and is reconciled.
            basalt_mod._process.returncode = 1
            basalt_mod._reconcile_exited_tree()
            return {
                "object": "list",
                "data": [{"object": "model", "status": {"value": "loaded"}}],
            }
        return state["payload"]

    async def health_without_model():
        return {"status": "ok", "loaded": False}

    monkeypatch.setattr(basalt_mod, "_models_payload", models_payload)
    monkeypatch.setattr(basalt_mod, "_health_payload", health_without_model)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b-abliterated")

    assert excinfo.value.code == basalt_mod.CODE_NOT_READY
    assert "exited before the switch was confirmed" in str(excinfo.value)
    assert [model for model, _ in state["loads"]] == ["qwen4-35b-a3b-abliterated"]
    assert basalt_mod._owns_engine is False
    assert basalt_mod._process is None
