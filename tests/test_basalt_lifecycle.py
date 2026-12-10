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

import pytest

from caretaker import basalt as basalt_mod

#: The undecorated resolver, captured before the fixture replaces it with a constant.
_REAL_BASE_URL = basalt_mod.base_url


class _FakeProcess:
    """Minimal stand-in for ``asyncio.subprocess.Process``."""

    def __init__(self, *, exits: bool = False, pid: int = 4242) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self._exits = exits

    async def wait(self) -> int:
        if not self._exits:
            await asyncio.Event().wait()  # never completes: the tree outlives its budget
        self.returncode = 0
        return 0


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    """Reset the module between tests; nothing here may leak across them."""
    basalt_mod._process = None
    basalt_mod._owns_engine = False
    basalt_mod._ready = False
    basalt_mod._served_model = None
    basalt_mod._last_use = None
    basalt_mod._watcher_task = None
    basalt_mod._capture_task = None
    basalt_mod._tail.clear()
    monkeypatch.setattr(basalt_mod, "stop_timeout", lambda: 0.05)
    monkeypatch.setattr(basalt_mod, "kill_timeout", lambda: 0.05)
    # The surface reports the engine's URL in its refusals; discovery from the JSON
    # config is covered separately, so the fixtures here fix it instead of shipping a
    # config file that would hide a derivation bug behind test data.
    monkeypatch.setattr(basalt_mod, "base_url", lambda: "http://127.0.0.1:11470")
    yield
    basalt_mod._process = None
    basalt_mod._owns_engine = False
    basalt_mod._tail.clear()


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
    monkeypatch.setattr(
        basalt_mod, "_signal_group", lambda proc, sig: signals.append(sig)
    )
    basalt_mod._process = _FakeProcess(exits=False)
    basalt_mod._owns_engine = True

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod._stop_tree("test")

    assert excinfo.value.code == basalt_mod.CODE_STOP_FAILED
    # graceful, then the force escalation — never a single signal and a shrug.
    assert len(signals) == 2


async def test_a_tree_that_exits_within_budget_is_released(monkeypatch):
    """Steady state: one signal, the tree ends, the handle is dropped."""

    signals: list[int] = []
    monkeypatch.setattr(
        basalt_mod, "_signal_group", lambda proc, sig: signals.append(sig)
    )
    basalt_mod._process = _FakeProcess(exits=True)
    basalt_mod._owns_engine = True

    assert await basalt_mod._stop_tree("test") is True
    assert len(signals) == 1
    assert basalt_mod._process is None


# ── refusals ─────────────────────────────────────────────────────────


async def test_foreign_engine_is_refused_on_release(monkeypatch):
    """Something answers and we hold no handle: report it, never claim a release."""

    async def serves():
        return True

    monkeypatch.setattr(basalt_mod, "_port_serves", serves)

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
    monkeypatch.setattr(basalt_mod, "_validate_launch", lambda: None)

    from caretaker import strata as strata_mod

    monkeypatch.setattr(strata_mod, "status_strata", warm_strata)

    with pytest.raises(basalt_mod.BasaltLifecycleError) as excinfo:
        await basalt_mod.ensure_basalt("qwen4-35b-a3b")

    assert excinfo.value.code == basalt_mod.CODE_START_CONFLICT


async def test_second_start_while_the_first_tree_is_not_ready_is_refused(monkeypatch):
    """E7: the dying/loading tree is at its allocation peak — never start beside it."""

    async def no_serving():
        return False

    monkeypatch.setattr(basalt_mod, "_serving", no_serving)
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
    monkeypatch.setattr(basalt_mod, "release_basalt", fake_release)
    basalt_mod._owns_engine = True
    basalt_mod._last_use = basalt_mod.time.monotonic() - 10

    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(basalt_mod._idle_watcher_loop(), timeout=1.5)

    assert released, "the watcher never released an engine past its idle budget"


async def test_idle_watch_is_inert_without_ownership(monkeypatch):
    """A foreign engine has no timer: the watcher must not touch it."""

    async def fail_release():
        raise AssertionError("a foreign engine was released by the idle watcher")

    monkeypatch.setattr(basalt_mod, "idle_seconds", lambda: 0.2)
    monkeypatch.setattr(basalt_mod, "release_basalt", fail_release)
    basalt_mod._owns_engine = False
    basalt_mod._last_use = None

    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(basalt_mod._idle_watcher_loop(), timeout=1.0)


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
