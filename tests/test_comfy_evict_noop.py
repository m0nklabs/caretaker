"""Issue #119: a no-op release must not be counted as an eviction.

The pre-start ``evict`` gate picks candidates from armed hooks, not from whether
an engine currently has a model loaded, so it can ask an already-unloaded engine
to release while a queued Comfy job waits for VRAM. Only a hook that actually
released a loaded engine may increment ``evict_count``, roll
``_last_evict_monotonic`` or spend that engine's anti-flap tenure. These pins
wire the real ``Caretaker.unload`` / ``strata.release_strata`` release paths, and
keep the llama-before-Strata candidate order intact around a no-op.
"""

from __future__ import annotations

import asyncio

import pytest
from caretaker import comfy as comfy_mod
from caretaker import strata as strata_mod

from test_phase_a import FakeServerProcess, _make_manager


class _ColdStrataEngine:
    """A down Strata engine: releasing it is an idempotent no-op."""

    def __init__(self) -> None:
        self.stops = 0

    async def stop(self) -> bool:
        self.stops += 1
        return False

    async def health_ok(self, url: str | None = None) -> bool:
        return False


class _WarmStrataEngine:
    """A loaded Strata engine: stop drains it and reports the release."""

    def __init__(self) -> None:
        self.up = True
        self.stops = 0

    async def stop(self) -> bool:
        self.stops += 1
        if not self.up:
            return False
        self.up = False
        return True

    async def health_ok(self, url: str | None = None) -> bool:
        return self.up


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch):
    """Fresh comfy/Strata surface per test; no live hooks or background loops."""
    monkeypatch.setattr(comfy_mod, "_llama_evict_hook", None)
    monkeypatch.setattr(comfy_mod, "_strata_evict_hook", None)
    monkeypatch.setattr(comfy_mod, "_last_evict_monotonic", None)
    monkeypatch.setattr(comfy_mod, "_last_evict_by_engine", {})
    monkeypatch.setattr(comfy_mod, "_evict_count", 0)
    monkeypatch.setattr(comfy_mod, "_evict_task", None)
    monkeypatch.setattr(comfy_mod, "_evict_running_engine", None)
    monkeypatch.setattr(comfy_mod, "_vram_gate_lock", asyncio.Lock())
    monkeypatch.setenv("CARETAKER_COMFY_VRAM_MIN_FREE_MB", "1000")
    monkeypatch.setenv("CARETAKER_COMFY_VRAM_POLICY", "evict")
    monkeypatch.setenv("CARETAKER_COMFY_VRAM_WAIT_SECONDS", "10")
    monkeypatch.delenv("CARETAKER_COMFY_EVICT_MIN_TENURE_S", raising=False)

    async def snap(*, timeout_s: float = 5.0):
        return None  # comfy stays down: the gate runs its pre-start pass

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    monkeypatch.setattr(strata_mod, "_process", None)
    monkeypatch.setattr(strata_mod, "_process_factory", strata_mod.StrataServerProcess)
    monkeypatch.setattr(strata_mod, "_process_profile", None)
    monkeypatch.setattr(strata_mod, "_owns_engine", False)
    monkeypatch.setattr(strata_mod, "_launch_build", None)
    monkeypatch.setattr(strata_mod, "_last_use_monotonic", None)
    monkeypatch.setattr(strata_mod, "_lifecycle_lock", asyncio.Lock())
    yield


async def _low_then_high_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """First gate probe is low, the post-release re-probe finds enough VRAM."""
    probes = [500, 5000]

    async def fake_probe():
        return probes.pop(0) if probes else 5000

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", fake_probe)


@pytest.mark.asyncio
async def test_real_llama_unload_noop_is_not_recorded(monkeypatch, tmp_path):
    """An already-unloaded manager must not count a llama eviction."""
    proc = FakeServerProcess(health_ok=False, running=False)
    mgr = _make_manager(tmp_path, process=proc)
    calls: list[int] = []
    real_unload = mgr.unload

    async def wired() -> bool:
        calls.append(1)
        return await real_unload()

    comfy_mod.set_llama_evict_hook(wired)
    await _low_then_high_probe(monkeypatch)

    assert await comfy_mod._vram_gate(comfy_running=False) is None

    assert calls == [1]
    assert proc.stop_calls == 0
    assert comfy_mod._evict_count == 0
    assert comfy_mod._last_evict_by_engine == {}
    assert comfy_mod._last_evict_monotonic is None


@pytest.mark.asyncio
async def test_real_strata_release_noop_is_not_recorded(monkeypatch):
    """Releasing a down Strata engine must not count an eviction."""
    engine = _ColdStrataEngine()
    monkeypatch.setattr(strata_mod, "_process", engine)
    results: list[dict] = []

    async def wired() -> dict:
        result = await strata_mod.release_strata()
        results.append(result)
        return result

    comfy_mod.set_strata_evict_hook(wired)
    await _low_then_high_probe(monkeypatch)

    assert await comfy_mod._vram_gate(comfy_running=False) is None

    assert engine.stops == 1
    assert comfy_mod._evict_count == 0
    assert comfy_mod._last_evict_by_engine == {}
    assert comfy_mod._last_evict_monotonic is None
    assert results[-1]["released"] is False


@pytest.mark.asyncio
async def test_loaded_llama_release_still_records_an_eviction(monkeypatch, tmp_path):
    """A running llama backend stopped by the hook is a real eviction."""
    proc = FakeServerProcess(health_ok=True, running=True)
    mgr = _make_manager(tmp_path, process=proc)
    mgr.current_model = "minimal"
    comfy_mod.set_llama_evict_hook(mgr.unload)
    await _low_then_high_probe(monkeypatch)

    assert await comfy_mod._vram_gate(comfy_running=False) is None

    assert proc.stop_calls == 1
    assert mgr.is_unloaded is True
    assert comfy_mod._evict_count == 1
    assert comfy_mod._last_evict_by_engine.get("llama") is not None
    assert comfy_mod._last_evict_monotonic == comfy_mod._last_evict_by_engine["llama"]


@pytest.mark.asyncio
async def test_loaded_strata_release_still_records_an_eviction(monkeypatch):
    """A loaded Strata engine stopped by the hook is a real eviction."""
    engine = _WarmStrataEngine()
    monkeypatch.setattr(strata_mod, "_process", engine)
    results: list[dict] = []

    async def wired() -> dict:
        result = await strata_mod.release_strata()
        results.append(result)
        return result

    comfy_mod.set_strata_evict_hook(wired)
    await _low_then_high_probe(monkeypatch)

    assert await comfy_mod._vram_gate(comfy_running=False) is None

    assert engine.stops == 1
    assert comfy_mod._evict_count == 1
    assert comfy_mod._last_evict_by_engine.get("strata") is not None
    assert comfy_mod._last_evict_monotonic == comfy_mod._last_evict_by_engine["strata"]
    assert results[-1]["released"] is True


@pytest.mark.asyncio
async def test_llama_noop_keeps_candidate_order_and_does_not_spend_tenure(
    monkeypatch, tmp_path
):
    """A llama no-op still lets the next candidate (Strata) release; only the
    real Strata release is counted and only Strata's tenure starts."""
    proc = FakeServerProcess(health_ok=False, running=False)
    mgr = _make_manager(tmp_path, process=proc)
    events: list[str] = []
    real_unload = mgr.unload

    async def llama() -> bool:
        events.append("llama")
        return await real_unload()

    comfy_mod.set_llama_evict_hook(llama)

    engine = _WarmStrataEngine()
    monkeypatch.setattr(strata_mod, "_process", engine)
    strata_free = asyncio.Event()

    async def strata() -> dict:
        events.append("strata")
        result = await strata_mod.release_strata()
        strata_free.set()
        return result

    comfy_mod.set_strata_evict_hook(strata)

    async def fake_probe():
        return 5000 if strata_free.is_set() else 500

    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", fake_probe)

    assert await comfy_mod._vram_gate(comfy_running=False) is None

    assert events == ["llama", "strata"]
    assert comfy_mod._evict_count == 1
    assert "llama" not in comfy_mod._last_evict_by_engine
    assert comfy_mod._last_evict_by_engine.get("strata") is not None
    assert comfy_mod._last_evict_monotonic == comfy_mod._last_evict_by_engine["strata"]
