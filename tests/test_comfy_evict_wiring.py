"""Pins for the comfy evict-hook wiring in ``server._lifespan``.

The cross-workload GPU arbiter needs both engines wired to their own owner:
llama through the manager's ``unload`` and Strata through the Strata surface's
``release_strata`` (one controller per engine, never a shell command). A broken
manager leaves only the llama candidate unarmed — the Strata candidate does not
depend on the models catalog, so it is armed either way.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from caretaker import comfy as comfy_mod
from caretaker import server as server_mod
from fastapi.testclient import TestClient


class _Manager:
    """Manager double: the lifespan only needs an ``unload`` to wire."""

    async def unload(self) -> None:
        return None


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch):
    """No real Comfy/Strata background loop and no watchdog in these pins."""
    monkeypatch.setattr(server_mod._comfy, "init_async", AsyncMock(return_value=None))
    monkeypatch.setattr(server_mod._comfy, "shutdown_async", AsyncMock(return_value=None))
    monkeypatch.setattr(server_mod._strata, "init_async", AsyncMock(return_value=None))
    monkeypatch.setattr(server_mod._strata, "shutdown_async", AsyncMock(return_value=None))
    monkeypatch.setenv("CARETAKER_WATCHDOG_ENABLED", "0")
    comfy_mod._evict_count = 0
    comfy_mod._last_evict_monotonic = None
    comfy_mod._last_evict_by_engine = {}
    comfy_mod._evict_task = None
    comfy_mod._evict_running_engine = None
    yield
    server_mod.init(None)
    comfy_mod.set_llama_evict_hook(None)
    comfy_mod.set_strata_evict_hook(None)
    comfy_mod._evict_count = 0
    comfy_mod._last_evict_monotonic = None
    comfy_mod._last_evict_by_engine = {}


def _run_lifespan() -> None:
    with TestClient(server_mod.app):
        pass


def test_lifespan_arms_llama_and_strata_evict_hooks() -> None:
    manager = _Manager()
    server_mod.init(manager)
    _run_lifespan()
    assert comfy_mod._llama_evict_hook == manager.unload
    assert comfy_mod._strata_evict_hook is server_mod._strata.release_strata


def test_lifespan_still_arms_strata_when_the_manager_is_broken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_manager():
        raise RuntimeError("broken models config")

    monkeypatch.setattr(server_mod, "_manager", broken_manager)
    _run_lifespan()
    assert comfy_mod._llama_evict_hook is None  # fail-open: llama candidate unarmed
    assert comfy_mod._strata_evict_hook is server_mod._strata.release_strata


@pytest.mark.asyncio
async def test_wired_strata_release_noop_does_not_record_an_eviction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The surface function itself is a usable hook, and its idempotent no-op on
    a cold surface is not counted as an eviction (caretaker#119)."""
    monkeypatch.setenv("CARETAKER_COMFY_VRAM_MIN_FREE_MB", "1000")
    monkeypatch.setenv("CARETAKER_COMFY_VRAM_POLICY", "evict")
    monkeypatch.setenv("CARETAKER_COMFY_VRAM_WAIT_SECONDS", "10")
    monkeypatch.delenv("CARETAKER_COMFY_EVICT_MIN_TENURE_S", raising=False)

    async def snap():
        return None  # comfy stays down: the pre-start pass keeps its shape

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)

    freed = False
    results: list[dict] = []

    async def fake_probe():
        return 5000 if freed else 500

    async def release():
        # Exercise the real wired callable, not a stand-in.
        nonlocal freed
        result = await server_mod._strata.release_strata()
        results.append(result)
        freed = True
        return result

    comfy_mod.set_strata_evict_hook(release)  # what the lifespan wires
    monkeypatch.setattr(comfy_mod, "_probe_free_vram_mb", fake_probe)

    assert await comfy_mod._vram_gate(comfy_running=False) is None
    assert results[-1]["released"] is False
    assert comfy_mod._evict_count == 0
    assert comfy_mod._last_evict_by_engine == {}
    assert comfy_mod._last_evict_monotonic is None
