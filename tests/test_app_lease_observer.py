"""Activity lease, MCP-request observer and active-lease refusal (caretaker#108 3a).

Hermetic pins: leases use an injected clock, observer forwarding uses
``httpx.MockTransport``/direct ASGI calls, observer listener startup uses
injected bind/server seams (one shutdown test uses a test-owned loopback SSE
listener registered with ``io_guard``), and the four ensure routes are called
over ``httpx.ASGITransport`` with engine functions mocked. The autouse
``io_guard`` fails closed on any other real process/network I/O.

Pinned here:

* the in-memory per-app lease store (sources, TTL default 600 s, ``0`` never
  active, expiry, no persistence across a reset), typed ``touch`` errors and the
  flat ``POST /apps/<id>/touch`` route; status/probes never renew a lease;
* the optional observer registry block (valid host/port/absolute http(s)
  upstream, loopback-only default with explicit ``allow_non_loopback`` opt-in,
  duplicate ``(host, port)`` typed rejection, disabled by default),
  the HTTP reverse proxy (method/path/query, header pass-through and hop-by-hop
  drop, Host rewrite, streaming request/response/SSE, upstream 502, readiness
  marker exclusion, renewal-before-forward, 426 upgrade gap, client disconnect
  including an idle upstream stream), bounded observer shutdown with an open
  stream, and non-fatal bind failures reported in ``/apps/status``;
* the shared active-lease refusal on ``/ensure``, ``/strata/ensure``,
  ``/basalt/ensure`` and ``/comfy/ensure``: flat 409 ``gpu_busy_app_active``
  with blocking app + lease state + ``caller_action`` + ``Retry-After`` and zero
  lifecycle side effects; default immediate refusal; the opt-in bounded
  ``wait_for_app_lease_seconds`` capped by the remaining TTL and
  ``CARETAKER_APPS_ACTIVE_WAIT_SECONDS`` (blank/invalid -> 0); wait success and
  wait expiry with refreshed retry; invalid wait 400; existing routes unchanged
  without an active lease.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from caretaker import apps as apps_mod
from caretaker import apps_observer, server
from fastapi.testclient import TestClient

from test_app_lifecycle_monitor import (
    FakeHttp,
    ProbeScript,
    _configure,
    _configure_one,
    _entry,
)

AUTH = {"Authorization": "Bearer test-secret"}


# --------------------------------------------------------------------- helpers
class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.value = float(now)

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += float(seconds)


def _fake_time(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeClock, list[float]]:
    clock = FakeClock()
    store = apps_mod.ActivityLeaseStore(clock=clock)
    monkeypatch.setattr(apps_mod, "_lease_store", store)
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.advance(seconds)
        await asyncio.sleep(0)

    monkeypatch.setattr(apps_mod, "_sleep", fake_sleep)
    return clock, sleeps


async def _request(
    method: str,
    path: str,
    *,
    json_body: Any = ...,
    content: bytes | None = None,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
) -> httpx.Response:
    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://caretaker") as client:
        kwargs: dict[str, Any] = {
            "headers": AUTH if headers is None else headers,
            "params": params,
        }
        if json_body is not ... and json_body is not None:
            kwargs["json"] = json_body
        if content is not None:
            kwargs["content"] = content
        return await client.request(method, path, **kwargs)


class FakeManager:
    def __init__(self, *, result: Any = False, error: BaseException | None = None) -> None:
        self.switch_model = AsyncMock(return_value=result)
        if error is not None:
            self.switch_model.side_effect = error
        self.current_model = "test-model"
        self.current_vision_enabled = False
        self.launched_context = 4096

    async def unload(self) -> None:
        return None


def _install_engine_mocks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    switch_result: Any = False,
    switch_error: BaseException | None = None,
) -> SimpleNamespace:
    mgr = FakeManager(result=switch_result, error=switch_error)
    monkeypatch.setattr(server, "_manager_instance", mgr)
    ensure_strata = AsyncMock(return_value={"ok": True, "engine": "strata"})
    ensure_basalt = AsyncMock(return_value={"ok": True, "engine": "basalt"})
    start_comfy = AsyncMock(return_value=True)
    comfy_astatus = AsyncMock(return_value={"ok": True, "running": True})
    monkeypatch.setattr(server._strata, "ensure_strata", ensure_strata)
    monkeypatch.setattr(server._basalt, "ensure_basalt", ensure_basalt)
    monkeypatch.setattr(server._comfy, "start_comfy", start_comfy)
    monkeypatch.setattr(server._comfy, "astatus", comfy_astatus)
    return SimpleNamespace(
        manager=mgr,
        switch_model=mgr.switch_model,
        ensure_strata=ensure_strata,
        ensure_basalt=ensure_basalt,
        start_comfy=start_comfy,
        comfy_astatus=comfy_astatus,
    )


ENSURE_ROUTES = [
    ("/ensure", {"model": "test-model"}, "switch_model"),
    ("/strata/ensure", None, "ensure_strata"),
    ("/basalt/ensure", None, "ensure_basalt"),
    ("/comfy/ensure", None, "start_comfy"),
]


@pytest.fixture
def probes(monkeypatch: pytest.MonkeyPatch) -> tuple[ProbeScript, FakeHttp]:
    script = ProbeScript()
    monkeypatch.setattr(apps_mod, "_run_command", script)
    http = FakeHttp().install(monkeypatch)
    return script, http


# ---------------------------------------------------------- lease store units
def test_lease_store_touch_expiry_sources_and_default_ttl():
    clock = FakeClock(1000.0)
    store = apps_mod.ActivityLeaseStore(clock=clock)
    assert store.state("alpha", 600) is None
    record = store.touch("alpha", source="observer")
    assert record.last_activity == 1000.0
    assert record.source == "observer"
    state = store.state("alpha", 600)
    assert state is not None
    assert state["active"] is True
    assert state["source"] == "observer"
    assert state["ttl_seconds"] == 600.0
    assert state["remaining_seconds"] == 600.0
    assert state["expires_at"] == 1600.0
    # Renewal moves both timestamps and can switch the recorded source.
    clock.advance(10)
    store.touch("alpha", source="touch")
    state = store.state("alpha", 600)
    assert state["source"] == "touch"
    assert state["renewed_at"] == 1010.0
    assert state["expires_at"] == 1610.0
    # Active is strictly now < last_activity + ttl.
    clock.value = 1609.999
    assert store.state("alpha", 600)["active"] is True
    clock.value = 1610.0
    expired = store.state("alpha", 600)
    assert expired["active"] is False
    assert expired["remaining_seconds"] == 0.0
    # Unset idle_seconds uses the documented 600 s default; 0 is a real zero TTL.
    clock.value = 2000.0
    store.touch("beta", source="touch")
    assert store.state("beta", None)["ttl_seconds"] == 600.0
    zero = store.state("beta", 0)
    assert zero["ttl_seconds"] == 0.0
    assert zero["active"] is False
    assert zero["remaining_seconds"] == 0.0
    # Clearing is process restart's effect: leases are in-memory only.
    store.clear()
    assert store.state("alpha", 600) is None


def test_lease_store_rejects_unknown_source_and_empty_app():
    store = apps_mod.ActivityLeaseStore(clock=FakeClock())
    with pytest.raises(ValueError, match="source"):
        store.touch("alpha", source="probe")
    with pytest.raises(ValueError, match="app_id"):
        store.touch("", source="touch")


def test_lease_store_captures_ttl_at_touch_time():
    clock = FakeClock(1000.0)
    store = apps_mod.ActivityLeaseStore(clock=clock)
    store.touch("alpha", source="observer", ttl_seconds=10)
    assert store.record("alpha").ttl_seconds == 10.0
    assert store.state("alpha")["ttl_seconds"] == 10.0
    assert store.state("alpha")["active"] is True
    clock.advance(11)
    assert store.state("alpha")["active"] is False
    # A later renewal captures the new TTL; an explicit override still works.
    store.touch("alpha", source="touch", ttl_seconds=600)
    assert store.state("alpha")["ttl_seconds"] == 600.0
    assert store.state("alpha", 5)["ttl_seconds"] == 5.0
    assert store.records() == {"alpha": store.record("alpha")}


def test_readiness_marker_is_a_per_process_random_token():
    value = apps_mod.READINESS_PROBE_HEADER_VALUE
    assert value != "readiness"
    assert len(value) >= 32
    assert apps_mod.READINESS_PROBE_HEADER == "X-Caretaker-Probe"


def test_reset_activity_leases_clears_the_process_store(monkeypatch):
    store = apps_mod.ActivityLeaseStore(clock=FakeClock())
    monkeypatch.setattr(apps_mod, "_lease_store", store)
    store.touch("alpha", source="observer")
    assert store.record("alpha") is not None
    apps_mod.reset_activity_leases()
    assert store.record("alpha") is None


def test_active_wait_cap_defaults_and_validation(monkeypatch):
    names = apps_mod.APPS_ACTIVE_WAIT_ENV
    monkeypatch.delenv(names, raising=False)
    assert apps_mod.active_wait_cap_seconds() == 0.0
    for raw in ("", "   ", "abc", "-1", "-0.5", "nan", "inf", "-inf"):
        monkeypatch.setenv(names, raw)
        assert apps_mod.active_wait_cap_seconds() == 0.0, raw
    monkeypatch.setenv(names, "2.5")
    assert apps_mod.active_wait_cap_seconds() == 2.5
    monkeypatch.setenv(names, "0")
    assert apps_mod.active_wait_cap_seconds() == 0.0


# --------------------------------------------------------- touch / status pins
async def test_touch_route_renews_lease_and_status_reports_it(
    monkeypatch, tmp_path, probes
):
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    clock, _sleeps = _fake_time(monkeypatch)
    script, http = probes
    url = "http://127.0.0.1:19080/mcp"
    _configure_one(
        monkeypatch,
        tmp_path,
        unit="alpha.service",
        ready_url=url,
        idle_seconds=60,
    )
    script.set_unit("alpha.service", main_pid="1234")
    response = await _request("POST", "/apps/alpha/touch")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["app"] == "alpha"
    assert body["name"] == "Test App"
    assert body["last_activity"] == "1970-01-01T00:16:40Z"
    lease = body["lease"]
    assert lease == {
        "active": True,
        "source": "touch",
        "renewed_at": "1970-01-01T00:16:40Z",
        "expires_at": "1970-01-01T00:17:40Z",
        "ttl_seconds": 60.0,
        "remaining_seconds": 60.0,
    }
    # Touch itself runs no probe and no HTTP request.
    assert script.calls == []
    assert http.requests == []

    # Status reports the same lease and its readiness GET does not renew it.
    clock.advance(5)
    status_response = await _request("GET", "/apps/status")
    assert status_response.status_code == 200
    snapshot = status_response.json()
    app = snapshot["apps"]["alpha"]
    assert app["last_activity"] == "1970-01-01T00:16:40Z"
    assert app["lease"]["active"] is True
    assert app["lease"]["source"] == "touch"
    assert app["lease"]["ttl_seconds"] == 60.0
    assert app["lease"]["remaining_seconds"] == 55.0
    assert app["observer"]["configured"] is False
    assert app["observer"]["running"] is False
    assert http.probe_headers == [apps_mod.READINESS_PROBE_HEADER_VALUE]
    assert clock.value == 1005.0  # status/probe renewed nothing


async def test_touch_route_requires_bearer(monkeypatch, tmp_path):
    _configure_one(monkeypatch, tmp_path, idle_seconds=60)
    monkeypatch.delenv("CARETAKER_KEY", raising=False)
    assert (await _request("POST", "/apps/alpha/touch")).status_code == 503
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    assert (await _request("POST", "/apps/alpha/touch", headers={})).status_code == 401
    assert (
        await _request("POST", "/apps/alpha/touch", headers={"Authorization": "Bearer wrong"})
    ).status_code == 401
    ok = await _request("POST", "/apps/alpha/touch")
    assert ok.status_code == 200


async def test_touch_route_typed_errors_are_flat(monkeypatch, tmp_path):
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    monkeypatch.delenv(apps_mod.APPS_FILE_ENV, raising=False)
    unset = await _request("POST", "/apps/alpha/touch")
    assert unset.status_code == 400
    body = unset.json()
    assert body["error"] == "apps_registry_not_configured"
    assert body["configured"] is False
    assert "detail" not in body

    missing_file = tmp_path / "missing.json"
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(missing_file))
    missing = await _request("POST", "/apps/alpha/touch")
    assert missing.status_code == 400
    assert missing.json()["error"] == "apps_registry_not_configured"

    _configure_one(monkeypatch, tmp_path, idle_seconds=60)
    unknown = await _request("POST", "/apps/nope/touch")
    assert unknown.status_code == 404
    body = unknown.json()
    assert body["error"] == "app_not_found"
    assert body["app"] == "nope"
    assert body["configured"] is True
    assert "detail" not in body


async def test_touch_default_and_zero_ttl(monkeypatch, tmp_path):
    clock, _sleeps = _fake_time(monkeypatch)
    _configure(monkeypatch, tmp_path, {"default": _entry(id="default"), "zero": _entry(id="zero", idle_seconds=0)})
    default = apps_mod.touch_app("default", source="touch")
    assert default["lease"]["ttl_seconds"] == 600.0
    assert default["lease"]["active"] is True
    assert default["lease"]["expires_at"] == "1970-01-01T00:26:40Z"
    zero = apps_mod.touch_app("zero", source="touch")
    assert zero["lease"]["ttl_seconds"] == 0.0
    assert zero["lease"]["active"] is False
    assert zero["lease"]["remaining_seconds"] == 0.0
    assert zero["last_activity"] == "1970-01-01T00:16:40Z"
    clock.advance(1)
    assert apps_mod.touch_app("zero")["lease"]["active"] is False


async def test_touch_is_not_guarded_and_renews_an_active_lease(monkeypatch, tmp_path):
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    clock, _sleeps = _fake_time(monkeypatch)
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=10)
    apps_mod.touch_app("alpha", source="observer")
    clock.advance(5)
    response = await _request("POST", "/apps/alpha/touch")
    assert response.status_code == 200
    body = response.json()
    assert body["lease"]["active"] is True
    assert body["lease"]["source"] == "touch"
    assert body["lease"]["remaining_seconds"] == 10.0
    assert body["last_activity"] == "1970-01-01T00:16:45Z"


async def test_status_probes_never_renew_lease(monkeypatch, tmp_path, probes):
    clock, _sleeps = _fake_time(monkeypatch)
    script, http = probes
    url = "http://127.0.0.1:19080/mcp"
    _configure_one(
        monkeypatch,
        tmp_path,
        unit="alpha.service",
        ready_url=url,
        idle_seconds=600,
    )
    script.set_unit("alpha.service", main_pid="1")
    http.responses[url] = 401
    apps_mod.touch_app("alpha", source="observer")
    clock.advance(5)
    first = await apps_mod.status()
    clock.advance(5)
    second = await apps_mod.status()
    for snapshot in (first, second):
        app = snapshot["apps"]["alpha"]
        assert app["last_activity"] == "1970-01-01T00:16:40Z"
        assert app["lease"]["source"] == "observer"
        assert app["lease"]["renewed_at"] == "1970-01-01T00:16:40Z"
        assert app["lease"]["expires_at"] == "1970-01-01T00:26:40Z"
        assert app["ready"] is True
    # Readiness GETs carried the marker, and only GET probes ran.
    assert http.probe_headers == [
        apps_mod.READINESS_PROBE_HEADER_VALUE,
        apps_mod.READINESS_PROBE_HEADER_VALUE,
    ]
    assert all(method == "GET" for method, _ in http.requests)
    assert second["apps"]["alpha"]["lease"]["remaining_seconds"] < first["apps"]["alpha"]["lease"]["remaining_seconds"]


async def test_status_probe_marker_not_renewed_when_ready_url_points_at_observer(
    monkeypatch, tmp_path, probes
):
    clock, _sleeps = _fake_time(monkeypatch)
    script, http = probes
    observer_url = "http://127.0.0.1:19080/mcp"
    _configure_one(
        monkeypatch,
        tmp_path,
        unit="alpha.service",
        ready_url=observer_url,
        idle_seconds=60,
        observer={
            "listen_host": "127.0.0.1",
            "listen_port": 19080,
            "upstream_url": "http://127.0.0.1:9080",
        },
    )
    script.set_unit("alpha.service", main_pid="1")
    apps_mod.touch_app("alpha", source="observer")
    clock.advance(5)
    snapshot = await apps_mod.status()
    assert http.requests == [("GET", observer_url)]
    assert http.probe_headers == [apps_mod.READINESS_PROBE_HEADER_VALUE]
    lease = snapshot["apps"]["alpha"]["lease"]
    assert lease["renewed_at"] == "1970-01-01T00:16:40Z"
    assert lease["remaining_seconds"] == 55.0
    assert snapshot["apps"]["alpha"]["observer"]["configured"] is True


async def test_status_expired_lease_is_inactive_but_last_activity_remains(
    monkeypatch, tmp_path, probes
):
    clock, _sleeps = _fake_time(monkeypatch)
    script, _http = probes
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=10)
    script.set_unit("alpha.service", main_pid="1")
    apps_mod.touch_app("alpha", source="observer")
    clock.advance(10)
    snapshot = await apps_mod.status()
    app = snapshot["apps"]["alpha"]
    assert app["last_activity"] == "1970-01-01T00:16:40Z"
    assert app["lease"]["active"] is False
    assert app["lease"]["remaining_seconds"] == 0.0
    assert app["lease"]["ttl_seconds"] == 10.0
    # Renewing after expiry records the new activity.
    clock.advance(1)
    renewed = apps_mod.touch_app("alpha", source="touch")
    assert renewed["lease"]["active"] is True
    assert renewed["last_activity"] == "1970-01-01T00:16:51Z"
    assert renewed["lease"]["source"] == "touch"


async def test_status_reports_configured_observer_not_started(
    monkeypatch, tmp_path, probes
):
    script, _http = probes
    _configure_one(
        monkeypatch,
        tmp_path,
        unit="alpha.service",
        observer={
            "listen_host": "127.0.0.1",
            "listen_port": 19080,
            "upstream_url": "http://127.0.0.1:9080",
        },
    )
    script.set_unit("alpha.service", main_pid="1")
    snapshot = await apps_mod.status()
    observer_state = snapshot["apps"]["alpha"]["observer"]
    assert observer_state["configured"] is True
    assert observer_state["enabled"] is True
    assert observer_state["running"] is False
    assert observer_state["listen"] == "127.0.0.1:19080"
    assert observer_state["listen_host"] == "127.0.0.1"
    assert observer_state["listen_port"] == 19080
    assert observer_state["upstream_url"] == "http://127.0.0.1:9080"
    assert observer_state["error"] is None
    assert snapshot["errors"] == []


# ------------------------------------------------------------ observer config
@pytest.mark.parametrize(
    "host", ["127.0.0.1", "127.0.0.2", "::1", "localhost", "localhost.", "127.0.0.1."]
)
def test_observer_valid_listen_hosts(monkeypatch, tmp_path, host):
    _configure_one(
        monkeypatch,
        tmp_path,
        observer={
            "listen_host": host,
            "listen_port": 19080,
            "upstream_url": "http://127.0.0.1:9080",
        },
    )
    result = apps_mod.load_registry()
    assert result["errors"] == []
    assert result["apps"]["alpha"]["observer"] == {
        "enabled": True,
        "listen_host": host,
        "listen_port": 19080,
        "upstream_url": "http://127.0.0.1:9080",
        "allow_non_loopback": False,
    }


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "app.internal"])
def test_observer_non_loopback_listen_host_requires_opt_in(monkeypatch, tmp_path, host):
    observer = {
        "listen_host": host,
        "listen_port": 19080,
        "upstream_url": "http://127.0.0.1:9080",
    }
    _configure_one(monkeypatch, tmp_path, observer=observer)
    result = apps_mod.load_registry()
    assert result["apps"] == {}
    error = next(
        e for e in result["errors"] if e["error"] == "observer_non_loopback_not_allowed"
    )
    assert error["app"] == "alpha"
    assert error["field"] == "observer.listen_host"

    _configure_one(
        monkeypatch, tmp_path, observer={**observer, "allow_non_loopback": True}
    )
    result = apps_mod.load_registry()
    assert result["errors"] == []
    assert result["apps"]["alpha"]["observer"] == {
        "enabled": True,
        "listen_host": host,
        "listen_port": 19080,
        "upstream_url": "http://127.0.0.1:9080",
        "allow_non_loopback": True,
    }


@pytest.mark.parametrize(
    ("observer", "field"),
    [
        ("not-an-object", "observer"),
        ([], "observer"),
        ({"listen_port": 19080, "upstream_url": "http://127.0.0.1:9080"}, "observer.listen_host"),
        ({"listen_host": "", "listen_port": 19080, "upstream_url": "http://127.0.0.1:9080"}, "observer.listen_host"),
        ({"listen_host": "http://127.0.0.1", "listen_port": 19080, "upstream_url": "http://127.0.0.1:9080"}, "observer.listen_host"),
        ({"listen_host": "bad host", "listen_port": 19080, "upstream_url": "http://127.0.0.1:9080"}, "observer.listen_host"),
        ({"listen_host": "127.0.0.1:80", "listen_port": 19080, "upstream_url": "http://127.0.0.1:9080"}, "observer.listen_host"),
        ({"listen_host": "127.0.0.1"}, "observer.listen_port"),
        ({"listen_host": "127.0.0.1", "listen_port": 0, "upstream_url": "http://127.0.0.1:9080"}, "observer.listen_port"),
        ({"listen_host": "127.0.0.1", "listen_port": 65536, "upstream_url": "http://127.0.0.1:9080"}, "observer.listen_port"),
        ({"listen_host": "127.0.0.1", "listen_port": -1, "upstream_url": "http://127.0.0.1:9080"}, "observer.listen_port"),
        ({"listen_host": "127.0.0.1", "listen_port": "80", "upstream_url": "http://127.0.0.1:9080"}, "observer.listen_port"),
        ({"listen_host": "127.0.0.1", "listen_port": True, "upstream_url": "http://127.0.0.1:9080"}, "observer.listen_port"),
        ({"listen_host": "127.0.0.1", "listen_port": 80.0, "upstream_url": "http://127.0.0.1:9080"}, "observer.listen_port"),
        ({"listen_host": "127.0.0.1", "listen_port": 19080}, "observer.upstream_url"),
        ({"listen_host": "127.0.0.1", "listen_port": 19080, "upstream_url": "/relative"}, "observer.upstream_url"),
        ({"listen_host": "127.0.0.1", "listen_port": 19080, "upstream_url": "ftp://127.0.0.1:1"}, "observer.upstream_url"),
        ({"listen_host": "127.0.0.1", "listen_port": 19080, "upstream_url": "http://"}, "observer.upstream_url"),
        ({"listen_host": "127.0.0.1", "listen_port": 19080, "upstream_url": "http://user:pw@127.0.0.1:1"}, "observer.upstream_url"),
        ({"listen_host": "127.0.0.1", "listen_port": 19080, "upstream_url": "http://127.0.0.1:99999"}, "observer.upstream_url"),
        ({"listen_host": "127.0.0.1", "listen_port": 19080, "upstream_url": "http://127.0.0.1:9080/#frag"}, "observer.upstream_url"),
        ({"listen_host": "127.0.0.1", "listen_port": 19080, "upstream_url": "http://127.0.0.1:9080", "enabled": "yes"}, "observer.enabled"),
        ({"listen_host": "127.0.0.1", "listen_port": 19080, "upstream_url": "http://127.0.0.1:9080", "allow_non_loopback": "yes"}, "observer.allow_non_loopback"),
        ({"listen_host": "127.0.0.1", "listen_port": 19080, "upstream_url": "http://127.0.0.1:9080", "typo": 1}, "observer.typo"),
    ],
)
def test_observer_invalid_config_is_a_typed_entry_error(monkeypatch, tmp_path, observer, field):
    _configure_one(monkeypatch, tmp_path, observer=observer)
    result = apps_mod.load_registry()
    assert result["apps"] == {}
    error = next(e for e in result["errors"] if e["error"] == "invalid_observer_config")
    assert error["app"] == "alpha"
    assert error["field"] == field


def test_observer_underscore_metadata_keys_are_ignored(monkeypatch, tmp_path):
    _configure_one(
        monkeypatch,
        tmp_path,
        observer={
            "listen_host": "127.0.0.1",
            "listen_port": 19080,
            "upstream_url": "http://127.0.0.1:9080",
            "_note": "documentation only",
        },
    )
    result = apps_mod.load_registry()
    assert result["errors"] == []
    assert result["apps"]["alpha"]["observer"]["listen_port"] == 19080


def test_observer_duplicate_listener_is_rejected_first_wins(monkeypatch, tmp_path):
    observer = {
        "listen_host": "127.0.0.1",
        "listen_port": 19080,
        "upstream_url": "http://127.0.0.1:9080",
    }
    _configure(
        monkeypatch,
        tmp_path,
        {
            "alpha": _entry(id="alpha", observer=observer),
            "beta": _entry(id="beta", observer={**observer, "upstream_url": "http://127.0.0.1:9081"}),
        },
    )
    result = apps_mod.load_registry()
    assert set(result["apps"]) == {"alpha"}
    assert result["errors"] == [
        {
            "error": "duplicate_observer_listener",
            "message": result["errors"][0]["message"],
            "app": "beta",
            "owner": "alpha",
            "listen_host": "127.0.0.1",
            "listen_port": 19080,
        }
    ]
    assert apps_mod._observer_specs(result) == {
        "alpha": {
            "listen_host": "127.0.0.1",
            "listen_port": 19080,
            "upstream_url": "http://127.0.0.1:9080",
        }
    }


def test_observer_distinct_listeners_or_disabled_do_not_conflict(monkeypatch, tmp_path):
    observer = {
        "listen_host": "127.0.0.1",
        "listen_port": 19080,
        "upstream_url": "http://127.0.0.1:9080",
    }
    _configure(
        monkeypatch,
        tmp_path,
        {
            "alpha": _entry(id="alpha", observer=observer),
            "beta": _entry(id="beta", observer={**observer, "listen_host": "127.0.0.2"}),
            "gamma": _entry(id="gamma", observer={**observer, "listen_port": 19081}),
            "delta": _entry(id="delta", observer={**observer, "enabled": False}),
        },
    )
    result = apps_mod.load_registry()
    assert result["errors"] == []
    assert set(result["apps"]) == {"alpha", "beta", "gamma", "delta"}
    assert set(apps_mod._observer_specs(result)) == {"alpha", "beta", "gamma"}
    assert result["apps"]["delta"]["observer"]["enabled"] is False


def test_registry_without_observer_stays_disabled(monkeypatch, tmp_path):
    _configure_one(monkeypatch, tmp_path)
    result = apps_mod.load_registry()
    assert result["errors"] == []
    assert result["apps"]["alpha"]["observer"] is None
    assert apps_mod._observer_specs(result) == {}


# -------------------------------------------------------- observer proxy pins
async def _async_bytes(chunks: list[bytes]):
    for chunk in chunks:
        yield chunk


def _streaming_response(
    status: int = 200,
    *,
    headers: dict[str, str] | None = None,
    body: bytes = b"ok",
    chunks: list[bytes] | None = None,
) -> httpx.Response:
    """A MockTransport response whose stream is not pre-consumed.

    httpx 0.29 marks a ``Response(content=b"...")`` body as already streamed, so
    the proxy's ``aiter_raw()`` would see an artifact instead of a live upstream
    stream. A real network response is an open async stream; this helper gives
    the tests the same shape.
    """
    return httpx.Response(
        status,
        headers=headers,
        content=_async_bytes(list(chunks) if chunks is not None else [body]),
    )


class _StreamingTransport(httpx.AsyncBaseTransport):
    """Return the harness response without pre-reading the request stream.

    ``httpx.MockTransport`` calls ``await request.aread()`` before the handler,
    which would hide whether the observer streams a request body incrementally.
    This transport hands the request to the harness untouched.
    """

    def __init__(self, harness: _ObserverHarness) -> None:
        self._harness = harness

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._harness._handle(request)

    async def aclose(self) -> None:
        return None


class _ObserverHarness:
    def __init__(self) -> None:
        self.renew_calls: list[str] = []
        self.events: list[tuple[str, ...]] = []
        self.forwarded: list[dict[str, Any]] = []
        self.handler: Any = None
        self.transport = _StreamingTransport(self)

    async def _renew(self, app_id: str) -> None:
        self.renew_calls.append(app_id)
        self.events.append(("renew", app_id))

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        self.events.append(("forward", request.method, str(request.url)))
        self.forwarded.append(
            {
                "method": request.method,
                "url": str(request.url),
                "headers": request.headers,
                "request": request,
            }
        )
        if self.handler is None:
            return _streaming_response()
        result = self.handler(request)
        if asyncio.iscoroutine(result):
            result = await result
        return result

    def observer(self, *, upstream_url: str = "http://127.0.0.1:9080", app_id: str = "alpha"):
        return apps_observer.build_observer_app(
            app_id=app_id,
            upstream_url=upstream_url,
            renew=self._renew,
            readiness_header=apps_mod.READINESS_PROBE_HEADER,
            readiness_value=apps_mod.READINESS_PROBE_HEADER_VALUE,
            transport=self.transport,
        )


async def _asgi_call(
    asgi_app: Any,
    *,
    method: str = "GET",
    path: str = "/mcp",
    query: bytes = b"",
    headers: dict[str, str] | None = None,
    body: bytes | list[bytes] | None = None,
    receive_impl: Any = None,
    send_impl: Any = None,
) -> list[dict[str, Any]]:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("latin-1"),
        "query_string": query,
        "headers": [
            (key.lower().encode("latin-1"), value.encode("latin-1"))
            for key, value in (headers or {}).items()
        ],
        "server": ("127.0.0.1", 0),
        "client": ("127.0.0.1", 0),
        "root_path": "",
    }
    if receive_impl is not None:
        receive = receive_impl
    else:
        if body is None:
            chunks = [b""]
        elif isinstance(body, bytes):
            chunks = [body]
        else:
            chunks = list(body)
        messages = [
            {
                "type": "http.request",
                "body": chunk,
                "more_body": index < len(chunks) - 1,
            }
            for index, chunk in enumerate(chunks)
        ]
        index = 0

        async def receive() -> dict[str, Any]:
            nonlocal index
            if index < len(messages):
                message = messages[index]
                index += 1
                return message
            await asyncio.Event().wait()
            return {"type": "http.disconnect"}

    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        if send_impl is not None:
            await send_impl(message)
        sent.append(message)

    await asgi_app(scope, receive, send)
    return sent


def _response_parts(messages: list[dict[str, Any]]) -> tuple[int, dict[str, str], bytes]:
    start = next(m for m in messages if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    headers = {key.decode(): value.decode() for key, value in start["headers"]}
    return start["status"], headers, body


async def test_observer_forwards_method_path_query_headers_and_status():
    harness = _ObserverHarness()

    async def handler(request: httpx.Request) -> httpx.Response:
        await request.aread()
        return _streaming_response(
            201,
            headers={
                "x-upstream": "yes",
                "connection": "keep-alive",
                "keep-alive": "timeout=5",
                "content-length": "5",
            },
            body=b"hello",
        )

    harness.handler = handler
    messages = await _asgi_call(
        harness.observer(upstream_url="http://127.0.0.1:9080/base"),
        method="POST",
        path="/mcp",
        query=b"x=1&y=2",
        headers={
            "Authorization": "Bearer client-token",
            "X-Custom": "v",
            "Content-Length": "7",
            "Connection": "x-hop, keep-alive",
            "X-Hop": "drop",
            "Keep-Alive": "timeout=5",
            "X-Caretaker-Probe": apps_mod.READINESS_PROBE_HEADER_VALUE,
        },
        body=b"payload",
    )
    # Readiness marker was present: forwarded without renewal.
    assert harness.renew_calls == []
    forwarded = harness.forwarded[0]
    assert forwarded["method"] == "POST"
    assert forwarded["url"] == "http://127.0.0.1:9080/base/mcp?x=1&y=2"
    headers = forwarded["headers"]
    assert headers["host"] == "127.0.0.1:9080"
    assert headers["authorization"] == "Bearer client-token"
    assert headers["x-custom"] == "v"
    assert headers["x-caretaker-probe"] == apps_mod.READINESS_PROBE_HEADER_VALUE
    assert "x-hop" not in headers
    assert "keep-alive" not in headers
    assert "connection" not in headers
    assert await forwarded["request"].aread() == b"payload"
    assert headers["content-length"] == "7"

    status, response_headers, body = _response_parts(messages)
    assert status == 201
    assert body == b"hello"
    assert response_headers["x-upstream"] == "yes"
    assert response_headers["content-length"] == "5"
    assert "connection" not in response_headers
    assert "keep-alive" not in response_headers


async def test_observer_renews_before_forwarding_and_ignores_readiness_marker():
    harness = _ObserverHarness()
    messages = await _asgi_call(harness.observer())
    assert _response_parts(messages)[0] == 200
    assert harness.renew_calls == ["alpha"]
    assert harness.events[0] == ("renew", "alpha")
    assert harness.events[1][0] == "forward"

    harness2 = _ObserverHarness()
    messages = await _asgi_call(
        harness2.observer(),
        headers={"x-caretaker-probe": apps_mod.READINESS_PROBE_HEADER_VALUE},
    )
    assert _response_parts(messages)[0] == 200
    assert harness2.renew_calls == []
    assert harness2.events == [("forward", "GET", "http://127.0.0.1:9080/mcp")]

    # A forged/reused public literal is NOT the per-process token: it renews.
    harness3 = _ObserverHarness()
    messages = await _asgi_call(
        harness3.observer(), headers={"x-caretaker-probe": "readiness"}
    )
    assert _response_parts(messages)[0] == 200
    assert harness3.renew_calls == ["alpha"]


async def test_observer_renewal_failure_never_blocks_forwarding():
    harness = _ObserverHarness()

    async def broken_renew(app_id: str) -> None:
        raise RuntimeError("lease store unavailable")

    observer = apps_observer.build_observer_app(
        app_id="alpha",
        upstream_url="http://127.0.0.1:9080",
        renew=broken_renew,
        readiness_header=apps_mod.READINESS_PROBE_HEADER,
        readiness_value=apps_mod.READINESS_PROBE_HEADER_VALUE,
        transport=harness.transport,
    )
    messages = await _asgi_call(observer)
    assert _response_parts(messages)[0] == 200
    assert harness.forwarded


async def test_observer_streams_request_and_response_bodies_incrementally():
    harness = _ObserverHarness()
    received_chunks: list[bytes] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        async for chunk in request.stream:
            received_chunks.append(chunk)
        return _streaming_response(
            200,
            headers={"content-type": "text/event-stream"},
            chunks=[b"data: one\n\n", b"data: two\n\n"],
        )

    harness.handler = handler
    messages = await _asgi_call(
        harness.observer(),
        method="POST",
        headers={"content-length": "11"},
        body=[b"hello ", b"world"],
    )
    assert b"".join(received_chunks) == b"hello world"
    assert received_chunks == [b"hello ", b"world"]
    status, response_headers, body = _response_parts(messages)
    assert status == 200
    assert response_headers["content-type"] == "text/event-stream"
    assert body == b"data: one\n\ndata: two\n\n"
    body_messages = [
        m for m in messages if m["type"] == "http.response.body" and m.get("body")
    ]
    assert [m["body"] for m in body_messages] == [b"data: one\n\n", b"data: two\n\n"]
    assert all(m["more_body"] for m in body_messages)
    assert messages[-1]["type"] == "http.response.body"
    assert messages[-1]["more_body"] is False


async def test_observer_upstream_error_is_flat_502_without_internals(caplog):
    harness = _ObserverHarness()

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Bearer secret-upstream-token refused")

    harness.handler = handler
    with caplog.at_level("WARNING"):
        messages = await _asgi_call(harness.observer())
    status, headers, body = _response_parts(messages)
    assert status == 502
    payload = json.loads(body)
    assert payload["error"] == "app_observer_upstream_error"
    assert payload["app"] == "alpha"
    assert "secret-upstream-token" not in body.decode()
    assert "secret-upstream-token" not in caplog.text
    assert headers["content-type"] == "application/json"
    # The request was still proxied for lease purposes (renew before forward).
    assert harness.renew_calls == ["alpha"]


async def test_observer_refuses_websocket_upgrade_and_does_not_renew():
    harness = _ObserverHarness()
    messages = await _asgi_call(
        harness.observer(),
        headers={"Upgrade": "websocket", "Connection": "Upgrade"},
    )
    status, _headers, body = _response_parts(messages)
    assert status == 426
    assert json.loads(body)["error"] == "app_observer_upgrade_not_supported"
    assert harness.renew_calls == []
    assert harness.forwarded == []


async def test_observer_websocket_scope_close_or_denial_response():
    harness = _ObserverHarness()
    base_scope = {
        "type": "websocket",
        "path": "/mcp",
        "headers": [],
        "extensions": {},
    }
    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    async def receive() -> dict[str, Any]:
        return {"type": "websocket.disconnect"}

    await harness.observer()(base_scope, receive, send)
    assert sent == [
        {
            "type": "websocket.close",
            "code": 1008,
            "reason": "app_observer_upgrade_not_supported",
        }
    ]
    assert harness.renew_calls == []

    sent.clear()
    scope_with_extension = {
        **base_scope,
        "extensions": {"websocket.http.response": {}},
    }
    await harness.observer()(scope_with_extension, receive, send)
    assert sent[0]["type"] == "websocket.http.response.start"
    assert sent[0]["status"] == 426
    assert sent[1]["type"] == "websocket.http.response.body"
    assert json.loads(sent[1]["body"])["error"] == "app_observer_upgrade_not_supported"


async def test_observer_client_disconnect_before_headers_cancels_upstream():
    harness = _ObserverHarness()
    handler_started = asyncio.Event()
    handler_cancelled = False

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal handler_cancelled
        handler_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            handler_cancelled = True
        return _streaming_response()

    harness.handler = handler
    seen_request = False

    async def receive() -> dict[str, Any]:
        nonlocal seen_request
        if not seen_request:
            seen_request = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await handler_started.wait()
        return {"type": "http.disconnect"}

    messages = await _asgi_call(harness.observer(), receive_impl=receive)
    assert messages == []
    assert handler_cancelled is True
    assert harness.renew_calls == ["alpha"]


async def test_observer_client_disconnect_closes_upstream_response_stream():
    harness = _ObserverHarness()
    client_gone = type("ClientGone", (Exception,), {})

    class _ClosableStream(httpx.AsyncByteStream):
        def __init__(self) -> None:
            self.closed = False

        async def __aiter__(self):
            yield b"data: 1\n\n"
            yield b"data: 2\n\n"
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            self.closed = True

    upstream_stream = _ClosableStream()

    harness.handler = lambda request: httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=upstream_stream,
    )
    saw_body = False

    async def send(message: dict[str, Any]) -> None:
        nonlocal saw_body
        if message["type"] == "http.response.body" and message.get("body"):
            if saw_body:
                raise client_gone("client disconnected")
            saw_body = True

    messages = await _asgi_call(harness.observer(), send_impl=send)
    assert saw_body is True
    assert upstream_stream.closed is True
    assert harness.renew_calls == ["alpha"]
    assert messages[-1]["type"] == "http.response.body"
    assert messages[-1]["more_body"] is False


async def test_observer_client_disconnect_closes_idle_upstream_response_stream():
    """A disconnect while the upstream SSE stream is silent must not wait for a
    chunk or upstream close (review finding: disconnect leak)."""
    harness = _ObserverHarness()
    first_body_sent = asyncio.Event()

    class _SilentStream(httpx.AsyncByteStream):
        def __init__(self) -> None:
            self.closed = False

        async def __aiter__(self):
            yield b"data: 1\n\n"
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            self.closed = True

    upstream_stream = _SilentStream()
    harness.handler = lambda request: httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=upstream_stream,
    )
    saw_request = False

    async def receive() -> dict[str, Any]:
        nonlocal saw_request
        if not saw_request:
            saw_request = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await first_body_sent.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.body" and message.get("body"):
            first_body_sent.set()

    messages = await asyncio.wait_for(
        _asgi_call(harness.observer(), receive_impl=receive, send_impl=send),
        timeout=2.0,
    )
    assert upstream_stream.closed is True
    assert harness.renew_calls == ["alpha"]
    assert messages[-1]["type"] == "http.response.body"
    assert messages[-1]["more_body"] is False


async def test_observer_disconnect_not_blocked_by_request_body_backpressure():
    """A stalled upstream + >8 queued upload chunks must not hide http.disconnect
    (review finding 5)."""
    harness = _ObserverHarness()
    handler_started = asyncio.Event()
    handler_cancelled = False

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal handler_cancelled
        handler_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            handler_cancelled = True
        return _streaming_response()

    harness.handler = handler
    chunks = [f"chunk-{index}".encode() for index in range(12)]
    index = 0

    async def receive() -> dict[str, Any]:
        nonlocal index
        if index < len(chunks):
            data = chunks[index]
            index += 1
            return {"type": "http.request", "body": data, "more_body": True}
        await handler_started.wait()
        return {"type": "http.disconnect"}

    messages = await asyncio.wait_for(
        _asgi_call(
            harness.observer(),
            method="POST",
            headers={"content-length": str(sum(len(chunk) for chunk in chunks))},
            receive_impl=receive,
        ),
        timeout=2.0,
    )
    assert messages == []
    assert handler_cancelled is True
    assert harness.renew_calls == ["alpha"]


async def test_observer_request_upload_buffer_cap_returns_typed_413(monkeypatch):
    monkeypatch.setattr(apps_observer, "_REQUEST_BODY_BUFFER_MAX_BYTES", 4)
    harness = _ObserverHarness()

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.Event().wait()
        return _streaming_response()

    harness.handler = handler
    chunks = [b"aa", b"bb", b"cc"]
    index = 0

    async def receive() -> dict[str, Any]:
        nonlocal index
        if index < len(chunks):
            data = chunks[index]
            index += 1
            return {
                "type": "http.request",
                "body": data,
                "more_body": index < len(chunks),
            }
        await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    messages = await asyncio.wait_for(
        _asgi_call(
            harness.observer(),
            method="POST",
            headers={"content-length": "6"},
            receive_impl=receive,
        ),
        timeout=2.0,
    )
    status, _headers, body = _response_parts(messages)
    assert status == 413
    payload = json.loads(body)
    assert payload["error"] == "app_observer_request_body_too_large"
    assert payload["app"] == "alpha"


# ------------------------------------------------- observer listener lifecycle
class _FakeSocket:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeServer:
    def __init__(self) -> None:
        self._stop = asyncio.Event()
        self.should_exit = False

    @property
    def should_exit(self) -> bool:
        return self._stop.is_set()

    @should_exit.setter
    def should_exit(self, value: bool) -> None:
        if value:
            self._stop.set()


async def test_observer_disabled_by_default_starts_no_listener(monkeypatch, tmp_path):
    _configure_one(monkeypatch, tmp_path)
    calls: list[tuple[str, int]] = []

    def fail_bind(host: str, port: int):
        calls.append((host, port))
        raise AssertionError("no observer was configured")

    monkeypatch.setattr(apps_observer, "_bind_socket", fail_bind)
    await apps_mod.start_observers()
    assert calls == []
    assert apps_observer.observer_manager.state("alpha") is None
    await apps_mod.shutdown_observers()


async def test_observer_bind_failure_is_non_fatal_typed_and_status_stays_200(
    monkeypatch, tmp_path, probes
):
    script, _http = probes
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    _configure_one(
        monkeypatch,
        tmp_path,
        unit="alpha.service",
        observer={
            "listen_host": "127.0.0.1",
            "listen_port": 19080,
            "upstream_url": "http://127.0.0.1:9080",
        },
    )
    script.set_unit("alpha.service", main_pid="1")

    def busy_bind(host: str, port: int):
        raise OSError(98, "Address already in use")

    monkeypatch.setattr(apps_observer, "_bind_socket", busy_bind)
    await apps_mod.start_observers()  # must not raise
    state = apps_observer.observer_manager.state("alpha")
    assert state is not None
    assert state["running"] is False
    assert state["error"]["error"] == "observer_bind_failed"
    assert state["error"]["app"] == "alpha"
    assert state["error"]["listen_host"] == "127.0.0.1"
    assert state["error"]["listen_port"] == 19080
    assert "Address already in use" in state["error"]["message"]

    response = await _request("GET", "/apps/status")
    assert response.status_code == 200
    snapshot = response.json()
    observer_state = snapshot["apps"]["alpha"]["observer"]
    assert observer_state["configured"] is True
    assert observer_state["running"] is False
    assert observer_state["error"]["error"] == "observer_bind_failed"
    assert [e["error"] for e in snapshot["errors"]] == ["observer_bind_failed"]
    await apps_mod.shutdown_observers()


async def test_observer_start_failure_is_non_fatal_typed(monkeypatch, tmp_path, probes):
    script, _http = probes
    _configure_one(
        monkeypatch,
        tmp_path,
        unit="alpha.service",
        observer={
            "listen_host": "127.0.0.1",
            "listen_port": 19080,
            "upstream_url": "http://127.0.0.1:9080",
        },
    )
    script.set_unit("alpha.service", main_pid="1")
    fake_socket = _FakeSocket()

    monkeypatch.setattr(apps_observer, "_bind_socket", lambda host, port: fake_socket)

    def broken_start(asgi_app, sock, *, host: str, port: int):
        raise RuntimeError("server construction failed")

    monkeypatch.setattr(apps_observer, "_start_observer_server", broken_start)
    await apps_mod.start_observers()  # must not raise
    assert fake_socket.closed is True
    state = apps_observer.observer_manager.state("alpha")
    assert state is not None
    assert state["running"] is False
    assert state["error"]["error"] == "observer_start_failed"
    snapshot = await apps_mod.status()
    assert snapshot["apps"]["alpha"]["observer"]["error"]["error"] == "observer_start_failed"
    assert [e["error"] for e in snapshot["errors"]] == ["observer_start_failed"]
    await apps_mod.shutdown_observers()


async def test_observer_listener_task_failure_after_start_closes_socket(
    monkeypatch, tmp_path
):
    """A task that raises after start_all() bound the socket must close it."""
    _configure_one(
        monkeypatch,
        tmp_path,
        unit="alpha.service",
        observer={
            "listen_host": "127.0.0.1",
            "listen_port": 19080,
            "upstream_url": "http://127.0.0.1:9080",
        },
    )
    fake_socket = _FakeSocket()
    fake_server = _FakeServer()
    started = asyncio.Event()
    release = asyncio.Event()
    tasks: list[asyncio.Task[None]] = []

    async def failing_listener() -> None:
        started.set()
        await release.wait()
        raise RuntimeError("uvicorn startup failed after bind")

    def start_server(asgi_app, sock, *, host: str, port: int):
        assert sock is fake_socket
        task = asyncio.create_task(failing_listener())
        tasks.append(task)
        return task, fake_server

    monkeypatch.setattr(apps_observer, "_bind_socket", lambda host, port: fake_socket)
    monkeypatch.setattr(apps_observer, "_start_observer_server", start_server)
    await apps_mod.start_observers()
    assert tasks and fake_socket.closed is False
    await started.wait()
    release.set()
    with pytest.raises(RuntimeError):
        await tasks[0]
    for _ in range(10):
        if fake_socket.closed:
            break
        await asyncio.sleep(0)
    assert fake_socket.closed is True
    assert apps_observer.observer_manager._states["alpha"]["socket"] is None
    state = apps_observer.observer_manager.state("alpha")
    assert state is not None
    assert state["running"] is False
    assert state["error"]["error"] == "observer_task_failed"
    await apps_mod.shutdown_observers()


async def test_observer_start_success_shutdown_and_status_running(
    monkeypatch, tmp_path, probes
):
    script, _http = probes
    _configure_one(
        monkeypatch,
        tmp_path,
        unit="alpha.service",
        observer={
            "listen_host": "127.0.0.1",
            "listen_port": 19080,
            "upstream_url": "http://127.0.0.1:9080",
        },
    )
    script.set_unit("alpha.service", main_pid="1")
    fake_socket = _FakeSocket()
    fake_server = _FakeServer()
    starts: list[tuple[str, int]] = []

    def bind(host: str, port: int):
        starts.append((host, port))
        return fake_socket

    def start_server(asgi_app, sock, *, host: str, port: int):
        return asyncio.create_task(fake_server._stop.wait()), fake_server

    monkeypatch.setattr(apps_observer, "_bind_socket", bind)
    monkeypatch.setattr(apps_observer, "_start_observer_server", start_server)
    await apps_mod.start_observers()
    assert starts == [("127.0.0.1", 19080)]
    state = apps_observer.observer_manager.state("alpha")
    assert state == {
        "running": True,
        "error": None,
        "listen_host": "127.0.0.1",
        "listen_port": 19080,
        "upstream_url": "http://127.0.0.1:9080",
    }
    snapshot = await apps_mod.status()
    observer_state = snapshot["apps"]["alpha"]["observer"]
    assert observer_state["running"] is True
    assert observer_state["listen"] == "127.0.0.1:19080"
    assert observer_state["error"] is None
    assert snapshot["errors"] == []
    await apps_mod.shutdown_observers()
    assert fake_socket.closed is True
    assert apps_observer.observer_manager.state("alpha") is None


async def test_observer_shutdown_with_open_stream_is_bounded(
    monkeypatch, tmp_path, allow_test_listener
):
    """An open SSE stream must not make observer shutdown wait indefinitely."""
    upstream_headers_sent = asyncio.Event()
    upstream_closed = asyncio.Event()

    async def sse_handler(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            await reader.readuntil(b"\r\n\r\n")
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
                b"9\r\ndata: 1\n\n\r\n"
            )
            await writer.drain()
            upstream_headers_sent.set()
            await reader.read()
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            upstream_closed.set()

    upstream = await asyncio.start_server(sse_handler, "127.0.0.1", 0)
    allow_test_listener(upstream)
    upstream_port = upstream.sockets[0].getsockname()[1]
    observer_port: int | None = None
    real_bind = apps_observer._bind_socket

    def bind(host: str, port: int):
        nonlocal observer_port
        sock = real_bind(host, 0)
        observer_port = sock.getsockname()[1]
        allow_test_listener(SimpleNamespace(sockets=(sock,)))
        return sock

    monkeypatch.setattr(apps_observer, "_bind_socket", bind)
    _configure_one(
        monkeypatch,
        tmp_path,
        unit="alpha.service",
        observer={
            "listen_host": "127.0.0.1",
            "listen_port": 19080,
            "upstream_url": f"http://127.0.0.1:{upstream_port}",
        },
    )
    await apps_mod.start_observers()
    assert observer_port is not None
    client_reader, client_writer = await asyncio.open_connection(
        "127.0.0.1", observer_port
    )
    try:
        client_writer.write(
            b"GET /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
        )
        await client_writer.drain()
        received = b""
        while b"data: 1" not in received:
            chunk = await asyncio.wait_for(client_reader.read(4096), timeout=3.0)
            assert chunk
            received += chunk
        await asyncio.wait_for(upstream_headers_sent.wait(), timeout=1.0)

        started = time.monotonic()
        await asyncio.wait_for(
            apps_observer.observer_manager.shutdown(), timeout=3.0
        )
        elapsed = time.monotonic() - started
        assert elapsed < 2.5
    finally:
        client_writer.close()
        with contextlib.suppress(Exception):
            await client_writer.wait_closed()
        upstream.close()
        await upstream.wait_closed()
    await asyncio.wait_for(upstream_closed.wait(), timeout=1.0)


async def test_observer_renewal_uses_startup_ttl_without_registry_read(
    monkeypatch, tmp_path
):
    """Observer renewal touches the store directly; a registry read/error after
    startup must not silence renewal (review finding 2)."""
    _clock, _sleeps = _fake_time(monkeypatch)
    registry_path = _configure_one(
        monkeypatch,
        tmp_path,
        unit="alpha.service",
        idle_seconds=30,
        observer={
            "listen_host": "127.0.0.1",
            "listen_port": 19080,
            "upstream_url": "http://127.0.0.1:9080",
        },
    )
    fake_socket = _FakeSocket()
    fake_server = _FakeServer()

    monkeypatch.setattr(apps_observer, "_bind_socket", lambda host, port: fake_socket)
    monkeypatch.setattr(
        apps_observer,
        "_start_observer_server",
        lambda asgi_app, sock, *, host, port: (
            asyncio.create_task(fake_server._stop.wait()),
            fake_server,
        ),
    )
    await apps_mod.start_observers()
    assert apps_mod._observer_ttls == {"alpha": 30.0}
    # Make the registry unreadable and make any registry read loudly fail.
    registry_path.unlink()
    monkeypatch.setattr(
        apps_mod,
        "load_registry",
        lambda: (_ for _ in ()).throw(AssertionError("registry read in observer renewal")),
    )
    await apps_mod._renew_observer_lease("alpha")
    state = apps_mod._lease_store.state("alpha")
    assert state is not None
    assert state["active"] is True
    assert state["source"] == "observer"
    assert state["ttl_seconds"] == 30.0
    # The same callback works on an observer proxy request with no registry read.
    harness = _ObserverHarness()
    observer = apps_observer.build_observer_app(
        app_id="alpha",
        upstream_url="http://127.0.0.1:9080",
        renew=apps_mod._renew_observer_lease,
        readiness_header=apps_mod.READINESS_PROBE_HEADER,
        readiness_value=apps_mod.READINESS_PROBE_HEADER_VALUE,
        transport=harness.transport,
    )
    messages = await _asgi_call(observer)
    assert _response_parts(messages)[0] == 200
    assert harness.forwarded
    state = apps_mod._lease_store.state("alpha")
    assert state["active"] is True and state["source"] == "observer"
    await apps_mod.shutdown_observers()


async def test_lifespan_starts_and_stops_observers(monkeypatch):
    start = AsyncMock(return_value=None)
    stop = AsyncMock(return_value=None)
    monkeypatch.setattr(server._apps, "start_observers", start)
    monkeypatch.setattr(server._apps, "shutdown_observers", stop)
    monkeypatch.setattr(server._comfy, "init_async", AsyncMock(return_value=None))
    monkeypatch.setattr(server._comfy, "shutdown_async", AsyncMock(return_value=None))
    monkeypatch.setattr(server._strata, "init_async", AsyncMock(return_value=None))
    monkeypatch.setattr(server._strata, "shutdown_async", AsyncMock(return_value=None))
    monkeypatch.setattr(server._basalt, "init_async", AsyncMock(return_value=None))
    monkeypatch.setattr(server._basalt, "shutdown_async", AsyncMock(return_value=None))
    monkeypatch.setenv("CARETAKER_WATCHDOG_ENABLED", "0")

    def broken_manager():
        raise RuntimeError("broken models config")

    monkeypatch.setattr(server, "_manager", broken_manager)
    with TestClient(server.app):
        pass
    assert start.await_count == 1
    assert stop.await_count == 1


# ------------------------------------------------- active-lease ensure refusal
@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "body", "mock_name"), ENSURE_ROUTES)
async def test_all_ensure_routes_refuse_active_app_lease_with_zero_side_effects(
    monkeypatch, tmp_path, path, body, mock_name
):
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    monkeypatch.delenv(apps_mod.APPS_ACTIVE_WAIT_ENV, raising=False)
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=600)
    apps_mod.touch_app("alpha", source="observer")
    mocks = _install_engine_mocks(monkeypatch)
    response = await _request("POST", path, json_body=body)
    assert response.status_code == 409
    payload = response.json()
    assert payload["error"] == "gpu_busy_app_active"
    assert "detail" not in payload
    assert payload["retry_after_seconds"] >= 1
    assert response.headers["retry-after"] == str(payload["retry_after_seconds"])
    assert "wait_for_app_lease_seconds" in payload["caller_action"]
    assert apps_mod.APPS_ACTIVE_WAIT_ENV in payload["caller_action"]
    blocking = payload["blocking_apps"]
    assert len(blocking) == 1
    assert blocking[0]["app"] == "alpha"
    assert blocking[0]["name"] == "Test App"
    lease = blocking[0]["lease"]
    assert lease["active"] is True
    assert lease["source"] == "observer"
    assert lease["expires_at"].endswith("Z")
    assert lease["remaining_seconds"] > 0
    assert lease["ttl_seconds"] == 600.0
    assert getattr(mocks, mock_name).await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "body", "mock_name"), ENSURE_ROUTES)
async def test_all_ensure_routes_proceed_when_no_lease_is_active(
    monkeypatch, tmp_path, path, body, mock_name
):
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=600)
    mocks = _install_engine_mocks(monkeypatch)
    response = await _request("POST", path, json_body=body)
    assert response.status_code == 200
    assert getattr(mocks, mock_name).await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "body", "mock_name"), ENSURE_ROUTES)
async def test_all_ensure_routes_opt_in_wait_succeeds_after_lease_expires(
    monkeypatch, tmp_path, path, body, mock_name
):
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    monkeypatch.setenv(apps_mod.APPS_ACTIVE_WAIT_ENV, "5")
    clock, sleeps = _fake_time(monkeypatch)
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=3)
    apps_mod.touch_app("alpha", source="observer")
    mocks = _install_engine_mocks(monkeypatch)
    response = await _request(
        "POST",
        path,
        json_body=body,
        params={"wait_for_app_lease_seconds": "100"},
    )
    assert response.status_code == 200
    assert sleeps == [3.0]
    assert clock.value == 1003.0
    assert getattr(mocks, mock_name).await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "body", "mock_name"), ENSURE_ROUTES)
async def test_all_ensure_routes_wait_expiry_returns_refreshed_refusal(
    monkeypatch, tmp_path, path, body, mock_name
):
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    monkeypatch.setenv(apps_mod.APPS_ACTIVE_WAIT_ENV, "5")
    clock, sleeps = _fake_time(monkeypatch)
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=20)
    apps_mod.touch_app("alpha", source="observer")
    mocks = _install_engine_mocks(monkeypatch)
    response = await _request(
        "POST",
        path,
        json_body=body,
        params={"wait_for_app_lease_seconds": "100"},
    )
    assert response.status_code == 409
    payload = response.json()
    assert payload["error"] == "gpu_busy_app_active"
    assert payload["retry_after_seconds"] == 15
    assert response.headers["retry-after"] == "15"
    assert payload["blocking_apps"][0]["lease"]["remaining_seconds"] == 15.0
    assert sleeps == [5.0]
    assert clock.value == 1005.0
    assert getattr(mocks, mock_name).await_count == 0


async def test_default_env_cap_refuses_immediately_without_sleeping(monkeypatch, tmp_path):
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    monkeypatch.delenv(apps_mod.APPS_ACTIVE_WAIT_ENV, raising=False)
    clock, sleeps = _fake_time(monkeypatch)
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=20)
    apps_mod.touch_app("alpha", source="observer")
    mocks = _install_engine_mocks(monkeypatch)
    response = await _request(
        "POST", "/comfy/ensure", params={"wait_for_app_lease_seconds": "100"}
    )
    assert response.status_code == 409
    assert response.json()["retry_after_seconds"] == 20
    assert sleeps == []
    assert clock.value == 1000.0
    assert mocks.start_comfy.await_count == 0


@pytest.mark.parametrize("value", ["-1", "abc", "nan", "inf", "-inf", "-0.5"])
async def test_invalid_wait_parameter_is_a_flat_400(monkeypatch, tmp_path, value):
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=600)
    apps_mod.touch_app("alpha", source="observer")
    mocks = _install_engine_mocks(monkeypatch)
    response = await _request(
        "POST", "/comfy/ensure", params={"wait_for_app_lease_seconds": value}
    )
    assert response.status_code == 400
    payload = response.json()
    assert payload["error"] == "invalid_wait_for_app_lease_seconds"
    assert payload["value"] == value
    assert "detail" not in payload
    assert mocks.start_comfy.await_count == 0


async def test_body_validation_precedes_lease_guard(monkeypatch, tmp_path):
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=600)
    apps_mod.touch_app("alpha", source="observer")
    mocks = _install_engine_mocks(monkeypatch)
    response = await _request(
        "POST",
        "/ensure",
        content=b"not-json",
        headers={**AUTH, "Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request"
    assert mocks.switch_model.await_count == 0


async def test_guard_wait_capped_by_env_then_same_refusal(monkeypatch, tmp_path):
    monkeypatch.setenv(apps_mod.APPS_ACTIVE_WAIT_ENV, "5")
    clock, sleeps = _fake_time(monkeypatch)
    _configure_one(monkeypatch, tmp_path, idle_seconds=20)
    apps_mod.touch_app("alpha", source="observer")
    with pytest.raises(apps_mod.AppLeaseBusyError) as excinfo:
        await apps_mod.guard_app_leases(100)
    error = excinfo.value
    assert error.retry_after_seconds == 15
    assert error.blocking_apps[0]["lease"]["remaining_seconds"] == 15.0
    assert sleeps == [5.0]
    assert clock.value == 1005.0


async def test_guard_wait_capped_by_caller_request(monkeypatch, tmp_path):
    monkeypatch.setenv(apps_mod.APPS_ACTIVE_WAIT_ENV, "10")
    _clock, sleeps = _fake_time(monkeypatch)
    _configure_one(monkeypatch, tmp_path, idle_seconds=20)
    apps_mod.touch_app("alpha", source="observer")
    with pytest.raises(apps_mod.AppLeaseBusyError) as excinfo:
        await apps_mod.guard_app_leases(2)
    assert excinfo.value.retry_after_seconds == 18
    assert sleeps == [2.0]


async def test_guard_wait_capped_by_remaining_ttl_succeeds(monkeypatch, tmp_path):
    monkeypatch.setenv(apps_mod.APPS_ACTIVE_WAIT_ENV, "100")
    _clock, sleeps = _fake_time(monkeypatch)
    _configure_one(monkeypatch, tmp_path, idle_seconds=3)
    apps_mod.touch_app("alpha", source="observer")
    await apps_mod.guard_app_leases(100)
    assert sleeps == [3.0]


async def test_guard_waits_for_all_active_leases(monkeypatch, tmp_path):
    monkeypatch.setenv(apps_mod.APPS_ACTIVE_WAIT_ENV, "20")
    clock, sleeps = _fake_time(monkeypatch)
    _configure(
        monkeypatch,
        tmp_path,
        {
            "alpha": _entry(id="alpha", idle_seconds=10),
            "beta": _entry(id="beta", idle_seconds=4),
        },
    )
    apps_mod.touch_app("alpha", source="observer")
    apps_mod.touch_app("beta", source="touch")
    await apps_mod.guard_app_leases(100)
    assert sleeps == [10.0]
    assert clock.value == 1010.0


async def test_guard_refusal_names_every_blocking_app(monkeypatch, tmp_path):
    monkeypatch.delenv(apps_mod.APPS_ACTIVE_WAIT_ENV, raising=False)
    _configure(
        monkeypatch,
        tmp_path,
        {
            "alpha": _entry(id="alpha", idle_seconds=20),
            "beta": _entry(id="beta", idle_seconds=30),
        },
    )
    apps_mod.touch_app("alpha", source="observer")
    apps_mod.touch_app("beta", source="touch")
    with pytest.raises(apps_mod.AppLeaseBusyError) as excinfo:
        await apps_mod.guard_app_leases(0)
    error = excinfo.value
    assert [item["app"] for item in error.blocking_apps] == ["alpha", "beta"]
    assert error.retry_after_seconds == 30


@pytest.mark.parametrize("mode", ["malformed", "missing"])
async def test_guard_still_refuses_when_registry_unreadable_after_touch(
    monkeypatch, tmp_path, mode
):
    """A config read must not disable an active lease guard (review finding 1)."""
    monkeypatch.delenv(apps_mod.APPS_ACTIVE_WAIT_ENV, raising=False)
    registry_path = _configure_one(
        monkeypatch, tmp_path, unit="alpha.service", idle_seconds=600
    )
    apps_mod.touch_app("alpha", source="observer")
    if mode == "malformed":
        registry_path.write_text('{"apps": {"alpha":', encoding="utf-8")
    else:
        registry_path.unlink()
    assert apps_mod.load_registry()["apps"] == {}
    with pytest.raises(apps_mod.AppLeaseBusyError) as excinfo:
        await apps_mod.guard_app_leases(0)
    error = excinfo.value
    assert [item["app"] for item in error.blocking_apps] == ["alpha"]
    assert error.blocking_apps[0]["name"] == "alpha"  # registry name unavailable
    assert error.blocking_apps[0]["lease"]["source"] == "observer"
    assert error.blocking_apps[0]["lease"]["active"] is True
    assert error.retry_after_seconds == 600


async def test_guard_still_refuses_when_app_entry_becomes_invalid(
    monkeypatch, tmp_path
):
    monkeypatch.delenv(apps_mod.APPS_ACTIVE_WAIT_ENV, raising=False)
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=60)
    apps_mod.touch_app("alpha", source="observer")
    # The entry is now invalid and omitted from apps; beta remains valid.
    _configure(
        monkeypatch,
        tmp_path,
        {
            "alpha": {"unit": ""},  # invalid: no unit
            "beta": _entry(id="beta", unit="beta.service", idle_seconds=60),
        },
    )
    registry = apps_mod.load_registry()
    assert registry["configured"] is True
    assert set(registry["apps"]) == {"beta"}
    assert [e["error"] for e in registry["errors"]] == ["invalid_app_entry"]
    with pytest.raises(apps_mod.AppLeaseBusyError) as excinfo:
        await apps_mod.guard_app_leases(0)
    assert [item["app"] for item in excinfo.value.blocking_apps] == ["alpha"]


async def test_guard_still_refuses_when_registry_becomes_empty(
    monkeypatch, tmp_path
):
    monkeypatch.delenv(apps_mod.APPS_ACTIVE_WAIT_ENV, raising=False)
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=60)
    apps_mod.touch_app("alpha", source="observer")
    _configure(monkeypatch, tmp_path, {})
    registry = apps_mod.load_registry()
    assert registry["configured"] is True
    assert registry["apps"] == {}
    with pytest.raises(apps_mod.AppLeaseBusyError):
        await apps_mod.guard_app_leases(0)


async def test_guard_short_circuits_only_when_registry_env_unset_or_blank(
    monkeypatch, tmp_path
):
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=60)
    apps_mod.touch_app("alpha", source="observer")
    assert apps_mod.load_registry()["apps"]
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, "   ")
    await apps_mod.guard_app_leases(0)  # explicitly unconfigured: no guard
    monkeypatch.delenv(apps_mod.APPS_FILE_ENV, raising=False)
    await apps_mod.guard_app_leases(0)


async def test_lease_ttl_is_captured_at_touch_not_reread_from_registry(
    monkeypatch, tmp_path
):
    monkeypatch.delenv(apps_mod.APPS_ACTIVE_WAIT_ENV, raising=False)
    clock, _sleeps = _fake_time(monkeypatch)
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=10)
    licensed = apps_mod.touch_app("alpha", source="observer")
    assert licensed["lease"]["ttl_seconds"] == 10.0
    # Raising idle_seconds in the file must not extend the captured 10 s lease.
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=600)
    clock.advance(11)
    await apps_mod.guard_app_leases(0)  # expired at the captured 10 s, not 600 s
    expired = apps_mod._lease_store.state("alpha")
    assert expired["ttl_seconds"] == 10.0
    assert expired["active"] is False
    # A fresh touch captures the new configured TTL...
    renewed = apps_mod.touch_app("alpha", source="touch")
    assert renewed["lease"]["ttl_seconds"] == 600.0
    assert renewed["lease"]["active"] is True
    # ...and lowering idle_seconds later must not shorten the captured 600 s.
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=5)
    clock.advance(10)
    with pytest.raises(apps_mod.AppLeaseBusyError):
        await apps_mod.guard_app_leases(0)
    still_active = apps_mod._lease_store.state("alpha")
    assert still_active["ttl_seconds"] == 600.0
    assert still_active["active"] is True


async def test_guard_unconfigured_registry_and_zero_ttl_are_noops(monkeypatch, tmp_path):
    monkeypatch.delenv(apps_mod.APPS_FILE_ENV, raising=False)
    monkeypatch.delenv(apps_mod.APPS_ACTIVE_WAIT_ENV, raising=False)
    _clock, sleeps = _fake_time(monkeypatch)
    await apps_mod.guard_app_leases(100)  # unconfigured: no lease, no wait
    assert sleeps == []
    _configure_one(monkeypatch, tmp_path, idle_seconds=0)
    apps_mod.touch_app("alpha", source="observer")
    await apps_mod.guard_app_leases(100)  # 0 s TTL: recorded but never active
    assert sleeps == []


async def test_existing_lifecycle_busy_409_remains_reachable_without_app_lease(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=600)
    mocks = _install_engine_mocks(monkeypatch)
    mocks.ensure_strata.side_effect = server.LifecycleBusyError(
        "llama lifecycle lock busy", holder="ensure_strata"
    )
    response = await _request("POST", "/strata/ensure")
    assert response.status_code == 409
    payload = response.json()
    assert payload["error"] == "lifecycle_busy"
    assert payload["holder"] == "ensure_strata"
    assert "detail" not in payload
    assert mocks.ensure_strata.await_count == 1


class _WakeWriter:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.closed = False

    def write(self, data: bytes) -> None:
        self.chunks.append(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        return None

    def body(self) -> bytes:
        return b"".join(self.chunks)


class _WakeHeadReader:
    def __init__(self, data: bytes = b"GET / HTTP/1.1\r\nHost: proxy\r\n\r\n") -> None:
        self._data = data

    async def read(self, _size: int = -1) -> bytes:
        data, self._data = self._data, b""
        return data


async def test_comfy_wake_proxy_refuses_active_app_lease(monkeypatch, tmp_path):
    """The wake proxy starts Comfy directly: an active app lease must refuse it
    with the flat 409 before the pre-start VRAM gate or start (review finding 4)."""
    from caretaker import comfy as comfy_mod

    monkeypatch.setenv("CARETAKER_COMFY_URL", "http://127.0.0.1:8189")
    monkeypatch.setenv("CARETAKER_COMFY_VRAM_MIN_FREE_MB", "1000")
    monkeypatch.setenv("CARETAKER_COMFY_VRAM_POLICY", "evict")
    monkeypatch.setenv("CARETAKER_COMFY_VRAM_WAIT_SECONDS", "5")
    monkeypatch.delenv("CARETAKER_COMFY_EVICT_MIN_TENURE_S", raising=False)
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=600)
    apps_mod.touch_app("alpha", source="observer")

    async def snap():
        return None  # Comfy is down

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", snap)
    starts: list[int] = []
    gates: list[Any] = []

    async def fake_start() -> bool:
        starts.append(1)
        return True

    monkeypatch.setattr(comfy_mod, "start_comfy", fake_start)

    async def forbidden_gate(**kwargs: Any):
        gates.append(kwargs)
        raise AssertionError("VRAM gate ran before the app-lease guard")

    monkeypatch.setattr(comfy_mod, "_vram_gate", forbidden_gate)

    async def forbidden_slot(*args: Any, **kwargs: Any):
        raise AssertionError("slot acquired for a refused wake")

    monkeypatch.setattr(comfy_mod, "_acquire_slot", forbidden_slot)
    writer = _WakeWriter()
    session = comfy_mod._ProxySession(_WakeHeadReader(), writer)
    assert await comfy_mod._prepare_upstream(session) is False
    head, _sep, payload = writer.body().partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 409 Conflict")
    assert b"Retry-After: 600" in head
    data = json.loads(payload)
    assert data["error"] == "gpu_busy_app_active"
    assert data["blocking_apps"][0]["app"] == "alpha"
    assert data["blocking_apps"][0]["lease"]["source"] == "observer"
    assert data["retry_after_seconds"] == 600
    assert data["caller_action"]
    assert starts == []
    assert gates == []


async def test_start_comfy_guard_blocks_before_probe_or_shell(monkeypatch, tmp_path):
    from caretaker import comfy as comfy_mod

    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=600)
    apps_mod.touch_app("alpha", source="observer")
    called: list[Any] = []

    async def forbidden(*args: Any, **kwargs: Any):
        called.append((args, kwargs))
        raise AssertionError("start_comfy did work before the app-lease guard")

    monkeypatch.setattr(comfy_mod, "_queue_snapshot", forbidden)
    monkeypatch.setattr(comfy_mod, "_shell", forbidden)
    with pytest.raises(apps_mod.AppLeaseBusyError):
        await comfy_mod.start_comfy()
    assert called == []


async def test_comfy_ensure_route_returns_flat_409_when_start_rechecks_lease(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", idle_seconds=600)
    mocks = _install_engine_mocks(monkeypatch)
    exc = apps_mod.AppLeaseBusyError(
        [
            {
                "app": "alpha",
                "name": "Test App",
                "lease": {
                    "active": True,
                    "source": "observer",
                    "renewed_at": "1970-01-01T00:16:40Z",
                    "expires_at": "1970-01-01T00:26:40Z",
                    "ttl_seconds": 600.0,
                    "remaining_seconds": 5.0,
                },
            }
        ],
        5,
        "retry later",
    )
    mocks.start_comfy.side_effect = exc
    response = await _request("POST", "/comfy/ensure")
    assert response.status_code == 409
    payload = response.json()
    assert payload["error"] == "gpu_busy_app_active"
    assert payload["blocking_apps"][0]["app"] == "alpha"
    assert response.headers["retry-after"] == "5"
    assert mocks.start_comfy.await_count == 1
    assert mocks.comfy_astatus.await_count == 0


async def test_comfy_ensure_route_returns_typed_503_on_wake_timeout(monkeypatch):
    """A wake-budget expiry is a flat typed 503, not ``comfy_start_failed``."""
    from caretaker import comfy as comfy_mod

    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    monkeypatch.delenv("CARETAKER_APPS_FILE", raising=False)
    mocks = _install_engine_mocks(monkeypatch)
    mocks.start_comfy.side_effect = comfy_mod.ComfyWakeTimeout(
        "Comfy did not become ready within the wake timeout (0.3 s)"
    )
    response = await _request("POST", "/comfy/ensure")
    assert response.status_code == 503
    payload = response.json()
    assert payload["error"] == "comfy_wake_timeout"
    assert payload["message"] == "Comfy did not become ready within the wake timeout"
    assert mocks.start_comfy.await_count == 1
    assert mocks.comfy_astatus.await_count == 0
