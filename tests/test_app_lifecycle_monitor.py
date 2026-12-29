"""Read-only app GPU lifecycle monitor (caretaker#108 slice 2) contract pins.

These tests are hermetic: systemctl/nvidia-smi are a scripted command double,
the readiness HTTP probe uses ``httpx.MockTransport`` (no socket), and the
control route is called over ``httpx.ASGITransport``. The autouse ``io_guard``
in ``tests/conftest.py`` fails closed on any real process/network I/O.

Pinned here:

* registry ``CARETAKER_APPS_FILE`` read at call time, unset/blank unconfigured
  and never auto-loading the tracked example; missing/malformed JSON
  (oversized integers and deep nesting included) or an invalid entry is a typed
  error while valid entries still report;
* A1 unit state + MainPID, including timeout/failure -> ``unknown`` with reason;
* A2/A3 per-PID matching (Blender GUI vs ``--background`` rows as far as
  nvidia-smi pid/process_name data allows) and per-app VRAM as the sum of
  matched rows, never a GPU total; nvidia-smi failure -> ``vram_mb: null``;
* A4 readiness is a GET (never POST), any HTTP status answers, transport
  failure/timeout is unreachable with a reason, unset URL is ``ready: null``,
  the probe carries ``X-Caretaker-Probe`` with the per-process random readiness
  token and is wall-clock bounded;
* A8 live GPU totals, the full compute-app resident list (fixed/transient
  non-app consumers included) and the per-GPU residual arithmetic;
* the route's Bearer gate and a side-effect-free, read-only probe surface with
  no lease renewal/creation and no systemctl mutation. Slice 3a adds the lease
  and observer fields; an untouched app still reports ``last_activity: null``
  and ``lease: null``.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from caretaker import apps as apps_mod
from caretaker import server

AUTH = {"Authorization": "Bearer test-secret"}


# --------------------------------------------------------------------- helpers
def _ok(stdout: str = "", returncode: int = 0, stderr: str = "") -> dict[str, Any]:
    return {
        "ok": True,
        "returncode": returncode,
        "stdout": stdout,
        "stderr": stderr,
        "error": None,
        "error_code": None,
    }


def _failed(error: str, error_code: str = "spawn_failed") -> dict[str, Any]:
    return {
        "ok": False,
        "returncode": None,
        "stdout": "",
        "stderr": "",
        "error": error,
        "error_code": error_code,
    }


class ProbeScript:
    """Scripted ``_run_command`` double; records every argv for read-only pins."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.units: dict[str, dict[str, dict[str, Any]]] = {}
        self.gpu_totals = _ok("0, GPU-A, 0, 12288\n")
        self.compute_apps = _ok("")

    def set_unit(
        self,
        unit: str,
        *,
        state: str = "active",
        state_rc: int = 0,
        main_pid: str = "1234",
        pid_rc: int = 0,
        state_result: dict[str, Any] | None = None,
        pid_result: dict[str, Any] | None = None,
    ) -> None:
        self.units[unit] = {
            "state": state_result
            if state_result is not None
            else _ok(f"{state}\n", state_rc),
            "pid": pid_result
            if pid_result is not None
            else _ok(f"{main_pid}\n", pid_rc),
        }

    async def __call__(self, argv: tuple[str, ...], timeout_s: float) -> dict[str, Any]:
        argv = tuple(argv)
        self.calls.append(argv)
        if argv[:2] == ("systemctl", "is-active"):
            unit = argv[2]
            return dict(self.units.get(unit, {}).get("state", _ok("inactive\n", 3)))
        if argv[:3] == ("systemctl", "show", "-p"):
            unit = argv[-1]
            return dict(self.units.get(unit, {}).get("pid", _ok("0\n", 0)))
        if argv[0] == "nvidia-smi":
            if argv[1].startswith("--query-gpu="):
                return dict(self.gpu_totals)
            if argv[1].startswith("--query-compute-apps="):
                return dict(self.compute_apps)
        return _failed(f"unexpected probe command {argv!r}")


class FakeHttp:
    """``httpx.MockTransport`` readiness double; records method, URL and header."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str]] = []
        self.probe_headers: list[str | None] = []
        self.responses: dict[str, Any] = {}
        self.default: Any = 200

    def install(self, monkeypatch: pytest.MonkeyPatch) -> FakeHttp:
        real_client = httpx.AsyncClient

        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append((request.method, str(request.url)))
            self.probe_headers.append(request.headers.get("X-Caretaker-Probe"))
            action = self.responses.get(str(request.url), self.default)
            if isinstance(action, BaseException):
                raise action
            if callable(action):
                return action(request)
            return httpx.Response(int(action))

        def factory(timeout_s: float) -> httpx.AsyncClient:
            return real_client(
                transport=httpx.MockTransport(handler),
                timeout=timeout_s,
                follow_redirects=False,
            )

        monkeypatch.setattr(apps_mod, "_http_client", factory)
        return self


def _write_registry(tmp_path: Path, data: Any, name: str = "apps.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _write_raw(tmp_path: Path, raw: str, name: str = "apps.json") -> Path:
    path = tmp_path / name
    path.write_text(raw, encoding="utf-8")
    return path


def _entry(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": "Test App",
        "unit": "test-app.service",
        "host": "local",
        "process_match": ["TestApp"],
        "vram_mb": 100,
    }
    entry.update(overrides)
    return entry


def _configure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, apps: dict[str, Any]
) -> Path:
    path = _write_registry(tmp_path, {"apps": apps})
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(path))
    return path


def _configure_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **overrides: Any
) -> Path:
    return _configure(monkeypatch, tmp_path, {"alpha": _entry(**overrides)})


def _codes(result: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [
        (err.get("error"), err.get("app"), err.get("field"))
        for err in result["errors"]
    ]


def _assert_read_only_commands(calls: list[tuple[str, ...]]) -> None:
    for argv in calls:
        if argv[0] == "systemctl":
            assert argv[1] in ("is-active", "show"), argv
            if argv[1] == "show":
                assert argv[2:4] == ("-p", "MainPID"), argv
            else:
                assert len(argv) == 3, argv
        elif argv[0] == "nvidia-smi":
            assert argv[1] in (
                "--query-gpu=index,uuid,memory.used,memory.total",
                "--query-compute-apps=pid,process_name,used_gpu_memory,gpu_uuid",
            ), argv
            assert argv[2:] == ("--format=csv,noheader,nounits",), argv
        else:
            raise AssertionError(f"unexpected probe command {argv!r}")
        joined = " ".join(argv).lower()
        for forbidden in ("sudo", " ssh", "start", "stop", "restart", "enable", "disable", "mask"):
            assert forbidden not in joined, argv


async def _route_get(path: str, headers: dict[str, str] | None = None) -> httpx.Response:
    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://caretaker") as client:
        return await client.get(path, headers=headers or {})


@pytest.fixture
def probes(monkeypatch: pytest.MonkeyPatch) -> tuple[ProbeScript, FakeHttp]:
    script = ProbeScript()
    monkeypatch.setattr(apps_mod, "_run_command", script)
    http = FakeHttp().install(monkeypatch)
    return script, http


# --------------------------------------------------------------- registry config
def test_unset_and_blank_registry_is_unconfigured(monkeypatch):
    monkeypatch.delenv(apps_mod.APPS_FILE_ENV, raising=False)
    assert apps_mod.load_registry() == {
        "configured": False,
        "path": None,
        "apps": {},
        "errors": [],
    }
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, "   ")
    assert apps_mod.load_registry()["configured"] is False


@pytest.mark.asyncio
async def test_status_with_unset_registry_reports_no_apps_and_no_error(monkeypatch, probes):
    script, _http = probes
    monkeypatch.delenv(apps_mod.APPS_FILE_ENV, raising=False)
    snapshot = await apps_mod.status()
    assert snapshot["ok"] is True
    assert snapshot["configured"] is False
    assert snapshot["registry_file"] is None
    assert snapshot["apps"] == {}
    assert snapshot["errors"] == []
    assert snapshot["gpus"] == [
        {
            "index": 0,
            "used_mb": 0,
            "total_mb": 12288,
            "compute_apps_mb": 0,
            "residual_mb": 0,
        }
    ]
    assert snapshot["gpu_residents"] == []
    assert "slice 3" in snapshot["slice"]
    assert "slice 3a" in snapshot["slice"]
    assert "slice 3b" in snapshot["slice"]
    # Unset means unconfigured: no per-app probes, only the live GPU queries.
    assert all(argv[0] == "nvidia-smi" for argv in script.calls)


def test_registry_env_is_read_at_call_time(monkeypatch, tmp_path):
    monkeypatch.delenv(apps_mod.APPS_FILE_ENV, raising=False)
    assert apps_mod.load_registry()["configured"] is False
    first_path = _write_registry(
        tmp_path, {"apps": {"alpha": _entry(unit="alpha.service")}}, "first.json"
    )
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(first_path))
    first = apps_mod.load_registry()
    assert first["configured"] is True
    assert set(first["apps"]) == {"alpha"}
    second_path = _write_registry(
        tmp_path, {"apps": {"beta": _entry(unit="beta.service")}}, "second.json"
    )
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(second_path))
    second = apps_mod.load_registry()
    assert second["configured"] is True
    assert set(second["apps"]) == {"beta"}
    monkeypatch.delenv(apps_mod.APPS_FILE_ENV, raising=False)
    assert apps_mod.load_registry()["configured"] is False


@pytest.mark.asyncio
async def test_status_reads_registry_env_at_call_time(monkeypatch, tmp_path, probes):
    script, _http = probes
    monkeypatch.delenv(apps_mod.APPS_FILE_ENV, raising=False)
    assert (await apps_mod.status())["configured"] is False
    _configure_one(monkeypatch, tmp_path, unit="alpha.service")
    script.set_unit("alpha.service", main_pid="4242")
    snapshot = await apps_mod.status()
    assert snapshot["configured"] is True
    assert snapshot["apps"]["alpha"]["main_pid"] == 4242


def test_missing_registry_file_is_a_typed_error(monkeypatch, tmp_path):
    missing = tmp_path / "no-such-registry.json"
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(missing))
    result = apps_mod.load_registry()
    assert result["configured"] is False
    assert result["apps"] == {}
    assert result["path"] == str(missing)
    assert [e["error"] for e in result["errors"]] == ["apps_file_not_found"]
    assert result["errors"][0]["path"] == str(missing)


@pytest.mark.asyncio
async def test_unresolvable_tilde_user_registry_path_is_a_typed_error(
    monkeypatch, tmp_path, probes
):
    _script, http = probes
    monkeypatch.chdir(tmp_path)
    raw = "~no_such_user_108/apps.json"
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, raw)
    path = apps_mod.registry_file_path()
    assert path is not None
    assert str(path) == raw  # literal fallback, not an expanduser crash
    result = apps_mod.load_registry()
    assert result["configured"] is False
    assert result["path"] == raw
    assert result["apps"] == {}
    assert [e["error"] for e in result["errors"]] == ["apps_file_not_found"]
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    response = await _route_get("/apps/status", AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["configured"] is False
    assert body["apps"] == {}
    assert [e["error"] for e in body["errors"]] == ["apps_file_not_found"]
    assert http.requests == []


def test_malformed_registry_json_is_a_typed_error(monkeypatch, tmp_path):
    path = _write_raw(tmp_path, "{ not json")
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(path))
    result = apps_mod.load_registry()
    assert result["configured"] is False
    assert result["apps"] == {}
    assert [e["error"] for e in result["errors"]] == ["apps_file_invalid_json"]
    assert result["errors"][0]["path"] == str(path)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw",
    [
        '{"apps": {"huge": {"unit": "huge.service", "vram_mb": '
        + "9" * 5000
        + "}}}",
        "[" * 100_000 + "]" * 100_000,
    ],
)
async def test_unparseable_registry_json_is_a_typed_error_not_a_crash(
    monkeypatch, tmp_path, probes, raw
):
    _script, http = probes
    path = _write_raw(tmp_path, raw)
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(path))
    result = apps_mod.load_registry()
    assert result["configured"] is False
    assert result["apps"] == {}
    assert [e["error"] for e in result["errors"]] == ["apps_file_invalid_json"]
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    response = await _route_get("/apps/status", AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["configured"] is False
    assert body["apps"] == {}
    assert [e["error"] for e in body["errors"]] == ["apps_file_invalid_json"]
    assert http.requests == []


@pytest.mark.parametrize(
    "raw",
    [
        "[]",
        '"text"',
        "3",
        '{"apps": "not-an-object"}',
        '{"apps": 3}',
    ],
)
def test_registry_wrong_shape_is_a_typed_error(monkeypatch, tmp_path, raw):
    path = _write_raw(tmp_path, raw)
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(path))
    result = apps_mod.load_registry()
    assert result["configured"] is False
    assert result["apps"] == {}
    assert [e["error"] for e in result["errors"]] == ["apps_file_invalid_shape"]


def test_invalid_entries_are_reported_while_valid_entries_still_report(
    monkeypatch, tmp_path
):
    bad: dict[str, Any] = {
        "no_unit": {"name": "No unit", "process_match": ["x"]},
        "bad_url": _entry(ready_url="ftp://127.0.0.1:18001/mcp"),
        "no_scheme_url": _entry(ready_url="127.0.0.1:18001/mcp"),
        "empty_host_url": _entry(ready_url="http:///mcp"),
        "neg_vram": _entry(vram_mb=-1),
        "neg_idle": _entry(idle_seconds=-0.5),
        "neg_rank": _entry(eviction_rank=-2),
        "bool_vram": _entry(vram_mb=True),
        "string_idle": _entry(idle_seconds="600"),
        "float_rank": _entry(eviction_rank=1.0),
        "match_not_list": _entry(process_match="UnrealEditor"),
        "match_blank": _entry(process_match=[""]),
        "bad_host": _entry(host="winpc245"),
        "bad_unit": _entry(unit="--all"),
        "id_mismatch": {**_entry(), "id": "other-id"},
        "not_an_object": "nope",
    }
    apps: dict[str, Any] = {**bad, "good": _entry(unit="good.service")}
    path = _write_registry(tmp_path, {"apps": apps})
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(path))
    result = apps_mod.load_registry()
    assert result["configured"] is True
    assert set(result["apps"]) == {"good"}
    assert result["apps"]["good"]["unit"] == "good.service"
    codes = _codes(result)
    for app_id, field in (
        ("no_unit", "unit"),
        ("bad_url", "ready_url"),
        ("no_scheme_url", "ready_url"),
        ("empty_host_url", "ready_url"),
        ("neg_vram", "vram_mb"),
        ("neg_idle", "idle_seconds"),
        ("neg_rank", "eviction_rank"),
        ("bool_vram", "vram_mb"),
        ("string_idle", "idle_seconds"),
        ("float_rank", "eviction_rank"),
        ("match_not_list", "process_match"),
        ("match_blank", "process_match"),
        ("bad_unit", "unit"),
        ("id_mismatch", "id"),
        ("not_an_object", "entry"),
    ):
        assert ("invalid_app_entry", app_id, field) in codes
    assert ("unsupported_app_host", "bad_host", "host") in codes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_url",
    ["http://[::1/mcp", "http://[not-ipv6]/mcp"],
)
async def test_malformed_bracketed_ready_url_is_a_typed_entry_error(
    monkeypatch, tmp_path, probes, bad_url
):
    script, http = probes
    good_url = "http://127.0.0.1:18001/mcp"
    path = _write_registry(
        tmp_path,
        {
            "apps": {
                "bad": _entry(unit="bad.service", ready_url=bad_url),
                "good": _entry(unit="good.service", ready_url=good_url),
            }
        },
    )
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(path))
    script.set_unit("good.service", main_pid="123")
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    http.responses[good_url] = 405
    response = await _route_get("/apps/status", AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["configured"] is True
    assert set(body["apps"]) == {"good"}
    assert ("invalid_app_entry", "bad", "ready_url") in [
        (e.get("error"), e.get("app"), e.get("field")) for e in body["errors"]
    ]
    # The malformed entry is skipped, the valid entry is still monitored, and
    # the status route never crashes on the parser exception.
    assert body["apps"]["good"]["ready"] is True
    assert body["apps"]["good"]["http_status"] == 405
    assert http.requests == [("GET", good_url)]


@pytest.mark.asyncio
async def test_non_local_host_is_never_accepted_or_ssh_probed(monkeypatch, tmp_path, probes):
    script, http = probes
    _configure(monkeypatch, tmp_path, {"remote": _entry(host="winpc245")})
    result = apps_mod.load_registry()
    assert result["apps"] == {}
    assert ("unsupported_app_host", "remote", "host") in _codes(result)
    snapshot = await apps_mod.status()
    assert snapshot["apps"] == {}
    assert all(argv[0] == "nvidia-smi" for argv in script.calls)
    assert http.requests == []


def test_huge_numeric_value_is_a_typed_error_not_a_crash(monkeypatch, tmp_path):
    raw = (
        '{"apps": {"huge": {"unit": "huge.service", "vram_mb": '
        + "9" * 400
        + "}}}"
    )
    path = _write_raw(tmp_path, raw)
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(path))
    result = apps_mod.load_registry()
    assert result["configured"] is True
    assert result["apps"] == {}
    assert ("invalid_app_entry", "huge", "vram_mb") in _codes(result)


def test_list_form_uses_id_field_and_reports_duplicates(monkeypatch, tmp_path):
    data = {
        "apps": [
            _entry(id="alpha", unit="alpha.service"),
            _entry(id="beta", unit="beta.service"),
            _entry(id="alpha", unit="duplicate.service"),
            {"name": "no id"},
        ]
    }
    path = _write_registry(tmp_path, data)
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(path))
    result = apps_mod.load_registry()
    assert result["configured"] is True
    assert set(result["apps"]) == {"alpha", "beta"}
    assert result["apps"]["alpha"]["unit"] == "alpha.service"
    errors = _codes(result)
    assert ("duplicate_app_id", "alpha", None) in errors
    assert ("invalid_app_entry", "apps[3]", "id") in errors


def test_bare_id_keyed_registry_and_metadata_key_are_accepted(monkeypatch, tmp_path):
    path = _write_registry(
        tmp_path,
        {
            "_note": "ignored example metadata",
            "alpha": _entry(unit="alpha.service"),
        },
    )
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(path))
    result = apps_mod.load_registry()
    assert result["configured"] is True
    assert result["errors"] == []
    assert set(result["apps"]) == {"alpha"}


@pytest.mark.asyncio
async def test_stray_top_level_key_in_apps_shape_is_a_typed_error(
    monkeypatch, tmp_path, probes
):
    script, http = probes
    path = _write_registry(
        tmp_path,
        {
            "_meta": "allowed metadata",
            "stray": 1,
            "apps": {"alpha": _entry(unit="alpha.service")},
        },
    )
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(path))
    result = apps_mod.load_registry()
    assert result["configured"] is True
    assert set(result["apps"]) == {"alpha"}
    assert result["apps"]["alpha"]["unit"] == "alpha.service"
    stray = [e for e in result["errors"] if e["error"] == "unexpected_registry_key"]
    assert len(stray) == 1
    assert stray[0]["key"] == "stray"
    assert all(e.get("key") != "_meta" for e in result["errors"])
    script.set_unit("alpha.service", main_pid="123")
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    response = await _route_get("/apps/status", AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["configured"] is True
    assert set(body["apps"]) == {"alpha"}
    assert [e["error"] for e in body["errors"]] == ["unexpected_registry_key"]
    assert body["errors"][0]["key"] == "stray"
    assert http.requests == []


def test_bare_map_keeps_validating_non_metadata_keys_as_entries(
    monkeypatch, tmp_path
):
    path = _write_registry(
        tmp_path,
        {
            "_meta": "allowed metadata",
            "alpha": _entry(unit="alpha.service"),
            "stray": 1,
        },
    )
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(path))
    result = apps_mod.load_registry()
    assert result["configured"] is True
    assert set(result["apps"]) == {"alpha"}
    assert ("invalid_app_entry", "stray", "entry") in _codes(result)
    assert all(e["error"] != "unexpected_registry_key" for e in result["errors"])


def test_minimal_entry_defaults(monkeypatch, tmp_path):
    path = _write_registry(
        tmp_path, {"apps": {"minimal": {"unit": "minimal.service"}}}
    )
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(path))
    config = apps_mod.load_registry()["apps"]["minimal"]
    assert config == {
        "id": "minimal",
        "name": "minimal",
        "unit": "minimal.service",
        "host": "local",
        "ready_url": None,
        "process_match": [],
        "vram_mb": None,
        "idle_seconds": None,
        "eviction_rank": None,
        "observer": None,
    }


def test_example_registry_is_valid_and_not_auto_loaded(monkeypatch):
    example = Path(apps_mod.paths.APPS_EXAMPLE_FILE)
    assert example.is_file()
    assert example.name == "apps.example.json"
    monkeypatch.delenv(apps_mod.APPS_FILE_ENV, raising=False)
    assert apps_mod.load_registry()["apps"] == {}
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(example))
    result = apps_mod.load_registry()
    assert result["configured"] is True
    assert result["errors"] == []
    assert set(result["apps"]) == {"unreal", "blender", "godot", "unity"}
    unreal = result["apps"]["unreal"]
    assert unreal["unit"] == "unreal-editor-business-tycoon.service"
    assert unreal["ready_url"] == "http://127.0.0.1:18001/mcp"
    assert unreal["process_match"] == ["UnrealEditor"]
    assert unreal["vram_mb"] == 1436
    blender = result["apps"]["blender"]
    assert blender["unit"] == "blender-mcp.service"
    assert blender["ready_url"] is None  # no fixed MCP port yet
    assert blender["process_match"] == ["blender"]
    assert blender["vram_mb"] == 344
    godot = result["apps"]["godot"]
    assert godot["unit"] == "godot-mcp-kiem.service"
    assert godot["ready_url"] == "http://127.0.0.1:9080"
    assert godot["process_match"] == ["Godot_v4.8"]
    assert godot["vram_mb"] == 0
    unity = result["apps"]["unity"]
    assert unity["unit"] == "unity-mcp-kvm3.service"
    assert unity["ready_url"] == "http://127.0.0.1:18003/mcp"
    assert unity["process_match"] == ["Unity"]
    assert unity["vram_mb"] == 0
    assert all(app["host"] == "local" for app in result["apps"].values())
    assert all(app["idle_seconds"] == 600 for app in result["apps"].values())
    assert sorted(app["eviction_rank"] for app in result["apps"].values()) == [1, 2, 3, 4]


# ---------------------------------------------------------- A1 / A2 unit + PID
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state_output", "state_rc", "expected"),
    [
        ("active\n", 0, "active"),
        ("inactive\n", 3, "inactive"),
        ("failed\n", 3, "failed"),
        ("activating\n", 0, "activating"),
        ("unknown\n", 4, "unknown"),
    ],
)
async def test_a1_unit_state_is_parsed_never_guessed(
    monkeypatch, tmp_path, probes, state_output, state_rc, expected
):
    script, _http = probes
    _configure_one(monkeypatch, tmp_path, unit="alpha.service")
    script.set_unit(
        "alpha.service",
        state_result=_ok(state_output, state_rc),
        pid_result=_ok("4242\n"),
    )
    snapshot = await apps_mod.status()
    app = snapshot["apps"]["alpha"]
    assert app["unit_state"] == expected
    assert app["main_pid"] == 4242
    if expected == "unknown":
        assert "unknown" in (app["unit_state_reason"] or "")
        assert any(
            e["error"] == "unit_state_unknown" and e.get("app") == "alpha"
            for e in snapshot["errors"]
        )
    else:
        assert app["unit_state_reason"] is None
        assert [e for e in snapshot["errors"] if e.get("app") == "alpha"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state_result", "needle"),
    [
        (_ok("weird-state\n", 1), "unexpected systemctl is-active output"),
        (_ok("", 0), "systemctl is-active produced no output"),
        (_ok("unknown\n", 4), "reported unit state 'unknown'"),
    ],
)
async def test_a1_unexpected_or_unknown_state_is_unknown_with_reason(
    monkeypatch, tmp_path, probes, state_result, needle
):
    script, _http = probes
    _configure_one(monkeypatch, tmp_path, unit="alpha.service")
    script.set_unit("alpha.service", state_result=state_result, pid_result=_ok("77\n"))
    snapshot = await apps_mod.status()
    app = snapshot["apps"]["alpha"]
    assert app["unit_state"] == "unknown"
    assert needle in (app["unit_state_reason"] or "")
    assert app["main_pid"] == 77
    assert ("unit_state_unknown", "alpha", "unit_state") in _codes(snapshot)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "error_code", "needle"),
    [
        (
            _failed("systemctl did not answer within 5s", "timeout"),
            "unit_probe_timeout",
            "did not answer",
        ),
        (
            _failed("could not run systemctl: FileNotFoundError", "spawn_failed"),
            "unit_probe_failed",
            "could not run",
        ),
    ],
)
async def test_a1_failed_unit_probe_is_unknown_with_reason(
    monkeypatch, tmp_path, probes, result, error_code, needle
):
    script, _http = probes
    _configure_one(monkeypatch, tmp_path, unit="alpha.service")
    script.set_unit("alpha.service", state_result=result, pid_result=_ok("123\n"))
    snapshot = await apps_mod.status()
    app = snapshot["apps"]["alpha"]
    assert app["unit_state"] == "unknown"
    assert needle in (app["unit_state_reason"] or "")
    assert app["main_pid"] == 123
    assert (error_code, "alpha", "unit_state") in _codes(snapshot)


@pytest.mark.asyncio
async def test_a2_main_pid_zero_is_a_real_zero_not_unknown(monkeypatch, tmp_path, probes):
    script, _http = probes
    _configure_one(monkeypatch, tmp_path, unit="alpha.service")
    script.set_unit(
        "alpha.service",
        state_result=_ok("inactive\n", 3),
        pid_result=_ok("0\n", 0),
    )
    snapshot = await apps_mod.status()
    app = snapshot["apps"]["alpha"]
    assert app["unit_state"] == "inactive"
    assert app["main_pid"] == 0
    assert snapshot["errors"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pid_result", "error_code", "needle"),
    [
        (
            _failed("systemctl did not answer within 5s", "timeout"),
            "main_pid_probe_timeout",
            "did not answer",
        ),
        (
            _failed("could not run systemctl: FileNotFoundError", "spawn_failed"),
            "main_pid_probe_failed",
            "could not run",
        ),
        (
            _ok("garbage\n", 0),
            "main_pid_probe_failed",
            "non-integer",
        ),
        (
            _ok("-5\n", 0),
            "main_pid_probe_failed",
            "negative pid",
        ),
        (
            _ok("", 1, stderr="Unit alpha.service could not be found.\n"),
            "main_pid_probe_failed",
            "could not be found",
        ),
    ],
)
async def test_a2_main_pid_probe_failures_are_null_with_typed_error(
    monkeypatch, tmp_path, probes, pid_result, error_code, needle
):
    script, _http = probes
    _configure_one(monkeypatch, tmp_path, unit="alpha.service")
    script.set_unit(
        "alpha.service",
        state_result=_ok("active\n", 0),
        pid_result=pid_result,
    )
    snapshot = await apps_mod.status()
    app = snapshot["apps"]["alpha"]
    assert app["main_pid"] is None
    assert app["unit_state"] == "active"
    matching = [
        e
        for e in snapshot["errors"]
        if e.get("error") == error_code and e.get("app") == "alpha"
    ]
    assert len(matching) == 1
    assert needle in matching[0]["message"]


# ------------------------------------------------- A2/A3 per-PID VRAM + matching
@pytest.mark.asyncio
async def test_a2_a3_per_pid_vram_sum_and_blender_gui_vs_background_limits(
    monkeypatch, tmp_path, probes
):
    script, _http = probes
    path = _configure(
        monkeypatch,
        tmp_path,
        {
            "unreal": _entry(
                name="Unreal",
                unit="unreal.service",
                process_match=["UnrealEditor"],
                vram_mb=1436,
                ready_url="http://127.0.0.1:18001/mcp",
            ),
            "blender": _entry(
                name="Blender",
                unit="blender.service",
                process_match=["blender"],
                vram_mb=344,
            ),
        },
    )
    assert path.exists()
    script.set_unit("unreal.service", main_pid="2378908")
    script.set_unit("blender.service", main_pid="2988395")
    script.gpu_totals = _ok("0, GPU-A, 2400, 12288\n")
    script.compute_apps = _ok(
        "903610, frigate.detector:ov, 150, GPU-A\n"
        "904011, /usr/lib/ffmpeg/8.0/bin/ffmpeg, 356, GPU-A\n"
        "2378982, /opt/unreal-engine/UE_5.9/Engine/Binaries/Linux/UnrealEditor, 1436, GPU-A\n"
        "2988412, /opt/blender/5.3.1/blender, 344, GPU-A\n"
        "1772031, /opt/blender/5.3.1/blender, 60, GPU-A\n"
    )
    snapshot = await apps_mod.status()

    unreal = snapshot["apps"]["unreal"]
    assert unreal["main_pid"] == 2378908
    assert unreal["vram_mb"] == 1436  # the matched Unreal row, not the GPU total
    assert [p["pid"] for p in unreal["processes"]] == [2378982]
    assert unreal["processes"][0]["gpu"] == 0
    assert unreal["processes"][0]["is_main_pid"] is False

    blender = snapshot["apps"]["blender"]
    assert blender["main_pid"] == 2988395
    # Both rows share the executable name; slice 2 sums them per PID.
    assert blender["vram_mb"] == 344 + 60
    processes = {p["pid"]: p for p in blender["processes"]}
    assert set(processes) == {2988412, 1772031}
    assert all(
        p["process_name"] == "/opt/blender/5.3.1/blender" for p in processes.values()
    )
    # The unit MainPID is the xvfb-run wrapper, not the GPU row, so equality
    # marks neither row; nvidia-smi exposes pid/process_name/VRAM only, so the
    # GUI and ``blender --background`` rows are not distinguishable here. Both
    # are reported per PID and both count in the app's VRAM sum (not evicted).
    assert all(p["is_main_pid"] is False for p in processes.values())
    assert set(processes[2988412]) == {"pid", "process_name", "vram_mb", "gpu", "is_main_pid"}
    assert "background" not in json.dumps(processes)
    assert "role" not in processes[2988412]

    residents = {r["pid"]: r for r in snapshot["gpu_residents"]}
    assert len(residents) == 5
    assert residents[903610]["app"] is None  # Frigate fixed resident
    assert residents[904011]["app"] is None  # ffmpeg fixed resident
    assert residents[2378982]["app"] == "unreal"
    assert residents[2988412]["app"] == "blender"
    assert residents[1772031]["app"] == "blender"
    gpu = snapshot["gpus"][0]
    assert gpu["compute_apps_mb"] == 150 + 356 + 1436 + 344 + 60
    assert gpu["residual_mb"] == 2400 - gpu["compute_apps_mb"]
    assert snapshot["errors"] == []


@pytest.mark.asyncio
async def test_a2_main_pid_equality_is_the_only_available_row_distinction(
    monkeypatch, tmp_path, probes
):
    script, _http = probes
    _configure_one(
        monkeypatch,
        tmp_path,
        unit="unity.service",
        process_match=["Unity"],
        vram_mb=0,
    )
    script.set_unit("unity.service", main_pid="500")
    script.compute_apps = _ok(
        "500, /opt/Unity/Editor/Unity, 120, GPU-A\n"
        "501, /opt/Unity/Editor/Unity, 80, GPU-A\n"
    )
    snapshot = await apps_mod.status()
    processes = {p["pid"]: p for p in snapshot["apps"]["alpha"]["processes"]}
    assert processes[500]["is_main_pid"] is True
    assert processes[501]["is_main_pid"] is False
    assert snapshot["apps"]["alpha"]["vram_mb"] == 200


@pytest.mark.asyncio
async def test_overlapping_process_match_rows_are_owned_by_first_match(
    monkeypatch, tmp_path, probes
):
    script, _http = probes
    _configure(
        monkeypatch,
        tmp_path,
        {
            "a": _entry(unit="a.service", process_match=["UnrealEditor"]),
            "b": _entry(unit="b.service", process_match=["Unreal"]),
        },
    )
    script.set_unit("a.service", main_pid="10")
    script.set_unit("b.service", main_pid="20")
    script.gpu_totals = _ok("0, GPU-A, 500, 12288\n")
    script.compute_apps = _ok(
        "100, /opt/unreal-engine/UE_5.9/Engine/Binaries/Linux/UnrealEditor, 400, GPU-A\n"
        "300, frigate.detector:ov, 100, GPU-A\n"
    )
    snapshot = await apps_mod.status()
    owned = [row for row in snapshot["gpu_residents"] if row["pid"] == 100]
    assert len(owned) == 1
    assert owned[0]["app"] == "a"  # first matching registry entry owns the row
    app_a = snapshot["apps"]["a"]
    app_b = snapshot["apps"]["b"]
    assert [p["pid"] for p in app_a["processes"]] == [100]
    assert app_a["vram_mb"] == 400
    assert app_b["processes"] == []
    # process_match is configured on b but owns no row: measured 0, not null.
    assert app_b["vram_mb"] == 0
    # No double count: per-app totals sum to the single owned row, and the
    # per-GPU attribution equals 400 + 100 (Frigate), residual 0.
    assert app_a["vram_mb"] + app_b["vram_mb"] == 400
    gpu = snapshot["gpus"][0]
    assert gpu["compute_apps_mb"] == 500
    assert gpu["residual_mb"] == 0
    assert snapshot["errors"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "error_code", "needle"),
    [
        (
            _failed("could not run nvidia-smi: FileNotFoundError", "spawn_failed"),
            "nvidia_smi_failed",
            "could not run",
        ),
        (
            _failed("nvidia-smi did not answer within 5s", "timeout"),
            "nvidia_smi_timeout",
            "did not answer",
        ),
        (
            _ok("", 2, stderr="NVIDIA-SMI has failed\n"),
            "nvidia_smi_failed",
            "exited with status 2",
        ),
    ],
)
async def test_a3_nvidia_smi_failure_gives_null_vram_not_zero(
    monkeypatch, tmp_path, probes, result, error_code, needle
):
    script, _http = probes
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", process_match=["TestApp"])
    script.set_unit("alpha.service", main_pid="100")
    script.compute_apps = result
    snapshot = await apps_mod.status()
    app = snapshot["apps"]["alpha"]
    assert app["vram_mb"] is None  # honest null, never 0
    assert app["vram_estimate_mb"] == 100
    assert app["processes"] == []
    assert snapshot["gpu_residents"] == []
    assert snapshot["gpus"][0]["compute_apps_mb"] is None
    assert snapshot["gpus"][0]["residual_mb"] is None
    matching = [
        e
        for e in snapshot["errors"]
        if e.get("error") == error_code and e.get("probe") == "compute_apps"
    ]
    assert len(matching) == 1
    assert needle in matching[0]["message"]


@pytest.mark.asyncio
async def test_a3_gpu_totals_failure_keeps_per_pid_vram_but_no_residual(
    monkeypatch, tmp_path, probes
):
    script, _http = probes
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", process_match=["TestApp"])
    script.set_unit("alpha.service", main_pid="100")
    script.gpu_totals = _failed("could not run nvidia-smi", "spawn_failed")
    script.compute_apps = _ok("100, /opt/TestApp, 250, GPU-A\n")
    snapshot = await apps_mod.status()
    assert snapshot["gpus"] == []
    app = snapshot["apps"]["alpha"]
    # The per-PID query succeeded, so the per-app number is still honest.
    assert app["vram_mb"] == 250
    assert snapshot["gpu_residents"] == [
        {
            "pid": 100,
            "process_name": "/opt/TestApp",
            "vram_mb": 250,
            "gpu": None,
            "app": "alpha",
        }
    ]
    assert ("nvidia_smi_failed", "gpus") in [
        (e.get("error"), e.get("probe")) for e in snapshot["errors"]
    ]


@pytest.mark.asyncio
async def test_missing_process_match_reports_unknown_vram_not_zero(
    monkeypatch, tmp_path, probes
):
    script, _http = probes
    path = _write_registry(tmp_path, {"apps": {"minimal": {"unit": "minimal.service"}}})
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(path))
    script.set_unit("minimal.service", main_pid="10")
    script.gpu_totals = _ok("0, GPU-A, 500, 12288\n")
    script.compute_apps = _ok("100, /opt/SomeApp, 500, GPU-A\n")
    snapshot = await apps_mod.status()
    app = snapshot["apps"]["minimal"]
    assert app["process_match"] == []
    assert app["vram_mb"] is None  # unknown: no pattern to attribute rows
    assert app["processes"] == []
    assert snapshot["gpu_residents"][0]["app"] is None

    # A configured process_match with no owned row is a measured zero.
    _configure_one(
        monkeypatch, tmp_path, unit="alpha.service", process_match=["NoSuchApp"]
    )
    script.set_unit("alpha.service", main_pid="11")
    snapshot = await apps_mod.status()
    assert snapshot["apps"]["alpha"]["vram_mb"] == 0
    assert snapshot["apps"]["alpha"]["processes"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("gpu_totals", "compute_apps", "probe", "expected_error"),
    [
        (_ok("0, GPU-A, lots, 12288\n"), _ok(""), "gpus", "nvidia_smi_parse_error"),
        (
            _ok("not, enough, columns\n"),
            _ok(""),
            "gpus",
            "nvidia_smi_parse_error",
        ),
        (_ok(""), _ok(""), "gpus", "nvidia_smi_no_gpus"),
        (
            _ok("0, GPU-A, 0, 12288\n1, GPU-A, 0, 12288\n"),
            _ok(""),
            "gpus",
            "nvidia_smi_parse_error",
        ),
        (
            _ok("0, GPU-A, 0, 12288\n0, GPU-B, 0, 12288\n"),
            _ok(""),
            "gpus",
            "nvidia_smi_parse_error",
        ),
        (
            _ok("0, GPU-A, 0, 12288\n"),
            _ok("1, TestApp, 5\n"),
            "compute_apps",
            "nvidia_smi_parse_error",
        ),
        (
            _ok("0, GPU-A, 0, 12288\n"),
            _ok("1, TestApp, lots, GPU-A\n"),
            "compute_apps",
            "nvidia_smi_parse_error",
        ),
        (
            _ok("0, GPU-A, 0, 12288\n"),
            _ok("bad-pid, TestApp, 5, GPU-A\n"),
            "compute_apps",
            "nvidia_smi_parse_error",
        ),
        (
            _ok("0, GPU-A, 0, 12288\n"),
            _ok("1, TestApp, 5, \n"),
            "compute_apps",
            "nvidia_smi_parse_error",
        ),
    ],
)
async def test_malformed_nvidia_smi_output_is_a_typed_error(
    monkeypatch, tmp_path, probes, gpu_totals, compute_apps, probe, expected_error
):
    script, _http = probes
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", process_match=["TestApp"])
    script.set_unit("alpha.service", main_pid="100")
    script.gpu_totals = gpu_totals
    script.compute_apps = compute_apps
    snapshot = await apps_mod.status()
    assert any(
        e["error"] == expected_error and e.get("probe") == probe
        for e in snapshot["errors"]
    )
    if probe == "compute_apps":
        assert snapshot["apps"]["alpha"]["vram_mb"] is None
        assert snapshot["gpu_residents"] == []
        assert snapshot["gpus"][0]["residual_mb"] is None
    else:
        assert snapshot["gpus"] == []


@pytest.mark.asyncio
async def test_empty_compute_apps_output_is_valid_empty(
    monkeypatch, tmp_path, probes
):
    script, _http = probes
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", process_match=["TestApp"])
    script.set_unit("alpha.service", main_pid="100")
    script.gpu_totals = _ok("0, GPU-A, 500, 12288\n")
    script.compute_apps = _ok("")  # empty resident list is valid, not an error
    snapshot = await apps_mod.status()
    assert snapshot["errors"] == []
    assert snapshot["gpu_residents"] == []
    assert snapshot["apps"]["alpha"]["processes"] == []
    assert snapshot["apps"]["alpha"]["vram_mb"] == 0  # process_match configured
    assert snapshot["gpus"][0]["compute_apps_mb"] == 0
    assert snapshot["gpus"][0]["residual_mb"] == 500


# ---------------------------------------------- _run_command subprocess runner
class FakeProbeProcess:
    """Minimal process double for exercising ``apps._run_command`` directly."""

    def __init__(
        self,
        *,
        stdout: bytes = b"",
        stderr: bytes = b"",
        returncode: int = 0,
        hang: bool = False,
    ) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.hang = hang
        self.killed = 0
        self.wait_calls = 0
        self.started: asyncio.Event | None = None

    async def communicate(self) -> tuple[bytes, bytes]:
        if self.started is not None:
            self.started.set()
        if self.hang:
            await asyncio.Event().wait()
        return self.stdout, self.stderr

    def kill(self) -> None:
        self.killed += 1

    async def wait(self) -> int:
        self.wait_calls += 1
        return self.returncode


@pytest.mark.asyncio
async def test_run_command_timeout_kills_and_reaps_hung_child(monkeypatch):
    proc = FakeProbeProcess(hang=True)
    exec_calls: list[tuple[str, ...]] = []

    async def fake_exec(*args, **kwargs):
        exec_calls.append(args)
        return proc

    monkeypatch.setattr(apps_mod.asyncio, "create_subprocess_exec", fake_exec)
    argv = (
        "nvidia-smi",
        "--query-gpu=index,uuid,memory.used,memory.total",
        "--format=csv,noheader",
    )
    result = await apps_mod._run_command(argv, timeout_s=0.01)
    assert result["ok"] is False
    assert result["error_code"] == "timeout"
    assert result["returncode"] is None
    assert result["stdout"] == ""
    assert result["stderr"] == ""
    assert "nvidia-smi" in result["error"]
    assert "did not answer within 0.01s" in result["error"]
    assert proc.killed == 1
    assert proc.wait_calls == 1
    assert exec_calls == [argv]


@pytest.mark.asyncio
async def test_run_command_spawn_failure_is_typed(monkeypatch):
    async def fake_exec(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(apps_mod.asyncio, "create_subprocess_exec", fake_exec)
    result = await apps_mod._run_command(("nvidia-smi", "--query-gpu=index"), timeout_s=0.01)
    assert result["ok"] is False
    assert result["error_code"] == "spawn_failed"
    assert result["returncode"] is None
    assert "could not run nvidia-smi" in result["error"]
    assert "nvidia-smi" in result["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("returncode", [0, 3])
async def test_run_command_preserves_output_and_returncode(monkeypatch, returncode):
    proc = FakeProbeProcess(
        stdout=b"out\n", stderr=b"warn\n", returncode=returncode
    )

    async def fake_exec(*args, **kwargs):
        return proc

    monkeypatch.setattr(apps_mod.asyncio, "create_subprocess_exec", fake_exec)
    result = await apps_mod._run_command(
        ("systemctl", "is-active", "alpha.service"), timeout_s=1.0
    )
    assert result == {
        "ok": True,
        "returncode": returncode,
        "stdout": "out\n",
        "stderr": "warn\n",
        "error": None,
        "error_code": None,
    }
    assert proc.killed == 0
    assert proc.wait_calls == 0


@pytest.mark.asyncio
async def test_run_command_cancellation_kills_child_and_propagates(monkeypatch):
    proc = FakeProbeProcess(hang=True)
    proc.started = asyncio.Event()

    async def fake_exec(*args, **kwargs):
        return proc

    monkeypatch.setattr(apps_mod.asyncio, "create_subprocess_exec", fake_exec)
    task = asyncio.create_task(apps_mod._run_command(("nvidia-smi",), timeout_s=60.0))
    await asyncio.wait_for(proc.started.wait(), timeout=1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert proc.killed == 1
    assert proc.wait_calls == 1


# ----------------------------------------------------------------- A4 readiness
@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [200, 401, 405, 406])
async def test_a4_ready_probe_is_get_and_any_http_status_answers(
    monkeypatch, tmp_path, probes, status_code
):
    script, http = probes
    url = "http://127.0.0.1:18001/mcp"
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", ready_url=url)
    script.set_unit("alpha.service", main_pid="111")
    http.responses[url] = status_code
    snapshot = await apps_mod.status()
    app = snapshot["apps"]["alpha"]
    assert app["ready"] is True
    assert app["http_status"] == status_code
    assert app["ready_reason"] is None
    assert http.requests == [("GET", url)]
    assert all(method == "GET" for method, _ in http.requests)
    assert http.probe_headers == [apps_mod.READINESS_PROBE_HEADER_VALUE]
    assert snapshot["apps"]["alpha"]["ready_url"] == url


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "needle"),
    [
        (httpx.ConnectError("synthetic unreachable"), "ConnectError"),
        (httpx.ReadTimeout("synthetic timeout"), "ReadTimeout"),
        (httpx.ConnectTimeout("synthetic connect timeout"), "ConnectTimeout"),
    ],
)
async def test_a4_unreachable_or_timed_out_probe_is_false_with_reason(
    monkeypatch, tmp_path, probes, exc, needle
):
    script, http = probes
    url = "http://127.0.0.1:9080"
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", ready_url=url)
    script.set_unit("alpha.service", main_pid="111")
    http.responses[url] = exc
    snapshot = await apps_mod.status()
    app = snapshot["apps"]["alpha"]
    assert app["ready"] is False
    assert app["http_status"] is None
    assert needle in (app["ready_reason"] or "")
    # Even a failed probe was a GET, never a POST/MCP initialize.
    assert http.requests == [("GET", url)]
    assert http.probe_headers == [apps_mod.READINESS_PROBE_HEADER_VALUE]


@pytest.mark.asyncio
async def test_a4_unset_ready_url_is_null_with_reason_and_no_http_probe(
    monkeypatch, tmp_path, probes
):
    script, http = probes
    _configure_one(monkeypatch, tmp_path, unit="alpha.service")
    script.set_unit("alpha.service", main_pid="111")
    snapshot = await apps_mod.status()
    app = snapshot["apps"]["alpha"]
    assert app["ready"] is None
    assert app["http_status"] is None
    assert app["ready_reason"] == "no ready_url configured"
    assert http.requests == []
    assert http.probe_headers == []


@pytest.mark.asyncio
async def test_a4_hanging_probe_is_wall_clock_bounded(monkeypatch, tmp_path, probes):
    script, http = probes
    monkeypatch.setattr(apps_mod, "_READY_PROBE_TIMEOUT_S", 0.05)
    url = "http://127.0.0.1:18001/mcp"
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", ready_url=url)
    script.set_unit("alpha.service", main_pid="111")

    async def trickle(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(60)  # never answers headers within the wall-clock bound
        return httpx.Response(200)

    http.responses[url] = trickle
    started = time.monotonic()
    snapshot = await asyncio.wait_for(apps_mod.status(), timeout=1.0)
    assert time.monotonic() - started < 1.0
    app = snapshot["apps"]["alpha"]
    assert app["ready"] is False
    assert app["http_status"] is None
    reason = app["ready_reason"] or ""
    assert "TimeoutError" in reason or "timeout" in reason.lower()
    assert http.requests == [("GET", url)]
    assert http.probe_headers == [apps_mod.READINESS_PROBE_HEADER_VALUE]


@pytest.mark.asyncio
async def test_readiness_probe_ignores_env_proxies(monkeypatch):
    url = "http://127.0.0.1:18001/mcp"
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")
    seen: list[tuple[str, str, str | None]] = []
    seen_kwargs: dict[str, Any] = {}
    real_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            (request.method, str(request.url), request.headers.get("X-Caretaker-Probe"))
        )
        return httpx.Response(401)

    def factory(**kwargs: Any) -> httpx.AsyncClient:
        seen_kwargs.update(kwargs)
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    # Exercise the production `_http_client` constructor while intercepting the
    # transport: a dead env proxy must not divert the request away from ready_url.
    monkeypatch.setattr(apps_mod.httpx, "AsyncClient", factory)
    result = await apps_mod._probe_ready(url)
    assert seen_kwargs.get("trust_env") is False
    assert seen_kwargs.get("follow_redirects") is False
    assert result == {"ready": True, "http_status": 401, "ready_reason": None}
    assert seen == [("GET", url, apps_mod.READINESS_PROBE_HEADER_VALUE)]


# --------------------------------------------------------- A8 live GPU arithmetic
@pytest.mark.asyncio
async def test_a8_gpu_totals_full_residents_and_residual_arithmetic(
    monkeypatch, tmp_path, probes
):
    script, _http = probes
    _configure(
        monkeypatch,
        tmp_path,
        {
            "unreal": _entry(
                unit="unreal.service",
                process_match=["UnrealEditor"],
                vram_mb=1436,
            ),
            "blender": _entry(
                unit="blender.service",
                process_match=["blender"],
                vram_mb=344,
            ),
        },
    )
    script.set_unit("unreal.service", main_pid="2378908")
    script.set_unit("blender.service", main_pid="2988395")
    script.gpu_totals = _ok(
        "0, GPU-A, 2771, 12288\n"
        "1, GPU-B, 208, 16311\n"
    )
    script.compute_apps = _ok(
        "903610, frigate.detector:ov, 150, GPU-A\n"
        "904011, /usr/lib/ffmpeg/8.0/bin/ffmpeg, 356, GPU-A\n"
        "2378982, /opt/unreal-engine/UE_5.9/Engine/Binaries/Linux/UnrealEditor, 1436, GPU-A\n"
        "2988412, /opt/blender/5.3.1/blender, 344, GPU-A\n"
        "999999, /home/gamedev/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome, 400, GPU-A\n"
        "610857, /opt/unreal-engine/UE_5.9/Engine/Binaries/Linux/UnrealEditor, 97, GPU-B\n"
    )
    snapshot = await apps_mod.status()
    gpus = {gpu["index"]: gpu for gpu in snapshot["gpus"]}
    assert gpus[0]["used_mb"] == 2771
    assert gpus[0]["total_mb"] == 12288
    assert gpus[0]["compute_apps_mb"] == 150 + 356 + 1436 + 344 + 400
    assert gpus[0]["residual_mb"] == 2771 - 2686 == 85
    assert gpus[1]["used_mb"] == 208
    assert gpus[1]["compute_apps_mb"] == 97
    assert gpus[1]["residual_mb"] == 208 - 97 == 111
    assert snapshot["gpu_residual_note"].startswith(
        "residual_mb = used_mb - compute_apps_mb"
    )
    assert snapshot["gpu_residual_note"].endswith("never evicted")
    residents = snapshot["gpu_residents"]
    assert len(residents) == 6
    by_pid = {row["pid"]: row for row in residents}
    assert by_pid[903610] == {
        "pid": 903610,
        "process_name": "frigate.detector:ov",
        "vram_mb": 150,
        "gpu": 0,
        "app": None,
    }
    assert by_pid[904011]["app"] is None
    assert by_pid[999999]["app"] is None  # transient unmanaged consumer
    assert by_pid[999999]["gpu"] == 0
    assert by_pid[2378982]["app"] == "unreal"
    assert by_pid[610857]["app"] == "unreal"
    assert by_pid[610857]["gpu"] == 1
    assert by_pid[2988412]["app"] == "blender"
    # Per-app vram is the sum of its matched rows (both UnrealEditor rows),
    # never a GPU total and never a per-GPU subset.
    assert snapshot["apps"]["unreal"]["vram_mb"] == 1436 + 97
    assert snapshot["apps"]["blender"]["vram_mb"] == 344
    assert all("evictable" not in row for row in residents)
    assert snapshot["errors"] == []


@pytest.mark.asyncio
async def test_a8_unmapped_gpu_uuid_withholds_residual_arithmetic(
    monkeypatch, tmp_path, probes
):
    script, _http = probes
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", process_match=["TestApp"])
    script.set_unit("alpha.service", main_pid="100")
    script.gpu_totals = _ok("0, GPU-A, 500, 12288\n")
    script.compute_apps = _ok("100, /opt/TestApp, 200, GPU-UNKNOWN\n")
    snapshot = await apps_mod.status()
    gpu = snapshot["gpus"][0]
    assert gpu["compute_apps_mb"] is None
    assert gpu["residual_mb"] is None
    assert snapshot["gpu_residents"][0]["gpu"] is None
    assert snapshot["apps"]["alpha"]["vram_mb"] == 200
    assert any(e["error"] == "gpu_attribution_incomplete" for e in snapshot["errors"])


@pytest.mark.asyncio
async def test_gpu_residual_never_negative_clamped_or_fabricated(
    monkeypatch, tmp_path, probes
):
    script, _http = probes
    _configure_one(monkeypatch, tmp_path, unit="alpha.service", process_match=["TestApp"])
    script.set_unit("alpha.service", main_pid="100")
    script.gpu_totals = _ok("0, GPU-A, 100, 12288\n")
    script.compute_apps = _ok(
        "100, /opt/TestApp, 150, GPU-A\n"
        "101, /usr/bin/ffmpeg, 50, GPU-A\n"
    )
    snapshot = await apps_mod.status()
    gpu = snapshot["gpus"][0]
    assert gpu["compute_apps_mb"] == 200
    # The arithmetic is reported as-is: a negative residual means the two
    # probes disagreed, and it is not silently clamped to 0.
    assert gpu["residual_mb"] == -100


# ------------------------------------------------------------- read-only surface
@pytest.mark.asyncio
async def test_monitor_is_read_only_side_effect_free_and_creates_no_lease(
    monkeypatch, tmp_path, probes
):
    script, http = probes
    url_a = "http://127.0.0.1:18001/mcp"
    url_b = "http://127.0.0.1:9080"
    _configure(
        monkeypatch,
        tmp_path,
        {
            "alpha": _entry(
                unit="alpha.service",
                process_match=["TestApp"],
                ready_url=url_a,
            ),
            "beta": _entry(
                unit="beta.service",
                process_match=["OtherApp"],
                ready_url=url_b,
            ),
        },
    )
    script.set_unit("alpha.service", main_pid="100")
    script.set_unit("beta.service", main_pid="200")
    script.gpu_totals = _ok("0, GPU-A, 500, 12288\n")
    script.compute_apps = _ok(
        "100, /opt/TestApp, 200, GPU-A\n"
        "200, /opt/OtherApp, 100, GPU-A\n"
        "300, frigate.detector:ov, 150, GPU-A\n"
    )
    http.responses[url_a] = 405
    http.responses[url_b] = 401
    first = await apps_mod.status()
    second = await apps_mod.status()

    _assert_read_only_commands(script.calls)
    assert len(script.calls) == 2 * (2 * 2 + 2)  # per app 2 systemctl + 2 nvidia-smi
    # The control API route itself never sees a lifecycle verb or sudo.
    assert not any(len(argv) > 1 and argv[1] in ("start", "stop", "restart") for argv in script.calls)
    assert all(method == "GET" for method, _ in http.requests)
    assert [url for _, url in http.requests] == [url_a, url_b, url_a, url_b]
    for snapshot in (first, second):
        assert snapshot["ok"] is True
        assert snapshot["configured"] is True
        assert snapshot["errors"] == []
        assert "slice 3" in snapshot["slice"]
        for app in snapshot["apps"].values():
            assert app["lease"] is None
            assert app["last_activity"] is None
            assert app["observer"] == {
                "configured": False,
                "enabled": False,
                "running": False,
                "listen_host": None,
                "listen_port": None,
                "listen": None,
                "upstream_url": None,
                "error": None,
            }
        assert snapshot["apps"]["alpha"]["vram_mb"] == 200
        assert snapshot["apps"]["beta"]["vram_mb"] == 100
    # Repeated calls are side-effect free: same structural snapshot (minus "at").
    def strip(snap: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in snap.items() if key != "at"}

    assert strip(first) == strip(second)


@pytest.mark.asyncio
async def test_idle_seconds_and_eviction_rank_are_recorded_without_creating_a_lease(
    monkeypatch, tmp_path, probes
):
    script, _http = probes
    _configure_one(
        monkeypatch,
        tmp_path,
        unit="alpha.service",
        idle_seconds=900,
        eviction_rank=2,
    )
    script.set_unit("alpha.service", main_pid="111")
    snapshot = await apps_mod.status()
    app = snapshot["apps"]["alpha"]
    assert app["idle_seconds"] == 900
    assert app["eviction_rank"] == 2
    assert app["lease"] is None
    assert app["last_activity"] is None
    # Status never writes lease/idle state; the probe surface has no
    # touch/evict call (all recorded commands are read-only).
    _assert_read_only_commands(script.calls)


# ----------------------------------------------------------------- route contract
@pytest.mark.asyncio
async def test_apps_status_route_requires_bearer_and_is_flat(
    monkeypatch, probes
):
    _script, _http = probes
    monkeypatch.delenv(apps_mod.APPS_FILE_ENV, raising=False)
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    missing = await _route_get("/apps/status")
    wrong = await _route_get("/apps/status", {"Authorization": "Bearer wrong"})
    correct = await _route_get("/apps/status", AUTH)
    assert missing.status_code == 401
    assert wrong.status_code == 401
    assert correct.status_code == 200
    body = correct.json()
    assert "detail" not in body  # flat machine-readable body, no wrapper
    assert body["ok"] is True
    assert body["configured"] is False
    assert body["apps"] == {}
    assert set(body) >= {
        "ok",
        "configured",
        "apps",
        "gpus",
        "gpu_residents",
        "errors",
        "slice",
    }
    assert body["gpus"][0]["index"] == 0
    assert "slice 3" in body["slice"]
    assert "slice 3a" in body["slice"]


@pytest.mark.asyncio
async def test_apps_status_route_unconfigured_key_is_503(monkeypatch, probes):
    _script, _http = probes
    monkeypatch.delenv("CARETAKER_APPS_FILE", raising=False)
    monkeypatch.delenv("CARETAKER_KEY", raising=False)
    response = await _route_get("/apps/status", AUTH)
    assert response.status_code == 503


@pytest.mark.asyncio
async def test_apps_status_route_returns_monitor_snapshot(
    monkeypatch, tmp_path, probes
):
    script, http = probes
    url = "http://127.0.0.1:18001/mcp"
    _configure_one(
        monkeypatch,
        tmp_path,
        name="Alpha",
        unit="alpha.service",
        ready_url=url,
        process_match=["TestApp"],
        vram_mb=100,
        idle_seconds=600,
        eviction_rank=1,
    )
    script.set_unit("alpha.service", main_pid="123")
    script.gpu_totals = _ok("0, GPU-A, 500, 12288\n")
    script.compute_apps = _ok("123, /opt/TestApp, 250, GPU-A\n")
    http.responses[url] = 405
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    response = await _route_get("/apps/status", AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["configured"] is True
    app = body["apps"]["alpha"]
    assert app["name"] == "Alpha"
    assert app["unit"] == "alpha.service"
    assert app["host"] == "local"
    assert app["unit_state"] == "active"
    assert app["main_pid"] == 123
    assert app["vram_mb"] == 250
    assert app["vram_estimate_mb"] == 100
    assert app["ready"] is True
    assert app["http_status"] == 405
    assert app["lease"] is None
    assert app["last_activity"] is None
    assert app["observer"]["configured"] is False
    assert app["observer"]["running"] is False
    assert app["idle_seconds"] == 600
    assert app["eviction_rank"] == 1
    assert app["processes"] == [
        {
            "pid": 123,
            "process_name": "/opt/TestApp",
            "vram_mb": 250,
            "gpu": 0,
            "is_main_pid": True,
        }
    ]
    assert body["gpus"][0]["residual_mb"] == 250
    assert body["errors"] == []
    assert http.requests == [("GET", url)]
    _assert_read_only_commands(script.calls)


@pytest.mark.asyncio
async def test_apps_status_route_200_with_broken_registry(
    monkeypatch, tmp_path, probes
):
    _script, _http = probes
    missing = tmp_path / "missing.json"
    monkeypatch.setenv(apps_mod.APPS_FILE_ENV, str(missing))
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    response = await _route_get("/apps/status", AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["configured"] is False
    assert body["apps"] == {}
    assert [e["error"] for e in body["errors"]] == ["apps_file_not_found"]
    assert body["errors"][0]["path"] == str(missing)
