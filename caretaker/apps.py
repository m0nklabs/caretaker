"""Read-only monitor for interactive GPU apps (caretaker#108, slice 2).

``GET /apps/status`` reports the app GPU lifecycle matrix snapshot for the JSON
registry named by ``CARETAKER_APPS_FILE``. This slice is **monitor only**, and
every probe is read-only:

* A1 unit/host state: ``systemctl is-active <unit>`` and
  ``systemctl show -p MainPID --value <unit>``. Never start/stop/restart, no
  sudo, no shell.
* A2 process identity: the unit's MainPID plus the app/GPU PIDs matched from
  ``nvidia-smi`` by the app's ``process_match`` substrings.
* A3 per-PID VRAM: every compute-app row is reported per PID and owned by at
  most one app (first matching registry entry); an app's ``vram_mb`` is the
  sum of its owned rows, never a GPU total, and is ``null`` when no
  ``process_match`` pattern is configured.
* A4 readiness: a plain HTTP **GET** to ``ready_url`` (never POST and never an
  MCP initialize) carrying ``X-Caretaker-Probe: readiness``. Slice 3's observer
  must exclude that marker from lease renewal: MCP-over-HTTP also uses GET for
  SSE, so the method alone cannot distinguish caretaker's probe from client
  activity. The probe client sets ``trust_env=False`` so environment proxies
  (``HTTP_PROXY``/``ALL_PROXY``) cannot divert a loopback probe and fake a
  proxy answer as readiness. The streamed GET is wrapped in a wall-clock
  ``asyncio.timeout(_READY_PROBE_TIMEOUT_S)``, not merely httpx's per-operation
  timeout. Any HTTP status means the endpoint answered; connection error,
  timeout or wall-clock expiry is ``ready: false`` with a reason; no
  ``ready_url`` is ``ready: null``.
* A8 live GPU totals and the full compute-app resident list (fixed residents
  such as Frigate + ffmpeg and transient consumers such as Playwright Chromium
  appear with ``app: null``), plus the per-GPU residual
  ``used_mb - compute_apps_mb`` (graphics/X/unlisted) so the arithmetic closing
  is visible. Fixed and transient non-app residents are counted, never treated
  as evictable; admission in a later slice must read these live totals, never
  the matrix document's point-in-time constants.

Deliberately NOT implemented here (slice 3+): activity lease / MCP-request
observer, ``gpu_busy_app_active``, idle eviction, and any ``POST
/apps/<id>/{ensure,release,touch}`` route or lifecycle mutation. Per-app
``last_activity`` and ``lease`` are explicit ``null`` values and the response
carries a slice note, so a monitor answer cannot be mistaken for the full
lifecycle.

Configuration: ``CARETAKER_APPS_FILE`` is read at CALL time (same idiom as the
``CARETAKER_COMFY_*`` knobs). Unset or blank means unconfigured: an empty app
map and no error, and the tracked example ``config/apps.example.json`` is never
auto-loaded. A missing/malformed file or an invalid entry is a typed error in
``errors``; the endpoint still answers 200 and never fabricates a probe result.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from . import paths

logger = logging.getLogger("caretaker.apps")

APPS_FILE_ENV = paths.APPS_FILE_ENV

_SYSTEMCTL = "systemctl"
_NVIDIA_SMI = "nvidia-smi"

# The required per-PID fields plus ``gpu_uuid``. The uuid column is additive and
# necessary for A8: without it a multi-GPU host cannot tell which card a
# compute-app row belongs to, so the per-GPU residual could not close
# (``used - sum(compute_apps)``). GPU totals carry the matching uuid column.
_GPU_TOTALS_ARGV = (
    _NVIDIA_SMI,
    "--query-gpu=index,uuid,memory.used,memory.total",
    "--format=csv,noheader,nounits",
)
_COMPUTE_APPS_ARGV = (
    _NVIDIA_SMI,
    "--query-compute-apps=pid,process_name,used_gpu_memory,gpu_uuid",
    "--format=csv,noheader,nounits",
)

# Bounded probe budgets: the monitor is a status read, never a lifecycle wait.
_UNIT_PROBE_TIMEOUT_S = 5.0
_NVIDIA_PROBE_TIMEOUT_S = 5.0
_READY_PROBE_TIMEOUT_S = 3.0
_PROBE_REAP_TIMEOUT_S = 1.0

# Identifies caretaker's own readiness probe. Slice 3's observer must exclude
# this marker from lease renewal: MCP-over-HTTP also uses GET for SSE, so the
# method alone does not distinguish the probe from client activity.
READINESS_PROBE_HEADER = "X-Caretaker-Probe"
READINESS_PROBE_HEADER_VALUE = "readiness"

# systemd states we report verbatim. Anything else (empty output, a token we do
# not recognise) becomes ``unknown`` with a reason; never a guess.
_KNOWN_UNIT_STATES = frozenset(
    {
        "active",
        "inactive",
        "failed",
        "activating",
        "deactivating",
        "reloading",
        "refreshing",
        "maintenance",
    }
)

_SLICE_NOTE = (
    "monitor (read-only, slice 2); activity lease, MCP-request observer and "
    "eviction are slice 3"
)
_GPU_RESIDUAL_NOTE = (
    "residual_mb = used_mb - compute_apps_mb (graphics/X/unlisted); includes "
    "fixed and transient non-app residents, which are never evicted"
)


def _error(code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"error": code, "message": message, **extra}


def registry_file_path() -> Path | None:
    """Resolve ``CARETAKER_APPS_FILE`` at CALL time; blank/unset is ``None``.

    Unset or blank deliberately means "unconfigured", not "load the example":
    the shipped ``config/apps.example.json`` is documentation, never an implicit
    default. The operator points the knob at a host-local copy.
    """
    raw = os.environ.get(APPS_FILE_ENV, "").strip()
    if not raw:
        return None
    try:
        return Path(raw).expanduser()
    except RuntimeError:
        # An unresolvable ``~user`` (or no resolvable home) must become a typed
        # missing/unreadable registry error from the read below, never a 500
        # escaping the status route. The literal path is looked up as-is.
        return Path(raw)


def _env_hint() -> str:
    return (
        f"set {APPS_FILE_ENV} to a host-local app registry "
        f"(example: {paths.APPS_EXAMPLE_FILE}; recommended live path: "
        f"{paths.APPS_DEFAULT_FILE})"
    )


def _validate_entry(
    label: str,
    key: str | None,
    entry: Any,
    errors: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Validate one registry entry, appending typed errors; return config or None."""

    def bad(field: str, message: str, *, code: str = "invalid_app_entry") -> None:
        errors.append(
            {
                "error": code,
                "app": label,
                "field": field,
                "message": message,
            }
        )

    if not isinstance(entry, dict):
        bad("entry", f"app entry must be a JSON object, got {type(entry).__name__}")
        return None

    # ``id`` is the object key or the entry's ``id`` field. Both may be present,
    # but only when they agree; a bare list entry must carry the id field.
    raw_id = entry.get("id")
    app_id: str | None = None
    if raw_id is not None:
        if not isinstance(raw_id, str) or not raw_id.strip():
            bad("id", "'id' must be a non-empty string")
            return None
        app_id = raw_id.strip()
    if key is not None:
        if not isinstance(key, str) or not key.strip():
            bad("id", "app object keys must be non-empty strings")
            return None
        if app_id is not None and app_id != key.strip():
            bad("id", f"'id' field {app_id!r} does not match object key {key!r}")
            return None
        app_id = key.strip()
    if app_id is None:
        bad("id", "a list entry must carry a non-empty string 'id' field")
        return None
    label = app_id
    before = len(errors)

    unit_raw = entry.get("unit")
    unit: str | None = None
    if not isinstance(unit_raw, str) or not unit_raw.strip():
        bad("unit", "'unit' is required and must be a non-empty systemd unit name")
    else:
        candidate = unit_raw.strip()
        if candidate.startswith("-") or any(ch.isspace() for ch in candidate):
            bad(
                "unit",
                "'unit' must be a single systemd unit name (non-empty, no "
                "whitespace, and not starting with '-')",
            )
        else:
            unit = candidate

    raw_host = entry.get("host", "local")
    if raw_host is None:
        raw_host = "local"
    host = "local"
    if not isinstance(raw_host, str) or not raw_host.strip():
        bad("host", "'host' must be a non-empty string (slice 2 supports 'local' only)")
    elif raw_host.strip().lower() != "local":
        bad(
            "host",
            f"host {raw_host.strip()!r} is not supported in slice 2 (local only; "
            "no remote/ssh probe is attempted)",
            code="unsupported_app_host",
        )
    else:
        host = "local"

    raw_name = entry.get("name")
    name: str = app_id
    if raw_name is not None:
        if not isinstance(raw_name, str):
            bad("name", "'name' must be a string when set")
        elif raw_name.strip():
            name = raw_name.strip()

    ready_url: str | None = None
    raw_url = entry.get("ready_url")
    if raw_url is not None:
        if not isinstance(raw_url, str):
            bad("ready_url", "'ready_url' must be a string when set")
        elif raw_url.strip():
            candidate = raw_url.strip()
            try:
                parsed = urlparse(candidate)
                bad_url = (
                    parsed.scheme.lower() not in ("http", "https")
                    or not parsed.netloc
                    or not parsed.hostname
                    or any(ch.isspace() for ch in candidate)
                )
            except ValueError:
                # CPython's urlsplit rejects unbalanced brackets and invalid
                # IPv6 literals; that is a bad entry, not a crashed snapshot.
                bad_url = True
            if bad_url:
                bad(
                    "ready_url",
                    f"'ready_url' must be an http/https URL, got {candidate!r}",
                )
            else:
                ready_url = candidate

    process_match: list[str] = []
    raw_match = entry.get("process_match")
    if raw_match is not None:
        if not isinstance(raw_match, list):
            bad("process_match", "'process_match' must be a list of executable-name substrings")
        else:
            for item in raw_match:
                if not isinstance(item, str) or not item.strip():
                    bad("process_match", "'process_match' entries must be non-empty strings")
                    break
                process_match.append(item.strip())

    def optional_number(field: str) -> int | float | None:
        raw = entry.get(field)
        if raw is None:
            return None
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            bad(field, f"'{field}' must be a non-negative finite number, got {raw!r}")
            return None
        try:
            finite = math.isfinite(float(raw))
        except OverflowError:  # a JSON integer too large for a float
            finite = False
        if not finite or raw < 0:
            bad(field, f"'{field}' must be a non-negative finite number, got {raw!r}")
            return None
        return raw

    vram_mb = optional_number("vram_mb")
    idle_seconds = optional_number("idle_seconds")

    eviction_rank: int | None = None
    raw_rank = entry.get("eviction_rank")
    if raw_rank is not None:
        if isinstance(raw_rank, bool) or not isinstance(raw_rank, int) or raw_rank < 0:
            bad("eviction_rank", f"'eviction_rank' must be a non-negative integer, got {raw_rank!r}")
        else:
            eviction_rank = raw_rank

    if len(errors) != before:
        return None
    return {
        "id": app_id,
        "name": name,
        "unit": unit,
        "host": host,
        "ready_url": ready_url,
        "process_match": process_match,
        "vram_mb": vram_mb,
        "idle_seconds": idle_seconds,
        "eviction_rank": eviction_rank,
    }


def load_registry() -> dict[str, Any]:
    """Load and validate the app registry named by ``CARETAKER_APPS_FILE``.

    Returns ``{"configured", "path", "apps", "errors"}``. ``configured`` is true
    only when a JSON object was parsed; invalid individual entries are reported
    in ``errors`` while valid entries remain in ``apps``. Unset/blank is
    unconfigured with no error.
    """
    result: dict[str, Any] = {
        "configured": False,
        "path": None,
        "apps": {},
        "errors": [],
    }
    errors: list[dict[str, Any]] = result["errors"]
    path = registry_file_path()
    if path is None:
        return result
    result["path"] = str(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        errors.append(
            _error(
                "apps_file_not_found",
                f"app registry file not found at {path}; {_env_hint()}",
                path=str(path),
            )
        )
        return result
    except (OSError, UnicodeDecodeError) as exc:
        errors.append(
            _error(
                "apps_file_unreadable",
                f"could not read app registry file {path}: {exc}",
                path=str(path),
            )
        )
        return result
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as exc:
        # ``JSONDecodeError`` is a ``ValueError``; an integer over CPython's
        # ``int_max_str_digits`` limit raises plain ValueError and deeply nested
        # JSON raises RecursionError. Both are a typed invalid-JSON error, not
        # a crashed snapshot.
        errors.append(
            _error(
                "apps_file_invalid_json",
                f"app registry file {path} is not valid JSON: {exc}",
                path=str(path),
            )
        )
        return result
    if not isinstance(data, dict):
        errors.append(
            _error(
                "apps_file_invalid_shape",
                f"app registry file {path} must contain a JSON object, got "
                f"{type(data).__name__}",
                path=str(path),
            )
        )
        return result

    # Canonical shape is {"apps": {...}} (object keyed by app id, or a list of
    # entries carrying "id"). A bare object map of id -> entry is accepted too;
    # "_"-prefixed top-level metadata keys are ignored in both forms. In the
    # {"apps": ...} form any other non-"_" top-level key is a typed
    # "unexpected_registry_key" error (never silently dropped); in the bare map
    # form every non-"_" key is an entry and gets entry validation.
    if "apps" in data:
        for stray in (k for k in data if k != "apps" and not str(k).startswith("_")):
            errors.append(
                _error(
                    "unexpected_registry_key",
                    f"stray top-level key {stray!r} in {path}; only 'apps' and "
                    "'_'-prefixed metadata keys are allowed alongside it",
                    key=stray,
                    path=str(path),
                )
            )
        raw_apps = data["apps"]
        if isinstance(raw_apps, dict):
            items: list[tuple[str | None, Any]] = [(str(k), v) for k, v in raw_apps.items()]
        elif isinstance(raw_apps, list):
            items = [(None, item) for item in raw_apps]
        else:
            errors.append(
                _error(
                    "apps_file_invalid_shape",
                    f"'apps' in {path} must be an object or a list of entries, got "
                    f"{type(raw_apps).__name__}",
                    path=str(path),
                )
            )
            return result
    else:
        items = [(str(k), v) for k, v in data.items() if not str(k).startswith("_")]

    result["configured"] = True
    apps: dict[str, dict[str, Any]] = result["apps"]
    for index, (key, entry) in enumerate(items):
        label = str(key) if key is not None else f"apps[{index}]"
        config = _validate_entry(label, key, entry, errors)
        if config is None:
            continue
        app_id = config["id"]
        if app_id in apps:
            errors.append(
                _error(
                    "duplicate_app_id",
                    f"duplicate app id {app_id!r}; only the first entry is used",
                    app=app_id,
                )
            )
            continue
        apps[app_id] = config
    return result


async def _discard_child(proc: Any) -> None:
    """Kill a timed-out probe child and reap it briefly (never hold the API)."""
    try:
        proc.kill()
    except ProcessLookupError:
        return
    except Exception as exc:  # noqa: BLE001 — cleanup never becomes the failure
        logger.debug("apps: could not kill probe child: %r", exc)
    try:
        await asyncio.wait_for(proc.wait(), timeout=_PROBE_REAP_TIMEOUT_S)
    except TimeoutError:
        logger.debug(
            "apps: probe child survived SIGKILL within %gs — leaving its exit to "
            "the child watcher",
            _PROBE_REAP_TIMEOUT_S,
        )


async def _run_command(argv: tuple[str, ...], timeout_s: float) -> dict[str, Any]:
    """Run one read-only probe command (argv, no shell) with a hard timeout.

    Returns ``{"ok", "returncode", "stdout", "stderr", "error", "error_code"}``.
    ``ok`` means the process ran, not that it exited 0: ``systemctl is-active``
    exits non-zero for an inactive unit and its stdout is still the answer.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except Exception as exc:  # noqa: BLE001 — a missing tool is a reported reason
        return {
            "ok": False,
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "error": f"could not run {argv[0]}: {exc}",
            "error_code": "spawn_failed",
        }
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except TimeoutError:
        await _discard_child(proc)
        return {
            "ok": False,
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "error": f"{argv[0]} did not answer within {timeout_s:g}s",
            "error_code": "timeout",
        }
    except BaseException:
        await _discard_child(proc)
        raise
    return {
        "ok": True,
        "returncode": proc.returncode,
        "stdout": stdout.decode(errors="replace"),
        "stderr": stderr.decode(errors="replace"),
        "error": None,
        "error_code": None,
    }


async def _probe_unit(unit: str, app_id: str) -> dict[str, Any]:
    """Run ``systemctl is-active`` and ``systemctl show MainPID`` concurrently."""
    state_res, pid_res = await asyncio.gather(
        _run_command((_SYSTEMCTL, "is-active", unit), timeout_s=_UNIT_PROBE_TIMEOUT_S),
        _run_command(
            (_SYSTEMCTL, "show", "-p", "MainPID", "--value", unit),
            timeout_s=_UNIT_PROBE_TIMEOUT_S,
        ),
    )
    errors: list[dict[str, Any]] = []
    unit_state = "unknown"
    unit_state_reason: str | None = None
    if not state_res["ok"]:
        unit_state_reason = state_res.get("error") or "systemctl is-active failed"
        code = "unit_probe_timeout" if state_res.get("error_code") == "timeout" else "unit_probe_failed"
        errors.append(
            _error(
                code,
                f"systemctl is-active {unit}: {unit_state_reason}",
                app=app_id,
                field="unit_state",
            )
        )
    else:
        token = state_res["stdout"].strip()
        if token in _KNOWN_UNIT_STATES:
            unit_state = token
        elif token == "unknown":
            unit_state_reason = "systemctl reported unit state 'unknown'"
            errors.append(
                _error(
                    "unit_state_unknown",
                    f"systemctl is-active {unit}: {unit_state_reason}",
                    app=app_id,
                    field="unit_state",
                )
            )
        else:
            detail = (
                f"unexpected systemctl is-active output {token!r}"
                if token
                else "systemctl is-active produced no output"
            )
            unit_state_reason = f"{detail} (exit {state_res['returncode']})"
            errors.append(
                _error(
                    "unit_state_unknown",
                    f"systemctl is-active {unit}: {unit_state_reason}",
                    app=app_id,
                    field="unit_state",
                )
            )

    main_pid: int | None = None
    if not pid_res["ok"]:
        code = (
            "main_pid_probe_timeout"
            if pid_res.get("error_code") == "timeout"
            else "main_pid_probe_failed"
        )
        reason = pid_res.get("error") or "systemctl show MainPID failed"
        errors.append(
            _error(
                code,
                f"systemctl show MainPID {unit}: {reason}",
                app=app_id,
                field="main_pid",
            )
        )
    elif pid_res["returncode"] != 0:
        detail = (pid_res.get("stderr") or pid_res.get("stdout") or "").strip()
        suffix = f": {detail}" if detail else ""
        errors.append(
            _error(
                "main_pid_probe_failed",
                f"systemctl show MainPID {unit} exited with status "
                f"{pid_res['returncode']}{suffix}",
                app=app_id,
                field="main_pid",
            )
        )
    else:
        raw = pid_res["stdout"].strip()
        try:
            parsed_pid = int(raw)
        except ValueError:
            errors.append(
                _error(
                    "main_pid_probe_failed",
                    f"systemctl show MainPID {unit} returned non-integer {raw!r}",
                    app=app_id,
                    field="main_pid",
                )
            )
        else:
            if parsed_pid < 0:
                errors.append(
                    _error(
                        "main_pid_probe_failed",
                        f"systemctl show MainPID {unit} returned negative pid {parsed_pid}",
                        app=app_id,
                        field="main_pid",
                    )
                )
            else:
                main_pid = parsed_pid
    return {
        "unit_state": unit_state,
        "unit_state_reason": unit_state_reason,
        "main_pid": main_pid,
        "errors": errors,
    }


def _http_client(timeout_s: float) -> httpx.AsyncClient:
    """Readiness probe client factory (a hermetic-test seam; the call stays GET).

    ``trust_env=False`` ignores ``HTTP_PROXY``/``ALL_PROXY`` and friends: the
    probe is a direct connection to ``ready_url``. A proxy reply of 407/502 would
    otherwise count as "the endpoint answered" and report an app ready while its
    endpoint is not listening.
    """
    return httpx.AsyncClient(
        timeout=timeout_s, follow_redirects=False, trust_env=False
    )


async def _probe_ready(ready_url: str | None) -> dict[str, Any]:
    """Read-only readiness probe: GET only, headers only, wall-clock bounded.

    MUST stay GET and MUST carry ``X-Caretaker-Probe: readiness``. A POST (or an
    MCP ``initialize``) could be indistinguishable from real work and would
    renew the activity lease once slice 3 adds the observer; MCP-over-HTTP also
    uses GET for SSE, so the explicit marker (not the method alone) lets that
    observer exclude caretaker's own probe from lease renewal. httpx's timeout
    is per operation (connect/read/write/pool), so the streamed GET is wrapped
    in ``asyncio.timeout(_READY_PROBE_TIMEOUT_S)`` for a total deadline; a
    trickling endpoint cannot hold the status call open. Any HTTP status counts
    as "the endpoint answered" — 401/405/406 are normal for unauthenticated
    GETs to an alive MCP surface — and only a transport failure or timeout is
    unreachable. The body is never read or parsed.
    """
    if not ready_url:
        return {
            "ready": None,
            "http_status": None,
            "ready_reason": "no ready_url configured",
        }
    try:
        async with (
            asyncio.timeout(_READY_PROBE_TIMEOUT_S),
            _http_client(_READY_PROBE_TIMEOUT_S) as client,
            client.stream(
                "GET",
                ready_url,
                headers={READINESS_PROBE_HEADER: READINESS_PROBE_HEADER_VALUE},
            ) as response,
        ):
            status_code = response.status_code
    except Exception as exc:  # noqa: BLE001 — unreachable is a valid status
        return {
            "ready": False,
            "http_status": None,
            "ready_reason": f"GET {ready_url} failed: {type(exc).__name__}: {exc}",
        }
    return {"ready": True, "http_status": status_code, "ready_reason": None}


def _csv_rows(text: str) -> list[list[str]]:
    return [row for row in csv.reader(io.StringIO(text)) if any(cell.strip() for cell in row)]


def _parse_number(token: str) -> int | float | None:
    try:
        value = float(token)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return int(value) if value.is_integer() else value


async def _probe_gpus() -> dict[str, Any]:
    """Live per-GPU totals plus the uuid -> index map for residual arithmetic."""
    res = await _run_command(_GPU_TOTALS_ARGV, timeout_s=_NVIDIA_PROBE_TIMEOUT_S)
    if not res["ok"]:
        code = "nvidia_smi_timeout" if res.get("error_code") == "timeout" else "nvidia_smi_failed"
        reason = res.get("error") or "nvidia-smi failed"
        return {
            "gpus": [],
            "uuid_to_index": {},
            "error": _error(code, f"nvidia-smi GPU totals: {reason}", probe="gpus"),
        }
    if res["returncode"] != 0:
        detail = (res.get("stderr") or res.get("stdout") or "").strip()
        suffix = f": {detail}" if detail else ""
        return {
            "gpus": [],
            "uuid_to_index": {},
            "error": _error(
                "nvidia_smi_failed",
                f"nvidia-smi GPU totals exited with status {res['returncode']}{suffix}",
                probe="gpus",
            ),
        }
    gpus: list[dict[str, Any]] = []
    uuid_to_index: dict[str, int] = {}
    for row in _csv_rows(res["stdout"]):
        cells = [cell.strip() for cell in row]
        if len(cells) != 4:
            return {
                "gpus": [],
                "uuid_to_index": {},
                "error": _error(
                    "nvidia_smi_parse_error",
                    f"nvidia-smi GPU totals row had {len(cells)} columns, expected 4: "
                    f"{cells!r}",
                    probe="gpus",
                ),
            }
        try:
            index = int(cells[0])
            used_mb = _parse_number(cells[2])
            total_mb = _parse_number(cells[3])
        except ValueError:
            index = -1
            used_mb = total_mb = None
        if (
            index < 0
            or not cells[1]
            or used_mb is None
            or total_mb is None
            or cells[1] in uuid_to_index
            or index in uuid_to_index.values()
        ):
            return {
                "gpus": [],
                "uuid_to_index": {},
                "error": _error(
                    "nvidia_smi_parse_error",
                    f"nvidia-smi GPU totals row is invalid: {cells!r}",
                    probe="gpus",
                ),
            }
        uuid_to_index[cells[1]] = index
        gpus.append({"index": index, "used_mb": used_mb, "total_mb": total_mb})
    if not gpus:
        return {
            "gpus": [],
            "uuid_to_index": {},
            "error": _error(
                "nvidia_smi_no_gpus", "nvidia-smi reported no GPU", probe="gpus"
            ),
        }
    return {"gpus": gpus, "uuid_to_index": uuid_to_index, "error": None}


async def _probe_compute_apps() -> dict[str, Any]:
    """Full live compute-app rows (per PID, including non-app consumers)."""
    res = await _run_command(_COMPUTE_APPS_ARGV, timeout_s=_NVIDIA_PROBE_TIMEOUT_S)
    if not res["ok"]:
        code = "nvidia_smi_timeout" if res.get("error_code") == "timeout" else "nvidia_smi_failed"
        reason = res.get("error") or "nvidia-smi failed"
        return {
            "rows": [],
            "error": _error(code, f"nvidia-smi compute apps: {reason}", probe="compute_apps"),
        }
    if res["returncode"] != 0:
        detail = (res.get("stderr") or res.get("stdout") or "").strip()
        suffix = f": {detail}" if detail else ""
        return {
            "rows": [],
            "error": _error(
                "nvidia_smi_failed",
                f"nvidia-smi compute apps exited with status {res['returncode']}{suffix}",
                probe="compute_apps",
            ),
        }
    rows: list[dict[str, Any]] = []
    for row in _csv_rows(res["stdout"]):
        cells = [cell.strip() for cell in row]
        if len(cells) != 4:
            return {
                "rows": [],
                "error": _error(
                    "nvidia_smi_parse_error",
                    f"nvidia-smi compute-apps row had {len(cells)} columns, expected 4: "
                    f"{cells!r}",
                    probe="compute_apps",
                ),
            }
        try:
            pid = int(cells[0])
        except ValueError:
            pid = -1
        vram = _parse_number(cells[2])
        if pid < 0 or not cells[1] or vram is None or not cells[3]:
            return {
                "rows": [],
                "error": _error(
                    "nvidia_smi_parse_error",
                    f"nvidia-smi compute-apps row is invalid: {cells!r}",
                    probe="compute_apps",
                ),
            }
        rows.append(
            {
                "pid": pid,
                "process_name": cells[1],
                "vram_mb": vram,
                "gpu_uuid": cells[3],
            }
        )
    return {"rows": rows, "error": None}


def _row_matches(row: dict[str, Any], process_match: list[str]) -> bool:
    """Case-sensitive substring match on the process name or exe basename."""
    name = row["process_name"]
    base = os.path.basename(name)
    return any(pattern in name or pattern in base for pattern in process_match)


def _row_app(row: dict[str, Any], app_configs: dict[str, dict[str, Any]]) -> str | None:
    """First configured app whose ``process_match`` selects this row, else None.

    Registry order is the deterministic priority: a row is owned by at most one
    app (the first match), and the per-app ``processes``/``vram_mb`` derive from
    this same ownership decision, so overlapping patterns never double-count
    VRAM relative to the per-GPU arithmetic. ``None`` is not an app: fixed
    residents (Frigate, ffmpeg) and transient unmanaged consumers (e.g. a
    Playwright Chromium ``--type=gpu-process``) are counted in live totals and
    residuals and must never be evicted.
    """
    for app_id, app in app_configs.items():
        if _row_matches(row, app["process_match"]):
            return app_id
    return None


async def _probe_app(app: dict[str, Any]) -> dict[str, Any]:
    unit_probe, ready_probe = await asyncio.gather(
        _probe_unit(app["unit"], app["id"]), _probe_ready(app["ready_url"])
    )
    return {"unit": unit_probe, "ready": ready_probe}


async def status() -> dict[str, Any]:
    """Return the read-only app monitor snapshot (A1-A4, A8; no lease/eviction)."""
    registry = load_registry()
    app_configs: dict[str, dict[str, Any]] = registry["apps"]
    errors: list[dict[str, Any]] = list(registry["errors"])

    tasks: list[Any] = [_probe_gpus(), _probe_compute_apps()]
    tasks.extend(_probe_app(app) for app in app_configs.values())
    results = await asyncio.gather(*tasks)
    gpus_probe: dict[str, Any] = results[0]
    compute_probe: dict[str, Any] = results[1]
    app_probes: list[dict[str, Any]] = results[2:]

    if gpus_probe["error"] is not None:
        errors.append(gpus_probe["error"])
    if compute_probe["error"] is not None:
        errors.append(compute_probe["error"])

    gpus = [dict(gpu) for gpu in gpus_probe["gpus"]]
    rows: list[dict[str, Any]] = compute_probe["rows"]
    uuid_to_index = gpus_probe.get("uuid_to_index", {})
    residents: list[dict[str, Any]] = []
    unmapped_row = False
    for row in rows:
        gpu_index = uuid_to_index.get(row["gpu_uuid"])
        if gpu_index is None:
            unmapped_row = True
        residents.append(
            {
                "pid": row["pid"],
                "process_name": row["process_name"],
                "vram_mb": row["vram_mb"],
                "gpu": gpu_index,
                "app": _row_app(row, app_configs),
            }
        )

    for gpu in gpus:
        gpu["compute_apps_mb"] = None
        gpu["residual_mb"] = None
    gpus_ok = gpus_probe["error"] is None
    compute_ok = compute_probe["error"] is None
    if gpus_ok and compute_ok and unmapped_row:
        errors.append(
            _error(
                "gpu_attribution_incomplete",
                "a compute-app row named a GPU uuid not present in the GPU totals; "
                "per-GPU residual arithmetic is not reported",
            )
        )
    elif gpus_ok and compute_ok:
        sums: dict[int, int | float] = {gpu["index"]: 0 for gpu in gpus}
        for resident in residents:
            gpu_index = resident["gpu"]
            if gpu_index in sums:
                sums[gpu_index] += resident["vram_mb"]
        for gpu in gpus:
            attributed = sums[gpu["index"]]
            gpu["compute_apps_mb"] = attributed
            gpu["residual_mb"] = gpu["used_mb"] - attributed

    apps_state: dict[str, dict[str, Any]] = {}
    for (app_id, app), probe in zip(app_configs.items(), app_probes, strict=True):
        unit_res = probe["unit"]
        ready_res = probe["ready"]
        errors.extend(unit_res["errors"])
        # Same ownership decision as gpu_residents[].app: each row belongs to
        # at most one app (the first registry entry whose process_match selects
        # it), so overlapping patterns cannot be summed into two apps' VRAM.
        matched = [row for row in rows if _row_app(row, app_configs) == app_id]
        main_pid = unit_res["main_pid"]
        processes = [
            {
                "pid": row["pid"],
                "process_name": row["process_name"],
                "vram_mb": row["vram_mb"],
                "gpu": uuid_to_index.get(row["gpu_uuid"]),
                "is_main_pid": main_pid is not None and row["pid"] == main_pid,
            }
            for row in matched
        ]
        # No configured match pattern means there is no way to attribute rows
        # to this app: report null (unknown), never a fabricated measured zero.
        # A configured pattern with no owned rows is a real measured 0.
        vram_mb = (
            sum(row["vram_mb"] for row in matched)
            if compute_ok and app["process_match"]
            else None
        )
        apps_state[app_id] = {
            "id": app["id"],
            "name": app["name"],
            "unit": app["unit"],
            "host": app["host"],
            "unit_state": unit_res["unit_state"],
            "unit_state_reason": unit_res["unit_state_reason"],
            "main_pid": main_pid,
            "processes": processes,
            "vram_mb": vram_mb,
            "vram_estimate_mb": app["vram_mb"],
            "ready_url": app["ready_url"],
            "ready": ready_res["ready"],
            "http_status": ready_res["http_status"],
            "ready_reason": ready_res["ready_reason"],
            "process_match": list(app["process_match"]),
            "idle_seconds": app["idle_seconds"],
            "eviction_rank": app["eviction_rank"],
            "last_activity": None,
            "lease": None,
        }

    return {
        "ok": True,
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "configured": registry["configured"],
        "registry_file": registry["path"],
        "apps": apps_state,
        "gpus": gpus,
        "gpu_residents": residents,
        "gpu_residual_note": _GPU_RESIDUAL_NOTE,
        "errors": errors,
        "slice": _SLICE_NOTE,
    }
