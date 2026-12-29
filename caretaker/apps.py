"""Monitor, activity lease and MCP-request observer for interactive GPU apps
(caretaker#108, slice 2 monitor + slice 3a lease/observer/refusal).

``GET /apps/status`` reports the app GPU lifecycle matrix snapshot for the JSON
registry named by ``CARETAKER_APPS_FILE``. Every monitor probe is read-only:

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
  MCP initialize) carrying ``X-Caretaker-Probe`` with a per-process random
  token (``READINESS_PROBE_HEADER_VALUE``). The optional MCP observer excludes
  exactly that token from lease renewal: MCP-over-HTTP also uses GET for SSE,
  so the method alone cannot distinguish caretaker's probe from client
  activity, and a fixed literal could be forged/reused by a client. The probe
  client sets ``trust_env=False`` so environment proxies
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

Slice 3a adds an **in-memory per-process activity lease** (source ``observer``
or ``touch``, TTL = the entry's ``idle_seconds``, default 600 s; ``0`` is a
zero-length lease that is never active), an optional per-app **MCP-request
observer** (HTTP reverse proxy, disabled unless the entry has an ``observer``
block) and an **active-lease refusal** on the four ensure paths. A healthy
monitor probe never renews a lease; only proxied observer requests (minus the
readiness marker) and ``POST /apps/<id>/touch`` do. Leases are not persisted:
a caretaker restart clears them.

Deliberately NOT implemented here (slice 3b+): idle eviction, graceful
unload/save-and-quit, per-app ``ensure``/``release`` adapters and routes,
SIGKILL, sudo or any ``systemctl start/stop``. App units are never started or
stopped by this module. The matrix document and README state what slice 3a
does and does not claim.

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
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from . import apps_observer, paths
from .apps_lease import (
    DEFAULT_IDLE_SECONDS,
    ActivityLeaseStore,
    effective_ttl_seconds,
)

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
#: Per-process random value of the readiness marker. The probe and the observer
#: share this constant; a fixed public literal could be sent by any client to
#: suppress lease renewal. Generated once per caretaker process, never logged or
#: exposed in status.
READINESS_PROBE_HEADER_VALUE = secrets.token_urlsafe(32)

#: Lease TTL used when an entry omits ``idle_seconds`` (documented in the matrix).
DEFAULT_APP_IDLE_SECONDS = DEFAULT_IDLE_SECONDS

#: Maximum opt-in wait for an active app lease, read at CALL time (env, invalid
#: or blank -> 0, the default: refuse immediately). A caller requests a wait
#: with the uniform ``wait_for_app_lease_seconds`` query parameter; the
#: effective wait is capped by this value and by the remaining lease TTL.
APPS_ACTIVE_WAIT_ENV = "CARETAKER_APPS_ACTIVE_WAIT_SECONDS"
DEFAULT_ACTIVE_WAIT_SECONDS = 0.0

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
    "monitor + activity lease and MCP-request observer (slice 3a); eviction "
    "and graceful unload are slice 3b"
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


_HOST_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_OBSERVER_FIELDS = frozenset(
    {"enabled", "listen_host", "listen_port", "upstream_url", "allow_non_loopback"}
)


def _valid_listen_host(value: str) -> bool:
    """A valid IP literal or DNS hostname (no URL, whitespace or port suffix)."""
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        pass
    if not value or len(value) > 253:
        return False
    candidate = value.removesuffix(".")
    labels = candidate.split(".")
    return bool(labels) and all(_HOST_LABEL_RE.match(label) for label in labels)


def _is_loopback_listen_host(value: str) -> bool:
    """Loopback IP literal or ``localhost``; no DNS lookup or alias resolution."""
    candidate = value.removesuffix(".")
    try:
        return ipaddress.ip_address(candidate).is_loopback
    except ValueError:
        return candidate.lower() == "localhost"


def _validate_observer_config(
    label: str,
    raw: Any,
    bad: Any,
) -> dict[str, Any] | None:
    """Validate one optional per-app ``observer`` block; typed errors on failure."""
    if not isinstance(raw, dict):
        bad(
            "observer",
            "'observer' must be a JSON object with listen_host, listen_port and "
            "upstream_url",
            code="invalid_observer_config",
        )
        return None
    invalid = False

    def obad(
        field: str, message: str, *, code: str = "invalid_observer_config"
    ) -> None:
        nonlocal invalid
        invalid = True
        bad(f"observer.{field}", message, code=code)

    for key in raw:
        if str(key).startswith("_"):
            continue
        if key not in _OBSERVER_FIELDS:
            obad(
                str(key),
                f"unknown observer field {key!r}; allowed: "
                "enabled, listen_host, listen_port, upstream_url, allow_non_loopback",
            )

    enabled_raw = raw.get("enabled", True)
    enabled = True
    if not isinstance(enabled_raw, bool):
        obad("enabled", "'observer.enabled' must be a boolean when set")
    else:
        enabled = enabled_raw

    allow_non_loopback_raw = raw.get("allow_non_loopback", False)
    allow_non_loopback = False
    if not isinstance(allow_non_loopback_raw, bool):
        obad(
            "allow_non_loopback",
            "'observer.allow_non_loopback' must be a boolean when set",
        )
    else:
        allow_non_loopback = allow_non_loopback_raw

    listen_host_raw = raw.get("listen_host")
    listen_host: str | None = None
    if not isinstance(listen_host_raw, str) or not listen_host_raw.strip():
        obad("listen_host", "'observer.listen_host' is required and must be a non-empty host")
    else:
        candidate = listen_host_raw.strip()
        if not _valid_listen_host(candidate):
            obad(
                "listen_host",
                f"'observer.listen_host' must be an IP address or hostname, got "
                f"{candidate!r}",
            )
        else:
            listen_host = candidate
            if not _is_loopback_listen_host(candidate) and not allow_non_loopback:
                obad(
                    "listen_host",
                    "'observer.listen_host' may bind a non-loopback address only "
                    "with 'observer.allow_non_loopback': true; got "
                    f"{candidate!r}",
                    code="observer_non_loopback_not_allowed",
                )

    listen_port_raw = raw.get("listen_port")
    listen_port: int | None = None
    if (
        isinstance(listen_port_raw, bool)
        or not isinstance(listen_port_raw, int)
        or not 1 <= listen_port_raw <= 65535
    ):
        obad(
            "listen_port",
            "'observer.listen_port' is required and must be an integer in 1..65535",
        )
    else:
        listen_port = listen_port_raw

    upstream_raw = raw.get("upstream_url")
    upstream_url: str | None = None
    if not isinstance(upstream_raw, str) or not upstream_raw.strip():
        obad("upstream_url", "'observer.upstream_url' is required and must be an http/https URL")
    else:
        candidate = upstream_raw.strip()
        try:
            parsed = urlparse(candidate)
            _ = parsed.port  # raises ValueError for an invalid/overflowing port
            bad_url = (
                parsed.scheme.lower() not in ("http", "https")
                or not parsed.netloc
                or not parsed.hostname
                or any(ch.isspace() for ch in candidate)
                or parsed.username is not None
                or parsed.password is not None
                or parsed.fragment != ""
            )
        except ValueError:
            bad_url = True
        if bad_url:
            obad(
                "upstream_url",
                "'observer.upstream_url' must be an absolute http/https URL without "
                f"userinfo or fragment, got {candidate!r}",
            )
        else:
            upstream_url = candidate

    if invalid or listen_host is None or listen_port is None or upstream_url is None:
        return None
    return {
        "enabled": enabled,
        "listen_host": listen_host,
        "listen_port": listen_port,
        "upstream_url": upstream_url,
        "allow_non_loopback": allow_non_loopback,
    }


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

    observer: dict[str, Any] | None = None
    raw_observer = entry.get("observer")
    if raw_observer is not None:
        observer = _validate_observer_config(label, raw_observer, bad)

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
        "observer": observer,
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
    observer_listeners: dict[tuple[str, int], str] = {}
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
        observer = config["observer"]
        if observer is not None and observer["enabled"]:
            listener = (observer["listen_host"], observer["listen_port"])
            owner = observer_listeners.get(listener)
            if owner is not None:
                errors.append(
                    _error(
                        "duplicate_observer_listener",
                        f"observer listener {listener[0]}:{listener[1]} for app "
                        f"{app_id!r} is already configured by app {owner!r}; the "
                        "later entry is ignored",
                        app=app_id,
                        owner=owner,
                        listen_host=listener[0],
                        listen_port=listener[1],
                    )
                )
                continue
            observer_listeners[listener] = app_id
        apps[app_id] = config
    return result


# ── Activity leases, explicit touch, observer lifecycle and ensure guard (3a) ──
# The store is in-memory and per caretaker process: a restart clears every lease
# (nothing is persisted). ``_sleep`` is a seam for the bounded opt-in wait; the
# store's clock is the single time source so a test can advance both together.
_lease_store = ActivityLeaseStore()
_sleep = asyncio.sleep
#: TTLs captured from the startup registry for running observer listeners; the
#: observer renewal callback uses these directly (no per-request registry read).
_observer_ttls: dict[str, float] = {}


def reset_activity_leases() -> None:
    """Clear every in-memory lease (used at restart and by test isolation)."""
    _lease_store.clear()


class AppLeaseError(Exception):
    """Base class for typed app-lease/control errors."""


class AppRegistryNotConfiguredError(AppLeaseError):
    """The app registry is unset/blank or could not be loaded."""


class AppNotFoundError(AppLeaseError):
    """The requested app id is not a valid configured app entry."""

    def __init__(self, app_id: str) -> None:
        self.app_id = app_id
        super().__init__(
            f"app {app_id!r} is not configured in the app registry "
            "(see GET /apps/status errors)"
        )


class AppLeaseBusyError(AppLeaseError):
    """A competing ensure found at least one active app activity lease.

    Nothing was attempted: the ensure guard runs before any lifecycle action.
    """

    def __init__(
        self,
        blocking_apps: list[dict[str, Any]],
        retry_after_seconds: int,
        caller_action: str,
    ) -> None:
        self.blocking_apps = blocking_apps
        self.retry_after_seconds = retry_after_seconds
        self.caller_action = caller_action
        names = ", ".join(str(item["app"]) for item in blocking_apps)
        super().__init__(
            f"active activity lease(s) on {names}; refusing the ensure without "
            "touching the app(s)"
        )


def app_lease_refusal_body(exc: AppLeaseBusyError) -> dict[str, Any]:
    """Flat ``gpu_busy_app_active`` body used by HTTP routes and the Comfy wake proxy."""
    return {
        "error": "gpu_busy_app_active",
        "message": str(exc),
        "blocking_apps": exc.blocking_apps,
        "caller_action": exc.caller_action,
        "retry_after_seconds": exc.retry_after_seconds,
    }


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def _format_lease(state: dict[str, Any] | None) -> dict[str, Any] | None:
    """Public (API) lease shape: UTC timestamps plus TTL/remaining seconds."""
    if state is None:
        return None
    return {
        "active": bool(state["active"]),
        "source": state["source"],
        "renewed_at": _iso(state["renewed_at"]),
        "expires_at": _iso(state["expires_at"]),
        "ttl_seconds": state["ttl_seconds"],
        "remaining_seconds": round(float(state["remaining_seconds"]), 3),
    }


def _app_lease_state(
    app: dict[str, Any], *, now: float | None = None
) -> dict[str, Any] | None:
    """Raw lease state for one configured app (TTL captured at renewal)."""
    return _lease_store.state(app["id"], now=now)


def touch_app(app_id: str, source: str = "touch") -> dict[str, Any]:
    """Renew an app's lease and return its public lease state.

    Raises :class:`AppRegistryNotConfiguredError` when the registry is
    unconfigured/unreadable and :class:`AppNotFoundError` for an unknown app.
    Only the lease changes: no probe, lifecycle action or system call runs.
    """
    registry = load_registry()
    if not registry["configured"]:
        raise AppRegistryNotConfiguredError(
            "app registry is not configured (CARETAKER_APPS_FILE unset/blank or "
            "unreadable); see GET /apps/status errors"
        )
    app = registry["apps"].get(app_id)
    if app is None:
        raise AppNotFoundError(app_id)
    record = _lease_store.touch(
        app_id, source=source, ttl_seconds=app["idle_seconds"]
    )
    state = _app_lease_state(app, now=record.last_activity)
    return {
        "ok": True,
        "app": app_id,
        "name": app["name"],
        "last_activity": _iso(record.last_activity),
        "lease": _format_lease(state),
    }


def active_wait_cap_seconds() -> float:
    """Maximum opt-in wait for an active app lease, read at CALL time.

    Unset/blank, non-numeric, non-finite (``inf``/``nan``) or negative values
    mean ``0`` (the default): refuse immediately. A blank/invalid knob never
    silently becomes an unbounded wait.
    """
    raw = os.environ.get(APPS_ACTIVE_WAIT_ENV, "").strip()
    if not raw:
        return DEFAULT_ACTIVE_WAIT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "invalid %s=%r; using 0 (refuse immediately)", APPS_ACTIVE_WAIT_ENV, raw
        )
        return DEFAULT_ACTIVE_WAIT_SECONDS
    if not math.isfinite(value) or value < 0:
        logger.warning(
            "invalid %s=%r; using 0 (refuse immediately)", APPS_ACTIVE_WAIT_ENV, raw
        )
        return DEFAULT_ACTIVE_WAIT_SECONDS
    return value


def _active_leases(
    app_configs: dict[str, dict[str, Any]], *, now: float | None = None
) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Active leases from the STORE (TTL captured at renewal), not the config.

    ``app_configs`` supplies display names only; an active lease record still
    blocks when the registry is unreadable, malformed or the app entry is
    invalid/omitted (the reviewer's fail-open case). The caller decides whether
    the registry is unset/blank (the only short-circuit).
    """
    at = _lease_store.now() if now is None else float(now)
    active: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for app_id in _lease_store.records():
        state = _lease_store.state(app_id, now=at)
        if state is not None and state["active"]:
            app = app_configs.get(app_id, {"id": app_id, "name": app_id})
            active.append((app_id, app, state))
    return active


async def guard_app_leases(requested_wait_seconds: float | None = None) -> None:
    """Refuse an ensure while any app holds an active activity lease.

    Must be called by every ensure path **before** any lifecycle action or
    lifecycle-lock acquisition. No app is ever evicted, stopped or touched.

    Active leases are evaluated from the in-memory store using the TTL captured
    at renewal, so an unreadable/malformed registry or an invalid/omitted app
    entry cannot disable the guard. Only an unset/blank ``CARETAKER_APPS_FILE``
    (deliberately unconfigured) short-circuits; a configured-but-unreadable
    registry still blocks while a lease is active.

    The caller opts into a bounded wait with ``requested_wait_seconds`` (the
    ``wait_for_app_lease_seconds`` query parameter). The effective wait is the
    minimum of the requested wait, ``CARETAKER_APPS_ACTIVE_WAIT_SECONDS`` and
    the maximum remaining TTL across active leases (with several active apps,
    waiting past the last one's expiry cannot help). It sleeps without holding
    the lease lock or any lifecycle lock, then re-checks. Leases that expire
    during the wait let the ensure continue; leases still active raise
    :class:`AppLeaseBusyError` with refreshed ``remaining_seconds``.

    Known limits: a lease renewed concurrently *after* the final check can
    still race the ensure (no lock is held across the check and the lifecycle
    action), and a caretaker restart clears all leases (so an app can be treated
    as idle). Neither limit ever causes an eviction or kill here.
    """
    try:
        requested = (
            0.0 if requested_wait_seconds is None else float(requested_wait_seconds)
        )
    except (TypeError, ValueError):
        requested = 0.0
    if not math.isfinite(requested) or requested < 0:
        requested = 0.0
    registry_configured = registry_file_path() is not None
    if not registry_configured:
        return  # explicitly unconfigured (env unset/blank): the only short-circuit
    try:
        app_configs = load_registry()["apps"]
    except Exception:  # noqa: BLE001 - a config read must never disable the guard
        app_configs = {}
    active = _active_leases(app_configs)
    if not active:
        return
    cap = active_wait_cap_seconds()
    max_remaining = max(float(state["remaining_seconds"]) for _, _, state in active)
    effective = min(requested, cap, max_remaining)
    if effective > 0:
        deadline = _lease_store.now() + effective
        while True:
            active = _active_leases(app_configs)
            if not active:
                return
            budget_left = deadline - _lease_store.now()
            if budget_left <= 0:
                break
            max_remaining = max(
                float(state["remaining_seconds"]) for _, _, state in active
            )
            step = min(budget_left, max_remaining)
            if step <= 0:
                break
            await _sleep(step)
        active = _active_leases(app_configs)
        if not active:
            return
    blocking_apps = [
        {
            "app": app_id,
            "name": app["name"],
            "lease": _format_lease(state),
        }
        for app_id, app, state in active
    ]
    retry_after = max(
        1,
        math.ceil(
            max(float(item["lease"]["remaining_seconds"]) for item in blocking_apps)
        ),
    )
    caller_action = (
        "wait for the active app lease to expire and retry, or pass the "
        "wait_for_app_lease_seconds query parameter (bounded by "
        f"{APPS_ACTIVE_WAIT_ENV}, default 0) to wait"
    )
    raise AppLeaseBusyError(blocking_apps, retry_after, caller_action)


async def _renew_observer_lease(app_id: str) -> None:
    """Observer callback: touch the store directly with the startup TTL.

    The observer listener was built from the startup registry snapshot, so a
    per-request registry read/parse/validation is unnecessary and would let a
    partial write or temporarily invalid entry silence renewal while the
    observer keeps proxying. The authenticated ``touch_app`` route keeps its
    validation; this callback does not read the registry.
    """
    try:
        ttl = _observer_ttls.get(app_id, DEFAULT_APP_IDLE_SECONDS)
        _lease_store.touch(app_id, source="observer", ttl_seconds=ttl)
    except Exception as exc:  # noqa: BLE001 - never block app traffic
        logger.warning(
            "apps: observer lease renewal skipped for %s (%s)",
            app_id,
            type(exc).__name__,
        )


def _observer_specs(registry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    specs: dict[str, dict[str, Any]] = {}
    for app_id, app in registry["apps"].items():
        observer = app["observer"]
        if observer is not None and observer["enabled"]:
            specs[app_id] = {
                "listen_host": observer["listen_host"],
                "listen_port": observer["listen_port"],
                "upstream_url": observer["upstream_url"],
            }
    return specs


async def start_observers() -> None:
    """Start one observer per enabled registry entry (from the lifespan).

    A bind/start failure is logged and reported per app in ``/apps/status``
    (typed error); caretaker keeps serving. Registry edits need a restart to
    add/remove listeners. Never raises.
    """
    global _observer_ttls
    try:
        registry = load_registry()
        specs = _observer_specs(registry)
        _observer_ttls = {
            app_id: effective_ttl_seconds(app["idle_seconds"])
            for app_id, app in registry["apps"].items()
            if app_id in specs
        }
        await apps_observer.observer_manager.start_all(
            specs,
            renew=_renew_observer_lease,
            readiness_header=READINESS_PROBE_HEADER,
            readiness_value=READINESS_PROBE_HEADER_VALUE,
        )
    except Exception as exc:  # noqa: BLE001 - observer startup never crashes API
        logger.warning(
            "apps: observer startup failed; continuing without observers (%s)",
            type(exc).__name__,
        )


async def shutdown_observers() -> None:
    """Stop every observer listener (lifespan shutdown); never raises."""
    try:
        await apps_observer.observer_manager.shutdown()
    except Exception as exc:  # noqa: BLE001 - shutdown never crashes API
        logger.warning(
            "apps: observer shutdown failed (%s)", type(exc).__name__
        )


def _observer_status(
    app: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Per-app observer state for ``/apps/status`` plus its typed error (if any)."""
    config = app["observer"]
    runtime = apps_observer.observer_manager.state(app["id"])
    if config is None and runtime is None:
        return (
            {
                "configured": False,
                "enabled": False,
                "running": False,
                "listen_host": None,
                "listen_port": None,
                "listen": None,
                "upstream_url": None,
                "error": None,
            },
            None,
        )
    listen_host = runtime["listen_host"] if runtime is not None else config["listen_host"]
    listen_port = runtime["listen_port"] if runtime is not None else config["listen_port"]
    upstream_url = runtime["upstream_url"] if runtime is not None else config["upstream_url"]
    error = runtime["error"] if runtime is not None else None
    return (
        {
            "configured": config is not None,
            "enabled": bool(config is not None and config["enabled"]),
            "running": bool(runtime is not None and runtime["running"]),
            "listen_host": listen_host,
            "listen_port": listen_port,
            "listen": f"{listen_host}:{listen_port}",
            "upstream_url": upstream_url,
            "error": error,
        },
        error,
    )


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

    MUST stay GET and MUST carry ``X-Caretaker-Probe`` with the per-process
    random readiness token. A POST (or an MCP ``initialize``) could be
    indistinguishable from real work and would renew the activity lease; MCP-
    over-HTTP also uses GET for SSE, so the explicit marker (not the method
    alone) lets the observer exclude caretaker's own probe from lease renewal.
    The random token makes that exclusion unforgeable by an ordinary client
    reusing a public literal. httpx's timeout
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
    """Return the app status snapshot (A1-A6, A8; leases read, never renewed)."""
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

    now_at_end = _lease_store.now()
    apps_state: dict[str, dict[str, Any]] = {}
    for (app_id, app), probe in zip(app_configs.items(), app_probes, strict=True):
        unit_res = probe["unit"]
        ready_res = probe["ready"]
        errors.extend(unit_res["errors"])
        observer_state, observer_error = _observer_status(app)
        if observer_error is not None:
            errors.append(dict(observer_error))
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
        # Reading a lease is never a renewal: the monitor/readiness probes are
        # excluded from activity. A lease record survives expiry as a visible
        # inactive state until the clock/TTL no longer covers it.
        lease_record = _lease_store.record(app_id)
        last_activity = (
            _iso(lease_record.last_activity) if lease_record is not None else None
        )
        lease_state = _format_lease(_app_lease_state(app, now=now_at_end))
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
            "last_activity": last_activity,
            "lease": lease_state,
            "observer": observer_state,
        }

    return {
        "ok": True,
        "at": _iso(now_at_end),
        "configured": registry["configured"],
        "registry_file": registry["path"],
        "apps": apps_state,
        "gpus": gpus,
        "gpu_residents": residents,
        "gpu_residual_note": _GPU_RESIDUAL_NOTE,
        "errors": errors,
        "slice": _SLICE_NOTE,
    }
