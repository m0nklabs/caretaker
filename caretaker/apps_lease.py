"""In-process activity lease store for interactive GPU apps (caretaker#108 slice 3a).

An app activity lease is a per-app TTL record renewed by observed MCP requests
(the optional HTTP observer, source ``"observer"``) or by an explicit
``POST /apps/<id>/touch`` call (source ``"touch"``). It is a timestamp recorder,
not a protocol inspector: no request or response body is read, parsed or logged
by the lease store.

Semantics:

* **In-memory, per caretaker process.** A restart clears every lease (nothing is
  persisted), so an app is treated as idle until a new request or touch renews it.
  That is deliberate: a persisted lease could outlive the app or caretaker
  process it describes.
* **TTL** is captured on the record at renew/touch time from the app registry
  entry's ``idle_seconds``. An unset/``null`` value uses
  :data:`DEFAULT_IDLE_SECONDS` (600 s). ``idle_seconds: 0`` is valid and means
  a zero-length lease: the record is still written (``last_activity`` is
  reported) but ``now < last_activity + 0`` is never true, so the lease is
  never active and can never block an ensure. Negative/non-finite values are
  rejected by registry validation and defensively fall back to the default
  here. Capturing the TTL in the record is what lets the ensure guard evaluate
  an active lease even while the registry file is temporarily unreadable or an
  entry is invalid (a config read can never disable the guard).
* **Active** means ``now < last_activity + ttl_seconds``. An expired lease stays
  visible (with ``active: false`` and ``remaining_seconds: 0``) as diagnostics;
  only an active lease blocks an engine ensure.
* Thread/async-safe: a :class:`threading.Lock` guards the small dict updates and
  is never held across an ``await``. Waiters release it while sleeping.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

#: Lease TTL used when an app entry does not set ``idle_seconds``.
DEFAULT_IDLE_SECONDS = 600.0

#: The only two lease sources. ``observer`` is an MCP request seen by the
#: optional per-app observer; ``touch`` is the explicit control route.
LEASE_SOURCES = ("observer", "touch")


@dataclass(frozen=True)
class LeaseRecord:
    """One app's last observed activity and the TTL captured at that renewal."""

    last_activity: float
    source: str
    ttl_seconds: float


def effective_ttl_seconds(idle_seconds: float | None) -> float:
    """Resolve the lease TTL from a registry entry's ``idle_seconds``.

    ``None`` means unset and uses :data:`DEFAULT_IDLE_SECONDS`. ``0`` is a real
    zero-length TTL. Invalid values are rejected at registry validation; this
    helper falls back to the default instead of producing a non-finite lease.
    """
    if idle_seconds is None:
        return DEFAULT_IDLE_SECONDS
    try:
        value = float(idle_seconds)
    except (TypeError, ValueError):
        return DEFAULT_IDLE_SECONDS
    if not math.isfinite(value) or value < 0:
        return DEFAULT_IDLE_SECONDS
    return value


class ActivityLeaseStore:
    """Thread/async-safe in-memory activity leases, one store per process."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._records: dict[str, LeaseRecord] = {}

    def now(self) -> float:
        """Current time from the injected clock (epoch seconds)."""
        return float(self._clock())

    def touch(
        self,
        app_id: str,
        source: str = "touch",
        ttl_seconds: float | None = None,
    ) -> LeaseRecord:
        """Renew (or create) the lease for ``app_id`` and return the record.

        ``ttl_seconds`` is the registry entry's ``idle_seconds`` at renew time;
        unset/``None`` uses the 600 s default (``0`` is a real zero-length TTL).
        Raises :class:`ValueError` for an empty app id or an unknown source;
        callers validate the app against the registry first.
        """
        if not isinstance(app_id, str) or not app_id:
            raise ValueError("app_id must be a non-empty string")
        if source not in LEASE_SOURCES:
            raise ValueError(f"source must be one of {LEASE_SOURCES!r}, got {source!r}")
        record = LeaseRecord(
            last_activity=self.now(),
            source=source,
            ttl_seconds=effective_ttl_seconds(ttl_seconds),
        )
        with self._lock:
            self._records[app_id] = record
        return record

    def record(self, app_id: str) -> LeaseRecord | None:
        """Return the last record for ``app_id`` (expired or not), or ``None``."""
        with self._lock:
            return self._records.get(app_id)

    def records(self) -> dict[str, LeaseRecord]:
        """Snapshot of every record (for the ensure guard's store-only check)."""
        with self._lock:
            return dict(self._records)

    def clear(self, app_id: str | None = None) -> None:
        """Forget one app's lease, or every lease when ``app_id`` is ``None``."""
        with self._lock:
            if app_id is None:
                self._records.clear()
            else:
                self._records.pop(app_id, None)

    def state(
        self,
        app_id: str,
        ttl_seconds: float | None = None,
        *,
        now: float | None = None,
    ) -> dict[str, object] | None:
        """Lease state for ``app_id``, or ``None`` if never touched.

        By default the TTL captured on the record at renewal is used; passing
        ``ttl_seconds`` explicitly overrides it (diagnostics/tests only).
        Epoch fields (``renewed_at``/``expires_at``) are raw numbers here; the
        API layer formats them as UTC strings. ``remaining_seconds`` is clamped
        at zero. ``active`` is strictly ``now < expires_at``.
        """
        record = self.record(app_id)
        if record is None:
            return None
        ttl = (
            record.ttl_seconds
            if ttl_seconds is None
            else effective_ttl_seconds(ttl_seconds)
        )
        at = self.now() if now is None else float(now)
        expires_at = record.last_activity + ttl
        remaining = expires_at - at
        return {
            "active": remaining > 0,
            "source": record.source,
            "renewed_at": record.last_activity,
            "expires_at": expires_at,
            "ttl_seconds": ttl,
            "remaining_seconds": max(0.0, remaining),
        }
