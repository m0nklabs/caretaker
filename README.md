# caretaker

Caretaker's mission is to become an exceptional **cross-platform resource and
service manager/controller**, complementary to Guardian. Caretaker owns host
lifecycle/resource execution; Guardian owns client policy, routing, traffic and
application protocols. This is a planned expansion, not a claim that a generic
controller, complete cross-platform support or state-of-the-art performance ships.

**Implemented today:** llama.cpp lifecycle and Comfy/TTS/STT adapters, behind an
authenticated control API (default loopback `:11441`), with workload-specific
health, idle and resource coordination. Inference remains on the engine endpoints;
Caretaker is not a second general inference gateway. Existing Comfy TCP wake-proxy
behavior is adapter-specific and does not share the control routes' Bearer gate.
Linux systemd and Windows direct-process/NSSM paths exist; macOS support is not
established (non-Windows llama process selection currently defaults to systemd).

[PLAN.md](PLAN.md) is the **canonical roadmap**, with evidence/status distinctions,
the OS/install/CPU/CUDA/ROCm/Metal matrix, R1–R7 planned tracks, dependencies and
acceptance gates: authoritative desired/observed state and generations, onboarded
adapters, reconciliation/drain/leases, multi-resource capacity, security/redacted
observability, reproducible debugging and baseline-calibrated innovation. Original
A–E history remains there, explicitly historical. Unit CI does not certify native
services or GPUs; untested cells remain explicit.

See [AGENTS.md](AGENTS.md) for engineering rules and [the handoff](docs/HANDOFF.md)
for dated evidence and open work. Current Linux deployment topology and the
running-head check are in [docs/deployment.md](docs/deployment.md). Deployment
drift [#19](https://github.com/m0nklabs/caretaker/issues/19),
review infrastructure [#21](https://github.com/m0nklabs/caretaker/issues/21)
and local coverage [#22](https://github.com/m0nklabs/caretaker/issues/22)
remain distinct from the mission documentation; merged source is not proof of
running deployment. No runtime/service change follows from this roadmap.

The ComfyUI lifecycle commands are optional; [docs/COMFY_LIFECYCLE.md](docs/COMFY_LIFECYCLE.md)
describes what caretaker does when they are absent (no release path, one arm-time
report) and how a failing configured stop is retried.

The app GPU lifecycle matrix ([docs/APP_GPU_LIFECYCLE_MATRIX.md](docs/APP_GPU_LIFECYCLE_MATRIX.md))
is the proposal for managing Unreal Editor, Blender, Unity and Godot as GPU workloads.
Slice 2 (the read-only monitor) and slice 3a are implemented: `caretaker/apps.py` serves
`GET /apps/status` from the JSON registry named by `CARETAKER_APPS_FILE` (unset/blank
means unconfigured; the tracked example [config/apps.example.json](config/apps.example.json)
is never auto-loaded), reporting unit state + MainPID, per-PID VRAM, a non-renewing
HTTP GET readiness probe (marked `X-Caretaker-Probe` with a per-process random
token), live GPU
totals/residents, and the in-memory activity lease + optional observer state.
Slice 3a adds `POST /apps/<id>/touch` (explicit lease renewal) and a typed
`409 gpu_busy_app_active` refusal with an opt-in bounded
`wait_for_app_lease_seconds` on `/ensure`, `/strata/ensure`, `/basalt/ensure` and
`/comfy/ensure`; the Comfy wake proxy and `start_comfy()` take the same guard.
Leases are per caretaker process, capture their TTL at renewal, and a restart
clears them; the guard reads the in-memory store so an unreadable/invalid
registry cannot disable it (only unset/blank `CARETAKER_APPS_FILE` short-circuits).
The optional per-app MCP-request observer (`observer` block in the registry,
disabled by default, documented in the example) is an HTTP-only reverse proxy;
WebSocket upgrades are refused with 426 and bind failures are non-fatal typed
errors in `/apps/status`. Its `listen_host` is loopback-only by default
(`127.0.0.0/8`, `::1`, `localhost`); a non-loopback address requires
`"allow_non_loopback": true` and is otherwise rejected with typed
`observer_non_loopback_not_allowed`. Observer renewal touches the store with the
startup TTL (no per-request registry read); a client disconnect while streaming
closes an idle upstream stream, and shutdown is bounded (1 s graceful timeout,
concurrent listeners). Idle eviction, graceful unload/save-and-quit,
per-app ensure/release routes and `systemctl start/stop` are **slice 3b+** and are
not implemented.

## Strata model profiles

Caretaker generates a `strata serve --profile` run config from each `kind: strata`
model entry and copies the entry's `strata.exe` and `strata.arch` verbatim; it never
invents or rewrites an engine route. The Qwen4 entries (`qwen4-35b-a3b` and
`qwen4-35b-a3b-loop`) keep `exe: component:strata-q4-lite/strata` and
`arch: qwen4exp_q4_lite`. `strata-q4-lite` is the **shape component** name, not the
removed second program: its active package contains the main `strata` binary (and
`strata-vision`), and Strata's own component resolver maps a `component:`
reference to the active installed engine package. The version follows signed-feed
updates, so do not pin a version path; the switch needs no caretaker change. The
retired `STRATA_QWEN4_ON_MAIN` switch is not emitted. Background:
[caretaker#95](https://github.com/m0nklabs/caretaker/issues/95) and
[Guardian #233](https://github.com/m0nklabs/guardian-llmprovider-gateway/issues/233).

## Development checks

Use a dedicated virtual environment rather than system or shared-runner packages:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pip check
.venv/bin/python -m ruff check caretaker tests
.venv/bin/python -m compileall -q caretaker tests
.venv/bin/python -m pytest tests/ -q -p no:cacheprovider \
  --cov=caretaker --cov-report=term-missing --cov-fail-under=80
```

CI runs the same installation and checks in isolated Python 3.12 and 3.14
virtual environments. Pytest, pytest-asyncio and Ruff versions are pinned in
`pyproject.toml`; Ruff also rejects a mismatched executable version. Its target
is the minimum supported Python 3.12, not the developer's interpreter. The local
coverage floor measures `caretaker/`, not the whole checkout; no Codecov upload or
external coverage status is required. Runtime and transitive dependencies are not
fully locked by these development-tool pins.
The repository owns this CI job because the shared workflow installs unpinned
Ruff and uses preinstalled runtime dependencies; a local dev pin alone would not
control that workflow.

### Test isolation

The default pytest suite installs an I/O guard (`tests/conftest.py`,
`tests/io_guard.py`). Network/DNS and host-process operations must be mocked;
Comfy TCP tests explicitly register their own loopback listeners. An unexpected
operation fails the test instead of being silently treated as a backend outage.
Use `httpx.MockTransport` for HTTP contract tests and injected process doubles
for lifecycle tests. This is a regression guard, not an OS sandbox for untrusted
code; importing a module before fixtures or deliberately replacing the guard
can bypass it. The guard also records violations so swallowing its exception
does not turn an accidental production request into a passing test.

The cross-repository Guardian argument-parity test is skipped by default. On an
explicitly approved integration host, run only that test with:

```sh
.venv/bin/python -m pytest tests/test_phase_a.py -k crosscheck \
  --run-guardian-parity -q -p no:cacheprovider
```

This permits one exact Guardian bridge subprocess, not general parent-process
I/O. Code imported by that external child is outside the unit-test guard; review
its effects before opting in. CI does not enable this integration.

For TTS/STT launches, the parent closes its log-file handle after process creation,
including failed or cancelled starts; the child keeps its inherited output handle.
Log-file opening remains a small synchronous operation with a documented local
lint exception, not a background open that could outlive cancellation.
