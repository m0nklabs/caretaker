# GPU app lifecycle matrix — Unreal, Blender, Unity and Godot as caretaker workloads

**Status:** slice 1 (this matrix document) merged as PR #109 (`101cd41`); slice 2
(read-only monitor: `caretaker/apps.py` + `GET /apps/status`, `CARETAKER_APPS_FILE`
registry knob, example `config/apps.example.json`) merged as PR #110 (`10d40d5`).
**Slice 3a is implemented in its own PR:** in-memory activity lease,
`POST /apps/<id>/touch`, optional per-app MCP-request observer and the active-lease
`409 gpu_busy_app_active` refusal with an opt-in bounded wait on the four ensure
paths. **Slice 3b is not implemented:** idle eviction, per-app verified graceful
unload (A7), per-app ensure/release routes and live app cycles. Slices 4–5
remain not implemented. No SIGKILL, sudo or `systemctl start/stop` exists in 3a;
app units are never started or stopped by this code. Operator direction 2026-12-29: Unreal Editor,
Blender and (soon) Unity are managed by caretaker as GPU workloads, coordinated with
every other GPU request (llama/strata/basalt ensure, ComfyUI, TTS/STT); implementation
started in the 06:00Z loop run. Every cell is turned into a hermetic test as its slice
lands.
**Author:** Cuckoo / loopwarden, guardian-caretaker loop.
**Measured:** aikvm3, 2026-12-29 01:00Z — GPU0 RTX 3060 12 GB, 3321 MiB used; GPU1
RTX 5060 Ti idle.
**Tracking:** caretaker#108; related caretaker#32 (GPU arbitrage: ComfyUI/TTS/STT not
wired on aikvm3), `docs/COMFY_LIFECYCLE.md`, `docs/BASALT_ENGINE_LIFECYCLE_MATRIX.md`.

## What makes apps harder than engines

Four properties, all observed rather than assumed:

1. **Long-lived GUI processes with unsaved user work.** An engine is a disposable
   server process: killing it loses nothing but in-flight requests. Unreal, Blender and
   Godot editors hold a user's open scene, unsaved edits and interactive state. An
   eviction that is not a verified graceful save-and-quit must not happen, and a hard
   stop is a last resort for an explicit release, never an automatic eviction step.
2. **Other-user system units.** The app units run as `unreal` or `gamedev`, not as the
   caretaker user `flip`, and are started through system systemd
   (`unreal-editor-business-tycoon.service`, `blender-mcp.service`,
   `godot-mcp-kiem.service`). Lifecycle control therefore needs privilege boundaries
   (target: an explicit per-unit sudo allow-list) that engine units owned by `flip`
   do not.
3. **MCP servers are both the readiness and the activity signal.** Each app exposes an
   MCP endpoint (`:18001`, `:18003`, `:9080`; Blender through its addon and
   `mcp-for-blender` bridges) that agents use for real work and that caretaker can
   probe for readiness. The same port is the only signal that tells "an agent is
   working here" from "nobody touched this for ten minutes" — so the probe and the
   observer must never be confused: a caretaker readiness probe must not renew the
   activity lease.
4. **No VRAM budgeting for apps today.** Caretaker has no knowledge of interactive
   apps. `_free_gpu_memory()` asks only ComfyUI to release; `_log_gpu_processes()`
   logs `nvidia-smi --query-compute-apps` lines without acting; there is no
   activity/lease signal and no admission rule for apps. An engine ensure that needs
   VRAM currently cannot see (and therefore cannot negotiate with) Unreal's 1.4 GiB
   or the fixed Frigate/ffmpeg residents.

## Measured state (aikvm3, 2026-12-29 01:00Z)

| App | Unit (user) | Now | MCP endpoint | VRAM / RSS |
| --- | --- | --- | --- | --- |
| Unreal 5.9 Editor (BusinessTycoon, `/opt/unreal-engine/UE_5.9/...`) | `unreal-editor-business-tycoon.service` (system, `User=unreal`) | active, MainPID 2378908 | `127.0.0.1:18001` (UE MCP plugin; `GET /mcp` → 405, streamable HTTP alive) | 1436 MiB GPU0 |
| Blender 5.3.1 GUI | `blender-mcp.service` (system, `User=gamedev`, `xvfb-run ... /opt/blender/5.3.1/blender`) | active, PID 2988412 | addon + uvx `mcp-for-blender` bridges (no fixed port scan done yet) | 344 MiB GPU0 |
| Unity 6.7 (kvm3) | no editor unit yet; only `unity-mcp-kvm3.service` (`User=gamedev`, mcp-for-unity 10.4.0) | MCP server active, no editor | `127.0.0.1:18003` | 0 GPU (server only) |
| Godot 4.8 (kiem) | `godot-mcp-kiem.service` (system, `User=gamedev`, xvfb-run Godot editor) | active, PID 1550788 | `127.0.0.1:9080` (401 without token) | ~1.1 GB RSS |
| TTS/STT | — (adapters exist; no wired unit on aikvm3) | not configured on aikvm3 (caretaker#32) — out of scope until wired | — | — |
| ComfyUI | `comfyui.service` (system, user `flip`) | idle-stopped | — | dynamic (already managed) |
| llama / strata / basalt | caretaker-managed units/processes | unloaded | — | model-sized (already managed) |
| Frigate + ffmpeg | docker (Frigate) + system ffmpeg | resident 4+ days | — | 150 + 356 MiB GPU0 — **never touched** |
| Windows game PCs (winpc101 / winpc245) | `studio-launch-service` (`127.0.0.1:8650`, allow-listed SSH+PowerShell scripts) and SSH tunnels `127.0.0.1:18000` → winpc245 UE MCP, `:18002` → winpc101, `:9876` → winpc245 Blender | outside this host | tunnels | — |

Measured details that are easily lost in an inventory:

- **Blender has two process classes.** The long-lived GUI is `blender-mcp.service`;
  short-lived `blender --background --factory-startup --python scripts/...` runs exist
  as separate transient processes (e.g. PID 1772031, 685 MB RSS). They are jobs, not
  managed apps: count their VRAM in the arithmetic, but never evict them as apps.
- **Godot's ~1.1 GB is RSS, not VRAM.** Its per-PID VRAM is not measured yet; slice 2
  measures it. All figures in this table are point-in-time snapshots, not budgets.
- **GPU0's measured 3321 MiB is not fully accounted for by the rows above.** The rows
  sum to 2286 MiB (Unreal 1436 + Blender 344 + Frigate/ffmpeg 506). At 01:00Z the
  remaining ~1035 MiB was a transient unmanaged Chromium GPU process (937 MiB,
  Playwright's `chrome --type=gpu-process` under
  `/home/gamedev/.cache/ms-playwright/chromium-1255/chrome-linux64/`, PID 1771332)
  plus ~98 MiB unlisted graphics/X overhead. Re-measured at 01:35Z with Chromium
  gone: GPU0 used 2370 MiB = 2286 + ~84 MiB graphics/X (GPU1's 14,704 MiB `basalt`
  process at 01:35Z is on the other card and outside this GPU0 arithmetic). Transient
  unmanaged GPU consumers such as Playwright Chromium are not apps: count their live
  VRAM, never evict them as an app. Slice 2 identifies and tracks the remainder, and
  admission must read live `nvidia-smi` totals rather than these table constants.

## Slice 2 monitor — implemented (read-only)

`caretaker/apps.py` serves `GET /apps/status` behind the existing `CARETAKER_KEY`
Bearer gate (flat JSON, no `detail` wrapper) and returns unit/MainPID, per-PID VRAM,
the non-renewing readiness probe and live GPU totals/residents for A1–A4 and A8.
Slice 3a adds A5/A6 (activity lease and source) to the same response; A7 (graceful
unload evidence) remains slice 3b and is explicitly absent, so no app route or
adapter claims a graceful unload. An untouched app still reports
`last_activity: null` and `lease: null`. The monitor itself mutates nothing: it runs only
`systemctl is-active`, `systemctl show -p MainPID --value`, read-only `nvidia-smi`
queries and HTTP **GET** readiness probes, never start/stop/restart, sudo or SSH.

**Registry (`CARETAKER_APPS_FILE`).** The fixed knob is read at **call time** (same
idiom as `CARETAKER_COMFY_*`); unset/blank means `configured: false`, an empty app
map and **no** error, and never auto-loads the tracked example. The example ships at
`config/apps.example.json` (marked example-only; the recommended host-local live path
is `config/apps.json`, gitignored — or any path the env names). Each entry validates
`id` (object key or `id` field), `name` (optional), `unit` (required systemd unit,
no whitespace and not option-like), `host` (default/only `local`; any other host is a
typed `unsupported_app_host` error and is never SSH-probed), `ready_url` (optional
http/https URL), `process_match` (optional list of executable-name substrings),
`vram_mb` and `idle_seconds` (optional non-negative finite numbers; slice 3a uses
`idle_seconds` as the in-memory lease TTL, default 600 s when unset and never active
when `0`), an optional `observer` object (slice 3a; see below), and `eviction_rank`
(optional non-negative
integer). A missing/malformed file or an invalid entry is a typed error in `errors`;
valid entries still report, and `/apps/status` still answers 200 with
`configured: false` when the file could not be loaded — never a crash or a fabricated
probe result. A malformed bracketed `ready_url` (`urlparse` rejects unbalanced
brackets and invalid IPv6 literals) and an unresolvable `~user` in the registry path
are caught and reported as typed errors (the literal path then yields
`apps_file_not_found`), never an HTTP 500. Unparseable JSON — including an integer
over CPython's `int_max_str_digits` limit and deeply nested JSON — is a typed
`apps_file_invalid_json` error, never a crashed snapshot. In the canonical
`{"apps": {...}}` form, any other non-`_` top-level key is reported as a typed
`unexpected_registry_key` error rather than silently dropped (valid entries still
report); `_`-prefixed metadata keys are ignored in both forms, while the bare
id-keyed map keeps validating every non-`_` key as an entry.

**Probes.**

- A1: `systemctl is-active <unit>` and `systemctl show -p MainPID --value <unit>`
  (argv, no shell, bounded timeout). Known systemd states pass through; empty or
  unexpected output, a timeout or a failed command is `unit_state: "unknown"` with a
  reason and a typed error. A `MainPID` of `0` is reported as `0`; a failed/unparsable
  probe is `null` plus an error.
- A2/A3: the compute-apps query is `pid,process_name,used_gpu_memory,gpu_uuid` (the
  required three fields plus the uuid column — see A8). Every row is reported per PID;
  each row is attributed to **at most one** app: the first configured entry in
  registry order whose `process_match` selects it (a case-sensitive substring of the
  process name or exe basename) owns the row (the same ownership decision as
  `gpu_residents[].app`), and the per-app `processes`/`vram_mb` derive from that
  decision, so overlapping patterns cannot double-count VRAM. An app's `vram_mb` is
  the sum of its owned rows, never a GPU total. An entry with no
  `process_match` configured reports `vram_mb: null` (no way to attribute rows —
  unknown, not a fabricated zero); a configured `process_match` with no owned rows is
  a measured `0`. `nvidia-smi` failure or malformed output gives `vram_mb: null` plus
  a typed error, never `0`.
- A4: readiness is a plain HTTP **GET** to `ready_url`, reading headers only
  (`client.stream("GET", ...)`, `follow_redirects=False`); never POST and never an MCP
  initialize. The GET carries `X-Caretaker-Probe` with a per-process random token
  (`READINESS_PROBE_HEADER_VALUE`); the observer excludes exactly that token from
  lease renewal, because MCP-over-HTTP also uses GET for SSE and the method alone
  cannot distinguish caretaker's probe from client activity, while a fixed public
  literal could be forged/reused by a client. The streamed GET is wrapped in a wall-clock
  `asyncio.timeout(_READY_PROBE_TIMEOUT_S)` total deadline (httpx's timeout is only
  per operation, so a trickling endpoint cannot hold the status call open), and its
  client sets `trust_env=False` so `HTTP_PROXY`/`ALL_PROXY` cannot divert the probe
  and fake a proxy 407/502 as readiness. Any HTTP
  status means the endpoint answered (`ready: true`, `http_status` recorded) —
  401/405/406 are normal for an unauthenticated GET on an alive MCP surface; a
  connection error, timeout or wall-clock expiry is `ready: false` with a reason; an
  unset URL is `ready: null` with `"no ready_url configured"`.
- A8: `--query-gpu=index,uuid,memory.used,memory.total` plus the full compute-apps
  resident list (per PID, including non-app rows). Each GPU reports `used_mb`,
  `total_mb`, `compute_apps_mb` and `residual_mb = used_mb - compute_apps_mb`
  (graphics/X/unlisted). The `gpu_uuid` column is additive and necessary: without it
  a multi-GPU host could not attribute a row to its card and the per-GPU residual
  could not close. Rows whose uuid is not in the totals withhold the residual with a
  typed error; a negative residual is reported as-is, never clamped. Fixed residents
  (Frigate, ffmpeg) and transient unmanaged consumers (e.g. Playwright Chromium)
  appear with `app: null`; they are counted, identified as non-app, and never treated
  as evictable.

**What slice 2 distinguishes and what it cannot.** Per-PID rows plus the unit MainPID
are enough to list each matched PID and mark a row whose PID equals the MainPID
(`is_main_pid`). The measured units wrap the app in `xvfb-run`, so the unit MainPID is
the wrapper and the GPU row is its child; slice 2 does not resolve the process tree.
Blender's GUI row and a transient `blender --background` row share the executable
name, and `nvidia-smi` exposes only pid/process_name/VRAM (no argv); slice 2 reports
both per PID and sums both into the app's VRAM, and **cannot** tell which row is the
GUI versus the background job. An extra `UnrealEditor` row from another project also
matches `process_match: ["UnrealEditor"]`; the per-PID rows make that visible, while
the per-app sum includes it. Unity's `:18003` GET proves the MCP server surface, not
an editor (no editor unit exists yet). Separating these classes is later-slice (3b/4)
work.
Overlapping patterns are deterministic but not additive: the first matching registry
entry owns the row; a later matching entry reports only its own owned rows (a measured
`0` when it owns none), and no row is counted in two apps.

**Unreal transition (measured 2026-12-29 06:12Z).** A new launcher was installed at
06:08Z: `/usr/local/bin/unrealctl` → `/opt/unreal-kvm3/bin/unrealctl`, a thin CLI for
an **on-demand, per-project Unreal launcher** (MCP gateway default
`http://127.0.0.1:18004/mcp`, env `UNREAL_KVM3_MCP_URL`; `projects, start, status,
stop, logs, call, exec`). The skill catalog marks the old persistent BusinessTycoon
editor and static `:18001` route retired. At 06:12Z the gateway `:18004` was **not
listening**, while the old unit `unreal-editor-business-tycoon.service` was still
active (MainPID 2378908; UnrealEditor PID 2378982, 1436 MiB GPU0) and a second
UnrealEditor ran without a systemd unit (PID 610857, `User=unreal`, project
`/opt/metahuman-hero/project/NerveSplat_v2/NerveSplat_v2.uproject`, 438 MiB GPU0,
launched via `sudo -n -u unreal ... xvfb-run ...`). `nvidia-smi` therefore showed two
UnrealEditor rows summing 1874 MiB, which `process_match: ["UnrealEditor"]` selects
together; per-project attribution and the on-demand launcher are **not** systemd-unit
monitorable and need a gateway/project-aware adapter (slice 3b/4, out of slice 2/3a
scope). The 01:00Z table remains a point-in-time snapshot.

### Live read-only snapshot (aikvm3, 2026-12-29 06:09:10Z)

Captured in-process with the worktree module and a temporary registry copy of
`config/apps.example.json` under `/tmp` (deleted afterwards); no `.env` edit, no
start/stop. Immediately after the snapshot, `systemctl is-active`/`show -p MainPID`
reported all four units `active` with MainPIDs `2378908` (unreal), `2988395`
(blender), `705853` (godot) and `1023895` (unity), and `nvidia-smi` reported the same
five compute-app rows and GPU totals shown below. Godot's MainPID had already moved
again since the 01:00Z table (`1550788`); its unit was active but no Godot row was on
the GPU at snapshot time. Unreal has a second project row (`NerveSplat_v2`, PID
`610857`, 97 MiB) on GPU1 that `process_match: ["UnrealEditor"]` selects; GPU0's
arithmetic closes exactly as before: 2371 used = 150 (Frigate) + 356 (ffmpeg) + 1436
(Unreal) + 344 (Blender) = 2286 + 85 residual; GPU1: 208 = 97 + 111 residual. No
Chromium transient was resident at this snapshot. Readiness GETs returned 405
(unreal), 401 (godot), 406 (unity); Blender has no fixed `ready_url` yet. The second
UnrealEditor row was transient across the transition: 97 MiB on GPU1 at 06:09:10Z
(shown above), 438 MiB on GPU0 in the 06:12Z lead measurement (two rows, 1874 MiB
total), and gone again by the 06:13:12Z re-read (GPU0 used 2371 = 2286 + 85, GPU1
used 2, only PID 2378982 remaining) — live per-PID rows move, which is exactly why
slice 2 re-reads them instead of caching a budget. Godot and Unity have
`process_match` configured and no GPU row, so their measured `0` is a real no-match
(not the unknown `null` an entry without `process_match` reports).

```json
{"ok":true,"at":"2026-12-29T06:09:10Z","configured":true,"registry_file":"/tmp/caretaker-apps-snapshot.5asR7v/apps.json","apps":{"unreal":{"id":"unreal","name":"Unreal 5.9 Editor (BusinessTycoon)","unit":"unreal-editor-business-tycoon.service","host":"local","unit_state":"active","unit_state_reason":null,"main_pid":2378908,"processes":[{"pid":2378982,"process_name":"/opt/unreal-engine/UE_5.9/Engine/Binaries/Linux/UnrealEditor","vram_mb":1436,"gpu":0,"is_main_pid":false},{"pid":610857,"process_name":"/opt/unreal-engine/UE_5.9/Engine/Binaries/Linux/UnrealEditor","vram_mb":97,"gpu":1,"is_main_pid":false}],"vram_mb":1533,"vram_estimate_mb":1436,"ready_url":"http://127.0.0.1:18001/mcp","ready":true,"http_status":405,"ready_reason":null,"process_match":["UnrealEditor"],"idle_seconds":600,"eviction_rank":1,"last_activity":null,"lease":null},"blender":{"id":"blender","name":"Blender 5.3.1 GUI","unit":"blender-mcp.service","host":"local","unit_state":"active","unit_state_reason":null,"main_pid":2988395,"processes":[{"pid":2988412,"process_name":"/opt/blender/5.3.1/blender","vram_mb":344,"gpu":0,"is_main_pid":false}],"vram_mb":344,"vram_estimate_mb":344,"ready_url":null,"ready":null,"http_status":null,"ready_reason":"no ready_url configured","process_match":["blender"],"idle_seconds":600,"eviction_rank":2,"last_activity":null,"lease":null},"godot":{"id":"godot","name":"Godot 4.8 (kiem)","unit":"godot-mcp-kiem.service","host":"local","unit_state":"active","unit_state_reason":null,"main_pid":705853,"processes":[],"vram_mb":0,"vram_estimate_mb":0,"ready_url":"http://127.0.0.1:9080","ready":true,"http_status":401,"ready_reason":null,"process_match":["Godot_v4.8"],"idle_seconds":600,"eviction_rank":3,"last_activity":null,"lease":null},"unity":{"id":"unity","name":"Unity 6.7 MCP server (kvm3; server only, no editor unit yet)","unit":"unity-mcp-kvm3.service","host":"local","unit_state":"active","unit_state_reason":null,"main_pid":1023895,"processes":[],"vram_mb":0,"vram_estimate_mb":0,"ready_url":"http://127.0.0.1:18003/mcp","ready":true,"http_status":406,"ready_reason":null,"process_match":["Unity"],"idle_seconds":600,"eviction_rank":4,"last_activity":null,"lease":null}},"gpus":[{"index":0,"used_mb":2371,"total_mb":12288,"compute_apps_mb":2286,"residual_mb":85},{"index":1,"used_mb":208,"total_mb":16311,"compute_apps_mb":97,"residual_mb":111}],"gpu_residents":[{"pid":903610,"process_name":"frigate.detector:ov","vram_mb":150,"gpu":0,"app":null},{"pid":904011,"process_name":"/usr/lib/ffmpeg/8.0/bin/ffmpeg","vram_mb":356,"gpu":0,"app":null},{"pid":2378982,"process_name":"/opt/unreal-engine/UE_5.9/Engine/Binaries/Linux/UnrealEditor","vram_mb":1436,"gpu":0,"app":"unreal"},{"pid":2988412,"process_name":"/opt/blender/5.3.1/blender","vram_mb":344,"gpu":0,"app":"blender"},{"pid":610857,"process_name":"/opt/unreal-engine/UE_5.9/Engine/Binaries/Linux/UnrealEditor","vram_mb":97,"gpu":1,"app":"unreal"}],"gpu_residual_note":"residual_mb = used_mb - compute_apps_mb (graphics/X/unlisted); includes fixed and transient non-app residents, which are never evicted","errors":[],"slice":"monitor (read-only, slice 2); activity lease, MCP-request observer and eviction are slice 3"}
```

## Slice 3a — activity lease, MCP observer and active-lease refusal (implemented)

Slice 3a adds three things and deliberately stops before eviction: an in-memory
activity lease (`caretaker/apps_lease.py`, used by `caretaker/apps.py`), an optional
per-app MCP-request observer (`caretaker/apps_observer.py`), and a shared active-lease
guard on every ensure path. The response's `slice` note is
`monitor + activity lease and MCP-request observer (slice 3a); eviction and graceful
unload are slice 3b`. No app unit is started, stopped, killed or evicted by this code;
there is no `POST /apps/<id>/ensure` or `/release`, no SIGKILL and no sudo/systemctl
mutation.

### Activity lease

- **In-memory and per caretaker process.** Leases live only in the running daemon:
  a caretaker restart clears every lease (nothing is persisted). An app therefore
  looks idle after a restart until a new observer request or explicit touch renews it.
  This is documented, not an accident; no lease file exists.
- **TTL** is the app entry's `idle_seconds`, **captured on the lease record at
  renew/touch time**; unset/`null` uses the documented default **600 s**.
  `idle_seconds: 0` is a valid zero-length TTL: the touch is still recorded
  (`last_activity` is reported) but `now < last_activity + 0` is never true, so the
  lease is never active and can never block an ensure. Negative/non-finite values are
  rejected at registry validation. Those are the only 0/None edges; there is no
  separate "always active" value. A later config change does not extend or shorten
  an existing lease; the next renewal captures the then-current TTL. Capturing the
  TTL in the record is what lets the ensure guard evaluate active leases from the
  store even when the registry file is temporarily unreadable or an entry is invalid.
- **Active** is strictly `now < last_activity + ttl_seconds`. An expired lease stays
  visible with `active: false` and `remaining_seconds: 0` as diagnostics.
- **Sources** are exactly `observer` (a proxied MCP request seen by the observer) and
  `touch` (the explicit control route). A later renewal replaces the recorded source
  with the new one.
- **Probes and status never renew.** `GET /apps/status` reads the store; its readiness
  GET carries `X-Caretaker-Probe` with the per-process token and is excluded by the
  observer. Reading a lease is never a write; the status route creates no lease for
  an untouched app (`last_activity: null`, `lease: null`).
- Per-app fields in `/apps/status` keep the existing names and add `observer`:
  `last_activity` (UTC ISO timestamp or null), `lease` (null or
  `{active, source, renewed_at, expires_at, ttl_seconds, remaining_seconds}`) and
  `observer` (`{configured, enabled, running, listen_host, listen_port, listen,
  upstream_url, error}`). No existing monitor field was removed.

### Explicit touch — `POST /apps/<id>/touch`

Behind the existing `CARETAKER_KEY` Bearer gate, no request body, no side effects
beyond the in-memory lease (no probe, no lifecycle action). Returns flat JSON
`{"ok": true, "app": "<id>", "name": "...", "last_activity": "<ISO>", "lease": {...}}`.
Typed flat errors (no `detail` wrapper): unknown app -> `404 app_not_found` naming the
app and `configured: true`; registry unconfigured/unreadable -> `400
apps_registry_not_configured` with `configured: false`. Touch is **not** guarded by
the active-lease refusal: it is how a caller renews an already-active lease.

### Optional MCP-request observer

The registry gains an optional per-app block; an entry **without** `observer` behaves
exactly as before and starts no listener. The tracked example
`config/apps.example.json` keeps every app unscoped and documents the shape in its
top-level `_observer_example` metadata (with `enabled: false`); no host-local
`config/apps.json` is changed by this slice.

```json
"observer": {
  "enabled": true,
  "listen_host": "127.0.0.1",
  "listen_port": 19080,
  "upstream_url": "http://127.0.0.1:9080",
  "allow_non_loopback": false
}
```

Registry validation (entry omitted; most errors are typed `invalid_observer_config`,
while a non-loopback bind without opt-in is the distinct typed
`observer_non_loopback_not_allowed`; `observer.enabled` defaults to `true` when the
block is present):

- `listen_host`: required non-empty IP literal or DNS hostname (no URL, whitespace,
  port suffix or path). **Loopback by default:** only loopback IP literals
  (`127.0.0.0/8`, `::1`) and the name `localhost` (with optional trailing dot) are
  accepted. Any other address (`0.0.0.0`, `::`, a LAN hostname, ...) is rejected with
  typed `observer_non_loopback_not_allowed` (field `observer.listen_host`) unless the
  same observer block sets `"allow_non_loopback": true` (boolean, default `false`).
  The observer renews a lease before upstream auth and adds no auth of its own, so
  binding beyond loopback without an explicit opt-in would expose a loopback-only
  upstream and let any reachable peer pin the app lease with repeated requests.
- `listen_port`: required integer in **1..65535** (bools/floats/strings rejected).
- `upstream_url`: required **absolute http/https** URL with a host; userinfo
  (`user:pass@`) and fragments are rejected so a secret cannot be embedded or logged.
- Unknown non-`_`-prefixed observer fields are typed errors (catches typos);
  `_`-prefixed metadata keys are ignored.
- Duplicate enabled `(listen_host, listen_port)` pairs across apps are a typed
  `duplicate_observer_listener` error (fields `app`, `owner`, `listen_host`,
  `listen_port`); the first registry entry owns the listener and the later entry is
  omitted. A disabled observer does not reserve a listener. The check is literal
  (no DNS alias resolution); alias collisions surface at bind time as the non-fatal
  typed error below.

Listener lifecycle: `caretaker/server.py`'s lifespan starts one observer per enabled
entry from the registry snapshot read at startup and stops them on shutdown. A bind
failure (or server-start failure) is logged and recorded as a typed
`observer_bind_failed` / `observer_start_failed` error in `GET /apps/status` (per-app
`observer.error` plus top-level `errors`) while the API keeps answering 200; caretaker
never crashes because an observer cannot bind. Registry edits (add/remove/change an
observer) need a caretaker restart to change listeners; `/apps/status` reports the
live runtime listener plus configured/enabled state. Observer shutdown is concurrent
and each listener's uvicorn graceful-shutdown timeout is capped at 1 s, so an open
SSE stream is cancelled and teardown is bounded instead of waiting indefinitely.

Proxy behaviour (a thin HTTP reverse proxy, not a protocol inspector):

- Forwards method, raw path, query and client headers; drops hop-by-hop headers
  (`Connection`, `Keep-Alive`, `TE`, `Trailers`, `Transfer-Encoding`, `Upgrade`,
  `Proxy-Authenticate`, `Proxy-Authorization`) and any header named by `Connection`;
  sets `Host` to the upstream host. `Authorization` and other client headers pass
  through unchanged so the agent's own token reaches the app.
- Streams request and response bodies incrementally (including SSE), preserves
  upstream status and end-to-end headers, and drops hop-by-hop response headers. The
  upstream client sets `trust_env=False` and `follow_redirects=False`. Request
  uploads are queued without blocking so `http.disconnect` is observed even when a
  stalled upstream has backpressure; queued bytes are capped at 64 MiB and exceeding
  the cap aborts with flat `413 app_observer_request_body_too_large` instead of
  buffering without bound.
- Never parses, inspects, captures or logs request/response bodies. Only timestamps
  and safe error type names are logged.
- **Lease renewal happens before forwarding** for every proxied request, with source
  `observer`; it is failure-tolerant (a renewal error is logged and forwarding
  continues). The observer callback touches the in-memory store **directly with the
  TTL captured from the startup registry**; no registry read/parse/validation runs
  per request, so a partial write/deploy or temporarily invalid entry after startup
  cannot silence renewal while the listener keeps proxying. Requests carrying
  `X-Caretaker-Probe` with **exactly** caretaker's per-process random token are
  forwarded **without** renewal — this holds even when `ready_url` points at the
  observer, because the token is the discriminator, not the method or URL. A client
  sending the old/public literal `readiness` (or any other value) is treated as
  activity and renews.
- Upstream transport error before response headers -> flat `502
  {"error": "app_observer_upstream_error", "message": "upstream request failed",
  "app": "<id>"}`, no upstream exception text or credential in the body/log. A client
  disconnect before response headers cancels the upstream send. While streaming, the
  wait for the next upstream chunk races the client-disconnect event, so a disconnect
  while the upstream stream is idle closes the upstream response stream immediately
  instead of waiting for another chunk or upstream close.
- **WebSocket/HTTP Upgrade is a known gap:** it is not proxied. An HTTP Upgrade
  request (or WebSocket scope with the uvicorn denial extension) receives a typed
  `426` flat JSON `{"error": "app_observer_upgrade_not_supported", ...}`; without the
  denial extension a WebSocket scope is closed with code 1008. MCP-over-HTTP
  (streamable HTTP/SSE) apps are the target; the Blender bridge and any
  WebSocket-based MCP transport need a later verification. An upgrade attempt is not
  treated as activity (no renewal) because it is not proxied.

### Active-lease refusal on every ensure path

`caretaker/apps.py` exposes one shared guard used by `/ensure`, `/strata/ensure`,
`/basalt/ensure` and `/comfy/ensure`, **and** by the Comfy wake proxy (before its
pre-start VRAM gate) and `start_comfy()` itself (zero-wait recheck, so every caller is
covered). It runs **before any lifecycle action and before acquiring the lifecycle
lock**; no start/stop/unload/ensure call is made while an app lease is active.
Request-body validation stays where it was: a malformed `/ensure` /
`/strata/ensure` / `/basalt/ensure` body still returns its existing 422 before the
guard, and the existing 409s (`lifecycle_busy`, engine conflicts, ...) remain reachable
when no app lease is active. TTS/STT wake paths are not wired on aikvm3 yet
(caretaker#32; measured-state table above) and remain out of scope until wired, so
`/tts/ensure` and `/stt/ensure` are deliberately unchanged.

- **Leases are checked in the store, not re-derived from `apps`.** Every active lease
  is evaluated from the in-memory record and the TTL captured at its last renewal.
  Only an unset/blank `CARETAKER_APPS_FILE` short-circuits; a configured-but-
  unreadable/malformed registry, an empty `apps` map, or a lease for an invalid/
  omitted app entry still refuses while that lease is active. A config read therefore
  cannot disable the guard.

- **Default: refuse immediately.** No wait unless the caller asks and the deployment
  allows it. When any configured app has an active lease the response is:

```json
HTTP 409, Retry-After: <int seconds>
{
  "error": "gpu_busy_app_active",
  "message": "active activity lease(s) on <app id(s)>; refusing the ensure without touching the app(s)",
  "blocking_apps": [
    {"app": "godot", "name": "Godot 4.8 (kiem)",
     "lease": {"active": true, "source": "observer", "renewed_at": "...",
               "expires_at": "...", "ttl_seconds": 600, "remaining_seconds": 12.3}}
  ],
  "caller_action": "wait for the active app lease to expire and retry, or pass the wait_for_app_lease_seconds query parameter (bounded by CARETAKER_APPS_ACTIVE_WAIT_SECONDS, default 0) to wait",
  "retry_after_seconds": 13
}
```

  Flat top-level body (no `detail` wrapper); `retry_after_seconds` is the ceiling of
  the largest remaining active lease TTL (at least 1) and matches `Retry-After`. 409
  keeps the existing contract distinction: nothing was attempted, versus a 503 for an
  operation that ran and failed.
- **Opt-in bounded wait.** The uniform non-negative query parameter
  `wait_for_app_lease_seconds` is accepted on all four routes. Absent/blank means 0;
  non-numeric, non-finite or negative values are a flat `400
  invalid_wait_for_app_lease_seconds` (no lifecycle call). The deployment cap
  `CARETAKER_APPS_ACTIVE_WAIT_SECONDS` is read at call time; blank/invalid/non-finite/
  negative -> **0** (the default is 0: refuse immediately). Effective wait =
  `min(caller request, env cap, remaining lease TTL)`; with several active apps the
  TTL bound is the **maximum** remaining active TTL (the time until the last active
  lease would expire), so waiting can let all of them expire. The guard sleeps with
  `asyncio.sleep` without holding the lease lock or any lifecycle lock, then
  re-checks: expired leases let the route continue normally; leases still active raise
  the same typed refusal with refreshed `remaining_seconds`/`retry_after_seconds`.
- **Never evict/kill.** Even an expired lease changes nothing about an app process;
  idle eviction and graceful unload are slice 3b. No lease state is changed by the
  guard (it only reads).
- **Comfy wake proxy.** When Comfy is down (non-probe request), the raw wake proxy
  takes the same zero-wait guard **before** the optional `evict` pre-start VRAM gate
  and before any start; an active lease gets a flat raw
  `HTTP/1.1 409 Conflict` with `Retry-After` and the same `gpu_busy_app_active` JSON
  body, and Comfy is never started. `start_comfy()` itself rechecks with zero wait;
  `/comfy/ensure` catches that recheck into the same flat 409 and does not wait twice
  (its route guard owns the opt-in wait). The wake proxy has no opt-in wait
  parameter; it refuses immediately.
- **Known limits:** a lease renewed concurrently *after* the guard's final check can
  still race the ensure (no lock is held across the check and the lifecycle action);
  a caretaker restart clears leases; only an unset/blank `CARETAKER_APPS_FILE`
  short-circuits (so switching to an unrelated registry can still be blocked by a
  previous registry's live lease until it expires — conservative); a request that
  disconnects after reaching the observer may still have renewed its lease
  (conservative: counting it as activity protects work and never evicts). None of
  these limits causes an eviction or kill here.

### Live evidence (slice 3a, aikvm3, 2026-12-29 19:03:41Z)

An isolated in-process check (not a daemon deploy, not a host config change): a
temporary registry under `/tmp` (deleted afterwards) defined one `demo` app with
`idle_seconds: 2`, a real observer listener on `127.0.0.1:19181` forwarding to a tiny
local HTTP echo server on `127.0.0.1:19182`, and a fake read-only
`systemctl`/`nvidia-smi` command double so `status()` could run without reading or
touching a real unit. No real app/systemd unit or engine/Comfy ensure path was called;
no `.env` or `config/apps.json` was edited; both loopback ports were verified free
before and after and the echo server/observer were shut down.

- Status before any proxied request: `lease: null`, `observer: {configured: true,
  running: true, listen: "127.0.0.1:19181"}`, and the readiness probe carried the
  per-process random token (echo saw the token match and `readiness` literal did
  not match); it created no lease.
- A real proxied `GET /mcp?live=1` carrying a (demo) `Authorization` header renewed
  the lease with `source: observer`, `ttl_seconds: 2`, `expires_at:
  2026-12-29T19:03:43Z`; the echo saw the request as `/mcp?live=1` with the header
  present (value never logged).
- A second `status()` call (its readiness GET again traversed the observer with the
  token) left `renewed_at`/`expires_at` unchanged; only `remaining_seconds` fell
  with elapsed time.
- With the registry file rewritten to malformed JSON after the lease was active,
  `guard_app_leases(0)` still raised the typed refusal naming `demo` with its live
  lease (`retry_after_seconds: 2`) — a config read cannot disable the guard.
- With the default cap 0, `guard_app_leases(0)` raised the typed refusal whose
  body fields are `error: gpu_busy_app_active`, `blocking_apps: [{app: "demo",
  lease: ...}]`, `caller_action`, `retry_after_seconds: 2`.
- With `CARETAKER_APPS_ACTIVE_WAIT_SECONDS=5` and a requested wait of 5 s,
  `guard_app_leases(5)` returned after 1.694 s when the 2 s lease expired; the lease
  then reported `active: false`, `remaining_seconds: 0`.

This is evidence of the lease/observer/guard mechanics on loopback, not of a live
app deployment: no observer is enabled in the host registry, no harness MCP URL was
moved, and no eviction/graceful unload path exists in slice 3a.

## Observables (columns of state that must end correctly)

Per-app state that `GET /apps/status` must report and that the lifecycle tests pin:

| # | observable | how it is observed |
| --- | --- | --- |
| A1 | unit / host state | `systemctl is-active` + `MainPID` of the configured unit on the configured host |
| A2 | process identity | the app PID (and for Blender, the GUI PID separately from `--background` PIDs) |
| A3 | per-PID VRAM | `nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory` by PID, never by GPU total |
| A4 | readiness | MCP probe on the app's port (or bridge) — must **not** renew the activity lease |
| A5 | activity lease | last activity timestamp per app (in-memory, per process; restart clears it); lease valid for the `idle_seconds` captured at renewal, default 600 s, `0` never active |
| A6 | lease source | `observer` (proxied MCP request; caretaker's own readiness probe excluded) or `touch` (explicit route) |
| A7 | graceful unload evidence | saved-all / quit acknowledged by the app, or a typed refusal when unsaved changes are detected |
| A8 | fixed residents and live totals | Frigate + ffmpeg (506 MiB GPU0 measured) identified and never evicted; admission reads live `nvidia-smi` totals (transient unmanaged consumers included); the 506 MiB figure is an estimate-only floor without live per-PID VRAM, never added on top of live totals |

Legend (planned notation for the slice 2 test tables; not yet used in the tables below):
`=1` exactly one unit/PID · `→0` must be zero · `armed` lease timestamp set ·
`—` not applicable · **`undefined`** not established, with the reason stated.
Slice 2 implements and pins **A1–A4 and A8** (`tests/test_app_lifecycle_monitor.py`);
slice 3a implements and pins **A5/A6** (`tests/test_app_lease_observer.py`); **A7**
(graceful unload evidence) remains slice 3b and is absent from the response.

## The matrix

| App | Host / unit (user) | Monitor | Activity lease | Load (command → readiness) | Unload graceful → hard | VRAM estimate | Idle / eviction rule | Priority / notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Unreal 5.9 Editor** | aikvm3 · `unreal-editor-business-tycoon.service` (system, `User=unreal`); project BusinessTycoon under `/opt/unreal-engine/UE_5.9/...` | unit state + MainPID; nvidia-smi per PID; ready probe `GET /mcp` on `127.0.0.1:18001` (405 = streamable-HTTP endpoint alive); probe never renews the lease | MCP requests on `:18001` renew the per-app TTL lease when the optional observer is enabled in front of the endpoint (observer placement on this app is still unverified) | `systemctl start unreal-editor-business-tycoon.service`; ready = MCP initialize ok **and** UnrealEditor PID present on GPU with VRAM | graceful: MCP `ProgrammaticToolset` (sandboxed Python) saves assets via `editor_toolset.toolsets.asset.AssetTools` then quit editor; hard fallback: `systemctl stop` — only after verified save/no unsaved changes. Unsaved-changes detection must be verified before eviction is enabled | 1436 MiB GPU0 (measured; `vram_mb` config estimate, not a budget) | idle eviction is slice 3b; active lease → `gpu_busy_app_active` refusal now (3a) | rank configured by operator; slice 3a adds optional observer + active-lease refusal, slice 3b enables eviction; `quit_editor` under xvfb is an open risk |
| **Blender 5.3.1 GUI** | aikvm3 · `blender-mcp.service` (system, `User=gamedev`, xvfb-run `/opt/blender/5.3.1/blender`) | unit state + PID; nvidia-smi per PID; ready probe via MCP/addon bridge (port fixed in slice 2); transient `blender --background` runs counted, never evicted | MCP requests through the `mcp-for-blender`/addon bridge renew the TTL lease when the optional observer is configured at the bridge/port layer (port/placement still unverified) | `systemctl start blender-mcp.service`; ready = MCP/addon ping ok + GUI PID on GPU | graceful: MCP `bpy.ops.wm.save_mainfile` + quit; hard: `systemctl stop blender-mcp.service`; background jobs are separate PIDs and are not targeted | 344 MiB GPU0 (GUI measured); background-job VRAM counted separately | idle eviction is slice 3b; active lease → `gpu_busy_app_active` refusal now (3a); background jobs are not apps and are never evicted | rank configured; slice 2/3a provide monitor + optional observer; bridge port/placement still unverified; slice 3b adds adapter/eviction |
| **Unity 6.7** | kvm3 · **no editor unit yet**; only `unity-mcp-kvm3.service` (system, `User=gamedev`, mcp-for-unity 10.4.0) | `:18003` probe "editor connected?" (server alone answers without an editor); unit + MainPID + nvidia-smi per PID once the editor unit exists | MCP requests on `:18003` renew the TTL lease when the optional observer is configured and an editor is wired; today server-only | needs a **new editor unit + project path**; `systemctl start <unity-editor-unit>`; ready = mcp-for-unity sees the editor (not just the server) | graceful: save scene(s) + quit via MCP (or Unity `-quit`); hard: `systemctl stop <unity-editor-unit>` | 0 GPU measured (MCP server only); editor estimate configured when the unit exists | same rule once the adapter exists; today not evictable (no editor) | slice 4; rank configured; no editor-unit/project path exists yet |
| **Godot 4.8** | kiem · `godot-mcp-kiem.service` (system, `User=gamedev`, xvfb-run Godot editor) | unit state + MainPID (1550788 measured); nvidia-smi per PID; ready probe `127.0.0.1:9080` (401 without token = HTTP surface alive; probe does not renew) | MCP/HTTP requests on `:9080` renew the TTL lease when the optional observer is configured in front of it (not enabled in 3a) | `systemctl start godot-mcp-kiem.service`; ready = authorized MCP/HTTP probe ok + GUI PID on GPU | graceful: save + quit via MCP; hard: `systemctl stop godot-mcp-kiem.service` | ~1.1 GB **RSS** measured (VRAM measured in slice 2; `vram_mb` config estimate) | idle eviction is slice 3b; active lease → `gpu_busy_app_active` refusal now (3a) | slice 4 adapter; same class as the other editors; rank configured |
| **ComfyUI** | aikvm3 · `comfyui.service` (system, user `flip`) | existing `GET /comfy/status` (queue, idle clock, proxy, VRAM-gate fields) | existing queue/connection model (not the app TTL lease; idle 300 s and wake proxy stay authoritative) | existing `POST /comfy/ensure` / wake proxy (configured start command) | existing `POST /comfy/release` (configured stop command); passive polls never wake or evict (caretaker#104) | dynamic (model-dependent; already managed) | existing queue-empty idle budget (`CARETAKER_COMFY_IDLE_SECONDS`, default 300; 0 = never stop) | already managed; the app registry lists it as a GPU workload but arbitration must not fork a second controller over `/comfy/*` |
| **llama / strata / basalt** | aikvm3 (and other GPU hosts) · llama unit + strata/basalt adapters | existing `/status`, `/strata/status`, `/basalt/status` | existing `/ensure` handling; they join the same one-claim-per-ensure rule as apps | existing `/ensure`, `/strata/ensure`, `/basalt/ensure` | existing `/unload`, `/strata/release`, `/basalt/release` | model sizes via `VramScheduler` estimates | existing engine rules (Guardian decides llama traffic-idle unload; strata/basalt adapters own theirs) | not re-implemented in `apps.py`; they take the same claim as apps |
| **Frigate + ffmpeg** (fixed) | aikvm3 · docker (Frigate) + system ffmpeg | nvidia-smi compute-apps per PID (150 + 356 MiB GPU0, resident 4+ days) | — | not managed (cameras) | **never** — no graceful, no hard | 150 + 356 = 506 MiB GPU0 (fixed, part of live totals) | never evicted; never added on top of live `nvidia-smi` totals | fixed resident; `_free_gpu_memory()` already never touches Frigate; 506 MiB is the estimate-only floor without live per-PID VRAM |
| **Windows game PCs** (winpc101 / winpc245) | `studio-launch-service` (`127.0.0.1:8650`, allow-listed SSH+PowerShell scripts); SSH tunnels `127.0.0.1:18000` → winpc245 UE MCP, `:18002` → winpc101, `:9876` → winpc245 Blender | remote adapter (slice 5); tunnel endpoints as MCP addresses | observer at the tunnel/bridge layer (slice 5 design) | `studio-launch-service` allow-listed launch scripts (to design) | remote adapter graceful/hard (to design) | remote host VRAM (not in aikvm3 arithmetic) | out of scope for slices 1–4 | later remote adapter; same class, different transport |

## Arbitration contract

1. **One GPU claim per ensure.** Every wake path — `/ensure`, `/strata/ensure`,
   `/basalt/ensure`, `/comfy/ensure` and `/apps/<id>/ensure` — takes the same claim
   before allocating VRAM. TTS/STT wake paths are not wired on aikvm3 yet
   (caretaker#32) and are out of scope until they exist. `VramScheduler` remains the
   accounting seat; apps contribute claims, and fixed residents' memory is already in
   live totals (never evicted, never added on top). One lifecycle owner, no second
   controller.
2. **Active lease → typed refusal, never kill.** A per-app lease is armed by MCP
   requests on the app's endpoint and stays valid for `idle_seconds` TTL. While a lease
   is active, a competing ensure refuses by default with a typed refusal
   `gpu_busy_app_active` (flat top-level error body, naming the app and its lease
   state); a caller may opt into a bounded wait instead, capped at the remaining lease
   TTL and configured by `CARETAKER_APPS_ACTIVE_WAIT_SECONDS` (implemented in slice 3a,
   read at call time; blank/invalid -> `0`, the default = refuse immediately, no wait).
   If the wait expires while the lease is
   still active, the ensure returns the same typed refusal `gpu_busy_app_active`.
   **409 is the contract fit** because `caretaker/server.py` already
   returns 409 for `lifecycle_busy`, `strata_engine_running` and
   `basalt_engine_running` (the `_engine_holds_the_gpu` and `_lifecycle_busy`
   conflict helpers in `caretaker/server.py`, both returning `HTTP_409_CONFLICT`): a
   409 means the request was well formed and conflicts with the current device state,
   nothing was attempted; 503 stays reserved for an operation that ran and failed.
   The refusal code is implemented in slice 3a; its Guardian mapping is a separate
   cross-repo handoff (slice 3a changes no Guardian code): Guardian's `ensure()` today
   recognises only the `strata_start_conflict` code and treats any other 409 as
   `CaretakerUnavailable(status_code=409)`. An active-lease app is never evicted.
3. **Idle app → evict gracefully.** No lease and no MCP request for more than
   `idle_seconds` (with caretaker's own probe excluded) means an engine or ComfyUI
   ensure may evict the app: graceful unload first, verify per-PID VRAM is freed, then
   start the engine (slice 3b, not implemented). A failed graceful unload refuses the
   ensure (same conflict family as `strata_engine_stop_failed`; exact code is a slice
   3b item) and leaves the app running: **never SIGKILL unsaved work, never start the
   engine on top of the app.**
4. **Fixed residents are identified, never evicted.** Frigate + ffmpeg
   (506 MiB GPU0 measured) appear in live `nvidia-smi` totals and are never evicted.
   Admission always reads live `nvidia-smi` totals (transient unmanaged consumers
   such as a Playwright Chromium GPU process included); the 506 MiB figure is an
   estimate-only floor for budget arithmetic without live per-PID VRAM, never an
   amount added on top of live totals.
5. **Eviction priority is configuration.** The operator sets the per-app order
   (`CARETAKER_APP_<ID>_EVICTION_RANK` or the `apps:` registry), never hardcoded in the
   module.
6. **Probes are not activity.** Caretaker's own readiness/monitor probe bypasses or is
   excluded from the observer, so a health check never keeps an idle app alive.
7. **Guardian only surfaces.** Guardian makes no app lifecycle decision; it passes
   caretaker's typed refusal (`gpu_busy_app_active` and the failed-unload refusal) to
   the client like its other typed answers. The `gpu_busy_app_active` mapping is a
   later cross-repo step; slice 3a changes no Guardian code.

What an ensure must decide, per situation:

| ensure finds | decision | result / evidence |
| --- | --- | --- |
| app holds an active lease | refuse by default; caller may opt into a bounded wait ≤ remaining lease TTL; never evict (implemented in slice 3a) | 409 `gpu_busy_app_active`, body names the app, lease state and caller action; wait expiry returns the same refusal |
| app idle (lease expired, no MCP activity > `idle_seconds`) | graceful unload → verify per-PID VRAM freed → start (slice 3b) | `release()` evidence (A7) then VRAM baseline check (A3) before the engine starts |
| graceful unload failed | refuse; leave the app running (slice 3b) | typed refusal naming app + failed step; app PID and VRAM unchanged, never SIGKILL |
| fixed residents (Frigate + ffmpeg) | never evict; live `nvidia-smi` totals already include them | 506 MiB GPU0 is an estimate-only floor without live per-PID VRAM, never added on top of live totals; transient unmanaged consumers counted live, never evicted |
| nothing else holds the GPU | normal start | existing engine/Comfy path unchanged |

## Code shape

- **`caretaker/apps.py`**: an app registry plus one adapter per app with
  `probe()`, `ensure()`, `release()` and `touch()`. Slice 2 implements the
  registry and the read-only monitor probes behind `status()`; slice 3a adds the
  in-memory lease (`caretaker/apps_lease.py`), `touch_app()` and the optional
  observer (`caretaker/apps_observer.py`). Per-app `ensure()` and `release()`
  adapters/routes are slice 3b+ and do not exist yet.
  - `probe()` — read-only: unit/host state, PID, per-PID VRAM, MCP readiness. No lease
    effect.
  - `ensure()` — start the unit/command, wait for readiness (MCP initialize/authorized
    probe + app PID on GPU).
  - `release()` — graceful save + quit (per-app verified), verify VRAM freed; hard stop
    only from an explicit `/apps/<id>/release`, never as the automatic eviction path
    when graceful unload fails.
  - `touch()` — renew the lease from an observed MCP request (`observer`) or an
    explicit `POST /apps/<id>/touch` (`touch`); implemented in slice 3a.
- **Configuration** mirrors `CARETAKER_COMFY_*`: an `apps:` registry file (or per-app
  `CARETAKER_APP_<ID>_*` env) carrying unit, host, ready URL, `vram_mb`,
  `idle_seconds`, eviction rank and allowed commands. `CARETAKER_APPS_FILE` is the
  registry-path knob, implemented in slice 2 and read at call time; slice 3a adds the
  optional per-app `observer` object (validated with typed errors; see "Slice 3a"
  above). The example is `config/apps.example.json` (not auto-loaded). Values are
  configuration, never module literals, with usable defaults and validation like the
  Comfy knobs.
- **Endpoints** (behind the existing `CARETAKER_KEY` Bearer gate, flat typed bodies):
  - `GET /apps/status` — matrix snapshot (A1–A6/A8 per app, observer state; slice 2
    plus 3a)
  - `POST /apps/<id>/touch` — explicit lease renewal (implemented in slice 3a)
  - `POST /apps/<id>/ensure` — start an app (wake; slice 3b+, not implemented)
  - `POST /apps/<id>/release` — explicit graceful unload (slice 3b+, not implemented)
- **MCP-request observer**: a thin front/proxy on the app MCP ports (`:18001`,
  `:18003`, `:9080`; Blender's bridge) or at the tunnel/bridge layer that records
  request timestamps and renews a per-app TTL lease. Slice 3a implements the optional
  HTTP-only observer in `caretaker/apps_observer.py`, disabled unless an `observer`
  block is configured; **slice 3a does not move any harness MCP URL or enable a
  listener on the host**. Enabling observers on real ports and repointing harness
  clients is a later deployment step. Caretaker's own readiness probe is excluded
  from renewal. The observer is a timestamp recorder, not a protocol inspector.
- **Sudo**: an explicit per-unit allow-list for `systemctl start/stop` of the app
  units; `flip` currently has NOPASSWD ALL (measured), and the least-privilege
  allow-list is the target. Whether units running as other users (`unreal`, `gamedev`)
  need additional allow-list entries or polkit rules is an open verification item.
- **Guardian**: no new control surface and no change in slice 3a. Guardian can surface
  caretaker's typed refusal (`gpu_busy_app_active` and the slice-3b failed-unload
  refusal) like other typed answers once its own mapping lands; today its `ensure()`
  treats any 409 other than `strata_start_conflict` as
  `CaretakerUnavailable(status_code=409)`.

## Slices

1. **Matrix document (merged as PR #109).** This file plus the README pointer. No code.
2. **Monitor slice — read-only (implemented in the slice-2 PR).** `GET /apps/status`:
   registry config (`CARETAKER_APPS_FILE`, example `config/apps.example.json`), unit
   state + MainPID, nvidia-smi per PID + live GPU totals/residuals, GET ready probe
   (non-renewing); no lease and no eviction. Done when hermetic tests with fakes pin
   A1–A4/A8 and a live read-only snapshot on aikvm3 matches the table — pinned by
   `tests/test_app_lifecycle_monitor.py` (83 tests) and the 06:09:10Z snapshot above.
3. **Activity lease + arbitration — split into 3a and 3b.**
   - **3a — implemented in its own PR (this slice).** In-memory per-process activity
     lease + TTL (`idle_seconds`, default 600 s, `0` never active); optional per-app
     MCP-request observer (HTTP reverse proxy, disabled by default, typed config
     validation, non-fatal bind errors, WebSocket gap); explicit
     `POST /apps/<id>/touch`; active-lease refusal `gpu_busy_app_active` on all four
     ensure paths with default immediate refusal and the opt-in bounded wait capped by
     the remaining TTL and `CARETAKER_APPS_ACTIVE_WAIT_SECONDS` (default 0). Pinned by
     `tests/test_app_lease_observer.py` (probe-does-not-renew, active refusal, wait
     success/expiry/limits, invalid wait, observer forwarding/validation/lifecycle).
     No eviction, graceful unload, per-app ensure/release, sudo/systemctl mutation or
     harness MCP URL move.
   - **3b — not implemented.** Idle graceful eviction with per-app verified graceful
     unload (Unreal, Blender, Godot; Comfy/engines join the same claim), A7 unload
     evidence, the failed-unload refusal code, live app cycle verification, observer
     deployment on real ports and harness MCP URL moves (and Blender bridge
     verification). Done when tests pin eviction order and failed-unload-refuses; one
     live app cycle is verified; harness MCP URLs are updated if the observer moves
     the ports.
4. **Unity editor unit + adapter; Godot adapter (not implemented).** Add the Unity editor systemd unit
   and project path on kvm3, wire the adapter (server-up is not editor-ready), harden
   the Godot adapter. Done when caretaker starts/stops the editor unit and
   `mcp-for-unity` sees the editor.
5. **Windows game PCs (winpc101 / winpc245) (not implemented).** Remote adapter over
   `studio-launch-service` and the SSH tunnels. Not before slice 4.

Implementation started in the 06:00Z loop run; slice 1 landed in PR #109, slice 2
(the read-only monitor) in PR #110 (`10d40d5`), and slice 3a in its own PR with
`Refs #108` (the issue stays open for 3b–5). Slices 3b–5 remain open.

## Open risks / to verify

- **Unreal unsaved-changes detection.** How to detect unsaved changes from MCP so an
  eviction never discards work, and whether `quit_editor` works under xvfb. The MCP
  toolset has `ProgrammaticToolset` (sandboxed Python) and
  `editor_toolset.toolsets.asset.AssetTools`, so a graceful save + quit path looks
  possible but must be verified before eviction is enabled.
- **Unreal per-project on-demand launcher transition (2026-12-29 06:12Z).** The static
  persistent `unreal-editor-business-tycoon.service`/`:18001` pair is marked retired;
  the new `/usr/local/bin/unrealctl` launches per-project editors on demand against an
  MCP gateway (`:18004`, not listening at 06:12Z). Those editors are not systemd units
  and cannot be attributed per project by `process_match: ["UnrealEditor"]`. The
  Unreal monitor/ensure/unload adapter therefore needs a gateway/project-aware probe
  in slice 3b/4; slice 2/3a only report the live per-PID rows they see and are honest about
  the limit.
- **Blender background job separation.** Transient `blender --background` runs must
  stay "counted, not evicted" while the GUI is the managed app; the addon/bridge port
  has not been fixed-scanned yet. Slice 2 lists both the GUI and any matching
  background row per PID and sums them into the app's VRAM; it cannot tell them apart
  from `nvidia-smi`'s pid/process_name/VRAM rows, and the unit MainPID is the
  `xvfb-run` wrapper rather than the GPU row. Separation needs slice 3b/4 data (argv or
  the observer).
- **Unity editor unit + project path do not exist yet.** `:18003` today proves the MCP
  server, not an editor (the slice-2 GET recorded 406); the unit and project path are
  added in slice 4.
- **Observer placement vs the harness MCP URLs.** Slice 3a implements the optional
  observer module but does **not** enable it on aikvm3 or move harness MCP URLs.
  Harness MCP clients still point directly at `:18001`, `:18003`, `:9080`; enabling
  an observer on a port an agent already uses (or at the tunnel/bridge layer) is a
  later deployment step (3b). The `observer.listen_port` values are configuration,
  not a port claim. The Blender bridge has no fixed port yet and needs verification;
  the observer is HTTP-only (WebSocket/Upgrade gets a typed 426), so any
  WebSocket-based MCP transport is not covered.
- **Observer/liveness failure modes (documented limits).** If the observer or proxy
  dies while an agent works, the lease expires and the app can look idle; a caretaker
  restart clears all leases. Automatic eviction (slice 3b) must still never SIGKILL,
  and graceful unload must verify unsaved changes rather than assume safe. A lease
  renewed concurrently after the ensure guard's final check can race the ensure (no
  lock is held across the check and the lifecycle action); the guard re-checks after a
  bounded wait but is not a distributed lock. Registry observer edits need a
  caretaker restart to (re)start listeners.
- **Sudo allow-list for other-user units.** `flip` has NOPASSWD ALL measured; whether
  the `unreal`/`gamedev` app units need extra allow-list entries or polkit rules is to
  verify.
- **All VRAM figures are point-in-time snapshots.** Godot's ~1.1 GB is RSS (not VRAM);
  per-app `vram_mb` is configuration and slice 2 measures per-PID VRAM on the live
  hosts (the 06:09:10Z snapshot is evidence; re-read live `nvidia-smi`, never these
  constants, for admission).
- **ComfyUI stays authoritative.** The app registry must not duplicate the Comfy queue/
  idle/proxy rules; arbitration joins them through the single claim.

## What this document does NOT claim

- Slice 2 implements the read-only monitor; slice 3a adds the in-memory activity
  lease, the optional (disabled-by-default) HTTP-only observer, `GET /apps/status`
  lease/observer fields, `POST /apps/<id>/touch` and the active-lease
  `gpu_busy_app_active` refusal on the four ensure paths. Slice 3a does **not**
  implement idle eviction, graceful unload/save-and-quit, per-app
  `POST /apps/<id>/ensure|release` routes, SIGKILL, sudo or `systemctl start/stop`;
  no app unit is started or stopped. It does not persist leases and does not enable
  or deploy an observer on the host or move harness MCP URLs.
- The measurements are two snapshots from aikvm3 at 2026-12-29 01:00Z and 06:09:10Z
  (plus the kvm3 and kiem units as noted) and can drift; PIDs and VRAM figures are
  observations, not guarantees or configured budgets.
- The matrix cells are pinned by hermetic tests as slices land (slice 2 by
  `tests/test_app_lifecycle_monitor.py`; slice 3a lease/touch/observer/refusal by
  `tests/test_app_lease_observer.py`). Slice 3b details (idle eviction, verified
  graceful unload / A7, failed-unload error code, observer deployment and URL moves)
  are not fixed contract yet.
- Windows game PCs (winpc101 / winpc245) are out of scope for slices 1–4; they are
  described only to show the same class of workload.
- The sudo allow-list is a target, not current state: `flip` has NOPASSWD ALL at
  measurement time.
- Unity editor management is not possible today: no editor unit exists.
- Slice 3a adds no control surface or code to Guardian; its existing 409 handling is
  unchanged and mapping `gpu_busy_app_active` there is a later cross-repo step.
- This document adds no second controller to caretaker: the observer is a timestamp
  recorder, not a protocol inspector, and no app lifecycle action exists in 3a.
