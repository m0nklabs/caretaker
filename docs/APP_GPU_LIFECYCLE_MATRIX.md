# GPU app lifecycle matrix — Unreal, Blender, Unity and Godot as caretaker workloads

**Status:** proposal, not implemented. Operator direction 2026-12-29: Unreal Editor,
Blender and (soon) Unity are managed by caretaker as GPU workloads, coordinated with
every other GPU request (llama/strata/basalt ensure, ComfyUI, TTS/STT); implementation
starts in the 06:00Z loop run, not in this PR. Every cell is meant to be turned into a
hermetic test as its slice lands.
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

## Observables (columns of state that must end correctly)

Per-app state that `GET /apps/status` must report and that the lifecycle tests pin:

| # | observable | how it is observed |
| --- | --- | --- |
| A1 | unit / host state | `systemctl is-active` + `MainPID` of the configured unit on the configured host |
| A2 | process identity | the app PID (and for Blender, the GUI PID separately from `--background` PIDs) |
| A3 | per-PID VRAM | `nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory` by PID, never by GPU total |
| A4 | readiness | MCP probe on the app's port (or bridge) — must **not** renew the activity lease |
| A5 | activity lease | last MCP request timestamp per app; lease valid for `idle_seconds` |
| A6 | lease source | MCP-request observer only; caretaker's own probe is excluded |
| A7 | graceful unload evidence | saved-all / quit acknowledged by the app, or a typed refusal when unsaved changes are detected |
| A8 | fixed residents and live totals | Frigate + ffmpeg (506 MiB GPU0 measured) identified and never evicted; admission reads live `nvidia-smi` totals (transient unmanaged consumers included); the 506 MiB figure is an estimate-only floor without live per-PID VRAM, never added on top of live totals |

Legend (planned notation for the slice 2 test tables; not yet used in the tables below):
`=1` exactly one unit/PID · `→0` must be zero · `armed` lease timestamp set ·
`—` not applicable · **`undefined`** not established, with the reason stated.

## The matrix

| App | Host / unit (user) | Monitor | Activity lease | Load (command → readiness) | Unload graceful → hard | VRAM estimate | Idle / eviction rule | Priority / notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Unreal 5.9 Editor** | aikvm3 · `unreal-editor-business-tycoon.service` (system, `User=unreal`); project BusinessTycoon under `/opt/unreal-engine/UE_5.9/...` | unit state + MainPID; nvidia-smi per PID; ready probe `GET /mcp` on `127.0.0.1:18001` (405 = streamable-HTTP endpoint alive); probe never renews the lease | MCP requests on `:18001` renew the per-app TTL lease | `systemctl start unreal-editor-business-tycoon.service`; ready = MCP initialize ok **and** UnrealEditor PID present on GPU with VRAM | graceful: MCP `ProgrammaticToolset` (sandboxed Python) saves assets via `editor_toolset.toolsets.asset.AssetTools` then quit editor; hard fallback: `systemctl stop` — only after verified save/no unsaved changes. Unsaved-changes detection must be verified before eviction is enabled | 1436 MiB GPU0 (measured; `vram_mb` config estimate, not a budget) | no lease and no MCP request > `idle_seconds` → evictable by an engine ensure after graceful unload; active lease → refuse | rank configured by operator; slice 3 enables eviction; `quit_editor` under xvfb is an open risk |
| **Blender 5.3.1 GUI** | aikvm3 · `blender-mcp.service` (system, `User=gamedev`, xvfb-run `/opt/blender/5.3.1/blender`) | unit state + PID; nvidia-smi per PID; ready probe via MCP/addon bridge (port fixed in slice 2); transient `blender --background` runs counted, never evicted | MCP requests through the `mcp-for-blender`/addon bridge renew the TTL lease (observer at bridge/port layer) | `systemctl start blender-mcp.service`; ready = MCP/addon ping ok + GUI PID on GPU | graceful: MCP `bpy.ops.wm.save_mainfile` + quit; hard: `systemctl stop blender-mcp.service`; background jobs are separate PIDs and are not targeted | 344 MiB GPU0 (GUI measured); background-job VRAM counted separately | same rule: no lease and no MCP request > `idle_seconds` → evictable; background jobs are not apps and are never evicted | rank configured; slice 2/3 fix the bridge port and observer; no fixed port scan done yet |
| **Unity 6.7** | kvm3 · **no editor unit yet**; only `unity-mcp-kvm3.service` (system, `User=gamedev`, mcp-for-unity 10.4.0) | `:18003` probe "editor connected?" (server alone answers without an editor); unit + MainPID + nvidia-smi per PID once the editor unit exists | MCP requests on `:18003` renew the TTL lease once an editor is wired; today server-only | needs a **new editor unit + project path**; `systemctl start <unity-editor-unit>`; ready = mcp-for-unity sees the editor (not just the server) | graceful: save scene(s) + quit via MCP (or Unity `-quit`); hard: `systemctl stop <unity-editor-unit>` | 0 GPU measured (MCP server only); editor estimate configured when the unit exists | same rule once the adapter exists; today not evictable (no editor) | slice 4; rank configured; no editor-unit/project path exists yet |
| **Godot 4.8** | kiem · `godot-mcp-kiem.service` (system, `User=gamedev`, xvfb-run Godot editor) | unit state + MainPID (1550788 measured); nvidia-smi per PID; ready probe `127.0.0.1:9080` (401 without token = HTTP surface alive; probe does not renew) | MCP/HTTP requests on `:9080` renew the TTL lease | `systemctl start godot-mcp-kiem.service`; ready = authorized MCP/HTTP probe ok + GUI PID on GPU | graceful: save + quit via MCP; hard: `systemctl stop godot-mcp-kiem.service` | ~1.1 GB **RSS** measured (VRAM measured in slice 2; `vram_mb` config estimate) | same rule: no lease and no MCP request > `idle_seconds` → evictable by an engine ensure | slice 4 adapter; same class as the other editors; rank configured |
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
   TTL and configured by `CARETAKER_APPS_ACTIVE_WAIT_SECONDS` (name fixed in slice 3;
   default `0` = refuse immediately, no wait). If the wait expires while the lease is
   still active, the ensure returns the same typed refusal `gpu_busy_app_active`.
   **409 is the contract fit** because `caretaker/server.py` already
   returns 409 for `lifecycle_busy`, `strata_engine_running` and
   `basalt_engine_running` (the `_engine_holds_the_gpu` and `_lifecycle_busy`
   conflict helpers in `caretaker/server.py`, both returning `HTTP_409_CONFLICT`): a
   409 means the request was well formed and conflicts with the current device state,
   nothing was attempted; 503 stays reserved for an operation that ran and failed.
   The new refusal code and its Guardian mapping are slice-3
   items: Guardian's `ensure()` today recognises only the `strata_start_conflict`
   code and treats any other 409 as `CaretakerUnavailable(status_code=409)`. An
   active-lease app is never evicted.
3. **Idle app → evict gracefully.** No lease and no MCP request for more than
   `idle_seconds` (with caretaker's own probe excluded) means an engine or ComfyUI
   ensure may evict the app: graceful unload first, verify per-PID VRAM is freed, then
   start the engine. A failed graceful unload refuses the ensure (same conflict family
   as `strata_engine_stop_failed`; exact code fixed in slice 3) and leaves the app
   running: **never SIGKILL unsaved work, never start the engine on top of the app.**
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
   the client like its other typed answers (the client mapping is added in slice 3).

What an ensure must decide, per situation:

| ensure finds | decision | result / evidence |
| --- | --- | --- |
| app holds an active lease | refuse by default; caller may opt into a bounded wait ≤ remaining lease TTL; never evict | 409 `gpu_busy_app_active`, body names the app, lease state and caller action; wait expiry returns the same refusal |
| app idle (lease expired, no MCP activity > `idle_seconds`) | graceful unload → verify per-PID VRAM freed → start | `release()` evidence (A7) then VRAM baseline check (A3) before the engine starts |
| graceful unload failed | refuse; leave the app running | typed refusal naming app + failed step; app PID and VRAM unchanged, never SIGKILL |
| fixed residents (Frigate + ffmpeg) | never evict; live `nvidia-smi` totals already include them | 506 MiB GPU0 is an estimate-only floor without live per-PID VRAM, never added on top of live totals; transient unmanaged consumers counted live, never evicted |
| nothing else holds the GPU | normal start | existing engine/Comfy path unchanged |

## Code shape

- **`caretaker/apps.py`**: an app registry plus one adapter per app with
  `probe()`, `ensure()`, `release()` and `touch()`.
  - `probe()` — read-only: unit/host state, PID, per-PID VRAM, MCP readiness. No lease
    effect.
  - `ensure()` — start the unit/command, wait for readiness (MCP initialize/authorized
    probe + app PID on GPU).
  - `release()` — graceful save + quit (per-app verified), verify VRAM freed; hard stop
    only from an explicit `/apps/<id>/release`, never as the automatic eviction path
    when graceful unload fails.
  - `touch()` — renew the lease from an observed MCP request (or explicit override).
- **Configuration** mirrors `CARETAKER_COMFY_*`: an `apps:` registry file (or per-app
  `CARETAKER_APP_<ID>_*` env) carrying unit, host, ready URL, `vram_mb`,
  `idle_seconds`, eviction rank and allowed commands. `CARETAKER_APPS_FILE` is the
  proposed registry-path knob (name fixed in slice 2); values are configuration, never
  module literals, with usable defaults and validation like the Comfy knobs.
- **Endpoints** (behind the existing `CARETAKER_KEY` Bearer gate, flat typed bodies):
  - `GET /apps/status` — matrix snapshot (A1–A8 per app)
  - `POST /apps/<id>/ensure` — start an app (wake)
  - `POST /apps/<id>/release` — explicit graceful unload
  - `POST /apps/<id>/touch` — optional explicit lease renewal
- **MCP-request observer**: a thin front/proxy on the app MCP ports (`:18001`,
  `:18003`, `:9080`; Blender's bridge) or at the tunnel/bridge layer that records
  request timestamps and renews a per-app TTL lease. The agent-side URLs stay the
  harness's; if the observer becomes the listener, the URL change is part of slice 3.
  Caretaker's own readiness probe bypasses or is excluded from the observer. The
  observer is a timestamp recorder, not a protocol inspector.
- **Sudo**: an explicit per-unit allow-list for `systemctl start/stop` of the app
  units; `flip` currently has NOPASSWD ALL (measured), and the least-privilege
  allow-list is the target. Whether units running as other users (`unreal`, `gamedev`)
  need additional allow-list entries or polkit rules is an open verification item.
- **Guardian**: no new control surface. Once slice 3 adds the mapping, it surfaces
  caretaker's typed refusal (`gpu_busy_app_active` and the failed-unload refusal) to
  the client like other typed answers; today its `ensure()` treats any 409 other than
  `strata_start_conflict` as `CaretakerUnavailable(status_code=409)`.

## Slices

1. **Matrix document (this PR).** This file plus the README pointer. No code.
2. **Monitor slice — read-only.** `GET /apps/status`: registry config, unit state +
   MainPID, nvidia-smi per PID, MCP ready probe (non-renewing); no lease and no
   eviction. Done when hermetic tests with fakes pin A1–A4/A8 and a live read-only
   snapshot on aikvm3 matches the table.
3. **Activity lease + arbitration.** MCP-request observer + TTL; active-lease refusal
   `gpu_busy_app_active`; idle eviction with per-app verified graceful unload (Unreal,
   Blender, Godot; Comfy/engines join the same claim). Done when tests pin
   probe-does-not-renew, active refusal, the opt-in bounded wait (default refuse, wait
   capped at the remaining TTL), eviction order, and
   failed-unload-refuses; one live app cycle is verified; harness MCP URLs are updated
   if the observer moves the ports.
4. **Unity editor unit + adapter; Godot adapter.** Add the Unity editor systemd unit
   and project path on kvm3, wire the adapter (server-up is not editor-ready), harden
   the Godot adapter. Done when caretaker starts/stops the editor unit and
   `mcp-for-unity` sees the editor.
5. **Windows game PCs (winpc101 / winpc245).** Remote adapter over
   `studio-launch-service` and the SSH tunnels. Not before slice 4.

Implementation begins in the 06:00Z loop run; this PR only lands slice 1.

## Open risks / to verify

- **Unreal unsaved-changes detection.** How to detect unsaved changes from MCP so an
  eviction never discards work, and whether `quit_editor` works under xvfb. The MCP
  toolset has `ProgrammaticToolset` (sandboxed Python) and
  `editor_toolset.toolsets.asset.AssetTools`, so a graceful save + quit path looks
  possible but must be verified before eviction is enabled.
- **Blender background job separation.** Transient `blender --background` runs must
  stay "counted, not evicted" while the GUI is the managed app; the addon/bridge port
  has not been fixed-scanned yet.
- **Unity editor unit + project path do not exist yet.** `:18003` today proves the MCP
  server, not an editor; the unit and project path are added in slice 4.
- **Observer placement vs the harness MCP URLs.** Harness MCP clients point directly
  at `:18001`, `:18003`, `:9080`; the observer either takes those ports (moving the
  URLs) or watches at the tunnel/bridge layer — the URL change is part of slice 3.
  Also: if the observer or proxy dies while an agent works, the lease expires and the
  app can look idle; automatic eviction must still never SIGKILL, and the graceful
  unload must verify unsaved changes rather than assume safe.
- **Sudo allow-list for other-user units.** `flip` has NOPASSWD ALL measured; whether
  the `unreal`/`gamedev` app units need extra allow-list entries or polkit rules is to
  verify.
- **All VRAM figures are point-in-time snapshots.** Godot's ~1.1 GB is RSS (not VRAM);
  per-app `vram_mb` is configuration and slice 2 measures per-PID VRAM on the live
  hosts.
- **ComfyUI stays authoritative.** The app registry must not duplicate the Comfy queue/
  idle/proxy rules; arbitration joins them through the single claim.

## What this document does NOT claim

- Nothing here is implemented: no `caretaker/apps.py`, no `/apps/*` routes, no
  observer, no lease and no eviction exist yet.
- The measurements are one snapshot from aikvm3 at 2026-12-29 01:00Z (plus the kvm3 and
  kiem units as noted) and can drift; PIDs and VRAM figures are observations, not
  guarantees or configured budgets.
- The matrix cells are proposals to be pinned by hermetic tests as slices 2–5 land;
  details marked "slice 2" or "slice 3" (registry knob name, observer transport,
  failed-unload error code) are not fixed contract yet.
- Windows game PCs (winpc101 / winpc245) are out of scope for slices 1–4; they are
  described only to show the same class of workload.
- The sudo allow-list is a target, not current state: `flip` has NOPASSWD ALL at
  measurement time.
- Unity editor management is not possible today: no editor unit exists.
- This document adds no control surface to Guardian and no second controller to
  caretaker.
