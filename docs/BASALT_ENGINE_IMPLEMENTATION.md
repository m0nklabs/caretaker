# Basalt as a third engine kind

Basalt is the second non-llama engine behind the caretaker (`kind: basalt`). This
note records what was measured, what the surface guarantees, and what it deliberately
does not do. It is short on purpose: the code carries the reasoning, this carries the
contract.

## The process tree

`basalt serve --config <json>` starts a **launcher** that spawns the **supervisor**,
which spawns the **engine**:

```
basalt serve --config basalt_config.json          <- the process caretaker owns
└─ python -m serve.server --engine-bin … --config …
   └─ basalt --serve --model … --vram-reserve-mib … --gpu … --grammar on
```

Measured on aikvm3 (2026-12-10), cold start with `Qwen4-35B-A3B-NVFP4`:

| stage | evidence |
|---|---|
| supervisor up | `[server] ready    http://127.0.0.1:11470/v1` (RSS ~88 MB) |
| placement | `[server] placed   cuda1 13.2GiB 9.0s` |
| weights | `[server] loaded   30.3GiB 30.0s  cuda1=13.2GiB ram=6.4GiB` |
| serving | `[server] kv       0.1GiB cuda1 slots=1x262144` |

The **VRAM lives in the engine child** (~14.4 GiB), never in the supervisor. Every
signal therefore goes to the process group (`start_new_session=True` at spawn), because
signalling the supervisor alone would leave the memory holder behind.

## Readiness: the port lies

The port accepts connections long before the engine can answer, and `GET /v1/models`
returns an entry with `status.value: "loading"` while the weights load. A probe that
accepts the bare port hands the gateway a dead endpoint.

Readiness requires **both**:

1. `GET /v1/models` answers `200` and at least one listed entry has a **positively
   known** serving value (`ready`, `loaded`, `serving`, `idle`). The router lists
   every configured model and after a swap the loaded model is whichever entry it
   now serves, not necessarily the first; and
2. the `[server] kv` line was printed for this start.

It is an allowlist, not a denylist, and that distinction is load-bearing: with a
denylist an unknown status — `failed`, a new engine's private wording, a missing
field — reads as ready, and `ensure` returns success after a failed load. The anchor
is **latched** when the line is captured, because the diagnostic tail is bounded: a
healthy engine that writes 200 more lines would otherwise "lose" the evidence that it
ever became ready.

## The stop contract (E7 / E8)

Measured with `SIGTERM` to the supervisor:

| situation | behaviour |
|---|---|
| **cancel during placement (E7)** | supervisor logs `stopping (Ctrl+C again to force)`, the child **keeps loading**: RSS 14.7 → 31.3 GB, VRAM pinned at 14.4 GB, everything released at once at t≈22 s, port closes at t≈25 s |
| **steady state (E8)** | tree gone with its memory in ≤ 3 s |

So the surface sends one `SIGTERM`, waits up to `CARETAKER_BASALT_STOP_TIMEOUT`
(default **30 s**, sized for the E7 window), and escalates to `SIGKILL` only when that
budget expires. It does **not** send a second `SIGTERM` early: forcing during placement
is exactly what the budget exists to avoid.

**Corollary, and the reason the budget matters:** while a cancelled start is finishing,
the tree is at its allocation peak. No other engine may start in that window. A second
start is refused with `basalt_start_conflict` rather than allowed to compete with a
dying tree.

## Refusals (typed, never silent)

| code | when | what the caller should do |
|---|---|---|
| `basalt_foreign_engine` | the port answers but this caretaker has no handle on that tree | leave it alone; its model cannot be proven and it is not ours to kill |
| `basalt_start_conflict` | a warm Strata engine (needs both cards), or an owned tree that is not ready yet — except an owned, reachable router whose every listed model is positively `unloaded`, which the next ensure loads in place through `/v1/load` (caretaker#94 item 3) | release the other engine first, or wait; request a configured model to recover an empty router |
| `basalt_not_configured` | binary, config, model file or port setting is unusable | fix the configuration |
| `basalt_unknown_model` | the requested alias is not in the Basalt config's `models[].alias` entries | fix the alias, or add it to the config |
| `basalt_not_ready` | the start, or a model switch's confirmation, exceeded `CARETAKER_BASALT_READY_TIMEOUT` (default 240 s) | read the returned tail or model; a failed start is stopped, not left behind |
| `basalt_model_load_failed` | the running engine refused or failed `POST /v1/load` for the requested model | read the engine detail in the message; no success is reported |
| `lifecycle_busy` | another lifecycle operation currently holds a lock this request needs — basalt's module lock, the Strata lock during the eviction, or the llama lifecycle lock (409 with `Retry-After`) | retry after the in-flight operation; it was not cancelled, and its wait was bounded by `CARETAKER_LIFECYCLE_WAIT_SECONDS` (caretaker#65) |
| `basalt_stop_failed` | the group survived `SIGKILL`, or llama did not unload, or the port still answers after the stop | the memory is still held; do not start another engine |

## Cross-engine exclusivity

Only one engine holds the GPU at a time. Every direction that can be driven from
caretaker is now explicit:

| request | what happens to the other engine |
|---|---|
| `POST /basalt/ensure` | a cold start unloads `llama-server` first; a warm Strata engine is refused with `basalt_start_conflict` (Strata needs both cards); recovery on an owned router with no loaded model loads through `/v1/load` without unloading llama or evicting Strata (caretaker#94 item 3) |
| `POST /strata/ensure` | unloads `llama-server` and evicts a warm Basalt engine first (caretaker#54, #75) |
| `POST /ensure` (llama) | for an owned, launchable llama entry: decides both peer refusals read-only first, then stops an owned Strata engine and since caretaker#97 an owned **Basalt** engine before the load; refuses a foreign or unreadable engine without touching the other |

The llama → Basalt lane (caretaker#97) mirrors the llama → Strata lane. Measured
on this host on 2026-12-25 14:38Z: the owned Basalt engine held 13,840 MiB on the
5060 Ti while the llama surface had no probe for it, so the next llama load
(`muse-glimmer-1.5-30b-uncensored`) died inside `llama-server` with
`cudaMalloc failed: out of memory` and `/ensure` answered 503; `POST
/basalt/release` freed the GPU. Now:

- an **owned** Basalt engine (whether serving or merely holding its memory
  while loading) is released through `admit_release(wait_budget)` before the
  llama load, and the swap is logged at INFO ("Basalt engine released to free
  the GPU for llama model …");
- a **foreign** engine (serving, not started by this caretaker) is never touched
  and answers `409 basalt_engine_running` with `engine: "basalt"`,
  `ownership: "foreign"` and an `action` naming where to stop it;
- unreadable ownership or a failing status probe is the fail-safe direction:
  `409 basalt_engine_running`, `ownership: "unknown"`;
- an owned release that fails, or returns while the engine still answers, is
  `409 basalt_engine_stop_failed` (`ownership: "owned"`);
- both peer decisions (Strata probe + Basalt probe/refusal) are read-only and
  complete before any destructive step; only when no refusal stands does the
  owned Strata engine stop and the owned Basalt engine release. A foreign or
  unreadable Basalt refusal never costs the host its serving Strata engine;
- both admissions are reserved in the shared lock order — Strata's lifecycle
  lock first, then Basalt's module lock (the order `POST /strata/ensure`
  already takes them) — before either owned engine is stopped; a busy admission
  on either answers `409 lifecycle_busy` with both engines still serving, and
  the reserved release callables run under those held admissions (nothing
  re-acquires a non-reentrant lock); a release failure (for example the Strata
  release raising while the Basalt admission is reserved) still unwinds the
  other admission through the exit stack, so the untouched peer stays serving
  and its lock is free again (caretaker#97 review 5055766397, 5055866541);
- the pre-lock decision can be stale by the time the admission is granted (a
  concurrent `/ensure` may have stopped the engine), so each reserved release
  re-probes its own surface under the held admission first: an engine that is
  already gone/absent is skipped and the llama load proceeds; a foreign or
  unreadable state still refuses with the typed conflict; only a still-owned
  engine is released (caretaker#97 review 5055811959);
- one wall-clock deadline computed in `switch_model` **after** the read-only
  peer probes is shared by the Strata admission, the Basalt admission (remaining
  time re-read between them) and the llama lifecycle-lock wait, so a slow/busy
  peer path cannot spend the wait budget three times; probe time is not charged
  to the admission budget (the probe carries its own HTTP timeout), and a
  request with no peer engine keeps the full budget for the lifecycle lock.
  Stop time itself can consume the budget; an expired budget still takes a
  genuinely free, unwaited lock (only a held or queued lock refuses with
  `lifecycle_busy`), so a slow peer stop cannot turn a free lifecycle lock into
  a spurious 409 (caretaker#97 review 5055811969, 5055932141, 5056465503);
- a Basalt engine that appears *after* the swap is refused under the llama
  lifecycle lock, never stopped there: Basalt holds its module lock while
  unloading llama-server, so taking that lock under the llama lock would invert
  the order and deadlock.

A host with no Basalt configuration (no `basalt_config.json`, an unreadable
config, or a missing installation) is treated as absent: the llama load proceeds
normally. That classification is evidence-based: when the status snapshot reports
the engine up or owned, that wins over an unreadable config — a serving foreign
engine refuses as foreign, and an owned release that cannot resolve its config
or binary fails as `basalt_engine_stop_failed` rather than letting llama load
next to it (caretaker#97 review 5055670164). The same fail-safe covers a raising
status probe: `CODE_NOT_CONFIGURED` or `FileNotFoundError` from
`status_basalt()` counts as absent only when the surface carries no ownership or
process record (`_owns_engine` is not true and `_process` is `None`); either of
those with a live record is `unknown`, and any other exception from
`status_basalt()` is `unknown` and refuses regardless of ownership
(caretaker#97 review 5055705742, 5055766403). A not-up snapshot stays absent.

## Configuration

Every value is environment-driven with a documented default; the port is read from the
engine's own JSON config so there is one source of truth for it.

The default layout is one installation root, `<root>`, with the launcher in `bin/` and
everything else beside it — `<root>/bin/basalt`, `<root>/basalt_config.json`,
`<root>/.venv/`. Derived defaults hang off that root, never off `bin/` (caretaker#68).

| variable | default | meaning |
|---|---|---|
| `CARETAKER_BASALT_BIN` | `/home/flip/basalt/bin/basalt` | the launcher |
| `CARETAKER_BASALT_CWD` | `<root>` (the binary's grandparent directory) | working directory of the launcher |
| `CARETAKER_BASALT_CONFIG` | `<root>/basalt_config.json` (follows `CWD` when that is set) | its JSON config |
| `CARETAKER_BASALT_PYTHONPATH` | `<cwd>/.venv/lib/python3.14/site-packages` | required: the binary embeds CPython |
| `CARETAKER_BASALT_BASE_URL` | derived from `server.host`/`server.port` | override for a test listener |
| `CARETAKER_BASALT_IDLE_SECONDS` | `900` | release after this long without an ensure; `0` disables |
| `CARETAKER_BASALT_READY_TIMEOUT` | `240` | start and model-switch budget |
| `CARETAKER_BASALT_STOP_TIMEOUT` | `30` | budget for the tree to end on its own |
| `CARETAKER_BASALT_KILL_TIMEOUT` | `10` | budget after `SIGKILL` |
| `CARETAKER_BASALT_PROBE_TIMEOUT` | `5` | per readiness probe |

## Routes

| route | purpose |
|---|---|
| `GET /basalt/status` | readiness, ownership, pid, the model actually loaded, idle timer, last output lines |
| `POST /basalt/ensure` | start if not serving, switch a serving engine to `{"model": …}`, or load a model on an owned router whose every entry is `unloaded`; idempotent for the same model or no model |
| `POST /basalt/release` | stop the owned tree, verify the port is closed |

All three require the caretaker key. Lifecycle refusals are `503` with a flat
`{"error": <code>, "message": …}` body, matching `/strata/*`; the admission-busy
answer is `409 lifecycle_busy` with `Retry-After` and the same flat body (every
lifecycle lock a start takes is charged to the one admission budget, caretaker#65).

`POST /basalt/ensure` accepts an optional `{"model": "<alias>"}`. A `<alias>@basalt`
suffix is normalised before comparing with the engine's aliases or calling its
`POST /v1/load`. The alias is validated against the config's `models[].alias`
entries before the destructive preparation — Strata eviction, llama unload, orphan
cleanup or spawn — so a misspelled model answers `basalt_unknown_model` while the
host keeps its previously serving engine; a plain ensure without a model skips
that check, and a missing/unreadable config keeps its `basalt_not_configured`
refusal. When the engine serves a different model the switch is made through
that engine endpoint — the router unloads (or parks) the old model before loading the
requested one — and ensure waits for the requested alias to be the loaded one, bounded
by `CARETAKER_BASALT_READY_TIMEOUT`. The same model, or no model, makes no load call.
An owned tree that is alive and reachable while **every** `/v1/models` entry positively
reads `unloaded` — the state a failed warm `POST /v1/load` can leave behind — is not
refused as `basalt_start_conflict`: ensure loads a model on that same router through its
own `POST /v1/load` and waits for the requested alias to be the loaded one within the
same deadline. With a model requested that alias is loaded; with no model, only a config
declaring exactly one alias is loaded (zero or several aliases keep
`basalt_start_conflict`, because choosing among them would be a guess). Recovery reuses
the owned tree — no second spawn, no `llama-server` unload and no Strata eviction —
because the router already holds its VRAM. A failed or timed-out recovery load answers
the existing typed `basalt_model_load_failed` / `basalt_not_ready` and leaves the router
owned so the next ensure can retry. Every other owned-tree state — unreachable,
`loading`/`starting`/`placing`, or an unreadable listing — still refuses
`basalt_start_conflict` (E7: never start a second tree while ours may still be
allocating).
`GET /basalt/status` reports under `model` the alias the live `/v1/models` payload (or
`/health`) reports loaded, not the last requested name.

Before any destructive preparation the preflight reconciles the orphan state under
the basalt lifecycle lock: a launcher that exited with its process group already gone
is dropped, so an occupied port is classified as `basalt_foreign_engine` before the
llama unload is reserved or a warm Strata engine is stopped (caretaker#93 item 1).
Only a launcher whose group still survives keeps the orphan cleanup due; its port
refusal stays deferred until the cleanup has stopped the tree, and the preflight asks
the port again afterwards.

Every ensure path that switches a model or reports a ready snapshot revalidates the
original tree after an awaited probe (caretaker#94 item 1): the basalt lock does not
serialise `status_basalt()`, which reconciles an exited tree without taking it. A
live owned tree means `_owns_engine` with a launcher handle that has not exited; a
launcher that exited with its group gone is reconciled away first, while a surviving
group keeps the E7 `basalt_start_conflict`. When ownership was lost and a replacement
engine answered on the port, the ensure refuses `basalt_foreign_engine` instead of
sending it `POST /v1/load` or returning `ok: true` with `owned: false`. A probe that
produced no answer reconciles the exited handle and answers `basalt_not_ready` when
the owned tree is gone; the same not-ready result covers a ready confirmation listing
without a model id that dies during the confirmation, never a foreign-engine claim.
On the serving path, before a switch or a serving confirmation, the KV half of the
serving predicate (the latched anchor or a retained KV/weights line) must still hold;
its absence on our own live tree refuses `basalt_start_conflict`. Recovery of an owned
all-unloaded router does not demand that anchor — it is by definition not serving and
may never have latched one (an initial warm load that failed, with a cold-start stop
that also failed) — so it still recovers through `/v1/load`, while the serving path
keeps its anchor gate. The healthy paths add no probe: the revalidation is a
synchronous state check after each awaited readiness, model, load or confirmation
probe.

All ensures are serialised by the basalt lifecycle lock. Admission is fail-fast: a
concurrent ensure that cannot take a lifecycle lock within its budget answers
`409 lifecycle_busy`
immediately with `Retry-After` and the flat `{"error", "message"}` body instead of
queueing behind a long switch, leaving the in-flight operation untouched. That held
lock check runs before the Strata preflight probes, so a slow `/v1/models` cannot
delay the refusal. The single deadline computed when ensure starts bounds the Strata
preflight probes and its lifecycle-lock wait (a lock that stays held until the deadline
answers the same typed busy), the warm initial model probe, the cold-start readiness
wait and probes (including the in-lock readiness and port probes), and the cold-start
model selection and confirmation. Preparation that spends the whole budget is refused
with `basalt_not_ready` before a tree is spawned. Once a Strata stop has begun it runs
to completion under Strata's lock and is not cancelled by the deadline or a caller
cancellation; if that stop fails while the request is cancelled, the failure is logged
and the cancellation still wins, so the request never continues toward llama unload or
a basalt start. Both the warm and cold-start paths validate readiness from the final
model probe's own `/v1/models` payload: a ready listing that omits the model id resolves
it through `/health` under the same deadline (and still answers `ok` with `model: null`
when `/health` names no model), while an unloaded or unreachable final payload answers
`basalt_not_ready` (and a cold start drains the tree it spawned).

## Residual bounds, stated rather than hidden

- A `SIGKILL` of caretaker itself runs no hook, so the tree survives and keeps its
  VRAM. Reclaiming it needs an ownership witness that outlives the process; until then
  a foreign engine is refused, not adopted.
- "Gone" means the **process group** is gone, not the launcher: the launcher can exit
  while its engine child keeps the memory. The group id is kept separately from the
  handle for exactly that case, and a group that survives `SIGKILL` is a failed stop.
- A start that never becomes ready is stopped before the refusal is returned, so a
  failed start does not leak a tree — but that stop takes the same E7 budget when the
  engine was mid-placement. A **cancelled** ensure drains too, and re-raises, because
  no caller is left to release it.
- A crashed launcher whose group is gone is dropped on the next ensure instead of
  blocking it; a crashed launcher whose group survives is stopped first, never
  forgotten. The orphan state is reconciled under the lifecycle lock before the
  preflight classifies it, so a foreign engine on the port refuses before any Strata
  eviction or llama reservation (caretaker#93 item 1).
- Basalt serves the models its own config declares; `/basalt/ensure` selects one of
  them through the engine's own `POST /v1/load`, which swaps the router in place. The
  old model is unloaded (or parked) by the engine before the requested one is served,
  and caretaker only waits for the loaded alias to match within the wake budget. It
  never runs a second controller or engine process for the same tree.
