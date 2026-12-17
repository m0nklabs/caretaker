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

1. `GET /v1/models` answers `200` and its status is a **positively known** serving
   value (`ready`, `loaded`, `serving`, `idle`); and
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
| `basalt_start_conflict` | a warm Strata engine (needs both cards), or an owned tree that is not ready yet | release the other engine first, or wait |
| `basalt_not_configured` | binary, config, model file or port setting is unusable | fix the configuration |
| `basalt_not_ready` | the start exceeded `CARETAKER_BASALT_READY_TIMEOUT` (default 240 s) | read the returned tail; the tree is stopped, not left behind |
| `basalt_stop_failed` | the group survived `SIGKILL`, or llama did not unload, or the port still answers after the stop | the memory is still held; do not start another engine |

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
| `CARETAKER_BASALT_READY_TIMEOUT` | `240` | start budget |
| `CARETAKER_BASALT_STOP_TIMEOUT` | `30` | budget for the tree to end on its own |
| `CARETAKER_BASALT_KILL_TIMEOUT` | `10` | budget after `SIGKILL` |
| `CARETAKER_BASALT_PROBE_TIMEOUT` | `5` | per readiness probe |

## Routes

| route | purpose |
|---|---|
| `GET /basalt/status` | readiness, ownership, pid, idle timer, last output lines |
| `POST /basalt/ensure` | start if not serving; idempotent; optional `{"model": …}` recorded for status only |
| `POST /basalt/release` | stop the owned tree, verify the port is closed |

All three require the caretaker key. Lifecycle refusals are `503` with a flat
`{"error": <code>, "message": …}` body, matching `/strata/*`.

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
  forgotten.
- Basalt serves what its own config declares; the `model` field on `/basalt/ensure` is
  recorded for the status surface and cannot select a different model. A second
  controller for one process is exactly what this design avoids.
