# Lifecycle matrix for `kind: basalt` in caretaker

**Status:** proposal, written before the first line of code, at the request of the caretaker owner
(2026-12-09). Every cell is meant to be turned into a hermetic test.
**Author:** Tunewright (session-6c365ef9), from observations of the hand-run Basalt on aikvm3.
**Engine under test:** Basalt v0.7.2, `~/basalt/bin/basalt`, config `~/basalt/basalt_config.json`,
Qwen4-35B-A3B NVFP4 pack, `gpu: "1"` (RTX 5060 Ti), port 11470.

## What makes Basalt harder than llama or Strata

Three properties, all observed tonight rather than assumed:

1. **It is a two-process tree.** `basalt serve --config <json>` (supervisor) spawns
   `basalt --serve --model …` (engine). Killing the supervisor does **not** kill the engine:
   observed at 19:0x, supervisor 3335086 gone while engine 3336657 still held 24,177 MiB across
   both cards. An orphaned engine is the default outcome of a naive stop.
2. **The port opens ~6 s before the model is ready, and stays open when the model fails.**
   Observed twice: `[server] ready` on 11470, `/v1/models` returns 200, and the engine had already
   died with `error: dense_i8: no room for 1355 MiB of int8 projections`. A request against that
   state returns HTTP 000. Readiness is the log, never the port.
3. **It holds a lot in RAM, not only VRAM.** `ple-io: ram` puts the 10.7 GiB n-gram table in RAM
   plus ~6.5 GiB of experts; VRAM is 13.1–14.8 GiB on one card. A leak here is invisible to
   `nvidia-smi` alone.

## Columns (state that must end correctly)

| # | column | how it is observed |
|---|---|---|
| C1 | supervisor PID | the process `basalt serve --config` |
| C2 | engine PID | the child `basalt --serve --model` (`pgrep -P C1`) |
| C3 | port 11470 bound | `ss -tlnH` |
| C4 | readiness marker | a `weights  loaded` line **whose timestamp is after this start's start moment** |
| C5 | idle clock | armed at readiness, cleared on any use or stop |
| C6 | slot occupancy | engine stats line (`slots 1 × up to N ctx, others queue`) |
| C7 | connection count | open sockets to 11470 |
| C8 | catalog status | `up`, `model`, `needs_reload` in `/status` |
| C9 | VRAM on GPU1 | `nvidia-smi --query-compute-apps` by PID (not by total) |
| C10 | RAM held | RSS of C2 (the table and the expert copy live there) |

## The matrix

Legend: `=1` exactly once · `→0` must be zero · `armed` must be set · `—` not applicable ·
**`undefined`** not established, with the reason stated.

| event | C1 sup | C2 eng | C3 port | C4 marker | C5 idle | C6 slots | C7 conns | C8 catalog | C9 VRAM | C10 RAM |
|---|---|---|---|---|---|---|---|---|---|---|
| **E1 successful start** | =1 | =1 | bound | seen, after start | armed | →0 | →0 | up, model set | 13.1–14.8 GiB | ~17 GiB |
| **E2 readiness timeout** (port bound, no marker in budget) | →0 | →0 | →0 released | not seen | never armed | →0 | →0 | up=false, typed `readiness_timeout` | →baseline | →baseline |
| **E3 load failure** (`error:` in engine log after `ready`) | →0 | →0 | →0 released | not seen | never armed | →0 | →0 | up=false, typed `load_failed` + the engine's own error line | →baseline | →baseline |
| **E4 crash after ready** (engine SIGKILL) | →0 (must not linger as a 200-serving shell) | →0 | →0 released | **stale marker must not count** | cleared | →0 | →0 | up=false, typed `engine_gone` | →baseline (kernel) | →baseline |
| **E5 idle stop** | →0 | →0 | →0 released | n/a | cleared | →0 | →0 | up=false | →baseline | →baseline |
| **E6 explicit release** | →0 | →0 | →0 released | n/a | cleared | →0 | →0 | up=false | →baseline | →baseline |
| **E7 cancel during start** | →0 | →0 | →0 released | not seen | never armed | →0 | →0 | up=false, typed `cancelled` | →baseline **`undefined`**: not measured whether a SIGTERM during the 20–30 s placement leaves VRAM held until the kernel reaps it | →baseline `undefined`, same reason |
| **E8 cancel during stop** | →0 | →0 | →0 released | n/a | cleared | →0 | →0 | up=false | →baseline **`undefined`**: a stop interrupted halfway may leave the supervisor alive with no child — needs a measurement | →baseline `undefined`, same |
| **E9 foreign process refused** | **not created** | **not created** | **not bound by us** (the foreign one may hold it: a port collision is a second, distinct failure) | not evaluated | not armed | n/a | n/a | typed `foreign_engine` naming PID + memory | **untouched — never killed** | untouched |
| **E10 two clients at once** | =1 | =1 | bound | seen | **re-armed on each use** | 1 active + 1 queued (`others queue`) | 2 | up | unchanged | unchanged |
| **E11 restart while running** | old →0, new =1 | old →0, new =1 | released then rebound (no double bind) | **only the new marker counts** — this is the cell the PID/time anchor exists for | cleared then armed | →0 | →0 | up, model set, new PID recorded | old freed **before** new allocates, else the observed `no room for 1355 MiB` | same |

## The three leak shapes this table exists to catch

1. **Orphaned engine** (E2/E3/E5/E6/E8): the supervisor is killed, the child keeps 14.5 GiB and the
   port. Observed once tonight with Strata's supervisor/engine pair.
2. **200 with a dead engine** (E3/E4): the port answers while nothing can serve. Observed twice with
   Basalt's failed loads. Any readiness check that trusts the port passes this and ships it.
3. **Stale marker** (E4/E11): the log is append-only, so `weights  loaded` is present from the
   previous run. A restart then looks ready in the first millisecond. Only a timestamped marker
   after the current start, plus the PID, closes this.

## Two properties of the current engine that the tests must not assume away

- **`slots 1`**: a second request queues rather than fails. E10 must assert queueing, not a 503.
- **GPU0 stays at ~1 MiB** with `gpu: "1"`. A test that only looks at total VRAM will not notice
  Basalt leaking onto the 3060; C9 must be read per PID.

## Open questions the matrix cannot answer

- Whether `basalt serve` releases the child on SIGTERM when the child is mid-placement (E7/E8) —
  needs one measurement, cheap.
- Whether a foreign process holding 11470 produces a port collision before or after the catalog
  refusal (E9) — the order decides which error the operator sees.
- Whether caretaker should own the `ple-io: ram` decision at all, or leave it in the config file it
  is given. The 10.7 GiB it pins is the largest single RAM item on the host.