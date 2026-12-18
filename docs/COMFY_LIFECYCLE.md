# ComfyUI lifecycle — commands, and what happens when they are unset

ComfyUI is a GPU service caretaker *can* manage; it does not ship a lifecycle
command of its own. Everything caretaker does to Comfy runs one of two
operator-configured shell commands, and both are optional by design: a host
without them still boots, still serves `/comfy/status`, and simply never starts
or stops Comfy. This document states that behaviour explicitly so an operator
reads a description instead of inferring it from the journal (caretaker#28).

Implementation: `caretaker/comfy.py` (module docstring carries the full design).
Pins: `tests/test_comfy_lifecycle.py`.

## Configuration

| Variable | Effect when set | Effect when unset/blank |
| --- | --- | --- |
| `CARETAKER_COMFY_STOP_COMMAND` | Runs when Comfy stays idle past `CARETAKER_COMFY_IDLE_SECONDS`, and on `POST /comfy/release`. | Idle release is **disabled**; no stop is ever attempted. Reported once when the lifecycle is armed. |
| `CARETAKER_COMFY_START_COMMAND` | Runs on a connection through the wake proxy and on `POST /comfy/ensure`. | Waking is impossible; each wake attempt fails and logs one line, then the client gets a 503. |
| `CARETAKER_COMFY_IDLE_SECONDS` | Queue-empty budget before the release (default `300`; `0` = never stop). | Defaults to `300`. |
| `CARETAKER_COMFY_PROXY_PORT` | Public proxied port for on-demand wake (default `0` = proxy off). | Proxy is off; `/comfy/ensure` and `/comfy/release` still work. |
| `CARETAKER_COMFY_STOP_RETRY_MAX_SECONDS` | Ceiling for the stop-retry backoff (default `600`; clamped to at least one 30 s tick). | Defaults to `600`. |

## When the commands are absent

- **No stop command** (`CARETAKER_COMFY_STOP_COMMAND` unset or blank) is a static
  fact, not a runtime failure. It is decided once, when the lifecycle is armed at
  startup, and reported once there, right after the ordinary arm line:

  ```
  Comfy lifecycle armed (idle 300s, proxy 0)
  Comfy lifecycle armed without a stop command: idle release disabled (set CARETAKER_COMFY_STOP_COMMAND to enable it)
  ```

  After that line the idle watcher never calls the stop path and never logs about
  it again: no per-tick warning, no retry, nothing. The release path is disabled,
  not broken.
- **`POST /comfy/release` still answers honestly.** It runs the configured
  command; with none configured it returns `503 comfy_stop_failed` and logs one
  `Comfy stop: no command configured` line *for that request*. A request-triggered
  line describes what the caller asked for; it is not the idle watcher's steady
  state, and it stops when the caller stops calling.
- **No start command** makes the wake proxy and `/comfy/ensure` fail the same way
  per attempt (`Comfy start: no command configured`, then `503
  comfy_start_failed`). Wake attempts are triggered by a client connection, so
  the line rate follows traffic, not a timer.
- **Neither command set** means caretaker reports on Comfy but performs no
  lifecycle action: the queue snapshot and idle clock in `/comfy/status` stay
  accurate, the wake proxy (if enabled) cannot start anything, and nothing in
  this process will ever stop Comfy.

The idle watcher keeps polling `/queue` even with no stop command configured, so
`/comfy/status` keeps reporting an accurate queue and idle clock; it just never
takes the release step.

## When a configured stop command fails

A stop command that *is* configured and exits non-zero is a genuine transient
failure (engine mid-shutdown, service busy), so it is retried — but with
exponential backoff rather than on every 30 s watcher tick:

- attempt 1 fails → next attempt after 30 s, then 60 s, 120 s, 240 s, 480 s, and
  finally a 600 s ceiling (at most ~6 attempts/hour, from ~120); the ceiling is
  `CARETAKER_COMFY_STOP_RETRY_MAX_SECONDS` and is clamped to at least one tick;
- every attempt still logs the shell failure (`_shell()`) plus one line naming the
  streak and the wait — `⚠️ Comfy stop failed 3 time(s) in a row — next attempt
  in 120 s` — so "still broken" stays visible without a wall of identical lines;
- one successful stop ends the streak and resets the schedule to 30 s.

Backoff was chosen over a give-up state because a failing stop usually clears by
itself; a give-up state would leave Comfy holding VRAM until a restart or a manual
release, which is the wrong failure mode for a VRAM manager. The cost of the
choice is bounded: one attempt per 10 minutes, forever, until the command works
or an operator changes it.

## Status surface

`GET /comfy/status` (the `astatus()` payload) keeps reporting the whole truth and
does not imply the release path works:

- `enabled` — the lifecycle module is armed on this host (`IDLE_SECONDS`/proxy);
- `idle_seconds` — the configured queue-empty budget;
- `idle_since_epoch` — when the idle clock last started (the queue snapshot is the
  authority);
- `queue_running` / `queue_pending` — the live queue snapshot;
- `start_configured` / `stop_configured` — booleans only (never the command lines);
  `stop_configured: false` is the machine-readable form of "idle release
  disabled";
- proxy and VRAM-gate fields as before.

## Evidence

Red→green for caretaker#28 is in `tests/test_comfy_lifecycle.py`:

- `test_arm_reports_a_missing_stop_command_once` — eight idle ticks with an empty
  command: no stop attempted, exactly one warning (the arm-time report);
- `test_configured_stop_arms_without_a_warning` — a configured lifecycle arms
  silently;
- `test_failed_stop_backs_off_instead_of_retrying_every_tick` — per-attempt
  logging, 30 s → 60 s backoff, `backoff` ticks in between, reset on success;
- `test_stop_retry_delay_caps_at_the_ceiling` — the schedule is bounded at 600 s;
- `test_status_reports_a_missing_stop_command` — `stop_configured: false` and the
  idle budget are still reported.
