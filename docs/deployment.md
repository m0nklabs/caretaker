# Caretaker deployment

## Decision (caretaker#19)

The Linux production unit `caretaker` runs directly from the production checkout
`/home/flip/caretaker`; there is no separate deploy tree. That checkout is kept as a
**detached HEAD** at the reviewed `origin/main` commit recorded by the deploy marker.

The reviewed deploy runner
(`/home/flip/guardian-llmprovider-gateway/.scratch/caretaker-deploy/run-caretaker-deploy.sh`,
operator scratch outside this repo) fetches `origin main`, aborts on a dirty tree,
checks out the target detached, runs the full pytest gate in the deployed tree,
restarts `caretaker`, polls the authenticated `/status` for 200 plus `"is_unloaded"`,
and writes the marker `.scratch/caretaker-deploy/deployed-commit`. If the health
check fails it rolls back to the previous commit and restarts.

Detached is deliberate: the deploy runner checks out the reviewed commit exactly;
tracking a branch in the production checkout would let a pull/restart deploy
unreviewed work. The detached commit plus the marker records what was deployed.

Old checkouts `/home/flip/caretaker-llamacpp*` and the old
`caretaker-llamacpp.service` unit are retired.
`deploy/systemd/caretaker-llamacpp.service` remains a historical template, not the
live unit.

`models.local.settings.yaml` at the checkout root is operator-owned host runtime input
(observed 2026-12-31: 14423 bytes, owner `flip`, mode 0600). It is gitignored and must
be preserved; stale `.bak-*` files in the root are ignored history, not deployment
input. The deploy runner refuses a dirty tree, so ignored local files do not block
deployment.

## Reproducible running-head check

`scripts/check_deployment_head.py` is stdlib-only and answers: *which commit is the
running daemon, and is it `main`?* From the checkout with its project environment:

```sh
MARKER=/home/flip/guardian-llmprovider-gateway/.scratch/caretaker-deploy/deployed-commit
./.venv/bin/python scripts/check_deployment_head.py --marker "$MARKER"
```

`--marker` may also be supplied through `CARETAKER_DEPLOY_MARKER`; it is optional.
The script does not hardcode the marker path; the unit name keeps its documented
`caretaker` default with `--unit`/`CARETAKER_UNIT` overrides. Without a marker the
marker fact is reported as not configured and does not block `PASS`. Use
`--marker` for the stronger live claim (see Limits).

Recorded live output (2026-12-31T06:57:45Z, exit 0):

```text
PASS — deployment head: unit caretaker active; pid 2133205; unit_cwd /home/flip/caretaker; proc_cwd /home/flip/caretaker; exec_start /home/flip/caretaker/.venv/bin/python; proc_exe /home/flip/caretaker/.venv/bin/python; on detached HEAD @ 9571c3ab13c2, origin/main 9571c3ab13c2, 0 commits not in main, 0 behind, tree clean; marker 9571c3ab13c2 matches HEAD
```

Options:

- `--unit NAME` (or `CARETAKER_UNIT`): systemd unit to inspect; default `caretaker`.
- `--marker PATH` (or `CARETAKER_DEPLOY_MARKER`): optional deploy marker to compare
  with `HEAD`; a readable marker must equal `HEAD`.
- `--no-fetch`: use the existing `origin/main` ref instead of the bounded best-effort
  fetch (default; explicit refspec `+refs/heads/main:refs/remotes/origin/main`).
- `--repo PATH`: offline/static tree check; skips systemd and `/proc`. The output is
  explicitly labelled `static tree check; running process not inspected`, so it never
  claims the daemon runs that tree.

## Reading the verdicts

| Verdict | Exit | Meaning |
| --- | --- | --- |
| `PASS` | 0 | Live: unit active with a MainPID; `/proc/<pid>/cwd` readable and equal to the unit's resolved `WorkingDirectory` and to the git checkout root; the unit `ExecStart` path(s) and the running `/proc/<pid>/cmdline` entrypoint are inside the checkout root; `HEAD` equals fetched `origin/main` (ahead 0, behind 0); tree clean; configured marker present means it matches `HEAD`. Static: the same git/tree/marker facts only. |
| `FAIL` | 1 | Unit `WorkingDirectory` differs from the process cwd; the process cwd is not the git checkout root; a non-shell entrypoint (`ExecStart` or `/proc/<pid>/cmdline`) lies outside the checkout root; `HEAD` is ahead of, behind or diverged from `origin/main`; non-ignored dirty paths exist; a configured marker differs from `HEAD`. |
| `SKIP` | 2 | Facts cannot be proven: unit unresolved, inactive or without MainPID; process cwd missing/unreadable; `ExecStart` or `/proc/<pid>/cmdline` missing, unparseable or shell/wrapper-wrapped; not a git checkout or unborn `HEAD`; fetch failed; no `origin/main`; `git status` failed; a configured marker is unreadable, empty or not valid UTF-8. Never a false `PASS`. |

The worst status wins (`FAIL` over `SKIP` over `PASS`), so known divergence is reported
even when another fact is unproven. The single printed line names the facts and every
reason.

## Method and deliberate differences from Guardian

The method follows Guardian's
`/home/flip/guardian-llmprovider-gateway/scripts/pre_restart_check.py`: a
`read_head_state()`-style git read with a bounded explicit-refspec fetch,
`ahead`/`behind` counts, dirty paths, and `PASS`/`FAIL`/`SKIP` with unproven facts
never becoming `PASS`. Two differences follow from caretaker's deployment shape:

1. The production checkout is detached at the reviewed `origin/main` commit, so
   detached-at-main is the documented shape (`PASS` when the commit matches), not
   Guardian's `SKIP` for a CI checkout.
2. The check inspects the running process (unit `WorkingDirectory`, `/proc/<pid>/cwd`,
   git checkout root, and the `ExecStart`/`/proc/<pid>/cmdline` entrypoints), not
   just the tree the script happens to run from.

## Entrypoint rule

A live `PASS` requires the `ExecStart` executable path(s) and the running
`/proc/<pid>/cmdline` entrypoint (`argv[0]`) to be inside the git checkout root.
Path comparison is lexical (`abspath(normpath)`) so a venv's `python` symlink to
`/usr/bin/python3.14` still counts as the checkout's `.venv/bin/python`;
`/proc/<pid>/exe` is deliberately not used because it resolves that symlink.
The lexical root is the unit's `WorkingDirectory` when present, else the git
checkout root, else the process cwd, so a symlinked checkout path stays
consistent between `ExecStart` and the process; a real unit/process cwd mismatch
still `FAIL`s independently.
An entrypoint under another checkout or venv is `FAIL`. Shell/wrapper
entrypoints (`sh`, `bash`, `dash`, `zsh`, `fish`, `ksh`, `env`, ...), relative
paths, a missing/unparseable `ExecStart`, or an unreadable `/proc/<pid>/cmdline`
are `SKIP` — never a `PASS`. This catches a unit whose `WorkingDirectory` is the
production checkout but whose `ExecStart` launches a console script or script
file from a different checkout/venv.

## Recorded live evidence (2026-12-31)

- `systemctl show caretaker -p ActiveState -p MainPID -p WorkingDirectory`:
  `ActiveState=active`, `MainPID=2133205`, `WorkingDirectory=/home/flip/caretaker`.
- `/proc/2133205/cwd` -> `/home/flip/caretaker`; unit cwd matches the running cwd.
- `HEAD` and `origin/main` both:
  `9571c3ab13c26bdb5ff0d3e000618395b187bad1`; the checkout is detached
  (`git rev-parse --abbrev-ref HEAD` -> `HEAD`), and `git status --porcelain` is empty.
- Unit `ExecStart` path `/home/flip/caretaker/.venv/bin/python`;
  `/proc/2133205/cmdline` is `/home/flip/caretaker/.venv/bin/python -m caretaker`;
  both are inside the checkout root.
- `git diff --stat origin/main HEAD -- caretaker/` is empty.
- Authenticated `GET http://127.0.0.1:11441/status` returns HTTP 200 with
  `"is_unloaded": true`.
- Deploy marker
  `/home/flip/guardian-llmprovider-gateway/.scratch/caretaker-deploy/deployed-commit`
  contains `9571c3ab13c26bdb5ff0d3e000618395b187bad1`, matching `HEAD`.
- `models.local.settings.yaml` exists at the checkout root (14423 bytes, owner `flip`,
  mode 0600, ignored by git); `/home/flip/caretaker-llamacpp*` no longer exists.

## Limits

The check is read-only apart from the bounded `git fetch` updating `origin/main` in the
inspected checkout. It does not restart, deploy, merge, change config or verify
`/status` or the models file; the evidence above is recorded separately. Without
readable `systemctl`/`/proc` it reports `SKIP` (no root required). A failed fetch is
`SKIP`, never a stale-ref pass. Static `--repo` mode proves the tree only, not the
running daemon. A live check without a configured, present deploy marker proves the
checkout at the process cwd and its `HEAD`, not the commit the process started from: a
checkout moved after the daemon started is only caught when the marker differs from
`HEAD`. Use `--marker` (or `CARETAKER_DEPLOY_MARKER`) for the stronger live guarantee.
