#!/usr/bin/env python3
"""Check that the running caretaker daemon is the reviewed main commit.

Answers one question: *which commit is the running daemon, and is it main?*

The method follows Guardian's ``scripts/pre_restart_check.py`` deployment-head
section: ``read_head_state()`` reads ``HEAD``, branch/detached state,
``origin/main`` (best-effort bounded fetch with the explicit refspec
``+refs/heads/main:refs/remotes/origin/main``), ahead/behind counts and the
dirty paths; the verdict uses the same ``PASS``/``FAIL``/``SKIP`` vocabulary,
and unproven facts are ``SKIP``, never a false ``PASS``.

Two deliberate caretaker differences, because its deployment shape differs:

* The production checkout is a **detached HEAD** at the reviewed ``origin/main``
  commit recorded by the deploy marker. Detached-at-main is therefore the
  documented shape (``PASS`` when the commit matches), not Guardian's ``SKIP``
  for a CI checkout.
* The check inspects the **running process**: it resolves the systemd unit
  (``--unit``, default ``caretaker`` or ``$CARETAKER_UNIT``) for
  ``MainPID``/``WorkingDirectory``/``ActiveState``/``ExecStart``, reads
  ``/proc/<pid>/cwd`` and ``/proc/<pid>/cmdline``, compares the unit working
  directory with the process cwd and the git repository root, and requires the
  unit/process entrypoint paths to be inside that checkout root. A tree that is
  clean but not the tree the daemon runs, or whose entrypoint lives in another
  checkout/venv, is not proof. Shell-wrapped/unparseable entrypoints are
  ``SKIP`` (never a false ``PASS``).

The deploy marker (``--marker`` or ``$CARETAKER_DEPLOY_MARKER``) is optional:
when a marker path is configured and the file exists, it must equal ``HEAD``;
a mismatch is ``FAIL``. A missing marker is reported as absent and does not
block ``PASS``; an unreadable or empty configured marker is ``SKIP``. No host
deployment path is hardcoded. Without a configured, present marker a live
``PASS`` proves the checkout at the process cwd and its ``HEAD``, not the commit
the process started from: a checkout moved after the daemon started is only
caught when the marker differs from ``HEAD``.

``--repo PATH`` is the offline/static form: it inspects that tree directly
without systemd or ``/proc``. Its verdict is explicitly labelled static and
never claims the running process was inspected. ``--no-fetch`` skips the
network fetch (the existing ``origin/main`` ref is then still required).

Exit codes: 0 = PASS, 1 = FAIL, 2 = SKIP.

Usage:
    ./venv/bin/python scripts/check_deployment_head.py \\
        --marker /path/to/deployed-commit
    ./venv/bin/python scripts/check_deployment_head.py --repo /path/to/checkout --no-fetch
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"

EXIT_CODES = {PASS: 0, FAIL: 1, SKIP: 2}

#: Worst-first, so several facts can be summarised into one verdict.
_SEVERITY = {PASS: 0, SKIP: 2, FAIL: 3}

DEFAULT_UNIT = "caretaker"
UNIT_ENV = "CARETAKER_UNIT"
MARKER_ENV = "CARETAKER_DEPLOY_MARKER"

#: Seconds allowed for the best-effort ``git fetch``; the check never hangs.
FETCH_TIMEOUT_S = 5.0
#: Seconds allowed for a local git query or a ``systemctl show``.
GIT_TIMEOUT_S = 10.0
SYSTEMCTL_TIMEOUT_S = 5.0

#: Linux procfs; overridable for tests through the function parameter.
PROC_ROOT = Path("/proc")

#: Credentials embedded in a remote URL must not leak through a fetch error.
_URL_CREDENTIALS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^/@\s]+@")


def worst(*statuses: str) -> str:
    """Return the most severe status (``FAIL`` beats ``SKIP`` beats ``PASS``)."""
    return max(statuses, key=lambda status: _SEVERITY.get(status, 0), default=PASS)


def _squash(text: str, limit: int = 240) -> str:
    """One bounded line with URL credentials redacted, never a multi-line dump."""
    # ``os.readlink`` returns surrogate escapes for non-UTF-8 paths; make the
    # display text safe to print before squashing it into one line.
    line = str(text).encode("utf-8", "replace").decode("utf-8")
    line = " ".join(line.split())
    line = _URL_CREDENTIALS_RE.sub(r"\1***@", line)
    if len(line) > limit:
        return line[: limit - 3] + "..."
    return line


def _run_command(
    argv: Sequence[str], *, timeout: float
) -> tuple[int, str, str]:
    """Run a read-only command; return ``(rc, stdout, stderr)`` and never raise."""
    try:
        proc = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr.strip()


def _git(
    args: Sequence[str], *, repo: Path, timeout: float = GIT_TIMEOUT_S
) -> tuple[int, str, str]:
    """Run a read-only git command in *repo*; return ``(rc, stdout, stderr)``."""
    rc, out, err = _run_command(["git", "-C", str(repo), *args], timeout=timeout)
    # ``rstrip``, not ``strip``: ``git status --porcelain`` lines are "XY path";
    # stripping the first line's leading space would shift the path by one char.
    return rc, out.rstrip(), err


@dataclasses.dataclass(frozen=True)
class HeadState:
    """The git state of the tree under inspection; every field is a git fact."""

    repo: Path | None = None
    is_repo: bool = False
    toplevel: str = ""
    head: str = ""
    branch: str = ""
    detached: bool = False
    origin_main: str = ""
    ancestor_of_main: bool | None = None
    ahead_of_main: int = 0
    behind_main: int = 0
    fetch_error: str = ""
    dirty: tuple[str, ...] = ()
    status_error: str = ""

    @property
    def origin_main_known(self) -> bool:
        return bool(self.origin_main)


def _porcelain_paths(status_output: str) -> tuple[str, ...]:
    """Every path named by ``git status --porcelain`` (both rename sides)."""
    paths: list[str] = []
    for line in status_output.splitlines():
        if len(line) < 4:
            continue
        # A rename/copy reports "old -> new"; both sides are real paths.
        for path in line[3:].split(" -> "):
            paths.append(path.strip().strip('"'))
    return tuple(paths)


def read_head_state(
    *, repo: Path, fetch: bool = True, timeout: float = FETCH_TIMEOUT_S
) -> HeadState:
    """Read the git state of *repo*. Never raises, never guesses."""
    rc, _out, _err = _git(("rev-parse", "--git-dir"), repo=repo)
    if rc != 0:
        return HeadState(repo=repo, is_repo=False)

    rc, toplevel, _err = _git(("rev-parse", "--show-toplevel"), repo=repo)
    if rc != 0:
        toplevel = ""

    rc, head, _err = _git(("rev-parse", "HEAD"), repo=repo)
    if rc != 0 or not head:
        return HeadState(repo=repo, is_repo=True, toplevel=toplevel)

    rc, branch, _err = _git(("rev-parse", "--abbrev-ref", "HEAD"), repo=repo)
    detached = rc != 0 or branch == "HEAD"

    fetch_error = ""
    if fetch:
        # Explicit refspec: origin/main updates deterministically even when the
        # clone has no default refspec for main. Bounded and best-effort.
        rc, _out, err = _git(
            ("fetch", "--quiet", "--no-tags", "origin", "+refs/heads/main:refs/remotes/origin/main"),
            repo=repo,
            timeout=timeout,
        )
        if rc != 0:
            fetch_error = err or f"git fetch exited {rc}"

    rc, origin_main, _err = _git(("rev-parse", "--verify", "origin/main"), repo=repo)
    if rc != 0:
        origin_main = ""

    ancestor: bool | None = None
    ahead = 0
    behind = 0
    if origin_main:
        rc, _out, _err = _git(("merge-base", "--is-ancestor", "HEAD", "origin/main"), repo=repo)
        if rc == 0:
            ancestor = True
        elif rc == 1:
            ancestor = False
        rc, count, _err = _git(("rev-list", "--count", "origin/main..HEAD"), repo=repo)
        if rc == 0 and count.isdigit():
            ahead = int(count)
        rc, count, _err = _git(("rev-list", "--count", "HEAD..origin/main"), repo=repo)
        if rc == 0 and count.isdigit():
            behind = int(count)

    rc, status_output, status_err = _git(("status", "--porcelain"), repo=repo)
    status_error = "" if rc == 0 else (status_err or f"git status exited {rc}")
    dirty = _porcelain_paths(status_output if rc == 0 else "")

    return HeadState(
        repo=repo,
        is_repo=True,
        toplevel=toplevel,
        head=head,
        branch="" if detached else branch,
        detached=detached,
        origin_main=origin_main,
        ancestor_of_main=ancestor,
        ahead_of_main=ahead,
        behind_main=behind,
        fetch_error=fetch_error,
        dirty=dirty,
        status_error=status_error,
    )


@dataclasses.dataclass(frozen=True)
class UnitState:
    """What ``systemctl show`` says about the unit that runs the daemon."""

    unit: str
    active_state: str = ""
    main_pid: int | None = None
    working_directory: str = ""
    exec_start: str = ""
    error: str = ""

    @property
    def is_running(self) -> bool:
        return self.active_state == "active" and bool(self.main_pid)


def read_unit_state(
    unit: str = DEFAULT_UNIT,
    *,
    runner=_run_command,
    timeout: float = SYSTEMCTL_TIMEOUT_S,
) -> UnitState:
    """Resolve a systemd unit's MainPID, WorkingDirectory and ActiveState."""
    rc, out, err = runner(
        [
            "systemctl",
            "--no-pager",
            "show",
            unit,
            "-p",
            "MainPID",
            "-p",
            "WorkingDirectory",
            "-p",
            "ActiveState",
            "-p",
            "ExecStart",
        ],
        timeout=timeout,
    )
    if rc != 0:
        return UnitState(unit=unit, error=_squash(err or f"systemctl exited {rc}"))

    props: dict[str, str] = {}
    for line in out.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            props[key.strip()] = value.strip()
    if not props:
        return UnitState(unit=unit, error="systemctl returned no properties")

    pid_text = props.get("MainPID", "")
    main_pid: int | None = None
    if pid_text:
        if not pid_text.isdigit():
            return UnitState(unit=unit, error=f"unparseable MainPID {pid_text!r}")
        main_pid = int(pid_text) or None

    return UnitState(
        unit=unit,
        active_state=props.get("ActiveState", ""),
        main_pid=main_pid,
        working_directory=props.get("WorkingDirectory", ""),
        exec_start=props.get("ExecStart", ""),
    )


_EXEC_START_PATH_RE = re.compile(r"(?:^|\{)\s*path=([^;{}]+?)\s*(?:;|})")

#: Entrypoints that wrap another command; their code root is not provable
#: from the unit/process path alone, so they must never turn into PASS.
_WRAPPER_ENTRYPOINTS = frozenset(
    {
        "sh",
        "bash",
        "dash",
        "zsh",
        "fish",
        "ksh",
        "mksh",
        "csh",
        "tcsh",
        "ash",
        "busybox",
        "env",
    }
)


def _exec_start_paths(raw: str) -> tuple[tuple[str, ...], str]:
    """Extract the executable path(s) from systemd's ``ExecStart=`` property."""
    if not raw.strip():
        return (), ""
    paths = tuple(
        match.strip() for match in _EXEC_START_PATH_RE.findall(raw) if match.strip()
    )
    if not paths:
        return (), "ExecStart has no path= field"
    return paths, ""


def _resolve_path(value: str) -> Path | None:
    """Resolve a filesystem path, returning ``None`` when it cannot be resolved."""
    try:
        return Path(value).resolve()
    except (OSError, RuntimeError):
        return None


def _normalize_path(value: str) -> Path | None:
    """Normalize a path lexically, keeping a venv entrypoint's symlink path."""
    try:
        return Path(os.path.abspath(os.path.normpath(value)))
    except (OSError, ValueError):
        return None


def read_process_cwd(
    pid: int | None, *, proc_root: Path = PROC_ROOT
) -> tuple[str, str]:
    """Read ``/proc/<pid>/cwd``; return ``(path, error)`` without raising."""
    if not pid:
        return "", "no running MainPID"
    link = Path(proc_root) / str(pid) / "cwd"
    try:
        return os.readlink(link), ""
    except FileNotFoundError:
        return "", f"{link} is gone (the process exited?)"
    except PermissionError:
        return "", f"{link} is unreadable (permission denied)"
    except OSError as exc:
        return "", f"{link} is unreadable ({exc.strerror or exc})"


def read_process_cmdline(
    pid: int | None, *, proc_root: Path = PROC_ROOT
) -> tuple[tuple[str, ...], str]:
    """Read ``/proc/<pid>/cmdline``; return ``(args, error)`` without raising."""
    if not pid:
        return (), "no running MainPID"
    link = Path(proc_root) / str(pid) / "cmdline"
    try:
        raw = link.read_bytes()
    except FileNotFoundError:
        return (), f"{link} is gone (the process exited?)"
    except PermissionError:
        return (), f"{link} is unreadable (permission denied)"
    except OSError as exc:
        return (), f"{link} is unreadable ({exc.strerror or exc})"
    text = raw.decode("utf-8", errors="replace")
    args = tuple(part for part in text.split("\0") if part)
    if not args:
        return (), f"{link} is empty"
    return args, ""


@dataclasses.dataclass(frozen=True)
class MarkerState:
    """The deploy marker file, when a path was configured."""

    path: Path | None = None
    value: str = ""
    exists: bool = False
    error: str = ""


def read_marker(path: Path | None) -> MarkerState:
    """Read the optional deploy marker; missing is absent, unreadable is an error."""
    if path is None:
        return MarkerState()
    path = Path(path)
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return MarkerState(path=path, exists=False)
    except (OSError, UnicodeError) as exc:
        return MarkerState(path=path, exists=False, error=_squash(exc))
    if "\ufffd" in raw:
        return MarkerState(path=path, exists=True, error="marker is not valid UTF-8")
    value = raw.strip().lower()
    error = "" if value else "marker is empty"
    return MarkerState(path=path, exists=True, value=value, error=error)


@dataclasses.dataclass(frozen=True)
class DeploymentEvidence:
    """Everything the verdict needs; collected live or statically."""

    mode: str = "live"
    unit: UnitState | None = None
    proc_cwd: str = ""
    proc_cwd_error: str = ""
    proc_cmdline: tuple[str, ...] = ()
    proc_cmdline_error: str = ""
    head: HeadState | None = None
    marker: MarkerState = dataclasses.field(default_factory=MarkerState)


def collect_live(
    unit: str,
    marker_path: Path | None,
    *,
    fetch: bool = True,
    unit_reader=None,
    cwd_reader=None,
    cmdline_reader=None,
) -> DeploymentEvidence:
    """Collect running-unit, process-cwd, git and marker facts."""
    unit_reader = unit_reader or read_unit_state
    cwd_reader = cwd_reader or read_process_cwd
    cmdline_reader = cmdline_reader or read_process_cmdline
    unit_state = unit_reader(unit)
    proc_cwd = ""
    proc_error = ""
    proc_cmdline: tuple[str, ...] = ()
    cmdline_error = ""
    head: HeadState | None = None
    if unit_state.is_running:
        proc_cwd, proc_error = cwd_reader(unit_state.main_pid)
        proc_cmdline, cmdline_error = cmdline_reader(unit_state.main_pid)
        if proc_cwd and not proc_error:
            head = read_head_state(repo=Path(proc_cwd), fetch=fetch)
    return DeploymentEvidence(
        mode="live",
        unit=unit_state,
        proc_cwd=proc_cwd,
        proc_cwd_error=proc_error,
        proc_cmdline=proc_cmdline,
        proc_cmdline_error=cmdline_error,
        head=head,
        marker=read_marker(marker_path),
    )


def collect_static(
    repo: Path, marker_path: Path | None, *, fetch: bool = True
) -> DeploymentEvidence:
    """Collect tree and marker facts for an offline/static check."""
    return DeploymentEvidence(
        mode="static",
        head=read_head_state(repo=Path(repo), fetch=fetch),
        marker=read_marker(marker_path),
    )


def _head_facts(state: HeadState) -> str:
    """One-line git facts naming the commit, origin/main, counts and tree."""
    if not state.is_repo:
        return "not a git checkout"
    branch = state.branch or "detached HEAD"
    if not state.head:
        return f"on {branch} @ unknown, origin/main unknown, commits not in main unknown"
    if state.fetch_error or not state.origin_main_known:
        origin = "origin/main unknown"
        counts = "commits not in main unknown"
    else:
        origin = f"origin/main {state.origin_main[:12]}"
        counts = (
            f"{state.ahead_of_main} commits not in main, {state.behind_main} behind"
        )
    tree = f"tree dirty ({len(state.dirty)})" if state.dirty else "tree clean"
    if state.status_error:
        tree = "tree unproven"
    return f"on {branch} @ {state.head[:12]}, {origin}, {counts}, {tree}"


def _marker_fact(marker: MarkerState, head: str) -> str:
    if marker.path is None:
        return "marker not configured"
    if marker.error:
        return f"marker {_squash(str(marker.path))} unreadable ({_squash(marker.error)})"
    if not marker.exists:
        return f"marker {_squash(str(marker.path))} absent"
    if not head:
        return f"marker {marker.value[:12] or '?'} (HEAD unknown)"
    if marker.value == head.lower():
        return f"marker {marker.value[:12]} matches HEAD"
    return f"marker {marker.value[:12] or '?'} (MISMATCH)"


def _judge_process(
    unit: UnitState | None,
    proc_cwd: str,
    proc_cwd_error: str,
    proc_cmdline: tuple[str, ...],
    proc_cmdline_error: str,
    head: HeadState | None,
) -> tuple[list[str], list[str], list[str]]:
    """Judge the unit/process facts; return ``(statuses, issues, facts)``."""
    statuses: list[str] = []
    issues: list[str] = []
    facts: list[str] = []
    if unit is None:
        return [SKIP], ["unit state was not read"], facts
    facts.append(f"unit {unit.unit} {unit.active_state or 'unknown'}")
    if unit.active_state == "active" and unit.main_pid:
        facts.append(f"pid {unit.main_pid}")
    if unit.working_directory:
        facts.append(f"unit_cwd {_squash(unit.working_directory)}")
    if proc_cwd:
        facts.append(f"proc_cwd {_squash(proc_cwd)}")
    if unit.exec_start:
        exec_paths, parse_error = _exec_start_paths(unit.exec_start)
        if exec_paths:
            facts.append(f"exec_start {_squash(', '.join(exec_paths))}")
        elif parse_error:
            facts.append("exec_start unparseable")
    if proc_cmdline:
        facts.append(f"proc_exe {_squash(proc_cmdline[0])}")
    else:
        facts.append("proc_exe unknown")

    if unit.error:
        statuses.append(SKIP)
        issues.append(f"unit {unit.unit} unresolved ({_squash(unit.error)})")
    elif unit.active_state != "active":
        statuses.append(SKIP)
        issues.append(
            f"unit {unit.unit} is {unit.active_state or 'unknown'}, not active"
        )
    elif not unit.main_pid:
        statuses.append(SKIP)
        issues.append(f"unit {unit.unit} has no MainPID")
    if proc_cwd_error:
        statuses.append(SKIP)
        issues.append(f"running process cwd unreadable ({_squash(proc_cwd_error)})")
    elif not proc_cwd:
        statuses.append(SKIP)
        issues.append("running process cwd unknown")
    elif unit.error:
        pass
    elif unit.active_state == "active" and unit.main_pid:
        if not unit.working_directory:
            statuses.append(SKIP)
            issues.append(f"unit {unit.unit} WorkingDirectory is empty")
        else:
            unit_path = _resolve_path(unit.working_directory)
            process_path = _resolve_path(proc_cwd)
            if unit_path is None or process_path is None:
                statuses.append(SKIP)
                issues.append("unit/process cwd could not be resolved")
            else:
                if unit_path != process_path:
                    statuses.append(FAIL)
                    issues.append(
                        f"unit {unit.unit} WorkingDirectory {unit.working_directory} "
                        f"differs from running process cwd {proc_cwd}"
                    )
    if proc_cwd and not proc_cwd_error and head is not None and head.is_repo:
        if not head.toplevel:
            statuses.append(SKIP)
            issues.append("git checkout root could not be resolved")
        else:
            process_path = _resolve_path(proc_cwd)
            top_path = _resolve_path(head.toplevel)
            if process_path is None or top_path is None:
                statuses.append(SKIP)
                issues.append("process cwd / repo root could not be resolved")
            else:
                if process_path != top_path:
                    statuses.append(FAIL)
                    issues.append(
                        f"running process cwd {_squash(proc_cwd)} is not the git checkout "
                        f"root {_squash(head.toplevel)}"
                    )

    if unit.working_directory:
        root_path = unit.working_directory
    elif head is not None and head.is_repo and head.toplevel:
        root_path = head.toplevel
    else:
        root_path = proc_cwd
    entry_statuses, entry_issues = _judge_entrypoints(
        unit, proc_cmdline, proc_cmdline_error, root_path
    )
    statuses.extend(entry_statuses)
    issues.extend(entry_issues)
    return statuses, issues, facts


def _judge_entrypoints(
    unit: UnitState | None,
    proc_cmdline: tuple[str, ...],
    proc_cmdline_error: str,
    root_path: str,
) -> tuple[list[str], list[str]]:
    """Require ExecStart and the running cmdline entrypoint inside *root_path*."""
    statuses: list[str] = []
    issues: list[str] = []
    if unit is None:
        return statuses, issues

    paths: list[str] = []
    if not unit.exec_start:
        statuses.append(SKIP)
        issues.append(f"unit {unit.unit} ExecStart unknown")
    else:
        exec_paths, parse_error = _exec_start_paths(unit.exec_start)
        if parse_error:
            statuses.append(SKIP)
            issues.append(
                f"unit {unit.unit} ExecStart unparseable ({_squash(parse_error)})"
            )
        paths.extend(exec_paths)

    if proc_cmdline_error:
        statuses.append(SKIP)
        issues.append(f"running process cmdline unreadable ({_squash(proc_cmdline_error)})")
    elif not proc_cmdline:
        statuses.append(SKIP)
        issues.append("running process cmdline unknown")
    else:
        paths.append(proc_cmdline[0])

    root = _normalize_path(root_path) if root_path else None
    if root is None:
        statuses.append(SKIP)
        issues.append("repo root unknown for entrypoint check")
        return statuses, issues

    seen: set[str] = set()
    for raw_path in paths:
        path = raw_path.strip()
        if not path or path in seen:
            continue
        seen.add(path)
        if not Path(path).is_absolute():
            statuses.append(SKIP)
            issues.append(f"entrypoint {_squash(path)} is not an absolute path")
            continue
        if Path(path).name in _WRAPPER_ENTRYPOINTS:
            statuses.append(SKIP)
            issues.append(
                f"entrypoint {_squash(path)} is shell/wrapper-wrapped, so its code "
                "root is not provable"
            )
            continue
        normalized = _normalize_path(path)
        if normalized is None:
            statuses.append(SKIP)
            issues.append(f"entrypoint {_squash(path)} could not be resolved")
            continue
        if not (normalized == root or normalized.is_relative_to(root)):
            statuses.append(FAIL)
            issues.append(
                f"entrypoint {_squash(path)} is outside repo root {_squash(str(root))}"
            )
    return statuses, issues


def _judge_repo(
    head: HeadState | None, marker: MarkerState
) -> tuple[list[str], list[str]]:
    """Judge main alignment, dirty tree and marker; return ``(statuses, issues)``."""
    statuses: list[str] = []
    issues: list[str] = []
    if head is None:
        return [SKIP], ["git state was not read"]
    if not head.is_repo:
        return [SKIP], [f"{_squash(str(head.repo))} is not a git checkout"]
    if not head.head:
        return [SKIP], ["HEAD cannot be resolved"]

    if head.fetch_error:
        statuses.append(SKIP)
        issues.append(f"origin/main could not be fetched ({_squash(head.fetch_error)})")
    if not head.origin_main_known:
        statuses.append(SKIP)
        issues.append("there is no origin/main ref")
    if head.status_error:
        statuses.append(SKIP)
        issues.append(f"git status failed ({_squash(head.status_error)})")
    if head.dirty:
        shown = ", ".join(head.dirty[:5])
        more = f" (+{len(head.dirty) - 5} more)" if len(head.dirty) > 5 else ""
        statuses.append(FAIL)
        issues.append(f"{len(head.dirty)} dirty path(s): {_squash(shown + more)}")

    if head.origin_main_known and not head.fetch_error and head.head != head.origin_main:
        statuses.append(FAIL)
        if head.ahead_of_main and head.behind_main:
            issues.append(
                f"HEAD {head.head[:12]} has diverged from origin/main "
                f"{head.origin_main[:12]} ({head.ahead_of_main} ahead, "
                f"{head.behind_main} behind)"
            )
        elif head.behind_main:
            issues.append(
                f"HEAD {head.head[:12]} is {head.behind_main} commit(s) behind "
                f"origin/main {head.origin_main[:12]}"
            )
        elif head.ahead_of_main:
            issues.append(
                f"HEAD {head.head[:12]} carries {head.ahead_of_main} commit(s) not in "
                f"origin/main {head.origin_main[:12]}"
            )
        else:
            issues.append(
                f"HEAD {head.head[:12]} does not match origin/main {head.origin_main[:12]}"
            )

    if marker.path is not None:
        if marker.error:
            statuses.append(SKIP)
            issues.append(
                f"marker {_squash(str(marker.path))} unreadable ({_squash(marker.error)})"
            )
        elif marker.exists and head.head and marker.value != head.head.lower():
            statuses.append(FAIL)
            issues.append(
                f"marker {marker.value[:12] or '?'} ({_squash(str(marker.path))}) does not "
                f"match HEAD {head.head[:12]}"
            )
    return statuses, issues


def judge_deployment(evidence: DeploymentEvidence) -> tuple[str, str]:
    """Return ``(status, one_line)`` for the collected facts."""
    statuses: list[str] = []
    issues: list[str] = []
    facts: list[str] = []

    if evidence.mode == "live":
        label = "deployment head"
        process_statuses, process_issues, process_facts = _judge_process(
            evidence.unit,
            evidence.proc_cwd,
            evidence.proc_cwd_error,
            evidence.proc_cmdline,
            evidence.proc_cmdline_error,
            evidence.head,
        )
        facts.extend(process_facts)
        statuses.extend(process_statuses)
        issues.extend(process_issues)
    else:
        label = "deployment head (static tree check; running process not inspected)"
        head_for_facts = evidence.head
        if head_for_facts is None:
            target = "?"
        else:
            target = head_for_facts.toplevel or str(head_for_facts.repo or "?")
        facts.append(f"tree {_squash(target)}")

    head = evidence.head
    facts.append(_head_facts(head) if head is not None else "git state unknown")
    facts.append(_marker_fact(evidence.marker, head.head if head is not None else ""))

    repo_statuses, repo_issues = _judge_repo(head, evidence.marker)
    statuses.extend(repo_statuses)
    issues.extend(repo_issues)

    status = worst(*statuses) if statuses else PASS
    if status == PASS:
        line = f"PASS — {label}: {'; '.join(facts)}"
    else:
        line = f"{status} — {label}: {'; '.join(facts + issues)}"
    # Collapse whitespace and replace surrogate escapes from os.readlink/sys.argv
    # so the verdict is always exactly one printable line, regardless of which
    # interpolation produced it.
    line = " ".join(line.split())
    return status, line.encode("utf-8", "replace").decode("utf-8")


def _default_marker() -> Path | None:
    raw = os.environ.get(MARKER_ENV, "").strip()
    return Path(raw) if raw else None


def _default_unit() -> str:
    return os.environ.get(UNIT_ENV, "").strip() or DEFAULT_UNIT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Report which commit the running caretaker daemon executes and whether "
            "it is origin/main. Exit 0 = PASS, 1 = FAIL, 2 = SKIP."
        )
    )
    parser.add_argument(
        "--unit",
        default=None,
        help=f"systemd unit to inspect (default: ${UNIT_ENV}, else {DEFAULT_UNIT})",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="static mode: inspect this checkout instead of the running process",
    )
    parser.add_argument(
        "--marker",
        type=Path,
        default=None,
        help=(
            "deploy marker file to compare with HEAD (default: "
            f"${MARKER_ENV}; unset means marker not checked)"
        ),
    )
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="do not fetch origin/main; use the existing remote-tracking ref",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    marker_path = args.marker if args.marker is not None else _default_marker()
    fetch = not args.no_fetch
    if args.repo is not None:
        evidence = collect_static(args.repo, marker_path, fetch=fetch)
    else:
        unit = args.unit if args.unit is not None else _default_unit()
        evidence = collect_live(unit, marker_path, fetch=fetch)
    status, line = judge_deployment(evidence)
    print(line)
    return EXIT_CODES[status]


if __name__ == "__main__":
    raise SystemExit(main())
