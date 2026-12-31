"""Offline tests for ``scripts/check_deployment_head.py``.

Only local ``git``, this repository's own script CLI and one exact local Python
byte-output probe may run as subprocesses through the autouse I/O guard; every
remote is a temp bare repository and the live-mode tests inject fake
systemd/``/proc`` facts. One test reads this process's own
``/proc/<pid>/cwd`` and ``/proc/<pid>/cmdline`` to pin the real procfs paths.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_deployment_head.py"

# Capture before the autouse I/O guard replaces subprocess.Popen.
_REAL_POPEN = subprocess.Popen
_REAL_POSIX_SPAWN = getattr(os, "posix_spawn", None)
_NON_UTF8_OUTPUT = (
    sys.executable,
    "-c",
    (
        "import sys; sys.stdout.buffer.write(b'\\xffout'); "
        "sys.stderr.buffer.write(b'\\xfeerr')"
    ),
)


def _load_script():
    spec = importlib.util.spec_from_file_location("check_deployment_head", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


deployment = _load_script()


@pytest.fixture
def local_processes(io_guard, monkeypatch):
    """Allow local git, our script CLI and the exact non-UTF-8 output probe."""
    allowed = (("git",), (sys.executable, str(SCRIPT)))

    def permitted(argv):
        argv = list(argv)
        if not argv:
            return False
        if tuple(argv) == _NON_UTF8_OUTPUT:
            return True
        if os.path.basename(str(argv[0])) == "git":
            return True
        return any(tuple(argv[: len(prefix)]) == prefix for prefix in allowed)

    def popen(args, *a, **kw):
        argv = list(args) if isinstance(args, (list, tuple)) else [str(args)]
        if permitted(argv):
            return _REAL_POPEN(args, *a, **kw)
        io_guard.reject("unexpected test subprocess", args)

    monkeypatch.setattr(subprocess, "Popen", popen)
    if _REAL_POSIX_SPAWN is not None:

        def posix_spawn(path, argv, env, *a, **kw):
            if permitted(argv):
                return _REAL_POSIX_SPAWN(path, argv, env, *a, **kw)
            io_guard.reject("unexpected test posix_spawn", argv)

        monkeypatch.setattr(os, "posix_spawn", posix_spawn)


def _git(args, cwd, *, check=True):
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise AssertionError(f"git {args} failed: {proc.stderr.strip()}")
    return proc


@pytest.fixture
def git_env(tmp_path, local_processes, monkeypatch):
    """Isolate git config and identity so commits are deterministic offline."""
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Caretaker Test")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "caretaker-test@example.invalid")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "Caretaker Test")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "caretaker-test@example.invalid")
    return tmp_path


@pytest.fixture
def git_work(git_env):
    """A temp checkout detached at main, cloned from a temp bare origin."""
    origin = git_env / "origin.git"
    seed = git_env / "seed"
    work = git_env / "work"
    origin.mkdir()
    seed.mkdir()
    _git(["-c", "init.defaultBranch=main", "init", "-q", "--bare"], origin)
    _git(["-c", "init.defaultBranch=main", "init", "-q"], seed)
    (seed / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    _git(["add", ".gitignore"], seed)
    (seed / "code.py").write_text("print('v1')\n", encoding="utf-8")
    _git(["add", "code.py"], seed)
    _git(["commit", "-q", "-m", "initial"], seed)
    _git(["remote", "add", "origin", str(origin)], seed)
    _git(["push", "-q", "-u", "origin", "main"], seed)
    _git(["clone", "-q", str(origin), str(work)], git_env)
    _git(["checkout", "-q", "--detach", "HEAD"], work)
    return SimpleNamespace(origin=origin, seed=seed, work=work, tmp=git_env)


def _commit(repo, content, message="change"):
    (repo / "code.py").write_text(content, encoding="utf-8")
    _git(["add", "code.py"], repo)
    _git(["commit", "-q", "-m", message], repo)


def _write_marker(directory, value):
    marker = directory / "deployed-commit"
    marker.write_text(value + "\n", encoding="utf-8")
    return marker


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *[str(arg) for arg in args]],
        capture_output=True,
        text=True,
        check=False,
    )


def _active_unit(
    repo,
    *,
    main_pid=4242,
    unit="caretaker",
    working_directory=None,
    exec_start=None,
):
    workdir = str(working_directory if working_directory is not None else repo)
    exe = str(Path(repo) / ".venv" / "bin" / "python")
    if exec_start is None:
        exec_start = (
            f"ExecStart={{ path={exe} ; argv[]={exe} -m caretaker ; "
            "ignore_errors=no ; start_time=[n/a] ; stop_time=[n/a] ; "
            "pid=0 ; code=(null) ; status=0/0 }"
        )
    return deployment.UnitState(
        unit=unit,
        active_state="active",
        main_pid=main_pid,
        working_directory=workdir,
        exec_start=exec_start,
    )


def _proc_cmdline(repo):
    exe = str(Path(repo) / ".venv" / "bin" / "python")
    return (exe, "-m", "caretaker"), ""


def _live_evidence(repo, unit, cmdline):
    return deployment.collect_live(
        "caretaker",
        None,
        fetch=False,
        unit_reader=lambda _unit: unit,
        cwd_reader=lambda _pid: (str(repo), ""),
        cmdline_reader=lambda _pid: (cmdline, ""),
    )


def test_read_head_state_detached_at_main(git_work):
    state = deployment.read_head_state(repo=git_work.work, fetch=False)
    assert state.is_repo
    assert state.detached and state.branch == ""
    assert state.head == state.origin_main
    assert state.ahead_of_main == 0 and state.behind_main == 0
    assert state.dirty == () and state.status_error == "" and state.fetch_error == ""
    assert Path(state.toplevel).resolve() == git_work.work.resolve()


def test_pass_live_detached_at_main_with_matching_marker_and_running_cwd(git_work, tmp_path):
    state = deployment.read_head_state(repo=git_work.work, fetch=False)
    marker = _write_marker(tmp_path, state.head)
    unit = _active_unit(git_work.work)
    evidence = deployment.collect_live(
        "caretaker",
        marker,
        fetch=False,
        unit_reader=lambda _unit: unit,
        cwd_reader=lambda _pid: (str(git_work.work), ""),
        cmdline_reader=lambda _pid: _proc_cmdline(git_work.work),
    )
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.PASS, line
    assert line.startswith("PASS — deployment head: unit caretaker active; pid 4242")
    assert "detached HEAD" in line
    assert "0 commits not in main, 0 behind" in line
    assert "matches HEAD" in line
    assert "exec_start" in line and "proc_exe" in line


def test_venv_symlink_entrypoint_inside_repo_passes(git_work):
    bindir = git_work.work / ".venv" / "bin"
    bindir.mkdir(parents=True)
    (bindir / "python").symlink_to(sys.executable)
    unit = _active_unit(git_work.work)
    evidence = _live_evidence(git_work.work, unit, _proc_cmdline(git_work.work)[0])
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.PASS, line
    assert "exec_start" in line and "proc_exe" in line


def test_read_process_cwd_of_this_process_and_missing():
    if not Path("/proc").is_dir():
        pytest.skip("no procfs on this host")
    cwd, err = deployment.read_process_cwd(os.getpid())
    assert err == ""
    assert Path(cwd).resolve() == Path.cwd().resolve()
    missing, missing_err = deployment.read_process_cwd(2**30)
    assert missing == "" and "gone" in missing_err
    none_cwd, none_err = deployment.read_process_cwd(None)
    assert none_cwd == "" and "MainPID" in none_err
    cmdline, cmdline_err = deployment.read_process_cmdline(os.getpid())
    assert cmdline_err == ""
    assert cmdline and Path(cmdline[0]).name
    missing_cmdline, missing_cmdline_err = deployment.read_process_cmdline(2**30)
    assert missing_cmdline == () and "gone" in missing_cmdline_err
    none_cmdline, none_cmdline_err = deployment.read_process_cmdline(None)
    assert none_cmdline == () and "MainPID" in none_cmdline_err


def test_behind_main_fails(git_work):
    _commit(git_work.seed, "print('v2')\n", "second")
    _git(["push", "-q", "origin", "main"], git_work.seed)
    evidence = deployment.collect_static(git_work.work, None, fetch=True)
    status, line = deployment.judge_deployment(evidence)
    assert evidence.head.behind_main == 1
    assert status == deployment.FAIL, line
    assert "1 commit(s) behind origin/main" in line


def test_ahead_of_main_fails(git_work):
    _commit(git_work.work, "print('local')\n", "local")
    evidence = deployment.collect_static(git_work.work, None, fetch=True)
    status, line = deployment.judge_deployment(evidence)
    assert evidence.head.ahead_of_main == 1 and evidence.head.behind_main == 0
    assert status == deployment.FAIL, line
    assert "carries 1 commit(s) not in origin/main" in line


def test_diverged_main_fails(git_work):
    _commit(git_work.work, "print('local')\n", "local")
    _commit(git_work.seed, "print('remote')\n", "remote")
    _git(["push", "-q", "origin", "main"], git_work.seed)
    evidence = deployment.collect_static(git_work.work, None, fetch=True)
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.FAIL, line
    assert "has diverged" in line and "1 ahead, 1 behind" in line


def test_dirty_tracked_file_fails(git_work):
    (git_work.work / "code.py").write_text("print('dirty')\n", encoding="utf-8")
    evidence = deployment.collect_static(git_work.work, None, fetch=False)
    status, line = deployment.judge_deployment(evidence)
    assert evidence.head.dirty == ("code.py",)
    assert status == deployment.FAIL, line
    assert "1 dirty path(s): code.py" in line


def test_marker_mismatch_fails(git_work, tmp_path):
    marker = _write_marker(tmp_path, "0" * 40)
    evidence = deployment.collect_static(git_work.work, marker, fetch=False)
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.FAIL, line
    assert "does not match HEAD" in line


def test_marker_absent_does_not_block_pass(git_work, tmp_path):
    marker = tmp_path / "missing-marker"
    evidence = deployment.collect_static(git_work.work, marker, fetch=False)
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.PASS, line
    assert "absent" in line


def test_empty_marker_skips(git_work, tmp_path):
    marker = tmp_path / "empty-marker"
    marker.write_text("\n", encoding="utf-8")
    evidence = deployment.collect_static(git_work.work, marker, fetch=False)
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.SKIP, line
    assert "unreadable" in line and "marker is empty" in line


def test_fetch_failure_skips_even_with_matching_marker(git_work, tmp_path):
    state = deployment.read_head_state(repo=git_work.work, fetch=False)
    marker = _write_marker(tmp_path, state.head)
    _git(
        ["remote", "set-url", "origin", str(tmp_path / "missing.git")],
        git_work.work,
    )
    evidence = deployment.collect_static(git_work.work, marker, fetch=True)
    status, line = deployment.judge_deployment(evidence)
    assert evidence.head.fetch_error
    assert status == deployment.SKIP, line
    assert "could not be fetched" in line
    assert not line.startswith("PASS")


def test_no_origin_main_skips(git_env):
    plain = git_env / "plain"
    plain.mkdir()
    _git(["-c", "init.defaultBranch=main", "init", "-q"], plain)
    (plain / "file.txt").write_text("x\n", encoding="utf-8")
    _git(["add", "file.txt"], plain)
    _git(["commit", "-q", "-m", "only"], plain)
    evidence = deployment.collect_static(plain, None, fetch=False)
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.SKIP, line
    assert "there is no origin/main ref" in line


def test_non_git_tree_skips(git_env):
    plain = git_env / "not-a-repo"
    plain.mkdir()
    evidence = deployment.collect_static(plain, None, fetch=False)
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.SKIP, line
    assert "is not a git checkout" in line


def test_unreadable_process_cwd_skips(git_work):
    unit = _active_unit(git_work.work)
    evidence = deployment.collect_live(
        "caretaker",
        None,
        fetch=False,
        unit_reader=lambda _unit: unit,
        cwd_reader=lambda _pid: ("", "permission denied"),
        cmdline_reader=lambda _pid: _proc_cmdline(git_work.work),
    )
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.SKIP, line
    assert "cwd unreadable" in line
    assert not line.startswith("PASS")


@pytest.mark.parametrize(
    ("unit_state", "expected"),
    [
        (
            deployment.UnitState(unit="caretaker", error="Unit caretaker could not be found."),
            "unresolved",
        ),
        (
            deployment.UnitState(unit="caretaker", active_state="inactive"),
            "not active",
        ),
        (
            deployment.UnitState(
                unit="caretaker", active_state="active", working_directory="/srv/example"
            ),
            "no MainPID",
        ),
    ],
)
def test_unresolved_or_inactive_unit_skips(unit_state, expected):
    def cwd_reader(_pid):
        raise AssertionError("cwd must not be read for a unit without a running pid")

    evidence = deployment.collect_live(
        "caretaker",
        None,
        fetch=False,
        unit_reader=lambda _unit: unit_state,
        cwd_reader=cwd_reader,
    )
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.SKIP, line
    assert expected in line


def test_unit_cwd_mismatch_fails(git_work, tmp_path):
    unit = _active_unit(
        git_work.work, working_directory=str(tmp_path / "elsewhere")
    )
    evidence = deployment.collect_live(
        "caretaker",
        None,
        fetch=False,
        unit_reader=lambda _unit: unit,
        cwd_reader=lambda _pid: (str(git_work.work), ""),
        cmdline_reader=lambda _pid: _proc_cmdline(git_work.work),
    )
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.FAIL, line
    assert "WorkingDirectory" in line and "differs from running process cwd" in line


def test_running_cwd_subdirectory_fails(git_work):
    sub = git_work.work / "sub"
    sub.mkdir()
    unit = _active_unit(git_work.work, working_directory=str(sub))
    evidence = deployment.collect_live(
        "caretaker",
        None,
        fetch=False,
        unit_reader=lambda _unit: unit,
        cwd_reader=lambda _pid: (str(sub), ""),
        cmdline_reader=lambda _pid: _proc_cmdline(git_work.work),
    )
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.FAIL, line
    assert "is not the git checkout root" in line


def test_read_unit_state_parses_systemctl_output():
    calls = []

    def runner(argv, *, timeout):
        calls.append((list(argv), timeout))
        return (
            0,
            (
                "MainPID=2133205\n"
                "WorkingDirectory=/srv/example/caretaker\n"
                "ActiveState=active\n"
                "ExecStart={ path=/srv/example/caretaker/.venv/bin/python ; "
                "argv[]=/srv/example/caretaker/.venv/bin/python -m caretaker ; "
                "ignore_errors=no ; pid=2133205 ; code=(null) ; status=0/0 }\n"
            ),
            "",
        )

    unit = deployment.read_unit_state("caretaker", runner=runner, timeout=2.5)
    assert unit.active_state == "active"
    assert unit.main_pid == 2133205
    assert unit.working_directory == "/srv/example/caretaker"
    assert "path=/srv/example/caretaker/.venv/bin/python" in unit.exec_start
    assert unit.error == "" and unit.is_running
    assert calls == [
        (
            [
                "systemctl",
                "--no-pager",
                "show",
                "caretaker",
                "-p",
                "MainPID",
                "-p",
                "WorkingDirectory",
                "-p",
                "ActiveState",
                "-p",
                "ExecStart",
            ],
            2.5,
        )
    ]


def test_read_unit_state_failure_and_inactive_zero_pid():
    def missing(_argv, *, timeout):
        return 1, "", "Unit caretaker.service could not be found.\n"

    broken = deployment.read_unit_state("caretaker", runner=missing)
    assert "could not be found" in broken.error
    assert not broken.is_running

    def inactive(_argv, *, timeout):
        return 0, "MainPID=0\nWorkingDirectory=/srv/example\nActiveState=inactive\n", ""

    stopped = deployment.read_unit_state("caretaker", runner=inactive)
    assert stopped.main_pid is None
    assert not stopped.is_running


def test_error_squash_redacts_url_credentials():
    line = deployment._squash(
        "fatal: https://user:secret@example.invalid/repo.git not found"
    )
    assert "secret" not in line
    assert "https://***@example.invalid/repo.git" in line


def test_cli_static_pass_and_skip_exit_codes(git_work, tmp_path):
    state = deployment.read_head_state(repo=git_work.work, fetch=False)
    marker = _write_marker(tmp_path, state.head)
    passed = _run_cli("--repo", git_work.work, "--marker", marker, "--no-fetch")
    assert passed.returncode == 0, passed.stderr
    assert passed.stdout.startswith(
        "PASS — deployment head (static tree check; running process not inspected):"
    )
    assert "matches HEAD" in passed.stdout

    non_git = tmp_path / "empty"
    non_git.mkdir()
    skipped = _run_cli("--repo", non_git, "--no-fetch")
    assert skipped.returncode == 2
    assert skipped.stdout.startswith("SKIP — ")


def test_cli_static_fail_exit_code(git_work):
    _commit(git_work.seed, "print('v2')\n", "second")
    _git(["push", "-q", "origin", "main"], git_work.seed)
    failed = _run_cli("--repo", git_work.work)
    assert failed.returncode == 1, failed.stderr
    assert failed.stdout.startswith("FAIL — ")
    assert "behind origin/main" in failed.stdout


def test_cli_non_utf8_marker_skips_without_traceback(git_work, tmp_path):
    marker = tmp_path / "bad-marker"
    marker.write_bytes(b"\xff\xfe\n")
    skipped = _run_cli("--repo", git_work.work, "--marker", marker, "--no-fetch")
    assert skipped.returncode == 2, skipped.stderr
    assert skipped.stdout.startswith("SKIP — ")
    assert "not valid UTF-8" in skipped.stdout
    assert "Traceback" not in skipped.stderr


def test_cli_live_pass_uses_unit_and_process(monkeypatch, git_work, tmp_path, capsys):
    state = deployment.read_head_state(repo=git_work.work, fetch=False)
    marker = _write_marker(tmp_path, state.head)
    unit = _active_unit(git_work.work)
    monkeypatch.setattr(deployment, "read_unit_state", lambda _unit: unit)
    monkeypatch.setattr(
        deployment, "read_process_cwd", lambda _pid: (str(git_work.work), "")
    )
    monkeypatch.setattr(
        deployment, "read_process_cmdline", lambda _pid: _proc_cmdline(git_work.work)
    )
    rc = deployment.main(["--marker", str(marker), "--no-fetch"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert out.startswith("PASS — deployment head: unit caretaker active; pid 4242")
    assert "unit_cwd" in out and "proc_cwd" in out and "exec_start" in out


def test_env_defaults_for_marker_and_unit(monkeypatch, git_work, tmp_path, capsys):
    state = deployment.read_head_state(repo=git_work.work, fetch=False)
    marker = _write_marker(tmp_path, state.head)
    monkeypatch.setenv("CARETAKER_DEPLOY_MARKER", str(marker))
    monkeypatch.setenv("CARETAKER_UNIT", "caretaker-test")
    seen = []

    def unit_reader(unit):
        seen.append(unit)
        return _active_unit(
            git_work.work,
            unit=unit,
            main_pid=4242,
        )

    monkeypatch.setattr(deployment, "read_unit_state", unit_reader)
    monkeypatch.setattr(
        deployment, "read_process_cwd", lambda _pid: (str(git_work.work), "")
    )
    monkeypatch.setattr(
        deployment, "read_process_cmdline", lambda _pid: _proc_cmdline(git_work.work)
    )
    rc = deployment.main(["--no-fetch"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert seen == ["caretaker-test"]
    assert "matches HEAD" in out


def test_run_command_replaces_non_utf8_output(local_processes):
    rc, out, err = deployment._run_command(list(_NON_UTF8_OUTPUT), timeout=5)
    assert rc == 0
    assert "out" in out and "\ufffd" in out
    assert "err" in err and "\ufffd" in err


def test_non_utf8_repo_path_skips_without_traceback(git_env):
    raw = os.path.join(os.fsencode(git_env), b"bad-\xff")
    os.mkdir(raw)
    bad = Path(os.fsdecode(raw))
    evidence = deployment.collect_static(bad, None, fetch=False)
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.SKIP, line
    assert "is not a git checkout" in line
    line.encode("utf-8")


def test_non_utf8_marker_skips_without_traceback(git_work, tmp_path):
    marker = tmp_path / "bad-marker"
    marker.write_bytes(b"\xff\xfe\n")
    evidence = deployment.collect_static(git_work.work, marker, fetch=False)
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.SKIP, line
    assert "not valid UTF-8" in line


def test_read_process_cmdline_replaces_non_utf8(tmp_path):
    proc = tmp_path / "proc" / "123"
    proc.mkdir(parents=True)
    (proc / "cmdline").write_bytes(b"/srv/bad\xff/bin\x00-m\x00caretaker\x00")
    args, err = deployment.read_process_cmdline(123, proc_root=tmp_path / "proc")
    assert err == ""
    assert args[0].startswith("/srv/bad")
    assert "\ufffd" in args[0]
    assert args == (args[0], "-m", "caretaker")


def test_live_non_utf8_process_cwd_skips_without_traceback(git_env):
    raw = os.path.join(os.fsencode(git_env), b"bad-\xff-live")
    os.mkdir(raw)
    proc_cwd = os.fsdecode(raw)
    unit = _active_unit(Path(proc_cwd))
    evidence = deployment.collect_live(
        "caretaker",
        None,
        fetch=False,
        unit_reader=lambda _unit: unit,
        cwd_reader=lambda _pid: (proc_cwd, ""),
        cmdline_reader=lambda _pid: _proc_cmdline(Path(proc_cwd)),
    )
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.SKIP, line
    assert "is not a git checkout" in line
    line.encode("utf-8")


def test_static_missing_head_evidence_skips_without_traceback():
    status, line = deployment.judge_deployment(
        deployment.DeploymentEvidence(mode="static")
    )
    assert status == deployment.SKIP
    assert line.startswith("SKIP — ")


def test_live_missing_head_evidence_skips(git_work):
    unit = _active_unit(git_work.work)
    evidence = deployment.DeploymentEvidence(
        mode="live",
        unit=unit,
        proc_cwd=str(git_work.work),
        proc_cmdline=_proc_cmdline(git_work.work)[0],
    )
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.SKIP, line
    assert "git state was not read" in line


def test_empty_live_evidence_skips():
    status, line = deployment.judge_deployment(
        deployment.DeploymentEvidence(mode="live")
    )
    assert status == deployment.SKIP
    assert line.startswith("SKIP — ")


def test_exec_start_outside_repo_fails(git_work):
    outside = "/other/checkout/.venv/bin/caretaker"
    unit = _active_unit(
        git_work.work,
        exec_start=(
            f"ExecStart={{ path={outside} ; argv[]={outside} ; "
            "ignore_errors=no ; pid=0 ; code=(null) ; status=0/0 }"
        ),
    )
    evidence = _live_evidence(git_work.work, unit, _proc_cmdline(git_work.work)[0])
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.FAIL, line
    assert "outside repo root" in line and outside in line


def test_proc_cmdline_outside_repo_fails(git_work):
    unit = _active_unit(git_work.work)
    evidence = _live_evidence(
        git_work.work,
        unit,
        ("/other/checkout/.venv/bin/python", "-m", "caretaker"),
    )
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.FAIL, line
    assert "outside repo root" in line


def test_shell_wrapped_entrypoint_skips(git_work):
    wrapper = "/bin/bash"
    unit = _active_unit(
        git_work.work,
        exec_start=(
            f"ExecStart={{ path={wrapper} ; argv[]={wrapper} -c 'cd /tmp && "
            "python -m caretaker' ; ignore_errors=no ; pid=0 ; code=(null) ; status=0/0 }"
        ),
    )
    evidence = _live_evidence(
        git_work.work,
        unit,
        ("/bin/bash", "-c", "cd /tmp && python -m caretaker"),
    )
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.SKIP, line
    assert "shell/wrapper-wrapped" in line
    assert not line.startswith("PASS")


def test_exec_start_unknown_skips(git_work):
    unit = _active_unit(git_work.work, exec_start="")
    evidence = _live_evidence(git_work.work, unit, _proc_cmdline(git_work.work)[0])
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.SKIP, line
    assert "ExecStart unknown" in line


def test_missing_proc_cmdline_skips(git_work):
    unit = _active_unit(git_work.work)
    evidence = deployment.collect_live(
        "caretaker",
        None,
        fetch=False,
        unit_reader=lambda _unit: unit,
        cwd_reader=lambda _pid: (str(git_work.work), ""),
        cmdline_reader=lambda _pid: ((), "permission denied"),
    )
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.SKIP, line
    assert "cmdline unreadable" in line


def test_exec_start_paths_parses_blocks_and_rejects_garbage():
    raw = "ExecStart={ path=/a ; argv[]=/a } { path=/b ; argv[]=/b }"
    paths, error = deployment._exec_start_paths(raw)
    assert paths == ("/a", "/b")
    assert error == ""
    paths, error = deployment._exec_start_paths("ExecStart=garbage")
    assert paths == () and error


def test_non_utf8_proc_cwd_mismatch_prints_fail_line(
    monkeypatch, git_work, tmp_path, capsys
):
    raw = os.path.join(os.fsencode(tmp_path), b"bad-\xff-cwd")
    os.mkdir(raw)
    proc_cwd = os.fsdecode(raw)
    unit = _active_unit(git_work.work)
    monkeypatch.setattr(deployment, "read_unit_state", lambda _unit: unit)
    monkeypatch.setattr(deployment, "read_process_cwd", lambda _pid: (proc_cwd, ""))
    monkeypatch.setattr(
        deployment, "read_process_cmdline", lambda _pid: _proc_cmdline(git_work.work)
    )
    rc = deployment.main(["--no-fetch"])
    out = capsys.readouterr().out
    assert rc == 1, out
    assert out.startswith("FAIL — deployment head: ")
    assert "differs from running process cwd" in out
    assert "\udcff" not in out
    out.encode("utf-8")


def test_non_utf8_unit_name_skips_with_output(monkeypatch, capsys):
    bad_unit = os.fsdecode(b"bad-\xff-unit")

    def unit_reader(unit):
        return deployment.UnitState(unit=unit, error="Unit could not be found.")

    monkeypatch.setattr(deployment, "read_unit_state", unit_reader)
    rc = deployment.main(["--unit", bad_unit, "--no-fetch"])
    out = capsys.readouterr().out
    assert rc == 2, out
    assert out.startswith("SKIP — deployment head: ")
    assert "unresolved" in out
    assert "\udcff" not in out
    out.encode("utf-8")


def test_exec_start_paths_ignores_path_equals_arguments():
    exe = "/srv/example/caretaker/.venv/bin/python"
    raw = (
        f"ExecStart={{ path={exe} ; argv[]={exe} -m caretaker "
        "--config-path=/etc/caretaker.yaml path=/x ; ignore_errors=no ; "
        "pid=0 ; code=(null) ; status=0/0 }"
    )
    paths, error = deployment._exec_start_paths(raw)
    assert paths == (exe,)
    assert error == ""


def test_path_named_argument_still_passes(git_work):
    exe = str(git_work.work / ".venv" / "bin" / "python")
    unit = _active_unit(
        git_work.work,
        exec_start=(
            f"ExecStart={{ path={exe} ; argv[]={exe} -m caretaker "
            "--config-path=/etc/caretaker.yaml ; ignore_errors=no ; pid=0 ; "
            "code=(null) ; status=0/0 }"
        ),
    )
    evidence = _live_evidence(
        git_work.work,
        unit,
        (exe, "-m", "caretaker", "--config-path=/etc/caretaker.yaml"),
    )
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.PASS, line


def test_symlinked_checkout_root_passes(git_work, tmp_path):
    link = tmp_path / "checkout-link"
    link.symlink_to(git_work.work, target_is_directory=True)
    unit = _active_unit(link)
    evidence = deployment.collect_live(
        "caretaker",
        None,
        fetch=False,
        unit_reader=lambda _unit: unit,
        cwd_reader=lambda _pid: (str(git_work.work), ""),
        cmdline_reader=lambda _pid: _proc_cmdline(link),
    )
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.PASS, line
    assert "exec_start" in line


def test_newline_unit_name_verdict_is_one_skip_line(monkeypatch, capsys):
    bad_unit = "bad\nunit"

    def unit_reader(unit):
        return deployment.UnitState(unit=unit, error="Unit could not be found.")

    monkeypatch.setattr(deployment, "read_unit_state", unit_reader)
    rc = deployment.main(["--unit", bad_unit, "--no-fetch"])
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert rc == 2, captured.out
    assert len(lines) == 1
    assert lines[0].startswith("SKIP — deployment head: ")
    assert "bad unit" in lines[0]
    assert captured.err == ""


def test_newline_proc_cwd_mismatch_verdict_is_one_fail_line(
    monkeypatch, git_work, tmp_path, capsys
):
    bad_cwd = tmp_path / "bad\ncwd"
    bad_cwd.mkdir()
    unit = _active_unit(git_work.work)
    monkeypatch.setattr(deployment, "read_unit_state", lambda _unit: unit)
    monkeypatch.setattr(deployment, "read_process_cwd", lambda _pid: (str(bad_cwd), ""))
    monkeypatch.setattr(
        deployment, "read_process_cmdline", lambda _pid: _proc_cmdline(git_work.work)
    )
    rc = deployment.main(["--no-fetch"])
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert rc == 1, captured.out
    assert len(lines) == 1
    assert lines[0].startswith("FAIL — deployment head: ")
    assert "differs from running process cwd" in lines[0]
    assert "bad cwd" in lines[0]
    assert captured.err == ""


def test_fetch_failure_with_stale_different_origin_main_skips(git_work, tmp_path, capsys):
    _commit(git_work.seed, "print('v2')\n", "second")
    _git(["push", "-q", "origin", "main"], git_work.seed)
    _git(["fetch", "-q", "origin"], git_work.work)
    stale = deployment.read_head_state(repo=git_work.work, fetch=False)
    assert stale.origin_main and stale.origin_main != stale.head
    _git(["remote", "set-url", "origin", str(tmp_path / "missing.git")], git_work.work)
    rc = deployment.main(["--repo", str(git_work.work)])
    captured = capsys.readouterr()
    assert rc == 2, captured.out
    assert captured.out.startswith(
        "SKIP — deployment head (static tree check; running process not inspected):"
    )
    assert "origin/main unknown" in captured.out
    assert "could not be fetched" in captured.out
    assert not captured.out.startswith("FAIL")


def test_non_git_with_marker_reports_head_unknown(git_env, tmp_path):
    plain = tmp_path / "not-a-repo"
    plain.mkdir()
    marker = _write_marker(tmp_path, "a" * 40)
    evidence = deployment.collect_static(plain, marker, fetch=False)
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.SKIP, line
    assert "(HEAD unknown)" in line
    assert "(MISMATCH)" not in line


def test_unborn_head_with_marker_reports_head_unknown(git_env, tmp_path):
    unborn = tmp_path / "unborn"
    unborn.mkdir()
    _git(["-c", "init.defaultBranch=main", "init", "-q"], unborn)
    marker = _write_marker(tmp_path, "b" * 40)
    evidence = deployment.collect_static(unborn, marker, fetch=False)
    assert evidence.head.is_repo and evidence.head.head == ""
    status, line = deployment.judge_deployment(evidence)
    assert status == deployment.SKIP, line
    assert "(HEAD unknown)" in line
    assert "(MISMATCH)" not in line


def test_unresolved_unit_with_marker_reports_head_unknown(monkeypatch, tmp_path, capsys):
    marker = _write_marker(tmp_path, "c" * 40)

    def unit_reader(unit):
        return deployment.UnitState(unit=unit, error="Unit could not be found.")

    monkeypatch.setattr(deployment, "read_unit_state", unit_reader)
    rc = deployment.main(["--marker", str(marker), "--no-fetch"])
    captured = capsys.readouterr()
    assert rc == 2, captured.out
    assert captured.out.startswith("SKIP — deployment head: ")
    assert "(HEAD unknown)" in captured.out
    assert "(MISMATCH)" not in captured.out
