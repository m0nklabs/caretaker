"""Issue #30 — the launcher creates ``--slot-save-path``, and failures are typed.

Two defects, both reproduced on the fresh aikvm3 guest before either fix:

1. ``scripts/start_llama.sh`` resolved a slots directory and interpolated it
   into ``--slot-save-path``, but never created it. The first ``/ensure`` on a
   host without ``~/llama_slots`` therefore died during llama-server's argument
   parsing::

       llama-server: error while handling argument "--slot-save-path":
                     not a directory: /home/flip/llama_slots
       llama-server.service: Main process exited, code=exited, status=1/FAILURE

   Caretaker could only answer ``503 model_load_failed`` with ``"Unknown error
   (no recognizable error pattern in logs)"`` — the cause existed in journald,
   not in the control API. Both the argument error and the launcher's own
   ``ERROR:`` lines must reach the caller.

2. The binary "fallback" re-assigned the value that had just failed (in the
   normal configuration ``LLAMA_SERVER_BINARY`` *is* the default binary) and
   then exec'd it anyway, claiming a recovery it never performed.

The launcher owns the directory — see the OWNER comment in the script and the
counterpart note in ``caretaker/paths.py``. These tests run that real script
(never a re-implementation of it) under the I/O guard's scoped permission, and
pin the caretaker side that has to surface its lines.
"""

from __future__ import annotations

import os
import shlex
import signal
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from caretaker.manager_llamacpp import CrashRecord, ModelLoadError, SystemdServerProcess
from caretaker.server import app, init

from test_phase_a import FakeServerProcess, _make_manager

REPO_ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = REPO_ROOT / "scripts" / "start_llama.sh"
AUTH = {"Authorization": "Bearer test-secret"}

# POSIX-only module: the launcher is a bash script, and the permission negative
# case needs POSIX mode bits. Skip at import (not via a decorator) so a Windows
# collection cannot trip over os.geteuid, which does not exist there.
if os.name != "posix" or not os.access("/bin/bash", os.X_OK):
    pytest.skip(
        "POSIX-only: the launcher is a bash script and needs POSIX permissions",
        allow_module_level=True,
    )

# Captured before the autouse I/O guard replaces them (same pattern as the
# Guardian parity bridge in conftest.py).
_REAL_POPEN = subprocess.Popen
_REAL_KILL = os.kill
_REAL_POSIX_SPAWN = getattr(os, "posix_spawn", None)
_REAL_POSIX_SPAWNP = getattr(os, "posix_spawnp", None)


# --------------------------------------------------------------------------- helpers
def _base_env(tmp_path: Path) -> dict[str, str]:
    """A minimal, deterministic child environment — nothing inherited.

    ``LC_ALL=C`` keeps ``mkdir``'s diagnostics in the English form the launcher
    classifies, which is also systemd's default locale in production. An
    explicit ``CARETAKER_CONFIG_DIR`` keeps the repository's own committed
    deployment files out of the run; ``CARETAKER_ROOT``/``MODELS_DIR``/
    ``LLAMA_CPP_OFFICIAL_ROOT`` point at tmp so no host path is touched.
    """
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LC_ALL": "C",
        "HOME": str(tmp_path / "home"),
        "CARETAKER_ROOT": str(tmp_path / "root"),
        "CARETAKER_CONFIG_DIR": str(tmp_path / "config"),
        "LLAMA_CPP_OFFICIAL_ROOT": str(tmp_path / "llama_cpp_official"),
        "MODELS_DIR": str(tmp_path / "models"),
    }


def _write_stub_binary(path: Path, argv_file: Path) -> Path:
    """An executable stand-in for llama-server that records its argv.

    It also asserts, **at exec time**, that the ``--slot-save-path`` directory
    already exists — the same check llama-server performs during argument
    parsing. Without that, a launcher that created the directory *after*
    starting the binary would still pass a "does the dir exist afterwards?"
    assertion.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/bin/bash\n"
        f'printf "%s\\n" "$@" > {shlex.quote(str(argv_file))}\n'
        'slots=""\n'
        "while [ $# -gt 0 ]; do\n"
        '    if [ "$1" = "--slot-save-path" ]; then\n'
        '        [ $# -ge 2 ] && slots="$2"\n'
        "        shift\n"
        "    else\n"
        '        case "$1" in\n'
        '            --slot-save-path=*) slots="${1#--slot-save-path=}" ;;\n'
        "        esac\n"
        "    fi\n"
        "    shift\n"
        "done\n"
        'if [ -n "$slots" ] && [ ! -d "$slots" ]; then\n'
        '    printf "stub: slots directory missing at exec time: %s\\n" "$slots" >&2\n'
        "    exit 9\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def _argv_of(argv_file: Path) -> list[str]:
    return argv_file.read_text(encoding="utf-8").splitlines()


@pytest.fixture
def run_launcher(io_guard, monkeypatch: pytest.MonkeyPatch):
    """Run the real launcher — the only subprocess this module may spawn.

    Scope is exactly ``/bin/bash <repo>/scripts/start_llama.sh`` with the
    caller's explicit env dict: no shell, no inherited production environment,
    no other argv. The autouse I/O guard forbids every other spawn, so a unit
    test cannot quietly start a backend or hit a live service.
    """
    argv = ["/bin/bash", str(LAUNCHER)]

    def run(env: dict[str, str], timeout: float = 60.0) -> subprocess.CompletedProcess:
        children: list[subprocess.Popen] = []

        def _popen(args, **kwargs):
            if list(args) != argv:
                io_guard.reject("unexpected launcher subprocess", args)
            if kwargs.get("env") is not env or kwargs.get("shell"):
                io_guard.reject("launcher subprocess must use its explicit env", kwargs)
            child = _REAL_POPEN(args, **kwargs)
            children.append(child)
            return child

        def _kill(pid, sig):
            if not any(child.pid == pid for child in children) or sig not in (
                signal.SIGKILL,
                signal.SIGTERM,
            ):
                io_guard.reject("unexpected process signal", (pid, sig))
            return _REAL_KILL(pid, sig)

        # Python 3.14 spawns short-lived commands with posix_spawn() instead of
        # fork/exec, so the Popen patch alone does not cover this platform. Same
        # pinning: only this script, only this argv, only this environment.
        def _spawn(executable, spawn_argv, spawn_env, **kwargs):
            if list(spawn_argv) != argv or executable != argv[0] or spawn_env != env:
                io_guard.reject(
                    "unexpected posix_spawn", (executable, list(spawn_argv), kwargs)
                )
            return _REAL_POSIX_SPAWN(executable, spawn_argv, spawn_env, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "Popen", _popen)
            patch.setattr(os, "kill", _kill)
            if _REAL_POSIX_SPAWN is not None:
                patch.setattr(os, "posix_spawn", _spawn)
                patch.setattr(os, "posix_spawnp", _spawn)
            return subprocess.run(
                argv, env=env, capture_output=True, text=True, timeout=timeout, check=False
            )

    return run


@pytest.fixture
def slots_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Per-test deployment paths; returns the slots dir the manager resolves."""
    slots = tmp_path / "slots"
    monkeypatch.setenv("CARETAKER_LLAMA_SLOTS_DIR", str(slots))
    monkeypatch.setenv("CARETAKER_SERVER_URL", "http://127.0.0.1:11440")
    import caretaker.manager_llamacpp as manager_mod

    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_ARGS_FILE", tmp_path / "current_model.args")
    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_ENV_FILE", tmp_path / "current_model.env")
    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_SIG_FILE", tmp_path / "current_model.sig")
    return slots


class _LauncherProcess(FakeServerProcess):
    """Fake ``ServerProcess`` whose ``start`` runs the REAL launcher.

    This is how ``/ensure`` can be exercised end-to-end without a llama-server:
    the manager writes ``current_model.args``, the launcher reads it, creates
    the slots directory and execs the stub binary.
    """

    def __init__(self, runner, env: dict[str, str]) -> None:
        super().__init__()
        self._runner = runner
        self._env = env
        self.launcher_result: subprocess.CompletedProcess | None = None

    async def start(self) -> None:
        self.events.append("start")
        self.launcher_result = self._runner(self._env)
        if self.launcher_result.returncode != 0:
            raise RuntimeError(
                f"launcher exited {self.launcher_result.returncode}: "
                f"{self.launcher_result.stderr.strip()}"
            )


class _StartFailingProcess(FakeServerProcess):
    """A backend whose launcher dies during start (systemd reports the failure)."""

    def __init__(self, journal_lines: list[str]) -> None:
        super().__init__(health_ok=False)
        self._journal = journal_lines

    async def start(self) -> None:
        self.events.append("start")
        raise RuntimeError(
            "systemctl start llama-server failed (rc=1): "
            "Job for llama-server.service failed because the control process exited with error"
        )

    async def crash_error(self) -> str:
        return SystemdServerProcess._extract_crash_error_from_lines(self._journal)


# ------------------------------------------------------- the slots directory
def test_launcher_creates_a_missing_slots_dir_from_the_env_override(
    tmp_path: Path, run_launcher
) -> None:
    """``CARETAKER_LLAMA_SLOTS_DIR`` wins, exists before llama-server runs."""
    slots = tmp_path / "slots" / "nested"
    argv_file = tmp_path / "argv.txt"
    stub = _write_stub_binary(tmp_path / "bin" / "llama-server", argv_file)
    env = {
        **_base_env(tmp_path),
        "CARETAKER_LLAMA_SLOTS_DIR": str(slots),
        "LLAMA_SERVER_BINARY": str(stub),
    }

    result = run_launcher(env)

    assert result.returncode == 0, result.stderr
    assert slots.is_dir(), "the launcher must create the --slot-save-path directory"
    argv = _argv_of(argv_file)
    assert argv[argv.index("--slot-save-path") + 1] == str(slots)


def test_launcher_creates_the_code_default_slots_dir_when_no_env_is_set(
    tmp_path: Path, run_launcher
) -> None:
    """No env override → the ``~/llama_slots`` default is created too."""
    slots = tmp_path / "home" / "llama_slots"
    argv_file = tmp_path / "argv.txt"
    stub = _write_stub_binary(tmp_path / "bin" / "llama-server", argv_file)
    env = {**_base_env(tmp_path), "LLAMA_SERVER_BINARY": str(stub)}

    result = run_launcher(env)

    assert result.returncode == 0, result.stderr
    assert slots.is_dir()
    argv = _argv_of(argv_file)
    assert argv[argv.index("--slot-save-path") + 1] == str(slots)


def test_launcher_creates_the_slots_dir_named_in_the_args_file(
    tmp_path: Path, run_launcher
) -> None:
    """The caretaker-written ``--slot-save-path`` is what llama-server receives.

    ``caretaker.service`` and ``llama-server.service`` have separate
    environments: if the two resolutions diverge, the directory that must exist
    is the one on llama-server's command line, not this script's own default.
    """
    from_args = tmp_path / "from-args"
    from_env = tmp_path / "from-env"
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "current_model.args").write_text(
        f"-m {tmp_path / 'model.gguf'} --slot-save-path {from_args}\n", encoding="utf-8"
    )
    argv_file = tmp_path / "argv.txt"
    stub = _write_stub_binary(tmp_path / "bin" / "llama-server", argv_file)
    env = {
        **_base_env(tmp_path),
        "CARETAKER_LLAMA_SLOTS_DIR": str(from_env),
        "LLAMA_SERVER_BINARY": str(stub),
    }

    result = run_launcher(env)

    assert result.returncode == 0, result.stderr
    assert from_args.is_dir(), "the directory on llama-server's command line must be created"
    assert not from_env.exists(), "the launcher must not create a path llama-server never sees"
    argv = _argv_of(argv_file)
    assert argv[argv.index("--slot-save-path") + 1] == str(from_args)


def test_launcher_creates_the_slots_dir_from_a_tab_separated_args_file(
    tmp_path: Path, run_launcher
) -> None:
    """The helper must tokenise ARGS the way the unquoted ``$ARGS`` exec does.

    A tab between flag and value still reaches llama-server as two argv tokens;
    a space-only match would create the launcher's fallback directory while
    llama-server was told a different path — the very failure this issue is
    about, in a different separator.
    """
    from_args = tmp_path / "from-args-tab"
    from_env = tmp_path / "from-env-tab"
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "current_model.args").write_text(
        f"-m {tmp_path / 'model.gguf'} --slot-save-path\t{from_args}\n", encoding="utf-8"
    )
    argv_file = tmp_path / "argv.txt"
    stub = _write_stub_binary(tmp_path / "bin" / "llama-server", argv_file)
    env = {
        **_base_env(tmp_path),
        "CARETAKER_LLAMA_SLOTS_DIR": str(from_env),
        "LLAMA_SERVER_BINARY": str(stub),
    }

    result = run_launcher(env)

    assert result.returncode == 0, result.stderr
    assert from_args.is_dir()
    assert not from_env.exists()
    argv = _argv_of(argv_file)
    assert argv[argv.index("--slot-save-path") + 1] == str(from_args)


def test_launcher_creates_the_slots_dir_from_a_newline_separated_args_file(
    tmp_path: Path, run_launcher
) -> None:
    """A newline before the flag must not fall back to a different directory.

    ``read`` stops at the first newline, so the launcher used to hand BOTH the
    helper and ``llama-server`` only the first line: the requested
    ``--slot-save-path`` never reached the server, and the pre-flight guard
    created its fallback directory instead — a fresh host then started
    llama-server against a path it was never told about. Reading the whole file
    and tokenising it the way the unquoted ``$BINARY $ARGS`` expansion splits
    (default IFS, newline included) keeps both sides on the same path.
    """
    from_args = tmp_path / "from-args-newline"
    from_env = tmp_path / "from-env-newline"
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "current_model.args").write_text(
        f"-m {tmp_path / 'model.gguf'}\n--slot-save-path {from_args}\n", encoding="utf-8"
    )
    argv_file = tmp_path / "argv.txt"
    stub = _write_stub_binary(tmp_path / "bin" / "llama-server", argv_file)
    env = {
        **_base_env(tmp_path),
        "CARETAKER_LLAMA_SLOTS_DIR": str(from_env),
        "LLAMA_SERVER_BINARY": str(stub),
    }

    result = run_launcher(env)

    assert result.returncode == 0, result.stderr
    assert from_args.is_dir(), "the path on llama-server's own command line must be created"
    assert not from_env.exists(), "the launcher must not create a path llama-server never sees"
    argv = _argv_of(argv_file)
    assert argv[argv.index("--slot-save-path") + 1] == str(from_args)


def test_launcher_refuses_a_slots_path_that_is_a_file(tmp_path: Path, run_launcher) -> None:
    """Uncreatable path → non-zero exit naming the path and the reason."""
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory", encoding="utf-8")
    argv_file = tmp_path / "argv.txt"
    stub = _write_stub_binary(tmp_path / "bin" / "llama-server", argv_file)
    env = {
        **_base_env(tmp_path),
        "CARETAKER_LLAMA_SLOTS_DIR": str(blocked),
        "LLAMA_SERVER_BINARY": str(stub),
    }

    result = run_launcher(env)

    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert str(blocked) in output
    assert "exists but is not a directory" in output
    assert not argv_file.exists(), "llama-server must not be exec'd without a slots dir"


def test_launcher_preflights_nothing_when_the_args_name_no_slots_dir(
    tmp_path: Path, run_launcher
) -> None:
    """An unused slots directory must never decide whether the start succeeds.

    ``--slot-save-path`` is optional: an args file that leaves it out turns
    context slot saving off, and llama-server never resolves
    ``CARETAKER_LLAMA_SLOTS_DIR`` at all. Preflighting that env/default path
    anyway aborted the start over a directory the backend was never told about
    — here the whole start failed because the unused path happens to be a file.
    """
    never_used = tmp_path / "never-used"
    never_used.write_text("not a directory", encoding="utf-8")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "current_model.args").write_text(
        f"-m {tmp_path / 'model.gguf'} -c 4096\n", encoding="utf-8"
    )
    argv_file = tmp_path / "argv.txt"
    stub = _write_stub_binary(tmp_path / "bin" / "llama-server", argv_file)
    env = {
        **_base_env(tmp_path),
        "CARETAKER_LLAMA_SLOTS_DIR": str(never_used),
        "LLAMA_SERVER_BINARY": str(stub),
    }

    result = run_launcher(env)

    assert result.returncode == 0, result.stderr
    argv = _argv_of(argv_file)
    assert "--slot-save-path" not in argv, "the launcher must not add an argument of its own"
    output = (result.stdout + result.stderr).lower()
    assert "slot saving is disabled" in output, "the operator must see that slot saving is off"
    assert "slots directory ready" not in output, "no directory was prepared, so none is 'ready'"
    assert never_used.is_file(), "the unused path must be left exactly as it was"


@pytest.mark.skipif(
    getattr(os, "geteuid", lambda: 1)() == 0, reason="root bypasses directory permissions"
)
def test_launcher_names_a_permission_failure(tmp_path: Path, run_launcher) -> None:
    """Read-only parent → the typed reason says permission denied, with the path."""
    parent = tmp_path / "readonly"
    parent.mkdir()
    parent.chmod(0o500)
    slots = parent / "slots"
    stub = _write_stub_binary(tmp_path / "bin" / "llama-server", tmp_path / "argv.txt")
    env = {
        **_base_env(tmp_path),
        "CARETAKER_LLAMA_SLOTS_DIR": str(slots),
        "LLAMA_SERVER_BINARY": str(stub),
    }
    try:
        result = run_launcher(env)
    finally:
        parent.chmod(0o700)

    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert str(slots) in output
    assert "permission denied" in output


def test_launcher_leaves_an_existing_slots_dir_and_its_mode_alone(
    tmp_path: Path, run_launcher
) -> None:
    """No regression when the directory already exists; permissions unchanged."""
    slots = tmp_path / "slots"
    slots.mkdir()
    slots.chmod(0o750)
    argv_file = tmp_path / "argv.txt"
    stub = _write_stub_binary(tmp_path / "bin" / "llama-server", argv_file)
    env = {
        **_base_env(tmp_path),
        "CARETAKER_LLAMA_SLOTS_DIR": str(slots),
        "LLAMA_SERVER_BINARY": str(stub),
    }

    result = run_launcher(env)

    assert result.returncode == 0, result.stderr
    assert slots.is_dir()
    assert stat.S_IMODE(slots.stat().st_mode) == 0o750
    assert "not writable" not in result.stderr
    argv = _argv_of(argv_file)
    assert argv[argv.index("--slot-save-path") + 1] == str(slots)


# --------------------------------------------------------- the binary fallback
def test_launcher_refuses_an_unrunnable_binary_instead_of_falling_back_to_itself(
    tmp_path: Path, run_launcher
) -> None:
    """The default configuration resolves both names to the SAME path.

    Re-assigning that value and exec'ing it anyway claimed a recovery that did
    not exist; the launcher must fail loudly instead, naming the path.
    """
    expected = tmp_path / "llama_cpp_official" / "build" / "bin" / "llama-server"
    env = {**_base_env(tmp_path), "CARETAKER_LLAMA_SLOTS_DIR": str(tmp_path / "slots")}

    result = run_launcher(env)

    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert str(expected) in output
    assert "does not exist" in output
    assert "falling back" not in output.lower(), "must not claim a fallback it did not perform"


def test_launcher_falls_back_only_to_a_genuinely_different_binary(
    tmp_path: Path, run_launcher
) -> None:
    """A configured binary that fails may fall back to the distinct default."""
    argv_file = tmp_path / "argv.txt"
    _write_stub_binary(tmp_path / "llama_cpp_official" / "build" / "bin" / "llama-server", argv_file)
    env = {
        **_base_env(tmp_path),
        "CARETAKER_LLAMA_SLOTS_DIR": str(tmp_path / "slots"),
        "LLAMA_SERVER_BINARY": str(tmp_path / "configured" / "llama-server"),
    }

    result = run_launcher(env)

    assert result.returncode == 0, result.stderr
    assert "falling back to a different binary" in result.stderr
    assert argv_file.exists(), "the distinct default binary must actually run"


# ------------------------------------------- the cause reaches Caretaker's API
def test_crash_extraction_surfaces_the_llama_server_argument_error() -> None:
    """The exact journal lines from issue #30 are no longer filtered out."""
    lines = [
        (
            "llama-server[1359517]: error while handling argument "
            '"--slot-save-path": not a directory: /home/flip/llama_slots'
        ),
        "llama-server.service: Main process exited, code=exited, status=1/FAILURE",
    ]

    message = SystemdServerProcess._extract_crash_error_from_lines(lines)

    assert "error while handling argument" in message
    assert "/home/flip/llama_slots" in message
    assert "Unknown error" not in message


def test_crash_extraction_keeps_a_prefixed_launcher_reason() -> None:
    """journald's ``process[pid]:`` prefix must not hide the reason line.

    The path-bearing ERROR line matches a keyword; the permission/read-only
    reason line does not, so a prefix-blind check would report the path without
    the reason the operator needs.
    """
    lines = [
        "start_llama.sh[1234]: ERROR: cannot create the llama-server slots directory: /srv/slots",
        (
            "start_llama.sh[1234]: ERROR: permission denied - the launcher user "
            "cannot write the parent directory"
        ),
    ]

    message = SystemdServerProcess._extract_crash_error_from_lines(lines)

    assert "/srv/slots" in message
    assert "permission denied" in message
    assert "Unknown error" not in message


def test_crash_extraction_keeps_an_unprefixed_error_with_a_bracket_in_the_path() -> None:
    """A ``]:`` inside a PATH is not journald's ``process[pid]:`` prefix.

    The launcher's fatal pre-flight lines carry no prefix at all when the stream
    was not journal-prefixed. Splitting on the first ``]:`` anywhere in the line
    mistook ``/opt/x]:y/llama-server`` for a prefix, cut the message start off,
    lost its ``ERROR:`` classification — and this launcher line matches no
    keyword, so the whole cause disappeared into "Unknown error".
    """
    lines = [
        "ERROR: llama-server binary does not exist: /opt/x]:y/llama-server",
        "ERROR: no fallback: the effective binary and the default binary are the same path",
    ]

    message = SystemdServerProcess._extract_crash_error_from_lines(lines)

    assert "/opt/x]:y/llama-server" in message, "the bracketed path must survive verbatim"
    assert "no fallback" in message, "the separate reason line must not be lost"
    assert "Unknown error" not in message


def test_crash_extraction_keeps_a_bracketed_slots_path_and_its_reason() -> None:
    """The slots pre-flight pair keeps both lines when the path contains ``]:``.

    Same defect, on the pair the launcher actually emits for an uncreatable
    slots directory: the path-bearing line must stay classified and the
    filesystem reason that follows it must stay attached.
    """
    lines = [
        "ERROR: cannot create the llama-server slots directory: /tmp/slots]:x/slots",
        "ERROR: read-only filesystem - the path must live on a writable mount",
        "ERROR: refusing to start llama-server without a usable --slot-save-path",
    ]

    message = SystemdServerProcess._extract_crash_error_from_lines(lines)

    assert "/tmp/slots]:x/slots" in message
    assert "read-only filesystem" in message
    assert "refusing to start llama-server" in message
    assert "Unknown error" not in message


def test_launcher_slots_failure_reaches_the_caretaker_error_message(
    tmp_path: Path, run_launcher
) -> None:
    """Real launcher output → the same lines the operator sees from /ensure."""
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory", encoding="utf-8")
    stub = _write_stub_binary(tmp_path / "bin" / "llama-server", tmp_path / "argv.txt")
    result = run_launcher(
        {
            **_base_env(tmp_path),
            "CARETAKER_LLAMA_SLOTS_DIR": str(blocked),
            "LLAMA_SERVER_BINARY": str(stub),
        }
    )
    assert result.returncode != 0

    message = SystemdServerProcess._extract_crash_error_from_lines(
        (result.stdout + result.stderr).splitlines()
    )

    assert str(blocked) in message
    assert "exists but is not a directory" in message
    assert "Unknown error" not in message


async def test_status_last_death_carries_the_argument_error(
    tmp_path: Path, slots_paths: Path
) -> None:
    """``GET /status`` reaches the same cause without journald archaeology.

    An unattended death (watchdog) is published through ``last_death``; its
    ``detail`` is the crash message, so the argument error has to survive the
    extraction there too.
    """
    mgr = _make_manager(tmp_path, process=FakeServerProcess(health_ok=False))
    crash = CrashRecord(
        timestamp="2026-12-06T09:54:04+00:00",
        model="minimal",
        error_message=SystemdServerProcess._extract_crash_error_from_lines(
            [
                (
                    "llama-server[1359517]: error while handling argument "
                    '"--slot-save-path": not a directory: /home/flip/llama_slots'
                ),
            ]
        ),
        exit_code=1,
    )

    mgr._publish_last_death(crash)

    assert "/home/flip/llama_slots" in mgr.health()["last_death"]["detail"]


async def test_switch_model_reports_the_argument_error_as_a_typed_load_failure(
    tmp_path: Path, slots_paths: Path
) -> None:
    """A start that dies during exec must not become an opaque RuntimeError/500."""
    proc = _StartFailingProcess(
        [
            (
                "llama-server[1359517]: error while handling argument "
                '"--slot-save-path": not a directory: /home/flip/llama_slots'
            ),
            "llama-server.service: Main process exited, code=exited, status=1/FAILURE",
        ]
    )
    mgr = _make_manager(tmp_path, process=proc)

    with pytest.raises(ModelLoadError) as excinfo:
        await mgr.switch_model("minimal")

    message = str(excinfo.value)
    assert "not a directory" in message
    assert "/home/flip/llama_slots" in message
    assert "Unknown error" not in message
    assert excinfo.value.crash_record is not None
    assert "/home/flip/llama_slots" in excinfo.value.crash_record.error_message
    assert mgr.last_crash is not None
    assert mgr.current_model is None


async def test_switch_model_falls_back_to_the_start_exception(
    tmp_path: Path, slots_paths: Path
) -> None:
    """No crash-log source at all: the start exception is the answer, not "Unknown"."""
    proc = _StartFailingProcess([])
    mgr = _make_manager(tmp_path, process=proc)

    with pytest.raises(ModelLoadError) as excinfo:
        await mgr.switch_model("minimal")

    message = str(excinfo.value)
    assert "launcher failed (RuntimeError)" in message
    assert "systemctl start llama-server failed" in message
    assert "Unknown error" not in message


def test_ensure_creates_the_missing_slots_dir_and_succeeds(
    tmp_path: Path, slots_paths: Path, run_launcher, isolated_api_lifespan, monkeypatch
) -> None:
    """Acceptance: a non-existent slots dir under tmp must not fail ``/ensure``.

    The manager writes the args file, the real launcher creates the directory
    and execs the stub binary, and the control API answers 200.
    """
    argv_file = tmp_path / "argv.txt"
    stub = _write_stub_binary(tmp_path / "bin" / "llama-server", argv_file)
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    launcher_env = {
        **_base_env(tmp_path),
        # The manager writes current_model.args into tmp_path (see slots_paths).
        "CARETAKER_CONFIG_DIR": str(tmp_path),
        "CARETAKER_LLAMA_SLOTS_DIR": str(slots_paths),
        "LLAMA_SERVER_BINARY": str(stub),
    }
    proc = _LauncherProcess(run_launcher, launcher_env)
    mgr = _make_manager(tmp_path, process=proc)
    init(mgr)
    try:
        response = TestClient(app).post("/ensure", json={"model": "minimal"}, headers=AUTH)
    finally:
        init(None)

    assert response.status_code == 200, response.text
    assert response.json()["ok"] is True
    assert proc.launcher_result is not None and proc.launcher_result.returncode == 0
    assert slots_paths.is_dir(), "/ensure must create the slots directory before starting"
    argv = _argv_of(argv_file)
    assert argv[argv.index("--slot-save-path") + 1] == str(slots_paths)
