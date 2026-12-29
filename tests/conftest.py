"""Ordinary pytest runs never contact production or launch host processes."""

import os
import signal
import subprocess
from contextlib import ExitStack
from unittest.mock import AsyncMock

import pytest

from io_guard import IOGuard

# Capture only for the explicitly opted-in external parity bridge below.
_REAL_POPEN = subprocess.Popen
_REAL_KILL = os.kill


def pytest_addoption(parser):
    parser.addoption(
        "--run-guardian-parity", action="store_true", default=False,
        help="Run the external Guardian parity subprocess (not covered by the unit I/O sandbox)",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: explicitly opted-in external integration")
    config.addinivalue_line("markers", "guardian_parity: external Guardian args parity bridge")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-guardian-parity"):
        for item in items:
            if item.get_closest_marker("guardian_parity"):
                item.add_marker(pytest.mark.skip(reason="Requires explicit --run-guardian-parity"))


@pytest.fixture
def guardian_parity_bridge(request, monkeypatch, io_guard):
    """One exact bridge invocation; all other parent I/O stays guarded."""
    if not request.config.getoption("--run-guardian-parity"):
        pytest.skip("Requires explicit --run-guardian-parity")
    from test_phase_a import _GUARDIAN_BRIDGE_SCRIPT, GUARDIAN_ROOT, GUARDIAN_VENV

    used = False

    def run(config_path):
        nonlocal used
        if used:
            io_guard.reject("repeated Guardian parity subprocess", config_path)
        used = True
        argv = [GUARDIAN_VENV, "-c", _GUARDIAN_BRIDGE_SCRIPT]
        env = {**os.environ, "GG_ROOT": GUARDIAN_ROOT, "GG_CFG": str(config_path)}
        child = None

        def popen(args, **kwargs):
            nonlocal child
            expected = {
                "stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
                "text": True, "env": env,
            }
            if child is not None or args != argv or kwargs != expected:
                io_guard.reject("unexpected Guardian parity subprocess", args)
            child = _REAL_POPEN(args, **kwargs)
            return child

        def kill(pid, sig):
            # subprocess.run's timeout cleanup may kill only its own bridge.
            if child is None or pid != child.pid or sig != signal.SIGKILL:
                io_guard.reject("unexpected process signal", (pid, sig))
            return _REAL_KILL(pid, sig)

        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "Popen", popen)
            patch.setattr(os, "kill", kill)
            return subprocess.run(
                argv, capture_output=True, text=True, env=env, timeout=60, check=False,
            )

    return run


@pytest.fixture(autouse=True)
def io_guard(monkeypatch):
    guard = IOGuard()
    guard.install(monkeypatch)
    yield guard
    # Also detect code that caught BaseException or discarded a task exception.
    guard.assert_clean()


@pytest.fixture
def isolated_api_lifespan(monkeypatch):
    """API contract tests do not own Comfy's background poller or llama watchdog."""
    from caretaker import comfy

    monkeypatch.setattr(comfy, "init_async", AsyncMock(return_value=None))
    monkeypatch.setattr(comfy, "shutdown_async", AsyncMock(return_value=None))
    monkeypatch.setenv("CARETAKER_WATCHDOG_ENABLED", "0")


@pytest.fixture(autouse=True)
def no_second_engine(monkeypatch):
    """Unit tests own no Strata engine, and the llama path now asks.

    Engine exclusivity (caretaker#54) makes every llama load probe the Strata
    surface first. Without a standing double that probe would reach the network
    — and the autouse ``io_guard`` fixture fails closed on real I/O, which would
    turn a hermetic lifecycle test into an Unmocked-socket error. The double is
    one engine that is never up: the common case, and the one every test that
    does not care about a second engine wants.

    A test that *does* care installs its own double (``strata._process``,
    ``strata._owns_engine``, ``strata._process_factory``), which overrides this
    one for the duration of that test.
    """
    from caretaker import strata
    from caretaker.manager_strata import StrataServerProcess

    class _NeverReadyEngine(StrataServerProcess):
        """The real adapter's launch spec, with no engine behind it.

        Subclassed rather than replaced so ``build_argv`` stays the production
        pre-flight: a test that pins "the launch spec is refused before anything
        is unloaded" still exercises the real validation. Only the parts that
        would reach the host are neutered — readiness always says no, stopping
        has nothing to stop, and spawning fails loudly instead of leaving the
        sandbox.
        """

        async def health_ok(self, url: str | None = None) -> bool:
            return False

        async def start(self) -> None:
            raise AssertionError(
                "a unit test must not spawn the Strata engine; install a process "
                "double (see tests/test_strata_surface.py)"
            )

        async def stop(self) -> None:
            return None

    monkeypatch.setattr(strata, "_process_factory", lambda profile=None: _NeverReadyEngine())
    monkeypatch.setattr(strata, "_process", None)
    monkeypatch.setattr(strata, "_owns_engine", False)


@pytest.fixture(autouse=True)
def no_vram_probe(monkeypatch):
    """The pre-unload VRAM measurement answers for itself; no test runs ``nvidia-smi``.

    ``strata._unload_llama`` measures the host's free VRAM immediately before it
    unloads llama-server (caretaker#39). The autouse ``io_guard`` fixture fails
    closed on a real subprocess, so without a standing answer every cold-start
    lane would turn into an Unmocked-I/O failure — the same reasoning as
    ``no_second_engine`` above. The default is a plain one-card reading; a test
    that pins the probe itself (its output, its failures, its timeout or its
    cancellation) replaces ``strata._measure_free_vram`` or
    ``asyncio.create_subprocess_exec`` on top of this fixture.
    """
    from caretaker import strata

    async def _measurement() -> dict:
        return {
            "at": "1970-01-01T00:00:00Z",
            "cards": [{"index": 0, "free_mb": 8000}],
            "total_free_mb": 8000,
            "reason": None,
        }

    monkeypatch.setattr(strata, "_measure_free_vram", _measurement)
    # Module state outlives a test; a measurement from the previous one must not
    # be reported as this test's.
    monkeypatch.setattr(strata, "_last_vram_measurement", None)


@pytest.fixture(autouse=True)
def no_basalt_version_probe(monkeypatch):
    """``/basalt/status`` asks the binary for its build; unit tests answer for it.

    ``basalt.status_basalt`` runs ``basalt --version`` (caretaker#80) to report
    which build serves. The autouse ``io_guard`` fails closed on a real
    subprocess, so a status read in a test that owns no process double would
    become an Unmocked-I/O failure — the same reasoning as ``no_second_engine``.
    The default answer is "no version"; a test that pins the probe (its output,
    its failure or its timeout) replaces ``basalt._version_probe`` itself.
    """
    from caretaker import basalt

    async def _no_version(binary, timeout):
        return None

    monkeypatch.setattr(basalt, "_version_probe", _no_version)


@pytest.fixture(autouse=True)
def fresh_app_leases():
    """The app activity lease store is process-wide and in-memory: a test never
    inherits another test's lease (touching one app must not make the next
    monitor test look active)."""
    from caretaker import apps as apps_mod

    apps_mod.reset_activity_leases()
    yield
    apps_mod.reset_activity_leases()


@pytest.fixture(autouse=True)
def isolated_basalt_installation(monkeypatch, tmp_path):
    """No unit test may resolve the basalt defaults against this host's installation.

    The basalt paths derive from ``CARETAKER_BASALT_BIN`` (caretaker#68), so on a host
    where basalt is installed they are *real* paths. A test of another engine's ensure
    reaches them — ``strata`` releases a resident basalt before it starts (caretaker#54)
    and that release probes the configured port — so without this fixture the suite
    would read the host config and open a real socket, and its result would depend on
    which host it ran on. Each test therefore gets a synthetic installation root that
    does not exist: the engine reads as not configured, which is the portable case.

    Tests that pin the defaults themselves (``test_basalt_lifecycle.py``) set
    ``CARETAKER_BASALT_BIN`` on top of this fixture; nothing here overrides them.
    """
    monkeypatch.setenv(
        "CARETAKER_BASALT_BIN", str(tmp_path / "basalt-external" / "bin" / "basalt")
    )
    for name in (
        "CARETAKER_BASALT_CWD",
        "CARETAKER_BASALT_CONFIG",
        "CARETAKER_BASALT_PYTHONPATH",
        "CARETAKER_BASALT_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def allow_test_listener(io_guard):
    """Register a test-created listener until fixture teardown; never whitelist ports."""
    with ExitStack() as stack:
        yield lambda server: stack.enter_context(io_guard.allow_listener(server))
