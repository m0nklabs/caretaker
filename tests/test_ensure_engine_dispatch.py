"""``POST /ensure`` dispatches on a model entry's engine.

Regression for the untyped 500: a ``kind: strata`` entry (or an ``engines``
entry whose default engine is strata) used to reach the llama args builder,
which read ``config["path"]`` and raised ``KeyError: 'path'`` — an HTTP 500,
and on a host without a persisted launch signature only *after* the running
llama-server had already been stopped. The trace on the fixed head is:

    server.py: ensure -> manager_llamacpp.switch_model
        -> _switch_model_locked -> _config_drifted
        -> _compute_launch_signature -> _build_args_string
        -> KeyError: 'path'

Two surfaces, each owning its engine: ``/ensure`` drives llama and refuses a
model that belongs to another engine's surface with a typed 409 that names the
model and ``/strata/ensure``; it never delegates. The invariant is guarded at
the manager too (``switch_model`` refuses before any lifecycle action) and at
the args builder itself, so a future caller cannot re-open the hole.

The llama path is pinned unchanged: a flat llama entry still loads (once), and
a ``name@llama`` id resolves to it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import yaml
from caretaker.manager_llamacpp import (
    Caretaker,
    LlamaLaunchConfigError,
    ModelMismatchError,
    UnsupportedModelEngineError,
)
from caretaker.server import app, init
from fastapi.testclient import TestClient

from test_phase_a import (
    SLOTS,
    FakeServerProcess,
    _make_manager,
    _stub_lifecycle_io,
    _stub_props_ok,
)

AUTH_HEADER = {"Authorization": "Bearer test-secret"}
NAME = "qwen4-35b-a3b"
LLAMA_PATH = "/home/flip/models/qwen4/qwen4-35b-a3b-Q4_K_M.gguf"
STRATA_DATA_DIR = "/srv/strata/models/qwen4"

FLAT_LLAMA: dict[str, Any] = {"path": LLAMA_PATH, "context": 32768}
FLAT_STRATA: dict[str, Any] = {
    "kind": "strata",
    "engine": "strata",
    "strata": {"data_dir": STRATA_DATA_DIR},
}
ENGINES_STRATA_DEFAULT: dict[str, Any] = {
    "default_engine": "strata",
    "engines": {
        "llama": {"path": LLAMA_PATH},
        "strata": {"engine": "strata", "strata": {"data_dir": STRATA_DATA_DIR}},
    },
}
ENGINES_LLAMA_DEFAULT: dict[str, Any] = {
    **ENGINES_STRATA_DEFAULT,
    "default_engine": "llama",
}
STRATA_TARGETS = pytest.mark.parametrize(
    "entry",
    [FLAT_STRATA, ENGINES_STRATA_DEFAULT],
    ids=["flat-kind-strata", "engines-strata-default"],
)


# --------------------------------------------------------------------- fixtures
@pytest.fixture
def isolated_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep deployment-file writes and env-dependent paths in the tmp dir."""
    monkeypatch.setenv("CARETAKER_LLAMA_SLOTS_DIR", SLOTS)
    monkeypatch.setenv("CARETAKER_SERVER_URL", "http://127.0.0.1:11440")
    import caretaker.manager_llamacpp as manager_mod

    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_ARGS_FILE", tmp_path / "current_model.args")
    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_ENV_FILE", tmp_path / "current_model.env")
    monkeypatch.setattr(manager_mod, "CURRENT_MODEL_SIG_FILE", tmp_path / "current_model.sig")


@pytest.fixture
def injection_reset(monkeypatch: pytest.MonkeyPatch, isolated_api_lifespan) -> None:
    """Configure the control key and reset the server singleton after each test."""
    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    yield
    init(None)


def _manager(
    tmp_path: Path,
    models: dict[str, Any],
    process: FakeServerProcess | None = None,
    *,
    aliases: dict[str, str] | None = None,
) -> tuple[Caretaker, FakeServerProcess]:
    """A fake-backed manager whose first switch is a real (fresh) load."""
    proc = process or FakeServerProcess()
    if aliases:
        cfg = tmp_path / "models.local.settings.yaml"
        cfg.write_text(
            yaml.safe_dump({"models": models, "aliases": aliases}), encoding="utf-8"
        )
        mgr = Caretaker(
            config_path=str(cfg),
            server_process=proc,
            health_polls=3,
            health_interval=0.0,
        )
        _stub_props_ok(mgr)
        _stub_lifecycle_io(mgr)
    else:
        mgr = _make_manager(
            tmp_path,
            process=proc,
            models=models,
            health_polls=3,
            health_interval=0.0,
        )
    mgr.current_model = None
    return mgr, proc


def _post_ensure(model: str) -> Any:
    with TestClient(app) as client:
        return client.post("/ensure", json={"model": model}, headers=AUTH_HEADER)


# ------------------------------------------------- /ensure refuses strata models
@STRATA_TARGETS
def test_api_ensure_refuses_a_strata_model_with_a_typed_409(
    entry: dict[str, Any],
    tmp_path: Path,
    isolated_paths: None,
    injection_reset: None,
) -> None:
    """The refusal names the model, the engine and the surface that serves it.

    ``process.events`` is the engine-action assertion: on the old head this
    request either died in the args builder (500) or, without a persisted
    signature, stopped the backend before dying. A refusal must attempt no
    llama lifecycle action at all.
    """
    mgr, process = _manager(tmp_path, {NAME: entry})
    init(mgr)

    resp = _post_ensure(NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == "model_engine_not_served"
    assert body["model"] == NAME
    assert body["engine"] == "strata"
    assert body["serve_route"] == "/strata/ensure"
    assert NAME in body["message"]
    assert "/strata/ensure" in body["message"]
    assert process.events == []
    assert process.stop_calls == 0
    assert mgr.current_model is None


def test_api_ensure_refuses_a_pinned_strata_id(
    tmp_path: Path,
    isolated_paths: None,
    injection_reset: None,
) -> None:
    """``name@strata`` is a strata target even though only /strata/ensure exports it."""
    mgr, process = _manager(tmp_path, {NAME: ENGINES_STRATA_DEFAULT})
    init(mgr)

    resp = _post_ensure(f"{NAME}@strata")

    assert resp.status_code == 409, resp.text
    assert resp.json()["engine"] == "strata"
    assert resp.json()["model"] == NAME
    assert process.events == []


# ------------------------------------------------------- the llama path is intact
def test_api_ensure_still_loads_a_flat_llama_entry(
    tmp_path: Path,
    isolated_paths: None,
    injection_reset: None,
) -> None:
    """An ordinary llama entry behaves exactly as before: one stop, one start."""
    mgr, process = _manager(tmp_path, {NAME: FLAT_LLAMA})
    init(mgr)

    resp = _post_ensure(NAME)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ok"] is True
    assert body["loaded_model"] == NAME
    assert process.events.count("start") == 1
    assert mgr.current_model == NAME


def test_api_ensure_resolves_a_pinned_llama_id_to_its_base_model(
    tmp_path: Path,
    isolated_paths: None,
    injection_reset: None,
) -> None:
    """``name@llama`` (an id the #47 catalog exports) now resolves on /ensure."""
    mgr, process = _manager(tmp_path, {NAME: FLAT_LLAMA})
    init(mgr)

    resp = _post_ensure(f"{NAME}@llama")

    assert resp.status_code == 200, resp.text
    assert resp.json()["loaded_model"] == NAME
    assert process.events.count("start") == 1


def test_api_ensure_resolves_an_alias_after_the_lifecycle_lock_reload(
    tmp_path: Path,
    isolated_paths: None,
    injection_reset: None,
) -> None:
    """A retargeted alias must load the new target, not the route's snapshot.

    ``switch_model`` hot-reloads the catalog under the lifecycle lock. If the
    route resolved the alias first and passed the canonical name, a retarget
    that landed while the request waited would be invisible: the old target is
    still configured, so the backend would load it and answer 200. Passing the
    caller's id unchanged makes resolution happen against the post-reload
    catalog.
    """
    old = "old-llama"
    new = "new-llama-model"  # different length: a distinct config signature
    models = {
        old: {"path": "/home/flip/models/old.gguf"},
        new: {"path": "/home/flip/models/new.gguf"},
    }
    cfg = tmp_path / "models.local.settings.yaml"
    cfg.write_text(
        yaml.safe_dump({"models": models, "aliases": {"fast": old}}), encoding="utf-8"
    )
    process = FakeServerProcess()
    mgr = Caretaker(
        config_path=str(cfg), server_process=process, health_polls=3, health_interval=0.0
    )
    _stub_props_ok(mgr)
    _stub_lifecycle_io(mgr)
    mgr.current_model = None
    init(mgr)

    # The manager still holds the old snapshot when the request starts; the
    # file is what switch_model will read under its lock.
    cfg.write_text(
        yaml.safe_dump({"models": models, "aliases": {"fast": new}}), encoding="utf-8"
    )

    resp = _post_ensure("fast")

    assert resp.status_code == 200, resp.text
    assert resp.json()["loaded_model"] == new
    assert process.events.count("start") == 1


def test_api_ensure_launches_the_llama_variant_of_an_engines_entry(
    tmp_path: Path,
    isolated_paths: None,
    injection_reset: None,
) -> None:
    """An ``engines`` entry that declares a llama variant IS launchable here (#69).

    Before this, the surface read the ENTRY — which has no llama ``path`` — and refused
    a variant it could have launched, so ``<model>@llama`` could never exist for a model
    that also serves strata. The args must come from the variant.
    """
    mgr, process = _manager(tmp_path, {NAME: ENGINES_LLAMA_DEFAULT})
    init(mgr)
    # The fake backend answers no /props; the identity check is not what this test is
    # about. It gets its own coverage in test_phase_a/test_manager*.
    mgr._verify_loaded_model = AsyncMock(return_value=LLAMA_PATH)

    resp = _post_ensure(NAME)

    assert resp.status_code == 200, resp.text
    assert process.events, "the llama engine was not started"
    assert LLAMA_PATH in mgr._build_args_string(mgr.build_runtime_config(NAME))[0]


async def test_the_identity_check_verifies_against_the_variant_path(
    tmp_path: Path,
    isolated_paths: None,
) -> None:
    """The real `/props` verifier must accept a backend serving the variant's GGUF.

    The launch tests mock this check, so without this one the variant-path change in
    ``_verify_loaded_model`` could be reverted unnoticed: the expected path would come
    from the entry (empty for an `engines` entry), and every successful launch would be
    rejected as a mismatch after the model was already running.
    """
    variant_entry = {
        "default_engine": "strata",
        "engines": {
            "strata": {"engine": "strata", "strata": {"data_dir": STRATA_DATA_DIR}},
            "llama": {"path": LLAMA_PATH},
        },
    }
    mgr, _process = _manager(tmp_path, {NAME: variant_entry})
    mgr._fetch_props = AsyncMock(return_value={"model_path": LLAMA_PATH})

    assert await mgr._verify_loaded_model(NAME) == LLAMA_PATH


async def test_the_identity_check_still_rejects_a_different_backend_model(
    tmp_path: Path,
    isolated_paths: None,
) -> None:
    """A backend serving another GGUF is still a mismatch — the check did not go soft."""
    variant_entry = {
        "default_engine": "strata",
        "engines": {
            "strata": {"engine": "strata", "strata": {"data_dir": STRATA_DATA_DIR}},
            "llama": {"path": LLAMA_PATH},
        },
    }
    mgr, _process = _manager(tmp_path, {NAME: variant_entry})
    mgr._fetch_props = AsyncMock(return_value={"model_path": "/home/flip/models/other.gguf"})

    with pytest.raises(ModelMismatchError):
        await mgr._verify_loaded_model(NAME)


def test_the_llama_variant_args_carry_the_profiles_load_critical_flags(
    tmp_path: Path,
    isolated_paths: None,
) -> None:
    """The variant's ``extra_args`` reach llama-server verbatim, ``--cpu-moe`` included.

    The qwen4 llama profile only fits the cards because ``--cpu-moe`` keeps the experts
    on the CPU and ``-ot per_layer_token_embd=`` keeps the PLE table out of VRAM. If this
    surface normalised or filtered them, the load would OOM and look like a bad profile
    instead of a dropped flag (the engine tuner's warning, 2026-12-10).
    """
    variant_entry = {
        "default_engine": "strata",
        "engines": {
            "strata": {"engine": "strata", "strata": {"data_dir": STRATA_DATA_DIR}},
            "llama": {
                "path": LLAMA_PATH,
                "context": 262144,
                "ngl": 99,
                "kv_type": "q8_0",
                "extra_args": "-b 4096 -ub 1024 --cpu-moe --moe-cache-mib 9000 --jinja "
                "-fa on --load-mode mmap --lazy-mode on -ot per_layer_token_embd=",
            },
        },
    }
    mgr, _process = _manager(tmp_path, {NAME: variant_entry})

    args, _env = mgr._build_args_string(mgr.build_runtime_config(NAME))

    assert "--cpu-moe" in args
    assert "-ot per_layer_token_embd=" in args, "the trailing '=' is part of the flag"
    assert LLAMA_PATH in args


def test_api_ensure_refuses_an_engines_entry_without_a_llama_variant(
    tmp_path: Path,
    isolated_paths: None,
    injection_reset: None,
) -> None:
    """A strata-only ``engines`` entry must still never reach the llama args builder."""
    strata_only = {
        "default_engine": "strata",
        "engines": {"strata": {"engine": "strata", "strata": {"data_dir": STRATA_DATA_DIR}}},
    }
    mgr, process = _manager(tmp_path, {NAME: strata_only})
    init(mgr)

    resp = _post_ensure(NAME)

    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["error"] == "model_engine_not_served"
    assert body["engine"] == "strata"
    assert process.events == []


# ------------------------------------------------ manager-level invariant guards
@STRATA_TARGETS
async def test_switch_model_refuses_a_strata_entry_before_any_engine_action(
    entry: dict[str, Any],
    tmp_path: Path,
    isolated_paths: None,
) -> None:
    """The guard is not route-only: a direct switch cannot reach the args builder."""
    mgr, process = _manager(tmp_path, {NAME: entry})

    with pytest.raises(UnsupportedModelEngineError) as excinfo:
        await mgr.switch_model(NAME)

    assert excinfo.value.model == NAME
    assert excinfo.value.engine == "strata"
    assert excinfo.value.serve_route == "/strata/ensure"
    assert process.events == []
    assert mgr.current_model is None


async def test_switch_model_accepts_an_engines_entry_that_declares_llama(
    tmp_path: Path,
    isolated_paths: None,
) -> None:
    """The switch builds llama args from the variant instead of refusing (#69)."""
    mgr, process = _manager(tmp_path, {NAME: ENGINES_LLAMA_DEFAULT})
    mgr._verify_loaded_model = AsyncMock(return_value=LLAMA_PATH)

    await mgr.switch_model(NAME)

    assert process.events, "the llama engine was not started"
    assert LLAMA_PATH in mgr._build_args_string(mgr.build_runtime_config(NAME))[0]


async def test_switch_model_still_refuses_an_engines_entry_without_llama(
    tmp_path: Path,
    isolated_paths: None,
) -> None:
    """A strata-only entry never reaches the args builder, and stops nothing first."""
    strata_only = {
        "default_engine": "strata",
        "engines": {"strata": {"engine": "strata", "strata": {"data_dir": STRATA_DATA_DIR}}},
    }
    mgr, process = _manager(tmp_path, {NAME: strata_only})

    with pytest.raises(UnsupportedModelEngineError) as excinfo:
        await mgr.switch_model(NAME)

    assert excinfo.value.model == NAME
    assert process.events == []


def test_build_args_string_refuses_a_config_without_path(
    tmp_path: Path,
    isolated_paths: None,
) -> None:
    """The class-level invariant: the builder itself never invents a launch."""
    mgr, _process = _manager(tmp_path, {NAME: FLAT_LLAMA})

    with pytest.raises(LlamaLaunchConfigError) as excinfo:
        mgr._build_args_string({"kind": "strata", "engine": "strata"})

    assert "'path'" in str(excinfo.value)


def test_launch_signature_and_drift_never_build_strata_args(
    tmp_path: Path,
    isolated_paths: None,
) -> None:
    """health()/check_drift() answer "needs reload", never a KeyError."""
    mgr, _process = _manager(tmp_path, {NAME: FLAT_STRATA})
    mgr.current_model = NAME
    mgr.is_unloaded = False

    assert mgr._compute_launch_signature(NAME, enable_vision=None) is None
    assert mgr.check_drift(NAME) is True
    status = mgr.health()
    assert status["needs_reload"] is True
    assert status["loaded_model"] == NAME


def test_resolve_model_target_uses_the_catalog_default_and_aliases(
    tmp_path: Path,
    isolated_paths: None,
) -> None:
    """The dispatch reuses #46's resolution: kind, default_engine and aliases."""
    mgr, _process = _manager(
        tmp_path,
        {
            "flat-llama": FLAT_LLAMA,
            "flat-strata": FLAT_STRATA,
            "two-engines": ENGINES_STRATA_DEFAULT,
        },
        aliases={"fast": "two-engines", "tiny": "flat-llama"},
    )

    assert mgr.resolve_model_target("flat-llama") == ("flat-llama", "llama")
    assert mgr.resolve_model_target("flat-strata") == ("flat-strata", "strata")
    assert mgr.resolve_model_target("two-engines") == ("two-engines", "strata")
    assert mgr.resolve_model_target("two-engines@llama") == ("two-engines", "llama")
    assert mgr.resolve_model_target("fast") == ("two-engines", "strata")
    assert mgr.resolve_model_target("tiny@llama") == ("flat-llama", "llama")