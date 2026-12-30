"""Which model a Strata start serves, and where its profile comes from (issue #46).

``/strata/ensure`` used to launch whatever ``CARETAKER_STRATA_PROFILE`` named, so
every model switch meant editing the host's ``.env`` and restarting. The surface
now resolves the model against the caretaker's own catalog, generates that
model's profile through :mod:`caretaker.strata_profile`, and hands the path to
the adapter as its per-start ``profile=`` — the parameter from #43. The env
variable survives as an explicit override, but it is no longer required.

This lane is fake-only and hermetic: no Strata, no socket, no subprocess, no GPU.
The adapter is injected through ``strata._process_factory`` and the manager
through ``server.init``, exactly like ``tests/test_strata_surface.py``; the
autouse ``io_guard`` fixture fails the run if anything real is touched. Generated
profiles go to a per-test ``XDG_STATE_HOME``, so a test run never writes into the
operator's ``~/.local/state``.

What that buys, per behaviour:

- a body-less ensure uses the catalog's only strata model, and the profile the
  adapter received is the generated one (not the env path);
- ``<name>`` and ``<name>@strata`` resolve to the *same* profile path;
- a model with no strata variant, and an ambiguous or empty catalog, fail with a
  typed code that names the candidates — never a silent pick;
- ``GET /strata/status`` reports the resolved model and profile, so a measurement
  is traceable back to which model and which profile produced it;
- the env override still wins when it is set;
- the target is resolved *before* the readiness short-cut, so an invalid or
  unservable request is refused identically on a cold and on a warm engine;
- an engine this caretaker did not start has no known model: it is reported as
  unknown instead of being attributed to the catalog's only model.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path

import pytest
from caretaker import server, strata
from fastapi.testclient import TestClient

#: The engine inputs a startable Strata entry must carry, imported from the file
#: that owns the engine's shape rather than copied: fixtures built from the
#: generator's own allowlist is how a profile the engine refuses stayed green
#: (they were missing ``tokenizer`` and ``cwd``). This module's other paths stay
#: its own ``/srv`` placeholders; these two are the engine's real ones.
from test_strata_profile import STRATA_ENGINE_INPUTS

AUTH = {"Authorization": "Bearer test-secret"}

#: One well-formed Strata entry, in the two catalog forms that mean "this model
#: has a Strata variant": the flat ``kind: strata`` entry (#43) and an
#: ``engines`` block with a ``strata`` key (#46). A test parametrized over both
#: pins that the surface reads the variant, not one particular shape.
FLAT_FORM = "flat"
ENGINES_FORM = "engines"


def _strata_block() -> dict:
    """A minimal but *startable* Strata entry, with the engine inputs it needs.

    The entry stays minimal on purpose — these tests are about which model the
    surface resolves, not about the run config's contents — but every entry it
    builds must still be one the generator accepts, so the engine inputs come
    from :data:`test_strata_profile.STRATA_ENGINE_INPUTS`.
    """
    return {
        "model": "Qwen4-35B-A3B-UD-Q4_K_XL",
        "data_dir": "/srv/strata/qwen4",
        **STRATA_ENGINE_INPUTS,
        "gpu": [0],
        "layer_split": 1.0,
    }


def strata_entry(form: str = FLAT_FORM, *, model: str = "Qwen4-35B-A3B-UD-Q4_K_XL") -> dict:
    """A catalog entry that serves Strata, in the requested form."""
    block = {**_strata_block(), "model": model}
    if form == ENGINES_FORM:
        return {
            "default_engine": "llama",
            "engines": {
                "llama": {"path": "/srv/models/qwen4.gguf"},
                "strata": {"engine": "strata", "strata": block},
            },
        }
    return {"kind": "strata", "engine": "strata", "strata": block}


LLAMA_ONLY = {"kind": "llama", "path": "/srv/models/qwen4.gguf"}


# ----------------------------------------------------------------- the doubles


class _FakeStrataEngine:
    """Stand-in for :class:`~caretaker.manager_strata.StrataServerProcess`.

    ``health`` is a script: each probe takes the next value and the last repeats,
    so a test states exactly how many probes see "not ready". Nothing here opens
    a socket or spawns a process.
    """

    def __init__(self, health: tuple[bool, ...] = (False, True)) -> None:
        self._health = list(health)
        self.pid = 4242
        self.starts = 0
        self.stops = 0
        self.health_calls = 0

    def set_health(self, *health: bool) -> None:
        """Replace the probe script (the last value repeats forever)."""
        self._health = list(health) or [False]

    async def health_ok(self, url: str | None = None) -> bool:
        self.health_calls += 1
        if len(self._health) > 1:
            return self._health.pop(0)
        return self._health[0]

    def build_argv(self) -> list[str]:
        return ["strata", "serve", "--profile", "generated.json"]

    async def start(self) -> None:
        self.starts += 1

    async def stop(self) -> None:
        self.stops += 1
        self._health = [False]


class _FactoryRecorder:
    """The injected ``_process_factory``: records every ``profile=`` it is given.

    Recording the constructor argument is the whole point of this lane — it is
    the only place the surface's choice of profile is observable without starting
    an engine.
    """

    def __init__(self, engine: _FakeStrataEngine) -> None:
        self.engine = engine
        self.calls: list[str | None] = []

    def __call__(self, *, profile: str | None = None) -> _FakeStrataEngine:
        self.calls.append(profile)
        return self.engine

    @property
    def last_profile(self) -> str | None:
        return self.calls[-1] if self.calls else None


class _FakeManager:
    """Stand-in for ``Caretaker``: the catalog plus the one call a start makes."""

    def __init__(self, models: dict | None = None) -> None:
        self.models = dict(models or {})
        self.unloads = 0

    @contextlib.asynccontextmanager
    async def admit_unload(self, *, wait_budget: float | None = None):
        """Mirror ``Caretaker.admit_unload``: reserve, then hand back "unload now"."""

        async def _unload_now() -> None:
            self.unloads += 1

        yield _unload_now

    async def unload(self, *, wait_budget: float | None = None) -> None:
        # Mirrors the real ``Caretaker.unload`` signature (caretaker#65).
        async with self.admit_unload(wait_budget=wait_budget) as unload_now:
            await unload_now()


# ----------------------------------------------------------------- fixtures


@pytest.fixture(autouse=True)
def _surface(tmp_path, monkeypatch):
    """A clean surface per test, with generated profiles confined to ``tmp_path``.

    ``XDG_STATE_HOME`` is pointed at the test's own directory: the surface must
    resolve the state dir through ``strata_profile.profiles_dir`` and a test run
    must never touch the operator's ``~/.local/state``. The lifecycle lock is
    replaced per test for the same reason as in ``test_strata_surface.py`` — an
    asyncio primitive binds to the first loop that contends on it, and every test
    gets a fresh loop.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.delenv("CARETAKER_STRATA_PROFILE", raising=False)
    monkeypatch.delenv("CARETAKER_STRATA_IDLE_SECONDS", raising=False)
    monkeypatch.delenv("CARETAKER_STRATA_WAKE_TIMEOUT", raising=False)
    monkeypatch.setattr(strata, "_process", None)
    monkeypatch.setattr(strata, "_process_profile", None, raising=False)
    monkeypatch.setattr(strata, "_resolved_target", None, raising=False)
    monkeypatch.setattr(strata, "_owns_engine", False)
    monkeypatch.setattr(strata, "_last_use_monotonic", None)
    monkeypatch.setattr(strata, "_watcher_task", None)
    monkeypatch.setattr(strata, "_lifecycle_lock", asyncio.Lock())
    monkeypatch.setattr(strata, "READY_POLL_SECONDS", 0.001)
    yield tmp_path


@pytest.fixture
def state_dir(_surface) -> Path:
    """Where the generated profiles must land for this test."""
    return _surface / "caretaker" / "strata"


@pytest.fixture
def engine(monkeypatch) -> _FakeStrataEngine:
    """Inject the process double; returns the engine (see ``recorder`` for calls)."""
    fake = _FakeStrataEngine()
    monkeypatch.setattr(strata, "_process_factory", _FactoryRecorder(fake))
    return fake


@pytest.fixture
def recorder(monkeypatch) -> _FactoryRecorder:
    """Inject the process double and hand back the factory that records ``profile=``."""
    factory = _FactoryRecorder(_FakeStrataEngine())
    monkeypatch.setattr(strata, "_process_factory", factory)
    return factory


@pytest.fixture
def catalog(monkeypatch) -> _FakeManager:
    """Inject a manager whose catalog the surface resolves against.

    Injecting through ``server.init`` exercises the real wiring: the accessor
    ``server`` handed to ``strata.init`` at import time resolves the singleton.
    """
    manager = _FakeManager()
    server.init(manager)
    try:
        yield manager
    finally:
        server.init(None)


@pytest.fixture
def api(monkeypatch) -> None:
    """The route lane needs a configured control key; ``AUTH`` carries it."""
    monkeypatch.setenv("CARETAKER_KEY", AUTH["Authorization"][len("Bearer "):])


def _client() -> TestClient:
    # No context manager: the routes under test need no lifespan.
    return TestClient(server.app)


def _profile_path(state_dir: Path, name: str) -> Path:
    return state_dir / f"{name}.profile.json"


# --------------------------------- (a) a body-less ensure resolves the model


@pytest.mark.parametrize("form", [FLAT_FORM, ENGINES_FORM])
async def test_ensure_without_a_body_starts_the_only_strata_model(
    catalog, recorder, state_dir, form
):
    """One strata-capable model + no body + no env profile = that model, generated."""
    catalog.models["qwen4-35b-a3b"] = strata_entry(form)

    result = await strata.ensure_strata()

    expected = _profile_path(state_dir, "qwen4-35b-a3b")
    assert recorder.last_profile == str(expected), "the adapter must get the generated profile"
    assert expected.is_file(), "the profile must exist on disk for the engine to read"
    # The env variable is *not* needed any more: the model supplied the profile.
    assert result["ok"] is True
    assert result["model"] == "qwen4-35b-a3b"
    assert result["profile"] == str(expected)
    assert result["profile_source"] == "model"
    assert recorder.engine.starts == 1


async def test_the_generated_profile_is_the_model_entrys(catalog, recorder, state_dir):
    """The file is the model's own Strata run config, not an empty placeholder."""
    catalog.models["qwen4-35b-a3b"] = strata_entry(ENGINES_FORM)

    await strata.ensure_strata()

    written = json.loads(_profile_path(state_dir, "qwen4-35b-a3b").read_text(encoding="utf-8"))
    assert written["model_name"] == "qwen4-35b-a3b"
    assert written["gpu"] == [0]
    assert written["layer_split"] == 1.0


# ------------------------------- (b) name and name@strata are the same target


@pytest.mark.parametrize("model_id", ["qwen4-35b-a3b", "qwen4-35b-a3b@strata"])
async def test_ensure_accepts_the_bare_name_and_the_engine_suffix(
    catalog, recorder, state_dir, model_id
):
    """Two strata models make the bare name ambiguous — a body resolves it either way.

    The suffix selects the *engine*, not a second profile: ``name@strata`` and a
    bare ``name`` whose strata variant is wanted must land on one and the same
    file, or a measurement could not be traced back to one profile.
    """
    catalog.models["qwen4-35b-a3b"] = strata_entry(FLAT_FORM)
    catalog.models["qwen4-14b"] = strata_entry(ENGINES_FORM)

    result = await strata.ensure_strata(model_id)

    assert recorder.last_profile == str(_profile_path(state_dir, "qwen4-35b-a3b"))
    assert result["model"] == "qwen4-35b-a3b"
    assert result["profile_source"] == "model"


async def test_the_engine_suffix_picks_the_strata_variant_of_a_multi_engine_entry(
    catalog, recorder, state_dir
):
    """An entry whose default engine is llama still starts its strata variant."""
    catalog.models["qwen4-35b-a3b"] = strata_entry(ENGINES_FORM)

    result = await strata.ensure_strata("qwen4-35b-a3b@strata")

    assert result["ok"] is True
    assert recorder.last_profile == str(_profile_path(state_dir, "qwen4-35b-a3b"))


# ------------------------------------------- (c) a model without a strata variant


async def test_ensure_refuses_a_model_with_no_strata_variant(catalog, recorder):
    """A llama-only model is a typed refusal that names the model and the engine."""
    catalog.models["llama-only"] = LLAMA_ONLY
    catalog.models["qwen4-35b-a3b"] = strata_entry()

    with pytest.raises(strata.StrataLifecycleError) as info:
        await strata.ensure_strata("llama-only")

    assert info.value.code == "strata_model_unsupported"
    assert "llama-only" in str(info.value)
    assert "strata" in str(info.value)
    assert recorder.engine.starts == 0
    # Refusing cannot cost the host its chat engine: resolution runs before the
    # exclusivity unload, so llama-server is never touched for a start that was
    # never going to happen.
    assert catalog.unloads == 0


async def test_ensure_refuses_an_unknown_model(catalog, recorder):
    """A name the catalog does not carry is the same typed refusal, not a start."""
    catalog.models["qwen4-35b-a3b"] = strata_entry()

    with pytest.raises(strata.StrataLifecycleError) as info:
        await strata.ensure_strata("does-not-exist")

    assert info.value.code == "strata_model_unsupported"
    assert "does-not-exist" in str(info.value)
    assert recorder.engine.starts == 0


async def test_ensure_reports_an_incomplete_strata_entry_as_a_config_error(catalog, recorder):
    """A strata entry the profile generator rejects is a config bug, code named."""
    broken = strata_entry()
    del broken["strata"]["data_dir"]
    catalog.models["qwen4-35b-a3b"] = broken

    with pytest.raises(strata.StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value.code == "strata_profile_invalid"
    assert "data_dir" in str(info.value)
    assert recorder.engine.starts == 0
    assert catalog.unloads == 0


# ----------------------------- (d) zero or several strata models need a body


async def test_ensure_without_a_body_refuses_an_empty_strata_catalog(catalog, recorder):
    """No strata-capable model means no start — never an env-only fallback."""
    catalog.models["llama-only"] = LLAMA_ONLY

    with pytest.raises(strata.StrataLifecycleError) as info:
        await strata.ensure_strata()

    assert info.value.code == "strata_model_ambiguous"
    assert "candidates: none" in str(info.value)
    assert recorder.engine.starts == 0
    assert catalog.unloads == 0


async def test_ensure_without_a_body_names_every_candidate(catalog, recorder):
    """Several strata models: the error lists them all instead of picking one."""
    catalog.models["qwen4-35b-a3b"] = strata_entry(FLAT_FORM)
    catalog.models["qwen4-14b"] = strata_entry(ENGINES_FORM)
    catalog.models["llama-only"] = LLAMA_ONLY

    with pytest.raises(strata.StrataLifecycleError) as info:
        await strata.ensure_strata()

    message = str(info.value)
    assert info.value.code == "strata_model_ambiguous"
    assert "qwen4-35b-a3b" in message
    assert "qwen4-14b" in message
    assert "llama-only" not in message, "a llama-only model is not a strata candidate"
    assert recorder.engine.starts == 0


async def test_a_malformed_catalog_entry_is_never_a_candidate(catalog, recorder):
    """A ``null`` entry and a non-mapping ``engines.strata`` are skipped, not crashed on.

    ``load_models_config`` guarantees the top-level mapping shape only, and a
    running daemon can be handed a shallow-valid file. Counting such an entry as a
    candidate would produce a profile from nothing; ignoring it keeps the "exactly
    one" rule honest.
    """
    catalog.models["null-entry"] = None
    catalog.models["broken-variant"] = {"engines": {"strata": "not-a-mapping"}}
    catalog.models["qwen4-35b-a3b"] = strata_entry()

    result = await strata.ensure_strata()

    assert result["model"] == "qwen4-35b-a3b"
    assert result["candidates"] == ["qwen4-35b-a3b"]


async def test_ensure_refuses_a_model_id_that_names_no_model(catalog, recorder):
    """``@strata`` is an engine suffix with nothing in front of it."""
    catalog.models["qwen4-35b-a3b"] = strata_entry()

    with pytest.raises(strata.StrataModelError) as info:
        await strata.ensure_strata("@strata")

    assert info.value.code == "strata_model_invalid"
    assert recorder.engine.starts == 0


async def test_ensure_refuses_to_swap_a_profile_it_still_holds_the_engine_for(
    catalog, recorder, monkeypatch
):
    """A different profile while this caretaker owns an engine would leak its group.

    The old adapter is the only handle on a process group that can outlive its
    leader, so dropping it to build the new profile would leave that allocation
    with nobody to sign for it. Refusing is the honest answer: release first.
    """
    catalog.models["qwen4-35b-a3b"] = strata_entry()
    catalog.models["qwen4-14b"] = strata_entry()
    engine = _FakeStrataEngine(health=(False,))
    monkeypatch.setattr(strata, "_process", engine)
    monkeypatch.setattr(strata, "_process_profile", "/srv/state/qwen4-14b.profile.json")
    monkeypatch.setattr(strata, "_owns_engine", True)

    with pytest.raises(strata.StrataLifecycleError) as info:
        await strata.ensure_strata("qwen4-35b-a3b")

    assert info.value.code == "strata_start_conflict"
    assert engine.starts == 0
    assert recorder.calls == [], "no adapter may be built for the new profile"


# ------------------------------------------ (e) status reports model + profile


@pytest.mark.parametrize("form", [FLAT_FORM, ENGINES_FORM])
async def test_status_reports_the_resolved_model_and_profile(
    catalog, recorder, state_dir, form
):
    """A measurement must be traceable: which model, which profile, which engine."""
    catalog.models["qwen4-35b-a3b"] = strata_entry(form)
    await strata.ensure_strata()

    status = await strata.status_strata()

    expected = _profile_path(state_dir, "qwen4-35b-a3b")
    assert status["model"] == "qwen4-35b-a3b"
    assert status["profile"] == str(expected)
    assert status["profile_source"] == "model"
    assert status["engine"] == "strata"
    assert status["candidates"] == ["qwen4-35b-a3b"]


async def test_status_announces_the_target_before_any_start(catalog, recorder, state_dir):
    """A cold caretaker can already say what a body-less ensure would launch."""
    catalog.models["qwen4-35b-a3b"] = strata_entry()

    status = await strata.status_strata()

    assert status["up"] is False
    assert status["model"] == "qwen4-35b-a3b"
    assert status["profile"] == str(_profile_path(state_dir, "qwen4-35b-a3b"))
    assert status["configured"] is True


async def test_status_separates_what_ran_from_what_a_bodyless_ensure_would_pick(
    catalog, recorder, state_dir
):
    """Traceability and ``configured`` answer different questions after a started body.

    ``model``/``profile`` say what the last resolution actually started; with two
    candidates and no remembered default, the *next* body-less ensure would still
    have to be told which model, so ``configured`` stays false.
    """
    catalog.models["qwen4-35b-a3b"] = strata_entry()
    catalog.models["qwen4-14b"] = strata_entry()
    await strata.ensure_strata("qwen4-14b")

    status = await strata.status_strata()

    assert status["model"] == "qwen4-14b"
    assert status["profile"] == str(_profile_path(state_dir, "qwen4-14b"))
    assert status["configured"] is False
    assert status["candidates"] == ["qwen4-14b", "qwen4-35b-a3b"]


async def test_status_is_honest_about_an_ambiguous_catalog(catalog, recorder):
    """Nothing resolved and no single candidate: status says so and lists them."""
    catalog.models["qwen4-35b-a3b"] = strata_entry()
    catalog.models["qwen4-14b"] = strata_entry()

    status = await strata.status_strata()

    assert status["model"] is None
    assert status["profile"] is None
    assert status["profile_source"] is None
    assert status["configured"] is False
    assert status["candidates"] == ["qwen4-14b", "qwen4-35b-a3b"]


# ------------------------------------------------ (f) the env override still wins


async def test_the_env_profile_override_still_wins(catalog, recorder, monkeypatch, state_dir):
    """An explicit override beats the catalog, and generates nothing."""
    monkeypatch.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/bootstrap.json")
    catalog.models["qwen4-35b-a3b"] = strata_entry()

    result = await strata.ensure_strata()

    assert recorder.last_profile == "/etc/strata/bootstrap.json"
    assert result["profile_source"] == "env"
    assert result["profile"] == "/etc/strata/bootstrap.json"
    assert not _profile_path(state_dir, "qwen4-35b-a3b").exists()
    assert recorder.engine.starts == 1


async def test_the_env_override_wins_even_when_a_model_is_requested(
    catalog, recorder, monkeypatch, state_dir
):
    """The override is the escape hatch: it short-circuits resolution entirely."""
    monkeypatch.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/bootstrap.json")
    catalog.models["qwen4-35b-a3b"] = strata_entry()

    result = await strata.ensure_strata("qwen4-35b-a3b")

    assert recorder.last_profile == "/etc/strata/bootstrap.json"
    assert result["model"] is None, "under the override this caretaker does not name a model"
    assert not state_dir.exists() or not any(state_dir.iterdir())


async def test_status_reports_the_env_override_as_the_next_starts_profile(
    catalog, recorder, monkeypatch
):
    """While the engine is down, the override is what the next start would use."""
    monkeypatch.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/bootstrap.json")
    catalog.models["qwen4-35b-a3b"] = strata_entry()

    status = await strata.status_strata()

    assert status["up"] is False
    assert status["model"] is None
    assert status["profile"] == "/etc/strata/bootstrap.json"
    assert status["profile_source"] == "env"
    assert status["configured"] is True


# --------------------------------------------------------------- the HTTP surface


def test_route_ensure_accepts_an_optional_model_body(catalog, recorder, state_dir, api):
    """The route forwards the body's model id to the surface."""
    catalog.models["qwen4-35b-a3b"] = strata_entry()
    catalog.models["qwen4-14b"] = strata_entry()

    response = _client().post(
        "/strata/ensure", json={"model": "qwen4-14b@strata"}, headers=AUTH
    )

    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["model"] == "qwen4-14b"
    assert recorder.last_profile == str(_profile_path(state_dir, "qwen4-14b"))


def test_route_ensure_without_a_body_uses_the_single_candidate(catalog, recorder, api):
    """No body at all is the body-less surface call, not a 422."""
    catalog.models["qwen4-35b-a3b"] = strata_entry()

    response = _client().post("/strata/ensure", headers=AUTH)

    assert response.status_code == 200
    assert response.json()["model"] == "qwen4-35b-a3b"


def test_route_ensure_maps_a_model_without_a_strata_variant_to_503(catalog, recorder, api):
    """The lifecycle error keeps its flat ``{"error": code}`` body."""
    catalog.models["llama-only"] = LLAMA_ONLY

    response = _client().post("/strata/ensure", json={"model": "llama-only"}, headers=AUTH)

    assert response.status_code == 503
    assert response.json()["error"] == "strata_model_unsupported"


@pytest.mark.parametrize(
    "body",
    [
        {"model": 5},
        {"model": ""},
        {"model": "   "},
        [],
        "qwen4-35b-a3b",
    ],
)
def test_route_ensure_rejects_a_malformed_body_with_422(catalog, recorder, api, body):
    """A body that is not ``{"model": "<id>"}`` is a client error, never a 500."""
    catalog.models["qwen4-35b-a3b"] = strata_entry()

    response = _client().post("/strata/ensure", json=body, headers=AUTH)

    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request"
    assert recorder.engine.starts == 0


def test_route_ensure_treats_an_empty_object_as_no_model(catalog, recorder, api):
    """``{}`` omits an optional field; it is not a malformed request."""
    catalog.models["qwen4-35b-a3b"] = strata_entry()

    response = _client().post("/strata/ensure", json={}, headers=AUTH)

    assert response.status_code == 200
    assert response.json()["model"] == "qwen4-35b-a3b"


def test_route_ensure_rejects_invalid_json_with_422(catalog, recorder, api):
    """Malformed JSON is answered like ``POST /ensure`` answers it."""
    response = _client().post(
        "/strata/ensure",
        content=b"{not json",
        headers={**AUTH, "Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request"


def test_route_ensure_rejects_a_foreign_engine_pin_with_422(catalog, recorder, api):
    """``name@llama`` is a valid id for another surface, not an invalid Strata start."""
    catalog.models["qwen4-35b-a3b"] = strata_entry(ENGINES_FORM)

    response = _client().post(
        "/strata/ensure", json={"model": "qwen4-35b-a3b@llama"}, headers=AUTH
    )

    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request"
    assert "llama" in response.json()["message"]
    assert recorder.engine.starts == 0


def test_route_status_reports_the_resolved_target(catalog, recorder, state_dir, api):
    """``GET /strata/status`` carries the model and profile a measurement used."""
    catalog.models["qwen4-35b-a3b"] = strata_entry()
    client = _client()
    assert client.post("/strata/ensure", headers=AUTH).status_code == 200

    status = client.get("/strata/status", headers=AUTH).json()

    assert status["model"] == "qwen4-35b-a3b"
    assert status["profile"] == str(_profile_path(state_dir, "qwen4-35b-a3b"))


def test_route_ensure_still_requires_the_caretaker_key(catalog, recorder, monkeypatch):
    """Authentication is unchanged: no key configured is a 503, a bad one a 401."""
    monkeypatch.delenv("CARETAKER_KEY", raising=False)
    client = _client()

    assert client.post("/strata/ensure", json={"model": "qwen4-35b-a3b"}).status_code == 503

    monkeypatch.setenv("CARETAKER_KEY", "test-secret")
    response = client.post(
        "/strata/ensure",
        json={"model": "qwen4-35b-a3b"},
        headers={"Authorization": "Bearer wrong"},
    )
    assert response.status_code == 401
    assert recorder.engine.starts == 0


# ----------------- (g) the request is validated before the readiness short-cut


@pytest.mark.parametrize(
    ("body", "status_code", "code"),
    [
        ({"model": "@strata"}, 422, "invalid_request"),
        ({"model": "qwen4-35b-a3b@llama"}, 422, "invalid_request"),
        ({"model": "llama-only"}, 503, "strata_model_unsupported"),
        ({"model": "does-not-exist"}, 503, "strata_model_unsupported"),
        ({"model": "qwen4-broken"}, 503, "strata_profile_invalid"),
    ],
)
def test_invalid_requests_answer_identically_cold_and_warm(
    catalog, recorder, api, monkeypatch, body, status_code, code
):
    """A bad request must not become a 200 just because the engine is warm.

    The readiness fast path returned before the target resolution ran, so the
    same ``@strata`` / ``<name>@llama`` / unservable model body answered 422/503
    on a cold engine and 200 on a warm one. The incomplete-entry case pins that
    the *profile* validation belongs to the resolution too, not to the start.
    """
    catalog.models["qwen4-35b-a3b"] = strata_entry(ENGINES_FORM)
    catalog.models["llama-only"] = LLAMA_ONLY
    broken = strata_entry()
    del broken["strata"]["data_dir"]
    catalog.models["qwen4-broken"] = broken

    cold = _client().post("/strata/ensure", json=body, headers=AUTH)

    warm_engine = _FakeStrataEngine(health=(True,))
    monkeypatch.setattr(strata, "_process", warm_engine)
    warm = _client().post("/strata/ensure", json=body, headers=AUTH)

    assert (cold.status_code, cold.json()) == (warm.status_code, warm.json())
    assert cold.status_code == status_code
    assert cold.json()["error"] == code
    assert warm_engine.health_calls == 0, "validation must run before the probe"
    assert warm_engine.starts == 0


def test_a_bodyless_ensure_answers_identically_cold_and_warm(
    catalog, recorder, api, monkeypatch
):
    """Two candidates and no body is a typed refusal on both engines.

    A body-less ensure cannot name a model, so it cannot inherit a warm engine's
    model either: the answer is the same ``strata_model_ambiguous`` refusal the
    cold path gives, not a 200 produced by the short-cut.
    """
    catalog.models["qwen4-35b-a3b"] = strata_entry(FLAT_FORM)
    catalog.models["qwen4-14b"] = strata_entry(ENGINES_FORM)

    cold = _client().post("/strata/ensure", headers=AUTH)
    warm_engine = _FakeStrataEngine(health=(True,))
    monkeypatch.setattr(strata, "_process", warm_engine)
    warm = _client().post("/strata/ensure", headers=AUTH)

    assert cold.status_code == 503
    assert (cold.status_code, cold.json()) == (warm.status_code, warm.json())
    assert cold.json()["error"] == "strata_model_ambiguous"
    assert warm_engine.health_calls == 0


# -------------------------------- (h) an adopted engine has no known identity


async def test_an_adopted_engine_reports_an_unknown_identity(catalog, recorder, monkeypatch):
    """An engine started elsewhere may serve any model; never report the catalog's.

    With only model A in the catalog, the old fast path reported A and A's
    predicted profile next to ``up: true`` for an engine this caretaker never
    launched — a measurement would have been attributed to a model that may not
    be the one running.
    """
    catalog.models["qwen4-35b-a3b"] = strata_entry()
    monkeypatch.setattr(strata, "_process", _FakeStrataEngine(health=(True,)))

    result = await strata.ensure_strata()

    assert result["up"] is True
    assert result["already_running"] is True
    assert result["model"] is None
    assert result["profile"] is None
    assert result["profile_source"] == "unknown"
    assert result["candidates"] == ["qwen4-35b-a3b"]


async def test_status_does_not_attribute_an_adopted_engine_to_a_catalog_model(
    catalog, recorder, monkeypatch, state_dir
):
    """``/strata/status`` must not present A as the identity of a stranger's engine."""
    catalog.models["qwen4-35b-a3b"] = strata_entry()
    monkeypatch.setattr(strata, "_process", _FakeStrataEngine(health=(True,)))

    status = await strata.status_strata()

    assert status["up"] is True
    assert status["model"] is None
    assert status["profile"] is None
    assert status["profile_source"] == "unknown"
    assert status["candidates"] == ["qwen4-35b-a3b"]
    # Reporting an unknown identity must not resolve or generate anything either.
    assert not _profile_path(state_dir, "qwen4-35b-a3b").exists()


async def test_an_adopted_engine_is_not_attributed_to_the_env_override(
    catalog, recorder, monkeypatch
):
    """The override describes the *next* start, not the identity of a running engine."""
    monkeypatch.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/other.json")
    catalog.models["qwen4-35b-a3b"] = strata_entry()
    monkeypatch.setattr(strata, "_process", _FakeStrataEngine(health=(True,)))

    status = await strata.status_strata()

    assert status["up"] is True
    assert status["model"] is None
    assert status["profile"] is None
    assert status["profile_source"] == "unknown"


def test_route_status_reports_an_adopted_engine_as_unknown(
    catalog, recorder, api, monkeypatch
):
    """The HTTP status body carries the unknown identity, not a catalog guess."""
    catalog.models["qwen4-35b-a3b"] = strata_entry()
    monkeypatch.setattr(strata, "_process", _FakeStrataEngine(health=(True,)))

    body = _client().get("/strata/status", headers=AUTH).json()

    assert body["up"] is True
    assert body["model"] is None
    assert body["profile"] is None
    assert body["profile_source"] == "unknown"


# -------------------------- (i) a warm engine this caretaker started is known


def _owned(model: str, monkeypatch) -> strata._StartTarget:
    """Make the surface own a warm engine that was started for ``model``."""
    target = strata._StartTarget(
        model=model,
        profile=Path(f"/srv/state/{model}.profile.json"),
        source="model",
    )
    monkeypatch.setattr(strata, "_process", _FakeStrataEngine(health=(True,)))
    monkeypatch.setattr(strata, "_process_profile", str(target.profile))
    monkeypatch.setattr(strata, "_resolved_target", target)
    monkeypatch.setattr(strata, "_owns_engine", True)
    return target


async def test_a_warm_owned_engine_reports_the_model_it_runs(catalog, recorder, monkeypatch):
    """Ownership is the witness: the model this caretaker started is reported."""
    catalog.models["qwen4-35b-a3b"] = strata_entry()
    catalog.models["qwen4-14b"] = strata_entry()
    _owned("qwen4-14b", monkeypatch)

    result = await strata.ensure_strata("qwen4-14b")

    assert result["already_running"] is True
    assert result["model"] == "qwen4-14b"
    assert result["profile"] == "/srv/state/qwen4-14b.profile.json"
    assert result["profile_source"] == "model"


async def test_another_model_on_a_warm_owned_engine_is_a_typed_refusal(
    catalog, recorder, monkeypatch
):
    """Asking A of an engine this caretaker started for B must not answer ``ok``."""
    catalog.models["qwen4-35b-a3b"] = strata_entry()
    catalog.models["qwen4-14b"] = strata_entry()
    _owned("qwen4-14b", monkeypatch)

    with pytest.raises(strata.StrataLifecycleError) as info:
        await strata.ensure_strata("qwen4-35b-a3b")

    assert info.value.code == strata.CODE_START_CONFLICT
    assert "qwen4-14b" in str(info.value)
    assert "qwen4-35b-a3b" in str(info.value)
    assert recorder.engine.starts == 0


async def test_a_model_switch_is_refused_the_same_way_cold_and_warm(
    catalog, recorder, monkeypatch
):
    """The same unsupported switch gets the same typed code on both engines."""
    catalog.models["qwen4-35b-a3b"] = strata_entry()
    catalog.models["qwen4-14b"] = strata_entry()
    target = _owned("qwen4-14b", monkeypatch)
    engine = strata._process
    engine.set_health(False)

    with pytest.raises(strata.StrataLifecycleError) as cold:
        await strata.ensure_strata("qwen4-35b-a3b")
    engine.set_health(True)
    with pytest.raises(strata.StrataLifecycleError) as warm:
        await strata.ensure_strata("qwen4-35b-a3b")

    assert cold.value.code == warm.value.code == strata.CODE_START_CONFLICT
    assert engine.starts == 0
    assert strata._resolved_target is target


# ----------------------- (j) the env override's own short-cut: shape still counts


@pytest.mark.parametrize("model_id", ["@strata", "qwen4-35b-a3b@llama"])
async def test_the_env_override_does_not_swallow_a_malformed_model_id(
    catalog, recorder, monkeypatch, model_id
):
    """The override skips the catalog, never the shape of the id it was given.

    It is a bootstrap escape hatch, not permission to answer 200 to a request
    that names another engine or no model at all.
    """
    monkeypatch.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/bootstrap.json")
    catalog.models["qwen4-35b-a3b"] = strata_entry()

    with pytest.raises(strata.StrataModelError):
        await strata.ensure_strata(model_id)

    # The same id on a warm engine is the same refusal: the override is a
    # precedence short-cut, never a reason for a 200.
    warm_engine = _FakeStrataEngine(health=(True,))
    monkeypatch.setattr(strata, "_process", warm_engine)
    with pytest.raises(strata.StrataModelError):
        await strata.ensure_strata(model_id)

    assert warm_engine.health_calls == 0
    assert recorder.engine.starts == 0


async def test_the_env_override_ignores_a_valid_model_id_it_does_not_resolve(
    catalog, recorder, monkeypatch
):
    """A well-formed id stays decorative under the override; the response says so."""
    monkeypatch.setenv("CARETAKER_STRATA_PROFILE", "/etc/strata/bootstrap.json")
    catalog.models["qwen4-35b-a3b"] = strata_entry()

    result = await strata.ensure_strata("does-not-exist")

    assert result["model"] is None
    assert result["profile_source"] == "env"
    assert recorder.last_profile == "/etc/strata/bootstrap.json"
