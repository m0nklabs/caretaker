"""Strata profile generator — hermetic: no engine, no GPU, no subprocess, no network.

``caretaker/strata_profile.py`` turns one ``kind: strata`` model entry into the
``CONFIG.json`` that ``strata serve --profile`` reads, and returns its path. The
contract pinned here is deliberately narrow:

- the profile is written under the caller's ``target_dir`` as
  ``<model>.profile.json`` and parses as JSON;
- two generations from the same entry are **byte-identical** (sorted keys,
  ``\\n`` line endings, no timestamp or other run-dependent field);
- a missing/blank required field raises :class:`StrataProfileError` that names
  the field, before anything is written — no half profile and no invented
  default;
- only the explicit keys in :data:`caretaker.strata_profile.PROFILE_FIELDS` plus
  ``gpu``/``layer_split`` reach the profile, with the profile's ``model_name``
  either the catalog key or the entry's explicit ``strata.model_name`` override;
  other entry keys are ignored and pinned absent.

The fixtures below are shaped after a **real** engine run config, not after this
module's allowlist: a fixture built from the generator's own schema agrees with
the generator and not with the engine, which is how a profile the engine refuses
once passed here (see :func:`_strata_block`).

The output location is the state dir (``$XDG_STATE_HOME/caretaker/strata``,
falling back to ``~/.local/state``), never the operator-owned ``config/``. The
autouse ``io_guard`` fixture forbids socket/process I/O; the only real I/O here
is the temporary directory each test owns.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml
from caretaker.strata import _strata_variant
from caretaker.strata_profile import (
    FILENAME_MAX_BYTES,
    LOOP_PROFILE_FIELD,
    MAX_MODEL_NAME_BYTES,
    PROFILE_FIELDS,
    PROFILE_SUFFIX,
    StrataProfileError,
    generate_profile,
    profiles_dir,
)

MODEL_NAME = "qwen4-35b-a3b-strata"

#: The name this host's engine has actually registered for the Qwen4-35B-A3B
#: route: the ``model_name`` of the tuning session's working run config. It is
#: deliberately not :data:`MODEL_NAME` — the catalog key and the engine's
#: registered name really do differ here, and a profile carrying the wrong one
#: makes the server fall back to ``pack/full``, die on a missing
#: ``native_experts.txt`` and surface only as ``strata_wake_timeout``.
REGISTERED_MODEL_NAME = "qwen4-35b-a3b-ud-q4_k_xl"

#: The tokenizer directory the working run config names.
QWEN4_TOKENIZER = "/home/flip/models/strata/packs/qwen4-35b-a3b-ud-q4_k_xl/tokenizer"

#: The engine's working directory, from the same working run config.
QWEN4_CWD = "/home/flip/strata/control"

#: Committed source entries for the two Qwen4 catalog entries (caretaker#95). The
#: operator's real models file is operator-owned and gitignored, so hermetic tests
#: read this fixture instead; it is the canonical pin. The loop entry carries a
#: placeholder path the test replaces with a temp file, because the generator
#: stats the loop file and requires an existing absolute path.
QWEN4_FIXTURE = Path(__file__).with_name("fixtures") / "strata_qwen4_entries.yaml"
QWEN4_LOOP_PLACEHOLDER = "__QWEN4_LOOP_FILE__"

#: The engine *inputs* every valid Strata entry must carry — without a tokenizer
#: path ``strata serve`` refuses the config, and it needs ``cwd`` alongside it.
#: Defined once, in the file that owns the engine's shape, and imported by
#: ``tests/test_strata_model_targets.py`` and ``tests/test_strata_surface.py``:
#: three copies of this shape is how the generator came to agree with its own
#: fixtures and not with the engine.
STRATA_ENGINE_INPUTS = {"tokenizer": QWEN4_TOKENIZER, "cwd": QWEN4_CWD}

#: The engine's own argv for that route, copied verbatim from the working run
#: config: the generator copies an explicit argv and never derives one.
QWEN4_ARGS = [
    "--pack",
    "/home/flip/models/strata/packs/qwen4-35b-a3b-ud-q4_k_xl",
    "--native",
    "/home/flip/models/strata/models/qwen4-35b-a3b/trunk40.gguf",
    "--native-dense-gguf",
    "/home/flip/models/strata/models/qwen4-35b-a3b/trunk40.gguf",
    "--ple-gguf",
    "/home/flip/models/strata/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    "--expert-profile",
    "/home/flip/models/strata/models/qwen4-35b-a3b/expert-profile-40x256.bin",
    "--expert-cache",
    "auto",
    "--prefill",
    "4096",
    "--vram-reserve-mib",
    "512",
    "--kv",
    "int8",
    "--vision",
    "--spec",
    "2",
    "--max-context",
    "262144",
    "--kv-resident",
    "16384",
]


def _strata_block(**overrides):
    """A complete ``strata:`` block shaped like a *real* Strata run config.

    Provenance: field names, types and values come from the tuning session's
    working profile,
    ``/home/flip/strata/profiles/qwen4-ud-q4_k_xl-split-262k.json`` — the config
    that reached ready on this host in ~64 s (``layer split across GPUs [0, 1]
    (auto)``, 24,186 MiB VRAM, a completion answered in 729 ms with
    ``finish_reason: stop``).

    It is derived from the engine's file rather than from this module's own
    allowlist on purpose. The previous version was written against the schema the
    generator implements, so fixture and generator agreed with each other and
    neither agreed with the engine; ``tokenizer`` and ``cwd`` never appeared in a
    test entry, and a profile that ``strata serve`` refuses outright was green.
    """
    block = {
        # Entry-side identity: this module requires both, and neither is a Strata
        # run-config key of its own (the engine reads its argv instead).
        "model": "UD-Q4_K_XL",
        "data_dir": "/home/flip/models/strata",
        # Engine inputs, spelled exactly as the working run config spells them.
        **STRATA_ENGINE_INPUTS,
        "model_name": REGISTERED_MODEL_NAME,
        # Run-config fields caretaker owns and copies verbatim.
        "gpu": [0, 1],
        "layer_split": "auto",
        "exe": "component:strata-q4-lite/strata",
        "args": list(QWEN4_ARGS),
        "args_derived": list(QWEN4_ARGS),
        "arch": "qwen4exp_q4_lite",
        "host": "127.0.0.1",
        "port": 11460,
        "log": "/home/flip/.local/state/caretaker/strata/qwen4-35b-a3b-strata.log",
        # Keys the real run config carries that are not caretaker's to emit:
        # operator-side engine tuning, or state the engine derives and writes
        # itself. None of them may leak into a generated profile.
        "args_written": list(QWEN4_ARGS),
        "drafting": "off",
        "effort": "high",
        "gpus_asked": True,
        "lib_dirs": [],
        "open_browser": False,
        "qwen4_mtp": "/home/flip/models/strata/models/qwen4-35b-a3b/mtp-rt",
        "qwen4_mtp_mode": "auto",
        "qwen4_mtp_spec": 3,
        "shape_title": "Qwen Qwen4-35B-A3B",
        "state_epoch": 1,
        "thinking": "on",
        "ui_thinking_written": "on",
        "vision": {
            "exe": "/home/flip/.local/share/strata/components/shapes/q4_lite/engine/"
            "0.1.77-linux-x86_64-cuda-cuda13/strata-vision",
            "gpu": False,
            "max_tokens": 300,
            "mmproj": "/home/flip/models/strata/models/qwen4-35b-a3b/mmproj-BF16.gguf",
            "model": "/home/flip/models/strata/models/qwen4-35b-a3b/trunk40.gguf",
            "threads": 16,
        },
        # Entry-side launch options from earlier revisions, plus an explicit
        # unknown key: none of these may reach the Strata run config either.
        "family": "qwen4-35b-a3b",
        "kv": "int8",
        "mtp": "auto",
        "parallel": 1,
        "prefill": None,
        "vram_reserve_mib": None,
        "bogus": "must not leak",
    }
    block.update(overrides)
    return block


def _entry(**overrides):
    """A ``kind: strata`` model entry with everything an operator can supply."""
    entry = {
        "kind": "strata",
        "engine": "strata",
        "strata": _strata_block(),
        # Top-level llama-era and unknown keys: ignored, pinned below.
        "path": "/home/flip/models/should-not-be-used.gguf",
        "context": 262144,
        "max_concurrency": 1,
        "exclusive_gpu": True,
        "bogus_top_level": "must not leak",
    }
    entry.update(overrides)
    return entry


def _expected_profile():
    """The exact run config the complete entry above must generate."""
    return {
        "args": list(QWEN4_ARGS),
        "args_derived": list(QWEN4_ARGS),
        "arch": "qwen4exp_q4_lite",
        **STRATA_ENGINE_INPUTS,
        "exe": "component:strata-q4-lite/strata",
        "gpu": [0, 1],
        "host": "127.0.0.1",
        "layer_split": "auto",
        "log": "/home/flip/.local/state/caretaker/strata/qwen4-35b-a3b-strata.log",
        "model_name": REGISTERED_MODEL_NAME,
        "port": 11460,
    }


# ---------------------------------------------------------------------------
# (a) a valid entry is written, parsed and returned
# ---------------------------------------------------------------------------


def test_generates_profile_at_the_target_dir(tmp_path):
    target_dir = tmp_path / "state"

    path = generate_profile(_entry(), MODEL_NAME, target_dir)

    assert path == target_dir / f"{MODEL_NAME}{PROFILE_SUFFIX}"
    assert path.is_file()
    assert json.loads(path.read_text(encoding="utf-8")) == _expected_profile()


def test_minimal_valid_entry_still_writes_a_parseable_profile(tmp_path):
    """The required fields are the contract; optional fields are not invented."""
    entry = {
        "kind": "strata",
        "engine": "strata",
        "strata": {
            "model": "UD-Q4_K_XL",
            "data_dir": "/home/flip/models/strata",
            **STRATA_ENGINE_INPUTS,
            "gpu": 0,
            "layer_split": "auto",
        },
    }

    path = generate_profile(entry, "minimal", tmp_path)

    assert json.loads(path.read_text(encoding="utf-8")) == {
        **STRATA_ENGINE_INPUTS,
        "gpu": 0,
        "layer_split": "auto",
        "model_name": "minimal",
    }


# ---------------------------------------------------------------------------
# (b) byte stability
# ---------------------------------------------------------------------------


def test_two_generations_are_byte_identical(tmp_path):
    first = generate_profile(_entry(), MODEL_NAME, tmp_path / "a")
    second = generate_profile(_entry(), MODEL_NAME, tmp_path / "b")

    assert first.read_bytes() == second.read_bytes()


def test_regenerating_in_place_is_byte_identical(tmp_path):
    path = generate_profile(_entry(), MODEL_NAME, tmp_path)
    first = path.read_bytes()

    again = generate_profile(_entry(), MODEL_NAME, tmp_path)

    assert again == path
    assert again.read_bytes() == first


def test_key_insertion_order_does_not_change_the_bytes(tmp_path):
    """Sorted keys are the reason two equal entries in another order are identical."""
    forward = _entry()
    shuffled = {key: forward[key] for key in reversed(list(forward))}
    shuffled["strata"] = {
        key: forward["strata"][key] for key in reversed(list(forward["strata"]))
    }

    first = generate_profile(forward, MODEL_NAME, tmp_path / "a").read_bytes()
    second = generate_profile(shuffled, MODEL_NAME, tmp_path / "b").read_bytes()

    assert first == second


def test_output_is_sorted_pretty_json_with_lf_only(tmp_path):
    path = generate_profile(_entry(), MODEL_NAME, tmp_path)
    raw = path.read_bytes()
    expected = (
        json.dumps(
            _expected_profile(), indent=2, sort_keys=True, ensure_ascii=False
        )
        + "\n"
    ).encode("utf-8")

    assert raw == expected
    assert b"\r" not in raw
    assert raw.endswith(b"\n")


# ---------------------------------------------------------------------------
# (c) missing data_dir fails closed, naming the field
# ---------------------------------------------------------------------------


def test_missing_data_dir_raises_and_writes_nothing(tmp_path):
    entry = _entry()
    del entry["strata"]["data_dir"]
    target_dir = tmp_path / "state"

    with pytest.raises(StrataProfileError, match=r"strata\.data_dir"):
        generate_profile(entry, MODEL_NAME, target_dir)

    assert not target_dir.exists()


def test_blank_data_dir_raises_and_writes_nothing(tmp_path):
    entry = _entry()
    entry["strata"]["data_dir"] = "   "
    target_dir = tmp_path / "state"

    with pytest.raises(StrataProfileError, match=r"strata\.data_dir"):
        generate_profile(entry, MODEL_NAME, target_dir)

    assert not target_dir.exists()


# ---------------------------------------------------------------------------
# (d) missing or blank engine fails closed, naming the field
# ---------------------------------------------------------------------------


def test_missing_engine_raises_and_writes_nothing(tmp_path):
    entry = _entry()
    del entry["engine"]
    target_dir = tmp_path / "state"

    with pytest.raises(StrataProfileError, match=r"'engine'"):
        generate_profile(entry, MODEL_NAME, target_dir)

    assert not target_dir.exists()


def test_blank_engine_raises_and_writes_nothing(tmp_path):
    entry = _entry()
    entry["engine"] = " \t "
    target_dir = tmp_path / "state"

    with pytest.raises(StrataProfileError, match=r"'engine'"):
        generate_profile(entry, MODEL_NAME, target_dir)

    assert not target_dir.exists()


# ---------------------------------------------------------------------------
# The rest of the required schema: model, gpu, layer_split
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["strata.model", "strata.gpu", "strata.layer_split"])
def test_each_other_required_field_is_enforced(tmp_path, field):
    entry = _entry()
    leaf = field.split(".", 1)[1]
    del entry["strata"][leaf]
    target_dir = tmp_path / "state"

    with pytest.raises(StrataProfileError, match=field.replace(".", r"\.")):
        generate_profile(entry, MODEL_NAME, target_dir)

    assert not target_dir.exists()


def test_null_gpu_is_missing_not_a_default(tmp_path):
    """``null`` would make Strata use every card; the schema demands a choice."""
    entry = _entry()
    entry["strata"]["gpu"] = None

    with pytest.raises(StrataProfileError, match=r"strata\.gpu"):
        generate_profile(entry, MODEL_NAME, tmp_path / "state")


def test_null_layer_split_is_missing_not_auto(tmp_path):
    entry = _entry()
    entry["strata"]["layer_split"] = None

    with pytest.raises(StrataProfileError, match=r"strata\.layer_split"):
        generate_profile(entry, MODEL_NAME, tmp_path / "state")


def test_missing_strata_block_is_a_typed_error(tmp_path):
    entry = _entry()
    del entry["strata"]

    with pytest.raises(StrataProfileError, match=r"'strata'"):
        generate_profile(entry, MODEL_NAME, tmp_path / "state")


def test_non_mapping_entry_is_a_typed_error(tmp_path):
    with pytest.raises(StrataProfileError, match=r"must be a mapping"):
        generate_profile(["not", "an", "entry"], MODEL_NAME, tmp_path / "state")

    assert not (tmp_path / "state").exists()


# ---------------------------------------------------------------------------
# The engine's start inputs: tokenizer and cwd
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("leaf", ["tokenizer", "cwd"])
def test_missing_engine_input_raises_and_writes_nothing(tmp_path, leaf):
    """Without these the engine refuses the config; generation must fail first.

    Measured on this host: ``strata serve --profile <generated>`` answers
    ``run config needs a nonempty tokenizer path`` when the field is absent, and
    needs ``cwd`` alongside it. A generator that omits either one hands the
    operator a profile that cannot start.
    """
    entry = _entry()
    del entry["strata"][leaf]
    target_dir = tmp_path / "state"

    with pytest.raises(StrataProfileError, match=rf"strata\.{leaf}"):
        generate_profile(entry, MODEL_NAME, target_dir)

    assert not target_dir.exists()


@pytest.mark.parametrize("leaf", ["tokenizer", "cwd"])
def test_blank_engine_input_raises_and_writes_nothing(tmp_path, leaf):
    entry = _entry()
    entry["strata"][leaf] = "  \t "
    target_dir = tmp_path / "state"

    with pytest.raises(StrataProfileError, match=rf"strata\.{leaf}"):
        generate_profile(entry, MODEL_NAME, target_dir)

    assert not target_dir.exists()


@pytest.mark.parametrize("leaf", ["tokenizer", "cwd"])
def test_each_engine_input_reaches_the_profile(tmp_path, leaf):
    path = generate_profile(_entry(), MODEL_NAME, tmp_path)
    profile = json.loads(path.read_text(encoding="utf-8"))

    assert profile[leaf] == _strata_block()[leaf]


# ---------------------------------------------------------------------------
# The model name: the catalog key by default, an entry override when named
# ---------------------------------------------------------------------------


def test_model_name_override_wins_over_the_catalog_key(tmp_path):
    """A catalog key the engine does not know is not reported as a name error.

    Caretaker's key and the engine's registered name differ on this host, so the
    profile has to carry the entry's ``strata.model_name``. The file itself is
    still named after the catalog key — the override is engine input, not a
    file name.
    """
    entry = _entry()
    entry["strata"]["model_name"] = REGISTERED_MODEL_NAME
    assert MODEL_NAME != REGISTERED_MODEL_NAME

    path = generate_profile(entry, MODEL_NAME, tmp_path)
    profile = json.loads(path.read_text(encoding="utf-8"))

    assert profile["model_name"] == REGISTERED_MODEL_NAME
    assert path.name == f"{MODEL_NAME}{PROFILE_SUFFIX}"


def test_model_name_defaults_to_the_catalog_key_when_absent(tmp_path):
    """Existing entries do not change: no override means today's behaviour."""
    entry = _entry()
    del entry["strata"]["model_name"]

    path = generate_profile(entry, MODEL_NAME, tmp_path)
    profile = json.loads(path.read_text(encoding="utf-8"))

    assert profile["model_name"] == MODEL_NAME


@pytest.mark.parametrize("value", ["", "   ", None, 7, ["qwen4-35b-a3b-ud-q4_k_xl"]])
def test_a_present_but_unusable_model_name_override_is_refused(tmp_path, value):
    """An explicit override never degrades silently into the default."""
    entry = _entry()
    entry["strata"]["model_name"] = value
    target_dir = tmp_path / "state"

    with pytest.raises(StrataProfileError, match=r"strata\.model_name"):
        generate_profile(entry, MODEL_NAME, target_dir)

    assert not target_dir.exists()


# ---------------------------------------------------------------------------
# The Loop switch: an optional path key, carried only when the entry names it
# ---------------------------------------------------------------------------


def _loop_file(tmp_path):
    """A real Loop adapter file: the engine only reads a value that is a file."""
    path = tmp_path / "Qwen4-35B-A3B-Loop.safetensors"
    path.write_bytes(b"loop-adapter-placeholder\n")
    return path


def test_loop_file_is_passed_through_when_the_entry_names_one(tmp_path):
    """``strata.qwen4_loop`` reaches the profile verbatim, and nothing else moves.

    The engine reads this key as its one Loop switch and opens the value as a
    file, so the profile carries the path the entry gave — not a resolved or
    otherwise rewritten spelling of it.
    """
    loop_file = _loop_file(tmp_path)
    entry = _entry()
    entry["strata"][LOOP_PROFILE_FIELD] = str(loop_file)

    path = generate_profile(entry, MODEL_NAME, tmp_path / "state")
    profile = json.loads(path.read_text(encoding="utf-8"))

    assert profile[LOOP_PROFILE_FIELD] == str(loop_file)
    assert set(profile) == set(_expected_profile()) | {LOOP_PROFILE_FIELD}


def test_a_profile_with_the_loop_key_is_still_byte_stable(tmp_path):
    """The new key joins the sorted output without disturbing either generation."""
    loop_file = _loop_file(tmp_path)
    entry = _entry()
    entry["strata"][LOOP_PROFILE_FIELD] = str(loop_file)

    first = generate_profile(entry, MODEL_NAME, tmp_path / "a").read_bytes()
    second = generate_profile(entry, MODEL_NAME, tmp_path / "b").read_bytes()

    assert first == second
    # Sorted keys are the contract: the parsed order is the written order.
    assert list(json.loads(first)) == sorted(json.loads(first))
    assert b"\r" not in first


def test_an_entry_without_the_loop_key_generates_the_same_bytes_as_before(tmp_path):
    """The absence path must not move: a host without a Loop file is unaffected.

    Golden bytes taken from the generator at ``bbbb92f`` (before this key existed)
    for this exact entry: 1861 bytes. A profile that started carrying a Loop key
    would change both the length and the digest, so this test is the regression
    guard for every existing catalog entry.
    """
    path = generate_profile(_entry(), MODEL_NAME, tmp_path)
    raw = path.read_bytes()

    assert LOOP_PROFILE_FIELD not in json.loads(raw)
    assert len(raw) == 1861
    assert (
        hashlib.sha256(raw).hexdigest()
        == "4dff691bbfb0db0e1a14bac519268ebe527e27deac87aa6d307670fb7129e3ea"
    )


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        None,
        7,
        ["/home/flip/models/strata/models/qwen4-35b-a3b/Qwen4-35B-A3B-Loop.safetensors"],
    ],
)
def test_a_present_but_unusable_loop_value_is_refused(tmp_path, value):
    """An unusable value is a typed error naming the field, never an omission."""
    entry = _entry()
    entry["strata"][LOOP_PROFILE_FIELD] = value
    target_dir = tmp_path / "state"

    with pytest.raises(StrataProfileError, match=r"'strata\.qwen4_loop'"):
        generate_profile(entry, MODEL_NAME, target_dir)

    assert not target_dir.exists()


def test_a_loop_path_that_does_not_exist_is_refused(tmp_path):
    """The engine would skip a missing file without a word, so refuse it here.

    Its start guard is ``Path(loop).is_file()``: a value that fails it is ignored
    and the run falls back to no Loop while the config still claims Loop is on.
    """
    missing = tmp_path / "Qwen4-35B-A3B-Loop.safetensors"
    entry = _entry()
    entry["strata"][LOOP_PROFILE_FIELD] = str(missing)
    target_dir = tmp_path / "state"

    with pytest.raises(StrataProfileError, match=r"'strata\.qwen4_loop'") as excinfo:
        generate_profile(entry, MODEL_NAME, target_dir)

    # The message must name the path, or the operator cannot tell which one failed.
    assert str(missing) in str(excinfo.value)
    assert "does not exist" in str(excinfo.value)
    assert not target_dir.exists()


def test_a_loop_path_that_is_a_directory_is_refused(tmp_path):
    """A directory fails the engine's ``is_file`` guard just as silently."""
    directory = tmp_path / "loop-belongs-here"
    directory.mkdir()
    entry = _entry()
    entry["strata"][LOOP_PROFILE_FIELD] = str(directory)
    target_dir = tmp_path / "state"

    with pytest.raises(StrataProfileError, match=r"'strata\.qwen4_loop'") as excinfo:
        generate_profile(entry, MODEL_NAME, target_dir)

    assert "is a directory, not a file" in str(excinfo.value)
    assert not target_dir.exists()


def test_a_relative_loop_path_is_refused(tmp_path):
    """Relative would be checked here and opened there: the engine's cwd differs."""
    entry = _entry()
    entry["strata"][LOOP_PROFILE_FIELD] = "Qwen4-35B-A3B-Loop.safetensors"
    target_dir = tmp_path / "state"

    with pytest.raises(StrataProfileError, match=r"'strata\.qwen4_loop'") as excinfo:
        generate_profile(entry, MODEL_NAME, target_dir)

    assert "absolute" in str(excinfo.value)
    assert not target_dir.exists()


def test_a_loop_path_that_cannot_be_inspected_is_a_typed_error(tmp_path, monkeypatch):
    """An OS-level stat failure is this module's error, never a raw exception.

    ``Path.is_file()`` swallows ``OSError`` on 3.14 but a ``ValueError`` (an
    embedded NUL) escapes it on the 3.12 floor, so the guard is pinned here
    rather than left to whichever interpreter happens to run the suite.
    """
    entry = _entry()
    entry["strata"][LOOP_PROFILE_FIELD] = str(tmp_path / "Qwen4-35B-A3B-Loop.safetensors")
    target_dir = tmp_path / "state"

    def unreadable(self):
        raise OSError("stale file handle")

    monkeypatch.setattr("pathlib.Path.is_file", unreadable)

    with pytest.raises(StrataProfileError, match=r"'strata\.qwen4_loop'") as excinfo:
        generate_profile(entry, MODEL_NAME, target_dir)

    assert "cannot be inspected" in str(excinfo.value)
    assert not target_dir.exists()


# ---------------------------------------------------------------------------
# The Qwen4 entries keep the strata-q4-lite shape-component engine route (#95)
# ---------------------------------------------------------------------------


def _qwen4_fixture_entries(tmp_path):
    """Load the committed Qwen4 entries and resolve the Loop-file placeholder.

    The real catalog file (``models.local.settings.yaml``) is operator-owned and
    gitignored, so hermetic tests read the committed fixture instead. The loop
    entry's ``qwen4_loop`` is a placeholder because the generator stats that path
    and requires an existing absolute file; the test materializes it in its own
    temp dir.
    """
    entries = yaml.safe_load(QWEN4_FIXTURE.read_text(encoding="utf-8"))
    loop_file = _loop_file(tmp_path)
    for entry in entries.values():
        block = entry["engines"]["strata"]["strata"]
        if block.get(LOOP_PROFILE_FIELD) == QWEN4_LOOP_PLACEHOLDER:
            block[LOOP_PROFILE_FIELD] = str(loop_file)
    return entries, loop_file


def _assert_qwen4_shape_component_route(profile, raw, source_block):
    """The Qwen4 source entry and generated profile keep the component route.

    The shape component is not the removed second program: its active package
    holds the main ``strata`` binary, and Strata's own component resolver maps
    ``component:`` to the active installed engine package. A version-pinned path
    would go stale, and the retired ``STRATA_QWEN4_ON_MAIN`` switch must not
    reappear in the profile.
    """
    assert source_block["exe"] == "component:strata-q4-lite/strata"
    assert source_block["arch"] == "qwen4exp_q4_lite"
    exe = profile["exe"]
    assert exe == source_block["exe"]
    assert exe.startswith("component:")
    assert "/engine/0." not in exe
    assert "/engine/" not in exe
    assert profile["arch"] == source_block["arch"]
    assert "STRATA_QWEN4_ON_MAIN" not in raw
    assert all("STRATA_QWEN4_ON_MAIN" not in arg for arg in profile["args"])


def test_qwen4_35b_a3b_fixture_pins_the_shape_component_route(tmp_path):
    entries, _ = _qwen4_fixture_entries(tmp_path)
    entry = _strata_variant(entries["qwen4-35b-a3b"])

    path = generate_profile(entry, "qwen4-35b-a3b", tmp_path / "state")
    raw = path.read_text(encoding="utf-8")
    profile = json.loads(raw)

    _assert_qwen4_shape_component_route(profile, raw, entry["strata"])
    assert LOOP_PROFILE_FIELD not in profile


def test_qwen4_35b_a3b_loop_fixture_pins_the_shape_component_route_and_loop(tmp_path):
    entries, loop_file = _qwen4_fixture_entries(tmp_path)
    entry = _strata_variant(entries["qwen4-35b-a3b-loop"])

    path = generate_profile(entry, "qwen4-35b-a3b-loop", tmp_path / "state")
    raw = path.read_text(encoding="utf-8")
    profile = json.loads(raw)

    _assert_qwen4_shape_component_route(profile, raw, entry["strata"])
    assert profile[LOOP_PROFILE_FIELD] == str(loop_file)
    assert entry["strata"][LOOP_PROFILE_FIELD] == str(loop_file)


@pytest.mark.parametrize("model_name", ["qwen4-35b-a3b", "qwen4-35b-a3b-loop"])
def test_qwen4_fixture_keeps_the_component_route_without_a_host_engine_route(
    tmp_path, monkeypatch, model_name
):
    """No generic main-engine component exists; generation never looks for one.

    The generator reads only the entry (plus the Loop file's stat), so an empty
    HOME/XDG/components tree cannot change the component reference or inject a
    fallback main-engine route. Per the engine-owner decision (caretaker#95)
    there is no main-engine route to migrate to: ``strata-q4-lite`` is the shape
    component whose active package holds the main ``strata`` binary.
    """
    home = tmp_path / "empty-home"
    home.mkdir()
    components = tmp_path / "empty-components"
    components.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "empty-xdg-data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "empty-xdg-state"))
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(components))

    entries, _ = _qwen4_fixture_entries(tmp_path)
    entry = _strata_variant(entries[model_name])

    path = generate_profile(entry, model_name, tmp_path / "state")
    raw = path.read_text(encoding="utf-8")
    profile = json.loads(raw)

    _assert_qwen4_shape_component_route(profile, raw, entry["strata"])
    assert list(components.iterdir()) == []
    assert not (tmp_path / "empty-xdg-data").exists()
    assert not (tmp_path / "empty-xdg-state").exists()


# ---------------------------------------------------------------------------
# (e) unknown and extra keys are not copied into the profile
# ---------------------------------------------------------------------------


def test_only_explicit_profile_fields_are_copied(tmp_path):
    path = generate_profile(_entry(), MODEL_NAME, tmp_path)
    profile = json.loads(path.read_text(encoding="utf-8"))

    assert set(profile) == {"gpu", "layer_split", "model_name"} | set(PROFILE_FIELDS)
    for leaked in (
        "kind",
        "engine",
        "path",
        "context",
        "max_concurrency",
        "exclusive_gpu",
        "bogus_top_level",
        # nested launch options and the explicit unknown key
        "family",
        "kv",
        "vision",
        "mtp",
        "parallel",
        "prefill",
        "vram_reserve_mib",
        "bogus",
        # keys the real run config carries that are the operator's engine-side
        # tuning or the engine's own derived state, never caretaker's to emit
        "args_written",
        "drafting",
        "effort",
        "gpus_asked",
        "lib_dirs",
        "open_browser",
        "qwen4_mtp",
        "qwen4_mtp_mode",
        "qwen4_mtp_spec",
        "shape_title",
        "state_epoch",
        "thinking",
        "ui_thinking_written",
        # the schema's identity fields are entry-side only: Strata has no such
        # profile key, and this module does not synthesize argv from them
        "model",
        "data_dir",
    ):
        assert leaked not in profile


def test_unknown_nested_keys_are_ignored_but_known_ones_still_copied(tmp_path):
    entry = _entry()
    entry["strata"]["bogus_nested"] = {"anything": True}

    path = generate_profile(entry, MODEL_NAME, tmp_path)
    profile = json.loads(path.read_text(encoding="utf-8"))

    assert "bogus_nested" not in profile
    assert profile["exe"] == "component:strata-q4-lite/strata"
    assert profile["args"] == QWEN4_ARGS


# ---------------------------------------------------------------------------
# (f) no timestamp or other non-deterministic field
# ---------------------------------------------------------------------------


def test_no_timestamp_or_generated_field_in_the_output(tmp_path):
    path = generate_profile(_entry(), MODEL_NAME, tmp_path)
    profile = json.loads(path.read_text(encoding="utf-8"))

    assert not [
        key
        for key in profile
        if any(word in key.lower() for word in ("time", "date", "stamp", "generated"))
    ]
    # The exact key set is the real pin: any new field would change it.
    assert set(profile) == set(_expected_profile())


# ---------------------------------------------------------------------------
# The input contract and the state-dir location
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", [None, "llama", "strata "])
def test_non_strata_entries_are_refused(tmp_path, kind):
    entry = _entry()
    if kind is None:
        del entry["kind"]
    else:
        entry["kind"] = kind

    with pytest.raises(StrataProfileError, match=r"'kind'"):
        generate_profile(entry, MODEL_NAME, tmp_path / "state")


def test_model_name_must_be_a_safe_file_name(tmp_path):
    with pytest.raises(StrataProfileError, match=r"model_name"):
        generate_profile(_entry(), "../escape", tmp_path / "state")

    assert not (tmp_path / "state").exists()


# ---------------------------------------------------------------------------
# (g) the model name must become a file name: bytes, limit, control characters
# ---------------------------------------------------------------------------


def test_model_name_at_the_byte_limit_is_accepted(tmp_path):
    """The limit is the longest name whose temporary name still fits on disk."""
    model_name = "m" * MAX_MODEL_NAME_BYTES
    target_dir = tmp_path / "state"

    path = generate_profile(_entry(), model_name, target_dir)

    assert path == target_dir / f"{model_name}{PROFILE_SUFFIX}"
    assert path.is_file()
    assert len(path.name.encode()) < FILENAME_MAX_BYTES
    # The temporary name is the longest one the generator builds (a real
    # mkstemp random part is eight characters); it must fit too.
    assert len(f".{path.name}.01234567.tmp".encode()) == FILENAME_MAX_BYTES
    assert sorted(child.name for child in target_dir.iterdir()) == [path.name]


def test_model_name_one_byte_over_the_limit_is_refused_before_writes(tmp_path):
    model_name = "m" * (MAX_MODEL_NAME_BYTES + 1)
    target_dir = tmp_path / "state"

    with pytest.raises(StrataProfileError) as excinfo:
        generate_profile(_entry(), model_name, target_dir)

    message = str(excinfo.value)
    assert f"{MAX_MODEL_NAME_BYTES + 1} bytes" in message
    assert f"limit is {MAX_MODEL_NAME_BYTES} bytes" in message
    assert not target_dir.exists()


def test_model_name_limit_is_measured_in_utf8_bytes_not_characters(tmp_path):
    """A 115-character name is 230 bytes and does not fit; a character count would pass."""
    model_name = "\u00e9" * 115
    assert len(model_name) < MAX_MODEL_NAME_BYTES
    assert len(model_name.encode("utf-8")) == 230
    target_dir = tmp_path / "state"

    with pytest.raises(StrataProfileError, match=r"230 bytes"):
        generate_profile(_entry(), model_name, target_dir)

    assert not target_dir.exists()


def test_multibyte_model_name_with_exactly_the_byte_budget_is_accepted(tmp_path):
    """114 two-byte characters are exactly ``MAX_MODEL_NAME_BYTES`` bytes."""
    model_name = "\u00e9" * (MAX_MODEL_NAME_BYTES // 2)
    assert len(model_name.encode("utf-8")) == MAX_MODEL_NAME_BYTES

    path = generate_profile(_entry(), model_name, tmp_path / "state")

    assert path.is_file()


@pytest.mark.parametrize("control", ["\x00", "\x01", "\n", "\x1f"])
def test_control_character_in_model_name_is_refused_before_writes(tmp_path, control):
    model_name = f"bad{control}name"
    target_dir = tmp_path / "state"

    with pytest.raises(StrataProfileError) as excinfo:
        generate_profile(_entry(), model_name, target_dir)

    message = str(excinfo.value)
    assert repr(control) in message  # the character is named in represented form ...
    assert control not in message  # ... and never written literally
    assert "position 3" in message
    assert not target_dir.exists()


def test_unencodable_model_name_is_a_typed_error(tmp_path):
    target_dir = tmp_path / "state"

    with pytest.raises(StrataProfileError, match=r"UTF-8"):
        generate_profile(_entry(), "bad\ud800name", target_dir)

    assert not target_dir.exists()


def test_profiles_dir_uses_xdg_state_home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))

    assert profiles_dir() == tmp_path / "caretaker" / "strata"


def test_profiles_dir_falls_back_to_local_state(tmp_path, monkeypatch):
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    assert profiles_dir() == tmp_path / ".local" / "state" / "caretaker" / "strata"


def test_profiles_dir_ignores_a_relative_xdg_state_home(tmp_path, monkeypatch):
    """The XDG spec requires an absolute base; a relative one would be cwd-dependent."""
    monkeypatch.setenv("XDG_STATE_HOME", "relative/state")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    assert profiles_dir() == tmp_path / ".local" / "state" / "caretaker" / "strata"
