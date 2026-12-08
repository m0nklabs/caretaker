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
  ``gpu``/``layer_split`` reach the profile; other entry keys are ignored and
  pinned absent.

The output location is the state dir (``$XDG_STATE_HOME/caretaker/strata``,
falling back to ``~/.local/state``), never the operator-owned ``config/``. The
autouse ``io_guard`` fixture forbids socket/process I/O; the only real I/O here
is the temporary directory each test owns.
"""

from __future__ import annotations

import json

import pytest
from caretaker.strata_profile import (
    FILENAME_MAX_BYTES,
    MAX_MODEL_NAME_BYTES,
    PROFILE_FIELDS,
    PROFILE_SUFFIX,
    StrataProfileError,
    generate_profile,
    profiles_dir,
)

MODEL_NAME = "qwen4-35b-a3b-strata"

# The measured GGUF argv of the Qwen4-35B-A3B route (see the tuning session's
# profile): the generator copies an explicit argv verbatim and never derives one.
QWEN4_ARGS = [
    "--pack",
    "/home/flip/models/strata/packs/qwen4-35b-a3b-ud-q4_k_xl",
    "--native",
    "/home/flip/models/strata/models/qwen4-35b-a3b/trunk40.gguf",
    "--max-context",
    "262144",
    "--kv",
    "int8",
    "--layer-split",
    "auto",
]


def _strata_block(**overrides):
    """A complete ``strata:`` block from the tuning session's schema."""
    block = {
        "model": "UD-Q4_K_XL",
        "data_dir": "/home/flip/models/strata",
        "gpu": [0, 1],
        "layer_split": "auto",
        "exe": "component:strata-q4-lite/strata",
        "args": list(QWEN4_ARGS),
        "args_derived": list(QWEN4_ARGS),
        "arch": "qwen4exp_q4_lite",
        "host": "127.0.0.1",
        "port": 11460,
        "log": "/home/flip/.local/state/caretaker/strata/qwen4-35b-a3b-strata.log",
        # Entry-side launch options and an unknown key: none of these may leak
        # into the Strata run config (they are argv material, or nothing at all).
        "family": "qwen4-35b-a3b",
        "kv": "int8",
        "vision": "on",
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
        "exe": "component:strata-q4-lite/strata",
        "gpu": [0, 1],
        "host": "127.0.0.1",
        "layer_split": "auto",
        "log": "/home/flip/.local/state/caretaker/strata/qwen4-35b-a3b-strata.log",
        "model_name": MODEL_NAME,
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
    """The five required fields are the contract; optional fields are not invented."""
    entry = {
        "kind": "strata",
        "engine": "strata",
        "strata": {
            "model": "UD-Q4_K_XL",
            "data_dir": "/home/flip/models/strata",
            "gpu": 0,
            "layer_split": "auto",
        },
    }

    path = generate_profile(entry, "minimal", tmp_path)

    assert json.loads(path.read_text(encoding="utf-8")) == {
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