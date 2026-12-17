"""Gate ↔ generator parity for ``kind: strata`` entries (caretaker#52).

The hot-reload gate once asked a ``strata`` entry for less than the profile
generator does: an entry carrying only ``engine`` + ``strata.data_dir`` was
published into the running catalogue (reported as a candidate by
``/strata/status``) and refused later, at generation, as
``strata_profile_invalid`` — when a client asked for the model, not when the
operator saved the file. The gate exists to keep a config that cannot work away
from the daemon, so it has to ask exactly what generation asks.

These tests pin the two together in both directions:

- every field the gate demands is a field the generator refuses an entry without,
  so the gate cannot be stricter than the truth and refuse a workable config;
- a complete entry passes both;
- both catalog forms reach the same verdict — the flat ``kind: strata`` entry and
  the nested ``engines.strata`` variant — because :func:`caretaker.strata._strata_variant`
  hands the generator the very block the gate validated.

The requirements live once, in
:data:`caretaker.manager_llamacpp.STRATA_REQUIRED_STRING_FIELDS` and
:data:`caretaker.manager_llamacpp.STRATA_REQUIRED_PRESENT_FIELDS`. These tests fail
the moment the generator and either list drift apart, which is what caretaker#52
was: two spellings of "a complete strata entry" and only one of them enforced at
load time.
"""

from __future__ import annotations

import copy

import pytest
from caretaker import config as config_mod
from caretaker.manager_llamacpp import (
    STRATA_REQUIRED_PRESENT_FIELDS,
    STRATA_REQUIRED_STRING_FIELDS,
    _config_validation_errors,
)
from caretaker.strata import _strata_variant
from caretaker.strata_profile import StrataProfileError, _profile_from_entry

NAME = "qwen4-35b-a3b"

#: The complete ``strata`` block: the two identity fields, the engine's own start
#: inputs, and the two values the profile takes verbatim.
COMPLETE_BLOCK = {
    "model": "UD-Q4_K_XL",
    "data_dir": "/srv/strata/models/qwen4-gguf",
    "cwd": "/srv/strata/control",
    "tokenizer": "/srv/strata/models/qwen4-gguf/tokenizer",
    "gpu": [0, 1],
    "layer_split": "18",
}

FLAT_ENTRY = {"kind": "strata", "engine": "strata", "strata": dict(COMPLETE_BLOCK)}

ENGINES_ENTRY = {
    "default_engine": "llama",
    "engines": {
        "llama": {"path": "/home/flip/models/qwen4/qwen4-35b-a3b-Q4_K_M.gguf", "ngl": 99},
        "strata": {"engine": "strata", "strata": dict(COMPLETE_BLOCK)},
    },
}

#: The two catalog forms a strata model can take, keyed for the test ids.
FORMS = {"flat": FLAT_ENTRY, "engines": ENGINES_ENTRY}


def _variant_block(entry: dict) -> dict:
    """The ``strata`` block of either form — what both sides validate."""
    return entry["engines"]["strata"] if "engines" in entry else entry


def _gate_errors(entry: dict) -> list[str]:
    """Run the hot-reload gate's deep validation over one catalog entry."""
    return _config_validation_errors(
        config_mod.ModelsConfig(models={NAME: entry}, aliases={})
    )


def _generator_error(entry: dict) -> str | None:
    """The generator's refusal message for the variant the gate validated, or ``None``.

    The generator is run through :func:`caretaker.strata._strata_variant`, the
    normalization the real start path uses, so the test exercises the same entry
    reduction the daemon does rather than a hand-built flat dict.
    """
    variant = _strata_variant(entry)
    assert variant is not None, "the fixture must be a strata-capable entry"
    try:
        _profile_from_entry(dict(variant), NAME)
    except StrataProfileError as exc:
        return str(exc)
    return None


@pytest.mark.parametrize("form", sorted(FORMS))
def test_a_complete_entry_passes_the_gate_and_generates_a_profile(form: str) -> None:
    """The two rulebooks agree at the "everything present" end."""
    entry = FORMS[form]
    assert _gate_errors(entry) == []
    assert _generator_error(entry) is None


@pytest.mark.parametrize("field", STRATA_REQUIRED_STRING_FIELDS)
@pytest.mark.parametrize("form", sorted(FORMS))
def test_every_gated_strata_string_field_is_one_the_generator_requires(
    form: str, field: str
) -> None:
    """Both directions in one assertion pair.

    The gate must refuse the entry AND name the field, and the generator must
    refuse the same entry for the same field. A gate-only requirement fails the
    second half (the generator accepts it, so the gate is too strict); a
    generator-only requirement is exactly caretaker#52 and fails the first half.
    """
    entry = copy.deepcopy(FORMS[form])
    del _variant_block(entry)["strata"][field]

    gate = _gate_errors(entry)
    assert any(f"'strata.{field}'" in error for error in gate), gate
    generator = _generator_error(entry)
    assert generator is not None and f"strata.{field}" in generator, generator


@pytest.mark.parametrize("field", STRATA_REQUIRED_PRESENT_FIELDS)
@pytest.mark.parametrize("form", sorted(FORMS))
def test_every_gated_strata_verbatim_field_is_one_the_generator_requires(
    form: str, field: str
) -> None:
    """The presence-only half: copied into the profile, so absence is the defect.

    The gate says ``has no 'strata.<field>'`` and the generator says
    ``required field 'strata.<field>' is missing`` — different words for the same
    rule, which is why the assertion is on the field name and on both refusing.
    """
    entry = copy.deepcopy(FORMS[form])
    del _variant_block(entry)["strata"][field]

    gate = _gate_errors(entry)
    assert any(f"'strata.{field}'" in error for error in gate), gate
    generator = _generator_error(entry)
    assert generator is not None and f"strata.{field}" in generator, generator


@pytest.mark.parametrize("form", sorted(FORMS))
def test_the_entry_engine_is_required_by_both(form: str) -> None:
    """``engine`` sits on the entry, not in the block, and neither side defaults it."""
    entry = copy.deepcopy(FORMS[form])
    del _variant_block(entry)["engine"]

    gate = _gate_errors(entry)
    assert any("'engine'" in error for error in gate), gate
    generator = _generator_error(entry)
    assert generator is not None and "'engine'" in generator, generator


def test_a_non_mapping_strata_block_is_refused_by_both() -> None:
    """The structural refusal is shared too, not only the field list."""
    entry = {"kind": "strata", "engine": "strata", "strata": "not-a-mapping"}

    assert any("mapping 'strata' block" in error for error in _gate_errors(entry))
    generator = _generator_error(entry)
    assert generator is not None and "must be a mapping" in generator, generator
