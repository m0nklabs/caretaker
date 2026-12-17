"""Model → engine variants (issue #46) — the caretaker CONFIG layer only.

One model name may be served by more than one engine, with the engine as a
suffix in the exported model id. The flat entry must stay exactly what it was
(a single llama variant, so no existing models file migrates), which is why the
``engines`` block is additive and optional.

These tests pin, per the issue's operator decisions:

- the exported id set: the bare name plus ``name@engine`` for EVERY variant, the
  default included, and only the bare name for a flat entry;
- the parse rule: split on the LAST ``@``, and only a KNOWN engine tail is a
  suffix — an unknown tail is part of the name, never a silent fallback to the
  default engine;
- bare-name resolution to ``default_engine`` (to the single variant when the
  field is omitted, and to the implicit llama variant for a flat entry);
- the hot-reload gate's structure rules: unknown engine refused by name,
  ``default_engine`` required with more than one variant and required to name
  one of them, ``engines`` next to a flat ``kind``/``path`` refused as
  ambiguous, and a ``strata`` variant held to the same kind rulebook as a flat
  ``kind: strata`` entry (the #43 error, not a parallel one).

The hot-reload side of the same gate (a rejected entry leaves the RUNNING config
untouched, a valid one is published) is pinned in ``test_config_hot_reload.py``,
next to the #43 gate tests it extends.
"""

from __future__ import annotations

from caretaker import config as config_mod
from caretaker.manager_llamacpp import (
    DEFAULT_MODEL_ENGINE,
    KNOWN_MODEL_ENGINES,
    MODEL_ID_ENGINE_SEPARATOR,
    _config_validation_errors,
    exported_model_ids,
    parse_model_id,
    resolve_model_id,
)

LLAMA_PATH = "/home/flip/models/qwen4/qwen4-35b-a3b-Q4_K_M.gguf"
STRATA_DATA_DIR = "/home/flip/models/strata"
# The complete ``strata`` block. ``model`` and ``data_dir`` name the entry; ``cwd``
# and ``tokenizer`` are the engine's own start inputs, and ``gpu``/``layer_split``
# are copied into the profile verbatim (so they only have to be present). The
# profile generator refuses an entry that lacks any of them, so the gate refuses it
# too (caretaker#52). ``tests/test_strata_gate_parity.py`` pins this against the
# generator itself.
STRATA_BLOCK = {
    "model": "UD-Q4_K_XL",
    "data_dir": STRATA_DATA_DIR,
    "cwd": "/home/flip/strata/control",
    "tokenizer": f"{STRATA_DATA_DIR}/packs/qwen4-35b-a3b/tokenizer",
    "gpu": [0, 1],
    "layer_split": "18",
}

# The historical shape every existing models file uses: no ``engines`` at all.
FLAT = {"path": LLAMA_PATH, "context": 32768}

# #43's flat Strata form: a discriminator on the SAME level, still one variant.
FLAT_STRATA = {
    "kind": "strata",
    "engine": "strata",
    "strata": dict(STRATA_BLOCK),
}

# The issue's example, verbatim in structure: one name, two engines, an explicit
# default.
QWEN4 = {
    "default_engine": "llama",
    "engines": {
        "llama": {"path": LLAMA_PATH, "ngl": 99, "kv_type": "q8_0"},
        "strata": {
            "engine": "strata",
            "strata": dict(STRATA_BLOCK),
            "context": 262144,
        },
    },
}

STRATA_VARIANT = {
    "engine": "strata",
    "strata": dict(STRATA_BLOCK),
}

NAME = "qwen4-35b-a3b"
CATALOG = {NAME: QWEN4}


def _errors(models: dict) -> list[str]:
    """Run the hot-reload gate's deep validation over a models mapping."""
    return _config_validation_errors(config_mod.ModelsConfig(models=models, aliases={}))


# ------------------------------------------------- (a) the flat form is untouched
def test_flat_entry_exports_only_its_own_name() -> None:
    """No ``engines`` means ONE llama variant, so the exported id is unchanged."""
    assert exported_model_ids("minimal", FLAT) == ["minimal"]


def test_flat_catalog_validates_green() -> None:
    """The pre-existing shape must not start failing because variants exist."""
    models = {
        "minimal": dict(FLAT),
        "qwen3-4b": {"path": "/home/flip/models/qwen3-4b.gguf"},
        # A flat ``kind: strata`` entry (#43) stays valid next to them.
        "qwen4-gguf": dict(FLAT_STRATA),
    }
    assert _errors(models) == []


def test_flat_entry_resolves_to_the_implicit_llama_variant() -> None:
    assert resolve_model_id("minimal", {"minimal": FLAT}) == ("minimal", DEFAULT_MODEL_ENGINE)


def test_flat_strata_entry_resolves_to_the_strata_engine() -> None:
    """``kind: strata`` (#43) is a strata entry, not a llama one with no path.

    Missing this makes the resolver name an engine that does not serve the
    model — the identity Guardian will route to (review finding 1 on #47).
    """
    assert resolve_model_id("qwen4-gguf", {"qwen4-gguf": FLAT_STRATA}) == (
        "qwen4-gguf",
        "strata",
    )
    assert exported_model_ids("qwen4-gguf", FLAT_STRATA) == ["qwen4-gguf"]


# ------------------------------------------------------- (b) two variants → three ids
def test_two_variants_export_the_bare_name_plus_every_variant() -> None:
    """The bare name (default) AND every suffix, the default included."""
    assert exported_model_ids(NAME, QWEN4) == [
        NAME,
        f"{NAME}{MODEL_ID_ENGINE_SEPARATOR}llama",
        f"{NAME}{MODEL_ID_ENGINE_SEPARATOR}strata",
    ]


def test_valid_two_variant_catalog_validates_green() -> None:
    assert _errors(CATALOG) == []


def test_bare_name_resolves_to_the_declared_default_engine() -> None:
    assert resolve_model_id(NAME, CATALOG) == (NAME, "llama")


def test_bare_name_follows_a_non_llama_default() -> None:
    """The default is a config decision, not "whichever engine is named llama"."""
    entry = {**QWEN4, "default_engine": "strata"}
    assert resolve_model_id(NAME, {NAME: entry}) == (NAME, "strata")


def test_single_variant_needs_no_default_engine_and_is_its_own_default() -> None:
    """``default_engine`` is mandatory only from two variants on (issue #46)."""
    entry = {"engines": {"strata": dict(STRATA_VARIANT)}}
    assert _errors({NAME: entry}) == []
    assert exported_model_ids(NAME, entry) == [NAME, f"{NAME}{MODEL_ID_ENGINE_SEPARATOR}strata"]
    assert resolve_model_id(NAME, {NAME: entry}) == (NAME, "strata")


def test_every_exported_id_resolves_back_to_an_exported_pair() -> None:
    """Round trip: nothing an entry exports resolves to an engine it does not offer."""
    ids = exported_model_ids(NAME, QWEN4)
    for model_id in ids:
        name, engine = resolve_model_id(model_id, CATALOG)
        assert name == NAME
        assert f"{name}{MODEL_ID_ENGINE_SEPARATOR}{engine}" in ids, model_id


# ------------------------------------------------- (c) missing default_engine
def test_two_variants_without_default_engine_are_rejected() -> None:
    broken = {"engines": dict(QWEN4["engines"])}
    errors = _errors({NAME: broken})
    expected = (
        f"model entry {NAME!r} serves 2 engines but has no non-empty string 'default_engine'"
    )
    assert errors == [expected], errors


def test_blank_default_engine_is_treated_as_missing() -> None:
    broken = {**QWEN4, "default_engine": "   "}
    errors = _errors({NAME: broken})
    assert any("default_engine" in error for error in errors), errors


# ------------------------------------------- (d) default_engine names nothing real
def test_default_engine_must_name_an_existing_variant() -> None:
    broken = {**QWEN4, "default_engine": "vulkan"}
    errors = _errors({NAME: broken})
    assert any(
        "default_engine" in error and "vulkan" in error for error in errors
    ), errors


# ----------------------------------------------------- (e) unknown engine, by name
def test_unknown_engine_is_rejected_by_name() -> None:
    broken = {**QWEN4, "engines": {**QWEN4["engines"], "vllm": {"path": LLAMA_PATH}}}
    errors = _errors({NAME: broken})
    assert any("vllm" in error and "unknown engine" in error for error in errors), errors
    assert len(errors) == 1, errors


def test_known_engines_are_the_closed_set_the_issue_names() -> None:
    """This tuple is the contract Guardian's resolver mirrors; keep it closed."""
    assert KNOWN_MODEL_ENGINES == ("llama", "strata", "basalt")


# ------------------------------------- (f) a strata variant obeys the #43 rulebook
def _strata_variant_without(field: str) -> dict:
    """The complete variant with one required ``strata`` field removed."""
    block = {key: value for key, value in STRATA_BLOCK.items() if key != field}
    return {"engine": "strata", "strata": block}


def test_strata_variant_without_data_dir_reports_the_kind_error() -> None:
    broken = {"engines": {"strata": _strata_variant_without("data_dir")}}
    errors = _errors({NAME: broken})
    assert any(
        "strata.data_dir" in error and "engine 'strata'" in error for error in errors
    ), errors


def test_strata_variant_without_engine_reports_the_kind_error() -> None:
    broken = {"engines": {"strata": {"strata": dict(STRATA_BLOCK)}}}
    errors = _errors({NAME: broken})
    assert any(
        "engine 'strata'" in error and "'engine'" in error for error in errors
    ), errors


def test_llama_variant_without_path_reports_the_kind_error() -> None:
    broken = {"engines": {"llama": {"ngl": 99}}}
    errors = _errors({NAME: broken})
    assert any(
        "engine 'llama'" in error and "no non-empty string 'path'" in error for error in errors
    ), errors


def test_engine_variant_that_is_not_a_mapping_is_rejected() -> None:
    broken = {"engines": {"llama": LLAMA_PATH}}
    errors = _errors({NAME: broken})
    assert any("engine 'llama'" in error and "not a mapping" in error for error in errors), errors


# ------------------------ the id namespace: a key may not carry an engine suffix
def test_model_key_ending_in_a_known_engine_suffix_is_rejected() -> None:
    """Otherwise the exported id round-trips to a DIFFERENT model (finding 2 on #47).

    ``minimal@strata`` passes every per-form rule, exports ``minimal@strata``,
    and that id parses as model ``minimal`` on engine ``strata`` — a name that
    may not exist. The gate is the only layer that can keep the namespace
    unambiguous, so it refuses the KEY.
    """
    errors = _errors({"minimal@strata": dict(FLAT)})
    assert any(
        "minimal@strata" in error and "engine suffix" in error and "'minimal'" in error
        for error in errors
    ), errors
    assert len(errors) == 1, errors


def test_engine_variant_entry_with_a_suffixed_key_is_rejected_too() -> None:
    """The rule is about the namespace, not about one form."""
    errors = _errors({f"{NAME}@llama": QWEN4})
    assert any("engine suffix" in error for error in errors), errors


def test_a_separator_that_is_not_a_known_suffix_is_a_legal_name() -> None:
    """Only ``@<known engine>`` collides; ``a@b`` parses as itself, so it is allowed."""
    assert _errors({"a@b": dict(FLAT)}) == []
    assert resolve_model_id("a@b", {"a@b": FLAT}) == ("a@b", DEFAULT_MODEL_ENGINE)


def test_every_exported_id_round_trips_across_all_forms() -> None:
    """The invariant behind both findings: an exported id names the entry that emitted it."""
    catalog = {
        "minimal": dict(FLAT),
        "qwen4-gguf": dict(FLAT_STRATA),
        NAME: QWEN4,
    }
    for name, entry in catalog.items():
        variants = set(entry.get("engines") or {}) or {entry.get("kind", DEFAULT_MODEL_ENGINE)}
        for model_id in exported_model_ids(name, entry):
            resolved_name, engine = resolve_model_id(model_id, catalog)
            assert resolved_name == name, (model_id, resolved_name)
            assert engine in variants, (model_id, engine, variants)


# ------------------------------- (g) the two forms are mutually exclusive, by design
def test_engines_next_to_a_flat_path_is_rejected() -> None:
    broken = {**QWEN4, "path": LLAMA_PATH}
    errors = _errors({NAME: broken})
    assert any(
        "'engines'" in error and "'path'" in error and "one form" in error for error in errors
    ), errors


def test_engines_next_to_a_flat_kind_is_rejected() -> None:
    broken = {**QWEN4, "kind": "llama"}
    errors = _errors({NAME: broken})
    assert any(
        "'engines'" in error and "'kind'" in error and "one form" in error for error in errors
    ), errors


def test_empty_engines_mapping_is_rejected() -> None:
    """``engines: {}`` is neither form; refusing beats exporting a bare name only."""
    errors = _errors({NAME: {"engines": {}}})
    assert any("not a non-empty mapping" in error for error in errors), errors


# --------------------------------------------------------- (h) the parse rule
def test_parse_splits_on_the_last_separator() -> None:
    assert parse_model_id(f"{NAME}@strata") == (NAME, "strata")
    assert parse_model_id("a@b@strata") == ("a@b", "strata")


def test_parse_keeps_a_name_without_a_known_suffix_bare() -> None:
    assert parse_model_id(NAME) == (NAME, None)
    assert parse_model_id("x@y") == ("x@y", None)


def test_unknown_suffix_is_never_defaulted_to_an_engine() -> None:
    """``x@y`` is an unknown NAME, not ``x`` on the default engine (issue #46)."""
    assert resolve_model_id("x@y", CATALOG) == ("x@y", DEFAULT_MODEL_ENGINE)
    assert resolve_model_id(f"{NAME}@strata", CATALOG) == (NAME, "strata")


def test_resolve_accepts_every_known_engine_suffix() -> None:
    for engine in KNOWN_MODEL_ENGINES:
        assert resolve_model_id(f"{NAME}{MODEL_ID_ENGINE_SEPARATOR}{engine}", CATALOG) == (
            NAME,
            engine,
        )

def test_a_basalt_variant_is_accepted_by_the_catalogue() -> None:
    """The engine name is recognised even though another surface launches it.

    Caretaker#66 added `/basalt/ensure` and a `basalt` variant in the models file. Until
    this allowlist entry existed, the hot-reload gate rejected the whole file with
    "unknown engine 'basalt'", so the variant could not be advertised at all — measured on
    the production unit at 04:32Z.
    """
    entry = {
        **QWEN4,
        "default_engine": "strata",
        "engines": {**QWEN4["engines"], "basalt": {"engine": "basalt"}},
    }

    assert _errors({NAME: entry}) == []
    assert f"{NAME}@basalt" in exported_model_ids(NAME, entry)


def test_an_unknown_engine_name_is_still_rejected() -> None:
    """The allowlist grew by one; it did not become a rubber stamp."""
    entry = {
        **QWEN4,
        "default_engine": "strata",
        "engines": {**QWEN4["engines"], "vulkan": {"engine": "vulkan"}},
    }

    errors = _errors({NAME: entry})

    assert any("unknown engine 'vulkan'" in error for error in errors), errors
