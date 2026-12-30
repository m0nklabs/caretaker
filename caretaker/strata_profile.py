"""Generate the Strata run profile for a ``kind: strata`` model entry.

``strata serve`` takes exactly one start input, ``--profile CONFIG.json``, and
that file is Strata's own run-config format. Caretaker generates it, Strata
reads it: there is no second configuration system to keep in sync, and the
generated file is disposable rather than a checked-in artifact.

Contract:

- **Location.** The profile belongs in caretaker's *state* dir, resolved by
  :func:`profiles_dir` (``$XDG_STATE_HOME/caretaker/strata``, falling back to
  ``~/.local/state``). ``config/`` is operator-owned; an agent-generated file
  does not belong beside files an agent may not touch.
- **Byte stability.** Sorted keys, two-space indentation, UTF-8, ``\\n`` line
  endings, and no timestamp or other run-dependent value. Two generations from
  the same entry are byte-identical, so a diff always means a real change.
- **No invention.** Only explicit data becomes a profile field. ``strata.gpu``,
  ``strata.layer_split``, the Strata keys named in :data:`PROFILE_FIELDS` and the
  optional path key named in :data:`LOOP_PROFILE_FIELD` are copied when the entry
  provides them; the module never synthesizes an argv, a model path, a data dir or
  an engine binary. An entry key that is not listed never reaches the profile,
  with one deliberate exception: the entry's ``strata.model_name`` becomes the
  profile's ``model_name`` (see below).
- **The engine route is entry data.** ``strata.exe`` and ``strata.arch`` are copied
  verbatim from the entry; the generator never invents or rewrites an engine route.
  The Qwen4 entries use ``exe: component:strata-q4-lite/strata`` and
  ``arch: qwen4exp_q4_lite``. ``strata-q4-lite`` is the *shape component* name, not
  the removed second program: its active installed package contains the main
  ``strata`` binary (and ``strata-vision``), and Strata's own component resolver
  maps a ``component:`` reference to the active installed engine package. The
  version therefore follows Strata's signed-feed updates; do not pin a version
  path, because it would go stale. ``STRATA_QWEN4_ON_MAIN`` was retired by Strata
  v0.2.34 and is not emitted (caretaker#95; Guardian #233).
- **The engine's two start inputs are required.** ``strata.tokenizer`` and
  ``strata.cwd`` are engine inputs, not entry-side launch options: the engine
  refuses a run config with no tokenizer path, and needs the working directory
  alongside it. A profile that cannot start must fail here, at generation,
  rather than at ``strata serve``.
- **Model name resolution.** The profile's ``model_name`` names the model in
  Strata's own registry. The catalog key is the default; ``strata.model_name``
  overrides it when the entry names one. The override exists because a name the
  engine does not know is *not* reported as a name error — the server silently
  falls back to ``pack/full``, which then dies on a missing ``native_experts``
  file and surfaces as ``strata_wake_timeout``. Note that this profile field is
  not the file name: ``<key>.profile.json`` still uses the catalog key.
- **Fail closed.** Every required field is validated before the first filesystem
  write. A missing or blank value raises :class:`StrataProfileError` naming the
  field; no default is substituted and no half profile is left behind. The
  module checks presence and the entry's own string type; whether a GPU list or
  a layer split is acceptable to the engine remains Strata's verdict, so its
  value semantics are not duplicated here.
- **The Loop file must be there.** ``strata.qwen4_loop`` is the one value this
  module resolves against the filesystem, and the asymmetry is deliberate: the
  engine's own start guard is ``Path(loop).is_file()``, so a key naming a file
  that is missing — or naming a directory — is *silently ignored*, and the run
  falls back to no Loop while the config still claims Loop is on. That is a field
  that does not take part with nothing saying so, which is the one thing a
  fail-closed generator must not emit. The check asks exactly the engine's
  question — no ``expanduser``, no resolve, no relative rebasing — so generator
  and engine cannot disagree about which path was meant; a value that is not
  absolute is refused rather than guessed at, because the engine resolves it
  against the profile's ``cwd``. An entry *without* the key keeps a profile
  without it: absent is the engine's own "Loop off", so a host that has no Loop
  file still produces a valid profile.
- **A file-name-safe catalog key.** ``model_name`` — the parameter, i.e. the
  catalog key that becomes ``<model>.profile.json`` — is validated as one path
  component in UTF-8 *bytes*, not characters: C0 control characters (including
  NUL) are refused, and the length is bounded so that both
  ``<model>.profile.json`` and the temporary name :func:`tempfile.mkstemp`
  builds fit within :data:`FILENAME_MAX_BYTES`. An unacceptable name raises
  :class:`StrataProfileError` before ``target_dir`` is created, so a name that
  cannot become a file leaves nothing on disk.

This module only returns the path. Wiring it to ``StrataServerProcess`` — the
per-start ``profile=`` parameter from caretaker#43 — happens in the caller and
is deliberately not imported here: the generator never touches the engine.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

#: Suffix of every generated profile: ``<model>.profile.json``.
PROFILE_SUFFIX = ".profile.json"

#: Longest single file-name component common Linux filesystems accept, in bytes
#: (``NAME_MAX``). The limit is a byte count, so a non-ASCII name can exceed it
#: while its character count still looks small.
FILENAME_MAX_BYTES = 255

#: Bytes :func:`generate_profile` adds around the model name in the *longest*
#: name it constructs: the temporary ``.{name}.profile.json.<random>.tmp`` that
#: :func:`tempfile.mkstemp` creates. CPython's mkstemp random component is eight
#: characters; the boundary test in ``tests/test_strata_profile.py`` runs a real
#: mkstemp at exactly this limit, so a change in that length fails the suite
#: instead of the write.
_GENERATED_NAME_OVERHEAD_BYTES = (
    len(".") + len(PROFILE_SUFFIX) + len(".") + 8 + len(".tmp")
)

#: Longest model name, in UTF-8 bytes, whose destination name and temporary name
#: both stay within :data:`FILENAME_MAX_BYTES`.
MAX_MODEL_NAME_BYTES = FILENAME_MAX_BYTES - _GENERATED_NAME_OVERHEAD_BYTES

#: Strata run-config keys copied verbatim from the entry's ``strata`` block when
#: the entry names them. The list is deliberately closed: anything else in the
#: entry is entry-side launch material (or a typo) and never reaches the profile.
#: ``cwd`` and ``tokenizer`` are required as well — see
#: :data:`_REQUIRED_ENGINE_FIELDS`, which is why a profile always carries them.
PROFILE_FIELDS = (
    "arch",
    "args",
    "args_derived",
    "cwd",
    "exe",
    "host",
    "log",
    "port",
    "tokenizer",
)

#: Required entry fields that become same-named profile keys.
_PASSTHROUGH_FIELDS = ("gpu", "layer_split")

#: Optional profile key carrying the Loop adapter's file path. The engine reads it
#: as its single Loop switch (``qwen4_family.LOOP_CONFIG_KEY``): present means Loop
#: is on and the value is the file handed to the engine, absent means off. It is
#: deliberately not in :data:`PROFILE_FIELDS` — that tuple is copied verbatim and
#: unvalidated, while this value is a path the engine opens, so it is validated by
#: :func:`_optional_string` and then by :func:`_require_existing_file`.
LOOP_PROFILE_FIELD = "qwen4_loop"

#: Required ``strata`` fields that also reach the profile, because they are
#: engine *inputs* rather than entry-side launch options. Without a tokenizer
#: path the engine refuses the run config outright, and ``cwd`` is required
#: alongside it, so an entry missing either one can only produce a profile that
#: fails at start — which is exactly what this module must not do.
_REQUIRED_ENGINE_FIELDS = ("cwd", "tokenizer")


class StrataProfileError(ValueError):
    """A model entry cannot produce a complete Strata profile.

    Raised before any filesystem write, so the caller can report a configuration
    error without a partially written profile behind it.
    """


def profiles_dir() -> Path:
    """Return the state dir caretaker generates Strata profiles in.

    ``$XDG_STATE_HOME/caretaker/strata`` when the variable is a non-empty
    absolute path, ``~/.local/state/caretaker/strata`` otherwise. The XDG base
    is deliberately ignored when it is relative: the specification requires an
    absolute path, and a relative one would make the output depend on the
    caller's working directory.
    """
    raw = os.environ.get("XDG_STATE_HOME", "")
    if raw and Path(raw).is_absolute():
        base = Path(raw)
    else:
        base = Path.home() / ".local" / "state"
    return base / "caretaker" / "strata"


def _require_model_name(model_name: str) -> None:
    if not isinstance(model_name, str) or not model_name.strip():
        raise StrataProfileError("model_name must be a non-empty string")
    if model_name in (".", "..") or "/" in model_name or "\\" in model_name:
        raise StrataProfileError(
            f"model_name {model_name!r} must be a plain file name without path separators"
        )
    for position, char in enumerate(model_name):
        if ord(char) < 0x20:
            # repr() keeps the character represented in the message; a literal
            # NUL or newline would break the log line the caller prints.
            raise StrataProfileError(
                f"model_name {model_name!r} contains the control character "
                f"{char!r} at position {position}; it cannot become a file name"
            )
    try:
        measured = len(model_name.encode("utf-8"))
    except UnicodeEncodeError:
        raise StrataProfileError(
            f"model_name {model_name!r} cannot be encoded as UTF-8"
        ) from None
    if measured > MAX_MODEL_NAME_BYTES:
        raise StrataProfileError(
            f"model_name {model_name!r} is {measured} bytes; the limit is "
            f"{MAX_MODEL_NAME_BYTES} bytes, because the generated profile name and "
            f"its temporary name must fit within {FILENAME_MAX_BYTES} bytes"
        )


def _require_mapping(value: Any, field: str, model_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise StrataProfileError(
            f"model entry {model_name!r} (kind: strata): {field!r} must be a mapping, "
            f"got {type(value).__name__}"
        )
    return value


def _require_string(
    block: Mapping[str, Any], key: str, field: str, model_name: str
) -> None:
    value = block.get(key)
    if not isinstance(value, str) or not value.strip():
        raise StrataProfileError(
            f"model entry {model_name!r} (kind: strata): required field {field!r} "
            "is missing or not a non-empty string"
        )


def _require_present(
    block: Mapping[str, Any], key: str, field: str, model_name: str
) -> Any:
    value = block.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise StrataProfileError(
            f"model entry {model_name!r} (kind: strata): required field {field!r} "
            "is missing"
        )
    return value


def _optional_string(
    block: Mapping[str, Any], key: str, field: str, model_name: str
) -> str | None:
    """Return ``block[key]`` when the entry names it, ``None`` when it is absent.

    Presence is what selects the behaviour, so an entry that carries the key
    with a ``None``, a blank or a non-string value is refused instead of read as
    "absent": falling back to the default is precisely the silent substitution
    an explicit override exists to prevent.
    """
    if key not in block:
        return None
    value = block[key]
    if not isinstance(value, str) or not value.strip():
        raise StrataProfileError(
            f"model entry {model_name!r} (kind: strata): optional field {field!r} "
            f"must be a non-empty string when present, got {value!r}"
        )
    return value


def _require_existing_file(value: str, field: str, model_name: str) -> str:
    """Return ``value`` when it names an existing file; raise otherwise.

    The engine's start guard is ``Path(loop).is_file()`` and a value that fails it
    is skipped without a word, so this asks the same question with the same
    spelling: no ``expanduser``, no ``resolve``, no rebasing of a relative path.
    Anything else would validate one path and let the engine open another.

    A relative value is refused rather than interpreted. The engine runs with the
    profile's ``cwd`` as its working directory and resolves a relative path against
    *that*, while this function would resolve it against the caretaker process's
    directory — so a relative Loop path is a check of one file naming another. The
    two must agree, which means the value has to be absolute.

    A directory and a path that is simply not there get different messages: both
    are silent fallbacks in the engine, and the operator needs to know which.
    """
    path = Path(value)
    if not path.is_absolute():
        raise StrataProfileError(
            f"model entry {model_name!r} (kind: strata): optional field {field!r} "
            f"must be an absolute path when present, got {value!r}; the engine opens "
            "it relative to the profile's cwd, so a relative value here would name a "
            "different file there"
        )
    try:
        if path.is_file():
            return value
        detail = "is a directory, not a file" if path.is_dir() else "does not exist"
    except (OSError, ValueError) as exc:
        # A value the OS cannot even stat (an embedded NUL, a name over the
        # limit) is still this module's typed error, never a raw exception.
        detail = f"cannot be inspected ({exc})"
    raise StrataProfileError(
        f"model entry {model_name!r} (kind: strata): optional field {field!r} "
        f"names {value!r}, which {detail}"
    )


def _profile_from_entry(entry: Mapping[str, Any], model_name: str) -> dict[str, Any]:
    """Validate the entry and build the profile dict.

    The only filesystem access here is the ``stat`` behind
    :func:`_require_existing_file` for the Loop file; every other value is entry
    data. Nothing is written, so a refusal still leaves the target dir untouched.
    """
    kind = entry.get("kind")
    if kind != "strata":
        raise StrataProfileError(
            f"model entry {model_name!r}: field 'kind' must be 'strata', got {kind!r}"
        )
    # The engine choice is entry-side and required, but Strata's run config names
    # its binary in "exe" — this module never derives that from "engine".
    _require_string(entry, "engine", "engine", model_name)
    strata = _require_mapping(entry.get("strata"), "strata", model_name)
    # Required by the tuning session's schema. Neither key exists in a Strata run
    # config, and this module does not synthesize the argv that points into
    # data_dir: requiring them keeps the entry complete without guessing paths.
    _require_string(strata, "model", "strata.model", model_name)
    _require_string(strata, "data_dir", "strata.data_dir", model_name)
    # Engine inputs a profile needs before it can start at all. Validated like
    # the two identity fields above, then copied by the PROFILE_FIELDS loop.
    for field in _REQUIRED_ENGINE_FIELDS:
        _require_string(strata, field, f"strata.{field}", model_name)

    # The catalog key names the model by default; an entry-side override wins,
    # because the engine resolves its *registered* name and reports a mismatch
    # nowhere — it falls back to pack/full and the start times out instead.
    profile: dict[str, Any] = {"model_name": model_name}
    override = _optional_string(strata, "model_name", "strata.model_name", model_name)
    if override is not None:
        profile["model_name"] = override
    for field in _PASSTHROUGH_FIELDS:
        profile[field] = _require_present(strata, field, f"strata.{field}", model_name)
    for field in PROFILE_FIELDS:
        if field in strata:
            profile[field] = strata[field]
    # The Loop switch: absent stays absent (the engine's own "off"), present has to
    # name a file the engine can actually open — see the module docstring.
    loop = _optional_string(
        strata, LOOP_PROFILE_FIELD, f"strata.{LOOP_PROFILE_FIELD}", model_name
    )
    if loop is not None:
        profile[LOOP_PROFILE_FIELD] = _require_existing_file(
            loop, f"strata.{LOOP_PROFILE_FIELD}", model_name
        )
    return profile


def generate_profile(
    entry: Mapping[str, Any], model_name: str, target_dir: Path
) -> Path:
    """Write the Strata run profile for ``entry`` and return its path.

    ``target_dir`` is the directory the caller owns for generated profiles —
    :func:`profiles_dir` for the real state dir, a temporary directory in tests.
    The file is named ``<model_name>.profile.json``. A profile is written only
    after the whole entry has validated, and the write itself is atomic, so a
    failed generation leaves no profile behind. An unacceptable ``model_name`` —
    a path separator, a C0 control character, or a UTF-8 length above
    :data:`MAX_MODEL_NAME_BYTES` — raises :class:`StrataProfileError` before
    ``target_dir`` is created, so nothing reaches the disk.

    Passing ``target_dir=config/…`` is the caller's mistake: this module never
    defaults to the operator-owned config dir.
    """
    _require_model_name(model_name)
    if not isinstance(entry, Mapping):
        raise StrataProfileError(
            f"model entry {model_name!r} must be a mapping, got {type(entry).__name__}"
        )
    profile = _profile_from_entry(entry, model_name)

    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{model_name}{PROFILE_SUFFIX}"
    payload = json.dumps(profile, indent=2, sort_keys=True, ensure_ascii=False) + "\n"

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=target
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return path
