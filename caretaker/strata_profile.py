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
  ``strata.layer_split`` and the Strata keys named in :data:`PROFILE_FIELDS` are
  copied when the entry provides them; the module never synthesizes an argv, a
  model path, a data dir or an engine binary. An entry key that is not listed
  never reaches the profile.
- **Fail closed.** Every required field is validated before the first filesystem
  write. A missing or blank value raises :class:`StrataProfileError` naming the
  field; no default is substituted and no half profile is left behind. The
  module checks presence and the entry's own string type; whether a GPU list or
  a layer split is acceptable to the engine remains Strata's verdict, so its
  value semantics are not duplicated here.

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

#: Strata run-config keys copied verbatim from the entry's ``strata`` block when
#: the entry names them. The list is deliberately closed: anything else in the
#: entry is entry-side launch material (or a typo) and never reaches the profile.
PROFILE_FIELDS = ("arch", "args", "args_derived", "exe", "host", "log", "port")

#: Required entry fields that become same-named profile keys.
_PASSTHROUGH_FIELDS = ("gpu", "layer_split")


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


def _profile_from_entry(entry: Mapping[str, Any], model_name: str) -> dict[str, Any]:
    """Validate the entry and build the profile dict; no filesystem access."""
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

    profile: dict[str, Any] = {"model_name": model_name}
    for field in _PASSTHROUGH_FIELDS:
        profile[field] = _require_present(strata, field, f"strata.{field}", model_name)
    for field in PROFILE_FIELDS:
        if field in strata:
            profile[field] = strata[field]
    return profile


def generate_profile(
    entry: Mapping[str, Any], model_name: str, target_dir: Path
) -> Path:
    """Write the Strata run profile for ``entry`` and return its path.

    ``target_dir`` is the directory the caller owns for generated profiles —
    :func:`profiles_dir` for the real state dir, a temporary directory in tests.
    The file is named ``<model_name>.profile.json``. A profile is written only
    after the whole entry has validated, and the write itself is atomic, so a
    failed generation leaves no profile behind.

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