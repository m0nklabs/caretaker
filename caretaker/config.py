"""Configuration loading for caretaker.

Each caretaker reads *its own* host-local ``models.local.settings.yaml`` (the
shared settings source; see PLAN.md §0 / AGENTS.md). This module only locates
the file and surfaces its ``models`` + ``aliases`` blocks — there is no
lifecycle logic here yet.

The file path is resolved via ``CARETAKER_MODELS_FILE`` (env var); when unset
it defaults to a relative ``models.local.settings.yaml`` in the working
directory. No absolute, deployment-specific paths are hardcoded in this repo.
The live file is host-local and gitignored; this repository ships only
``models.example.settings.yaml``, which documents the expected shape.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, TypedDict

import yaml

MODELS_FILE_ENV = "CARETAKER_MODELS_FILE"
# Relative default; the systemd unit (deploy/systemd) sets CARETAKER_MODELS_FILE
# to the operator's chosen location. Never hardcode absolute paths here. Live
# models.*.settings.yaml files are gitignored — only examples are tracked.
DEFAULT_MODELS_FILE = "models.local.settings.yaml"


class ModelsConfig(TypedDict):
    models: dict[str, dict[str, Any]]
    aliases: dict[str, str]


class ModelsConfigError(RuntimeError):
    """Raised when models.local.settings.yaml cannot be located or parsed."""


COMFYUI_URL_ENV = "CARETAKER_COMFYUI_URL"
DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"


def models_file_path() -> Path:
    """Resolve the models config path from ``CARETAKER_MODELS_FILE``.

    Falls back to the relative ``DEFAULT_MODELS_FILE`` in the current working
    directory when the env var is unset. The result is *not* validated for
    existence here — see :func:`load_models_config`.
    """
    raw = os.environ.get(MODELS_FILE_ENV, DEFAULT_MODELS_FILE)
    return Path(raw)


def comfyui_url(config_path: str | os.PathLike[str] | None = None) -> str:
    """Resolve the ComfyUI URL caretaker politely asks to free GPU memory.

    Precedence: ``CARETAKER_COMFYUI_URL`` env override (explicit), then the
    ``services.comfyui_url`` key in the caretaker's own settings YAML, then the
    ``http://127.0.0.1:8188`` default (mirrors the guardian's
    ``global.settings.yaml`` shapes). File read errors fall back to the default
    — this is a best-effort co-existence call, never a hard deployment dep.
    """
    env_value = os.environ.get(COMFYUI_URL_ENV)
    if env_value:
        return env_value
    path = Path(config_path) if config_path is not None else models_file_path()
    try:
        with path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        url = (data.get("services") or {}).get("comfyui_url")
        if isinstance(url, str) and url:
            return url
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        pass
    return DEFAULT_COMFYUI_URL


def load_models_config(config_path: str | os.PathLike[str] | None = None) -> ModelsConfig:
    """Load ``models.local.settings.yaml`` and return its models/aliases.

    ``config_path`` is optional (defaults to :func:`models_file_path`, i.e. the
    ``CARETAKER_MODELS_FILE`` resolution) so callers can load a specific file,
    e.g. the manager's injected ``config_path``. The default path is *not*
    validated for existence here — see :class:`ModelsConfigError`.

    Returns a :class:`ModelsConfig` typed dict with ``models`` (name → config)
    and ``aliases`` (alias → canonical model). Raises
    :class:`ModelsConfigError` when the file is missing or unparseable.
    """
    path = Path(config_path) if config_path is not None else models_file_path()
    try:
        with path.open(encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
        data = {} if loaded is None else loaded
    except FileNotFoundError:
        raise ModelsConfigError(
            f"models config file not found at {path!s}; "
            f"set {MODELS_FILE_ENV} to point at this host's "
            "models.local.settings.yaml (models.example.settings.yaml "
            "documents the expected shape)"
        ) from None
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ModelsConfigError(f"failed to read/parse {path!s}: {exc}") from exc
    if not isinstance(data, dict):
        raise ModelsConfigError(
            f"models config file {path!s} must be a YAML mapping, "
            f"got {type(data).__name__}"
        )
    models = data.get("models")
    if models is None:
        models = {}
    aliases = data.get("aliases")
    if aliases is None:
        aliases = {}
    if not isinstance(models, dict) or not isinstance(aliases, dict):
        raise ModelsConfigError(
            f"models config file {path!s} must have 'models' and 'aliases' as mappings"
        )
    return ModelsConfig(models=models, aliases=aliases)