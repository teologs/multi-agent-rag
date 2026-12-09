"""Run profiles: a named set of setting overrides that selects how the system runs.

A profile changes models, reasoning efforts and the confidence knobs, never secrets, the
database or time limits: a comparison must differ in the one thing it is about. The overrides
are validated by building a new ``Settings`` from them, so a bad value fails before any model
call. ``pipeline_preset`` selects the RAG pipeline (``rag_system.pipeline.PRESETS``), so one
comparison covers RAG patterns as well as models.
"""

import difflib
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from rag_system.config import Settings, get_settings
from rag_system.errors import ConfigurationError
from rag_system.evaluation.dataset import EVAL_DIR

PROFILES_FILE = EVAL_DIR / "profiles.yaml"

ALLOWED_OVERRIDES = frozenset(
    {
        # models per role and their reasoning efforts
        "llm_primary_model",
        "llm_fallback_model",
        "llm_classifier_model",
        "llm_conflict_model",
        "llm_reasoning_effort",
        "llm_reasoning_effort_by_role",
        "llm_fallback_reasoning_effort",
        # the RAG pattern
        "pipeline_preset",
        # confidence and conflict knobs
        "conf_high",
        "conf_low",
        "conf_sim_low",
        "conf_sim_high",
        "conflict_margin",
        "authority_weight_official",
        "authority_weight_wiki",
    }
)


@dataclass(frozen=True)
class Profile:
    """A profile applied to the base settings."""

    name: str
    overrides: Mapping[str, Any]
    settings: Settings
    fingerprint: str


def fingerprint_of(overrides: Mapping[str, Any]) -> str:
    """A short SHA-256 of the overrides; independent of the order the keys were written in."""
    text = json.dumps(overrides, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def read_profiles(path: Path = PROFILES_FILE) -> dict[str, dict[str, Any]]:
    """The raw profiles of the file (name -> overrides); an empty profile may be written as null."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigurationError(f"cannot read the profiles file {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"{path.name} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigurationError(f"{path.name} must map profile names to their settings")
    profiles: dict[str, dict[str, Any]] = {}
    for name, overrides in raw.items():
        if overrides is not None and not isinstance(overrides, dict):
            raise ConfigurationError(f"profile {name!r} must be a mapping of settings")
        profiles[str(name)] = dict(overrides or {})
    return profiles


def _check_keys(name: str, overrides: Mapping[str, Any]) -> None:
    valid = set(Settings.model_fields)
    for key in overrides:
        if key in valid and key not in ALLOWED_OVERRIDES:
            raise ConfigurationError(
                f"profile {name!r}: {key} may not be overridden by a profile "
                f"(allowed: {', '.join(sorted(ALLOWED_OVERRIDES & valid))})"
            )
        if key not in valid:
            if key in ALLOWED_OVERRIDES:
                raise ConfigurationError(
                    f"profile {name!r}: {key} is not available yet "
                    "(the settings have no such field)"
                )
            near = difflib.get_close_matches(key, sorted(ALLOWED_OVERRIDES & valid), n=1)
            hint = f"; did you mean {near[0]}?" if near else ""
            raise ConfigurationError(f"profile {name!r}: unknown setting {key}{hint}")


def apply_overrides(name: str, overrides: Mapping[str, Any], base: Settings) -> Profile:
    """The settings of ``base`` with ``overrides`` on top, validated as a whole."""
    _check_keys(name, overrides)
    try:
        settings = Settings.model_validate({**base.model_dump(), **overrides})
    except ValidationError as exc:
        raise ConfigurationError(f"profile {name!r} gives invalid settings: {exc}") from exc
    return Profile(name, dict(overrides), settings, fingerprint_of(overrides))


def load_profile(name: str, base: Settings, path: Path = PROFILES_FILE) -> Profile:
    """The profile ``name`` of the file applied on ``base``; the error lists the valid names."""
    profiles = read_profiles(path)
    if name not in profiles:
        raise ConfigurationError(
            f"unknown profile {name!r}; valid profiles: {', '.join(sorted(profiles))}"
        )
    return apply_overrides(name, profiles[name], base)


def settings_for_profile(name: str | None) -> Settings:
    """The settings a script runs with: the environment's, with the profile on top if given."""
    base = get_settings()
    return base if name is None else load_profile(name, base).settings
