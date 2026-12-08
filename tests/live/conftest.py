"""Live tests run with the developer's real configuration, not the fake test settings.

The root ``conftest`` replaces the model settings with fakes for every test. Live tests build
their settings from the project ``.env`` instead (models, reasoning effort, ...), take the key
from ``REAL_OPENAI_API_KEY`` (the explicit opt-in to spend tokens) and apply ``REAL_<SETTING>``
variables on top, for example ``REAL_LLM_PRIMARY_MODEL=gpt-5-mini``.
"""

import os

from dotenv import dotenv_values
from pydantic import SecretStr

from rag_system.config import PROJECT_ENV_FILE, Settings

REAL_PREFIX = "REAL_"
KEY_VARIABLE = "REAL_OPENAI_API_KEY"


def live_settings(**overrides: object) -> Settings:
    """Settings from the project ``.env`` + ``REAL_*`` variables + ``overrides``, real key."""
    fields = set(Settings.model_fields)
    values: dict[str, object] = {
        name.lower(): value
        for name, value in dotenv_values(PROJECT_ENV_FILE).items()
        if value and name.lower() in fields
    }
    values.update(
        {
            name.removeprefix(REAL_PREFIX).lower(): value
            for name, value in os.environ.items()
            if name.startswith(REAL_PREFIX)
            and name != KEY_VARIABLE
            and name.removeprefix(REAL_PREFIX).lower() in fields
        }
    )
    values.update(overrides)
    values["openai_api_key"] = SecretStr(os.environ[KEY_VARIABLE])
    values.setdefault("llm_primary_model", "gpt-5.4-nano")
    values.setdefault("llm_fallback_model", "gpt-5.4-nano")
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]
