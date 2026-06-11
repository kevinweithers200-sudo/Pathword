"""Application configuration via pydantic-settings."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# The repo-root ``data/mock`` directory, resolved relative to THIS file for a
# host/dev run (config.py lives at backend/app/core/config.py → 4 parents up is
# the repo root). In the worker container the source tree is copied to ``/app``
# (no ``data/mock`` alongside it) and the corpus is bind-mounted at ``/data/mock``
# instead (§3.5), so the worker compose service overrides ``MOCK_DATA_DIR`` to
# that mount. This default keeps host-side tooling (scripts, the unit connector)
# working with no env set.
_REPO_ROOT_MOCK_DIR: Path = Path(__file__).resolve().parents[3] / "data" / "mock"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # Later file in the tuple wins; backend/.env overrides repo-root .env.
        env_file=("../.env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    openai_api_key: str = ""
    # The LLM backend the provider factory selects; "openai" is the only MVP value.
    llm_provider: str = "openai"
    database_url: str = ""
    redis_url: str = ""
    jwt_secret: str = ""
    app_version: str = "0.1.0"
    log_level: str = "INFO"
    # Directory the ``MockSourceConnector`` streams ``*.json`` mock documents
    # from. Defaults to the repo-relative ``data/mock`` for host/dev use; the
    # worker container sets ``MOCK_DATA_DIR=/data/mock`` because the corpus is
    # bind-mounted there rather than copied into the image (§3.5, P2.7).
    mock_data_dir: str = str(_REPO_ROOT_MOCK_DIR)


@lru_cache
def get_settings() -> Settings:
    return Settings()
