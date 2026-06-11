"""Application configuration via pydantic-settings."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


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


@lru_cache
def get_settings() -> Settings:
    return Settings()
