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
    # Feature flag for the optional gpt-5-mini listwise reranker (§6.3.3). When
    # True (the default), the ``rerank`` stage scores the fused top-24 candidates
    # with ModelRole.RERANK and keeps the best 8; when False it is a pass-through
    # RRF cut to 8. Read by ``app.rag.rerank`` (RERANK_ENABLED). A rerank failure
    # always falls back to the RRF cut, so this only toggles the LLM round-trip.
    rerank_enabled: bool = True
    database_url: str = ""
    # SQLAlchemy connection-pool sizing for the shared async engine (init_engine).
    # Sized for the WORKER, whose demand is the worst case (IMPORTANT I1): at
    # max_jobs=8 each ingest_document holds its graph session AND the llm_calls
    # recorder opens a SECOND concurrent session per LLM call, so peak ≈ 2*max_jobs
    # = 16 checkouts. SQLAlchemy's defaults (pool_size=5 + max_overflow=10 = 15
    # ceiling) sit BELOW that, so a checkout could block up to pool_timeout (30s)
    # then raise an opaque QueuePool TimeoutError (not LLMRetryableError, so the
    # graph's retry never sees it). pool_size=12 + max_overflow=12 = 24 clears
    # 2*max_jobs with slack. The API process has far lower concurrency, so these
    # worker-sized defaults are pure headroom there; both stay well under Postgres
    # max_connections=100 (the /health route uses its own NullPool engine — not
    # this one — so it is unaffected). Override per-process via env if ever needed.
    db_pool_size: int = 12
    db_max_overflow: int = 12
    redis_url: str = ""
    jwt_secret: str = ""
    app_version: str = "0.1.0"
    log_level: str = "INFO"
    # Directory the ``MockSourceConnector`` streams ``*.json`` mock documents
    # from. Defaults to the repo-relative ``data/mock`` for host/dev use; the
    # worker container sets ``MOCK_DATA_DIR=/data/mock`` because the corpus is
    # bind-mounted there rather than copied into the image (§3.5, P2.7).
    mock_data_dir: str = str(_REPO_ROOT_MOCK_DIR)
    # Browser origins allowed to call the API directly (§8.6: the SPA calls the
    # backend cross-origin, so CORS is REQUIRED). Comma-separated; defaults cover
    # the compose frontend (:3000) and the Playwright e2e server (:3100), both
    # localhost + 127.0.0.1. Override via CORS_ALLOW_ORIGINS for other deployments.
    cors_allow_origins: str = (
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:3100,http://127.0.0.1:3100"
    )

    # §13.1: the refresh token rides an httpOnly cookie. ``Secure`` is REQUIRED by
    # the spec; ``localhost`` is a secure context so it works for the local demo over
    # http. This flag exists only so a non-HTTPS, non-localhost transport (e.g. a
    # bespoke integration harness) can disable ``Secure`` if ever needed — production
    # and the local demo keep it True.
    cookie_secure: bool = True

    # Port the ARQ worker exposes its Prometheus metrics on (§12). Scraped by the
    # ``observability`` compose profile; not required for the platform to function.
    worker_metrics_port: int = 9191

    # Optional Langfuse LLM tracing (§12). When BOTH keys are set (and the SDK is
    # installed) the graph emits a span per node; otherwise tracing is a no-op and
    # the platform is fully functional (NFR-10). ``langfuse_host`` defaults to the
    # compose service when blank.
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""

    # Max psycopg connections in the research_agent's checkpointer pool (§4.2). The
    # pool replaces the single shared saver connection so concurrent chat turns no
    # longer serialize through (or fail over) one connection.
    checkpointer_pool_size: int = 8

    @property
    def cors_origins_list(self) -> list[str]:
        """The parsed, de-blanked list of allowed CORS origins."""
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


# §13.6 security pass: the HS256 signing secret must be long enough that brute
# force is infeasible. Enforced at startup (not at Settings construction, so the
# test harness and tooling can still import the app with a weak/empty secret).
MIN_JWT_SECRET_LENGTH = 32


def ensure_strong_secrets(settings: Settings) -> None:
    """Fail fast at boot if ``JWT_SECRET`` is too weak (§13.1/§13.6).

    Raises:
        RuntimeError: with a clear, actionable message if ``JWT_SECRET`` is
            shorter than :data:`MIN_JWT_SECRET_LENGTH` characters.
    """
    if len(settings.jwt_secret) < MIN_JWT_SECRET_LENGTH:
        raise RuntimeError(
            f"JWT_SECRET must be at least {MIN_JWT_SECRET_LENGTH} characters "
            f"(got {len(settings.jwt_secret)}). Set a strong JWT_SECRET in .env "
            "before starting the API."
        )
