"""FastAPI application factory for the Pathword API."""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Annotated

import structlog
from arq import create_pool
from arq.connections import ArqRedis, RedisSettings
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.responses import Response

from app.core.config import ensure_strong_secrets, get_settings
from app.core.db import dispose_engine, get_db_session, get_sessionmaker, init_engine
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging
from app.core.metrics import http_metrics_middleware, render_metrics


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Configure logging, the DB engine, ARQ enqueue pool, and LLM provider on startup.

    The ARQ redis pool (``app.state.arq_pool``) lets API handlers enqueue worker
    jobs (e.g. the P2.8 ingestion trigger) WITHOUT importing the worker module's
    runtime — the API process only needs the connection, not the job functions.
    It is created from ``REDIS_URL`` and closed on shutdown. If ``REDIS_URL`` is
    unset (e.g. a minimal test harness), the pool is left ``None`` and any handler
    that needs it surfaces a clear error via :func:`app.api.deps.get_arq_pool`.

    The LLM provider (``app.state.provider``) is the :class:`~app.llm.provider.LLMProvider`
    singleton used by the ``POST /api/v1/search`` endpoint (P3.3) to embed query
    text.  It is wired to a :class:`~app.llm.provider.SqlAlchemyLLMCallRecorder`
    that writes ``llm_calls`` rows via the module-level session-maker (each
    recording opens a short-lived session so telemetry never participates in the
    request's session).  Left ``None`` when ``OPENAI_API_KEY`` is unset; the
    ``get_provider`` dependency in the search router surfaces a clean 500 error.

    The LangGraph Postgres checkpointer (``app.state.checkpointer``) is the
    research_agent's multi-turn store (§4.2/§5.3), opened ONCE for the process and
    reused by the chat route (P3.7) per request via ``get_checkpointer`` — so a turn
    does not pay a fresh psycopg connection. ``None`` when no DB is configured or the
    saver could not be created; the chat route then surfaces its own 500 error.
    """
    configure_logging()
    # §13.6: refuse to boot with a weak signing secret (clear, actionable error).
    ensure_strong_secrets(get_settings())
    init_engine()
    logger = structlog.get_logger(__name__)

    redis_url = get_settings().redis_url
    app.state.arq_pool = None
    if redis_url:
        app.state.arq_pool = await create_pool(RedisSettings.from_dsn(redis_url))

    # Build the LLM provider for the API process (used by POST /search, P3.3).
    # Mirrors the worker's startup pattern (worker.py startup hook): construct with
    # a SqlAlchemyLLMCallRecorder bound to the module session-maker so embedding
    # calls are attributed in llm_calls without participating in the request txn.
    app.state.provider = None
    if get_settings().openai_api_key:
        from app.llm import SqlAlchemyLLMCallRecorder, get_provider

        sessionmaker = get_sessionmaker()
        app.state.provider = get_provider(SqlAlchemyLLMCallRecorder(sessionmaker=sessionmaker))

    # Create the LangGraph Postgres checkpointer's tables once (the research_agent's
    # multi-turn store, §4.2/§5.3). They are NOT Alembic-managed (env.py excludes
    # them), so this idempotent setup() is the only place they are created. Then open a
    # ONE long-lived AsyncPostgresSaver for the process and store it on
    # ``app.state.checkpointer`` so the chat route (P3.7) reuses it per request rather
    # than opening a fresh psycopg connection per turn — exposed via the chat router's
    # ``get_checkpointer`` dependency. Guarded by a configured DB and best-effort: a dev
    # boot without the stack must not crash the API (the chat route surfaces its own
    # error if the saver is absent). The AsyncExitStack closes the saver on shutdown.
    #
    # Concurrency: this is ONE shared saver connection for the whole process. The
    # AsyncPostgresSaver serializes every DB op under an internal asyncio.Lock, so
    # concurrent chat turns are safe (no state corruption) but contend on this single
    # connection + single point of failure. A pooled saver is a Phase 6 hardening task.
    app.state.checkpointer = None
    stack = AsyncExitStack()
    if get_settings().database_url:
        try:
            from app.agents.checkpointer import checkpointer_cm, ensure_checkpointer_setup

            await ensure_checkpointer_setup()
            app.state.checkpointer = await stack.enter_async_context(checkpointer_cm())
        except Exception as exc:  # noqa: BLE001 — non-fatal: chat route guards itself.
            await logger.awarning("app.checkpointer_setup_failed", error=str(exc))

    await logger.ainfo("app.startup", version=app.version)
    yield
    await stack.aclose()
    pool: ArqRedis | None = getattr(app.state, "arq_pool", None)
    if pool is not None:
        await pool.aclose()
    await dispose_engine()
    await logger.ainfo("app.shutdown")


def create_app() -> FastAPI:
    """Construct and return the configured FastAPI application."""
    from app.api.v1.router import router as v1_router

    settings = get_settings()
    application = FastAPI(
        title="Pathword API",
        version=settings.app_version,
        docs_url="/api/v1/docs",
        openapi_url="/api/v1/openapi.json",
        redoc_url=None,
        lifespan=lifespan,
    )

    # CORS (§8.6): the browser SPA calls the API directly cross-origin, so the
    # API must echo Access-Control-* for the configured frontend origins. Bearer
    # tokens ride the Authorization header; allow_credentials=True keeps the door
    # open for the Phase-6 HttpOnly refresh-cookie flow (requires explicit origins,
    # never "*").
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["*"],
    )

    # Prometheus (§12): per-request count/latency middleware + the /metrics scrape
    # endpoint (outside /api/v1, excluded from the OpenAPI schema). The route uses
    # the same get_db_session seam tests override, so /metrics works in-process.
    application.middleware("http")(http_metrics_middleware)

    async def _metrics(session: Annotated[AsyncSession, Depends(get_db_session)]) -> Response:
        return await render_metrics(session)

    application.add_api_route("/metrics", _metrics, methods=["GET"], include_in_schema=False)

    register_exception_handlers(application)
    application.include_router(v1_router, prefix="/api/v1")

    return application


app = create_app()
