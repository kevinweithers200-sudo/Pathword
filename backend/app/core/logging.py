"""Structured JSON logging configuration using structlog.

Implements the log schema from §12.1 Observability:
- JSON renderer (insertion-order keys; event appears early)
- UTC ISO-8601 timestamps
- contextvars merge (for request_id, user_id, trace_id, agent, node)
- Redaction of sensitive keys (substring/suffix match); string truncation at 2,000 chars
- Exception info formatted as structured 'exception' field
- stdlib logging (uvicorn.error, sqlalchemy, asyncpg, …) routed through
  structlog.stdlib.ProcessorFormatter so all lines are JSON too.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog
from structlog.types import EventDict, WrappedLogger

from app.core.config import get_settings

# Keys whose names contain any of these substrings (case-insensitive) are redacted.
_REDACT_SUBSTRINGS = frozenset({"password", "secret", "api_key", "authorization", "token"})
_MAX_STR_LEN = 2000


def _redact_and_truncate(
    logger: WrappedLogger,
    method: str,
    event_dict: EventDict,
) -> EventDict:
    """Drop sensitive keys (substring/suffix match) and truncate long string values."""
    keys_to_delete = [
        k for k in event_dict
        if any(sub in k.lower() for sub in _REDACT_SUBSTRINGS)
    ]
    for key in keys_to_delete:
        del event_dict[key]

    for key, value in list(event_dict.items()):
        if isinstance(value, str) and len(value) > _MAX_STR_LEN:
            event_dict[key] = value[:_MAX_STR_LEN] + "...[truncated]"

    return event_dict


def configure_logging() -> None:
    """Configure structlog for JSON output to stdout.

    All stdlib loggers (uvicorn.error, sqlalchemy, asyncpg, …) are routed
    through structlog.stdlib.ProcessorFormatter so their lines are JSON too.
    uvicorn.access is silenced — we emit http.request.completed instead.

    Call once at application/worker startup.
    """
    settings = get_settings()
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    # Processors shared between structlog native calls and the foreign
    # (stdlib) pre-chain — everything except the final renderer.
    pre_chain: list[Any] = [
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        _redact_and_truncate,
        structlog.processors.format_exc_info,
    ]

    # Route ALL stdlib logging through ProcessorFormatter → JSON on stdout.
    formatter = structlog.stdlib.ProcessorFormatter(
        # foreign_pre_chain runs on records that originate outside structlog
        foreign_pre_chain=pre_chain,
        # processor is the final step (renders to JSON string)
        processor=structlog.processors.JSONRenderer(),
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    # Clear any existing handlers (e.g. basicConfig's StreamHandler) so we
    # don't get duplicate plain-text lines alongside our JSON lines.
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(log_level)

    # Silence uvicorn's default access logger — we emit http.request.completed instead
    logging.getLogger("uvicorn.access").disabled = True

    # Configure structlog for native structlog calls.
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            *pre_chain,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )


def bind_node_logger(agent: str, node: str) -> Any:
    """Return a structlog logger with agent/node pre-bound.

    Every LangGraph node should call this at the start of its execution.
    """
    return structlog.get_logger().bind(agent=agent, node=node)


def get_logger(name: str | None = None) -> Any:
    """Convenience wrapper around structlog.get_logger()."""
    return structlog.get_logger(name)
