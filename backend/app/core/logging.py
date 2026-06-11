"""Structured JSON logging configuration using structlog.

Implements the log schema from §12.1 Observability:
- JSON renderer with sorted keys
- UTC ISO-8601 timestamps
- contextvars merge (for request_id, user_id, trace_id, agent, node)
- Redaction of sensitive keys; string truncation at 2,000 chars
- Exception info formatted as structured 'exception' field
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog
from structlog.types import EventDict, WrappedLogger

from app.core.config import get_settings

_REDACTED_KEYS = frozenset({"password", "authorization", "api_key"})
_MAX_STR_LEN = 2000


def _redact_and_truncate(
    logger: WrappedLogger,
    method: str,
    event_dict: EventDict,
) -> EventDict:
    """Drop sensitive keys and truncate long string values."""
    keys_to_delete = [k for k in event_dict if k.lower() in _REDACTED_KEYS]
    for key in keys_to_delete:
        del event_dict[key]

    for key, value in list(event_dict.items()):
        if isinstance(value, str) and len(value) > _MAX_STR_LEN:
            event_dict[key] = value[:_MAX_STR_LEN] + "...[truncated]"

    return event_dict


def configure_logging() -> None:
    """Configure structlog for JSON output to stdout.

    Call once at application/worker startup.
    """
    settings = get_settings()
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    # Configure stdlib logging (used by uvicorn, sqlalchemy, etc.)
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=log_level,
    )
    # Silence uvicorn's default access logger — we emit http.request.completed instead
    logging.getLogger("uvicorn.access").disabled = True

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        _redact_and_truncate,
        structlog.processors.format_exc_info,
        structlog.processors.JSONRenderer(sort_keys=True),
    ]

    structlog.configure(
        processors=shared_processors,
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
