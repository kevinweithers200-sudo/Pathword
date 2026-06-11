"""Standard error envelope and FastAPI exception handlers (§7.1.2).

Every non-2xx response carries the single envelope shape::

    {"error": {"code": "...", "message": "...", "details": ...}}

``ApiError`` is the domain exception raised throughout the app; the handlers
registered by :func:`register_exception_handlers` translate it (and the
framework's ``RequestValidationError`` / unhandled exceptions) into that shape.
The error code registry lives in §7.1.2 of the plan; the codes used here are
the auth-relevant subset plus the generic validation/internal codes.
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = structlog.get_logger(__name__)

# --- Error code constants (§7.1.2 registry) --------------------------------
VALIDATION_ERROR = "VALIDATION_ERROR"
AUTH_INVALID_CREDENTIALS = "AUTH_INVALID_CREDENTIALS"
AUTH_TOKEN_EXPIRED = "AUTH_TOKEN_EXPIRED"
AUTH_TOKEN_INVALID = "AUTH_TOKEN_INVALID"
FORBIDDEN = "FORBIDDEN"
INTERNAL_ERROR = "INTERNAL_ERROR"


class ApiError(Exception):
    """Domain exception mapped to the §7.1.2 error envelope.

    Args:
        code: Machine-readable code from the §7.1.2 registry.
        message: Human-readable message (safe to surface to the client).
        status: HTTP status code for the response.
        details: Optional structured detail object placed under ``error.details``.
    """

    def __init__(
        self,
        code: str,
        message: str,
        status: int,
        details: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.details = details


def _envelope(
    code: str,
    message: str,
    details: Any | None = None,
) -> dict[str, Any]:
    """Build the §7.1.2 error body. ``details`` is omitted when ``None``."""
    error: dict[str, Any] = {"code": code, "message": message}
    if details is not None:
        error["details"] = details
    return {"error": error}


async def _api_error_handler(_request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status,
        content=_envelope(exc.code, exc.message, exc.details),
    )


async def _validation_error_handler(
    _request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Map Pydantic body/query validation failures to a 422 envelope."""
    fields = [
        {"loc": list(err.get("loc", [])), "message": err.get("msg", "")}
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=_envelope(
            VALIDATION_ERROR,
            "Request validation failed.",
            {"fields": fields},
        ),
    )


async def _unhandled_error_handler(
    _request: Request,
    exc: Exception,
) -> JSONResponse:
    """Catch-all 500 handler that hides internals (§7.1.2 INTERNAL_ERROR)."""
    await logger.aexception("unhandled_exception", error=str(exc))
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=_envelope(INTERNAL_ERROR, "An internal error occurred."),
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register the §7.1.2 envelope handlers on the application."""
    app.add_exception_handler(ApiError, _api_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(
        RequestValidationError,
        _validation_error_handler,  # type: ignore[arg-type]
    )
    app.add_exception_handler(Exception, _unhandled_error_handler)
