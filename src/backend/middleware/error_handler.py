"""
middleware/error_handler.py — Sanitized Exception Handling Middleware
======================================================================
Intercepts validation errors, HTTP exceptions, and uncaught server errors,
returning standardized JSON error envelopes while masking internal system paths.
"""

from fastapi import Request, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.backend.core.logging_config import logger


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Handles standard HTTP exceptions with structured error payloads."""
    logger.warning(f"HTTP {exc.status_code} on {request.method} {request.url.path}: {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": {
                "status_code": exc.status_code,
                "message": exc.detail,
                "type": "HTTPException"
            }
        },
        headers=getattr(exc, "headers", None),
    )


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Sanitizes Pydantic validation errors for client consumption."""
    sanitized_errors = []
    for err in exc.errors():
        field_loc = " -> ".join([str(loc) for loc in err.get("loc", [])])
        sanitized_errors.append({
            "field": field_loc,
            "issue": err.get("msg", "Invalid value"),
            "type": err.get("type", "value_error")
        })

    logger.warning(
        f"Validation error on {request.method} {request.url.path}: "
        f"{len(sanitized_errors)} invalid field(s)"
    )

    return JSONResponse(
        status_code=422,
        content={
            "success": False,
            "error": {
                "status_code": 422,
                "message": "Transaction payload validation failed.",
                "type": "ValidationError",
                "details": sanitized_errors
            }
        }
    )


async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Masks unhandled exceptions and prevents system path leaks."""
    logger.error(
        f"Unhandled server error on {request.method} {request.url.path}: {str(exc)}",
        exc_info=True
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "error": {
                "status_code": 500,
                "message": "An internal server error occurred while processing the transaction request.",
                "type": "InternalServerError"
            }
        }
    )
