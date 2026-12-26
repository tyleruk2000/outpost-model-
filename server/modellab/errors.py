"""Errors a person can act on, and how they reach the browser."""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class LabError(Exception):
    """An error to show a person: the message says what happened, the hint what to do."""

    def __init__(self, code: str, message: str, hint: str | None = None, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.status = status


async def _render_lab_error(request: Request, error: LabError) -> JSONResponse:
    body = {"error": {"code": error.code, "message": error.message, "hint": error.hint}}
    return JSONResponse(body, status_code=error.status)


def _field_name(location: tuple) -> str:
    """`("body", "name")` becomes "name"; a missing body, `("body",)`, stays "body"."""
    parts = location[1:] if len(location) > 1 else location
    return ".".join(str(part) for part in parts)


def invalid_request(errors) -> LabError:
    """`invalid_request` naming every field in `errors` (Pydantic's `errors()` list): the
    shape both FastAPI's own validation and a route that validates its body itself reply in."""
    problems = "; ".join(f"{_field_name(item['loc'])}: {item['msg']}" for item in errors)
    return LabError(
        "invalid_request",
        f"The request was not valid ({problems}).",
        "Correct the fields named and try again.",
        status=422,
    )


async def _render_validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
    # FastAPI rejects a request that does not match its route's model before the route
    # runs. Render that in the same shape as a LabError so the browser has one shape to read.
    return await _render_lab_error(request, invalid_request(error.errors()))


logger = logging.getLogger("modellab")


async def _render_unexpected(request: Request, error: Exception) -> JSONResponse:
    # Anything else is a bug (or a damaged file nothing checked for). The traceback goes
    # to the server's log; the browser gets the same shape as any other error, naming
    # only the kind of failure: the exception's own text can quote a file's contents.
    logger.error("Unexpected error answering %s %s", request.method, request.url.path, exc_info=error)
    return await _render_lab_error(
        request,
        LabError(
            "internal_error",
            f"Something went wrong in the lab's server ({type(error).__name__}).",
            "The terminal running the lab shows the details. Try again; if it happens again, it is a bug worth reporting.",
            status=500,
        ),
    )


def install_error_handler(app: FastAPI) -> None:
    """Render every LabError, every request FastAPI rejects as invalid, and any other
    exception a route raises, as `{"error": {"code", "message", "hint"}}` with its status."""
    app.add_exception_handler(LabError, _render_lab_error)
    app.add_exception_handler(RequestValidationError, _render_validation_error)
    app.add_exception_handler(Exception, _render_unexpected)
