"""Errors a person can act on, and how they reach the browser."""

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


async def _render_validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
    # FastAPI rejects a request that does not match its route's model before the route
    # runs. Render that in the same shape as a LabError so the browser has one shape to read.
    problems = "; ".join(f"{_field_name(item['loc'])}: {item['msg']}" for item in error.errors())
    return await _render_lab_error(
        request,
        LabError(
            "invalid_request",
            f"The request was not valid ({problems}).",
            "Correct the fields named and try again.",
            status=422,
        ),
    )


def install_error_handler(app: FastAPI) -> None:
    """Render every LabError, and every request FastAPI rejects as invalid,
    as `{"error": {"code", "message", "hint"}}` with its status."""
    app.add_exception_handler(LabError, _render_lab_error)
    app.add_exception_handler(RequestValidationError, _render_validation_error)
