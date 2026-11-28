"""Errors a person can act on, and how they reach the browser."""

from fastapi import FastAPI, Request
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


def install_error_handler(app: FastAPI) -> None:
    """Render every LabError as `{"error": {"code", "message", "hint"}}` with its status."""
    app.add_exception_handler(LabError, _render_lab_error)
