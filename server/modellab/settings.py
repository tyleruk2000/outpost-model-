"""The lab's own settings, kept in `<data>/settings.json`.

Each setting has a default, used until the person changes it; the file holds only
what they have changed. Today there is one:

- `openai_api` (default off): whether the OpenAI-compatible chat API under `/v1`
  answers (see `modellab.openai.routes`). Off by default, since it lets any program on
  this machine use the lab's models without the person opening the lab. It records
  what the person wants; it is not a security boundary. Any program on this machine
  could switch it on with the same request the Settings page sends; what keeps other
  machines and web pages out is the loopback Host and Origin check (`modellab.hosts`).

`GET /api/settings` gives every setting; `PUT /api/settings` changes the ones it names.
"""

import json
import os
import tempfile
import threading
from pathlib import Path

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, StrictBool

SETTINGS_FILE = "settings.json"
DEFAULTS: dict = {"openai_api": False}

# A change reads the file, changes it and writes it back; two at once would lose one.
_lock = threading.Lock()

router = APIRouter()


def read_settings(data_dir: Path) -> dict:
    """Every setting: what the file holds, and the default for anything it does not.

    A missing file is all defaults. So is a file that cannot be read or is damaged, and
    any value in it of the wrong type: every default is the cautious choice (the API
    stays off), so falling back to it is safe.
    """
    try:
        stored = json.loads((Path(data_dir) / SETTINGS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stored = {}
    if not isinstance(stored, dict):
        stored = {}
    return {
        name: stored[name] if type(stored.get(name)) is type(default) else default
        for name, default in DEFAULTS.items()
    }


def update_settings(data_dir: Path, changes: dict) -> dict:
    """Set the settings named in `changes` and return every setting.

    Written through a temporary file renamed into place, so a reader never sees half a file.
    """
    with _lock:
        settings = {**read_settings(data_dir), **changes}
        path = Path(data_dir) / SETTINGS_FILE
        # In the same folder, so the rename cannot cross file systems.
        handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                file.write(json.dumps(settings, indent=2))
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
        return settings


class SettingsUpdate(BaseModel):
    """The settings to change; a setting left out keeps its value."""

    # A misspelt setting is refused rather than ignored, so a change never silently fails.
    model_config = ConfigDict(extra="forbid")

    # Strict: only true or false. Otherwise "yes", "off" or 1 would be read as a choice.
    openai_api: StrictBool | None = None


@router.get("/api/settings")
def get_settings(request: Request) -> dict:
    """Every setting, with its default where the person has not changed it."""
    return read_settings(request.app.state.data_dir)


@router.put("/api/settings")
def put_settings(body: SettingsUpdate, request: Request) -> dict:
    """Change the settings the body names; returns every setting."""
    return update_settings(request.app.state.data_dir, body.model_dump(exclude_none=True))
