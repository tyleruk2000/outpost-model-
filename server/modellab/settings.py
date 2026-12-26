"""The lab's own settings, kept in `<data>/settings.json`.

Each setting has a default, used until the person changes it; the file holds only
what they have changed:

- `openai_api` (default off): whether the OpenAI-compatible chat API under `/v1`
  answers (see `modellab.openai.routes`). Off by default, since it lets any program on
  this machine use the lab's models without the person opening the lab. It records
  what the person wants; it is not a security boundary. Any program on this machine
  could switch it on with the same request the Settings page sends; what keeps other
  machines and web pages out is the loopback Host and Origin check (`modellab.hosts`).

- `mcp_server` (default off): whether the lab's MCP server answers at `/mcp` (see
  `modellab.mcp_server.endpoint`), letting another program read the names, settings and
  recorded losses of its runs and the counts of its datasets. Off by default, and off
  after an upgrade from a file without it. Like `openai_api` it records what the person
  wants and is not a boundary: anything on this machine can already read the data
  folder. The endpoint's own checks (loopback, the access token in network mode, no web
  pages, no proxies) are. It is changed only here, by the person, in Settings; every
  change is in the MCP call log (`modellab.mcp_server.calls`).

- `archive_dir` names the optional archive folder. Its marker id is kept alongside
  it so the lab can recognise the disk, even if it later mounts at another path.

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
DEFAULTS: dict = {"openai_api": False, "mcp_server": False}

# A change reads the file, changes it and writes it back; two at once would lose one.
_lock = threading.Lock()

router = APIRouter()


def read_settings(data_dir: Path, *, opened=None) -> dict:
    """Every setting: what the file holds, and the default for anything it does not.

    A missing file is all defaults. So is a file that cannot be read or is damaged, and
    any value in it of the wrong type: every default is the cautious choice (the API
    stays off), so falling back to it is safe.
    """
    from modellab.catalogue.runtime import read_record, reader_folder

    with reader_folder(data_dir) as reader:
        try:
            if (held := opened if opened is not None else reader) is not None:
                stored = read_record(held, SETTINGS_FILE, 4 * 1024**2)
            else:
                stored = json.loads((Path(data_dir) / SETTINGS_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            stored = {}
    if not isinstance(stored, dict):
        stored = {}
    settings = {
        name: stored[name] if type(stored.get(name)) is type(default) else default
        for name, default in DEFAULTS.items()
    }
    if isinstance(stored.get("archive_dir"), str):
        settings["archive_dir"] = stored["archive_dir"]
        if isinstance(stored.get("archive_id"), str):
            settings["archive_id"] = stored["archive_id"]
    for key in ("storage_locations", "location_benchmarks"):
        if isinstance(stored.get(key), dict):
            settings[key] = stored[key]
    return settings


def _public(settings: dict) -> dict:
    return {name: value for name, value in settings.items() if name not in {"archive_id", "storage_locations", "location_benchmarks"}}


def sync_registry_directory(data_dir: Path) -> None:
    """Persist the registry filename after replacement, propagating any flush failure."""
    descriptor = os.open(data_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def update_settings(data_dir: Path, changes: dict) -> dict:
    """Set the settings named in `changes` and return every setting.

    Written through a temporary file renamed into place, so a reader never sees half a file.
    """
    with _lock:
        settings = {**read_settings(data_dir), **changes}
        if "archive_dir" in changes and changes["archive_dir"] is None:
            settings.pop("archive_dir", None)
            settings.pop("archive_id", None)
        # Later changes to unrelated settings also replace the entire file. Once it
        # contains the ownership journal, each replacement must preserve its durability.
        owns_external_files = "storage_locations" in settings
        path = Path(data_dir) / SETTINGS_FILE
        # In the same folder, so the rename cannot cross file systems.
        handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                file.write(json.dumps(settings, indent=2))
                if owns_external_files:
                    file.flush()
                    os.fsync(file.fileno())
            os.replace(temporary, path)
            if owns_external_files:
                sync_registry_directory(path.parent)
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
    mcp_server: StrictBool | None = None
    archive_dir: str | None = None


@router.get("/api/settings")
def get_settings(request: Request) -> dict:
    """Every setting, with its default where the person has not changed it."""
    return _public(read_settings(request.app.state.data_dir))


@router.put("/api/settings")
def put_settings(body: SettingsUpdate, request: Request) -> dict:
    """Change the settings the body names; returns every setting."""
    data_dir = request.app.state.data_dir
    changes = body.model_dump(exclude_none=True)
    if "mcp_server" not in changes:
        return _public(_change(request, body, changes))
    # The switch may come with any other change, the archive folder's included: logged either way.
    with _switching:
        was = read_settings(data_dir)["mcp_server"]
        settings = _change(request, body, changes)
    if settings["mcp_server"] != was:
        _log_switch(request, settings["mcp_server"])
    return _public(settings)


def _change(request: Request, body: SettingsUpdate, changes: dict) -> dict:
    from modellab.storage import archive_setting, transfer_lock

    data_dir = request.app.state.data_dir
    if "archive_dir" not in body.model_fields_set:
        return update_settings(data_dir, changes)
    # Checking the disk and saving its identity must finish before a copy starts.
    with transfer_lock:
        changes.update(archive_setting(data_dir, body.archive_dir))
        settings = update_settings(data_dir, changes)
    # A disk that was absent at start-up may now hold an interrupted transfer.
    request.app.state.storage.recover()
    return settings


# A switch change and the log entry saying so are made one at a time, so two changes at
# once cannot both be logged as the same change.
_switching = threading.Lock()


def _log_switch(request: Request, on: bool) -> None:
    from modellab.access import loopback
    from modellab.mcp_server import calls

    peer = request.client.host if request.client else ""
    calls.record(request.app, origin="this computer" if loopback(peer) else "network",
                 outcome="switched on" if on else "switched off", reason="Changed in the lab's Settings.")
