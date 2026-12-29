"""Delete lab data from inside the lab's container: preview, typed confirmation, then reset.

The lab-wide reset answers this computer only (`agents/gateway/local_only.py`). In Docker's
default setup a browser on the Docker host reaches the lab through the published port, and
the lab sees it arrive from Docker's network address, so **Settings, Delete lab data**
refuses it. A program inside the container is on the container's own loopback address, so
this one, run there with `COMMAND` on the Docker host, may ask:

1. `GET /api/settings/reset-preview`: the data folder and the entries that would be removed,
   printed in full, and a token that is good for one deletion within five minutes;
2. the person types `DELETE MODEL LAB DATA`, the phrase the reset requires (anything else, no
   answer, closed input or Ctrl-C keeps the data). Input piped in is read as if typed: only the
   exact phrase, spaces around it aside, deletes;
3. `POST /api/settings/reset` with that token and the phrase.

Nothing is deleted in one blind step: the preview is printed before the question, and the
lab itself refuses a reset without a current preview's token. A refusal is printed in the
lab's own words (its message, hint and code).

It talks to `127.0.0.1` only, at the port the lab serves on (`PORT`, else 8321, read as the
lab reads it): the address is fixed here, never read from a setting, and `http.client` uses
no proxy. Inside the container, `docker compose exec` gives it the container's own
environment, so it finds the port the lab was started with. It needs no access token: the
lab never asks one of a loopback connection. Standard library only, so it runs with the
image's Python. Not tried in a container (`docs/docker.md`); tested against a lab the test
suite starts on loopback (`server/tests/test_delete_lab_data.py`).
"""
from __future__ import annotations

import argparse
import http.client
import json
import sys
from collections.abc import Callable
from typing import TextIO

# What a person runs on the Docker host, from the lab's folder (the one with compose.yaml):
# `lab` is the service's name in compose.yaml. The server's refusal, the Settings screen and
# the docs name it with this exact text (tests compare them).
COMMAND = "docker compose exec lab python -m modellab.delete_lab_data"
# The only address this program connects to.
LOOPBACK = "127.0.0.1"
PREVIEW = "/api/settings/reset-preview"
RESET = "/api/settings/reset"
# The phrase the person types, as the lab's reset route requires it (`reset_data.ResetRequest`). It
# is fixed here, not taken from the preview, so no reply can make Enter alone, say, delete.
PHRASE = "DELETE MODEL LAB DATA"
# The deletion can take a while on a large data folder; a preview is quick.
PREVIEW_SECONDS = 60
RESET_SECONDS = 600


class Refused(Exception):
    """The lab answered with an error, or did not answer: the words to print."""


def _port() -> int:
    from modellab.config import default_port
    from modellab.errors import LabError

    try:
        return default_port()
    except LabError as error:
        raise Refused(f"{error.message}\n{error.hint}") from None


def _ask(port: int, method: str, path: str, body: dict | None, timeout: float) -> dict:
    """One request to the lab on loopback; its JSON reply, or `Refused` with the lab's own words."""
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=timeout)
    try:
        payload = None if body is None else json.dumps(body).encode()
        headers = {"Accept": "application/json"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        raw = response.read()
    except (OSError, http.client.HTTPException) as error:
        raise Refused(f"The lab did not answer at {LOOPBACK}:{port} ({error}). Nothing was deleted.\n"
                      "Check that the lab is running (docker compose ps) and try again.") from None
    finally:
        connection.close()
    try:
        reply = json.loads(raw)
    except ValueError:
        reply = None
    if response.status != 200:
        error = reply.get("error") if isinstance(reply, dict) else None
        if not isinstance(error, dict):
            raise Refused(f"The lab answered with status {response.status}.")
        words = [str(error.get("message") or f"The lab answered with status {response.status}.")]
        if error.get("hint"):
            words.append(str(error["hint"]))
        if error.get("code"):
            words.append(f"(code {error['code']})")
        raise Refused("\n".join(words))
    if not isinstance(reply, dict):
        raise Refused(f"The lab's reply to {path} was not what this program expects.")
    return reply


def _show(preview: dict, out: TextIO) -> None:
    out.write(f"Only these entries inside {preview['data_dir']} will be removed:\n")
    for entry in preview["entries"]:
        line = f"  - {entry['label']} ({entry['path']})"
        if entry["path"] == "captures" and entry.get("count") is not None:
            count = entry["count"]
            line += f" · {count} saved recorder {'session' if count == 1 else 'sessions'}"
        out.write(line + "\n")
    out.write("Stop the recorder setup, stop training and cancel dataset jobs and downloads first. "
              "The lab refuses deletion while work is running.\n")


def run(out: TextIO, ask: Callable[[str], str], port: int | None = None) -> int:
    """Preview, ask, reset. 0: deleted, or nothing to delete; 1: not confirmed; 2: the lab refused or did not answer."""
    try:
        port = _port() if port is None else port
        out.write(f"Asking the lab at {LOOPBACK}:{port} what deleting lab data would remove.\n")
        preview = _ask(port, "GET", PREVIEW, None, PREVIEW_SECONDS)
        if not (isinstance(preview.get("data_dir"), str) and isinstance(preview.get("token"), str)
                and isinstance(preview.get("entries"), list) and preview.get("confirmation") == PHRASE):
            raise Refused("The lab's deletion preview was not what this program expects. Nothing was deleted.")
        folder = preview["data_dir"]
        if not preview["entries"]:
            out.write(f"There is no saved lab data to delete in {folder}. Nothing was deleted.\n")
            return 0
        _show(preview, out)
        out.write("This cannot be undone. The preview is good for five minutes; "
                  "a preview made elsewhere in the meantime replaces it.\n")
        out.flush()
        try:
            typed = ask(f"Type {PHRASE} to delete the lab data in {folder}, or press Enter to keep it: ")
        except (EOFError, KeyboardInterrupt):
            typed = ""
            out.write("\n")
        if typed.strip() != PHRASE:
            out.write(f"Nothing was deleted: what was typed is not {PHRASE}.\n")
            return 1
        _ask(port, "POST", RESET, {"token": preview["token"], "confirmation": PHRASE}, RESET_SECONDS)
    except Refused as refused:
        out.write(f"{refused}\n")
        return 2
    out.write("Lab data deleted. Reload any page of the lab that is open.\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="python -m modellab.delete_lab_data",
        description="Delete Model lab's data from inside its container: shows what will be removed, "
                    "asks you to type the confirmation, then deletes. On the Docker host, from the lab's "
                    f"folder, run: {COMMAND}").parse_args(argv)
    return run(sys.stdout, input)


if __name__ == "__main__":
    raise SystemExit(main())
