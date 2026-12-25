"""Sending a run made here to a machine: what would leave, the person's confirmation, and
the short sequence the open page drives (task 9 of the fleet plan).

**Preview** (`preview`): the local run must be an ordinary GPT run whose dataset and
tokeniser are still exactly what it trained on. The machine is asked `hello` and `have`
(two exchanges, the only ones a preview makes). The run is checked against the limits a
machine holds a run from a control lab to (`run_limits.check_size`: its context, batch,
steps, parameters and memory estimate against the memory `hello` reported); a run past
them is refused here, before any export. If the machine lacks the dataset, its
export ZIP is made here by the lab's ordinary export child into
`fleet/outbox/<request id>/dataset.zip` (folder 0700, file 0600) and measured, and
checked against the machine's limit and the ZIP bounds a machine applies, before
anything leaves. The answer lists exactly what would leave this computer (the dataset
with its size, passages, source labels, document count and private mark; the
tokeniser with its kind, size and private mark, private whenever the text it was fitted
on is; the settings, the run's name and this lab's name), to which machine and address,
the address kind (`loopback`, `private` or `other`, judged on what the name resolved to
for this preview) and that the traffic is signed but readable on the network path.

The request id is made here, once per send, and written with the preview in
`fleet/sends/<request id>.json` before any byte of data or settings leaves; every later
step of this send uses it, so a retry, a crash or a double click never queues a second
run (the machine keys run creation by it). The preview's `confirmation` is the SHA-256
of what was shown and what it was made from (the dataset's identity, the export's hash,
the machine's pinned identity, address and key id); sending must return it, and is
refused (`fleet_send_changed`) if any of that changed since, or if the preview is older
than `PREVIEW_SECONDS`.

**Confirming** (`confirm`) makes no exchange: it checks the confirmation, the device
(`auto` or one the machine reported), that the person chose to send the data when it is
needed (`fleet_data_needed`), and, when the dataset or the tokeniser is private, the
explicit private confirmation of this send (`private_dataset`; never remembered past
this send, never defaulted).

**Advancing** (`advance`) makes at most one exchange per call, from the page:
announce → upload → preparing (the machine builds the dataset; asked again until ready)
→ tokeniser → run → done. Nothing advances while no page asks. Each data-carrying step
first resolves the address again and stops (`fleet_address_changed`) if its kind is
no longer the one confirmed. A machine that lost the data it was sent (a dataset its
person deleted answers `404 fleet_dataset_unknown`; a refused one is remembered only in
the machine's memory, so after its restart it answers the same; a dataset missing when
the tokeniser or the run arrives) is sent the data again, at most `MAX_RESENDS` times,
then the send stops (`fleet_data_lost`). Private data (a private dataset, or a tokeniser
learnt from private text) is never sent again on the lab's own decision: the send stops
(`fleet_private_resend`) and the person confirms a new send. A run creation whose answer was lost is asked
again with the same request id at the next advance, which returns the same run.

**Abandoning** (`abandon`) ends a send that is not done and removes its export; the
record says where it stopped, what was left on the machine, and whether a run may have
been queued there (the creation was sent but its answer never came).

Nothing here makes a client or connects on its own: the caller passes `connect`, which
gives the pinned client for the send's machine, and calls these only while answering
the person's own page.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

from modellab.datasets.formats import Unreadable, checked_archive
from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.fleet import client as fleet_client, machines, protocol, remote_runs, schemas
from modellab.fleet.errors import FleetError
from modellab.fleet.text import clean_text

SENDS = "sends"
OUTBOX = "outbox"
ZIP = "dataset.zip"
VERSION = 1
PREVIEW_SECONDS = 600
"""How long a preview may be confirmed: as long as a deletion preview's token."""
MAX_RESENDS = 2
MAX_SENDS = 200
"""Send records kept; the oldest finished ones go first when a new preview is made."""
MAX_OPEN_PREVIEWS = 4
"""Previews not yet confirmed or dropped; a new one drops the oldest past this."""
SOURCE_LABELS = 50
SOURCE_LABEL_LIMIT = 120
RECORD_LIMIT = 256 * 1024

SEND_SETTINGS = frozenset({
    "n_layer", "n_head", "n_embd", "block_size", "dropout", "batch_size", "steps", "learning_rate", "warmup_steps",
    "weight_decay", "grad_clip", "seed", "sampling", "eval_interval", "checkpoint_interval", "save_initial",
    "snapshot_interval", "sample_prompt", "device", "measure_phases", "measure_weight_updates",
    "record_layer_gradients", "use_position", "use_causal_mask", "use_residual", "use_layer_norm", "use_mlp",
    "tie_weights",
})
"""The GPT settings this lab sends, as the design lists them: the GPT kind's fields but the
data (named by its hashes instead) and this lab's own storage (`dataset_id`,
`tokeniser_id`, `token_location_id`, `checkpoint_location_id`, `token_read_mode`).
Written out, not taken from the kind, so a field added later is not sent until someone
adds it on purpose (and the machine's own list, which this lab does not read, decides
what it accepts; a refusal is shown in the machine's words)."""
MARKERS = ("training_lesson", "native_fine_tuning", "tiny_laboratory", "gpt2_product")
"""A run carrying one of these is a lesson, a fine-tuning or Tiny laboratory run, not an
ordinary GPT run, and is not sent."""
STEPS = ("announce", "upload", "preparing", "tokeniser", "run", "done", "refused")
STATES = ("preview", "confirmed", "done", "refused", "abandoned")
PLAIN_HTTP = ("The machine API signs every message, so nobody without the key can change or forge it, but it does "
              "not encrypt: anyone who can see the network between the two computers can read what is sent. Use an "
              "SSH tunnel or a private network tool where that matters.")

_REQUEST = re.compile(r"[0-9a-f]{32}")
_STATE = re.compile(r"[a-z_]{1,64}")
_send_locks: dict[tuple[str, str], threading.Lock] = {}
_guard = threading.Lock()


def _send_lock(data_dir: Path, request_id: str) -> threading.Lock:
    key = (str(Path(data_dir).absolute()), request_id)
    with _guard:
        return _send_locks.setdefault(key, threading.Lock())


def _store_lock(data_dir: Path) -> threading.RLock:
    return machines.lock(data_dir)


# ---------------------------------------------------------------- errors


def _unknown() -> LabError:
    return LabError("fleet_send_unknown", "This lab has no send with that id.",
                    "Start again from the run's page.", status=404)


def _changed(what: str) -> LabError:
    return LabError("fleet_send_changed", f"What would be sent changed after you looked at it ({what}).",
                    "Look at what would be sent again, then send it.", status=409)


def _kind_unsupported(why: str) -> LabError:
    return LabError("fleet_kind_unsupported", f"Only an ordinary GPT run can be sent to a machine; {why}.",
                    "Send the settings of an ordinary GPT run made on the Train screen.", status=409)


def _data_changed() -> LabError:
    return LabError("fleet_data_changed",
                    "The dataset or tokeniser this run trained on is no longer exactly what it was, so a run "
                    "there would not train on the same data.",
                    "Make a new run here on the data as it is now, then send that run.", status=409)


def _too_large(size: int, limit: int, message: str) -> dict:
    return {"code": "fleet_data_too_large",
            "message": message,
            "hint": "Send a smaller dataset: the larger split's text must be under 16 MiB, and the whole export "
                    "(the text three times over) under 64 MiB.",
            "bytes": size, "limit": limit}


# ---------------------------------------------------------------- folders and records


def _check_request(request_id) -> str:
    if type(request_id) is not str or _REQUEST.fullmatch(request_id) is None:
        raise _unknown()
    return request_id


def _write(data_dir: Path, record: dict) -> None:
    with remote_runs.fleet_folder(data_dir, SENDS, create=True) as folder:
        remote_runs.write_json(folder, f"{record['request_id']}.json", record)


def _read(data_dir: Path, request_id: str) -> dict:
    _check_request(request_id)
    with remote_runs.fleet_folder(data_dir, SENDS, create=False) as folder:
        record = None if folder is None else remote_runs.read_json(folder, f"{request_id}.json", RECORD_LIMIT)
    if record is None or record.get("request_id") != request_id or record.get("version") != VERSION:
        raise _unknown()
    return record


@contextmanager
def _outbox(data_dir: Path, request_id: str, *, create: bool):
    with remote_runs.fleet_folder(data_dir, OUTBOX, create=create) as outbox:
        if outbox is None:
            yield None
            return
        if outbox.lstat(request_id) is None:
            if not create:
                yield None
                return
            outbox.mkdir(request_id)
        with outbox.folder(request_id) as folder:
            yield folder


def _remove_outbox(data_dir: Path, request_id: str) -> None:
    with remote_runs.fleet_folder(data_dir, OUTBOX, create=False) as outbox:
        if outbox is not None:
            outbox.remove_folder(request_id)


def clear_outbox(data_dir: Path) -> None:
    """At start-up: no export waits in the outbox from an earlier run of the lab (a send
    that still needs it makes it again)."""
    try:
        with remote_runs.fleet_folder(data_dir, create=False) as fleet:
            if fleet is not None and fleet.lstat(OUTBOX) is not None:
                fleet.remove_folder(OUTBOX)
    except (LabError, OSError):
        pass


def _zip_facts(folder: Folder) -> tuple[int, str] | None:
    """The export's size and SHA-256, or None when it is not there."""
    try:
        with folder.open(ZIP, "rb") as file:
            digest = hashlib.sha256()
            size = 0
            while chunk := file.read(1024 * 1024):
                size += len(chunk)
                digest.update(chunk)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise machines.unsafe_store() from error
    return size, digest.hexdigest()


def _zip_path(data_dir: Path, request_id: str) -> Path:
    return Path(data_dir).absolute() / remote_runs.FLEET / OUTBOX / request_id / ZIP


# ---------------------------------------------------------------- the local run and its data


def _local(state, run_id: str) -> dict:
    """What this lab would send for its run `run_id`, read now: refused unless it is an
    ordinary GPT run whose data is exactly what it trained on."""
    from modellab.datasets.store import dataset_dir, get_dataset, split_text_sha256
    from modellab.tokenisers.store import get_tokeniser

    data_dir = state.data_dir
    if type(run_id) is not str or protocol.RUN_ID.fullmatch(run_id) is None:
        raise LabError("run_not_found", "There is no run with that id.", "Choose a run from the Runs list.", 404)
    run = state.worker.store.get(run_id, measure=False)
    config = run.config if isinstance(run.config, dict) else {}
    if run.kind != "gpt":
        raise _kind_unsupported(f"this is a {clean_text(str(run.kind), 40)} run")
    marked = [name for name in MARKERS if name in config]
    if marked:
        raise _kind_unsupported("this run belongs to a lesson, a fine-tuning or the Tiny laboratory")
    recorded = config.get("trained_on")
    texts = recorded.get("text_sha256") if isinstance(recorded, dict) else None
    if (not isinstance(texts, dict) or any(type(texts.get(split)) is not str
                                           or protocol.HEX64.fullmatch(texts[split]) is None
                                           for split in ("train", "validation"))
            or type(recorded.get("tokeniser_sha256")) is not str
            or protocol.HEX64.fullmatch(recorded["tokeniser_sha256"]) is None):
        raise LabError("fleet_data_unrecorded", "This run was made before runs recorded exactly what they trained on.",
                       "Make a new run with the same settings, then send that run.", status=409)
    try:
        dataset = get_dataset(data_dir, config["dataset_id"])
        tokeniser = get_tokeniser(data_dir, config["tokeniser_id"])
        hashes = (split_text_sha256(data_dir, dataset, "train"), split_text_sha256(data_dir, dataset, "val"))
    except (LabError, OSError, KeyError, TypeError, ValueError):
        raise _data_changed() from None
    raw = _tokeniser_bytes(data_dir, tokeniser.id)
    tokeniser_sha = hashlib.sha256(raw).hexdigest()
    if hashes != (texts["train"], texts["validation"]) or tokeniser_sha != recorded["tokeniser_sha256"] \
            or tokeniser.status != "ready":
        raise _data_changed()
    tokeniser_private = dataset.private
    if tokeniser.dataset_id != dataset.id:
        # Fitted on another dataset: private whenever that text is, or when it cannot be told.
        try:
            tokeniser_private = get_dataset(data_dir, tokeniser.dataset_id).private is not False
        except (LabError, OSError):
            tokeniser_private = True
    settings = {name: config[name] for name in sorted(SEND_SETTINGS) if name in config}
    passages = None
    if isinstance(dataset.splits, dict):
        rows = [split.get("rows") for split in dataset.splits.values() if isinstance(split, dict)]
        passages = sum(rows) if rows and all(type(n) is int for n in rows) else None
    labels = []
    for source in dataset.sources[:SOURCE_LABELS]:
        if isinstance(source, dict):
            label = source.get("label") or source.get("type") or "source"
            labels.append(clean_text(str(label), SOURCE_LABEL_LIMIT))
    return {
        "run": run.id,
        "settings": settings,
        "not_sent": sorted(name for name in config if name not in SEND_SETTINGS),
        "data": {"train": hashes[0], "validation": hashes[1], "tokeniser": tokeniser_sha},
        "dataset": {
            "id": dataset.id, "name": clean_text(dataset.name, machines.NAME_LIMIT) or "Unnamed dataset",
            "private": dataset.private is True, "fingerprint": dataset.fingerprint,
            "passages": passages, "sources": labels, "sources_total": len(dataset.sources),
            "documents": len(dataset.files), "document_names": _document_names(dataset.files),
            "folder": str(dataset_dir(data_dir, dataset.id)),
        },
        "tokeniser": {
            "id": tokeniser.id, "type": clean_text(str(tokeniser.type), 40), "vocab_size": tokeniser.vocab_size,
            "bytes": len(raw), "private": tokeniser_private is True, "sha256": tokeniser_sha,
        },
        "raw_tokeniser": raw,
    }


def _document_names(files) -> list[str]:
    """The first document names the export carries (its JSON lines, Parquet rows and
    manifest name every document), cleaned and cut as source labels are."""
    names = []
    for entry in files[:SOURCE_LABELS]:
        path = entry.get("path") if isinstance(entry, dict) else None
        names.append(clean_text(str(path), SOURCE_LABEL_LIMIT) if path is not None else "")
    return names


def _tokeniser_bytes(data_dir: Path, tokeniser_id: str) -> bytes:
    try:
        with Folder.anchored(Path(data_dir).absolute()) as root, root.folder("tokenisers") as collection, \
                collection.folder(tokeniser_id) as folder, folder.open("tokeniser.json", "rb") as file:
            raw = file.read(fleet_client.MAX_TOKENISER_BYTES + 1)
    except OSError:
        raise _data_changed() from None
    if len(raw) > fleet_client.MAX_TOKENISER_BYTES:
        raise LabError("fleet_data_too_large",
                       f"The tokeniser is larger than a machine accepts ({fleet_client.MAX_TOKENISER_BYTES:,} bytes).",
                       "Send a run with a smaller tokeniser.", status=409)
    return raw


def _binding(local: dict) -> dict:
    """What a confirmation is tied to on this side: the facts a preview was made from."""
    return {"run": local["run"], "settings": local["settings"], "data": local["data"],
            "dataset": {key: local["dataset"][key] for key in ("id", "name", "private", "fingerprint")},
            "tokeniser": {key: local["tokeniser"][key] for key in ("id", "sha256", "private", "bytes")}}


def _machine_binding(record: dict) -> dict:
    shown = machines.view(record)
    if shown["damaged"]:
        raise machines.unsafe_store()
    if shown["identity_changed"] is not None:
        raise machines.identity_changed_error(record)
    return {"machine": shown["machine"], "address": record["address"], "short_key_id": shown["short_key_id"],
            "added_at": shown["added_at"]}


def _canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")


def _confirmation(shown: dict, binding: dict, machine: dict, zip_sha: str | None) -> str:
    return hashlib.sha256(_canonical({"shown": shown, "binding": binding, "machine": machine,
                                      "export": zip_sha})).hexdigest()


# ---------------------------------------------------------------- views


def view(record: dict) -> dict:
    """What a page is given about a send. Never a path, never the key."""
    state = record.get("state") if record.get("state") in STATES else None
    step = record.get("step") if record.get("step") in STEPS else None
    remote = None
    if record.get("remote_run"):
        remote = {"machine": record["machine"], "run_id": record["remote_run"]}
    return {
        "request_id": record["request_id"],
        "machine": record.get("machine"),
        "machine_name": record.get("machine_name"),
        "run": record.get("run"),
        "state": state,
        "step": step,
        "waiting": state == "confirmed" and step == "preparing",
        "needs": record.get("needs"),
        "leaving": record.get("leaving"),
        "settings": record.get("settings"),
        "not_sent": record.get("not_sent"),
        "run_name": record.get("run_name"),
        "controller_name": record.get("controller_name"),
        "device": record.get("device"),
        "devices": record.get("devices"),
        "address": record.get("address"),
        "address_kind": record.get("address_kind"),
        "plain_http": PLAIN_HTTP,
        "lab_versions": record.get("lab_versions"),
        "private_needed": record.get("private_needed") is True,
        "confirm_private": record.get("confirm_private") is True,
        "created_at": record.get("created_at"),
        "expires_at": (record.get("created_at") or 0) + PREVIEW_SECONDS if state == "preview" else None,
        "confirmed_at": record.get("confirmed_at"),
        "updated_at": record.get("updated_at"),
        "refusal": record.get("refusal"),
        "error": record.get("error"),
        "left_on_machine": list(record.get("left_on_machine") or []),
        "resends": record.get("resends") or 0,
        "create_tried": record.get("create_tried") is True,
        "remote_run": remote,
    }


def list_sends(data_dir: Path) -> list[dict]:
    """Every send's view, newest first; never connects."""
    found = []
    with remote_runs.fleet_folder(data_dir, SENDS, create=False) as folder:
        if folder is None:
            return []
        for name in folder.names():
            if name.endswith(".json") and _REQUEST.fullmatch(name[:-5]):
                record = remote_runs.read_json(folder, name, RECORD_LIMIT)
                if record is not None and record.get("request_id") == name[:-5] and record.get("version") == VERSION:
                    found.append(record)
    return [view(record) for record in sorted(found, key=lambda r: (-(r.get("created_at") or 0), -(r.get("order") or 0)))]


def get(data_dir: Path, request_id: str) -> dict:
    return view(_read(data_dir, request_id))


def _prune(data_dir: Path, now: int) -> None:
    """Drop expired, unconfirmed previews (with their exports) and, past `MAX_SENDS`, the
    oldest finished sends."""
    with remote_runs.fleet_folder(data_dir, SENDS, create=False) as folder:
        if folder is None:
            return
        records = []
        for name in folder.names():
            if name.endswith(".json") and _REQUEST.fullmatch(name[:-5]):
                record = remote_runs.read_json(folder, name, RECORD_LIMIT) or {}
                records.append((name, record))
        finished = []
        open_previews = []
        for name, record in records:
            state = record.get("state")
            if state == "preview" and (record.get("created_at") or 0) + PREVIEW_SECONDS < now:
                folder.unlink(name)
                _remove_outbox(data_dir, name[:-5])
            elif state == "preview":
                open_previews.append((record.get("created_at") or 0, record.get("order") or 0, name))
            elif state in ("done", "refused", "abandoned"):
                finished.append((record.get("updated_at") or 0, name))
        # Each open preview may hold an export of up to 50 MB: only the newest few stay.
        for *_, name in sorted(open_previews)[: max(len(open_previews) - (MAX_OPEN_PREVIEWS - 1), 0)]:
            folder.unlink(name)
            _remove_outbox(data_dir, name[:-5])
        excess = len(records) - MAX_SENDS
        for _, name in sorted(finished)[: max(excess + 1, 0)]:
            folder.unlink(name)


# ---------------------------------------------------------------- preview


def preview(state, machine: str, run_id: str, connect: Callable[[], object], *, controller_name: str,
            now: Callable[[], int]) -> dict:
    """See what sending `run_id` to `machine` would send; nothing but hello and have leaves."""
    data_dir = state.data_dir
    record_of_machine = machines.get(data_dir, machine)
    machine_binding = _machine_binding(record_of_machine)
    machine_name = machines.view(record_of_machine)["name"]
    local = _local(state, run_id)
    client = connect()
    hello = client.hello(controller_name)
    kind = client.last_address.kind if client.last_address is not None else "other"
    if "gpt" not in hello.kinds:
        raise LabError("fleet_kind_unsupported", "That machine does not take GPT runs.",
                       "Check that both labs run the same version.", status=409)
    client.require_kind = kind  # `have` goes where hello went, or nowhere
    held = client.have([local["data"]])[0]
    needs = {"dataset": not held.dataset, "tokeniser": not held.tokeniser}
    request_id = secrets.token_hex(16)
    created = now()
    with _store_lock(data_dir):
        _prune(data_dir, created)
    refusal = _size_refusal(local, hello)
    zip_facts = None
    leaving = []
    if needs["dataset"] and refusal is None:
        # The larger split's text must fit one ZIP member on the machine (16 MiB); its
        # characters are at least that many bytes, so this refuses before any export.
        from modellab.datasets.formats import MAX_MEMBER
        from modellab.datasets.store import get_dataset

        info = get_dataset(data_dir, local["dataset"]["id"])
        largest = max(info.train_chars, info.val_chars)
        if largest > MAX_MEMBER:
            refusal = _too_large(largest, MAX_MEMBER, f"The dataset's larger split holds {largest:,} characters; one "
                                 f"file of an export a machine receives may hold at most {MAX_MEMBER:,} bytes.")
        else:
            zip_facts, refusal = _export(state, request_id, local, hello)
    if needs["dataset"]:
        leaving.append({"what": "dataset", "name": local["dataset"]["name"],
                        "bytes": zip_facts[0] if zip_facts else None, "passages": local["dataset"]["passages"],
                        "sources": local["dataset"]["sources"], "sources_total": local["dataset"]["sources_total"],
                        "documents": local["dataset"]["documents"],
                        "document_names": local["dataset"]["document_names"],
                        "private": local["dataset"]["private"]})
    if needs["tokeniser"]:
        leaving.append({"what": "tokeniser", "name": f"{local['tokeniser']['type']} tokeniser",
                        "kind": local["tokeniser"]["type"], "vocab_size": local["tokeniser"]["vocab_size"],
                        "bytes": local["tokeniser"]["bytes"], "private": local["tokeniser"]["private"]})
    run_name = f"Run {local['run']}"
    settings_bytes = len(_canonical(local["settings"]))
    leaving.append({"what": "settings", "name": run_name, "bytes": settings_bytes, "private": False})
    private_needed = (needs["dataset"] and local["dataset"]["private"]) or (
        needs["tokeniser"] and local["tokeniser"]["private"])
    shown = {
        "machine": machine, "machine_name": machine_name, "address": record_of_machine["address"],
        "address_kind": kind, "run": local["run"], "run_name": run_name,
        "controller_name": clean_text(controller_name, machines.NAME_LIMIT), "settings": local["settings"],
        "needs": needs, "leaving": leaving, "devices": list(hello.devices), "private_needed": private_needed,
    }
    record = {
        "version": VERSION, "request_id": request_id, "state": "refused" if refusal else "preview",
        "step": "refused" if refusal else None, **shown, "not_sent": local["not_sent"], "data": local["data"],
        "dataset": {key: local["dataset"][key] for key in ("id", "name", "private", "fingerprint")},
        "tokeniser": {key: local["tokeniser"][key] for key in ("id", "sha256", "private", "bytes", "type")},
        "binding": _binding(local), "machine_binding": machine_binding,
        "export": None if zip_facts is None else {"bytes": zip_facts[0], "sha256": zip_facts[1]},
        "lab_versions": {"here": _here_version(), "there": hello.lab_version},
        "created_at": created, "order": time.time_ns(), "updated_at": created, "refusal": refusal, "error": None,
        "upload": None, "dataset_there": None, "tokeniser_there": None, "remote_run": None,
        "left_on_machine": [], "resends": 0, "create_tried": False, "device": None, "confirm_private": False,
    }
    record["confirmation"] = None if refusal else _confirmation(shown, record["binding"], machine_binding,
                                                                 zip_facts[1] if zip_facts else None)
    if refusal:
        _remove_outbox(data_dir, request_id)
    with _store_lock(data_dir):
        _write(data_dir, record)
    return {**view(record), "confirmation": record["confirmation"]}


def _size_refusal(local: dict, hello: schemas.Hello) -> dict | None:
    """The machine's limits on a run from a control lab (`run_limits.check_size`), checked
    here against the memory it reported in `hello`, before any export is made: the
    refusal the page shows, or None. The machine checks again when the run arrives."""
    from modellab.fleet import run_limits

    try:
        run_limits.check_size(local["settings"], local["tokeniser"]["vocab_size"], hello.memory_bytes, hello.devices)
    except LabError as error:
        return {"code": error.code, "message": error.message, "hint": error.hint}
    return None


def _here_version() -> str:
    from modellab.version import software_version

    return clean_text(software_version(), schemas.VERSION_LIMIT)


def _export(state, request_id: str, local: dict, hello: schemas.Hello) -> tuple[tuple[int, str] | None, dict | None]:
    """Make the export ZIP in the outbox and measure it: (size, sha256) and no refusal, or
    a refusal (`fleet_data_too_large`, `invalid_archive`) with the export removed."""
    from modellab.datasets.export_routes import export_to_outbox

    data_dir = state.data_dir
    with _outbox(data_dir, request_id, create=True) as folder:
        folder.remove_folder(ZIP)
    try:
        # The person has not confirmed sending yet: this export stays in the outbox,
        # private to this user, until it is sent or the preview is dropped.
        export_to_outbox(data_dir, local["dataset"]["id"], _zip_path(data_dir, request_id).parent,
                         confirm_private=True)
        with _outbox(data_dir, request_id, create=False) as folder:
            facts = None if folder is None else _zip_facts(folder)
        if facts is None:
            raise machines.unsafe_store()
        limit = min(fleet_client.MAX_UPLOAD_BYTES, hello.max_dataset_bytes)
        if facts[0] > limit:
            return None, _too_large(facts[0], limit, f"The dataset's export is {facts[0]:,} bytes; that machine "
                                    f"accepts at most {limit:,}.")
        problem = _archive_problem(_zip_path(data_dir, request_id), facts[0])
        if problem is not None:
            return None, problem
        return facts, None
    except BaseException:
        _remove_outbox(data_dir, request_id)
        raise


def _archive_problem(path: Path, size: int) -> dict | None:
    """The ZIP bounds a machine applies (`formats.checked_archive`), checked here first."""
    try:
        with Folder.anchored(path.parent) as folder, folder.open(path.name, "rb") as file:
            data = file.read(fleet_client.MAX_UPLOAD_BYTES + 1)
        with checked_archive(data):
            pass
    except Unreadable as error:
        return {"code": "fleet_data_too_large",
                "message": f"The dataset's export would be refused by the machine: {clean_text(str(error), 200)}",
                "hint": "Send a smaller dataset: the larger split's text must be under 16 MiB, and the whole export "
                        "(the text three times over) under 64 MiB.",
                "bytes": size, "limit": fleet_client.MAX_UPLOAD_BYTES}
    return None


# ---------------------------------------------------------------- confirm


def confirm(state, request_id: str, *, confirmation: str, device: str, send_data: bool, confirm_private: bool,
            now: Callable[[], int]) -> dict:
    """The person's confirmation of a preview. Makes no exchange."""
    data_dir = state.data_dir
    _check_request(request_id)
    with _send_lock(data_dir, request_id), _store_lock(data_dir):
        record = _read(data_dir, request_id)
        asked = {"confirmation": confirmation, "device": device, "send_data": send_data,
                 "confirm_private": confirm_private}
        if record["state"] != "preview":
            if record["state"] in ("confirmed", "done") and record.get("confirmed_with") == asked:
                return view(record)  # the same confirmation again (a double click): the same send
            if record["state"] == "refused" and record.get("refusal"):
                raise LabError(record["refusal"]["code"], record["refusal"]["message"], record["refusal"]["hint"],
                               status=409)
            raise LabError("fleet_send_confirmed", "This send was already confirmed or ended.",
                           "Follow it from its page, or start again from the run's page.", status=409)
        if type(confirmation) is not str or record.get("confirmation") is None \
                or not hmac.compare_digest(confirmation, record["confirmation"]):
            raise _changed("the confirmation does not match what was shown")
        if (record.get("created_at") or 0) + PREVIEW_SECONDS < now():
            raise LabError("fleet_preview_expired", "This preview is too old to send from.",
                           "Look at what would be sent again, then send it.", status=409)
        if device != "auto" and device not in (record.get("devices") or []):
            raise LabError("fleet_device_unavailable", f"That machine did not report a device called {device!r}.",
                           "Choose auto or one of the devices the machine reported.", status=422)
        needs = record["needs"]
        if (needs["dataset"] or needs["tokeniser"]) and not send_data:
            raise LabError("fleet_data_needed", "That machine does not hold this run's data, so it must be sent too.",
                           "Choose to send the data, or choose another machine.", status=409)
        if record.get("private_needed") and not confirm_private:
            if needs["dataset"] and record["dataset"]["private"]:
                said = (f"The data is private. Sending it to {record['machine_name']} sends its original writing "
                        "without encryption.")
            else:
                said = (f"The tokeniser was made from private writing. Sending it to {record['machine_name']} sends "
                        "its vocabulary, learnt from that writing, without encryption.")
            raise LabError("private_dataset", said,
                           "Tick the box to send this private data to that machine, every time you send it.",
                           status=409)
        # What was shown must still be what would be sent.
        local = _local(state, record["run"])
        if _binding(local) != record["binding"]:
            raise _changed("the run, its settings or its data")
        try:
            machine_record = machines.get(data_dir, record["machine"])
        except LabError:
            raise _changed("the machine was removed") from None
        if _machine_binding(machine_record) != record["machine_binding"]:
            raise _changed("the machine's address or key")
        export_sha = None
        if needs["dataset"]:
            with _outbox(data_dir, request_id, create=False) as folder:
                facts = None if folder is None else _zip_facts(folder)
            if facts is None or record.get("export") is None or list(facts) != [record["export"]["bytes"],
                                                                               record["export"]["sha256"]]:
                raise _changed("the export was removed or changed; this lab may have restarted")
            export_sha = facts[1]
        shown = {key: record[key] for key in ("machine", "machine_name", "address", "address_kind", "run", "run_name",
                                              "controller_name", "settings", "needs", "leaving", "devices",
                                              "private_needed")}
        if _confirmation(shown, record["binding"], record["machine_binding"], export_sha) != record["confirmation"]:
            raise _changed("what was shown")
        stamp = now()
        record.update(
            state="confirmed", step="announce" if needs["dataset"] else ("tokeniser" if needs["tokeniser"] else "run"),
            device=device, confirm_private=bool(confirm_private), confirmed_at=stamp, updated_at=stamp,
            confirmed_with=asked,
        )
        record["settings"] = {**record["settings"], "device": device}
        _write(data_dir, record)
    return view(record)


# ---------------------------------------------------------------- advance


def advance(state, request_id: str, connect: Callable[[], object], *, own_port: int,
            now: Callable[[], int]) -> dict:
    """Take the send one exchange further (or none, when it is waiting on nothing)."""
    data_dir = state.data_dir
    _check_request(request_id)
    lock = _send_lock(data_dir, request_id)
    if not lock.acquire(blocking=False):
        raise LabError("fleet_send_busy", "This send is already being taken a step further.",
                       "Wait for that step to finish.", status=409)
    try:
        record = _read(data_dir, request_id)
        if record["state"] != "confirmed":
            return view(record)
        step = record["step"]
        try:
            client = connect()
            if step != "preparing":
                # Checked by the client on the address each exchange connects to, after
                # resolving it for that connection: a name that resolves elsewhere
                # between a check and the connection cannot carry the bytes there.
                client.require_kind = record["address_kind"]
            if step == "announce":
                _announce(state, record, client)
            elif step == "upload":
                _upload(state, record, client)
            elif step == "preparing":
                _preparing(record, client)
            elif step == "tokeniser":
                _tokeniser(state, record, client)
            elif step == "run":
                _create(state, record, client, now)
            record["error"] = None
        except _Stop as stop:
            _end(record, stop.error)
        except LabError as error:
            _failed(record, error)
        record["updated_at"] = now()
        with _store_lock(data_dir):
            _write(data_dir, record)
        if record["state"] in ("done", "refused"):
            _remove_outbox(data_dir, request_id)
        return view(record)
    finally:
        lock.release()


def _as_confirmed(state, record: dict) -> dict:
    """The local run and its data read now, which must still be what the person
    confirmed (the same binding as `confirm` checks); otherwise the send ends here,
    before any of it leaves. Checked before every step that carries data."""
    try:
        local = _local(state, record["run"])
    except LabError:
        raise _Stop(_body(_changed("the run or its data is no longer what it was"))) from None
    if _binding(local) != record["binding"]:
        raise _Stop(_body(_changed("the run, its settings, its data or its private mark")))
    return local


def _ensure_export(state, record: dict) -> Path:
    """The export in the outbox, made again if it is gone (the lab restarted, or the
    machine lost the data): it must hold the same text it was confirmed with."""
    data_dir = state.data_dir
    request_id = record["request_id"]
    with _outbox(data_dir, request_id, create=False) as folder:
        facts = None if folder is None else _zip_facts(folder)
    if facts is None:
        local = _as_confirmed(state, record)
        try:
            from modellab.datasets.export_routes import export_to_outbox

            with _outbox(data_dir, request_id, create=True):
                pass
            export_to_outbox(data_dir, local["dataset"]["id"], _zip_path(data_dir, request_id).parent,
                             confirm_private=True)
        except BaseException:
            _remove_outbox(data_dir, request_id)
            raise
        with _outbox(data_dir, request_id, create=False) as folder:
            facts = _zip_facts(folder)
        if facts is None or facts[0] > fleet_client.MAX_UPLOAD_BYTES:
            _remove_outbox(data_dir, request_id)
            raise machines.unsafe_store()
        record["export"] = {"bytes": facts[0], "sha256": facts[1]}
    elif record.get("export") is None or list(facts) != [record["export"]["bytes"], record["export"]["sha256"]]:
        # Not the export the person confirmed (or that was made again since): it stays here.
        _remove_outbox(data_dir, request_id)
        raise _Stop(_body(_changed("the export in this lab's outbox is not the one confirmed")))
    return _zip_path(data_dir, request_id)


class _Stop(Exception):
    """The send ends here, refused: `error` is what the page shows."""

    def __init__(self, error: dict):
        super().__init__(error.get("code"))
        self.error = error


def _body(error: LabError) -> dict:
    return error.as_body()["error"] if isinstance(error, FleetError) else {
        "code": error.code, "message": error.message, "hint": error.hint}


def _announce(state, record: dict, client) -> None:
    _as_confirmed(state, record)
    _ensure_export(state, record)
    announced = client.announce_dataset(
        train=record["data"]["train"], validation=record["data"]["validation"], name=record["dataset"]["name"],
        private=record["dataset"]["private"], size=record["export"]["bytes"],
        controller_name=record["controller_name"])
    if announced.dataset_id is not None:
        # The machine holds it already (built from an earlier send): nothing is uploaded.
        record["dataset_there"] = announced.dataset_id
        record["step"] = "tokeniser" if record["needs"]["tokeniser"] else "run"
        _remove_outbox(state.data_dir, record["request_id"])
    else:
        record["upload"] = announced.upload
        record["step"] = "upload"


def _upload(state, record: dict, client) -> None:
    _as_confirmed(state, record)
    path = _ensure_export(state, record)
    dataset_id = client.upload_dataset(record["upload"], path, sha256=record["export"]["sha256"])
    record["dataset_there"] = dataset_id
    record["step"] = "preparing"
    _left(record, "dataset")
    _remove_outbox(state.data_dir, record["request_id"])


def _preparing(record: dict, client) -> None:
    status = client.dataset_status(record["dataset_there"])
    if status.status == "building":
        return
    if status.status == "ready":
        if (status.train, status.validation) != (record["data"]["train"], record["data"]["validation"]):
            raise _Stop({"code": "fleet_data_mismatch",
                         "message": f"The text {record['machine_name']} built differs from the text here, so nothing "
                                    "will train on it.",
                         "hint": "Look at what would be sent again and send it once more."})
        record["step"] = "tokeniser" if record["needs"]["tokeniser"] else "run"
        return
    error = status.error
    if status.status == "refused" and error is not None and error.code == "fleet_data_mismatch":
        _drop_left(record, "dataset")
        raise _Stop({"code": "fleet_data_mismatch",
                     "message": f"The text {record['machine_name']} built differs from the text here, so it was "
                                "deleted there and nothing will train on it.",
                     "hint": "Look at what would be sent again and send it once more.",
                     "machine_message": error.message})
    raise _Stop({"code": "fleet_dataset_failed",
                 "message": f"{record['machine_name']} could not build the dataset it was sent.",
                 "hint": "Read what the machine said, then look at what would be sent again.",
                 "machine_code": error.code if error else None, "machine_message": error.message if error else None})


def _tokeniser(state, record: dict, client) -> None:
    local = _as_confirmed(state, record)
    tokeniser_id = client.put_tokeniser(record["data"]["tokeniser"], record["data"]["train"],
                                        record["data"]["validation"], local["raw_tokeniser"])
    record["tokeniser_there"] = tokeniser_id
    _left(record, "tokeniser")
    record["step"] = "run"


def _create(state, record: dict, client, now) -> None:
    if not record.get("create_tried"):
        record["create_tried"] = True
        with _store_lock(state.data_dir):
            _write(state.data_dir, record)  # before the request leaves: an abandoned send can say so
    answer = client.create_run(request_id=record["request_id"], name=record["run_name"],
                               controller_name=record["controller_name"], settings=record["settings"],
                               data=record["data"])
    remote_runs.create(state.data_dir, machine=record["machine"], machine_name=record["machine_name"],
                       run_id=answer.run_id, from_run=record["run"], request_id=record["request_id"],
                       settings=record["settings"], data=record["data"],
                       private=record["dataset"]["private"] or record["tokeniser"]["private"], sent_at=now())
    record["remote_run"] = answer.run_id
    record["step"] = "done"
    record["state"] = "done"


def _left(record: dict, what: str) -> None:
    left = list(record.get("left_on_machine") or [])
    if what not in left:
        left.append(what)
    record["left_on_machine"] = left


def _drop_left(record: dict, what: str) -> None:
    record["left_on_machine"] = [item for item in record.get("left_on_machine") or [] if item != what]


_DATA_LOST = {"fleet_dataset_unknown", "fleet_dataset_missing", "fleet_data_missing", "fleet_upload_unknown"}


def _failed(record: dict, error: LabError) -> None:
    """Record what stopped this step: wait and try again, send the data again, or end."""
    body = _body(error)
    machine_code = body.get("machine_code") if error.code == "fleet_refused" else None
    resending = machine_code in _DATA_LOST and (
        record["needs"]["dataset"] or (record["needs"]["tokeniser"] and machine_code != "fleet_dataset_missing"))
    if resending and record.get("private_needed"):
        # Private text (or a tokeniser learnt from it) leaves only on the person's own
        # confirmation of a send: never again on this lab's own decision.
        _end(record, {"code": "fleet_private_resend",
                      "message": f"{record['machine_name']} no longer holds the private data it was sent. Nothing "
                                 "was sent again: this lab sends private data only when you confirm it.",
                      "hint": "To send it again, look at what would be sent and confirm the private data again."})
        return
    if machine_code in _DATA_LOST and record["needs"]["dataset"]:
        # The machine no longer holds what was sent (its person deleted it, it restarted
        # and forgot a refusal, or the upload expired): send it again, a few times at most.
        if (record.get("resends") or 0) >= MAX_RESENDS:
            _end(record, {"code": "fleet_data_lost",
                          "message": f"{record['machine_name']} lost the data it was sent, "
                                     f"{record['resends'] + 1} times, so the send stopped.",
                          "hint": "Check the machine, then look at what would be sent again."})
            return
        record["resends"] = (record.get("resends") or 0) + 1
        record.update(step="announce", upload=None, dataset_there=None, tokeniser_there=None, error=None)
        _drop_left(record, "dataset")
        _drop_left(record, "tokeniser")
        return
    if machine_code in _DATA_LOST and record["needs"]["tokeniser"] and machine_code != "fleet_dataset_missing":
        if (record.get("resends") or 0) >= MAX_RESENDS:
            _end(record, {"code": "fleet_data_lost",
                          "message": f"{record['machine_name']} lost the tokeniser it was sent, so the send stopped.",
                          "hint": "Check the machine, then look at what would be sent again."})
            return
        record["resends"] = (record.get("resends") or 0) + 1
        record.update(step="tokeniser", tokeniser_there=None, error=None)
        return
    if machine_code is not None:
        if machine_code in _DATA_LOST:
            # Not sent by this send, so the person never confirmed sending it.
            _end(record, {"code": "fleet_data_gone",
                          "message": f"{record['machine_name']} no longer holds this run's data.",
                          "hint": "Look at what would be sent again; the data will be listed to send."})
            return
        # The machine refused for good (a full queue, a device it lacks, settings it does
        # not take): its own words, and what this send left there.
        _end(record, body)
        return
    # This lab's own state, or the machine could not be reached or verified: the step is
    # kept, and the page may try again or abandon.
    record["error"] = body


def _end(record: dict, error: dict) -> None:
    record["state"] = "refused"
    record["step"] = "refused"
    record["error"] = error


def abandon(state, request_id: str, *, now: Callable[[], int]) -> dict:
    """End a send that is not done: its export goes; the record says where it stopped."""
    data_dir = state.data_dir
    _check_request(request_id)
    lock = _send_lock(data_dir, request_id)
    if not lock.acquire(timeout=30):
        raise LabError("fleet_send_busy", "This send is being taken a step further.", "Try again in a moment.",
                       status=409)
    try:
        record = _read(data_dir, request_id)
        if record["state"] == "done":
            raise LabError("fleet_send_done", "This send is done: the run is queued on the machine.",
                           "Stop the run from its page if you no longer want it.", status=409)
        if record["state"] in ("preview", "confirmed"):
            record["abandoned_at_step"] = record.get("step")
            record["state"] = "abandoned"
            record["updated_at"] = now()
            with _store_lock(data_dir):
                _write(data_dir, record)
        _remove_outbox(data_dir, request_id)
    finally:
        lock.release()
    shown = view(record)
    shown["abandoned_at_step"] = record.get("abandoned_at_step")
    return shown
