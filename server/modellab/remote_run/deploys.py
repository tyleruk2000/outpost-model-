"""Deploying an export to Workers AI, running it there and deleting it again, and the records
that let the lab do the last after a restart without keeping the token (lab-4gh.10, phase 3).

**Only on a press.** Each function that sends is called by one route, which the person's
press on Deploy, Run on Workers AI or Delete on Workers AI posts to, with the account ID and
token they typed. Nothing here runs at start-up, on a timer or as a retry.

**What a deploy record keeps** (`<data>/remote-run/deploys/<id>.json`): the export it came
from, the plan's SHA-256, the account ID as a SHA-256 only, the fine-tune's name in full
(the lab made it; it holds no secret), the fine-tune's id as a SHA-256 and its last four
characters, and each request's method, its path with `<account>` and `<finetune>` in place
of the identifiers, its status and its time. Never the token, and never the account ID or
the fine-tune's id themselves. `stand_in` says whether the lab's stand-in for Cloudflare
answered (only ever in the browser tests' disposable lab), so such a record never reads as
a real deploy.

**How the lab deletes what it deployed, after a restart.** The person types the account ID
and a token again. The lab (1) checks the account ID hashes to the recorded one, and refuses
before any request if not; (2) lists the account's fine-tunes and finds the one with the
recorded name, refusing unless its id hashes to the recorded id; (3) deletes it by that id,
with the endpoint the API reference documents. If the name is not listed, the record says
it was not found and can be forgotten.

**The record is written before the first request,** with the name already in it, so a
deploy cut short by a crash or a stop still says what may have been created and how to
delete it.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import re
import secrets
import threading
import time

from modellab.downloads.safefs import Folder, UnsafeFile
from modellab.errors import LabError

from . import cloudflare, export, plan as plans
from .cloudflare import Failure

ROOT = ("remote-run", "deploys")
ID = re.compile(r"[0-9a-f]{32}")
VERSION = 1
MAX_DEPLOYS = 100            # Cloudflare's own count per account (`lora_adapter_count`)
MAX_RECORD_BYTES = 64 * 1024
PLAN_SECONDS = 600           # how long a plan (and the account ID in it) is held in memory
MAX_PLANS = 10
RUNS = 3                     # runs each way in a comparison: not a benchmark, and said so

# One action that sends at a time, across deploys, runs and deletions.
_SENDING = threading.Lock()
_LIVE: dict[str, "Job"] = {}
_PLANS: dict[str, tuple[float, dict, str]] = {}
_PLANS_LOCK = threading.Lock()


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- plans held in memory


def hold_plan(made: dict, account_id: str, clock=time.monotonic) -> None:
    with _PLANS_LOCK:
        now = clock()
        for key in [key for key, (when, _, _) in _PLANS.items() if now - when > PLAN_SECONDS]:
            del _PLANS[key]
        while len(_PLANS) >= MAX_PLANS:
            del _PLANS[min(_PLANS, key=lambda key: _PLANS[key][0])]
        _PLANS[made["sha256"]] = (now, made, account_id)


def take_plan(plan_sha: str, clock=time.monotonic) -> tuple[dict, str] | None:
    """The plan with this SHA-256 and its account ID, if it was made in the last ten minutes.
    It is let go of here: a plan is sent once."""
    with _PLANS_LOCK:
        held = _PLANS.pop(plan_sha, None)
    if held is None or clock() - held[0] > PLAN_SECONDS:
        return None
    return held[1], held[2]


def forget_plans() -> None:
    with _PLANS_LOCK:
        _PLANS.clear()


# ---------------------------------------------------------------- records


def _folder(data_dir, create=False) -> Folder:
    root = Folder.at(data_dir, create=create)
    try:
        for name in ROOT:
            child = root.folder(name, create=create)
            root.close()
            root = child
        return root
    except BaseException:
        root.close()
        raise


def _write(data_dir, record: dict) -> None:
    raw = json.dumps(record, indent=1, ensure_ascii=True, allow_nan=False).encode("ascii")
    if len(raw) > MAX_RECORD_BYTES:
        raise ValueError("a deploy record would be too large")
    with _folder(data_dir, create=True) as folder:
        folder.write(f"{record['id']}.json", raw, durable=True)


def _read(folder: Folder, record_id: str) -> dict:
    with folder.open(f"{record_id}.json", "rb") as stream:
        raw = stream.read(MAX_RECORD_BYTES + 1)
    if len(raw) > MAX_RECORD_BYTES:
        raise ValueError("too large")
    try:
        record = json.loads(raw)
    except RecursionError:
        raise ValueError("a deploy record nested too deep to read") from None
    if not isinstance(record, dict) or record.get("version") != VERSION or record.get("id") != record_id:
        raise ValueError("not a deploy record")
    # The list sorts on it: a record without it is damaged, and hides no other.
    if not isinstance(record.get("created_at"), str):
        raise ValueError("a deploy record without its creation time")
    return record


def _shown(record: dict) -> dict:
    job = _LIVE.get(record["id"])
    state = record["state"]
    if state == "sending" and job is None:
        state = "interrupted"
    return {**record, "state": state, "live": job is not None,
            "delete_plan": plans.delete(record["finetune_name"], None)}


def _read_shown(folder, record_id: str) -> dict:
    """A record as shown. A deploy saves its end and then leaves the live list, so a record read just before that
    says "sending" with nothing live by the time the list is looked at: it is read again before it is called
    interrupted."""
    record = _read(folder, record_id)
    if record["state"] == "sending" and _LIVE.get(record["id"]) is None:
        record = _read(folder, record_id)
    return _shown(record)


def list_records(data_dir) -> list[dict]:
    found = []
    try:
        with _folder(data_dir) as folder:
            for name in folder.names():
                if name.endswith(".json") and ID.fullmatch(name[:-5]):
                    try:
                        found.append(_read_shown(folder, name[:-5]))
                    except (OSError, ValueError, KeyError, TypeError):
                        continue
    except FileNotFoundError:
        return []
    return sorted(found, key=lambda item: item["created_at"], reverse=True)


def read_record(data_dir, record_id: str) -> dict:
    if not ID.fullmatch(record_id):
        raise _unknown(record_id)
    try:
        with _folder(data_dir) as folder:
            return _read_shown(folder, record_id)
    except (FileNotFoundError, ValueError, KeyError, TypeError, UnsafeFile):
        raise _unknown(record_id) from None


def _raw_record(data_dir, record_id: str) -> dict:
    with _folder(data_dir) as folder:
        return _read(folder, record_id)


def _unknown(record_id: str) -> LabError:
    return LabError("remote_run_deploy_not_found", f"There is no deploy record {record_id!r}.",
                    "Refresh the page to see the deploy records saved now.", status=404)


def forget(data_dir, record_id: str) -> dict:
    """Remove a deploy record from the lab. It deletes nothing on Cloudflare."""
    record = read_record(data_dir, record_id)
    if record["live"]:
        raise LabError("remote_run_deploy_busy", "This deploy is still sending.", "Wait for it to end, or stop it.", status=409)
    with _folder(data_dir) as folder:
        folder.unlink(f"{record_id}.json")
        folder.fsync()
    return dict(forgotten=record_id, finetune_name=record["finetune_name"],
                still_on_account=record["state"] not in ("deleted", "not_found") and record["created_on_account"] is not False)


# ---------------------------------------------------------------- the deploy


@dataclass
class Job:
    stop: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


def _busy() -> LabError:
    return LabError("remote_run_sending", "The lab is already sending something to Cloudflare.",
                    "Wait for it to end, then try again.", status=409)


def _step(n, purpose, method, path):
    shown = re.sub(r"^/accounts/[^/]+", "/accounts/<account>", path).replace(plans.FINETUNE_SHOWN, "<finetune>")
    return dict(n=n, purpose=purpose, method=method, path=shown, status=None, milliseconds=None, outcome="not sent")


def start_deploy(data_dir, plan_sha: str, token: str, transport, *, export_id: str | None = None,
                 clock=time.monotonic, wait=False, stand_in: bool = False) -> dict:
    """Send a held plan: refused before anything is sent unless the plan is current and for
    this export, the export's files still have the plan's SHA-256 and nothing else is sending."""
    held = take_plan(plan_sha, clock)
    if held is None or (export_id is not None and held[0]["export_id"] != export_id):
        raise LabError("remote_run_plan_stale", "That plan is not the one the lab holds now (it is held for ten minutes, and used once).",
                       "Press Show what will be sent again, read it, then press Deploy.", status=409)
    made, account_id = held
    if not cloudflare.valid_token(token):
        raise LabError("remote_run_token_refused", "The token is not one the lab can send: it must be printable characters with no spaces.",
                       "Copy the token again from Cloudflare's dashboard. Nothing was sent.", status=422)
    report = export.read_export(data_dir, made["export_id"])
    files = {item["name"]: item["sha256"] for item in report["files"]}
    if not report["intact"] or files != {item["name"]: item["sha256"] for item in made["files"]}:
        raise LabError("remote_run_export_changed", "The export's files are not the ones the plan was made from.",
                       "Nothing was sent. Make a new export, or show the plan again.", status=409)
    if len(list_records(data_dir)) >= MAX_DEPLOYS:
        raise LabError("remote_run_deploys_full", f"The lab holds {MAX_DEPLOYS} deploy records already.",
                       "Delete or forget one first. Nothing was sent.", status=409)
    if not _SENDING.acquire(blocking=False):
        raise _busy()
    record = None
    try:
        record = dict(
            version=VERSION, id=secrets.token_hex(16), export_id=made["export_id"], plan_sha256=made["sha256"],
            model_id=made["model_id"], account_sha256=sha(account_id), finetune_name=made["finetune_name"],
            finetune_id_sha256=None, finetune_id_last4=None, state="sending", created_at=_now(), finished_at=None,
            deleted_at=None, created_on_account=False, failure=None, total_bytes=made["total_bytes"],
            # True when the lab's stand-in answered instead of Cloudflare (the browser tests' lab only).
            stand_in=bool(stand_in),
            requests=[_step(item["n"], item["purpose"], item["method"], item["path"]) for item in made["requests"]])
        # Live before the first save: a list read in between would otherwise find "sending" with no job and
        # call it interrupted. The `except` below takes it out again if the save or the start fails.
        job = Job()
        _LIVE[record["id"]] = job
        _write(data_dir, record)
        thread = threading.Thread(target=_deploy, args=(data_dir, record, made, account_id, token, transport, job, clock),
                                  name="remote-run-deploy", daemon=True)
        job.thread = thread
        thread.start()
    except BaseException:
        if record is not None:
            _LIVE.pop(record["id"], None)
        _SENDING.release()
        raise
    del token, account_id
    if wait:
        thread.join()
    return read_record(data_dir, record["id"])


def _deploy(data_dir, record, made, account_id, token, transport, job, clock):
    try:
        with cloudflare.Action(token=token, account_id=account_id, transport=transport, clock=clock, stop=job.stop) as action:
            del token
            _send_deploy(data_dir, record, made, account_id, action)
    except Failure as failure:
        record.update(state="failed" if failure.kind != "stopped" else "stopped", failure=failure.as_dict())
    except Exception as error:  # nothing unexpected may leave a record saying "sending"
        record.update(state="failed", failure=dict(kind="lab_error", message=f"The lab failed: {type(error).__name__}.",
                                                   request=None, status=None, may_have_arrived=True))
    finally:
        record["finished_at"] = _now()
        try:
            _write(data_dir, record)
        finally:
            _LIVE.pop(record["id"], None)
            _SENDING.release()


def _send_deploy(data_dir, record, made, account_id, action):
    try:
        _, data = export.read_files(data_dir, made["export_id"])
    except LabError:
        data = None
    if data is None or {name: hashlib.sha256(raw).hexdigest() for name, raw in data.items()} != \
            {item["name"]: item["sha256"] for item in made["files"]}:
        raise Failure("export_changed", "The export's files changed after the plan was made; nothing was sent.",
                      request=1, may_have_arrived=False)
    create = made["requests"][0]
    body = plans.json_body({"model": made["model_id"], "name": made["finetune_name"]})
    if len(body) != create["body"]["bytes"]:
        raise Failure("plan_mismatch", "The request differs from the plan; nothing was sent.", request=1, may_have_arrived=False)
    path = f"/accounts/{account_id}/ai/finetunes"
    reply = _sent(data_dir, record, 0, action, lambda: action.send(1, "POST", path, json_bytes=body))
    finetune_id = (reply.body or {}).get("result", {}).get("id") if isinstance(reply.body, dict) else None
    if not isinstance(finetune_id, str) or not plans.FINETUNE_ID.fullmatch(finetune_id):
        record["created_on_account"] = "unknown"
        raise Failure("reply_unreadable", "Cloudflare's reply to request 1 had no fine-tune id the lab could read. "
                      f"A fine-tune named {made['finetune_name']} may have been made; Delete on Workers AI finds it by name.",
                      request=1, status=reply.status)
    action.learn_finetune(finetune_id)
    record.update(created_on_account=True, finetune_id_sha256=sha(finetune_id), finetune_id_last4=finetune_id[-4:])
    _write(data_dir, record)
    for index, item in enumerate(made["requests"][1:], start=1):
        name = item["body"]["file"]["name"]
        content_type, head, tail = plans.multipart(name, data[name])
        if len(head) + len(data[name]) + len(tail) != item["body"]["bytes"]:
            raise Failure("plan_mismatch", f"Request {item['n']} differs from the plan; it was not sent.", request=item["n"],
                          may_have_arrived=False)
        upload = f"/accounts/{account_id}/ai/finetunes/{finetune_id}/finetune-assets"
        _sent(data_dir, record, index, action,
              lambda: action.send(item["n"], "POST", upload, multipart=(content_type, head, data[name], tail)))
    record["state"] = "deployed"


def _sent(data_dir, record, index, action, send):
    step = record["requests"][index]
    step["outcome"] = "sending"
    if index == 0:
        # From before the create is sent until its reply is read, the record says a fine-tune
        # may exist: a lab killed in between must not say after a restart that nothing was made.
        record["created_on_account"] = "unknown"
    _write(data_dir, record)
    try:
        reply = send()
    except Failure as failure:
        step.update(status=failure.status, outcome="failed" if failure.may_have_arrived else "not sent")
        if index == 0 and (not failure.may_have_arrived or (failure.kind == "refused_by_cloudflare" and (failure.status or 0) < 500)):
            # Not sent, or refused by Cloudflare: nothing was made. Otherwise the create may
            # have reached Cloudflare without its reply reaching the lab, and it stays "unknown".
            record["created_on_account"] = False
        raise
    step.update(status=reply.status, milliseconds=round(reply.milliseconds, 1), outcome="done")
    _write(data_dir, record)
    return reply


def stop(data_dir, record_id: str) -> dict:
    record = read_record(data_dir, record_id)
    job = _LIVE.get(record_id)
    if job is None:
        raise LabError("remote_run_deploy_not_running", "This deploy is not sending now.", "Nothing to stop.", status=409)
    job.stop.set()
    return dict(stopping=True, note="A request already sent cannot be taken back; the lab stops before the next part it sends.")


# ---------------------------------------------------------------- run and delete, sent while the person waits


def _checked(data_dir, record_id, account_id, token, *, deployed: bool) -> dict:
    # Live is looked at before the record is read: a deploy saves its end and then leaves the live list, so a record
    # read first could be the one from before the end (no fine-tune id yet), and the action would go on with it.
    if record_id in _LIVE:
        raise LabError("remote_run_deploy_busy", "This deploy is still sending.", "Wait for it to end.", status=409)
    record = _raw_record_or_unknown(data_dir, record_id)
    if not isinstance(account_id, str) or not plans.ACCOUNT_ID.fullmatch(account_id) or sha(account_id) != record["account_sha256"]:
        raise LabError("remote_run_account_mismatch", "That account ID is not the one this fine-tune was deployed to.",
                       "Type the account ID the deploy used. Nothing was sent.", status=409)
    if not cloudflare.valid_token(token):
        raise LabError("remote_run_token_refused", "The token is not one the lab can send: it must be printable characters with no spaces.",
                       "Copy the token again from Cloudflare's dashboard. Nothing was sent.", status=422)
    if deployed and record["state"] != "deployed":
        raise LabError("remote_run_not_deployed", "This fine-tune was not fully deployed.", "Deploy again, or delete it.", status=409)
    if not deployed and record["state"] in ("deleted", "not_found"):
        raise LabError("remote_run_already_deleted", "This fine-tune was deleted, or not found, already.",
                       "Forget the record if you no longer need it.", status=409)
    return record


def _raw_record_or_unknown(data_dir, record_id):
    if not ID.fullmatch(record_id):
        raise _unknown(record_id)
    try:
        return _raw_record(data_dir, record_id)
    except (FileNotFoundError, ValueError, KeyError, TypeError, UnsafeFile):
        raise _unknown(record_id) from None


class SendFailed(LabError):
    """A request to Cloudflare that did not succeed, for a route to show with its details."""

    def __init__(self, failure: Failure, requests: list[dict] | None = None):
        super().__init__(f"remote_run_{failure.kind}", failure.message,
                         "Nothing was retried." + (" What was sent may have reached Cloudflare." if failure.may_have_arrived else ""),
                         status=502)
        self.failure = failure.as_dict()
        self.requests = requests or []


def _failed_reply(failure: Failure, requests: list[dict] | None = None) -> SendFailed:
    return SendFailed(failure, requests)


def delete(data_dir, record_id: str, account_id: str, token: str, transport, *, clock=time.monotonic) -> dict:
    record = _checked(data_dir, record_id, account_id, token, deployed=False)
    if not _SENDING.acquire(blocking=False):
        raise _busy()
    steps = [_step(item["n"], item["purpose"], item["method"], item["path"])
             for item in plans.delete(record["finetune_name"], account_id)["requests"]]
    try:
        with cloudflare.Action(token=token, account_id=account_id, transport=transport, clock=clock) as action:
            del token
            listed = action.send(1, "GET", f"/accounts/{account_id}/ai/finetunes")
            steps[0].update(status=listed.status, milliseconds=round(listed.milliseconds, 1), outcome="done")
            result = listed.body.get("result") if isinstance(listed.body, dict) else None
            if not isinstance(result, list):
                raise Failure("reply_unreadable", "Cloudflare's list of fine-tunes was not in a shape the lab can read "
                              "(that shape is not stated on any page read). Nothing was deleted.", request=1, status=listed.status)
            named = [item for item in result if isinstance(item, dict) and item.get("name") == record["finetune_name"]]
            if not named:
                record.update(state="not_found", deleted_at=_now())
                _write(data_dir, record)
                return dict(record=read_record(data_dir, record_id), requests=steps, outcome="not_found")
            found = named[0].get("id")
            if not isinstance(found, str) or not plans.FINETUNE_ID.fullmatch(found) or \
                    (record["finetune_id_sha256"] is not None and sha(found) != record["finetune_id_sha256"]):
                raise Failure("finetune_mismatch", f"A fine-tune named {record['finetune_name']} is listed, but its id is not the "
                              "one this lab recorded, so it was not deleted.", request=1, status=listed.status,
                              may_have_arrived=True)
            action.learn_finetune(found)
            gone = action.send(2, "DELETE", f"/accounts/{account_id}/ai/finetunes/{found}")
            steps[1].update(status=gone.status, milliseconds=round(gone.milliseconds, 1), outcome="done")
        record.update(state="deleted", deleted_at=_now())
        _write(data_dir, record)
        return dict(record=read_record(data_dir, record_id), requests=steps, outcome="deleted")
    except Failure as failure:
        if failure.status == 404 and failure.request == 2:
            record.update(state="not_found", deleted_at=_now())
            _write(data_dir, record)
            return dict(record=read_record(data_dir, record_id), requests=steps, outcome="not_found")
        if failure.request in (1, 2):
            steps[failure.request - 1].update(status=failure.status, outcome="failed" if failure.may_have_arrived else "not sent")
        raise _failed_reply(failure, steps) from None
    finally:
        _SENDING.release()


def run_there(data_dir, record_id: str, account_id: str, token: str, prompt: str, transport, *, clock=time.monotonic) -> dict:
    """The prompt sent `RUNS` times to Workers AI with the deployed fine-tune; each reply's text,
    Cloudflare's usage figures if it gives them, and the time by the lab's clock."""
    record = _checked(data_dir, record_id, account_id, token, deployed=True)
    # Returned with the result, so with a placeholder for the account ID.
    made = plans.run(record["model_id"], record["finetune_name"], prompt, None)
    body = plans.json_body({"prompt": prompt, "lora": record["finetune_name"], "raw": True,
                            "max_tokens": plans.MAX_TOKENS, "seed": plans.SEED})
    if not _SENDING.acquire(blocking=False):
        raise _busy()
    runs = []
    try:
        with cloudflare.Action(token=token, account_id=account_id, transport=transport, clock=clock) as action:
            del token
            for n in range(1, RUNS + 1):
                reply = action.send(n, "POST", f"/accounts/{account_id}/ai/run/{record['model_id']}", json_bytes=body)
                result = reply.body.get("result") if isinstance(reply.body, dict) else None
                text = result.get("response") if isinstance(result, dict) else None
                usage = result.get("usage") if isinstance(result, dict) else None
                runs.append(dict(n=n, status=reply.status, milliseconds=round(reply.milliseconds, 1),
                                 text=action.redact(text) if isinstance(text, str) else None,
                                 usage={key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                                        if type(usage.get(key)) in (int, float)} if isinstance(usage, dict) else None))
    except Failure as failure:
        raise _failed_reply(failure) from None
    finally:
        _SENDING.release()
    return dict(side="there", plan=made, runs=runs, sent_bytes=len(body) * len(runs))


def sending() -> bool:
    return _SENDING.locked()
