"""The deploy plan: every request the lab would send to Cloudflare for one export, made and
shown before anything is sent (lab-4gh.10, phase 3). Pure: nothing here connects out,
reads a token or writes a file.

**What a plan says.** For each request: the method, the host, the path, each header (the
token shown only as a placeholder), what the body holds, field by field, and its exact
size in bytes. The bodies are made here, byte for byte, and `cloudflare.py` sends exactly
these bytes: the JSON is written compactly, and a multipart body uses a boundary made from
the file's own SHA-256, so the same export always gives the same plan.

**What backs it.** Every path, field, reply field and limit names the quotations in
`workers_ai_rules.json` it rests on. What no quotation backs carries `not_verified`, naming
the `not_checked` entry that says why. A test checks both, and that each name used is
written in the quotations it cites.

**Its SHA-256** is over the plan's canonical JSON. The token is never part of a plan; the
account ID is (it is in every address), so a plan is held only in the server's memory.
"""
import hashlib
import json
import re

from modellab.canonical import canonical_bytes

from .rules import Rules

HOST = "api.cloudflare.com"
TOKEN_SHOWN = "Bearer <your API token>"
ACCOUNT_SHOWN = "<account>"
FINETUNE_SHOWN = "<finetune>"
# The account ID goes into every address, so only letters and digits are taken: nothing
# typed can change the path. Cloudflare's example IDs are 32 hexadecimal characters; that is
# an example, not a stated rule, so it is not required.
ACCOUNT_ID = re.compile(r"[A-Za-z0-9]{1,64}")
FINETUNE_ID = re.compile(r"[0-9a-fA-F-]{8,64}")
# What a comparison sends: the same on both sides, and shown.
MAX_TOKENS = 32
SEED = 42
MAX_PROMPT_BYTES = 2000
VERSION = 1
# The headers the client itself adds to every request, besides those each request lists:
# fixed here and sent exactly so (`cloudflare.Action` removes the client library's own,
# which named the library and its version). Content-Length is each body's size, as shown.
USER_AGENT = "modellab"
CLIENT_HEADERS = (
    ("Host", HOST, "The address's host."),
    ("User-Agent", USER_AGENT, "The lab's name only: no version, machine or person."),
    ("Accept", "application/json", "The lab reads only JSON replies."),
    ("Accept-Encoding", "identity", "Replies uncompressed, so the lab's limit on a reply's size is a limit on what it holds."),
    ("Content-Length", "the body's size in bytes, as shown", "Sent only with a body."),
)


class PlanRefused(ValueError):
    pass


def finetune_name(report: dict) -> str:
    """`modellab-<run>-step-<n>-<export>`: made by the lab, no secret in it, unique per export,
    so a deletion after a restart can find the fine-tune again by name."""
    source = report["source"]
    run = re.sub(r"[^a-z0-9]+", "-", str(source.get("id", "")).lower()).strip("-")[:12] or "adapter"
    step = source.get("step")
    return f"modellab-{run}" + (f"-step-{step}" if step is not None else "") + f"-{report['id'][:8]}"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def multipart(file_name: str, data: bytes) -> tuple[str, bytes, bytes]:
    """The content type, and the bytes before and after the file, of one asset upload with
    the fields `file_name` and `file`. Refuses a file that holds its own boundary."""
    boundary = f"modellab-{_sha(data)[:32]}"
    if boundary.encode("ascii") in data:
        raise PlanRefused("the file holds the boundary that would separate its parts")
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file_name\"\r\n\r\n{file_name}\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{file_name}\"\r\n"
            "Content-Type: application/octet-stream\r\n\r\n").encode("ascii")
    tail = f"\r\n--{boundary}--\r\n".encode("ascii")
    return f"multipart/form-data; boundary={boundary}", head, tail


def json_body(fields: dict) -> bytes:
    return json.dumps(fields, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _field(name, value, facts, not_verified=None, why=""):
    return dict(name=name, value=value, facts=list(facts), not_verified=not_verified, why=why)


def _authorization(facts):
    return dict(name="Authorization", value=TOKEN_SHOWN, facts=list(facts), not_verified=None,
                why="Your token goes here, typed for this action only; it is not part of the plan.")


def _content_type(value, facts):
    return dict(name="Content-Type", value=value, facts=list(facts), not_verified=None, why="")


def _request(n, purpose, method, path, headers, body, reply, facts, not_verified=()):
    return dict(n=n, purpose=purpose, method=method, host=HOST, path=path, address=f"https://{HOST}/client/v4{path}",
                headers=headers, body=body, reply_used=reply, facts=list(facts), not_verified=list(not_verified))


def _sealed(plan: dict) -> dict:
    plan = {**plan, "client_headers": [dict(name=name, value=value, why=why) for name, value, why in CLIENT_HEADERS]}
    return {**plan, "sha256": _sha(canonical_bytes(plan))}


def deploy(report: dict, files: dict[str, bytes], rules: Rules, account_id: str | None) -> dict:
    """The three requests a deploy sends for this export: create the fine-tune, then upload
    each of the two files to it. `files` are the export's two files as they are now;
    `account_id` None makes the example plan, with a placeholder in every address."""
    if account_id is not None and not ACCOUNT_ID.fullmatch(account_id):
        raise PlanRefused("An account ID is letters and digits only.")
    account = ACCOUNT_SHOWN if account_id is None else account_id
    if sorted(files) != sorted(rules.file_names):
        raise PlanRefused("The export does not hold exactly the two recorded files.")
    model_id = report["base"]["model_id"]
    name = finetune_name(report)
    create = json_body({"model": model_id, "name": name})
    requests = [_request(
        1, "Create the fine-tune: an empty, named record on your account that will hold the two files.",
        "POST", f"/accounts/{account}/ai/finetunes",
        [_authorization(["rest_create"]), _content_type("application/json", ["rest_create"])],
        dict(kind="json", bytes=len(create), text=create.decode("ascii"), fields=[
            _field("model", model_id, ["api_create_body", "rest_create", "mistral_id"]),
            _field("name", name, ["api_create_body", "rest_create"], "fine_tune_name_rules",
                   "Which characters and length a name may have is not stated; this one is lower-case letters, digits and hyphens."),
        ]),
        [_field("result.id", "the new fine-tune's id, used in the next two addresses", ["api_create_reply_id"]),
         _field("success", "true, or the request failed", ["api_create_reply_success"])],
        ["rest_create", "api_create_path"])]
    for n, file_name in ((2, "adapter_config.json"), (3, "adapter_model.safetensors")):
        data = files[file_name]
        content_type, head, tail = multipart(file_name, data)
        requests.append(_request(
            n, f"Upload {file_name} to the fine-tune.", "POST",
            f"/accounts/{account}/ai/finetunes/{FINETUNE_SHOWN}/finetune-assets",
            [_authorization(["rest_upload"]), _content_type("multipart/form-data; boundary=<made from the file's SHA-256>",
                                                            ["rest_upload", "api_asset_upload_form"])],
            dict(kind="multipart", bytes=len(head) + len(data) + len(tail), fields=[
                _field("file_name", file_name, ["api_upload_file_name", "rest_upload_each"]),
                _field("file", f"{file_name}: {len(data):,} bytes, SHA-256 {_sha(data)}", ["api_asset_upload_file", "rest_upload"]),
            ], file=dict(name=file_name, bytes=len(data), sha256=_sha(data)), framing_bytes=len(head) + len(tail)),
            [_field("success", "true, or the request failed", ["api_asset_upload_reply"])],
            ["api_asset_upload_path", "rest_upload", "rest_upload_name_or_id"], ["upload_path_slash"]))
    total = sum(item["body"]["bytes"] for item in requests)
    return _sealed(dict(
        version=VERSION, kind="deploy", export_id=report["id"], model_id=model_id, finetune_name=name,
        account=account, account_shown=account_id is not None, host=HOST, requests=requests, total_bytes=total,
        files=[dict(name=file_name, bytes=len(files[file_name]), sha256=_sha(files[file_name])) for file_name in sorted(files)],
        creates=dict(text=f"This creates a fine-tune named {name} on your account.",
                     limit=dict(value=rules.max_adapters, facts=["lora_adapter_count"]),
                     used=dict(value=None, not_verified="finetune_count_used",
                               why="How many your account holds already is not known: the lab asks Cloudflare nothing to make this plan, and Deploy does not ask either.")),
        no_edit=dict(facts=["lora_no_edit"]),
        not_sent=["your token (typed for this action only; shown here as a placeholder)",
                  "anything about you, your runs or this machine beyond the two files, the fine-tune's name (which holds the run's id and step) and the headers listed"]))


def run(model_id: str, finetune: str, prompt: str, account_id: str | None) -> dict:
    """The request a comparison sends to Workers AI for one run: the prompt as the lab wrote
    it (`raw: true`, so Cloudflare applies no chat template of its own), the fine-tune by name."""
    if account_id is not None and not ACCOUNT_ID.fullmatch(account_id):
        raise PlanRefused("An account ID is letters and digits only.")
    encoded = prompt.encode("utf-8")
    if not encoded or len(encoded) > MAX_PROMPT_BYTES:
        raise PlanRefused(f"A prompt is 1 to {MAX_PROMPT_BYTES:,} bytes of text.")
    account = ACCOUNT_SHOWN if account_id is None else account_id
    body = json_body({"prompt": prompt, "lora": finetune, "raw": True, "max_tokens": MAX_TOKENS, "seed": SEED})
    request = _request(
        1, "Run the base model with your fine-tune applied, on your prompt.", "POST",
        f"/accounts/{account}/ai/run/{model_id}",
        [_authorization(["run_rest"]), _content_type("application/json", ["run_rest"])],
        dict(kind="json", bytes=len(body), text=None, fields=[
            _field("prompt", f"your prompt, {len(encoded):,} bytes", ["mistral_input_required"], "prompt_or_messages",
                   "The model's input schema requires prompt; the LoRA page's example sends messages."),
            _field("lora", finetune, ["mistral_input_lora", "run_rest"]),
            _field("raw", True, ["mistral_input_raw", "run_template"]),
            _field("max_tokens", MAX_TOKENS, ["mistral_input_max_tokens"]),
            _field("seed", SEED, ["mistral_input_seed"]),
        ]),
        [_field("result.response", "the reply's text", ["mistral_output_response"], "run_reply_envelope",
                "The schema names response; that it comes inside result is shown on the REST API page for another model."),
         _field("result.usage", "prompt_tokens, completion_tokens and total_tokens", ["mistral_output_usage"], "run_reply_envelope",
                "As for response.")],
        ["run_rest"])
    return _sealed(dict(version=VERSION, kind="run", model_id=model_id, finetune_name=finetune, account=account,
                        prompt_sha256=_sha(encoded), host=HOST, requests=[request], total_bytes=len(body),
                        rate_limit=dict(facts=["limits_text_generation"])))


def delete(finetune: str, account_id: str | None) -> dict:
    """The two requests a deletion sends: list the account's fine-tunes, to find this one by
    its recorded name, then delete it by the id found (checked against the recorded one)."""
    account = ACCOUNT_SHOWN if account_id is None else account_id
    requests = [
        _request(1, f"List your fine-tunes, to find the one named {finetune}.", "GET", f"/accounts/{account}/ai/finetunes",
                 [_authorization(["rest_list"])], dict(kind="none", bytes=0, fields=[]),
                 [_field("result", "each fine-tune's id and name", ["rest_list"], "list_reply_shape",
                         "The reply to a list is not shown on any page read; the lab looks for id and name.")],
                 ["rest_list"]),
        _request(2, f"Delete the fine-tune named {finetune}, by the id the list gave.", "DELETE",
                 f"/accounts/{account}/ai/finetunes/{FINETUNE_SHOWN}", [_authorization(["api_delete_auth"])],
                 dict(kind="none", bytes=0, fields=[]),
                 [_field("status", "200 deleted, 404 not found", ["api_delete_reply", "api_delete_not_found"])],
                 ["api_delete", "api_delete_effect"]),
    ]
    return _sealed(dict(version=VERSION, kind="delete", finetune_name=finetune, account=account, host=HOST,
                        requests=requests, total_bytes=0, command="cf ai finetunes delete <FINETUNE_ID>",
                        command_facts=["cli_delete"]))
