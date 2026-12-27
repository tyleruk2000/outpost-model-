"""A stand-in for Cloudflare's fine-tune and run endpoints, answered inside the lab's own
process through `httpx.MockTransport`: nothing it handles leaves the machine (lab-4gh.10,
phase 3). The server tests use it, and the browser tests' lab uses it when the end-to-end
harness switches it on (`MODELLAB_REMOTE_RUN_FAKE_CLOUDFLARE`, refused anywhere else; see
`fake_mode`).

It answers in the shapes Cloudflare's pages show where they show one (create: `result.id`;
upload: `success`; delete: 200 or 404) and in the lab's own reading where they do not (the
list, and the run reply's `result` envelope), which `workers_ai_rules.json` lists as not
checked. It keeps what it was sent without the token: for each request, the method, the
path, the body's size and whether a bearer token came with it.
"""
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import uuid

import httpx

from .plan import HOST

FLAG = "MODELLAB_REMOTE_RUN_FAKE_CLOUDFLARE"
REPLY = "A reply from the lab's stand-in for Cloudflare, not from Workers AI."
_ACCOUNT = r"/client/v4/accounts/([A-Za-z0-9]{1,64})"


class FakeCloudflare:
    def __init__(self):
        self._lock = threading.Lock()
        self.finetunes: dict[str, dict] = {}
        self.received: list[dict] = []
        # Set by a test to answer the next request of a kind otherwise: (method, path pattern) -> response maker.
        self.overrides: list[tuple[str, str, object]] = []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def _log(self, request: httpx.Request, body: bytes, path: str) -> None:
        bearer = request.headers.get("authorization", "")
        # Each header's name and value as sent (for the server tests' comparison with the plan),
        # never served: `log()` leaves them out unless asked, and the lab's route does not ask.
        headers = [(name.decode("latin-1").lower(), value.decode("latin-1")) for name, value in request.headers.raw]
        self.received.append(dict(method=request.method, host=request.url.host, path=path, bytes=len(body),
                                  bearer=bearer.startswith("Bearer ") and len(bearer) > 7, headers=headers))

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = request.read()
        path = request.url.path
        shown = re.sub(_ACCOUNT, "/client/v4/accounts/<account>", path)
        with self._lock:
            for id_ in self.finetunes:
                shown = shown.replace(id_, "<finetune>")
            self._log(request, body, shown)
            for index, (method, pattern, make) in enumerate(self.overrides):
                if method == request.method and re.fullmatch(pattern, path):
                    del self.overrides[index]
                    return make(request)
            if request.url.host != HOST:
                return httpx.Response(421, json={"success": False, "errors": [{"message": "not Cloudflare's address"}]})
            if not request.headers.get("authorization", "").startswith("Bearer "):
                return httpx.Response(401, json={"success": False, "errors": [{"message": "Authentication error"}]})
            return self._answer(request, path, body)

    def _answer(self, request, path, body):
        if re.fullmatch(_ACCOUNT + r"/ai/finetunes", path) and request.method == "POST":
            fields = json.loads(body)
            id_ = str(uuid.uuid4())
            self.finetunes[id_] = dict(name=fields["name"], model=fields["model"], assets={})
            return httpx.Response(200, json={"result": {"id": id_, "name": fields["name"], "model": fields["model"],
                                                        "public": False, "created_at": "2026-12-27T00:00:00Z",
                                                        "modified_at": "2026-12-27T00:00:00Z"}, "success": True})
        if re.fullmatch(_ACCOUNT + r"/ai/finetunes", path) and request.method == "GET":
            return httpx.Response(200, json={"result": [dict(id=id_, name=item["name"], model=item["model"])
                                                        for id_, item in self.finetunes.items()], "success": True})
        found = re.fullmatch(_ACCOUNT + r"/ai/finetunes/([^/]+)/finetune-assets", path)
        if found and request.method == "POST":
            item = self.finetunes.get(found[2])
            if item is None:
                return httpx.Response(404, json={"success": False, "errors": [{"message": "Finetune not found."}]})
            name = re.search(rb'name="file_name"\r\n\r\n([^\r]+)\r\n', body)
            item["assets"][name[1].decode() if name else "?"] = len(body)
            return httpx.Response(200, json={"success": True})
        found = re.fullmatch(_ACCOUNT + r"/ai/finetunes/([^/]+)", path)
        if found and request.method == "DELETE":
            item = self.finetunes.pop(found[2], None)
            if item is None:
                return httpx.Response(404, json={"success": False, "errors": [{"message": "Finetune not found."}]})
            return httpx.Response(200, json={"result": {"id": found[2], "name": item["name"]}, "success": True})
        if re.fullmatch(_ACCOUNT + r"/ai/run/@cf/.+", path) and request.method == "POST":
            fields = json.loads(body)
            known = any(item["name"] == fields.get("lora") for item in self.finetunes.values())
            if not known:
                return httpx.Response(400, json={"success": False, "errors": [{"message": "LoRA not found"}]})
            return httpx.Response(200, json={"result": {"response": REPLY, "usage": {
                "prompt_tokens": len(fields["prompt"].split()), "completion_tokens": len(REPLY.split()),
                "total_tokens": len(fields["prompt"].split()) + len(REPLY.split())}}, "success": True})
        return httpx.Response(404, json={"success": False, "errors": [{"message": "No such route"}]})

    def log(self, headers: bool = False) -> list[dict]:
        with self._lock:
            return [{key: value for key, value in item.items() if headers or key != "headers"} for item in self.received]


def _identity(path: str) -> str:
    found = os.lstat(path)
    return f"{found.st_dev}:{found.st_ino}"


def fake_mode(data_dir, environ=os.environ) -> bool:
    """Whether this lab answers Cloudflare's requests with the stand-in. Only when the flag
    is `1` and the data folder is the end-to-end harness's own disposable one (the checks of
    `e2e/disposable-data.mjs`: the folder it made under the system's temporary folder, by
    name and identity). The flag set anywhere else stops the lab from starting."""
    flag = environ.get(FLAG, "")
    if flag in ("", "0"):
        return False
    real = os.path.realpath(data_dir)
    expected = environ.get("MODELLAB_E2E_DATA", "")
    ok = flag == "1" and expected and real == os.path.realpath(expected) \
        and os.path.dirname(real) == os.path.realpath(tempfile.gettempdir()) \
        and Path(real).name.startswith("modellab-e2e-") and os.path.isdir(real) \
        and environ.get("MODELLAB_E2E_DATA_IDENTITY") == _identity(real)
    if not ok:
        raise RuntimeError(f"{FLAG} is set, but this lab's data folder is not the end-to-end tests' disposable one. "
                           "The stand-in for Cloudflare is for those tests only; unset it to start the lab.")
    return True
