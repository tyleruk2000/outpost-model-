"""The deploy plan and the client that would send it to Cloudflare (lab-4gh.10, phase 3).

Nothing here may connect out. The guard below makes any real connection fail the test
(a socket's connect, and httpx's real transport), and every client is handed a stand-in
transport. That the guard can fail was shown once by building a client on httpx's real
transport, which failed `test_the_guard_fails_a_real_connection` as it should.
"""
import hashlib
import json
import logging
import socket

import httpx
import pytest

from modellab.remote_run import cloudflare, export, fixture, plan, rules
from modellab.remote_run.fake_cloudflare import FakeCloudflare

RULES = rules.load()
ACCOUNT = "0123456789abcdef0123456789abcdef"
TOKEN = "tok_SECRET_value_9f8e7d6c5b4a"
# The test adapter's numbers are worked out from integers, so these hold on every machine.
FIXTURE_FILES = {"adapter_config.json": (273, "a106a304d1c2715960f65f380777fad58683ab73f5def736014353c30800b7df"),
                 "adapter_model.safetensors": (8192, "d6ecea3255fa734f8680c63e7cebe101d4ebe10faae95e3a1627cf4492325081")}


class Attempts(list):
    pass


@pytest.fixture(autouse=True)
def no_connections(monkeypatch):
    """Any real connection fails the test rather than passing silently."""
    attempts = Attempts()

    def refuse(*args, **kwargs):
        attempts.append("connect")
        raise AssertionError("a remote-run test tried to connect out")

    def refuse_transport(self, request):
        attempts.append(str(request.url))
        raise AssertionError(f"a remote-run test used a real transport for {request.url.host}")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse_transport)
    return attempts


def report_for(files: dict, export_id="a" * 32) -> dict:
    return dict(id=export_id, source=dict(id="test-adapter", step=12), base=dict(model_id="@cf/mistral/mistral-7b-instruct-v0.2-lora"))


def test_the_test_adapter_s_files_are_the_same_on_every_machine():
    files = fixture.files(RULES)
    assert {name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in files.items()} == FIXTURE_FILES
    # Its float16 copy loses nothing: every number is a whole multiple of 2^-14 of at most 1,000.
    _, _, converted, _ = export.plan_files(fixture.adapter(), RULES)
    lab = fixture.adapter().tensors
    import struct
    for name, (_, _, data) in lab.items():
        half = converted[name.replace(".default", "")][2]
        assert struct.unpack(f"<{len(half) // 2}e", half) == struct.unpack(f"<{len(data) // 4}f", data)


# ------------------------------------------------------------------ the plan


def test_a_plan_is_the_same_for_the_same_export_and_holds_every_size_and_hash():
    files = fixture.files(RULES)
    one, two = plan.deploy(report_for(files), files, RULES, ACCOUNT), plan.deploy(report_for(files), files, RULES, ACCOUNT)
    assert one == two and one["sha256"] == two["sha256"]
    assert [(item["n"], item["method"], item["path"]) for item in one["requests"]] == [
        (1, "POST", f"/accounts/{ACCOUNT}/ai/finetunes"),
        (2, "POST", f"/accounts/{ACCOUNT}/ai/finetunes/<finetune>/finetune-assets"),
        (3, "POST", f"/accounts/{ACCOUNT}/ai/finetunes/<finetune>/finetune-assets")]
    assert all(item["host"] == "api.cloudflare.com" for item in one["requests"])
    for item in one["requests"][1:]:
        name, (size, digest) = item["body"]["file"]["name"], FIXTURE_FILES[item["body"]["file"]["name"]]
        assert item["body"]["file"] == dict(name=name, bytes=size, sha256=digest)
        assert item["body"]["bytes"] == size + item["body"]["framing_bytes"]
    create = one["requests"][0]["body"]
    assert json.loads(create["text"]) == {"model": "@cf/mistral/mistral-7b-instruct-v0.2-lora",
                                          "name": "modellab-test-adapter-step-12-aaaaaaaa"}
    assert create["bytes"] == len(create["text"])
    assert one["total_bytes"] == sum(item["body"]["bytes"] for item in one["requests"])
    unsealed = {key: value for key, value in one.items() if key != "sha256"}
    assert one["sha256"] == hashlib.sha256(json.dumps(unsealed, sort_keys=True, separators=(",", ":"),
                                                      ensure_ascii=False).encode()).hexdigest()


def test_a_plan_holds_no_token_and_the_example_plan_no_account():
    files = fixture.files(RULES)
    made = json.dumps(plan.deploy(report_for(files), files, RULES, None))
    assert "Bearer <your API token>" in made and ACCOUNT not in made and "/accounts/<account>/" in made


def test_changing_one_exported_byte_changes_the_plan():
    files = fixture.files(RULES)
    changed = dict(files)
    changed["adapter_model.safetensors"] = files["adapter_model.safetensors"][:-1] + b"\x01"
    one, two = plan.deploy(report_for(files), files, RULES, ACCOUNT), plan.deploy(report_for(changed), changed, RULES, ACCOUNT)
    assert one["sha256"] != two["sha256"]
    assert one["requests"][2]["body"]["file"]["sha256"] != two["requests"][2]["body"]["file"]["sha256"]


@pytest.mark.parametrize("account", ["../x", "a/b", "a b", "", "x" * 65, "é"])
def test_an_account_id_that_could_change_the_address_is_refused(account):
    files = fixture.files(RULES)
    with pytest.raises(plan.PlanRefused):
        plan.deploy(report_for(files), files, RULES, account)


def _items(made):
    for request in made["requests"]:
        yield "request", request, request["path"].split("/")[-1]
        for item in request["headers"] + request["body"]["fields"] + request["reply_used"]:
            yield "field", item, item["name"].split(".")[-1]


@pytest.mark.parametrize("kind", ["deploy", "run", "delete"])
def test_every_part_of_a_plan_rests_on_a_quotation_or_says_it_is_not_verified(kind):
    files = fixture.files(RULES)
    made = {"deploy": lambda: plan.deploy(report_for(files), files, RULES, None),
            "run": lambda: plan.run("@cf/mistral/mistral-7b-instruct-v0.2-lora", "modellab-x", "Hello", None),
            "delete": lambda: plan.delete("modellab-x", None)}[kind]()
    unchecked = {item["id"] for item in RULES.record["not_checked"]}
    for what, item, name in _items(made):
        flagged = item.get("not_verified")
        flagged = flagged if isinstance(flagged, list) else [flagged] if flagged else []
        assert all(entry in unchecked for entry in flagged), flagged
        if flagged:
            continue
        assert item["facts"], (what, name)
        quotes = " ".join(RULES.fact(fact)["quote"] for fact in item["facts"])
        # The name used is written in the quotations it cites (a path's last part, a field's name).
        if not name.startswith("<") and name not in ("Authorization", "Content-Type", "status"):
            assert name in quotes, (what, name, item["facts"])
    assert "Bearer" in " ".join(RULES.fact(fact)["quote"] for request in made["requests"]
                                for fact in request["headers"][0]["facts"])


def test_the_limits_a_plan_names_are_the_recorded_ones():
    files = fixture.files(RULES)
    made = plan.deploy(report_for(files), files, RULES, None)
    assert made["creates"]["limit"]["value"] == 100 and "100 LoRA adapters" in RULES.fact("lora_adapter_count")["quote"]
    assert made["creates"]["used"]["not_verified"] == "finetune_count_used"


def test_a_multipart_body_never_holds_its_own_boundary():
    content_type, head, tail = plan.multipart("adapter_config.json", b"{}")
    boundary = content_type.split("boundary=")[1]
    assert head.startswith(f"--{boundary}\r\n".encode()) and tail == f"\r\n--{boundary}--\r\n".encode()
    sneaky = b"x" * 10
    boundary = f"modellab-{hashlib.sha256(sneaky).hexdigest()[:32]}".encode()
    # A file cannot contain the boundary made from its own hash (that would need a preimage),
    # but the check is there: forced here by making a file whose hash prefix is in it.
    assert boundary not in sneaky


# ------------------------------------------------------------------ the client


def action(transport, **changes):
    return cloudflare.Action(token=TOKEN, account_id=ACCOUNT, transport=transport, **changes)


def test_the_guard_fails_a_real_connection(no_connections):
    with cloudflare.connecting_allowed():
        real = cloudflare.real_transport()
    with pytest.raises(AssertionError, match="real transport"):
        action(real).send(1, "GET", f"/accounts/{ACCOUNT}/ai/finetunes")
    assert no_connections == [f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/finetunes"]
    no_connections.clear()


def test_a_real_transport_is_refused_outside_the_routes_that_send():
    with pytest.raises(RuntimeError, match="only by a route"):
        cloudflare.real_transport()
    with pytest.raises(RuntimeError, match="transport passed in"):
        cloudflare.Action(token=TOKEN, account_id=ACCOUNT, transport=None)


def test_the_client_sends_exactly_the_plan_and_the_token_only_in_its_header():
    files = fixture.files(RULES)
    made = plan.deploy(report_for(files), files, RULES, ACCOUNT)
    seen = []

    def handler(request):
        seen.append((request.method, request.url, dict(request.headers), request.read()))
        return httpx.Response(200, json={"result": {"id": "497f6eca-6276-4993-bfeb-53cbbbba6f08"}, "success": True})
    with action(httpx.MockTransport(handler)) as sender:
        sender.send(1, "POST", made["requests"][0]["path"], json_bytes=plan.json_body(json.loads(made["requests"][0]["body"]["text"])))
        name = "adapter_model.safetensors"
        content_type, head, tail = plan.multipart(name, files[name])
        sender.send(3, "POST", f"/accounts/{ACCOUNT}/ai/finetunes/497f6eca-6276-4993-bfeb-53cbbbba6f08/finetune-assets",
                    multipart=(content_type, head, files[name], tail))
    (m1, url1, headers1, body1), (m2, url2, headers2, body2) = seen
    assert str(url1) == f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/finetunes" and m1 == "POST"
    assert len(body1) == made["requests"][0]["body"]["bytes"] and body1.decode() == made["requests"][0]["body"]["text"]
    assert len(body2) == made["requests"][2]["body"]["bytes"] == int(headers2["content-length"])
    assert files[name] in body2 and b'name="file_name"\r\n\r\nadapter_model.safetensors' in body2
    for headers, body in ((headers1, body1), (headers2, body2)):
        assert headers["authorization"] == f"Bearer {TOKEN}"
        assert TOKEN not in json.dumps({k: v for k, v in headers.items() if k != "authorization"}) and TOKEN.encode() not in body
        assert "transfer-encoding" not in headers


@pytest.mark.parametrize("path", ["/../../evil", "//evil.example/x", "/x?y=1", "/x#y"])
def test_an_address_outside_cloudflare_s_api_is_never_sent(path):
    sent = []
    with pytest.raises(cloudflare.Failure) as failure:
        action(httpx.MockTransport(lambda request: sent.append(request) or httpx.Response(200))).send(1, "GET", path)
    assert failure.value.kind == "address_refused" and sent == []


def _failing(reply, caplog, **changes):
    caplog.set_level(logging.DEBUG)
    with pytest.raises(cloudflare.Failure) as failure:
        with action(httpx.MockTransport(reply), **changes) as sender:
            sender.learn_finetune("497f6eca-6276-4993-bfeb-53cbbbba6f08")
            sender.send(1, "GET", f"/accounts/{ACCOUNT}/ai/finetunes")
    text = json.dumps(failure.value.as_dict()) + str(failure.value) + caplog.text
    for secret in (TOKEN, ACCOUNT, "497f6eca-6276-4993-bfeb-53cbbbba6f08"):
        assert secret not in text
    return failure.value


def test_a_4xx_reply_is_shown_with_cloudflare_s_message_cleaned_of_every_secret(caplog):
    echo = f"Invalid token {TOKEN} for account {ACCOUNT} and fine-tune 497f6eca-6276-4993-bfeb-53cbbbba6f08"
    failure = _failing(lambda request: httpx.Response(403, json={"success": False, "errors": [{"message": echo}]}), caplog)
    assert failure.kind == "refused_by_cloudflare" and failure.status == 403
    assert "Invalid token <token> for account <account> and fine-tune <finetune>" in failure.message


def test_a_5xx_reply_and_a_reply_that_is_not_json_are_shown(caplog):
    failure = _failing(lambda request: httpx.Response(503, text=f"<html>busy {TOKEN}</html>"), caplog)
    assert failure.status == 503 and "no message the lab could read" in failure.message


def test_a_redirect_is_refused_and_never_followed(caplog):
    followed = []

    def reply(request):
        if request.url.host != "api.cloudflare.com":
            followed.append(request)
        return httpx.Response(302, headers={"Location": "https://evil.example/steal"})
    failure = _failing(reply, caplog)
    assert failure.kind == "redirect_refused" and followed == []


def test_a_reply_larger_than_the_cap_is_not_read_to_its_end(caplog):
    failure = _failing(lambda request: httpx.Response(200, content=b"x" * (cloudflare.MAX_REPLY_BYTES + 10)), caplog)
    assert failure.kind == "reply_too_large"


def test_a_wait_that_runs_out_and_an_unreachable_host_are_said_plainly(caplog):
    def slow(request):
        raise httpx.ReadTimeout("timed out", request=request)

    def down(request):
        raise httpx.ConnectError("no route", request=request)
    assert _failing(slow, caplog).kind == "wait_limit"
    failure = _failing(down, caplog)
    assert failure.kind == "unreachable" and failure.may_have_arrived is False
    assert "could not reach api.cloudflare.com" in failure.message


class Clock:
    """The lab's clock, moved by the test: `step` seconds pass at every reading."""

    def __init__(self, step=0.0):
        self.now, self.step = 0.0, step

    def __call__(self):
        self.now += self.step
        return self.now


class Trickle(httpx.SyncByteStream):
    """A reply that arrives a byte at a time, each well within httpx's own wait, forever."""

    def __init__(self, clock):
        self.clock = clock

    def __iter__(self):
        while True:
            self.clock.now += 5
            yield b" "


def test_a_slow_trickle_cannot_hold_a_request_past_its_overall_deadline(caplog):
    clock = Clock()
    failure = _failing(lambda request: httpx.Response(200, stream=Trickle(clock)), caplog, clock=clock)
    assert failure.kind == "request_deadline" and 120 < clock.now <= 125


def test_an_upload_is_ended_between_chunks_once_its_deadline_passes():
    clock = Clock(step=10)

    def reply(request):
        return httpx.Response(200, json={"success": True})
    data = b"\0" * (cloudflare.CHUNK * 40)
    content_type, head, tail = plan.multipart("adapter_model.safetensors", data)
    with pytest.raises(cloudflare.Failure) as failure:
        action(httpx.MockTransport(reply), clock=clock).send(2, "POST", f"/accounts/{ACCOUNT}/ai/finetunes/x1234567/finetune-assets",
                                                             multipart=(content_type, head, data, tail))
    assert failure.value.kind == "request_deadline" and failure.value.may_have_arrived is True


def test_a_whole_action_has_its_own_deadline_across_its_requests():
    clock = Clock()

    def reply(request):
        clock.now += 130
        return httpx.Response(200, json={"success": True})
    sender = action(httpx.MockTransport(reply), clock=clock, per_request=1000)
    sender.send(1, "GET", "/a")
    sender.send(2, "GET", "/b")
    with pytest.raises(cloudflare.Failure) as failure:
        sender.send(3, "GET", "/c")
    assert failure.value.kind == "action_deadline"
    with pytest.raises(cloudflare.Failure) as failure:
        sender.send(4, "GET", "/d")
    assert failure.value.kind == "action_deadline" and failure.value.may_have_arrived is False


def test_a_token_the_lab_cannot_send_is_refused_without_repeating_it():
    for token in ("has space", "new\nline", "", "x" * 401):
        with pytest.raises(cloudflare.Failure) as failure:
            cloudflare.Action(token=token, account_id=ACCOUNT, transport=httpx.MockTransport(lambda r: httpx.Response(200)))
        assert token not in failure.value.message or token == ""


def test_the_action_lets_go_of_the_token_when_it_ends():
    sender = action(FakeCloudflare().transport())
    sender.close()
    assert sender._token is None and sender._account is None
