"""The deploy, compare and delete routes of Train → Run elsewhere (lab-4gh.10, phase 3),
against the lab's stand-in for Cloudflare. Nothing connects out: the guard of
`test_remote_run_plan` fails any real connection, and each lab is handed the stand-in's
transport. Removing that hand-over (so the routes made a real transport) failed
`test_a_whole_deploy_sends_exactly_the_plan` on 27 December 2026, as it should: the guard
refused the real transport's first request and the deploy ended as failed. It was then
restored.
"""
import json
import logging
import os
from pathlib import Path

import pytest

from conftest import running_lab
from modellab.remote_run import cloudflare, deploys, export, fake_cloudflare, fixture, plan, routes, rules
from test_remote_run_plan import FIXTURE_FILES, no_connections  # noqa: F401  (the guard, used by every test here)

ACCOUNT = "0123456789abcdef0123456789abcdef"
OTHER = "fedcba9876543210fedcba9876543210"
TOKEN = "tok_SECRET_value_9f8e7d6c5b4a"
ORIGIN = {"Origin": "http://testserver"}
PAGE = {**ORIGIN, "X-Modellab-Page": "1"}
FIXTURES = Path(__file__).resolve().parents[2] / "web" / "src" / "features" / "remoteRun" / "fixtures"


@pytest.fixture(autouse=True)
def fresh_state():
    deploys.forget_plans()
    yield
    deploys.forget_plans()


@pytest.fixture
def lab(tmp_path):
    with running_lab(tmp_path / "data") as lab:
        lab.fake = fake_cloudflare.FakeCloudflare()
        lab.app.state.remote_run_transport = lab.fake.transport()
        lab.export = export.export(lab.data_dir, fixture.adapter(), rules.load())
        yield lab


def post(lab, path, body):
    return lab.client.post(path, json=body, headers=PAGE)


def planned(lab, account=ACCOUNT):
    reply = post(lab, f"/api/remote-run/exports/{lab.export['id']}/plan", {"account_id": account})
    assert reply.status_code == 200, reply.text
    return reply.json()


def deployed(lab):
    made = planned(lab)
    record = deploys.start_deploy(lab.data_dir, made["sha256"], TOKEN, lab.fake.transport(), export_id=lab.export["id"],
                                  wait=True)
    assert record["state"] == "deployed", record
    return made, record


def everything_written(root: Path) -> bytes:
    return b"".join(path.read_bytes() for path in root.rglob("*") if path.is_file())


def assert_no_secret(lab, *texts):
    for secret in (TOKEN, ACCOUNT):
        assert secret.encode() not in everything_written(lab.data_dir)
        for text in texts:
            assert secret not in text


# ------------------------------------------------------------------ the plan


def test_the_plan_is_made_from_the_export_and_sends_nothing(lab):
    made = planned(lab)
    assert lab.fake.log() == []
    assert made["export_id"] == lab.export["id"]
    assert [item["body"].get("file", {}).get("sha256") for item in made["requests"][1:]] == \
        [FIXTURE_FILES[name][1] for name in ("adapter_config.json", "adapter_model.safetensors")]
    assert made["finetune_name"] == f"modellab-test-adapter-step-12-{lab.export['id'][:8]}"
    # Held in memory only: nothing about the plan or the account is written.
    assert ACCOUNT.encode() not in everything_written(lab.data_dir)


def test_a_plan_for_an_export_whose_files_changed_is_refused(lab):
    weights = lab.data_dir / lab.export["folder"] / "adapter_model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1] + b"\x07")
    reply = post(lab, f"/api/remote-run/exports/{lab.export['id']}/plan", {"account_id": ACCOUNT})
    assert reply.status_code == 409 and reply.json()["error"]["code"] == "remote_run_export_changed"


# ------------------------------------------------------------------ the deploy


def test_a_whole_deploy_sends_exactly_the_plan(lab, caplog):
    caplog.set_level(logging.DEBUG)
    made = planned(lab)
    reply = post(lab, f"/api/remote-run/exports/{lab.export['id']}/deploy", {"plan_sha256": made["sha256"], "api_token": TOKEN})
    assert reply.status_code == 200, reply.text
    record_id = reply.json()["id"]
    for _ in range(200):
        record = lab.client.get(f"/api/remote-run/deploys/{record_id}").json()
        if not record["live"]:
            break
    assert record["state"] == "deployed" and record["created_on_account"] is True
    assert [(item["method"], item["host"], item["path"], item["bytes"], item["bearer"]) for item in lab.fake.log()] == [
        (request["method"], "api.cloudflare.com", "/client/v4" + request["path"].replace(ACCOUNT, "<account>"),
         request["body"]["bytes"], True) for request in made["requests"]]
    assert [item["status"] for item in record["requests"]] == [200, 200, 200]
    assert record["finetune_name"] == made["finetune_name"] and len(record["finetune_id_last4"]) == 4
    assert record["account_sha256"] == deploys.sha(ACCOUNT)
    assert_no_secret(lab, reply.text, json.dumps(record), caplog.text, json.dumps(lab.client.get("/api/remote-run/deploys").json()))
    (stored,) = list((lab.data_dir / "remote-run" / "deploys").glob("*.json"))
    finetune = next(iter(lab.fake.finetunes))
    assert finetune.encode() not in stored.read_bytes() and finetune not in json.dumps(record)


def test_a_deploy_without_the_current_plan_is_refused_before_anything_is_sent(lab):
    reply = post(lab, f"/api/remote-run/exports/{lab.export['id']}/deploy", {"plan_sha256": "0" * 64, "api_token": TOKEN})
    assert reply.status_code == 409 and reply.json()["error"]["code"] == "remote_run_plan_stale"
    made = planned(lab)
    deploys.start_deploy(lab.data_dir, made["sha256"], TOKEN, lab.fake.transport(), wait=True)
    # A plan is sent once.
    again = post(lab, f"/api/remote-run/exports/{lab.export['id']}/deploy", {"plan_sha256": made["sha256"], "api_token": TOKEN})
    assert again.status_code == 409 and len(lab.fake.log()) == 3
    assert TOKEN not in reply.text + again.text


def test_a_plan_is_held_for_ten_minutes_only():
    made = dict(sha256="1" * 64, export_id="e")
    deploys.hold_plan(made, ACCOUNT, clock=lambda: 0.0)
    assert deploys.take_plan("1" * 64, clock=lambda: 601.0) is None


def test_a_deploy_whose_export_changed_after_the_plan_is_refused_and_sends_nothing(lab):
    made = planned(lab)
    weights = lab.data_dir / lab.export["folder"] / "adapter_model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1] + b"\x07")
    reply = post(lab, f"/api/remote-run/exports/{lab.export['id']}/deploy", {"plan_sha256": made["sha256"], "api_token": TOKEN})
    assert reply.status_code == 409 and reply.json()["error"]["code"] == "remote_run_export_changed"
    assert lab.fake.log() == []


def test_a_deploy_from_another_site_is_refused_before_anything_is_sent(lab):
    made = planned(lab)
    reply = lab.client.post(f"/api/remote-run/exports/{lab.export['id']}/deploy", json={"plan_sha256": made["sha256"], "api_token": TOKEN},
                            headers={"Origin": "https://elsewhere.example"})
    assert reply.status_code == 403 and lab.fake.log() == []


def test_a_token_that_is_too_long_is_refused_without_being_repeated(lab):
    made = planned(lab)
    long = TOKEN * 20
    reply = post(lab, f"/api/remote-run/exports/{lab.export['id']}/deploy", {"plan_sha256": made["sha256"], "api_token": long})
    assert reply.status_code == 422 and TOKEN not in reply.text and lab.fake.log() == []


def _deploy_failing(lab, method, pattern, make):
    lab.fake.overrides.append((method, pattern, make))
    made = planned(lab)
    return deploys.start_deploy(lab.data_dir, made["sha256"], TOKEN, lab.fake.transport(), wait=True)


def test_a_failed_upload_says_which_request_and_what_was_already_made(lab, caplog):
    import httpx
    caplog.set_level(logging.DEBUG)
    record = _deploy_failing(lab, "POST", r".*/finetune-assets", lambda request: httpx.Response(
        400, json={"success": False, "errors": [{"message": f"bad file for {ACCOUNT} with {TOKEN}"}]}))
    assert record["state"] == "failed" and record["created_on_account"] is True
    assert record["failure"]["request"] == 2 and record["failure"]["status"] == 400
    assert "bad file for <account> with <token>" in record["failure"]["message"]
    assert [item["outcome"] for item in record["requests"]] == ["done", "failed", "not sent"]
    assert_no_secret(lab, json.dumps(record), caplog.text)


@pytest.mark.parametrize("status, made", [(400, False), (500, "unknown")])
def test_a_refused_create_made_nothing_and_a_failed_one_may_have(lab, status, made):
    """A 4xx is Cloudflare refusing; after a 5xx the lab cannot tell, and says so."""
    import httpx
    record = _deploy_failing(lab, "POST", r".*/ai/finetunes", lambda request: httpx.Response(status, text="oops"))
    assert record["state"] == "failed" and record["created_on_account"] == made and record["failure"]["request"] == 1


def test_a_stopped_deploy_says_what_was_already_sent(lab):
    import httpx

    def stop_then_answer(request):
        deploys._LIVE[next(iter(deploys._LIVE))].stop.set()
        return httpx.Response(200, json={"result": {"id": "497f6eca-6276-4993-bfeb-53cbbbba6f08"}, "success": True})
    record = _deploy_failing(lab, "POST", r".*/ai/finetunes", stop_then_answer)
    assert record["state"] == "stopped" and record["failure"]["kind"] == "stopped"
    assert record["created_on_account"] is True
    assert [item["outcome"] for item in record["requests"]] == ["done", "not sent", "not sent"]


def test_a_deploy_cut_short_by_a_restart_is_shown_as_interrupted_with_the_name_to_delete(lab):
    made = planned(lab)
    record = dict(version=1, id="b" * 32, export_id=lab.export["id"], plan_sha256=made["sha256"], model_id=made["model_id"],
                  account_sha256=deploys.sha(ACCOUNT), finetune_name=made["finetune_name"], finetune_id_sha256=None,
                  finetune_id_last4=None, state="sending", created_at="2026-12-27T00:00:00+00:00", finished_at=None,
                  deleted_at=None, created_on_account=False, failure=None, total_bytes=made["total_bytes"], requests=[])
    deploys._write(lab.data_dir, record)
    shown = lab.client.get(f"/api/remote-run/deploys/{'b' * 32}").json()
    assert shown["state"] == "interrupted" and shown["delete_plan"]["finetune_name"] == made["finetune_name"]


# ------------------------------------------------------------------ delete, after a restart


def test_a_deploy_that_ends_while_its_record_is_being_read_is_not_shown_as_interrupted(monkeypatch):
    """The record is read, then the deploy saves its end and leaves the live list, then the list is looked at: the
    record read first says "sending" with nothing live. It is read again before it is called interrupted."""
    reads = iter([{"id": "d1", "state": "sending", "finetune_name": "n", "created_at": "t"},
                  {"id": "d1", "state": "deployed", "finetune_name": "n", "created_at": "t"}])
    monkeypatch.setattr(deploys, "_read", lambda folder, record_id: next(reads))
    shown = deploys._read_shown(None, "d1")
    assert shown["state"] == "deployed" and shown["live"] is False
    still = iter([{"id": "d1", "state": "sending", "finetune_name": "n", "created_at": "t"}] * 2)
    monkeypatch.setattr(deploys, "_read", lambda folder, record_id: next(still))
    assert deploys._read_shown(None, "d1")["state"] == "interrupted"


def test_a_deploy_read_just_after_its_first_save_is_live_not_interrupted(lab, monkeypatch):
    """The first save says "sending". A list read between that save and the job's start must find the job live, so
    the job is listed live before the record is first saved."""
    made = planned(lab)
    real, seen = deploys._write, []

    def write_then_read(data_dir, record):
        real(data_dir, record)
        if not seen:
            seen.append({row["id"]: (row["state"], row["live"]) for row in deploys.list_records(data_dir)}[record["id"]])
    monkeypatch.setattr(deploys, "_write", write_then_read)
    record = deploys.start_deploy(lab.data_dir, made["sha256"], TOKEN, lab.fake.transport(), export_id=lab.export["id"],
                                  wait=True)
    assert seen == [("sending", True)] and record["state"] == "deployed" and record["live"] is False


def test_a_deploy_whose_first_save_fails_is_not_left_live(lab, monkeypatch):
    made = planned(lab)

    def full(data_dir, record):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(deploys, "_write", full)
    with pytest.raises(OSError):
        deploys.start_deploy(lab.data_dir, made["sha256"], TOKEN, lab.fake.transport(), export_id=lab.export["id"], wait=True)
    assert deploys._LIVE == {} and not deploys.sending() and lab.fake.log() == []


def test_a_delete_pressed_as_a_deploy_ends_never_acts_on_the_record_read_before_the_end(lab, monkeypatch):
    """The record is read saying "sending" (no fine-tune id yet), then the deploy saves its end and leaves the live
    list. The delete must not go on with the record it read first: whether the deploy is live is looked at first."""
    _, record = deployed(lab)
    ended = deploys._raw_record(lab.data_dir, record["id"])
    sending = {**ended, "state": "sending", "finetune_id_sha256": None, "finetune_id_last4": None, "finished_at": None}
    deploys._write(lab.data_dir, sending)
    deploys._LIVE[record["id"]] = deploys.Job()
    real = deploys._raw_record

    def read_then_end(data_dir, record_id):
        found = real(data_dir, record_id)
        if deploys._LIVE.pop(record_id, None) is not None:  # the deploy ends just after this read
            deploys._write(data_dir, ended)
        return found
    monkeypatch.setattr(deploys, "_raw_record", read_then_end)
    before = len(lab.fake.log())
    try:
        reply = post(lab, f"/api/remote-run/deploys/{record['id']}/delete", {"account_id": ACCOUNT, "api_token": TOKEN})
    finally:
        deploys._LIVE.pop(record["id"], None)
    assert reply.status_code == 409 and reply.json()["error"]["code"] == "remote_run_deploy_busy", reply.text
    assert len(lab.fake.log()) == before


def test_delete_after_a_restart_finds_the_fine_tune_by_its_recorded_name(lab, tmp_path):
    _, record = deployed(lab)
    fake = lab.fake
    with running_lab(lab.data_dir) as again:
        again.app.state.remote_run_transport = fake.transport()
        before = len(fake.log())
        wrong = post(again, f"/api/remote-run/deploys/{record['id']}/delete", {"account_id": OTHER, "api_token": TOKEN})
        assert wrong.status_code == 409 and wrong.json()["error"]["code"] == "remote_run_account_mismatch"
        assert len(fake.log()) == before
        reply = post(again, f"/api/remote-run/deploys/{record['id']}/delete", {"account_id": ACCOUNT, "api_token": TOKEN})
        assert reply.status_code == 200, reply.text
        assert reply.json()["outcome"] == "deleted" and reply.json()["record"]["state"] == "deleted"
        assert [(item["method"], item["path"]) for item in fake.log()[before:]] == [
            ("GET", "/client/v4/accounts/<account>/ai/finetunes"),
            ("DELETE", "/client/v4/accounts/<account>/ai/finetunes/<finetune>")]
        assert fake.finetunes == {}
        assert_no_secret(again, reply.text)


def test_a_fine_tune_no_longer_listed_is_said_to_be_not_found_and_can_be_forgotten(lab):
    _, record = deployed(lab)
    lab.fake.finetunes.clear()
    reply = post(lab, f"/api/remote-run/deploys/{record['id']}/delete", {"account_id": ACCOUNT, "api_token": TOKEN})
    assert reply.json()["outcome"] == "not_found" and [item["method"] for item in lab.fake.log()[-1:]] == ["GET"]
    forgotten = post(lab, f"/api/remote-run/deploys/{record['id']}/forget", {})
    assert forgotten.json()["still_on_account"] is False
    assert lab.client.get("/api/remote-run/deploys").json()["deploys"] == []


def test_a_listed_fine_tune_whose_id_is_not_the_recorded_one_is_not_deleted(lab):
    _, record = deployed(lab)
    (id_, item), = lab.fake.finetunes.items()
    lab.fake.finetunes = {"11111111-2222-3333-4444-555555555555": item}
    reply = post(lab, f"/api/remote-run/deploys/{record['id']}/delete", {"account_id": ACCOUNT, "api_token": TOKEN})
    assert reply.status_code == 502 and reply.json()["error"]["code"] == "remote_run_finetune_mismatch"
    assert [entry["method"] for entry in lab.fake.log()].count("DELETE") == 0


# ------------------------------------------------------------------ compare


PROMPT = "[INST] My order arrived damaged. What do I do? [/INST]"


def test_run_here_uses_the_exported_files_on_the_tiny_model_and_sends_nothing(lab):
    reply = post(lab, "/api/remote-run/compare", {"export_id": lab.export["id"], "prompt": PROMPT, "side": "here"})
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert body["sent_anywhere"] is False and lab.fake.log() == []
    assert body["prompt_tokens"] == len(PROMPT.encode()) and len(body["runs"]) == 3
    assert body["adapter"] == dict(layers=2, width=64, value_outputs=32, scale=2.0, rank=8)
    assert all(run["reply_tokens"] == plan.MAX_TOKENS and run["first_token_milliseconds"] <= run["milliseconds"]
               for run in body["runs"])
    # Greedy, so the same reply every run on this machine; the text itself is not compared:
    # the stand-in's random weights give different numbers on another machine.
    assert len({run["text"] for run in body["runs"]}) == 1
    assert "not Mistral" in body["model"]
    # Since phase 4 Mistral's files can be on this machine, so the reason is what Run here does,
    # not what the disk holds (state review, 28 December 2026).
    assert "Run here does not load Mistral 7B, even when its files are downloaded" in body["model"]
    assert "not on this machine" not in body["model"]


def test_run_here_refuses_an_adapter_larger_than_the_tiny_model_for_what_it_does_not_load():
    import torch

    from modellab.errors import LabError
    from modellab.remote_run import run_here
    # A real Mistral adapter's first layer: 4,096 wide, 1,024 value outputs.
    with pytest.raises(LabError) as refused:
        run_here._sizes({0: {("q_proj", "A"): torch.zeros(8, 4096), ("v_proj", "B"): torch.zeros(1024, 8)}})
    assert "Run here does not load Mistral 7B" in refused.value.message
    assert "not on this machine" not in refused.value.message


def test_the_adapter_changes_what_the_tiny_model_says(lab):
    from modellab.remote_run import run_here as here
    _, config, layers = here._adapter(lab.data_dir, lab.export["id"])
    import torch
    plain = here.Tiny(64, 32, 2, torch.Generator().manual_seed(0))
    adapted = here.Tiny(64, 32, 2, torch.Generator().manual_seed(0))
    adapted.apply(layers, config["lora_alpha"] / config["r"])
    ids = list(PROMPT.encode())
    assert not torch.equal(plain.logits(ids), adapted.logits(ids))


def test_run_here_takes_no_token(lab):
    reply = post(lab, "/api/remote-run/compare", {"export_id": lab.export["id"], "prompt": PROMPT, "side": "here",
                                                  "api_token": TOKEN})
    assert reply.status_code == 422 and TOKEN not in reply.text


def test_run_on_workers_ai_sends_the_same_prompt_three_times_as_planned(lab, caplog):
    caplog.set_level(logging.DEBUG)
    _, record = deployed(lab)
    before = len(lab.fake.log())
    shown = post(lab, "/api/remote-run/compare/plan", {"deploy_id": record["id"], "prompt": PROMPT}).json()
    assert len(lab.fake.log()) == before
    reply = post(lab, "/api/remote-run/compare", {"export_id": lab.export["id"], "prompt": PROMPT, "side": "there",
                                                  "deploy_id": record["id"], "account_id": ACCOUNT, "api_token": TOKEN})
    assert reply.status_code == 200, reply.text
    body = reply.json()
    sent = lab.fake.log()[before:]
    assert [(item["method"], item["bytes"]) for item in sent] == [("POST", shown["requests"][0]["body"]["bytes"])] * 3
    assert all(run["text"] == fake_cloudflare.REPLY and run["usage"]["completion_tokens"] > 0 for run in body["runs"])
    assert body["plan"]["prompt_sha256"] == shown["prompt_sha256"]
    assert_no_secret(lab, reply.text, caplog.text)


def test_run_on_workers_ai_with_another_account_is_refused_before_anything_is_sent(lab):
    _, record = deployed(lab)
    before = len(lab.fake.log())
    reply = post(lab, "/api/remote-run/compare", {"export_id": lab.export["id"], "prompt": PROMPT, "side": "there",
                                                  "deploy_id": record["id"], "account_id": OTHER, "api_token": TOKEN})
    assert reply.status_code == 409 and len(lab.fake.log()) == before


# ------------------------------------------------------------------ what is local


def test_the_get_routes_never_reach_the_client(lab, monkeypatch):
    _, record = deployed(lab)

    def forbidden(*args, **kwargs):
        raise AssertionError("a GET route made a client")
    monkeypatch.setattr(cloudflare, "Action", forbidden)
    monkeypatch.setattr(cloudflare, "real_transport", forbidden)
    for path in ("/api/remote-run/adapters", "/api/remote-run/exports", f"/api/remote-run/exports/{lab.export['id']}",
                 "/api/remote-run/deploys", f"/api/remote-run/deploys/{record['id']}", "/api/remote-run/evidence"):
        assert lab.client.get(path).status_code == 200, path


def test_without_a_stand_in_a_sending_route_makes_a_real_transport_and_only_inside_its_press(lab, no_connections):
    lab.app.state.remote_run_transport = None
    made = planned(lab)
    # The guard turns the real transport's first request into a failure, so nothing leaves.
    # The route builds the transport itself, inside `connecting_allowed()`.
    reply = post(lab, f"/api/remote-run/exports/{lab.export['id']}/deploy", {"plan_sha256": made["sha256"], "api_token": TOKEN})
    assert reply.status_code == 200
    for _ in range(200):
        record = lab.client.get(f"/api/remote-run/deploys/{reply.json()['id']}").json()
        if not record["live"]:
            break
    assert record["state"] == "failed" and record["failure"]["kind"] == "lab_error"
    assert no_connections == [f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/finetunes"]
    no_connections.clear()


def test_the_evidence_route_says_no_run_is_recorded_and_shows_the_test_adapter_s_plan(lab):
    body = lab.client.get("/api/remote-run/evidence").json()
    assert body["recorded"] is None and body["recorded_why"].startswith("No recorded run yet.")
    # Deploy is on this screen now, so it is not "a later part"; the account is the learner's own
    # (state review, 28 December 2026).
    assert "When this part was written no real deploy to Cloudflare had been made" in body["recorded_why"]
    assert "a Cloudflare account of your own" in body["recorded_why"]
    assert "later part" not in body["recorded_why"] and "owner" not in body["recorded_why"]
    assert body["example"]["label"] == "Example plan from the lab's test adapter, not a real model"
    assert body["example"]["plan"]["account"] == "<account>"
    # The screen's fixture is of a lab without the stand-in; this lab has it (tested on its own).
    assert body["stand_in"] is True
    assert json.loads((FIXTURES / "evidence.json").read_text(encoding="utf-8")) == {**body, "stand_in": False}


def test_the_stand_in_s_log_is_served_only_in_the_browser_tests_lab(lab):
    assert lab.client.get("/api/remote-run/fake-cloudflare").status_code == 404


def test_the_stand_in_is_refused_outside_the_browser_tests_own_data_folder(tmp_path, monkeypatch):
    env = {fake_cloudflare.FLAG: "1"}
    with pytest.raises(RuntimeError, match="not the end-to-end tests' disposable one"):
        fake_cloudflare.fake_mode(tmp_path, env)
    assert fake_cloudflare.fake_mode(tmp_path, {}) is False
    import tempfile
    folder = Path(tempfile.mkdtemp(prefix="modellab-e2e-"))
    try:
        stat = os.lstat(folder)
        real = os.path.realpath(folder)
        good = {**env, "MODELLAB_E2E_DATA": real, "MODELLAB_E2E_DATA_IDENTITY": f"{stat.st_dev}:{stat.st_ino}"}
        assert fake_cloudflare.fake_mode(folder, good) is True
        with pytest.raises(RuntimeError):
            fake_cloudflare.fake_mode(folder, {**good, "MODELLAB_E2E_DATA_IDENTITY": "1:2"})
        with pytest.raises(RuntimeError):
            fake_cloudflare.fake_mode(folder, {**good, fake_cloudflare.FLAG: "yes"})
    finally:
        folder.rmdir()


def test_the_web_fixtures_of_a_plan_and_a_deploy_are_what_the_routes_return(lab):
    """The screen's tests draw these; the plan is the test adapter's, whose files are the same on every machine."""
    files = fixture.files(rules.load())
    report = {**lab.export, "id": "c" * 32}
    expected = plan.deploy(report, files, rules.load(), ACCOUNT)
    assert json.loads((FIXTURES / "deploy-plan.json").read_text(encoding="utf-8")) == expected


# ------------------------------------------------------------------ review, 27 December 2026


def _headers_planned(made: dict, request: dict, token: str) -> list[tuple[str, str]]:
    """Every header the plan says a request carries, with the token and the boundary filled in."""
    found = []
    for header in request["headers"]:
        value = header["value"]
        if header["name"] == "Authorization":
            value = f"Bearer {token}"
        elif "boundary=" in value:
            value = "multipart/form-data; boundary=" + plan.multipart(request["body"]["file"]["name"], b"")[0].split("=", 1)[1]
        found.append((header["name"].lower(), value))
    for header in made["client_headers"]:
        value = str(request["body"]["bytes"]) if header["name"] == "Content-Length" else header["value"]
        if header["name"] == "Content-Length" and request["body"]["kind"] == "none":
            continue
        found.append((header["name"].lower(), value))
    return sorted(found)


def test_a_deploy_sends_no_header_the_plan_does_not_show(lab):
    """The client library's own headers (its name and version as User-Agent, compression,
    keep-alive) were sent without being in the plan; now every header sent is listed."""
    made = planned(lab)
    deploys.start_deploy(lab.data_dir, made["sha256"], TOKEN, lab.fake.transport(), export_id=lab.export["id"], wait=True)
    sent = lab.fake.log(headers=True)
    assert len(sent) == 3
    for request, received in zip(made["requests"], sent):
        expected = _headers_planned(made, request, TOKEN)
        if request["body"]["kind"] == "multipart":
            # The boundary is made from the file's SHA-256, which the test fills in from the plan's own value.
            boundary = f"modellab-{request['body']['file']['sha256'][:32]}"
            expected = sorted((name, f"multipart/form-data; boundary={boundary}" if name == "content-type" else value)
                              for name, value in expected)
        assert sorted(received["headers"]) == expected, request["n"]
    assert all(dict(item["headers"])["user-agent"] == "modellab" for item in sent)
    assert all(dict(item["headers"])["accept-encoding"] == "identity" for item in sent)


def test_the_record_says_a_fine_tune_may_exist_while_the_create_is_in_flight(lab):
    """A lab killed after request 1 left but before its reply was recorded must not say
    nothing was created: the record on disk says "unknown" from just before it is sent."""
    import httpx
    seen = []

    def look_at_the_record(request):
        (stored,) = list((lab.data_dir / "remote-run" / "deploys").glob("*.json"))
        seen.append(json.loads(stored.read_text())["created_on_account"])
        return httpx.Response(200, json={"result": {"id": "497f6eca-6276-4993-bfeb-53cbbbba6f08"}, "success": True})
    record = _deploy_failing(lab, "POST", r".*/ai/finetunes", look_at_the_record)
    assert seen == ["unknown"] and record["created_on_account"] is True


@pytest.mark.parametrize("status, made", [(401, False), (403, False), (404, False)])
def test_a_create_refused_with_4xx_still_says_nothing_was_made(lab, status, made):
    import httpx
    record = _deploy_failing(lab, "POST", r".*/ai/finetunes", lambda request: httpx.Response(status, json={"success": False}))
    assert record["created_on_account"] is made


def _timeout(request):
    import httpx
    raise httpx.ReadTimeout("timed out", request=request)


@pytest.mark.parametrize("reply", [
    lambda request: __import__("httpx").Response(401, json={"success": False, "errors": [{"message": f"bad token {TOKEN} {ACCOUNT}"}]}),
    lambda request: __import__("httpx").Response(403, json={"errors": [f"no access for {ACCOUNT} with {TOKEN}"]}),
    lambda request: __import__("httpx").Response(500, text=f"<html>{TOKEN} {ACCOUNT}</html>"),
    lambda request: __import__("httpx").Response(200, content=b"{\"result\": {\"id\": " + TOKEN.encode()),
    _timeout,
], ids=["401", "403", "500", "malformed", "timeout"])
def test_no_failure_of_a_deploy_puts_the_token_or_the_account_id_anywhere(lab, caplog, reply):
    caplog.set_level(logging.DEBUG)
    record = _deploy_failing(lab, "POST", r".*/ai/finetunes", reply)
    assert record["state"] == "failed"
    listed = lab.client.get("/api/remote-run/deploys").text
    assert_no_secret(lab, json.dumps(record), listed, caplog.text, repr(record))


def test_the_lab_says_when_a_stand_in_answers_for_cloudflare(lab):
    """A lab whose requests go to the stand-in must never look like one that deployed for real."""
    assert lab.client.get("/api/remote-run/deploys").json()["stand_in"] is True
    assert lab.client.get("/api/remote-run/evidence").json()["stand_in"] is True
    made = planned(lab)
    reply = post(lab, f"/api/remote-run/exports/{lab.export['id']}/deploy", {"plan_sha256": made["sha256"], "api_token": TOKEN})
    for _ in range(200):
        record = lab.client.get(f"/api/remote-run/deploys/{reply.json()['id']}").json()
        if not record["live"]:
            break
    assert record["stand_in"] is True
    (stored,) = list((lab.data_dir / "remote-run" / "deploys").glob("*.json"))
    assert json.loads(stored.read_text())["stand_in"] is True
    lab.app.state.remote_run_transport = None
    assert lab.client.get("/api/remote-run/deploys").json()["stand_in"] is False


@pytest.mark.parametrize("path, body", [
    ("/api/remote-run/exports/{export}/deploy", {"plan_sha256": "0" * 64, "api_token": TOKEN}),
    ("/api/remote-run/deploys/" + "b" * 32 + "/delete", {"account_id": ACCOUNT, "api_token": TOKEN}),
    ("/api/remote-run/compare", {"export_id": "{export}", "prompt": "x", "side": "there", "deploy_id": "b" * 32,
                                 "account_id": ACCOUNT, "api_token": TOKEN}),
])
def test_the_routes_that_send_need_the_lab_s_own_page(lab, path, body):
    """As every other route that connects out: a request without the lab page's header is refused."""
    path = path.replace("{export}", lab.export["id"])
    body = {key: value.replace("{export}", lab.export["id"]) if isinstance(value, str) else value for key, value in body.items()}
    reply = lab.client.post(path, json=body, headers=ORIGIN)
    assert reply.status_code == 403 and reply.json()["error"]["code"] == "page_request_required"
    assert lab.fake.log() == []
