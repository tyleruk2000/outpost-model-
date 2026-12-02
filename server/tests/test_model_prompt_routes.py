"""Exact authored saves through the production prompt routes, mounted in a test app."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from shutil import copytree
from threading import Event

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from modellab.errors import LabError, install_error_handler
from modellab.inspect import checkpoint, model_prompt_forward
from modellab.inspect.model_prompt_host import PromptWork
from modellab.inspect.model_prompt_routes import router
from modellab.inspect.model_prompt_types import MAX_ARCHIVE_BYTES, MAX_REQUEST_BYTES
from modellab.training.runs import RunStore
from test_model_prompt_forward import native_file, oracle, pin, saved_runs  # noqa: F401

OBSERVE = "/api/model-prompt/observe"
GENERATE = "/api/model-prompt/generate"


def app_for(folder):
    app = FastAPI()
    app.state.data_dir = folder
    app.state.prompt_work = PromptWork(folder)
    install_error_handler(app)
    app.include_router(router)
    return app


def body_for(folder, run, **changes):
    return {
        "primary": pin(folder, run, 0), "comparison": pin(folder, run, 2),
        "input": {"kind": "text", "text": "ab cab"}, "position": 2,
        "view": {"kind": "prediction"}, **changes,
    }


def assert_error(result, code, status, *forbidden):
    assert result.status_code == status, result.text
    assert result.headers["cache-control"] == "no-store"
    payload = result.json()
    assert set(payload) == {"error"}, payload
    assert payload["error"]["code"] == code
    assert all(value not in result.text for value in forbidden)


def test_real_exact_pair_response_and_explicit_generation(saved_runs):
    folder, run, *_ = saved_runs
    with TestClient(app_for(folder)) as client:
        body = body_for(folder, run)
        response = client.post(OBSERVE, json=body)
        assert response.status_code == 200, response.text
        assert response.headers["cache-control"] == "no-store"
        value = response.json()
        ids = value["input"]["ids"]
        for arm, name, step in (("primary", "primary", 0), ("comparison", "comparison", 2)):
            evidence = value[arm]
            assert evidence["source"]["step"] == step
            assert evidence["source"]["revision"] == body[name]["expected_revision"]
            native = oracle(folder, run, step, ids, 2)
            assert evidence["evidence"]["logits"] == native["logits"].tolist()
            assert evidence["evidence"]["probabilities"] == native["probs"].tolist()
        assert value["comparison"]["source"]["format"] == "snapshot"
        assert "steps" not in value

        generated = client.post(GENERATE, json={
            "primary": body["primary"], "input": {"kind": "ids", "ids": ids,
                "tokeniser_sha256": value["primary"]["source"]["tokeniser"]["sha256"]},
            "settings": {"mode": "greedy", "steps": 1},
        })
        assert generated.status_code == 200, generated.text
        assert generated.headers["cache-control"] == "no-store"
        chosen, = generated.json()["steps"]
        assert chosen["ids"] == ids
        native = oracle(folder, run, 0, ids, len(ids) - 1)
        assert chosen["token"]["id"] == int(native["logits"].argmax())


def test_missing_private_consent_or_missing_b_refuse_before_payload(saved_runs, tmp_path, monkeypatch):
    root, run, *_ = saved_runs
    folder = tmp_path / "authored-prompt"
    copytree(root, folder)
    body = body_for(folder, run)

    def forbidden(*args, **kwargs):
        pytest.fail("read a checkpoint payload before checking both selected sources")

    monkeypatch.setattr(checkpoint, "_bytes", forbidden)
    with TestClient(app_for(folder)) as client:
        denied = {**body, "comparison": {**body["comparison"], "confirm_private": False}}
        assert_error(client.post(OBSERVE, json=denied), "private_training_data", 403)
        native_file(folder, run, 2).unlink()
        assert_error(client.post(OBSERVE, json=body), "checkpoint_changed", 409)


def test_all_archive_sizes_checked_before_first_payload(saved_runs, tmp_path, monkeypatch):
    root, run, *_ = saved_runs
    folder = tmp_path / "oversized-prompt"
    copytree(root, folder)
    body = body_for(folder, run)
    with native_file(folder, run, 2).open("r+b") as out:
        out.truncate(MAX_ARCHIVE_BYTES + 1)

    def forbidden(*args, **kwargs):
        pytest.fail("read one arm before checking the other arm's file size")

    monkeypatch.setattr(checkpoint, "_bytes", forbidden)
    with TestClient(app_for(folder)) as client:
        assert_error(client.post(OBSERVE, json=body), "checkpoint_revision_unavailable", 413)


def test_generation_distinguishes_oversized_saved_source_from_output_budget(saved_runs, tmp_path, monkeypatch):
    from modellab.inspect import model_prompt_generation

    root, run, *_ = saved_runs
    folder = tmp_path / "oversized-generation-source"
    copytree(root, folder)
    body = body_for(folder, run, comparison=None)
    with TestClient(app_for(folder)) as client:
        observed = client.post(OBSERVE, json=body)
        assert observed.status_code == 200, observed.text
        evidence = observed.json()
        generation = {
            "primary": body["primary"],
            "input": {"kind": "ids", "ids": evidence["input"]["ids"],
                      "tokeniser_sha256": evidence["primary"]["source"]["tokeniser"]["sha256"]},
            "settings": {"mode": "greedy", "steps": 1},
        }
        assert client.post(GENERATE, json=generation).status_code == 200
        with monkeypatch.context() as patch:
            patch.setattr(model_prompt_generation, "MAX_GENERATION_BYTES", 32)
            assert_error(client.post(GENERATE, json=generation), "prompt_budget", 413)

        source = native_file(folder, run, 0)
        replacement = source.with_suffix(".new")
        with replacement.open("wb") as out:
            out.truncate(MAX_ARCHIVE_BYTES + 1)
        replacement.replace(source)

        def forbidden(*args, **kwargs):
            pytest.fail("read a payload before checking the saved archive's size")

        monkeypatch.setattr(checkpoint, "_bytes", forbidden)
        assert_error(client.post(GENERATE, json=generation), "checkpoint_revision_unavailable", 413)


@pytest.mark.parametrize(("edit", "code"), [("file", "checkpoint_changed"), ("metadata", "run_unreadable")])
def test_pair_claim_rechecks_after_json_assembly(saved_runs, tmp_path, monkeypatch, edit, code):
    root, run, *_ = saved_runs
    folder = tmp_path / "changed-prompt"
    copytree(root, folder)
    body = body_for(folder, run)
    entered, release = Event(), Event()
    encode = model_prompt_forward._encode

    def hold(result, limit, label):
        encoded = encode(result, limit, label)
        entered.set()
        assert release.wait(5)
        return encoded

    monkeypatch.setattr(model_prompt_forward, "_encode", hold)
    with TestClient(app_for(folder)) as client, ThreadPoolExecutor(1) as pool:
        pending = pool.submit(client.post, OBSERVE, json=body)
        try:
            assert entered.wait(5)
            assert_error(client.post(OBSERVE, json=body), "model_state_busy", 409)
            if edit == "file":
                original = native_file(folder, run, 2)
                replacement = original.with_suffix(".new")
                replacement.write_bytes(original.read_bytes())
                replacement.replace(original)
            else:
                (RunStore(folder).root / run / "config.json").write_text("{", encoding="utf-8")
        finally:
            release.set()
        assert_error(pending.result(5), code, 409, str(folder), "Delete", "probabilities")


def test_consent_is_reauthorised_after_encoding(saved_runs, tmp_path, monkeypatch):
    root, _, run, _ = saved_runs  # This authored run is public when the read starts.
    folder = tmp_path / "changed-privacy"
    copytree(root, folder)
    body = body_for(folder, run)
    body["primary"]["confirm_private"] = False
    body["comparison"]["confirm_private"] = False
    encode = model_prompt_forward._encode
    config_path = RunStore(folder).root / run / "config.json"

    def changed(*args):
        result = encode(*args)
        config = json.loads(config_path.read_bytes())
        config["config"]["trained_on"]["dataset_private"] = True
        config_path.write_text(json.dumps(config), encoding="utf-8")
        return result

    monkeypatch.setattr(model_prompt_forward, "_encode", changed)
    with TestClient(app_for(folder)) as client:
        assert_error(client.post(OBSERVE, json=body), "private_training_data", 403, "probabilities")


def test_deadline_after_encoding_releases_the_slot_without_values(saved_runs, monkeypatch):
    from modellab.inspect import model_prompt_provider

    folder, run, *_ = saved_runs
    body = body_for(folder, run)
    epoch = [10.0]
    monkeypatch.setattr(model_prompt_provider, "monotonic", lambda: epoch[0])
    encode = model_prompt_forward._encode

    def elapsed(*args):
        result = encode(*args)
        epoch[0] += model_prompt_provider.DEADLINE_SECONDS
        return result

    with TestClient(app_for(folder)) as client:
        with monkeypatch.context() as applied:
            applied.setattr(model_prompt_forward, "_encode", elapsed)
            assert_error(client.post(OBSERVE, json=body), "prompt_timeout", 503, "probabilities")
        assert client.post(OBSERVE, json=body).status_code == 200


def test_response_budget_and_validation_errors_are_private_and_uncacheable(saved_runs, monkeypatch):
    folder, run, *_ = saved_runs
    body = body_for(folder, run)
    with TestClient(app_for(folder)) as client:
        for invalid in (
            {**body, "input": {"kind": "text", "text": "do not echo this private string", "weird": "extra"}},
            {**body, "input": {"kind": "ids", "ids": [True], "tokeniser_sha256": "f" * 64}},
            {**body, "primary": {key: val for key, val in body["primary"].items() if key != "confirm_private"}},
        ):
            assert_error(client.post(OBSERVE, json=invalid), "invalid_request", 422, "do not echo this private string")
        monkeypatch.setattr(model_prompt_forward, "MAX_OBSERVATION_BYTES", 32)
        assert_error(client.post(OBSERVE, json=body), "prompt_budget", 413, "probabilities")
        monkeypatch.undo()

        def unexpected(*args, **kwargs):
            raise RuntimeError(f"Private host details {folder}")

        monkeypatch.setattr(model_prompt_forward, "_encode", unexpected)
        assert_error(client.post(OBSERVE, json=body), "prompt_failed", 503, str(folder), "Private host details")


def call_scope(path):
    return {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(),
        "query_string": b"", "root_path": "", "headers": [(b"content-type", b"application/json")],
        "server": ("testserver", 80), "client": ("testclient", 1),
    }


def test_stream_limit_precedes_json_parse_and_reader_admission(saved_runs, monkeypatch):
    folder, *_ = saved_runs
    app = app_for(folder)

    def forbidden(*args, **kwargs):
        pytest.fail("entered exact reader admission for an oversized request")

    monkeypatch.setattr(checkpoint, "admission", forbidden)
    messages = iter((
        {"type": "http.request", "body": b"x" * MAX_REQUEST_BYTES, "more_body": True},
        {"type": "http.request", "body": b"y", "more_body": True},
    ))
    received, sent = [], []

    async def receive():
        message = next(messages)
        received.append(len(message["body"]))
        return message

    async def send(event):
        sent.append(event)

    asyncio.run(app(call_scope(OBSERVE), receive, send))
    assert received == [MAX_REQUEST_BYTES, 1]
    assert sent[0]["status"] == 413 and (b"cache-control", b"no-store") in sent[0]["headers"]
    assert json.loads(sent[1]["body"])["error"]["code"] == "prompt_request_too_large"


def test_disconnect_during_real_encoding_withholds_result_and_preserves_lease(saved_runs, monkeypatch):
    folder, run, *_ = saved_runs
    raw = json.dumps(body_for(folder, run)).encode()
    app = app_for(folder)
    entered, release = Event(), Event()
    encode = model_prompt_forward._encode

    def hold(*args):
        encoded = encode(*args)
        entered.set()
        assert release.wait(5)
        return encoded

    monkeypatch.setattr(model_prompt_forward, "_encode", hold)

    async def verify():
        incoming = asyncio.Queue()
        disconnected = asyncio.Event()
        sent = []
        await incoming.put({"type": "http.request", "body": raw, "more_body": False})

        async def receive():
            message = await incoming.get()
            if message["type"] == "http.disconnect":
                disconnected.set()
            return message

        async def send(event):
            sent.append(event)

        pending = asyncio.create_task(app(call_scope(OBSERVE), receive, send))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            await incoming.put({"type": "http.disconnect"})
            await asyncio.wait_for(disconnected.wait(), 5)
            assert app.state.prompt_work.occupied
            with pytest.raises(LabError) as busy:
                with checkpoint.admission():
                    pytest.fail("released a cancelled read before the worker settled")
            assert busy.value.code == "model_state_busy"
        finally:
            release.set()
        await asyncio.wait_for(pending, 5)
        assert sent[0]["status"] == 409
        assert (b"cache-control", b"no-store") in sent[0]["headers"]
        assert json.loads(sent[1]["body"])["error"]["code"] == "prompt_cancelled"
        assert not app.state.prompt_work.occupied
        with checkpoint.admission():
            pass

    asyncio.run(verify())


def test_real_reset_gate_refuses_while_prompt_assembly_is_in_flight(saved_runs, tmp_path, monkeypatch):
    from conftest import running_lab
    from test_reset_data import preview, reset

    root, run, *_ = saved_runs
    folder = tmp_path / "held-prompt"
    copytree(root, folder)
    body = body_for(folder, run)
    entered, release = Event(), Event()
    encode = model_prompt_forward._encode

    def hold(*args):
        raw = encode(*args)
        entered.set()
        assert release.wait(5)
        return raw

    monkeypatch.setattr(model_prompt_forward, "_encode", hold)
    with running_lab(folder) as lab, ThreadPoolExecutor(1) as pool:
        plan = preview(lab)
        pending = pool.submit(lab.client.post, OBSERVE, json=body)
        try:
            assert entered.wait(5), pending.result().text if pending.done() else "Prompt assembly did not start"
            assert lab.app.state.prompt_work.occupied
            held = reset(lab, plan)
            assert held.status_code == 409 and held.json()["error"]["code"] == "reset_busy"
            assert native_file(folder, run, 0).is_file()
        finally:
            release.set()
        assert pending.result(5).status_code == 200
        assert not lab.app.state.prompt_work.occupied


def test_reauthorises_prepared_source_before_decoding(saved_runs, tmp_path, monkeypatch):
    root, _, run, _ = saved_runs
    folder = tmp_path / "prepare-privacy"
    copytree(root, folder)
    body = body_for(folder, run, comparison=None)
    body["primary"]["confirm_private"] = False
    prepare = model_prompt_forward.PromptCalculation.prepare
    config_path = RunStore(folder).root / run / "config.json"
    decoded = []

    def revoke(calculation, *args):
        plan = prepare(calculation, *args)
        config = json.loads(config_path.read_bytes())
        config["config"]["trained_on"]["dataset_private"] = True
        config_path.write_text(json.dumps(config), encoding="utf-8")
        return plan

    def watch_decode(*args, **kwargs):
        decoded.append(True)
        return decode(*args, **kwargs)

    decode = checkpoint._checked_cpu_weights
    monkeypatch.setattr(model_prompt_forward.PromptCalculation, "prepare", revoke)
    monkeypatch.setattr(checkpoint, "_checked_cpu_weights", watch_decode)
    with TestClient(app_for(folder)) as client:
        assert_error(client.post(OBSERVE, json=body), "private_training_data", 403)
    assert decoded == []


@pytest.mark.parametrize(("action", "code", "status"), [
    ("disconnect", "prompt_cancelled", 409), ("timeout", "prompt_timeout", 503),
])
def test_queued_http_request_releases_unused_lease_before_dispatch(saved_runs, monkeypatch, action, code, status):
    from modellab.inspect import model_prompt_provider, model_prompt_routes

    folder, run, *_ = saved_runs
    body = json.dumps(body_for(folder, run)).encode()
    app = app_for(folder)
    observe = model_prompt_provider.run_prompt_observation
    dispatch = model_prompt_provider.run_in_threadpool

    async def verify():
        pending_dispatch = asyncio.Event()
        permitted_dispatch = asyncio.Event()
        incoming = asyncio.Queue()
        outputs = []
        decoded = []
        decode = checkpoint._checked_cpu_weights

        def watch_decode(*args, **kwargs):
            decoded.append(True)
            return decode(*args, **kwargs)

        async def delayed_dispatch(*args):
            pending_dispatch.set()
            await permitted_dispatch.wait()
            return await dispatch(*args)

        async def limited(*args):
            return await observe(*args, timeout=0.1 if action == "timeout" else 15)

        async def send(event):
            outputs.append(event)

        monkeypatch.setattr(checkpoint, "_checked_cpu_weights", watch_decode)
        monkeypatch.setattr(model_prompt_provider, "run_in_threadpool", delayed_dispatch)
        monkeypatch.setattr(model_prompt_routes, "run_prompt_observation", limited)
        await incoming.put({"type": "http.request", "body": body, "more_body": False})
        post = asyncio.create_task(app(call_scope(OBSERVE), incoming.get, send))
        try:
            await asyncio.wait_for(pending_dispatch.wait(), timeout=2)
            assert app.state.prompt_work.occupied
            if action == "disconnect":
                await incoming.put({"type": "http.disconnect"})
            await asyncio.wait_for(asyncio.shield(post), timeout=1)
            assert not app.state.prompt_work.occupied and decoded == []
            assert outputs[0]["status"] == status
            assert json.loads(outputs[1]["body"])["error"]["code"] == code
            with checkpoint.admission():
                pass
        finally:
            permitted_dispatch.set()
            if not post.done():
                post.cancel()
                await asyncio.gather(post, return_exceptions=True)

    asyncio.run(verify())


def test_operation_route_binds_occurrence_arms_and_exact_vocabulary_before_forward(saved_runs, monkeypatch):
    folder, run, *_ = saved_runs
    native = model_prompt_forward.GPT.forward
    calls = []

    def tracked(model, *args, **kwargs):
        calls.append(model.training)
        return native(model, *args, **kwargs)

    monkeypatch.setattr(model_prompt_forward.GPT, "forward", tracked)
    with TestClient(app_for(folder)) as client:
        body = body_for(folder, run, view={"kind": "operation", "operation": "vocabulary_logit", "coordinate": 3})
        body["primary"]["confirm_private"] = False
        denied = client.post(OBSERVE, json=body)
        assert_error(denied, "private_training_data", 403)
        assert calls == []
        body["primary"]["confirm_private"] = True
        bad = {**body, "input": {"kind": "ids", "ids": [3, 3, 1], "tokeniser_sha256": "f" * 64}}
        assert_error(client.post(OBSERVE, json=bad), "prompt_tokeniser_mismatch", 409)
        assert calls == []
        response = client.post(OBSERVE, json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        assert calls == [False, False]
        assert result["input"]["position"] == 2
        assert [result[arm]["source"]["revision"] for arm in ("primary", "comparison")] == [
            body[arm]["expected_revision"] for arm in ("primary", "comparison")
        ]
        for arm, step in (("primary", 0), ("comparison", 2)):
            expected = oracle(folder, run, step, result["input"]["ids"], 2)
            evidence = result[arm]["evidence"]
            assert evidence["observed"] == expected["logits"][3].item()
            assert evidence["facts"]["probability"] == expected["probs"][3].item()
