"""Exercise the real pdb worker with authored code and disposable storage."""

import json
import os
import uuid

import pytest
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "runtime/coding-laboratory"
EXAMPLE = ROOT / "examples/coding-laboratory/tiny_model.py"


def test_edit_break_step_and_inspect_tensor(tmp_path):
    source = EXAMPLE.read_text().replace("rate = 0.2", "rate = 0.0")
    line = next(i for i, text in enumerate(source.splitlines(), 1) if text.startswith("after ="))
    commands = [
        {"source": source, "breakpoints": [line], "debug": True},
        {"action": "continue"}, {"action": "next"}, {"action": "continue"},
    ]
    result = subprocess.run(
        [sys.executable, "-I", "-u", str(RUNTIME / "worker.py")],
        cwd=tmp_path, input="".join(json.dumps(c) + "\n" for c in commands),
        text=True, capture_output=True, timeout=40, check=True,
    )
    events = [json.loads(row) for row in result.stdout.splitlines()]
    pauses = [event for event in events if event["kind"] == "paused"]
    assert [pause["line"] for pause in pauses][1:3] == [line, line + 1]
    assert pauses[1]["locals"]["gradient"]["shape"] == [4, 4]
    assert pauses[2]["locals"]["before"]["values"] == pauses[2]["locals"]["after"]["values"]
    assert events[-1]["kind"] == "finished"
    assert any("next character" in event.get("text", "") for event in events)


def test_helper_guards_before_process_launch(tmp_path):
    from fastapi.testclient import TestClient
    from modellab.coding_laboratory.helper import application
    from modellab.coding_laboratory.session import container_arguments

    origin = "http://127.0.0.1:12345"
    with TestClient(application(12345, "secret", tmp_path), base_url=origin) as client:
        for headers in ({}, {"Origin": origin}, {"Origin": "https://other.invalid",
                "Authorization": "Bearer secret"}, {"Origin": origin, "Authorization": "Bearer secret",
                "Host": "other.invalid"}):
            assert client.post("/control/run", headers=headers, json={}).status_code == 403
        headers = {"Origin": origin, "Authorization": "Bearer secret"}
        assert client.post("/control/run", headers=headers, json={"source": "x" * 40000}).status_code == 422
        assert client.post("/control/continue", headers=headers, json={"session": str(uuid.uuid4())}).status_code == 409
        assert client.get("/control/run").status_code == 405
        assert client.get("/assets/../secret.txt").status_code == 404
    args = container_arguments("modellab-coding-test")
    for flag in ("--pull=never", "--network=none", "--read-only", "--cap-drop=ALL",
                 "--security-opt=no-new-privileges", "--memory=1g", "--pids-limit=64"):
        assert flag in args
    assert not {"--volume", "-v", "--mount", "--privileged"} & set(args)


@pytest.mark.skipif(os.getenv("MODELLAB_TEST_CODING_CONTAINER") != "1",
                    reason="Explicitly enable after preparing the isolated Docker image.")
def test_real_container_edited_model_and_cleanup(tmp_path):
    from fastapi.testclient import TestClient
    from modellab.coding_laboratory.helper import application

    source = EXAMPLE.read_text()
    origin = "http://127.0.0.1:12345"
    headers = {"Origin": origin, "Authorization": "Bearer fixture"}
    with TestClient(application(12345, "fixture", tmp_path), base_url=origin) as client:
        for rate in ("0.2", "0.0"):
            session = {"session": str(uuid.uuid4())}
            line = next(i for i, row in enumerate(source.splitlines(), 1) if row.startswith("change ="))

            def send(action, **fields):
                response = client.post("/control/" + action, headers=headers, json={**session, **fields})
                assert response.status_code == 200, response.text
                return response.json()

            first = send("run", source=source.replace("rate = 0.2", "rate = " + rate),
                         debug=True, breakpoints=[line])
            assert first["event"]["kind"] == "paused"
            paused = send("continue")["event"]
            assert paused["line"] == line
            assert paused["locals"]["gradient"]["shape"] == [4, 4]
            stepped = send("next")["event"]
            assert stepped["line"] == line + 1
            changed = stepped["locals"]["change"]["values"]
            assert any(changed) == (rate != "0.0")
            finished = send("continue")
            assert finished["event"]["kind"] == "finished"
            assert "Most likely next character:" in finished["console"]
        session = {"session": str(uuid.uuid4())}
        assert send("run", source=source, debug=True, breakpoints=[])["event"]["kind"] == "paused"
        assert send("stop")["event"]["kind"] == "stopped"


def test_run_steps_into_learner_function_and_stops_on_syntax_error(tmp_path):
    source = "def add(value):\n    result = value + 2\n    return result\nanswer = add(3)\n"
    commands = [{"source": source, "debug": True, "breakpoints": [4]},
                {"action": "continue"}, {"action": "step"}, {"action": "next"}, {"action": "continue"}]

    def events(messages):
        process = subprocess.run(
            [sys.executable, "-I", "-u", str(RUNTIME / "worker.py")],
            cwd=tmp_path, input="".join(json.dumps(row) + "\n" for row in messages),
            text=True, capture_output=True, check=True, timeout=10)
        return [json.loads(row) for row in process.stdout.splitlines()]

    result = events(commands)
    inside = [entry for entry in result if entry.get("function") == "add"]
    assert inside[0]["line"] == 2
    assert inside[-1]["locals"]["result"]["text"] == "5"
    assert events([{"source": "if", "debug": False, "breakpoints": []}])[-1]["kind"] == "error"
    assert events([{"source": "# note\nprint(3)", "debug": True, "breakpoints": [1]}])[-1]["kind"] == "error"


def test_reject_malformed_container_event():
    from modellab.coding_laboratory.protocol import EVENT
    from pydantic import ValidationError

    for value in ({"text": {"shape": "bad"}}, {"dtype": "int", "values": list(range(17)), "shape": [17]}):
        with pytest.raises(ValidationError):
            EVENT.validate_python({"kind": "paused", "line": 1, "function": "f", "locals": {"x": value}})


def test_runtime_requires_a_local_engine(monkeypatch):
    import asyncio
    from modellab.coding_laboratory.session import local_docker

    monkeypatch.setenv("DOCKER_HOST", "ssh://unused.invalid")
    with pytest.raises(RuntimeError, match="local Docker context"):
        asyncio.run(local_docker())


@pytest.mark.skipif(os.getenv("MODELLAB_TEST_CODING_CONTAINER") != "1",
                    reason="Explicitly enable after preparing the isolated Docker image.")
def test_container_deadline_and_output_budget_release_admission(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from modellab.coding_laboratory import session as policy
    from modellab.coding_laboratory.helper import application

    origin = "http://127.0.0.1:12345"
    headers = {"Origin": origin, "Authorization": "Bearer fixture"}
    with TestClient(application(12345, "fixture", tmp_path), base_url=origin) as client:
        def run(source):
            return client.post("/control/run", headers=headers, json={
                "session": str(uuid.uuid4()), "source": source, "debug": False, "breakpoints": []})

        monkeypatch.setattr(policy, "LIFETIME", 2)
        response = run("import time\ntime.sleep(30)")
        assert response.status_code == 409
        assert "ended" in response.json()["detail"]
        monkeypatch.setattr(policy, "LIFETIME", 180)
        response = run("for i in range(500): print('x' * 512)")
        assert response.status_code == 409
        assert "output limit" in response.json()["detail"]
        assert run("print(3)").json()["console"] == "3\n"


def test_uncertain_create_is_removed_and_docker_recovery_allows_next_run(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from modellab.coding_laboratory import session as policy
    from modellab.coding_laboratory.helper import application

    user_config = tmp_path / "docker-settings"
    user_config.mkdir()
    (user_config / "config.json").write_text(json.dumps({"proxies": {
        "default": {"httpProxy": "http://fixture.invalid"}}}))
    monkeypatch.setenv("DOCKER_CONFIG", str(user_config))
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    monkeypatch.setenv("DOCKER_HOST", "unix:///test-engine.sock")
    created, removed, client_configs = [], [], []

    async def engine(*args):
        config = Path(args[args.index("--config") + 1]) if "--config" in args else user_config
        client_configs.append(config)
        if config != user_config:
            assert config.is_dir()
            assert not (config / "config.json").exists()
        assert args[args.index("--host") + 1] == "unix:///test-engine.sock"
        if "create" in args:
            created.append(args[args.index("--name") + 1])
            raise TimeoutError("creation acknowledgement timed out")
        assert "rm" in args
        removed.append(args[-1])
        if len(removed) == 1:
            return 1, "Docker temporarily unavailable"
        return 0, ""

    monkeypatch.setattr(policy, "docker_command", engine)
    origin = "http://127.0.0.1:12345"
    with TestClient(application(12345, "key", tmp_path), base_url=origin,
                    raise_server_exceptions=False) as client:
        def start():
            return client.post("/control/run", headers={"Origin": origin, "Authorization": "Bearer key"},
                               json={"session": str(uuid.uuid4()), "source": "a = 1", "debug": False,
                                     "breakpoints": []})
        assert start().status_code == 409
        assert removed == created
        assert start().status_code == 409
        assert len(created) == 2
        assert removed == [created[0], created[0], created[1]]
        assert user_config not in client_configs


def test_unicode_previews_and_exact_large_tensor_integers(tmp_path):
    from modellab.coding_laboratory.protocol import EVENT
    from pydantic import ValidationError

    source = ("import torch\nids = torch.tensor([9007199254740993], dtype=torch.int64)\n"
              "words = 'λ' * 512\nprint(words)\n")
    commands = [{"source": source, "debug": True, "breakpoints": [4]},
                {"action": "continue"}, {"action": "continue"}]
    result = subprocess.run([sys.executable, "-I", str(RUNTIME / "worker.py")], cwd=tmp_path,
                            input="".join(json.dumps(row) + "\n" for row in commands),
                            text=True, capture_output=True, check=True, timeout=20)
    events = [json.loads(line) for line in result.stdout.splitlines()]
    values = next(e["locals"] for e in events if e.get("line") == 4)
    assert values["ids"]["values"] == ["9007199254740993"]
    assert 0 < len(values["words"]["text"].encode()) <= 512
    assert all(len(e["text"].encode()) <= 512 for e in events if e["kind"] == "output")
    with pytest.raises(ValidationError):
        EVENT.validate_python({"kind": "output", "text": "λ" * 512})


def test_preparation_rejects_remote_engine_before_build(monkeypatch, tmp_path):
    cli = tmp_path / "docker"
    cli.write_text("#!/bin/sh\nexit 0\n")
    cli.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    monkeypatch.setenv("DOCKER_HOST", "ssh://unused.invalid")
    result = subprocess.run([ROOT / "scripts/prepare-coding-lab.sh"], capture_output=True, text=True)
    assert result.returncode != 0
    assert "local" in result.stderr.lower()


@pytest.mark.skipif(os.getenv("MODELLAB_TEST_CODING_CONTAINER") != "1",
                    reason="Explicitly enable after preparing the isolated Docker image.")
def test_real_container_uses_private_client_config_and_reads_a_full_frame(monkeypatch, tmp_path):
    import asyncio
    from fastapi.testclient import TestClient
    from modellab.coding_laboratory.helper import application
    from modellab.coding_laboratory.session import local_docker

    _, _, socket = asyncio.run(local_docker())
    config = tmp_path / "docker-config"
    config.mkdir()
    (config / "config.json").write_text(json.dumps({"proxies": {
        "default": {"httpProxy": "http://fixture.invalid"}}}))
    monkeypatch.setenv("DOCKER_CONFIG", str(config))
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    monkeypatch.setenv("DOCKER_HOST", socket)

    source = "\n".join([f"word{i} = chr(1) * 512" for i in range(32)] + [
        "import os", "print(os.environ.get('HTTP_PROXY') == 'http://fixture.invalid')"])
    origin = "http://127.0.0.1:12345"
    headers = {"Origin": origin, "Authorization": "Bearer fixture"}
    identity = {"session": str(uuid.uuid4())}
    with TestClient(application(12345, "fixture", tmp_path), base_url=origin) as client:
        first = client.post("/control/run", headers=headers, json={
            **identity, "source": source, "debug": True, "breakpoints": [33]})
        assert first.json()["event"]["kind"] == "paused"
        frame = client.post("/control/continue", headers=headers, json=identity).json()["event"]
        assert frame["line"] == 33
        assert len(frame["locals"]) == 32
        assert frame["locals"]["word31"]["text"] == chr(1) * 512
        assert client.post("/control/continue", headers=headers, json=identity).json() == {
            "event": {"kind": "finished"}, "console": "False\n"}


def test_cleanup_waits_for_dockers_automatic_removal(monkeypatch):
    import asyncio
    from modellab.coding_laboratory import session as policy

    async def check():
        session = policy.Session(uuid.uuid4())
        session.docker = ["docker", "--host", "unix:///fixture.sock"]
        session.removal_pending = True
        replies = [(1, "removal of container is already in progress"), (1, "No such container")]

        async def engine(*args):
            assert args[-3:] == ("rm", "-f", session.name)
            return replies.pop(0)

        monkeypatch.setattr(policy, "docker_command", engine)
        await session.close()
        assert not replies
        assert not session.removal_pending

    asyncio.run(check())
