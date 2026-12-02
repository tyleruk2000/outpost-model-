import asyncio
import os
import time
from types import SimpleNamespace

import pytest


def test_configuration_requires_explicit_exact_private_origin_and_peers(monkeypatch):
    from modellab.coding_laboratory.launcher import settings
    network = SimpleNamespace(enabled=True, hosts=("192.168.1.232","127.0.0.1"))
    assert settings(8321, network) is None
    monkeypatch.setenv("MODELLAB_CODING_RUNNER","1")
    assert settings(8321, network) == {"127.0.0.1:8321":{"127.0.0.1"}}
    monkeypatch.setenv("MODELLAB_CODING_RUNNER_LAN_ORIGIN","http://192.168.1.232:8321")
    with pytest.raises(ValueError):
        settings(8321, network)
    monkeypatch.setenv("MODELLAB_CODING_RUNNER_LAN_PEERS","192.168.1.4")
    assert settings(8321, network)["192.168.1.232:8321"] == {"192.168.1.4"}
    for invalid in ("http://192.168.1.232:8322","http://192.168.1.232:8321/","http://127.0.0.1:8321"):
        monkeypatch.setenv("MODELLAB_CODING_RUNNER_LAN_ORIGIN",invalid)
        with pytest.raises(ValueError):
            settings(8321, network)


def test_real_helper_rotates_its_key_and_rejects_old_key_without_docker(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from modellab.coding_laboratory.launcher import launch_runner
    monkeypatch.setenv("MODELLAB_CODING_RUNNER","1")
    monkeypatch.setenv("MODELLAB_CODING_RUNNER_STATE",str(tmp_path/"state"))
    network = SimpleNamespace(enabled=False, hosts=("127.0.0.1",))
    with launch_runner(8321, network) as first:
        assert asyncio.run(first.forward("unlock", {})) == {"ready":True}
    with launch_runner(8321, network) as second:
        assert second.secret != first.secret
        assert asyncio.run(second.forward("status", {})) == {"pending":False}
        second.secret = first.secret
        with pytest.raises(HTTPException) as exc:
            asyncio.run(second.forward("unlock", {}))
        assert exc.value.status_code == 403


@pytest.mark.skipif(os.getenv("MODELLAB_TEST_CODING_CONTAINER") != "1",
                    reason="Requires the explicitly prepared offline teaching image.")
def test_killing_private_helper_cleans_paused_container(tmp_path, monkeypatch):
    from uuid import uuid4
    from modellab.coding_laboratory import launcher
    state = tmp_path / "state"
    monkeypatch.setenv("MODELLAB_CODING_RUNNER", "1")
    monkeypatch.setenv("MODELLAB_CODING_RUNNER_STATE", str(state))
    spawned = []
    popen = launcher.subprocess.Popen

    def record(*args, **kwargs):
        process = popen(*args, **kwargs)
        spawned.append(process)
        return process

    monkeypatch.setattr(launcher.subprocess, "Popen", record)
    network = SimpleNamespace(enabled=False, hosts=("127.0.0.1",))
    with launcher.launch_runner(8321, network) as bridge:
        command = {"session": str(uuid4()), "source": "x = 2", "debug": True, "breakpoints": []}
        assert asyncio.run(bridge.forward("run", command))["event"]["kind"] == "paused"
        journal = state / "ownership.json"
        assert journal.is_file()
        spawned[0].kill()
        spawned[0].wait(timeout=5)
        deadline = time.monotonic() + 20
        while journal.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not journal.exists()
    with launcher.launch_runner(8321, network) as recovered:
        assert asyncio.run(recovered.forward("status", {})) == {"pending": False}


@pytest.mark.skipif(os.getenv("MODELLAB_TEST_CODING_CONTAINER") != "1",
                    reason="Requires the explicitly prepared offline teaching image.")
def test_real_stop_interrupts_a_main_page_command_waiting_for_python(tmp_path, monkeypatch):
    from uuid import uuid4
    from fastapi import FastAPI
    import httpx
    from modellab.coding_laboratory.bridge import router
    from modellab.coding_laboratory.launcher import launch_runner
    monkeypatch.setenv("MODELLAB_CODING_RUNNER", "1")
    monkeypatch.setenv("MODELLAB_CODING_RUNNER_STATE", str(tmp_path / "state"))
    network = SimpleNamespace(enabled=False, hosts=("127.0.0.1",))
    async def check(bridge):
        app = FastAPI()
        app.include_router(router)
        app.state.coding_runner = bridge
        origin = "http://127.0.0.1:8321"
        headers = {"origin": origin, "x-modellab-runner-key": bridge.secret}
        base = "/api/coding-runner/control/"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=origin, headers=headers) as api:
            identity = {"session": str(uuid4())}
            command = {**identity, "source":"import time\ntime.sleep(60)", "debug":True, "breakpoints":[]}
            paused = await api.post(base+"run", json=command)
            assert paused.json()["event"]["kind"] == "paused"
            waiting = asyncio.create_task(api.post(base+"continue", json=identity))
            async with asyncio.timeout(2):
                while "ordinary" not in bridge.busy:
                    await asyncio.sleep(0.01)
            stop = await asyncio.wait_for(api.post(base+"stop", json=identity), 15)
            assert stop.json()["event"]["kind"] == "stopped"
            assert (await asyncio.wait_for(waiting, 5)).status_code == 409
            assert not (tmp_path / "state" / "ownership.json").exists()
    with launch_runner(8321, network) as bridge:
        asyncio.run(check(bridge))
