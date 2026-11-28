import asyncio
import threading

import pytest
import torch

from modellab.config import available_devices, default_port, pick_device, torch_threads
from modellab.errors import LabError
from modellab.events import event_stream


def test_system_reports_a_device(lab):
    body = lab.client.get("/api/system").json()
    assert body["device"] in body["devices"] and "cpu" in body["devices"]
    assert body["torch_version"] == torch.__version__
    assert body["data_dir"] == str(lab.data_dir)
    assert body["threads"] == torch_threads() == torch.get_num_threads()


def test_create_app_makes_the_data_dir(lab):
    assert lab.data_dir.is_dir()
    assert lab.app.state.data_dir == lab.data_dir


def test_lab_error_shape(lab):
    @lab.app.get("/boom")
    def boom():
        raise LabError("x", "m", "h", status=409)

    # Ahead of the web app's catch-all route, which would otherwise answer first.
    lab.app.router.routes.insert(0, lab.app.router.routes.pop())
    r = lab.client.get("/boom")
    assert r.status_code == 409
    assert r.json() == {"error": {"code": "x", "message": "m", "hint": "h"}}


def test_bus_delivers_from_another_thread(lab):
    bus = lab.app.state.bus

    async def receive():
        subscription = bus.subscribe()
        try:
            sender = threading.Thread(target=bus.publish, args=({"type": "ping", "n": 1},))
            sender.start()
            event = await asyncio.wait_for(anext(subscription), timeout=5)
            sender.join()
            return event
        finally:
            await subscription.aclose()

    assert asyncio.run(receive()) == {"type": "ping", "n": 1}


def test_event_stream_sends_data_lines_and_heartbeats(lab):
    bus = lab.app.state.bus

    async def read():
        stream = event_stream(bus, heartbeat_seconds=0.05)
        try:
            first = await asyncio.wait_for(anext(stream), timeout=5)
            bus.publish({"type": "ping"})
            second = await asyncio.wait_for(anext(stream), timeout=5)
            return first, second
        finally:
            await stream.aclose()

    first, second = asyncio.run(read())
    assert first.startswith(":") and first.endswith("\n\n")
    assert second == 'data: {"type": "ping"}\n\n'


def test_pick_device_can_be_forced():
    assert pick_device("cpu") == "cpu"


def test_pick_device_refuses_a_device_that_is_not_there():
    missing = [d for d in ("cuda", "mps") if d not in available_devices()]
    if not missing:
        pytest.skip("every device is available here")
    missing = missing[0]
    with pytest.raises(LabError) as caught:
        pick_device(missing)
    assert caught.value.code == "device_unavailable"


def test_port_defaults_to_8321(monkeypatch):
    monkeypatch.delenv("PORT", raising=False)
    assert default_port() == 8321


def test_port_can_be_changed_with_PORT(monkeypatch):
    monkeypatch.setenv("PORT", "9001")
    assert default_port() == 9001


@pytest.mark.parametrize("value", ["eighty", "0", "70000", "²", "80²", "٨٠"])
def test_a_port_that_cannot_be_used_is_refused(monkeypatch, value):
    monkeypatch.setenv("PORT", value)
    with pytest.raises(LabError) as caught:
        default_port()
    assert caught.value.code == "bad_port"


def test_threads_default_to_half_the_cpus(monkeypatch):
    monkeypatch.delenv("MODELLAB_THREADS", raising=False)
    monkeypatch.setattr("os.cpu_count", lambda: 8)
    assert torch_threads() == 4
    monkeypatch.setattr("os.cpu_count", lambda: 1)
    assert torch_threads() == 1
    monkeypatch.setattr("os.cpu_count", lambda: None)
    assert torch_threads() == 1


def test_threads_can_be_set_with_MODELLAB_THREADS(monkeypatch):
    monkeypatch.setenv("MODELLAB_THREADS", "3")
    assert torch_threads() == 3


@pytest.mark.parametrize("value", ["none", "0", "-2", "1.5", "²", "٣"])
def test_a_thread_count_that_cannot_be_used_is_refused(monkeypatch, value):
    monkeypatch.setenv("MODELLAB_THREADS", value)
    with pytest.raises(LabError) as caught:
        torch_threads()
    assert caught.value.code == "bad_threads"


def test_the_app_uses_the_thread_count(tmp_path, monkeypatch):
    from modellab.app import create_app

    before = torch.get_num_threads()
    monkeypatch.setenv("MODELLAB_THREADS", "1")
    try:
        create_app(tmp_path / "data")
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)
