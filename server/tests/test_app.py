import asyncio
import threading

import pytest
import torch

from modellab.config import available_devices, pick_device
from modellab.errors import LabError
from modellab.events import event_stream


def test_system_reports_a_device(lab):
    body = lab.client.get("/api/system").json()
    assert body["device"] in body["devices"] and "cpu" in body["devices"]
    assert body["torch_version"] == torch.__version__
    assert body["data_dir"] == str(lab.data_dir)


def test_create_app_makes_the_data_dir(lab):
    assert lab.data_dir.is_dir()
    assert lab.app.state.data_dir == lab.data_dir


def test_lab_error_shape(lab):
    @lab.app.get("/boom")
    def boom():
        raise LabError("x", "m", "h", status=409)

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
