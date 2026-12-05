import json
import socket
import subprocess
import threading
import tempfile
from pathlib import Path

import pytest

from modellab.recorder.capture import CaptureStore

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def short_path():
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        yield Path(directory)


def test_private_control_preserves_one_worker_turn_and_rejects_unknown_fields(tmp_path, short_path):
    from modellab.recorder.worker import ControlServer, control_client

    session = CaptureStore(tmp_path / "evidence").create("demo", {"model":"local:t", "source_revision":"abc"})
    path = short_path / "control"
    with ControlServer(path, session) as listener:
        thread = threading.Thread(target=listener.serve_forever)
        thread.start()
        try:
            assert path.stat().st_mode & 0o777 == 0o600
            assert control_client(path, "status", {})["active_turn_id"] is None
            assert control_client(path, "begin", {"turn_id":"t1", "question":"Hello"})["active_turn_id"] == "t1"
            with pytest.raises(ValueError):
                control_client(path, "cancel", {"turn_id":"t1", "url":"http://localhost/"})
            control_client(path, "cancel", {"turn_id":"t1"})
            result = control_client(path, "finish", {"turn_id":"t1", "outcome":"complete", "outpost_result":{"state":"stopped"}})
            assert result["turn_state"] == "cancelled"
            assert session.status()["turns"][0]["outpost_result"] == {"state":"stopped"}
            with pytest.raises(ValueError):
                control_client(path, "run", {"command":"date"})
        finally:
            listener.shutdown()
            thread.join()


def test_relay_forwards_binary_including_response_after_client_half_close(short_path):
    from modellab.recorder.relay import RelayServer

    unix = short_path / "model"
    request = bytes(range(256)) * 1024
    response = request[::-1] * 2
    with socket.socket(socket.AF_UNIX) as upstream:
        upstream.bind(str(unix))
        upstream.listen()
        def backend():
            conn, _ = upstream.accept()
            with conn:
                with conn.makefile("rb") as reader:
                    assert reader.read() == request
                conn.sendall(response)
        producer = threading.Thread(target=backend)
        producer.start()
        with RelayServer(("127.0.0.1", 0), unix) as relay:
            server = threading.Thread(target=relay.serve_forever)
            server.start()
            try:
                with socket.create_connection(relay.server_address, timeout=4) as client:
                    client.sendall(request)
                    client.shutdown(socket.SHUT_WR)
                    with client.makefile("rb") as reader:
                        assert reader.read() == response
            finally:
                relay.shutdown()
                server.join()
                producer.join(5)
                assert not producer.is_alive()


@pytest.mark.parametrize("op,payload", [
    ("fetch", {"url":"http://127.0.0.1:8080"}),
    ("configure", {"tools":True, "endpoint":"http://elsewhere"}),
    ("read", {"conversation_id":"../settings"}),
    ("import", {"name":"/etc/anything.txt", "text":"x"}),
    ("send", {"conversation_id":"abc", "text":" "}),
])
def test_node_control_rejects_invalid_input_before_any_request(op, payload):
    p = subprocess.run(["node", str(REPO/"runtime/recorder/outpost-control.mjs")],
                       input=json.dumps({"operation":op, "payload":payload}), text=True, capture_output=True)
    assert p.returncode == 1
    assert json.loads(p.stdout)["error"]["code"] == "invalid_request"


@pytest.mark.parametrize("name,kind,flags,state,allowed", [
    ("tunl0",768,0x80,"down",True), ("ip6tnl0",769,0x80,"down",True),
    ("eth0",1,0,"down",False), ("tunl0",768,0x81,"up",False),
    ("ip6tnl0",1,0,"down",False), ("ip6tnl0",769,0,"unknown",False),
])
def test_only_inactive_kernel_tunnel_stubs_are_accepted(name, kind, flags, state, allowed):
    from modellab.recorder.worker import _inactive_tunnel
    assert _inactive_tunnel(name, kind, flags, state) is allowed


def test_route_through_a_tunnel_or_usable_default_is_refused():
    from modellab.recorder.worker import _routes

    with pytest.raises(ValueError):
        _routes([["tunl0", "0100000A"]], [])
    with pytest.raises(ValueError):
        _routes([], [["0"*32, "00", "", "", "", "", "", "", "00000001", "lo"]])
    with pytest.raises(ValueError):
        _routes([], [["0"*32, "00", "", "", "", "", "", "", "00200200", "ip6tnl0"]])


def test_no_outside_probe_is_sent_unless_the_namespace_has_only_loopback(monkeypatch):
    """With isolation broken (another interface or route), egress stops at the topology
    check and never opens a socket towards 1.1.1.1."""
    from modellab.recorder import worker

    opened = []
    monkeypatch.setattr(worker.socket, "create_connection", lambda *a, **k: opened.append(a))
    monkeypatch.setattr(worker.socket, "socket", lambda *a, **k: opened.append(a))
    def broken():
        raise ValueError("Unexpected interface eth0")
    monkeypatch.setattr(worker, "topology", broken)
    with pytest.raises(ValueError, match="eth0"):
        worker.egress(True)
    assert opened == []
