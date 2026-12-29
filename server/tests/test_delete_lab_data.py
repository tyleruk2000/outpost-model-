"""`python -m modellab.delete_lab_data`: delete lab data from inside the lab's container.

Tested against a real lab the suite starts on loopback (uvicorn on a spare port, as
`scripts/start.sh` serves it), not in a container: nothing here starts Docker. The program
shows the preview before it asks, keeps the data unless the confirmation phrase is typed,
deletes with it, prints the lab's refusal in the lab's own words, and connects to
127.0.0.1 only. The command that runs it is one string shared by the server's refusal,
the Settings screen and the docs."""
import http.client
import io
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from conftest import TEST_HOSTS
from modellab import delete_lab_data
from modellab.__main__ import LabServer
from modellab.agents.gateway import local_only
from modellab.app import create_app

REPO = Path(__file__).resolve().parents[2]
PHRASE = "DELETE MODEL LAB DATA"


@pytest.fixture
def served(tmp_path):
    """A lab serving on 127.0.0.1 at a spare port, with one dataset saved: (port, data folder)."""
    data = tmp_path / "data"
    app = create_app(data, web_dist=tmp_path / "nowhere", allowed_hosts=TEST_HOSTS)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = LabServer(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=5))
    serving = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    serving.start()
    try:
        deadline = time.monotonic() + 20
        while not server.started:
            assert time.monotonic() < deadline, "the lab did not start"
            time.sleep(0.02)
        made = httpx.post(f"http://127.0.0.1:{port}/api/datasets", json={"name": "Disposable sample"}, timeout=30)
        assert made.status_code == 200, made.text
        yield port, data
    finally:
        server.should_exit = True
        serving.join(timeout=15)
        sock.close()


def datasets(port: int) -> list:
    return httpx.get(f"http://127.0.0.1:{port}/api/datasets", timeout=30).json()


def answers(*typed: str):
    """What the person types at each question, and the questions asked."""
    asked = []

    def ask(question: str) -> str:
        asked.append(question)
        return typed[len(asked) - 1]
    return ask, asked


def test_it_shows_the_preview_before_it_asks_and_deletes_only_with_the_phrase(served):
    port, data = served
    out = io.StringIO()
    seen_before_asking = []
    ask, asked = answers(PHRASE)

    def ask_after_reading(question):
        seen_before_asking.append(out.getvalue())
        return ask(question)
    assert delete_lab_data.run(out, ask_after_reading, port) == 0
    shown = seen_before_asking[0]
    assert f"Only these entries inside {data.resolve()} will be removed:" in shown
    assert "Datasets, copied source text and encoded text (datasets)" in shown
    assert asked == [f"Type {PHRASE} to delete, or press Enter to keep your data: "]
    assert out.getvalue().endswith("Lab data deleted. Reload any page of the lab that is open.\n")
    assert datasets(port) == []


@pytest.mark.parametrize("typed", ["", "delete model lab data", "DELETE", "yes"])
def test_anything_but_the_phrase_keeps_the_data(served, typed):
    port, _ = served
    out = io.StringIO()
    assert delete_lab_data.run(out, answers(typed)[0], port) == 1
    assert out.getvalue().endswith(f"Nothing was deleted: what was typed is not {PHRASE}.\n")
    assert len(datasets(port)) == 1


def test_no_answer_at_all_keeps_the_data(served):
    port, _ = served

    def closed(_question):
        raise EOFError
    out = io.StringIO()
    assert delete_lab_data.run(out, closed, port) == 1
    assert "Nothing was deleted" in out.getvalue()
    assert len(datasets(port)) == 1


def test_a_refusal_is_printed_in_the_lab_s_own_words_and_nothing_is_deleted(served):
    port, _ = served

    def previewed_elsewhere(_question):
        # Another preview (a browser on this computer, say) replaces this one's token.
        assert httpx.get(f"http://127.0.0.1:{port}/api/settings/reset-preview", timeout=30).status_code == 200
        return PHRASE
    out = io.StringIO()
    assert delete_lab_data.run(out, previewed_elsewhere, port) == 2
    assert out.getvalue().endswith("The deletion preview is no longer current.\n"
                                   "Preview deletion again and confirm the listed data.\n"
                                   "(code reset_preview_expired)\n")
    assert len(datasets(port)) == 1


def test_when_the_lab_does_not_answer_it_says_so_and_deletes_nothing():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()  # nothing listens there now
    out = io.StringIO()
    assert delete_lab_data.run(out, answers(PHRASE)[0], port) == 2
    assert f"The lab did not answer at 127.0.0.1:{port}" in out.getvalue() and "Nothing was deleted." in out.getvalue()


def test_it_connects_to_loopback_only_whatever_the_lab_s_settings(served, monkeypatch):
    port, _ = served
    for name, value in (("MODELLAB_BIND", "0.0.0.0"), ("MODELLAB_HOSTS", "lab.test"), ("HTTP_PROXY", "http://192.0.2.1:3128"),
                        ("http_proxy", "http://192.0.2.1:3128"), ("PORT", str(port))):
        monkeypatch.setenv(name, value)
    hosts = []
    real = http.client.HTTPConnection

    def recording(host, *args, **kwargs):
        hosts.append(host)
        return real(host, *args, **kwargs)
    monkeypatch.setattr(delete_lab_data.http.client, "HTTPConnection", recording)
    assert delete_lab_data.run(io.StringIO(), answers(PHRASE)[0]) == 0
    assert hosts == ["127.0.0.1", "127.0.0.1"]
    assert delete_lab_data.LOOPBACK == "127.0.0.1"


def test_the_command_runs_as_a_module_reading_the_lab_s_port(served):
    """The entry point `docker compose exec` runs: the lab's `PORT` from the environment."""
    port, _ = served
    environment = {**os.environ, "PORT": str(port)}
    done = subprocess.run([sys.executable, "-m", "modellab.delete_lab_data"], input=PHRASE + "\n", text=True,
                          capture_output=True, env=environment, timeout=120, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Datasets, copied source text and encoded text (datasets)" in done.stdout
    assert "Lab data deleted." in done.stdout
    assert datasets(port) == []


def test_a_bad_port_setting_is_named_before_anything_is_asked(monkeypatch):
    monkeypatch.setenv("PORT", "eighty")
    out = io.StringIO()
    assert delete_lab_data.run(out, answers(PHRASE)[0]) == 2
    assert "PORT is set to 'eighty', which is not a port number." in out.getvalue()


def test_the_refusal_the_screen_and_the_docs_name_the_same_command():
    command = delete_lab_data.COMMAND
    assert command == "docker compose exec lab python -m modellab.delete_lab_data"
    assert command in local_only.RESET_CONTAINER_HINT
    assert command not in local_only.RESET_HINT  # outside a container there is no compose service
    for doc in ("docs/docker.md", "docs/data-reset.md"):
        assert command in (REPO / doc).read_text(encoding="utf-8"), doc
    screen = (REPO / "web" / "src" / "features" / "settings" / "resetCommand.ts").read_text(encoding="utf-8")
    assert f'"{command}"' in screen
    # The service name and the module the command names are the real ones.
    assert "\n  lab:\n" in (REPO / "compose.yaml").read_text(encoding="utf-8")
    assert command.endswith("python -m " + delete_lab_data.__name__)
