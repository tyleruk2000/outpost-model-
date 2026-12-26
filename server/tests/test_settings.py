"""The lab's own settings: defaults, changes, and the file they are kept in."""

import json

from fastapi.testclient import TestClient

from conftest import TEST_HOSTS
from modellab.app import create_app
from modellab.settings import SETTINGS_FILE, read_settings


def test_the_chat_api_is_off_by_default(lab):
    assert lab.client.get("/api/settings").json() == {"openai_api": False, "mcp_server": False}
    assert not (lab.data_dir / SETTINGS_FILE).exists()


def test_a_change_is_kept_in_the_file_and_read_by_the_next_start(lab, tmp_path):
    response = lab.client.put("/api/settings", json={"openai_api": True})
    assert response.status_code == 200 and response.json() == {"openai_api": True, "mcp_server": False}
    assert lab.client.get("/api/settings").json() == {"openai_api": True, "mcp_server": False}
    assert json.loads((lab.data_dir / SETTINGS_FILE).read_text()) == {"openai_api": True, "mcp_server": False}
    # Written through a temporary file, which does not stay behind.
    assert [path.name for path in lab.data_dir.iterdir() if path.name.startswith(".settings")] == []
    with TestClient(create_app(lab.data_dir, web_dist=tmp_path / "web", allowed_hosts=TEST_HOSTS)) as client:
        assert client.get("/api/settings").json() == {"openai_api": True, "mcp_server": False}


def test_a_change_that_names_nothing_changes_nothing(lab):
    lab.client.put("/api/settings", json={"openai_api": True})
    assert lab.client.put("/api/settings", json={}).json() == {"openai_api": True, "mcp_server": False}


def test_only_true_or_false_and_only_known_settings_are_taken(lab):
    for body in ({"openai_api": "yes"}, {"openai_api": 1}, {"open_api": True}):
        response = lab.client.put("/api/settings", json=body)
        assert response.status_code == 422 and response.json()["error"]["code"] == "invalid_request"
    assert lab.client.get("/api/settings").json() == {"openai_api": False, "mcp_server": False}


def test_a_damaged_file_gives_the_defaults(lab):
    path = lab.data_dir / SETTINGS_FILE
    for damaged in ("{not json", "[1, 2]", '{"openai_api": "true"}'):
        path.write_text(damaged)
        assert read_settings(lab.data_dir) == {"openai_api": False, "mcp_server": False}
    # A change repairs it.
    assert lab.client.put("/api/settings", json={"openai_api": True}).json() == {"openai_api": True, "mcp_server": False}
