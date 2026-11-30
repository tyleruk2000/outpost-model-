"""The Docker configuration and the access boundary it relies on."""

import os
import re
import shlex
import stat
import subprocess
import tarfile
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from modellab.app import create_app
from modellab.config import network_settings
from modellab.errors import LabError

ROOT = Path(__file__).resolve().parents[2]


def test_compose_publishes_only_to_loopback():
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text())
    service = compose["services"]["lab"]
    assert service["ports"] == ["127.0.0.1:8321:8321"]
    assert service["environment"]["MODELLAB_BIND"] == "0.0.0.0"
    assert service["environment"]["MODELLAB_CONTAINER"] == "1"
    assert service["environment"].get("MODELLAB_NETWORK") is None
    assert "lab-data:/data" in service["volumes"]
    assert "lab-data" in compose["volumes"]


def test_gpu_override_selects_cuda_wheels_and_reserves_an_nvidia_device():
    compose = yaml.safe_load((ROOT / "compose.gpu.yaml").read_text())
    service = compose["services"]["lab"]
    assert re.fullmatch(r"cu[0-9]+", service["build"]["args"]["PYTORCH_WHEELS"])
    assert service["deploy"]["resources"]["reservations"]["devices"] == [
        {"driver": "nvidia", "count": 1, "capabilities": ["gpu"]},
    ]


def test_image_runs_as_an_unprivileged_user_with_a_data_volume():
    dockerfile = (ROOT / "Dockerfile").read_text().replace("\\\n", " ")
    runtime = dockerfile.rsplit("\nFROM ", 1)[-1]
    user = re.findall(r"^USER\s+(\S+)", runtime, flags=re.MULTILINE)[-1]
    assert user.split(":", 1)[0] not in ("root", "0")
    assert re.search(r"^ENV\s+.*\bMODELLAB_DATA=/data(?:\s|$)", runtime, re.MULTILINE)
    assert re.search(r'^VOLUME\s+\["/data"\]$', runtime, re.MULTILINE)


def test_build_context_excludes_local_data_and_packages():
    patterns = set((ROOT / ".dockerignore").read_text().splitlines())
    assert {"data", "**/node_modules", "**/.venv", ".git", "**/.beads-credential-key"} <= patterns


def test_web_stage_copies_the_linked_compose_and_test_sources():
    web_stage = (ROOT / "Dockerfile").read_text().split("RUN pnpm --dir web build", 1)[0]
    inputs = {source for line in web_stage.splitlines() if line.startswith("COPY ")
              for source in shlex.split(line)[1:-1]}
    assert {"compose.yaml", "server/tests/test_kinds.py", "server/tests/test_examples.py"} <= inputs


@pytest.fixture
def backup(tmp_path):
    """Give the guide real host filesystem commands and a local Docker stand-in."""
    destination = tmp_path / "backups"
    destination.mkdir()
    sample = tmp_path / "sample.txt"
    sample.write_text("Saved training artefact")
    stream = tmp_path / "stream.tar.gz"
    with tarfile.open(stream, "w:gz") as archive:
        archive.add(sample, arcname=sample.name)
    docker = tmp_path / "docker"
    docker.write_text("""#!/bin/sh
set -eu
test "$1" = compose
printf '%s\n' "$2" >> "$BACKUP_TEST_LOG"
case "$2" in
    stop|up) ;;
    run)
        case "$BACKUP_TEST_OUTCOME" in
            success) cat "$BACKUP_TEST_STREAM" ;;
            invalid) printf 'not a tar archive\n' ;;
            failure) printf 'truncated archive\n'; exit 42 ;;
            *) exit 64 ;;
        esac ;;
    *) exit 64 ;;
esac
""")
    docker.chmod(0o700)
    log = tmp_path / "docker.log"
    return destination, stream, log


def _run_guide_backup(backup, umask, outcome):
    destination, stream, log = backup
    docs = (ROOT / "docs/docker.md").read_text()
    section = docs.split("## Keep and back up your data\n", 1)[1]
    command = section.split("```sh\n", 1)[1].split("```\n", 1)[0]
    # Run the documented commands verbatim with a disposable destination.
    assert "MODELLAB_BACKUP_DIR" in command
    log.write_text("")
    result = subprocess.run(
        ["sh", "-c", f"umask {umask}\n{command}"],
        env={
            **os.environ,
            "PATH": f"{log.parent}:{os.environ['PATH']}",
            "MODELLAB_BACKUP_DIR": str(destination),
            "BACKUP_TEST_LOG": str(log),
            "BACKUP_TEST_STREAM": str(stream),
            "BACKUP_TEST_OUTCOME": outcome,
        },
        capture_output=True, text=True, timeout=10,
    )
    return result, log.read_text().splitlines()


@pytest.mark.parametrize("umask", ["000", "002", "022"])
def test_guide_backup_creates_private_unique_archives(backup, umask):
    destination, stream, _ = backup
    previous = destination / "modellab-data.tar.gz"
    previous.write_bytes(b"previous backup")
    created = set()
    for _ in range(2):
        result, commands = _run_guide_backup(backup, umask, "success")
        assert result.returncode == 0, result.stderr
        assert commands == ["stop", "run", "up"]
        path = Path(result.stdout.strip().removeprefix("Backup saved at "))
        assert path.parent == destination and path != previous and path not in created
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert path.read_bytes() == stream.read_bytes()
        created.add(path)
    assert previous.read_bytes() == b"previous backup"
    assert set(destination.iterdir()) == created | {previous}


@pytest.mark.parametrize("outcome", ["invalid", "failure"])
def test_guide_backup_failure_leaves_previous_archive_untouched(backup, outcome):
    destination, _, _ = backup
    previous = destination / "modellab-data.tar.gz"
    previous.write_bytes(b"previous backup")
    result, commands = _run_guide_backup(backup, "022", outcome)
    assert result.returncode != 0
    assert commands == ["stop", "run"]
    assert "Backup failed" in result.stderr and "Backup saved" not in result.stdout
    assert set(destination.iterdir()) == {previous}
    assert previous.read_bytes() == b"previous backup"


def test_container_accepts_loopback_host_from_the_bridge(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_NETWORK", "0")
    monkeypatch.setenv("MODELLAB_BIND", "0.0.0.0")
    monkeypatch.setenv("MODELLAB_CONTAINER", "1")
    network = network_settings()
    assert network.bind == "0.0.0.0"
    app = create_app(tmp_path, network=network)
    with TestClient(app, base_url="http://127.0.0.1:8321", client=("172.19.0.2", 49321)) as client:
        response = client.get("/api/system", headers={"Origin": "http://127.0.0.1:8321"})
        assert response.status_code == 200
        assert response.json()["network"] is False
        assert not (tmp_path / "access-token").exists()

        for host in ("foreign.test:8321", "0.0.0.0:8321"):
            refused = client.get("/api/system", headers={"Host": host})
            assert (refused.status_code, refused.json()["error"]["code"]) == (400, "bad_host")
        refused = client.get("/api/system", headers={"Origin": "http://foreign.test:8321"})
        assert (refused.status_code, refused.json()["error"]["code"]) == (403, "bad_origin")


@pytest.mark.parametrize(
    ("flag", "bind"), [("0", "0.0.0.0"), ("1", "192.0.2.10"), ("1", "::")],
)
def test_wide_bind_requires_the_exact_container_settings(flag, bind, monkeypatch):
    monkeypatch.setenv("MODELLAB_NETWORK", "0")
    monkeypatch.setenv("MODELLAB_BIND", bind)
    monkeypatch.setenv("MODELLAB_CONTAINER", flag)
    with pytest.raises(LabError, match="MODELLAB_BIND"):
        network_settings()


def test_network_mode_still_requires_a_token_in_a_container(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_NETWORK", "1")
    monkeypatch.setenv("MODELLAB_BIND", "0.0.0.0")
    monkeypatch.setenv("MODELLAB_CONTAINER", "1")
    monkeypatch.setenv("MODELLAB_ROOTS", str(tmp_path))
    monkeypatch.setenv("MODELLAB_HOSTS", "lab.test")
    app = create_app(tmp_path / "data")
    with TestClient(app, base_url="http://lab.test:8321", client=("172.19.0.2", 49321)) as client:
        response = client.get("/api/system")
    assert (response.status_code, response.json()["error"]["code"]) == (401, "access_required")
