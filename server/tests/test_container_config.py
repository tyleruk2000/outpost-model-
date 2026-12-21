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


def test_runtime_stage_has_the_policy_the_server_checks_at_start_up():
    # GPT-2 fine-tuning reads this folder beside server/ when the app starts.
    dockerfile = (ROOT / "Dockerfile").read_text().replace("\\\n", " ")
    runtime = dockerfile.rsplit("\nFROM ", 1)[-1]
    assert re.search(r"^COPY runtime/gpt2_product /app/runtime/gpt2_product$", runtime, re.MULTILINE)
    assert re.search(r"^WORKDIR /app/server$", runtime, re.MULTILINE)


def test_build_context_excludes_local_data_and_packages():
    patterns = set((ROOT / ".dockerignore").read_text().splitlines())
    assert {"**/data", "**/node_modules", "**/.venv", ".git", "**/.beads-credential-key"} <= patterns


# .gitignore patterns that name the owner's data or local state, each with a file it
# would catch. The build context must leave these out at any depth, as git does.
_LOCAL_STATE = {
    "data/": "data/runs/run.json",
    "*.db": "beads.db",
    ".coding-runner-state/": ".coding-runner-state/state.json",
    ".venv/": ".venv/bin/python",
    "node_modules/": "node_modules/react/index.js",
    "*.gate.lock*": "server.gate.lock",
}


@pytest.mark.parametrize("pattern", sorted(_LOCAL_STATE))
def test_build_context_leaves_out_local_state_at_any_depth(pattern):
    assert pattern in (ROOT / ".gitignore").read_text().splitlines()
    example = _LOCAL_STATE[pattern]
    for folder in ("", "server/", "web/src/"):
        assert _dockerignore_excludes(folder + example), folder + example


def _expand_braces(pattern):
    match = re.search(r"\{([^{}]*)\}", pattern)
    if match is None:
        return [pattern]
    return [expanded for choice in match.group(1).split(",")
            for expanded in _expand_braces(pattern[:match.start()] + choice + pattern[match.end():])]


def _web_build_inputs():
    """Every repository file outside web/ that the web build's source names. The test
    files count too: `pnpm build` runs `tsc --noEmit` first, which reads every file under
    `web/src`, so a fixture a test imports must be in the image's build context."""
    web = ROOT / "web"
    files = set()
    sources = [web / "vite.config.ts", *(web / "src").rglob("*.ts"), *(web / "src").rglob("*.tsx")]
    for source in sources:
        # A "!" pattern only narrows the import.meta.glob call it belongs to.
        for segment in re.split(r"(?=import\.meta\.glob)", source.read_text()):
            patterns, excluded = set(), set()
            for negate, text in re.findall(r"[\"'`](!?)(\.\.?/[^\"'`\n]*)[\"'`]", segment):
                if "${" in text:
                    continue
                for expanded in _expand_braces(text.split("?", 1)[0]):
                    relative = os.path.relpath(os.path.normpath(source.parent / expanded), ROOT)
                    if relative == "." or relative.startswith("..") or relative.startswith("web" + os.sep):
                        continue
                    (excluded if negate else patterns).add(Path(relative).as_posix())
            for pattern in patterns:
                if any(character in pattern for character in "*?["):
                    matched = {path.relative_to(ROOT).as_posix() for path in ROOT.glob(pattern) if path.is_file()}
                else:
                    matched = {pattern}
                files |= {path for path in matched if not any(Path(path).full_match(rule) for rule in excluded)}
    return files


def _dockerignore_excludes(path):
    """Apply .dockerignore the way Docker does: the last matching rule wins."""
    excluded = False
    for line in (ROOT / ".dockerignore").read_text().splitlines():
        rule = line.strip()
        if not rule or rule.startswith("#"):
            continue
        negate = rule.startswith("!")
        rule = rule.removeprefix("!").strip("/")
        parts = Path(path).parts
        # A rule that names a folder also covers everything inside it.
        if any(Path(*parts[:end]).full_match(rule) for end in range(1, len(parts) + 1)):
            excluded = not negate
    return excluded


def _web_stage_copies():
    """Repository paths the web-build stage copies to the same place under /app."""
    dockerfile = (ROOT / "Dockerfile").read_text().replace("\\\n", " ")
    web_stage = dockerfile.split("\nFROM ", 1)[0].split("RUN pnpm --dir web build", 1)[0]
    assert re.search(r"^WORKDIR /app$", web_stage, re.MULTILINE)
    copied = set()
    for line in web_stage.splitlines():
        if not line.startswith("COPY "):
            continue
        *sources, destination = shlex.split(line)[1:]
        assert not any(source.startswith("--") for source in sources), line
        for source in sources:
            if destination.endswith("/"):
                target = destination + Path(source).name
            else:
                assert len(sources) == 1, line
                target = destination
            if os.path.normpath(target) == os.path.normpath(source):
                copied.add(os.path.normpath(source))
    return copied


def test_web_stage_copies_every_file_the_web_build_reads():
    inputs = _web_build_inputs()
    # The source views that Guides open, as a check that the scan finds them.
    assert {"runtime/gpt2_product/policy.json", "server/tests/test_recorder_proxy.py",
            "compose.yaml", "docs/glossary.md", "LICENSE"} <= inputs
    copies = _web_stage_copies()
    missing = sorted(path for path in inputs
                     if not any(path == copy or path.startswith(copy + "/") for copy in copies))
    assert missing == [], "The Dockerfile's web-build stage does not copy these files"
    ignored = sorted(path for path in inputs if _dockerignore_excludes(path))
    assert ignored == [], ".dockerignore leaves these files out of the build context"
    assert {"data", "e2e"} & copies == set()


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
