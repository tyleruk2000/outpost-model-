"""Which code a lab runs (`modellab.version.software_version`), in a checkout and in a
copy made with `git archive`.

A deployed copy has no `.git` (the owner's lab is deployed with `git archive`, the
container is built from the working tree without it), so it used to report the package
version alone ("0.1.0"), and two copies of different commits looked identical. `git
archive` now fills in `server/modellab/_archive_commit.txt` (`export-subst` in
`.gitattributes`), and the container build writes the same file from its `LAB_COMMIT`
argument. The file is believed only when it holds exactly a 40-hex commit.
"""

import re
import shutil
import subprocess
import tarfile
from importlib import metadata
from pathlib import Path

import pytest
import yaml

from modellab import version

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = metadata.version("modellab")
GIT = ["git", "-c", "user.name=lab", "-c", "user.email=lab@example.invalid", "-c", "commit.gpgsign=false"]
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _version(monkeypatch, root: Path) -> str:
    monkeypatch.setattr(version, "REPO_ROOT", root)
    return version.software_version.__wrapped__()


def _repository(folder: Path) -> str:
    """A small repository shaped like the lab's: the placeholder file and its attribute."""
    (folder / "server" / "modellab").mkdir(parents=True)
    (folder / "server" / "modellab" / "_archive_commit.txt").write_text(
        (ROOT / "server" / "modellab" / "_archive_commit.txt").read_text())
    (folder / ".gitattributes").write_text((ROOT / ".gitattributes").read_text())
    subprocess.run([*GIT, "-C", str(folder), "init", "-q"], check=True)
    subprocess.run([*GIT, "-C", str(folder), "add", "."], check=True)
    subprocess.run([*GIT, "-C", str(folder), "commit", "-q", "-m", "lab"], check=True)
    return subprocess.run([*GIT, "-C", str(folder), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()


def test_the_file_in_the_repository_is_the_placeholder_git_archive_fills_in():
    assert (ROOT / "server" / "modellab" / "_archive_commit.txt").read_text().strip() == "$Format:%H$"
    attributes = (ROOT / ".gitattributes").read_text().splitlines()
    assert "server/modellab/_archive_commit.txt export-subst" in attributes


@needs_git
def test_a_checkout_reports_its_commit_as_before(tmp_path, monkeypatch):
    commit = _repository(tmp_path / "lab")
    shown = _version(monkeypatch, tmp_path / "lab")
    assert re.fullmatch(re.escape(PACKAGE) + r"\+[0-9a-f]{7,40}", shown), shown
    assert commit.startswith(shown.split("+")[1])


@needs_git
def test_a_copy_made_with_git_archive_reports_the_archived_commit(tmp_path, monkeypatch):
    commit = _repository(tmp_path / "lab")
    archive = tmp_path / "lab.tar"
    subprocess.run([*GIT, "-C", str(tmp_path / "lab"), "archive", "--format=tar", "-o", str(archive), "HEAD"],
                   check=True)
    deployed = tmp_path / "deployed"
    deployed.mkdir()
    with tarfile.open(archive) as tar:
        tar.extractall(deployed, filter="data")
    assert not (deployed / ".git").exists()
    assert (deployed / "server" / "modellab" / "_archive_commit.txt").read_text().strip() == commit
    assert _version(monkeypatch, deployed) == f"{PACKAGE}+{commit[:12]}"


@pytest.mark.parametrize("text", [
    "$Format:%H$\n",                       # a copy not made by git archive
    "",
    "abc123\n",                            # too short
    "G" * 40 + "\n",
    "0123456789ABCDEF0123456789ABCDEF01234567\n",  # upper case is not what git writes
    "0123456789abcdef0123456789abcdef01234567 extra\n",
    "0123456789abcdef0123456789abcdef01234567" * 2,
    "../../etc/passwd",
])
def test_a_placeholder_or_malformed_file_is_ignored(tmp_path, monkeypatch, text):
    copy = tmp_path / "copy"
    (copy / "server" / "modellab").mkdir(parents=True)
    (copy / "server" / "modellab" / "_archive_commit.txt").write_text(text)
    assert _version(monkeypatch, copy) == PACKAGE


def test_a_written_commit_with_its_newline_is_read(tmp_path, monkeypatch):
    copy = tmp_path / "copy"
    (copy / "server" / "modellab").mkdir(parents=True)
    commit = "0123456789abcdef0123456789abcdef01234567"
    (copy / "server" / "modellab" / "_archive_commit.txt").write_text(commit + "\n")
    assert _version(monkeypatch, copy) == f"{PACKAGE}+0123456789ab"


def test_a_large_or_unreadable_file_is_ignored(tmp_path, monkeypatch):
    copy = tmp_path / "copy"
    (copy / "server" / "modellab").mkdir(parents=True)
    (copy / "server" / "modellab" / "_archive_commit.txt").write_text("0123456789abcdef" * 100_000)
    assert _version(monkeypatch, copy) == PACKAGE
    (copy / "server" / "modellab" / "_archive_commit.txt").unlink()
    (copy / "server" / "modellab" / "_archive_commit.txt").mkdir()
    assert _version(monkeypatch, copy) == PACKAGE


def test_the_container_build_writes_the_commit_it_is_given():
    """`LAB_COMMIT=$(git rev-parse HEAD) docker compose build` carries the commit in."""
    dockerfile = (ROOT / "Dockerfile").read_text().replace("\\\n", " ")
    runtime = dockerfile.rsplit("\nFROM ", 1)[-1]
    assert re.search(r"^ARG LAB_COMMIT=$", runtime, re.MULTILINE)
    assert 'printf \'%s\\n\' "$LAB_COMMIT" > modellab/_archive_commit.txt' in runtime
    assert runtime.index("LAB_COMMIT\" >") < runtime.index("USER modellab")
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text())
    assert compose["services"]["lab"]["build"]["args"]["LAB_COMMIT"] == "${LAB_COMMIT:-}"
    assert "LAB_COMMIT=$(git rev-parse HEAD) docker compose build" in (ROOT / "docs" / "docker.md").read_text()
