"""`scripts/server-tests-py313.sh` (lab-2d8): the optional local run of the server suite under
Python 3.13, GitHub's version. It must keep its environment outside the repository, never
rewrite the lock file, and download no interpreter. Only its refusals are run here; running
the suite itself would nest one suite inside another."""

import os
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "server-tests-py313.sh"


def test_the_script_is_executable_and_keeps_the_lock_and_the_repositorys_environment():
    assert SCRIPT.stat().st_mode & stat.S_IXUSR
    text = SCRIPT.read_text()
    assert "uv sync --locked --python 3.13 --no-python-downloads" in text
    assert "uv run --locked --no-sync --python 3.13 --no-python-downloads pytest" in text
    assert 'UV_PROJECT_ENVIRONMENT="$env_dir"' in text


def test_an_environment_inside_the_repository_is_refused(tmp_path):
    result = subprocess.run(["bash", str(SCRIPT), "--collect-only"], capture_output=True, text=True, timeout=60,
                            env={**os.environ, "XDG_CACHE_HOME": str(ROOT / "server")})
    assert result.returncode == 2
    assert "outside the repository" in result.stderr
    assert not (ROOT / "server" / "modellab" / "server-py313").exists()


def test_the_command_is_named_where_the_gates_are():
    for name in ("AGENTS.md", "CONTRIBUTING.md"):
        assert "scripts/server-tests-py313.sh" in (ROOT / name).read_text(), name
