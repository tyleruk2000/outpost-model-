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
    # Offline unless asked: the 3.13 packages are downloaded only with --install.
    assert "uv sync --locked --offline --python 3.13 --no-python-downloads" in text
    assert "uv run --locked --offline --no-sync --python 3.13 --no-python-downloads pytest" in text
    assert text.count("uv sync --locked --python 3.13 --no-python-downloads") == 1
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


def test_without_python_313_it_refuses_clearly(tmp_path):
    uv = subprocess.run(["sh", "-c", "command -v uv"], capture_output=True, text=True).stdout.strip()
    if not uv:
        import pytest
        pytest.skip("uv is not on this computer's PATH")
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "uv").symlink_to(uv)
    env = {"HOME": str(tmp_path), "PATH": f"{tools}:/usr/bin:/bin", "UV_PYTHON_INSTALL_DIR": str(tmp_path / "none"),
           "XDG_CACHE_HOME": str(tmp_path / "cache")}
    if subprocess.run(["uv", "python", "find", "--no-python-downloads", "3.13"], env=env,
                      capture_output=True).returncode == 0:
        import pytest
        pytest.skip("this computer has Python 3.13 in /usr/bin or /bin, so it cannot be hidden")
    result = subprocess.run(["bash", str(SCRIPT), "--collect-only"], capture_output=True, text=True, timeout=60,
                            env=env)
    assert result.returncode == 2
    assert "Python 3.13 is not installed" in result.stderr
    assert not (tmp_path / "cache" / "modellab").exists()
