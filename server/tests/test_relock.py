"""scripts/relock.py: regenerating a source lock from the files it names."""
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _script():
    spec = importlib.util.spec_from_file_location("relock", ROOT / "scripts" / "relock.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_committed_lock_matches_its_files_and_uses_the_runtime_identity():
    from modellab.fine_tuning.gpt2_assets import digest as gpt2_digest
    from modellab.tuning.chat_lesson_contract import digest

    relock = _script()
    assert relock.main(["--check"]) == 0
    for name in relock.locks(ROOT):
        manifest = json.loads((ROOT / "runtime" / name / "source-hashes.json").read_bytes())
        assert relock.identity(manifest) == digest(manifest) == gpt2_digest(manifest), name


def test_a_changed_member_is_rehashed_in_the_same_format_and_nothing_else_changes(tmp_path):
    relock = _script()
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "a.py").write_text("a = 1\n")
    (tmp_path / "code" / "b.py").write_text("b = 1\n")
    lock = tmp_path / "runtime" / "demo" / "source-hashes.json"
    lock.parent.mkdir(parents=True)
    old = {member: hashlib.sha256((tmp_path / member).read_bytes()).hexdigest() for member in ("code/a.py", "code/b.py")}
    lock.write_text(json.dumps(old, indent=2) + "\n")
    assert relock.main(["--check"], tmp_path) == 0
    (tmp_path / "code" / "b.py").write_text("b = 2\n")
    assert relock.main(["--check"], tmp_path) == 1
    assert json.loads(lock.read_text()) == old  # --check writes nothing
    before, after, changed = relock.relock(tmp_path, "demo", write=True)
    assert changed == ["code/b.py"] and before == relock.identity(old) != after
    assert lock.read_text() == json.dumps({**old, "code/b.py": hashlib.sha256(b"b = 2\n").hexdigest()}, indent=2) + "\n"
    assert relock.main(["--check"], tmp_path) == 0


def test_a_member_outside_the_repository_is_refused(tmp_path):
    relock = _script()
    lock = tmp_path / "runtime" / "demo" / "source-hashes.json"
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"../outside.py": "0" * 64}))
    try:
        relock.relock(tmp_path, "demo", write=False)
    except ValueError as error:
        assert "inside the repository" in str(error)
    else:
        raise AssertionError("a member outside the repository was hashed")
