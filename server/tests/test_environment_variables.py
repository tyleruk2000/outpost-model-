"""docs/environment-variables.md lists every MODELLAB_* variable the code uses (lab-hhq.18)."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _script():
    spec = importlib.util.spec_from_file_location("environment_variables", ROOT / "scripts" / "environment_variables.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_variable_the_code_uses_is_described():
    script = _script()
    described = set(script.VARIABLES) | set(script.TEST_ONLY)
    used = set(script.used_names())
    assert sorted(used - described) == [], (
        "The code uses these MODELLAB_ names but scripts/environment_variables.py does not describe them; "
        "add each to VARIABLES (or TEST_ONLY) from the code that reads it, then run the script")
    assert sorted(described - used) == [], "These are described but no code uses them any more"
    assert not set(script.VARIABLES) & set(script.TEST_ONLY)
    assert {group for group, *_ in script.VARIABLES.values()} <= {name for name, _ in script.GROUPS}


def test_the_reference_is_what_the_script_writes():
    script = _script()
    assert (ROOT / "docs" / "environment-variables.md").read_text(encoding="utf-8") == script.render(), (
        "Run python scripts/environment_variables.py")
