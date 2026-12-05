"""Every Train setting the server defines is explained in the web's controls registry.

The web keeps one explanation per control in `web/src/content/controls/` (lab-3uy). The
Train form draws its fields from each model kind's `settings()`, so the web's own drift
test cannot see them; this test can. It reads `registry.json`, the copy of the registry
the web test keeps up to date, and `pending.json`, the list of controls still waiting
for an explanation, and fails when:

- a field of any model kind has neither an entry (`train.<kind>.<name>`) nor a place
  on the pending list;
- a pending field is no longer a field, or now has an entry (the list only shrinks);
- an entry names a field the kind does not have;
- an entry's label, default or limits disagree with the server's field.
"""

import json
import math
import re
from pathlib import Path

from modellab.kinds import registry

CONTROLS = Path(__file__).resolve().parents[2] / "web/src/content/controls"


def _builtin_kinds() -> list:
    """The kinds the app registers when it starts, without any a test has added."""
    saved = dict(registry._kinds)
    try:
        registry._kinds.clear()
        registry.register_builtin()
        return registry.all()
    finally:
        registry._kinds.clear()
        registry._kinds.update(saved)


def _load(name: str) -> dict:
    return json.loads((CONTROLS / name).read_text(encoding="utf-8"))


def _fields() -> dict[str, dict]:
    """Every server-defined Train field, by its registry id."""
    return {
        f"train.{kind.id}.{field['name']}": field
        for kind in _builtin_kinds()
        for field in kind.settings()["fields"]
    }


def _number(value: float) -> str:
    """A limit as the registry writes it: 1,024, 0.5, 0.00001."""
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:f}".rstrip("0").rstrip(".")


def test_every_server_field_is_explained_or_pending():
    fields = _fields()
    assert any(name.startswith("train.gpt.") for name in fields), "no GPT fields found; has the kind moved?"
    explained = _load("registry.json")["controls"]
    pending = set(_load("pending.json")["serverFields"])
    missing = sorted(name for name in fields if name not in explained and name not in pending)
    assert missing == [], "add a registry entry, web/src/content/controls/README.md"
    stale = sorted(name for name in pending if name not in fields or name in explained)
    assert stale == [], "remove these from serverFields in pending.json"


def test_every_train_field_entry_names_a_real_field():
    kinds = {kind.id for kind in _builtin_kinds()}
    fields = _fields()
    explained = _load("registry.json")["controls"]
    unknown = sorted(name for name in explained
                     if name.split(".")[0] == "train" and name.split(".")[1] in kinds and name not in fields)
    assert unknown == []


def test_entries_agree_with_the_server_fields():
    fields = _fields()
    explained = _load("registry.json")["controls"]
    problems = []
    for name, entry in explained.items():
        field = fields.get(name)
        if field is None:
            continue
        if entry["label"] != field["label"]:
            problems.append(f"{name}: label {entry['label']!r}, the server says {field['label']!r}")
        if field["type"] in ("int", "float", "integer", "number"):
            first = entry["defaultValue"].split()[0].replace(",", "")
            if not math.isclose(float(first), float(field["default"])):
                problems.append(f"{name}: default {entry['defaultValue']!r}, the server says {field['default']!r}")
            for limit in (field["min"], field["max"]):
                written = re.escape(_number(limit))
                if limit is not None and not re.search(rf"(?<![\d.,]){written}(?![\d.,]*\d)", entry["range"]):
                    problems.append(f"{name}: range {entry['range']!r} does not give the limit {_number(limit)}")
        if field["type"] == "choice" and "choices" in entry:
            listed = " ".join(label for label, _ in entry["choices"]).lower()
            unnamed = [choice for choice in field.get("choices", []) if choice not in listed]
            if name.endswith(".token_read_mode"):
                unnamed = []  # the form names these "Automatic" and "Read token windows from disk"
            if unnamed:
                problems.append(f"{name}: no choice for {unnamed}")
    assert problems == []


def test_the_preset_entry_gives_the_servers_preset_values():
    gpt = next(kind for kind in _builtin_kinds() if kind.id == "gpt").settings()["presets"]
    entry = _load("registry.json")["controls"]["train.screen.preset"]
    choices = {label.lower(): text for label, text in entry["choices"]}
    for name, preset in gpt.items():
        text = choices[name]
        expected = (f"{preset['n_layer']} layers, {preset['n_head']} heads, width {preset['n_embd']}, "
                    f"context {preset['block_size']}, learning rate {_number(preset['learning_rate'])}")
        assert expected in text, f"{name}: {text!r} should say {expected!r}"
