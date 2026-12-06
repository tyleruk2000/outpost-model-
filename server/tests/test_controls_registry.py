"""Every Train setting the server defines is explained in the web's controls registry.

The web keeps one explanation per control in `web/src/content/controls/` (lab-3uy). The
Train form draws its fields from each model kind's `settings()`, so the web's own drift
test cannot see them; this test can. It reads every `registry/<feature>.json`, the
copies of each feature's entries the web test keeps up to date, and fails when:

- a field of any model kind has no entry (`train.<kind>.<name>`);
- an entry named like a field (`train.<kind>.<name>`) names a field the kind does not
  have, unless the web links it by a literal id (a control of the web form itself,
  listed in the copy's `literal`);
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


def _explained() -> dict:
    """Every entry, from each feature's generated copy (one file per feature, so that
    agents working on different features never write the same file)."""
    entries = {}
    for path in sorted((CONTROLS / "registry").glob("*.json")):
        entries.update(json.loads(path.read_text(encoding="utf-8"))["controls"])
    return entries


def _literal() -> set[str]:
    """Ids named like a server field that the web links by a literal id: form controls."""
    return {
        name
        for path in sorted((CONTROLS / "registry").glob("*.json"))
        for name in json.loads(path.read_text(encoding="utf-8")).get("literal", [])
    }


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


def test_every_server_field_is_explained():
    fields = _fields()
    assert any(name.startswith("train.gpt.") for name in fields), "no GPT fields found; has the kind moved?"
    explained = _explained()
    missing = sorted(name for name in fields if name not in explained)
    assert missing == [], "add a registry entry, web/src/content/controls/README.md"


def test_every_train_field_entry_names_a_real_field():
    kinds = {kind.id for kind in _builtin_kinds()}
    fields = _fields()
    explained = _explained()
    literal = _literal()
    unknown = sorted(name for name in explained
                     if name.split(".")[0] == "train" and name.split(".")[1] in kinds and name not in fields and name not in literal)
    assert unknown == []


def test_entries_agree_with_the_server_fields():
    fields = _fields()
    explained = _explained()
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
    entry = _explained()["train.screen.preset"]
    choices = {label.lower(): text for label, text in entry["choices"]}
    for name, preset in gpt.items():
        text = choices[name]
        expected = (f"{preset['n_layer']} layers, {preset['n_head']} heads, width {preset['n_embd']}, "
                    f"context {preset['block_size']}, learning rate {_number(preset['learning_rate'])}")
        assert expected in text, f"{name}: {text!r} should say {expected!r}"


# Every registry entry for a generation setting, and the limits its range must give
# (`server/modellab/generation_limits.py`, lab-hhq.14).
def _generation_entries() -> dict:
    from modellab import generation_limits as g

    return {
        "components.generation.temperature": g.GPT_LIMITS.temperature,
        "components.generation.top_k": g.GPT_LIMITS.top_k,
        "components.generation.max_new_tokens": g.GPT_LIMITS.max_new_tokens,
        "components.generation.seed": g.GPT_LIMITS.seed,
        "explore.odds.temperature_value": g.GPT_LIMITS.temperature,
        "explore.odds.top_k": g.GPT_LIMITS.top_k,
        "explore.race.length": g.GPT_LIMITS.max_new_tokens,
        "ngram.draw.temperature": g.NGRAM_LIMITS.temperature,
        "ngram.draw.top_k": g.NGRAM_LIMITS.top_k,
        "ngram.draw.seed": g.NGRAM_LIMITS.seed,
        "ngram.draw.new_tokens": g.NGRAM_LIMITS.max_new_tokens,
        "knowledge.input.temperature": g.KNOWLEDGE_LIMITS.temperature,
        "knowledge.input.top_k": g.KNOWLEDGE_LIMITS.top_k,
        "knowledge.input.seed": g.KNOWLEDGE_LIMITS.seed,
        # The budget's range names each answer model's own maximum.
        "knowledge.input.budget": [g.Limit(1, g.KNOWLEDGE_NATIVE_NEW_TOKENS, None), g.OLLAMA_LIMITS.max_new_tokens],
        "knowledge.input.num_ctx": g.OLLAMA_CONTEXT,
        "microscope.generate.temperature": g.MICROSCOPE_SAMPLE_LIMITS.temperature,
        "microscope.generate.top_k": g.MICROSCOPE_SAMPLE_LIMITS.top_k,
        "microscope.generate.seed": g.MICROSCOPE_SAMPLE_LIMITS.seed,
        "microscope.generate.steps": g.MICROSCOPE_SAMPLE_LIMITS.max_new_tokens,
    }


def test_generation_entries_give_the_servers_limits():
    """A registry range is prose; this fails when it no longer gives the server's limit."""
    explained = _explained()
    problems = []
    for name, limits in _generation_entries().items():
        entry = explained.get(name)
        if entry is None:
            problems.append(f"{name}: no entry")
            continue
        text = entry["range"].replace("\u2212", "-")  # a minus sign, as the prose writes it
        bounds = [bound for limit in (limits if isinstance(limits, list) else [limits]) for bound in (limit.minimum, limit.maximum)]
        for value in bounds:
            if value is None:
                continue
            written = re.escape(_number(value))
            if not re.search(rf"(?<![\d.,]){written}(?![\d.,]*\d)", text):
                problems.append(f"{name}: range {entry['range']!r} does not give the limit {_number(value)}")
    assert problems == []
