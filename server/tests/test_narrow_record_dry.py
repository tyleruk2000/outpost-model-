"""A dry run of the recorded read's path (`narrow/record.py`): items written here, three updates a seed.

It proves the path writes a whole record and that `reduce` keeps no item's text or outcome,
so the one real read cannot be spoilt by a fault after it. No authored item is scored here.
"""

import json

from modellab.narrow import authored, evaluate, examples, record, words

STAND_IN = [
    {"id": "t1", "part": "slip", "query": "my car vattery", "slip": "vattery", "word": "battery", "kind": "first_key"},
    {"id": "t2", "part": "clean_rare", "query": "zzqx flurble"},
    {"id": "t3", "part": "nonsense", "query": "qq zz"},
]


STAND_IN_WORDS = examples.split(words.sample()).train[:3]  # training words, never the test words


def test_the_recorded_path_writes_a_whole_record_and_its_reduction_holds_counts_only(tmp_path, monkeypatch):
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({"candidate": {"name": "tiny-2000"}, "authored_sha256": authored.file_sha256()}),
                      encoding="utf-8")
    monkeypatch.setattr(evaluate, "FROZEN_FILE", frozen)
    listed = words.sample()
    cases = examples.development_cases(listed, examples.split(listed))[:4]
    final = record.run(tmp_path / "data", tmp_path / "out", log=lambda line: None, steps=2,
                       items=lambda: STAND_IN, cases=cases, completion_words=lambda: STAND_IN_WORDS)
    kept = json.loads((tmp_path / "out" / record.FINAL).read_text(encoding="utf-8"))
    assert kept["test"]["per_item"]["t1"]["rule"] == {"vattery": "battery"}
    assert len(json.loads((tmp_path / "out" / record.READS).read_text())["reads"]) == 1
    reduced = record.reduce(final, cases=cases)
    text = json.dumps(reduced)
    assert "per_item" not in text and "my car vattery" not in text and "zzqx" not in text
    assert set(reduced["trained"]) == {"new-0", "new-1", "new-2", "known-0", "known-1", "known-2"}
    assert reduced["verdicts"]["held-new"]["arms"] == ["held-new-0", "held-new-1", "held-new-2"]
    assert reduced["timing"]["arms"].keys() == {"rule", "counted", "held", "free"}
    assert reduced["completion"]["words"] == 3
