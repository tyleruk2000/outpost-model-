"""The narrow lesson's one real measurement of its prompted reference arm (lab-6t3, phase 5), checked from its rows.

`fixtures/narrow/reference.json` keeps every call's reply text, offer and times for both
models on 441 development slips, from a lab of its own on 29 December 2026 (all 444 were sent;
the 2 whose string is also an authored slip, and later the 1 that is a word of a nonsense string
the read scores, were taken out of the record unread, and the code now leaves all 3 out where
the development cases are made; `amendment.json`). This test checks that the rows are
the development slips the lab makes by code, in order, and nothing else; that each row's offer and what it "said" follow from its
reply text by the module's own reading; that the settings are the fixed prompt's; and that
the page's copy (`web/src/features/narrow/narrowReference.json`) is `reference.reduce` of the
record, so every figure the page and the guide show is worked out again from the rows.

**Float bound.** A recomputed float is compared within REL = 1e-12 relative (ABS = 1e-15 near
zero), never exactly. The figures are made by the same operations in the same order; a
platform may round only its maths library differently (`sqrt`, `exp`, `lgamma`, each within a
few units in the last place, about 4.4e-16 relative), and the exact test sums at most 445 terms
(n = 441 slips), so the error is below 445 × 4.4e-16 ≈ 2.0e-13 < 1e-12.

Without `MODELLAB_WRITE_NARROW_REFERENCE=1` the page's file must equal the reduction; with it
the file is written again:

    cd server && MODELLAB_WRITE_NARROW_REFERENCE=1 uv run --offline pytest tests/test_narrow_reference_record.py -q -n0
"""

import json
import math
import os
from pathlib import Path

import pytest

from modellab.narrow import authored, examples, reference
from modellab.narrow.words import sample

RECORD = Path(__file__).parent / "fixtures" / "narrow" / "reference.json"
PAGE = Path(__file__).parents[2] / "web" / "src" / "features" / "narrow" / "narrowReference.json"
REL, ABS = 1e-12, 1e-15


def same(made, kept, where=""):
    if isinstance(made, dict):
        assert set(made) == set(kept), where
        for key in made:
            same(made[key], kept[key], f"{where}.{key}")
    elif isinstance(made, (list, tuple)):
        assert len(made) == len(kept), where
        for index, (a, b) in enumerate(zip(made, kept)):
            same(a, b, f"{where}[{index}]")
    elif isinstance(made, float) or isinstance(kept, float):
        assert math.isclose(made, kept, rel_tol=REL, abs_tol=ABS), (where, made, kept)
    else:
        assert made == kept, (where, made, kept)


@pytest.fixture(scope="module")
def record() -> dict:
    return json.loads(RECORD.read_text(encoding="utf-8"))


def test_the_rows_are_the_development_slips_in_order_and_nothing_else(record):
    listed = sample()
    protected = set(authored.protected_slips()) | set(authored.queries()) | authored.held_out_words()
    cases = examples.development_cases(listed, examples.split(listed))
    assert sum(case.slip in protected for case in cases) == 0  # counted, never printed
    assert set(record["runs"]) == set(reference.MODELS)
    for model, run in record["runs"].items():
        assert run["state"] == "complete" and run["of"] == len(cases) == 441, model
        assert [(r["id"], r["slip"], r["word"], r["kind"]) for r in run["rows"]] == \
               [(c.id, c.slip, c.word, c.kind) for c in cases], model
        assert [w["slip"] for w in run["warm_up"]] == [c.slip for c in cases[:reference.WARM_UP]]
        sent = {r["slip"] for r in run["rows"]} | {w["slip"] for w in run["warm_up"]}
        assert sum(typed in protected for typed in sent) == 0, model  # counted, so a failure never prints an authored string


def test_each_offer_follows_from_its_reply_text(record):
    for model, run in record["runs"].items():
        for row in run["rows"]:
            assert len(row["said_text"]) < reference.MAX_SAID, row["id"]  # kept whole, so read again exactly
            offer, readable = reference.read_offer(row["said_text"])
            assert (offer, readable) == (row["offer"], row["readable"]), (model, row["id"])
            said = ("unreadable" if not readable else "nothing" if offer is None
                    else "right word" if offer == row["word"] else "another word")
            assert said == row["said"], (model, row["id"])


def test_the_settings_are_the_fixed_prompts(record):
    assert record["prompt"] == {"text": reference.PROMPT, "sha256": reference.prompt_sha256()}
    for model, run in record["runs"].items():
        assert run["settings"] == {"prompt_sha256": reference.prompt_sha256(), "temperature": 0, "seed": 0,
                                   "num_predict": reference.NUM_PREDICT, "think": False,
                                   "format": "JSON, one field: word", "cases": 441, "warm_up": reference.WARM_UP,
                                   "given_word_list": False}, model
        assert run["conditions"]["address"] == "http://127.0.0.1:11434"
        assert run["conditions"]["digest"] in {m["digest"] for m in record["listed"]["usable"]}
    assert record["listed"]["local_only_attested"] is True


def test_the_pages_copy_is_the_reduction_of_the_record(record):
    made = reference.reduce(record, sample())
    if os.environ.get("MODELLAB_WRITE_NARROW_REFERENCE") == "1":
        PAGE.write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    same(made, json.loads(PAGE.read_text(encoding="utf-8")))
