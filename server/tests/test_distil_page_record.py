"""The recorded result the distillation screen leads with (phase 4, lab-asr.4), written from phase 3's record.

`web/src/features/distil/distilRecorded.json` is what the page bundles and shows as
recorded (date, model, digest, "not this computer's run"): the one read of the authored
test split on 28 December 2026, reduced from `fixtures/distil/students/` (`final.json`,
`frozen.json`, `test_reads.json`, `development.json`) by the same reduction as the web
fixture's `recorded` key, with the per-label and per-tag counts, what the median student
copied (counts only), what was lost outside the task, the trade, the development
candidates the setting was chosen from, and the share of test words never seen in
training. It holds **no test query's text and no per-query outcome**: a person who has
not scored their own student sees only counts.

Without `MODELLAB_WRITE_DISTIL_RECORDED=1` it is made again and compared with the saved
file; with it the file is written:

    cd server && MODELLAB_WRITE_DISTIL_RECORDED=1 uv run --offline pytest tests/test_distil_page_record.py -q -n0
"""

import json
import os
from pathlib import Path

import distil_world as world
from modellab.distil import rule, task
from test_distil_fixture import _recorded

REPO = Path(__file__).resolve().parents[2]
RECORDED = REPO / "web" / "src" / "features" / "distil" / "distilRecorded.json"
STUDENTS = world.HERE / "students"
SHOWN = ("teacher", "rule", "word-counts-hard", "gpt-hard-seed-1")


def _load(name: str) -> dict:
    return json.loads((STUDENTS / name).read_text(encoding="utf-8"))


def _counts(rate: dict) -> dict:
    return {key: rate[key] for key in ("k", "n", "low", "high", "shown", "reason", "method")}


def _unseen(texts: list[str], vocabulary: set[str]) -> dict:
    words = [word for text in texts for word in rule.words(text)]
    return {"unseen": sum(word not in vocabulary for word in words), "words": len(words)}


def make() -> dict:
    final, development = _load("final.json"), _load("development.json")
    recorded = _recorded()
    rows = world.recorded_rows()
    vocabulary = {word for row in rows if row["split"] == "train" for word in rule.words(row["text"])}
    median = f"gpt-hard-seed-{final['comparisons']['median_hard_seed']}"
    copied = {key: final["models"][median]["copied"][key] for key in
              ("teacher_errors", "same_wrong_label", "other_wrong_label", "right", "both_wrong",
               "expected_same_if_even")}
    lost = {}
    for key in ("teacher", "word-counts-hard", "gpt-hard-seed-0", "gpt-hard-seed-1", "gpt-hard-seed-2",
                "gpt-soft-seed-0"):
        lost[key] = {kind: {"other": _counts(value["other"]), "mean_top_probability": value["mean_top_probability"]}
                     for kind, value in final["lost"][key].items()}
    trade = final["trade"]
    return {
        **{key: value for key, value in recorded.items() if key != "source"},
        "about": "The lesson's recorded result: the one read of the authored test split, on the owner's Mac on 28 "
                 "December 2026. Counts only: no test query and no answer to one is in this file.",
        "per_label": {key: {label: _counts(value) for label, value in final["models"][key]["test"]["by_label"].items()}
                      for key in SHOWN},
        "per_tag": {key: {tag: _counts(value) for tag, value in final["models"][key]["test"]["by_tag"].items()}
                    for key in SHOWN},
        "copied": {"model": median, **copied},
        "lost": lost,
        "trade": {"gpt": {key: trade["gpt"][key] for key in ("parameters", "bytes_as_32_bit", "processor")}
                  | {"ms": trade["gpt"]["time"]["ms"], "threads": trade["gpt"]["time"]["threads"],
                     "load_before": trade["gpt"]["time"]["load_before"], "load_after": trade["gpt"]["time"]["load_after"]},
                  "word_counts": {"vocabulary": trade["word_counts"]["vocabulary"],
                                  "numbers": trade["word_counts"]["numbers"], "ms": trade["word_counts"]["time"]["ms"]},
                  "teacher": {"parameters": final["teacher_before"]["parameter_count"],
                              "quantization": final["teacher_before"]["quantization_level"],
                              "memory": final["teacher_after"]["memory"], **trade["teacher"]["time"]}},
        "conditions": final["conditions"],
        "words": {"test": _unseen([item.query for item in task.load_authored().test], vocabulary),
                  "held": _unseen([row["text"] for row in rows if row["split"] == "held"], vocabulary),
                  "how": "words split as the keyword rule splits them, counted per occurrence, against every word of "
                         "the 1,067 training lines"},
        "set": {"id": world.summary()["set_id"], "stages": world.summary()["stages"],
                "leakage": world.summary()["leakage"], "counts": world.summary()["counts"],
                "generation_seconds": world.summary()["timing"]["generation_seconds"],
                "labelling_seconds": world.summary()["timing"]["labelling_seconds"],
                "protect_three_gram_threshold": world.summary()["protect_three_gram_threshold"],
                "source": "server/tests/fixtures/distil/recorded_set/summary.json (the funnel run again at the "
                          "protect threshold 0.6, no model call)"},
        "development": {"rule": development["rule"], "chosen": development["chosen"],
                        "candidates": [{"name": candidate["candidate"]["name"],
                                        "dev_right": candidate["final_dev_right"],
                                        "median_dev_right": candidate["median_dev_right"], "dev_n": candidate["dev_n"],
                                        "held_right": [run["curve"][-1]["held_right"] for run in candidate["runs"]],
                                        "held_n": candidate["held_n"],
                                        "seconds": [run["seconds"] for run in candidate["runs"]],
                                        "threads": candidate["threads"]}
                                       for candidate in development["candidates"]]},
        "source": "server/tests/fixtures/distil/students/ (final.json, frozen.json, test_reads.json, development.json), "
                  "reduced by server/tests/test_distil_page_record.py",
    }


def test_the_page_record_is_made_from_phase_3s_record_and_matches_the_saved_file():
    made = make()
    text = json.dumps(made, ensure_ascii=False, indent=1) + "\n"
    if os.environ.get("MODELLAB_WRITE_DISTIL_RECORDED") == "1":
        RECORDED.write_text(text, encoding="utf-8")
    assert json.loads(RECORDED.read_text(encoding="utf-8")) == json.loads(text)


def test_the_page_record_holds_no_test_query_and_no_per_query_answer():
    text = RECORDED.read_text(encoding="utf-8").lower()
    for item in task.load_authored().test:
        assert f'"{item.query}"' not in text, item.id
        assert f'"{item.id}"' not in text, item.id
    assert '"answers"' not in text and '"items"' not in text


def test_the_page_record_says_what_was_measured():
    saved = json.loads(RECORDED.read_text(encoding="utf-8"))
    right = {model["id"]: model["test"]["k"] for model in saved["models"]}
    assert right["teacher"] == 175 and right["rule"] == 93 and right["word-counts-hard"] == 126
    assert [right[f"gpt-hard-seed-{seed}"] for seed in (0, 1, 2)] == [61, 66, 74] and right["gpt-untrained"] == 32
    held = {model["id"]: model["teacher_written"]["k"] for model in saved["models"] if model["teacher_written"]}
    assert [held[f"gpt-hard-seed-{seed}"] for seed in (0, 1, 2)] == [75, 76, 79] and saved["held_rows"] == 117
    test, kept = saved["words"]["test"], saved["words"]["held"]
    assert round(100 * test["unseen"] / test["words"]) == 28 and round(1000 * kept["unseen"] / kept["words"]) == 46
    assert saved["copied"]["same_wrong_label"] == 8 and saved["development"]["chosen"] == "small-1000-dropout-0.2"
    assert saved["reads"] == 1 and saved["teacher"]["digest"].startswith("8f68893c")
