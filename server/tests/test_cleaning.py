"""Cleaning a dataset's text as named steps: each step alone, the funnel of what each
did, and that a dataset asks for none unless the person does."""

import pytest

from modellab.datasets import cleaning
from modellab.datasets.cleaning import Cleaner, CleaningStep
from modellab.datasets.store import load_split, read_dataset


def clean(text: str, *steps: CleaningStep | str) -> tuple[str, dict]:
    cleaner = Cleaner([step if isinstance(step, CleaningStep) else CleaningStep(name=step) for step in steps])
    return cleaner.clean(text), cleaner.funnel()


# ---------------------------------------------------------------- each step alone


def test_nfc_composes_a_letter_and_its_combining_accent():
    assert cleaning.normalise_nfc("café") == "café"
    assert cleaning.normalise_nfc("café") == "café"


def test_control_characters_are_removed_but_tabs_and_line_breaks_kept():
    assert cleaning.remove_control_characters("a\x00b\x1b[0m\tc\r\nd\x7f") == "ab[0m\tc\r\nd"


def test_whitespace_is_collapsed():
    assert cleaning.collapse_whitespace("a  b\t\tc   \r\nd\n\n\n\ne") == "a b c\nd\n\ne"


def test_short_passages_are_found_ignoring_the_white_space_around_them():
    assert cleaning.is_too_short("  hi \n\n", 3)
    assert not cleaning.is_too_short("hello\n\n", 3)


def test_the_script_share_counts_letters_only():
    assert cleaning.script_share("Hello, world! 123", "latin") == 1.0
    assert cleaning.script_share("Привет, world", "latin") == pytest.approx(5 / 11)
    assert cleaning.script_share("Привет", "cyrillic") == 1.0
    assert cleaning.script_share("12 34 !!", "latin") is None


def test_shingles_and_minhash_estimate_how_much_two_passages_share():
    a = "the quick brown fox jumps over the lazy dog by the river bank today"
    b = "the quick brown fox jumps over the lazy dog by the river bank tonight"
    c = "an entirely different sentence about something else that is not at all alike"
    assert cleaning.shingles("one two") == {"one two"}
    assert cleaning.shingles("!!") == set()
    near = cleaning.similarity(cleaning.minhash(cleaning.shingles(a)), cleaning.minhash(cleaning.shingles(b)))
    far = cleaning.similarity(cleaning.minhash(cleaning.shingles(a)), cleaning.minhash(cleaning.shingles(c)))
    assert near > 0.7 and far < 0.2
    assert cleaning.minhash(cleaning.shingles(a)) == cleaning.minhash(cleaning.shingles(a))  # the same in every build


# ---------------------------------------------------------------- the cleaner and its funnel


def test_with_no_steps_the_text_is_returned_unchanged_and_only_counted():
    text = "one\n\ntwo  \n\n\x00three"
    cleaned, funnel = clean(text)
    assert cleaned is text
    assert funnel == {"steps": [], "passages_in": 3, "passages_out": 3}


def test_exact_duplicates_are_dropped_across_documents_and_counted():
    cleaner = Cleaner([CleaningStep(name="exact_duplicates")])
    assert cleaner.clean("Hello there.\n\nA new line.\n\nHello there.\n\n") == "Hello there.\n\nA new line.\n\n"
    assert cleaner.clean("A new line.\n\nOnly here.") == "Only here."
    [step] = cleaner.funnel()["steps"]
    assert (step["passages_in"], step["passages_out"], step["dropped"]) == (5, 3, 2)
    assert step["examples"][0] == {"removed": "Hello there.\n\n"}
    assert step["label"] == "Exact duplicate passages dropped"


def test_min_length_drops_short_passages_with_its_option_recorded():
    cleaned, funnel = clean("ok\n\nThis passage is long enough.\n\n.", CleaningStep(name="min_length", min_chars=10))
    assert cleaned == "This passage is long enough.\n\n"
    assert funnel["steps"][0]["options"] == {"min_chars": 10} and funnel["steps"][0]["dropped"] == 2


def test_near_duplicates_are_dropped_and_different_passages_kept():
    base = "the quick brown fox jumps over the lazy dog by the river bank in the morning light"
    text = f"{base} today\n\n{base} tonight\n\nsomething else entirely, which shares no run of five words"
    cleaned, funnel = clean(text, CleaningStep(name="near_duplicates", threshold=0.7))
    assert cleaned == f"{base} today\n\nsomething else entirely, which shares no run of five words"
    assert funnel["steps"][0]["dropped"] == 1


def test_the_language_filter_drops_passages_in_another_writing_system():
    cleaned, funnel = clean("An English line.\n\nЭто русский текст.\n\n12345", "language")
    assert cleaned == "An English line.\n\n12345"  # no letters at all: not judged, kept
    assert funnel["steps"][0]["examples"] == [{"removed": "Это русский текст.\n\n"}]


def test_steps_run_in_order_and_the_funnel_counts_each():
    text = "Café  au   lait.\n\n\x07Café au lait.\n\nhi"
    cleaned, funnel = clean(text, "nfc", "control_characters", "whitespace", "exact_duplicates", CleaningStep(name="min_length", min_chars=5))
    assert cleaned == "Café au lait.\n\n"
    names = [(step["name"], step["passages_in"], step["passages_out"], step["changed"], step["dropped"]) for step in funnel["steps"]]
    assert names == [
        ("nfc", 3, 3, 2, 0),
        ("control_characters", 3, 3, 1, 0),
        ("whitespace", 3, 3, 1, 0),
        ("exact_duplicates", 3, 2, 0, 1),
        ("min_length", 2, 1, 0, 1),
    ]
    assert funnel["passages_in"] == 3 and funnel["passages_out"] == 1
    assert funnel["steps"][0]["examples"][0] == {"before": "Café  au   lait.\n\n", "after": "Café  au   lait.\n\n"}


# ---------------------------------------------------------------- through a dataset


def post(lab, text: str, cleaning=None):
    body = {"name": "d", "sources": [{"type": "text", "title": "t", "text": text}]}
    if cleaning is not None:
        body["cleaning"] = cleaning
    return lab.client.post("/api/datasets", json=body)


def test_a_dataset_made_with_cleaning_steps_records_the_funnel_and_trains_on_the_cleaned_text(lab):
    text = "A first passage, long enough.\n\nA first passage, long enough.\n\nshort\n\n" * 3 + "The end of it all, at last."
    r = post(lab, text, [{"name": "exact_duplicates"}, {"name": "min_length", "min_chars": 10}])
    assert r.status_code == 200, r.json()
    made = r.json()
    funnel = made["cleaning"]
    assert [step["name"] for step in funnel["steps"]] == ["exact_duplicates", "min_length"]
    assert (funnel["passages_in"], funnel["passages_out"]) == (10, 2)
    assert made["files"][0]["chars"] == len("A first passage, long enough.\n\nThe end of it all, at last.")
    whole = load_split(lab.data_dir, made["id"], "train") + load_split(lab.data_dir, made["id"], "val")
    assert "short" not in whole and whole.count("A first passage") == 1


def test_a_document_cleaned_away_entirely_is_skipped_with_the_reason(lab, tmp_path):
    from test_datasets import make_source

    source = make_source(tmp_path, {"a.txt": "tiny\n\nbits", "b.txt": "A passage that is long enough to stay."})
    body = {"name": "d", "sources": [{"type": "folder", "path": str(source)}], "cleaning": [{"name": "min_length", "min_chars": 10}]}
    made = lab.client.post("/api/datasets", json=body).json()
    assert [entry["path"] for entry in made["files"]] == ["b.txt"]
    assert made["skipped"] == [{"path": "a.txt", "reason": "Cleaning removed every passage of it.", "source": 0}]


def test_a_dataset_asks_for_no_cleaning_unless_the_person_does(lab):
    made = post(lab, "x  y\n\n\n\nx  y").json()
    assert made["cleaning"]["steps"] == []
    assert load_split(lab.data_dir, made["id"], "train") + load_split(lab.data_dir, made["id"], "val") == "x  y\n\n\n\nx  y"


def test_a_step_named_twice_or_unknown_is_refused(lab):
    r = post(lab, "text", [{"name": "nfc"}, {"name": "nfc"}])
    assert r.status_code == 400 and r.json()["error"]["code"] == "cleaning_step_twice"
    assert post(lab, "text", [{"name": "stemming"}]).status_code == 422
    assert post(lab, "text", [{"name": "min_length", "min_chars": 0}]).status_code == 422


def test_a_retried_build_keeps_its_cleaning_steps(lab, monkeypatch):
    from test_datasets import wait_built

    from modellab.datasets import builds

    monkeypatch.setattr(builds, "IN_REQUEST_BYTES", 1)  # built in the background
    real = builds.READ
    calls = []

    def fail_once(manifest, out, progress, **options):
        calls.append(options)
        if len(calls) == 1:
            raise RuntimeError("the first try fails")
        return real(manifest, out, progress, **options)

    monkeypatch.setattr(builds, "READ", fail_once)
    made = post(lab, "same\n\nsame\n\nother", [{"name": "exact_duplicates"}]).json()
    assert wait_built(lab, made["id"]).status == "failed"
    assert lab.client.post(f"/api/datasets/{made['id']}/retry").status_code == 200
    info = wait_built(lab, made["id"])
    assert info.status == "ready" and calls[1]["cleaning"][0]["name"] == "exact_duplicates"
    assert read_dataset(lab.data_dir, made["id"]).cleaning["steps"][0]["dropped"] == 1


def test_invisible_characters_are_removed_but_the_joiners_that_shape_text_kept():
    assert cleaning.remove_invisible_characters("﻿a​b⁠c") == "abc"
    assert cleaning.remove_invisible_characters("👩‍💻 می‌خواهم") == "👩‍💻 می‌خواهم"
    # Control-character removal leaves format characters alone, and takes "next line" (U+0085).
    assert cleaning.remove_control_characters("﻿a\u0085b") == "﻿ab"


def test_an_option_the_step_does_not_use_is_refused(lab):
    with pytest.raises(ValueError):
        CleaningStep(name="nfc", min_chars=5)
    assert CleaningStep(name="min_length", min_chars=5).options() == {"min_chars": 5}
    assert post(lab, "text", [{"name": "whitespace", "threshold": 0.9}]).status_code == 422


def test_a_passage_of_white_space_alone_is_left_to_the_minimum_length_rule():
    cleaner = Cleaner([CleaningStep(name="exact_duplicates"), CleaningStep(name="min_length", min_chars=1)])
    cleaner.clean("Words here.\n\n   \n\n   \n\nMore words.")
    duplicates, short = cleaner.funnel()["steps"]
    assert duplicates["dropped"] == 0 and short["dropped"] == 2  # both, though the same


def test_a_retry_reads_a_request_kept_with_every_option_on_every_step(lab, monkeypatch):
    import json

    from test_datasets import wait_built

    from modellab.datasets import builds

    monkeypatch.setattr(builds, "IN_REQUEST_BYTES", 1)
    monkeypatch.setattr(builds, "READ", lambda manifest, out, progress, **options: (_ for _ in ()).throw(RuntimeError("fails")))
    made = post(lab, "same\n\nsame", [{"name": "exact_duplicates"}]).json()
    assert wait_built(lab, made["id"]).status == "failed"
    request = lab.data_dir / "datasets" / made["id"] / "request.json"
    kept = json.loads(request.read_text())
    names = ["whitespace", "min_length", "exact_duplicates"]
    kept["cleaning"] = [{"name": name, "min_chars": 2, "threshold": 0.8, "script": "latin", "min_share": 0.5} for name in names]
    request.write_text(json.dumps(kept))  # as an earlier version of the lab kept it
    monkeypatch.undo()
    monkeypatch.setattr(builds, "IN_REQUEST_BYTES", 1)
    assert lab.client.post(f"/api/datasets/{made['id']}/retry").status_code == 200
    steps = wait_built(lab, made["id"]).cleaning["steps"]
    assert [step["name"] for step in steps] == names
    assert steps[1]["options"]["min_chars"] == 2


@pytest.mark.parametrize("stored", [
    [{"name": "nfc"}, {}], [{"name": "nfc"}, "whitespace"], [{"name": ["nfc"]}],
    [{"name": "no_such_step"}], {"name": "nfc"}, [{"name": "nfc", "mystery": True}], None,
])
def test_invalid_saved_cleaning_refuses_retry_before_starting(lab, monkeypatch, stored):
    import json

    from modellab.datasets import builds
    from test_datasets import wait_built

    monkeypatch.setattr(builds, "IN_REQUEST_BYTES", 1)

    def fail(*args, **kwargs):
        raise RuntimeError("failed first build")

    monkeypatch.setattr(builds, "READ", fail)
    made = post(lab, "training text", [{"name": "nfc"}]).json()
    assert wait_built(lab, made["id"]).status == "failed"
    request = lab.data_dir / "datasets" / made["id"] / "request.json"
    kept = json.loads(request.read_text())
    request.write_text(json.dumps({**kept, "cleaning": stored}))
    attempts = []
    start_build = builds._start

    def observed_start(*args):
        attempts.append(args[1].id)
        return start_build(*args)

    monkeypatch.setattr(builds, "_start", observed_start)
    response = lab.client.post(f"/api/datasets/{made['id']}/retry")
    assert response.status_code == 409 and response.json()["error"]["code"] == "dataset_not_retryable"
    assert "cleaning" in response.json()["error"]["message"].lower()
    assert attempts == []
    assert read_dataset(lab.data_dir, made["id"]).status == "failed"
