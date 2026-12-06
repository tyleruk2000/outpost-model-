"""Outpost's patterns run with JavaScript's meaning, construct by construct.

judge.ts runs ``says`` and ``mustNotSay`` as ``new RegExp(source, "i")`` and each
``holds`` with its own flags (none in Outpost's file, so case matters). JavaScript's
``\\s`` is Unicode whitespace even without the ``u`` flag, while ``\\d``, ``\\w`` and
``\\b`` are ASCII-only. Each expected answer below is what Node gives for the same
pattern and text."""

import subprocess

import pytest

from modellab.outpost_chat.outpost_eval import Untranslatable, is_refusal, js_regex, judge, read_questions
from outpost_chat_fakes import FIXTURES

CHECKOUT = FIXTURES / "outpost_chat" / "outpost"


def search(source, text, flags=""):
    return js_regex(source, flags).search(text) is not None


@pytest.mark.parametrize("source, text, flags, expected", [
    # Literal text, with and without "i"
    ("england", "ENGLAND won", "i", True),
    ("england", "ENGLAND won", "", False),
    ("s", "ſ", "i", False),            # long s does not fold to s without the u flag
    ("k", "K", "i", False),            # nor the Kelvin sign to k
    ("°C|degrees", "180 °c", "i", True),
    ("½|0\\.5", "½ a cup", "", True),
    ("0\\.5", "005", "", False),
    # \s is Unicode whitespace in JavaScript; \d, \w and \b are ASCII
    ("one\\s+minute", "one minute", "i", True),
    ("one\\s+minute", "one minute", "i", True),
    ("one\\s+minute", "one﻿minute", "i", True),
    ("one\\s+minute", "one\x1cminute", "i", False),
    ("one\\s+minute", "one\x85minute", "i", False),
    ("\\d", "٣", "", False),
    ("\\bcaf\\b", "café", "", True),
    ("\\b400\\s*mm\\b", "400mm", "", True),
    ("\\b400\\s*mm\\b", "1400 mm", "", False),
    ("\\B", "ab", "", True),
    # Classes, groups, alternation and quantifiers as Outpost's file uses them
    ("\\b(six|6)\\b[^.]*sugar", "6 spoons of SUGAR", "i", True),
    ("\\b(six|6)\\b[^.]*sugar", "6 spoons. Then sugar", "i", False),
    ("19[:.]30|7[:.]30", "at 7.30 pm", "", True),
    ("\\b1(\\.0)?\\s*(and|to|-|–|—)\\s*1\\.5\\s*bar\\b", "1 – 1.5 bar", "i", True),
    ("\\b(five|5)\\s*(metres|m\\b)", "5m away", "i", True),
    ("(once|every|each)\\s+(a\\s+)?year", "Once a YEAR", "i", True),
    ("inch(es)?", "INCHES", "i", True),
    ("x{2,3}", "axxb", "", True),
    ("[a-c]+", "BBB", "i", True),
    # The dot and the ends of the text
    ("a.b", "a b", "", False),
    ("a.b", "a\rb", "", False),
    ("a.b", "a b", "", True),
    ("x$", "x\n", "", False),
    ("^x", "yx", "", False),
    # Without u, JavaScript matches UTF-16 units: an emoji is two, for ".", negated classes and literals
    ("a.b", "a😀b", "", False),
    ("a..b", "a😀b", "", True),
    ("a[^x]b", "a😀b", "", False),
    ("a[^x][^x]b", "a😀b", "", True),
    ("a\\Sb", "a😀b", "", False),
    ("a\\S\\Sb", "a😀b", "", True),
    ("a\\Wb", "a😀b", "", False),
    ("😀+", "😀😀", "", True),
    ("^😀{2}$", "😀😀", "", False),
    ("^😀{2}$", "😀\udE00", "", True),
])
def test_patterns_mean_what_they_mean_in_javascript(source, text, flags, expected):
    assert search(source, text, flags) is expected


@pytest.mark.parametrize("source, flags", [
    ("(a)\\1", ""), ("(?<=a)b", ""), ("(?=a)", ""), ("(?<n>a)", ""), ("\\p{L}", ""), ("\\u00e9", ""),
    ("\\x41", ""), ("[^]", ""), ("[]", ""), ("a", "g"), ("a", "u"), ("a", "m"), ("é", "i"), ("[à-ÿ]", "i"),
    ("[\\W]", ""), ("a{", ""), ("\\cA", ""),
])
def test_constructs_the_lab_does_not_translate_are_refused_by_name(source, flags):
    with pytest.raises(Untranslatable) as refused:
        js_regex(source, flags)
    assert str(refused.value)


def test_holds_is_case_sensitive_as_in_outposts_judge():
    found = read_questions(CHECKOUT)
    clearance = next(q for q in found["questions"] if q["id"] == "stove-clearance")
    quote = [{"marker": 1, "document": "stove", "heading": "Clearances and hearth", "quote": "Keep 400 MM clear"}]
    judged = judge(clearance, {"outcome": "answered", "text": "400 mm [1].", "given": quote, "cut_short": False, "failure": None})
    assert judged["retrieved"] is False
    quote[0]["quote"] = "Keep 400 mm clear"
    judged = judge(clearance, {"outcome": "answered", "text": "400 MM [1].", "given": quote, "cut_short": False, "failure": None})
    assert judged["retrieved"] is True and judged["verdict"] == "correct"


def test_a_refusal_with_unicode_spaces_is_read_as_javascript_reads_it():
    assert is_refusal("answered", "The sources do not answer this.")


@pytest.mark.parametrize("text, expected", [
    ("🙂" * 125 + " does not answer", False),   # 266 UTF-16 units: the cut at 260 ends inside "not"
    ("🙂" * 122 + " does not answer", True),    # exactly 260 units
    ("🙂" * 121 + " does not answer", True),
    ("é" * 244 + " does not answer", True),     # é is one unit
    ("\ufeff" * 250 + " does not answer", True),  # trim() removes the byte order mark
    ("\x1c" * 250 + " does not answer", False),   # but not U+001C, which Python's strip() removes
])
def test_a_refusal_is_read_in_the_first_260_utf16_units_after_javascripts_trim(text, expected):
    """Each expected answer is Node's ``REFUSAL.test(text.trim().slice(0, 260))``."""
    assert is_refusal("answered", text) is expected


def test_a_question_with_an_untranslatable_pattern_is_not_graded_and_says_why():
    question = {"id": "x", "question": "q", "answered_by": None, "says": [], "must_not_say": [{"regex": "(a)\\1", "flags": ""}]}
    with pytest.raises(Untranslatable) as refused:
        judge(question, {"outcome": "answered", "text": "aa", "given": [], "cut_short": False, "failure": None})
    assert "back-reference" in str(refused.value)


def test_the_reader_records_outposts_commit_and_whether_its_tree_was_clean(tmp_path):
    repo = tmp_path / "outpost"
    (repo / "apps/server/test/eval").mkdir(parents=True)
    for name in ("questions.ts", "library.ts"):
        (repo / "apps/server/test/eval" / name).write_bytes((CHECKOUT / "apps/server/test/eval" / name).read_bytes())
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    index = (repo / ".git" / "index").read_bytes()
    clean = read_questions(repo)["git"]
    assert clean == {"commit": head, "clean": True, "eval_files_changed": False, "error": None}
    assert (repo / ".git" / "index").read_bytes() == index  # nothing written there
    (repo / "notes.txt").write_text("x")
    assert read_questions(repo)["git"]["clean"] is False
    (repo / "apps/server/test/eval/library.ts").write_text("changed")
    dirty = read_questions(repo)["git"]
    assert dirty["eval_files_changed"] is True


def test_a_folder_inside_another_repository_reports_no_commit(tmp_path):
    # The lab's test copy of Outpost's files sits inside the lab's own repository.
    found = read_questions(CHECKOUT)["git"]
    assert found["commit"] is None and found["clean"] is None
    assert found["error"] == "The Outpost folder is not a git repository of its own."
