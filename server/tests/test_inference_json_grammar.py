"""The inference lesson's JSON recogniser (`modellab/inference/json_grammar.py`), phase 3.

The recogniser is checked character by character: every prefix of a valid document is
accepted as a prefix and only the whole as complete, an invalid text is refused at its
first bad character, and on generated documents it agrees with Python's own `json`
both ways (what it calls complete, `json` reads as an object; what `json` reads as an
object in the recogniser's spacing and depth, it accepts).
"""

import json
import random
import re
from collections import deque

import pytest

from modellab.inference import json_grammar as jg

# The characters the character-level searches below try: printable ASCII, which is
# everything either grammar can write (both refuse anything else outside strings).
PRINTABLE = [chr(code) for code in range(0x20, 0x7F)]


def run(grammar, text):
    return jg.run(grammar, text)


def accepts(grammar, text) -> bool:
    state, refused_at = run(grammar, text)
    return refused_at is None and grammar.complete(state)


def refused_at(grammar, text) -> int | None:
    return run(grammar, text)[1]


def assert_document(grammar, text):
    """Every proper prefix is a live, unfinished state; the whole text is complete."""
    state = grammar.start()
    for index, character in enumerate(text):
        assert not grammar.complete(state), f"{text!r} complete too early, before {index}"
        state = grammar.feed(state, character)
        assert state is not jg.DEAD, f"{text!r} refused at {index} ({character!r})"
    assert grammar.complete(state), f"{text!r} not complete"


# Generated documents, made by `json.dumps` from a seeded generator


STRING_PIECES = ["a", "Z", "name", " ", "q\"uote", "back\\slash", "tab\t", "line\n", "é", "日本", "😀", "\x01",
                 "/", "\x7f", "{[,:]}", "true", ""]


def _text(rng: random.Random) -> str:
    return "".join(rng.choice(STRING_PIECES) for _ in range(rng.randint(0, 3)))


def _number(rng: random.Random):
    return rng.choice([
        0, -0, 7, -12, 123456789012, rng.randint(-10**6, 10**6), 0.5, -2.25, 1e-7, 3.5e21, -1e100, 1.0,
        rng.uniform(-1000, 1000),
    ])


def _value(rng: random.Random, depth: int):
    # `depth` is the number of containers already open around this value.
    kinds = ["text", "number", "true", "false", "null"] + (["object", "array"] * 2 if depth < jg.MAX_DEPTH else [])
    kind = rng.choice(kinds)
    if kind == "text":
        return _text(rng)
    if kind == "number":
        return _number(rng)
    if kind in ("true", "false", "null"):
        return {"true": True, "false": False, "null": None}[kind]
    if kind == "object":
        return _object(rng, depth + 1)
    return [_value(rng, depth + 1) for _ in range(rng.randint(0, 3))]


def _object(rng: random.Random, depth: int) -> dict:
    return {_text(rng): _value(rng, depth) for _ in range(rng.randint(0, 3))}


def generated_documents(count: int = 500, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    documents = []
    for index in range(count):
        value = _object(rng, 1)
        # Both spacings the grammar allows: json.dumps's default ", " and ": ", and none.
        separators = (", ", ": ") if index % 2 else (",", ":")
        documents.append(json.dumps(value, separators=separators, ensure_ascii=True, allow_nan=False))
    return documents


DOCUMENTS = generated_documents()


def test_the_generated_corpus_covers_what_it_claims():
    joined = "".join(DOCUMENTS)
    for piece in ['\\"', "\\\\", "\\n", "\\t", "\\u00e9", "\\ud83d\\ude00", "\\u0001", "e-07", "e+21", "-0", ": ", ", ",
                  "[]", "{}", "true", "false", "null"]:
        assert piece in joined, piece
    depths = [max_depth(document) for document in DOCUMENTS]
    assert max(depths) == jg.MAX_DEPTH


def max_depth(document: str) -> int:
    depth = deepest = 0
    for character in strip_strings(document):
        if character in "{[":
            depth += 1
            deepest = max(deepest, depth)
        elif character in "}]":
            depth -= 1
    return deepest


def strip_strings(document: str) -> str:
    # Only for documents `json` has accepted, so every string is well formed.
    return re.sub(r'"(?:[^"\\]|\\.)*"', '""', document)


@pytest.mark.parametrize("index", range(0, len(DOCUMENTS), 1))
def test_every_prefix_of_a_generated_document_is_accepted_and_only_the_whole_is_complete(index):
    assert_document(jg.ObjectGrammar(), DOCUMENTS[index])


def test_the_shortest_completion_of_every_prefix_is_a_document_json_reads():
    grammar = jg.ObjectGrammar()
    for document in DOCUMENTS[:100]:
        state = grammar.start()
        for character in document:
            completion = grammar.shortest_completion(state)
            closed = _feed_all(grammar, state, completion)
            assert grammar.complete(closed)
            state = grammar.feed(state, character)
        assert grammar.shortest_completion(state) == ""


def _feed_all(grammar, state, text):
    for character in text:
        state = grammar.feed(state, character)
        assert state is not jg.DEAD
    return state


def test_prefix_plus_shortest_completion_is_read_by_json_as_an_object():
    grammar = jg.ObjectGrammar()
    for document in DOCUMENTS[:100]:
        for end in range(len(document) + 1):
            prefix = document[:end]
            state, refused = run(grammar, prefix)
            assert refused is None
            whole = prefix + grammar.shortest_completion(state)
            assert isinstance(json.loads(whole), dict), whole


def _shortest_by_search(grammar, state) -> int:
    """The fewest characters from `state` to a complete one, by breadth-first search over
    printable ASCII: an independent check of `shortest_completion`'s length."""
    seen = {state}
    queue = deque([(state, 0)])
    while queue:
        current, length = queue.popleft()
        if grammar.complete(current):
            return length
        for character in PRINTABLE:
            following = grammar.feed(current, character)
            if following is not jg.DEAD and following not in seen:
                seen.add(following)
                queue.append((following, length + 1))
    raise AssertionError("no completion found")


def test_the_shortest_completion_is_as_short_as_a_search_finds():
    grammar = jg.ObjectGrammar()
    states = set()
    for document in DOCUMENTS[:40]:
        state = grammar.start()
        for character in document:
            states.add(state)
            state = grammar.feed(state, character)
    for state in states:
        assert len(grammar.shortest_completion(state)) == _shortest_by_search(grammar, state), state


# Hand-picked texts: accepted, refused, and where


ACCEPTED = [
    "{}",
    '{"a":1}',
    '{"a": 1}',
    '{"a":1, "b":2}',
    '{"":""}',
    '{"k":[]}',
    '{"k":[1, 2,3]}',
    '{"k":{"j":{"i":[true]}}}',  # four containers deep: the limit
    '{"t":true,"f":false,"n":null}',
    '{"s":"\\"\\\\\\/\\b\\f\\n\\r\\t"}',
    '{"u":"\\u00e9\\uD83D\\ude00\\u0041"}',
    '{"n":0}', '{"n":-0}', '{"n":10}', '{"n":-123}', '{"n":0.5}', '{"n":-0.0}', '{"n":1e5}', '{"n":1E+5}',
    '{"n":1e-5}', '{"n":2.5e10}', '{"n":0e0}',
    '{"x":"~ !#$%&\'()*+,-./:;<=>?@[]^_`{|}"}',
]


@pytest.mark.parametrize("text", ACCEPTED)
def test_hand_picked_documents_are_accepted_and_json_agrees(text):
    assert_document(jg.ObjectGrammar(), text)
    assert isinstance(json.loads(text), dict)


# (text, index of the first character the grammar refuses). Each is also refused by
# `json` (checked below), so the grammar is not stricter than JSON in these cases
# except where the reason says so.
REFUSED = [
    ("[]", 0, "the top level must be an object"),
    ("3 apples", 0, "a number is not an object"),
    ('"text"', 0, "a string is not an object"),
    (" {}", 0, "no space before the object (JSON itself allows it)"),
    ("{} ", 2, "nothing after the object closes, not even a space (JSON itself allows one)"),
    ("{}{}", 2, "only one object"),
    ('{"n":01}', 6, "a leading zero"),
    ('{"n":-01}', 7, "a leading zero after a minus"),
    ('{"n":-}', 6, "a bare minus"),
    ('{"n":- 1}', 6, "a space after the minus"),
    ('{"n":1.}', 7, "a point with no digit after it"),
    ('{"n":.5}', 5, "no digit before the point"),
    ('{"n":1e}', 7, "an exponent with no digits"),
    ('{"n":1e+}', 8, "an exponent sign with no digits"),
    ('{"n":+1}', 5, "a plus sign before a number"),
    ('{"n":1.5.2}', 8, "two points"),
    ('{"s":"\\x"}', 7, "an unknown escape"),
    ('{"s":"\\u12g4"}', 10, "a unicode escape needs four hex digits"),
    ('{"s":"a\tb"}', 7, "a raw tab inside a string"),
    ('{"s":"é"}', 6, "the grammar writes ASCII only (JSON itself allows this)"),
    ('{"a":tru}', 8, "a literal cut short"),
    ('{"a":nul1}', 8, "a literal misspelt"),
    ('{"a":True}', 5, "literals are lower case"),
    ('{a:1}', 1, "keys need quotes"),
    ("{'a':1}", 1, "single quotes"),
    ('{"a" :1}', 4, "no space before a colon (JSON itself allows it)"),
    ('{"a":  1}', 6, "at most one space after a colon (JSON itself allows more)"),
    ('{"a":\n1}', 5, "no line breaks (JSON itself allows them)"),
    ('{"a":1 }', 6, "no space before a brace (JSON itself allows it)"),
    ('{"a":1,}', 7, "a trailing comma"),
    ('{"a":[1,]}', 8, "a trailing comma in an array"),
    ('{"a":[,1]}', 6, "a leading comma"),
    ('{"a":1 "b":2}', 6, "a missing comma"),
    ('{,}', 1, "a comma with nothing before it"),
    ('{"a":1]', 6, "the wrong closer"),
    ('{"a":[1}', 7, "the wrong closer in an array"),
    ('{"a":{"b":{"c":{"d":{}}}}}', 20, "a fifth container is past the depth limit"),
    ('{"a":[[[[1]]]]}', 8, "a fifth container in arrays too"),
]


@pytest.mark.parametrize("text,index,reason", REFUSED)
def test_a_bad_text_is_refused_at_its_first_bad_character(text, index, reason):
    grammar = jg.ObjectGrammar()
    assert refused_at(grammar, text) == index, reason
    # Everything before that character is still a live prefix.
    state, refused = run(grammar, text[:index])
    assert refused is None


@pytest.mark.parametrize("text,index,reason", REFUSED)
def test_what_the_grammar_refuses_json_refuses_unless_the_reason_says_otherwise(text, index, reason):
    try:
        value = json.loads(text)
    except ValueError:
        return
    stricter = "JSON itself allows" in reason or "past the depth limit" in reason or "in arrays too" in reason
    assert stricter or not isinstance(value, dict), f"json read {text!r}: {reason}"


def test_cut_short_documents_are_live_but_not_complete():
    grammar = jg.ObjectGrammar()
    for text in ['{', '{"a', '{"a":', '{"a": ', '{"a":-', '{"a":1', '{"a":1.', '{"a":1e', '{"a":"\\', '{"a":"\\u00',
                 '{"a":[', '{"a":[1, ', '{"a":t', '{"a":1, ']:
        state, refused = run(grammar, text)
        assert refused is None, text
        assert not grammar.complete(state), text


def test_a_number_ends_at_the_character_after_it():
    # A number has no closing mark, so `{"a":12` is still waiting: 12 could become 123.
    grammar = jg.ObjectGrammar()
    state, _ = run(grammar, '{"a":12')
    assert grammar.feed(state, "3") is not jg.DEAD
    assert grammar.complete(grammar.feed(state, "}"))


def test_states_do_not_hold_the_text_so_they_are_few():
    # Two strings of different content and length reach the same state: the state is
    # where the machine is and what is open, not what was written.
    grammar = jg.ObjectGrammar()
    assert run(grammar, '{"a":"x')[0] == run(grammar, '{"bbbb":"yyyyyyyy')[0]
    assert run(grammar, '{"a":1')[0] == run(grammar, '{"a":123456')[0]


# Both ways against `json`, on mutated documents


def _mutations(document: str, rng: random.Random, count: int) -> list[str]:
    alphabet = list('{}[]:," \\-+.0123456789eEtrufalsn\n') + ["a", "x"]
    texts = []
    for _ in range(count):
        position = rng.randrange(len(document) + 1)
        how = rng.choice(["insert", "delete", "replace"])
        character = rng.choice(alphabet)
        if how == "insert":
            texts.append(document[:position] + character + document[position:])
        elif how == "delete" and position < len(document):
            texts.append(document[:position] + document[position + 1:])
        elif position < len(document):
            texts.append(document[:position] + character + document[position + 1:])
    return texts


def _in_the_grammars_form(text: str) -> bool:
    """For a text `json` read as an object: true if it uses only the grammar's spacing (a
    single space after a colon or comma, nothing else outside strings), ASCII only, and at
    most `MAX_DEPTH` containers. Worked out with regular expressions, not the grammar."""
    if not text.isascii():
        return False
    outside = strip_strings(text)
    if re.search(r"\s", outside.replace(": ", ":").replace(", ", ",")):
        return False
    return max_depth(text) <= jg.MAX_DEPTH


def test_mutated_documents_agree_with_json_both_ways():
    grammar = jg.ObjectGrammar()
    rng = random.Random(1)
    checked = accepted = refused = 0
    for document in DOCUMENTS:
        for text in _mutations(document, rng, 6):
            ours = accepts(grammar, text)
            try:
                theirs = isinstance(json.loads(text), dict)
            except ValueError:
                theirs = False
            if ours:
                # What the grammar calls complete, json reads as an object.
                assert theirs, text
                accepted += 1
            elif theirs:
                # What json reads as an object, the grammar refuses only for its own bounds.
                assert not _in_the_grammars_form(text), text
                refused += 1
            checked += 1
    # The mutations reach both sides of the line, so the test can fail either way.
    assert checked > 2500 and accepted > 300 and refused > 20


def test_random_texts_the_grammar_completes_are_objects_to_json():
    # Random texts that start like an object, mostly invalid: whatever the grammar
    # completes, json reads as an object.
    grammar = jg.ObjectGrammar()
    rng = random.Random(2)
    alphabet = list('{}[]:," \\-.019eEtrufalsn') + ['"a"', '"b"', '"a":', "1}", "}"]
    completed = 0
    for _ in range(20000):
        text = "{" + "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 8)))
        if accepts(grammar, text):
            assert isinstance(json.loads(text), dict), text
            completed += 1
    assert completed > 50


# Shape mode: the keys fixed in order, each value text, a whole number or true/false


RECORD = [("name", jg.TEXT), ("count", jg.WHOLE_NUMBER)]


def shape(fields=RECORD):
    return jg.ShapeGrammar(fields)


def test_a_record_of_the_default_shape_is_accepted():
    for text in ['{"name":"Ada","count":3}', '{"name":"","count":0}', '{"name":"a b ~!","count":-45}',
                 '{"name":"' + "x" * jg.MAX_TEXT + '","count":' + "9" * jg.MAX_DIGITS + "}", '{"name":"x","count":-0}']:
        assert_document(shape(), text)
        assert json.loads(text)["count"] == int(text.split(":")[-1][:-1])


def test_generated_records_are_accepted_and_json_reads_them_back():
    rng = random.Random(3)
    printable = [character for character in PRINTABLE if character not in '"\\']
    fields = [("name", jg.TEXT), ("count", jg.WHOLE_NUMBER), ("ok", jg.TRUE_FALSE), ("note", jg.TEXT)]
    grammar = shape(fields)
    for _ in range(500):
        record = {
            "name": "".join(rng.choice(printable) for _ in range(rng.randint(0, jg.MAX_TEXT))),
            "count": rng.choice([0, rng.randint(-10**9 + 1, 10**9 - 1), rng.randint(-9, 9)]),
            "ok": rng.random() < 0.5,
            "note": "".join(rng.choice(printable) for _ in range(rng.randint(0, 5))),
        }
        text = json.dumps(record, separators=(",", ":"))
        assert_document(grammar, text)
        assert json.loads(text) == record


SHAPE_REFUSED = [
    ('{"count":3,"name":"Ada"}', 2, "the keys come in the shape's order"),
    ('{"nam":"Ada","count":3}', 5, "a key misspelt"),
    ('{"name": "Ada","count":3}', 8, "no spaces in shape mode"),
    ('{"name":"A\\"da","count":3}', 10, "no backslash in a text value"),
    ('{"name":"' + "x" * 41 + '","count":3}', 9 + 40, "at most 40 characters of text"),
    ('{"name":"Ada","count":01}', 23, "a leading zero"),
    ('{"name":"Ada","count":-}', 23, "a bare minus"),
    ('{"name":"Ada","count":1234567890}', 31, "at most nine digits"),
    ('{"name":"Ada","count":1.5}', 23, "a whole number has no point"),
    ('{"name":"Ada","count":1e3}', 23, "nor an exponent"),
    ('{"name":"Ada","count":"3"}', 22, "a number, not text"),
    ('{"name":3,"count":3}', 8, "text, not a number"),
    ('{"name":"Ada","count":3,"x":1}', 23, "no extra keys"),
    ('{"name":"Ada"}', 13, "no missing keys"),
    ('{"name":"Ada","count":3} ', 24, "nothing after the object"),
]


@pytest.mark.parametrize("text,index,reason", SHAPE_REFUSED)
def test_shape_mode_refuses_at_the_first_bad_character(text, index, reason):
    assert refused_at(shape(), text) == index, reason


def test_true_false_values():
    grammar = shape([("ok", jg.TRUE_FALSE)])
    assert accepts(grammar, '{"ok":true}') and accepts(grammar, '{"ok":false}')
    assert refused_at(grammar, '{"ok":null}') == 6
    assert refused_at(grammar, '{"ok":tru}') == 9
    assert refused_at(grammar, '{"ok":"true"}') == 6


def test_an_empty_shape_is_the_empty_object():
    grammar = shape([])
    assert accepts(grammar, "{}")
    assert refused_at(grammar, '{"a":1}') == 1


def test_shape_mode_shortest_completion_reaches_a_record_of_that_shape():
    fields = [("name", jg.TEXT), ("count", jg.WHOLE_NUMBER), ("ok", jg.TRUE_FALSE)]
    grammar = shape(fields)
    document = '{"name":"Ada","count":-12,"ok":false}'
    state = grammar.start()
    for character in document:
        completion = grammar.shortest_completion(state)
        assert grammar.complete(_feed_all(grammar, state, completion))
        assert len(completion) == _shortest_by_search(grammar, state)
        state = grammar.feed(state, character)
    assert grammar.shortest_completion(grammar.start()) == '{"name":"","count":0,"ok":true}'


def test_shape_mode_states_hold_lengths_not_text():
    grammar = shape()
    assert run(grammar, '{"name":"ab')[0] == run(grammar, '{"name":"xy')[0]
    assert run(grammar, '{"name":"ab')[0] != run(grammar, '{"name":"abc')[0]


@pytest.mark.parametrize("fields,message", [
    ([("a", "colour")], "kind"),
    ([("a", jg.TEXT), ("a", jg.TEXT)], "twice"),
    ([("", jg.TEXT)], "key"),
    ([('a"b', jg.TEXT)], "key"),
    ([("é", jg.TEXT)], "key"),
    ([(f"k{index}", jg.TEXT) for index in range(jg.MAX_FIELDS + 1)], "at most"),
])
def test_a_bad_shape_is_refused_with_its_reason(fields, message):
    with pytest.raises(ValueError, match=message):
        jg.ShapeGrammar(fields)


def test_describe_words_every_state_the_corpus_reaches():
    grammar = jg.ObjectGrammar()
    for document in DOCUMENTS[:100]:
        state = grammar.start()
        for character in document:
            assert grammar.describe(state)
            state = grammar.feed(state, character)
    grammar = shape([("name", jg.TEXT), ("count", jg.WHOLE_NUMBER), ("ok", jg.TRUE_FALSE)])
    state = grammar.start()
    for character in '{"name":"Ada","count":-12,"ok":false}':
        assert grammar.describe(state)
        state = grammar.feed(state, character)


def test_describe_names_a_state_in_words():
    grammar = jg.ObjectGrammar()
    assert "string" in grammar.describe(run(grammar, '{"a":"x')[0])
    assert "complete" in grammar.describe(run(grammar, "{}")[0])
    assert "name" in shape().describe(run(shape(), '{"na')[0])


def test_describe_says_how_far_a_value_has_got_in_words():
    # Review of lab-asr.3 phase 6: Inside a reply showed "so far: None" before a value began.
    grammar = shape([("name", jg.TEXT), ("count", jg.WHOLE_NUMBER), ("ok", jg.TRUE_FALSE)])
    said = lambda text: grammar.describe(run(grammar, text)[0])  # noqa: E731
    assert said('{"name":') == "writing the value of 'name' (text): its opening quote comes next"
    assert said('{"name":"') == "writing the value of 'name' (text): 0 characters written"
    assert said('{"name":"Ad') == "writing the value of 'name' (text): 2 characters written"
    assert said('{"name":"A') == "writing the value of 'name' (text): 1 character written"
    assert said('{"name":"","count":') == "writing the value of 'count' (whole number): nothing written yet"
    assert said('{"name":"","count":-') == "writing the value of 'count' (whole number): a minus written"
    assert said('{"name":"","count":0') == "writing the value of 'count' (whole number): 0 written, so no digit may follow"
    assert said('{"name":"","count":12') == "writing the value of 'count' (whole number): 2 digits written"
    assert said('{"name":"","count":0,"ok":') == "writing the value of 'ok' (true or false): nothing written yet"
    assert said('{"name":"","count":0,"ok":fa') == "writing the value of 'ok' (true or false): 'fa' written"
    document = '{"name":"Ada","count":-12,"ok":false}'
    for end in range(len(document)):
        assert "None" not in said(document[:end])
