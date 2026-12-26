"""The fleet's signed message protocol (lab-166, task 1).

The design's section "The signature" is normative: these tests pin its canonical texts,
its alphabets and its three test vectors byte for byte, and that malformed input is
refused rather than repaired.
"""

import ast
import hashlib
import hmac
import json
from pathlib import Path

import pytest

from modellab.fleet import protocol
from modellab.fleet.protocol import (
    FLEET_PROTOCOL,
    NONCE_CAPACITY,
    NONCE_TTL_S,
    PEER_PREFIX,
    TIME_WINDOW_S,
    NonceCache,
    answer_text,
    body_hash,
    check_time,
    new_nonce,
    parse_query,
    request_text,
    short_key_id,
    sign,
    verify,
)
from modellab.fleet.text import clean_text

VECTORS = json.loads((Path(__file__).parent / "fleet_vectors.json").read_text(encoding="utf-8"))
KEY = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
OTHER_KEY = "ff" * 32

REQUEST = dict(
    method="POST",
    host="192.168.1.20:8321",
    path="/api/fleet/peer/v1/hello",
    query="",
    time="1766232000",
    nonce="0123456789abcdef0123456789abcdef",
    controller="c0" * 16,
    target="",
    body_sha256=body_hash(b'{"controller_name":"Laptop"}'),
)
REQUEST_B = dict(
    method="GET",
    host="127.0.0.1:18421",
    path="/api/fleet/peer/v1/runs/0a1b2c3d4e5f/metrics",
    query="after=40",
    time="1766232000",
    nonce="0123456789abcdef0123456789abcdef",
    controller="c0" * 16,
    target="a1" * 16,
    body_sha256=body_hash(b""),
)
SIGNATURE_A = "9d4dc1fbacdc8e419e334f24fcf6ce8963342d58d1026aa306b1db2237e551ca"
ANSWER = dict(
    machine="a1" * 16,
    controller="c0" * 16,
    nonce="0123456789abcdef0123456789abcdef",
    request_signature=SIGNATURE_A,
    status=200,
    body_sha256=body_hash(b'{"ok":true}'),
)

REQUEST_STRINGS = [name for name, value in REQUEST.items() if isinstance(value, str)]
ANSWER_STRINGS = [name for name, value in ANSWER.items() if isinstance(value, str)]


# --- The test vectors -------------------------------------------------------------


@pytest.mark.parametrize("vector", VECTORS, ids=lambda v: v["name"])
def test_vectors(vector):
    fields = {**vector["fields"], "body_sha256": body_hash(bytes.fromhex(vector["body_hex"]))}
    text = (request_text if vector["kind"] == "request" else answer_text)(**fields)
    assert text.hex() == vector["text_hex"]
    assert sign(vector["key"], text) == vector["signature"]
    assert verify(vector["key"], text, vector["signature"]) is True


def test_vectors_file_has_the_specs_shape():
    assert [v["kind"] for v in VECTORS] == ["request", "answer", "request", "request"]
    for vector in VECTORS:
        assert set(vector) == {"name", "key", "kind", "fields", "body_hex", "text_hex", "signature"}
    # The answer vector answers request A: it covers A's nonce and signature.
    assert VECTORS[1]["fields"]["request_signature"] == VECTORS[0]["signature"]
    assert VECTORS[1]["fields"]["nonce"] == VECTORS[0]["fields"]["nonce"]
    # Request A is an add's first hello, sent before the identity is known; B and C name
    # the machine the answer to A came from, and C differs from A in that field alone.
    assert VECTORS[0]["fields"]["target"] == ""
    assert VECTORS[2]["fields"]["target"] == VECTORS[3]["fields"]["target"] == VECTORS[1]["fields"]["machine"]
    assert {**VECTORS[3]["fields"], "target": ""} == VECTORS[0]["fields"]
    assert VECTORS[3]["signature"] != VECTORS[0]["signature"]


def test_body_hashes_are_the_specs_values():
    assert body_hash(b'{"controller_name":"Laptop"}') == (
        "1847b45afcbb720026bd6101d17863e74f626780f9fb4a9c492e129da2656e6e"
    )
    assert body_hash(b'{"ok":true}') == "4062edaf750fb8074e7e83e0c9028c94e32468a8b6f1614774328ef045150f93"
    assert body_hash(b"") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_vector_a_signature_is_the_spec_value():
    assert sign(KEY, request_text(**REQUEST)) == SIGNATURE_A


def test_answer_and_vector_b_signatures_are_the_spec_values():
    assert sign(KEY, answer_text(**ANSWER)) == "7df3f93d9c02f2a6152f96a04fe2d9b1072c640bc1e3edbe828bd848a3cef6b4"
    assert sign(KEY, request_text(**REQUEST_B)) == (
        "812d017d126248f5eb5ad6246ecde53a89ace2dc1b0f437cfc5139b7a4ad9a36"
    )
    assert sign(KEY, request_text(**{**REQUEST, "target": "a1" * 16})) == (
        "0161b2feca6f580b57165302f81bd17b3d46339efbc92c04e8a08cb77ed33343"
    )


def test_texts_are_the_fields_joined_by_newlines_without_a_trailing_one():
    text = request_text(**REQUEST)
    assert text.split(b"\n") == [
        b"modellab-fleet-request",
        b"2",
        b"POST",
        b"192.168.1.20:8321",
        b"/api/fleet/peer/v1/hello",
        b"",
        b"1766232000",
        b"0123456789abcdef0123456789abcdef",
        b"c0" * 16,
        b"",
        REQUEST["body_sha256"].encode(),
    ]
    assert request_text(**REQUEST_B).split(b"\n")[9] == b"a1" * 16
    assert answer_text(**ANSWER).split(b"\n")[:2] == [b"modellab-fleet-answer", b"2"]
    assert len(answer_text(**ANSWER).split(b"\n")) == 8
    assert not text.endswith(b"\n")


def test_short_key_id():
    assert short_key_id(KEY) == "6c86c6aac5fb"


def test_constants():
    assert FLEET_PROTOCOL == 2
    # The path keeps v1: a protocol-1 machine refuses any other path as a bad signature
    # (shown as "Key refused"), but on this one it reaches its protocol check.
    assert PEER_PREFIX == "/api/fleet/peer/v1/"
    assert (TIME_WINDOW_S, NONCE_TTL_S, NONCE_CAPACITY) == (300, 660, 65_536)
    assert protocol.H_SIGNATURE == "x-modellab-fleet-signature"
    assert protocol.H_MACHINE == "x-modellab-fleet-machine"
    assert protocol.H_TARGET == "x-modellab-fleet-target"


def test_the_hmac_key_is_the_decoded_bytes_not_the_text():
    text = request_text(**REQUEST)
    by_bytes = hmac.new(bytes.fromhex(KEY), text, hashlib.sha256).hexdigest()
    by_text = hmac.new(KEY.encode(), text, hashlib.sha256).hexdigest()
    assert sign(KEY, text) == by_bytes != by_text


# --- Every covered byte matters ----------------------------------------------------


def _other_char(value: str, index: int) -> str:
    """The same string with the character at `index` changed within its own alphabet."""
    old = value[index]
    for new in "0123456789abcdef" if old in "0123456789abcdef" else "bcdefghijk":
        if new != old:
            return value[:index] + new + value[index + 1 :]
    raise AssertionError("no replacement")


@pytest.mark.parametrize("field", ["method", "host", "path", "query", "time", "nonce", "controller", "target",
                                   "body_sha256"])
def test_any_changed_request_field_fails_verification(field):
    signature = sign(KEY, request_text(**REQUEST_B))
    variants = []
    value = REQUEST_B[field]
    if field == "method":
        variants = [{**REQUEST_B, "method": m} for m in ("POST", "PUT")]
    elif field == "path":
        variants = [{**REQUEST_B, "path": "/api/fleet/peer/v1/runs/0a1b2c3d4e5e/metrics"},
                    {**REQUEST_B, "path": "/api/fleet/peer/v1/runs/0a1b2c3d4e5f/hardware"}]
    elif field == "query":
        variants = [{**REQUEST_B, "query": q} for q in ("", "after=41", "after=4", "aftes=40", "after=40&x=1")]
    elif field == "time":
        variants = [{**REQUEST_B, "time": t} for t in ("1766232001", "176623200", "1766232000" + "0")]
    elif field == "target":
        # Another machine, or no machine named: a request for one machine is no other's.
        variants = [{**REQUEST_B, "target": t} for t in ("b2" * 16, "")]
        variants += [{**REQUEST_B, "target": _other_char(value, i)} for i in range(len(value))]
    else:
        variants = [{**REQUEST_B, field: _other_char(value, i)} for i in range(len(value)) if value[i] not in ".:"]
    assert variants
    for fields in variants:
        assert verify(KEY, request_text(**fields), signature) is False, fields


@pytest.mark.parametrize("field", ["machine", "controller", "nonce", "request_signature", "status", "body_sha256"])
def test_any_changed_answer_field_fails_verification(field):
    signature = sign(KEY, answer_text(**ANSWER))
    if field == "status":
        variants = [{**ANSWER, "status": s} for s in (201, 401, 500, 100)]
    else:
        value = ANSWER[field]
        variants = [{**ANSWER, field: _other_char(value, i)} for i in range(len(value))]
    for fields in variants:
        assert verify(KEY, answer_text(**fields), signature) is False, fields


@pytest.mark.parametrize("vector", VECTORS, ids=lambda v: v["name"])
def test_any_changed_byte_of_the_text_fails_verification(vector):
    text = bytes.fromhex(vector["text_hex"])
    for index in range(len(text)):
        for flip in (0x01, 0x20, 0x80):
            changed = text[:index] + bytes([text[index] ^ flip]) + text[index + 1 :]
            assert verify(vector["key"], changed, vector["signature"]) is False
    assert verify(vector["key"], text + b"\n", vector["signature"]) is False
    assert verify(vector["key"], text[:-1], vector["signature"]) is False


def test_another_key_does_not_verify():
    text = request_text(**REQUEST)
    assert verify(OTHER_KEY, text, sign(KEY, text)) is False


# --- Requests and answers cannot stand in for each other -----------------------------


def test_request_signature_never_verifies_as_answer():
    text = request_text(**REQUEST)
    signature = sign(KEY, text)
    for status in (200, 401, 409):
        for request_signature in (signature, SIGNATURE_A, "0" * 64):
            answer = answer_text(
                machine=REQUEST["controller"],
                controller=REQUEST["controller"],
                nonce=REQUEST["nonce"],
                request_signature=request_signature,
                status=status,
                body_sha256=REQUEST["body_sha256"],
            )
            assert verify(KEY, answer, signature) is False


def test_answer_signature_never_verifies_as_request():
    answer_signature = sign(KEY, answer_text(**ANSWER))
    for method in ("GET", "POST", "PUT"):
        text = request_text(**{**REQUEST, "method": method, "nonce": ANSWER["nonce"], "body_sha256": ANSWER["body_sha256"]})
        assert verify(KEY, text, answer_signature) is False


def test_request_and_answer_texts_never_coincide():
    # Different first lines and different field counts: no text is both.
    request = request_text(**REQUEST)
    answer = answer_text(**ANSWER)
    assert request.split(b"\n")[0] != answer.split(b"\n")[0]
    assert (request.count(b"\n"), answer.count(b"\n")) == (10, 7)


def test_an_answer_is_bound_to_its_request():
    signature = sign(KEY, answer_text(**ANSWER))
    other_nonce = {**ANSWER, "nonce": "f" * 32}
    other_request = {**ANSWER, "request_signature": sign(KEY, request_text(**REQUEST_B))}
    assert verify(KEY, answer_text(**other_nonce), signature) is False
    assert verify(KEY, answer_text(**other_request), signature) is False


# --- Malformed fields are refused, never repaired -------------------------------------


@pytest.mark.parametrize("field", REQUEST_STRINGS)
@pytest.mark.parametrize("bad", ["\n", "\r", "\x00", " ", "\t"])
def test_request_fields_containing_the_delimiter_or_controls_are_refused(field, bad):
    for fields in (REQUEST, REQUEST_B):  # REQUEST's target is empty, REQUEST_B's is set
        for value in (fields[field] + bad, bad + fields[field], fields[field][:3] + bad + fields[field][3:]):
            with pytest.raises(ValueError):
                request_text(**{**fields, field: value})


@pytest.mark.parametrize("field", ANSWER_STRINGS)
@pytest.mark.parametrize("bad", ["\n", "\r", "\x00", " "])
def test_answer_fields_containing_the_delimiter_are_refused(field, bad):
    for value in (ANSWER[field] + bad, ANSWER[field][:3] + bad + ANSWER[field][3:]):
        with pytest.raises(ValueError):
            answer_text(**{**ANSWER, field: value})


@pytest.mark.parametrize(
    "changes",
    [
        {"host": "192.168.1.20\n:8321"},
        {"host": ""},
        {"host": "laptop.local:8321é"},
        {"path": "/api/fleet/peer/v1/runs%2F0a1b2c3d4e5f"},
        {"path": "/api/fleet/peer/v1/"},
        {"path": "/api/fleet/peer/v1/hello/"},
        {"path": "/api/fleet/peer/v1/Hello"},
        {"path": "/api/fleet/peer/v1/hello/../status"},
        {"path": "/api/fleet/peer/v2/hello"},
        {"path": "api/fleet/peer/v1/hello"},
        {"path": "/api/fleet/peer/v1/-hello"},
        {"nonce": "0123456789ABCDEF0123456789abcdef"},
        {"nonce": "0123456789abcdef0123456789abcde"},
        {"nonce": "0123456789abcdef0123456789abcdef0"},
        {"controller": "g" * 32},
        {"target": "A1" * 16},
        {"target": "a1" * 15},
        {"target": "a1" * 17},
        {"target": "a1" * 16 + "\n"},
        {"target": " "},
        {"target": "-"},
        {"time": "01"},
        {"time": "-1"},
        {"time": "+1"},
        {"time": ""},
        {"time": "1" * 13},
        {"time": "1.5"},
        {"time": "١"},
        {"query": "a=1&a=2"},
        {"query": "name=Laptop"},
        {"query": "after=40&"},
        {"query": "&after=40"},
        {"query": "after"},
        {"query": "after="},
        {"query": "?after=40"},
        {"query": "after=4%30"},
        {"query": "AFTER=40"},
        {"query": "after=40&after=41"},
        {"query": "a" * 33 + "=1"},
        {"query": "a=" + "1" * 65},
        {"body_sha256": "E3B0" + "0" * 60},
        {"body_sha256": "0" * 63},
        {"method": "DELETE"},
        {"method": "get"},
        {"method": "HEAD"},
    ],
)
def test_fields_with_newline_or_wrong_alphabet_are_refused(changes):
    with pytest.raises(ValueError):
        request_text(**{**REQUEST, **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"status": 99},
        {"status": 600},
        {"status": -200},
        {"status": True},
        {"status": "200"},
        {"status": 200.0},
        {"machine": "A1" * 16},
        {"request_signature": "c2" * 31},
    ],
)
def test_answer_fields_with_wrong_values_are_refused(changes):
    with pytest.raises(ValueError):
        answer_text(**{**ANSWER, **changes})


@pytest.mark.parametrize("field", REQUEST_STRINGS)
def test_non_string_request_fields_are_refused(field):
    for value in (None, 1, REQUEST[field].encode()):
        with pytest.raises(ValueError):
            request_text(**{**REQUEST, field: value})


class _Liar(str):
    """A string that claims to equal anything, as a hostile or buggy caller could pass."""

    def __eq__(self, other):
        return True

    __hash__ = str.__hash__


def test_request_text_requires_a_target_argument():
    # Every caller decides: the machine's identity, or empty for an add's first hello.
    fields = dict(REQUEST)
    del fields["target"]
    with pytest.raises(TypeError):
        request_text(**fields)


@pytest.mark.parametrize("field", REQUEST_STRINGS)
def test_string_subclasses_are_refused(field):
    # `method in METHODS` would ask the subclass's own __eq__, which can say yes to a
    # value holding the newline that joins the fields. Only exact `str` is accepted.
    with pytest.raises(ValueError):
        request_text(**{**REQUEST, field: _Liar(REQUEST[field])})
    with pytest.raises(ValueError):
        request_text(**{**REQUEST, "method": _Liar("DELETE\nX")})


@pytest.mark.parametrize("field", ANSWER_STRINGS)
def test_string_subclasses_are_refused_in_answers(field):
    with pytest.raises(ValueError):
        answer_text(**{**ANSWER, field: _Liar(ANSWER[field])})


def test_string_subclasses_are_refused_as_key_signature_or_nonce():
    text = request_text(**REQUEST)
    with pytest.raises(ValueError):
        sign(_Liar(KEY), text)
    with pytest.raises(ValueError):
        short_key_id(_Liar(KEY))
    assert verify(KEY, text, _Liar(SIGNATURE_A)) is False
    with pytest.raises(ValueError):
        NonceCache().admit(_Liar("ab" * 16))
    with pytest.raises(ValueError):
        parse_query(_Liar("after=40"))


def test_queries_that_are_well_formed_are_accepted():
    for query in ("after=0", "after=40", "tokeniser=" + "a" * 64 + "&train=" + "b" * 64 + "&validation=" + "c" * 64):
        request_text(**{**REQUEST, "query": query})


def test_query_names_hold_no_digits():
    # The normative alphabet for a query name is a-z and "_", so the tokeniser upload
    # names its hash `tokeniser=` (the spec's operation table), never `sha256=`.
    with pytest.raises(ValueError):
        request_text(**{**REQUEST, "query": "sha256=" + "a" * 64})


def test_parse_query():
    assert parse_query("") == {}
    assert parse_query("after=40") == {"after": "40"}
    assert parse_query("tokeniser=ab&train=cd") == {"tokeniser": "ab", "train": "cd"}
    for bad in ("a=1&a=2", "name=Laptop", "after=40\n", "after=40&", None):
        with pytest.raises(ValueError):
            parse_query(bad)


def test_patterns_do_not_accept_a_trailing_newline():
    for name, good in [
        ("KEY_TEXT", KEY),
        ("SHORT_ID", "6c86c6aac5fb"),
        ("IDENTITY", "ab" * 16),
        ("NONCE", "ab" * 16),
        ("TIME", "1766232000"),
        ("HEX64", "ab" * 32),
        ("PATH", "/api/fleet/peer/v1/hello"),
        ("QUERY", "after=40"),
        ("RUN_ID", "0a1b2c3d4e5f"),
    ]:
        pattern = getattr(protocol, name)
        assert pattern.fullmatch(good), name
        assert not pattern.fullmatch(good + "\n"), name
        assert not pattern.fullmatch("\n" + good), name


def test_identity_patterns_refuse_paths():
    for bad in ("../../x", "0a1b2c3d4e5f/..", "0A1B2C3D4E5F", "0a1b2c3d4e5"):
        assert not protocol.RUN_ID.fullmatch(bad)
        assert not protocol.IDENTITY.fullmatch(bad)


# --- Signing and verifying -------------------------------------------------------------


def test_verify_rejects_malformed_signature():
    text = request_text(**REQUEST)
    good = sign(KEY, text)
    for bad in ("", "zz" * 32, good[:63], good.upper(), good + "\n", " " + good, good + "0", None, good.encode()):
        assert verify(KEY, text, bad) is False


@pytest.mark.parametrize("bad_key", ["", KEY.upper(), KEY[:63], KEY + "\n", KEY + "00", "zz" * 32, None, bytes(32)])
def test_malformed_key_is_refused_without_showing_it(bad_key):
    text = request_text(**REQUEST)
    for call in (lambda: sign(bad_key, text), lambda: verify(bad_key, text, SIGNATURE_A), lambda: short_key_id(bad_key)):
        with pytest.raises(ValueError) as caught:
            call()
        if isinstance(bad_key, str) and bad_key.strip():
            assert bad_key.strip().lower()[:16] not in str(caught.value).lower()


def test_verify_compares_in_constant_time(monkeypatch):
    calls = []
    real = hmac.compare_digest
    monkeypatch.setattr(protocol.hmac, "compare_digest", lambda a, b: calls.append((a, b)) or real(a, b))
    text = request_text(**REQUEST)
    assert verify(KEY, text, SIGNATURE_A) is True
    assert verify(KEY, text, "0" * 64) is False
    assert calls == [(SIGNATURE_A, SIGNATURE_A), (SIGNATURE_A, "0" * 64)]


def test_text_must_be_bytes():
    for call in (lambda: sign(KEY, "text"), lambda: verify(KEY, "text", SIGNATURE_A)):
        with pytest.raises(ValueError):
            call()


def test_no_error_message_carries_the_key():
    text = request_text(**REQUEST)
    messages = []
    for call in (
        lambda: sign(KEY, "not bytes"),
        lambda: verify(KEY, "not bytes", SIGNATURE_A),
        lambda: request_text(**{**REQUEST, "nonce": KEY}),
        lambda: request_text(**{**REQUEST, "host": KEY + "\n"}),
        lambda: answer_text(**{**ANSWER, "machine": KEY}),
        lambda: parse_query("k=" + KEY + "&k=" + KEY),
    ):
        with pytest.raises(ValueError) as caught:
            call()
        messages.append(str(caught.value) + repr(caught.value))
    assert sign(KEY, text)
    assert all(KEY not in message and KEY[:16] not in message for message in messages)


def test_body_hash_needs_bytes():
    with pytest.raises(ValueError):
        body_hash("{}")


def test_new_nonce_is_32_hex_and_unrepeated():
    nonces = {new_nonce() for _ in range(1000)}
    assert len(nonces) == 1000
    assert all(protocol.NONCE.fullmatch(n) for n in nonces)


# --- Replay memory ----------------------------------------------------------------------


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_nonce_seen_twice_within_ttl_is_seen():
    clock = FakeClock()
    cache = NonceCache(clock=clock)
    assert cache.admit("ab" * 16) == "new"
    clock.now += NONCE_TTL_S - 1
    assert cache.admit("ab" * 16) == "seen"
    assert cache.admit("cd" * 16) == "new"


def test_nonce_expires_after_ttl():
    clock = FakeClock()
    cache = NonceCache(clock=clock)
    assert cache.admit("ab" * 16) == "new"
    clock.now += 661
    assert cache.admit("ab" * 16) == "new"


def test_nonce_is_still_held_at_exactly_its_ttl():
    clock = FakeClock()
    cache = NonceCache(clock=clock)
    cache.admit("ab" * 16)
    clock.now += NONCE_TTL_S
    assert cache.admit("ab" * 16) == "seen"


def test_seen_does_not_extend_the_entry():
    clock = FakeClock()
    cache = NonceCache(clock=clock)
    cache.admit("ab" * 16)
    clock.now += 600
    assert cache.admit("ab" * 16) == "seen"
    clock.now += 61
    assert cache.admit("ab" * 16) == "new"


def test_full_cache_refuses_rather_than_evicts():
    clock = FakeClock()
    cache = NonceCache(capacity=2, clock=clock)
    assert cache.admit("01" * 16) == "new"
    clock.now += 1
    assert cache.admit("02" * 16) == "new"
    assert cache.admit("03" * 16) == "full"
    # A refused nonce is not held, and the held ones are still seen.
    assert cache.admit("01" * 16) == "seen"
    assert cache.admit("02" * 16) == "seen"
    clock.now += NONCE_TTL_S
    # The first has expired, so there is room for one.
    assert cache.admit("03" * 16) == "new"
    assert cache.admit("04" * 16) == "full"
    clock.now += 2
    assert cache.admit("04" * 16) == "new"


def test_nonce_cache_refuses_malformed_nonces():
    cache = NonceCache()
    for bad in ("", "AB" * 16, "ab" * 16 + "\n", "ab" * 15, None):
        with pytest.raises(ValueError):
            cache.admit(bad)


def test_nonce_cache_is_thread_safe():
    from concurrent.futures import ThreadPoolExecutor

    cache = NonceCache()
    nonce = "ef" * 16
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: cache.admit(nonce), range(200)))
    assert results.count("new") == 1 and results.count("seen") == 199


def test_nonce_cache_repr_shows_no_nonces():
    cache = NonceCache()
    cache.admit("ab" * 16)
    assert "ab" * 16 not in repr(cache)


# --- Time window -------------------------------------------------------------------------


def test_time_window():
    assert check_time(1000, 1300) is None
    assert check_time(1300, 1000) is None
    assert check_time(1301, 1000) == 301
    assert check_time(1000, 1301) == -301
    assert check_time(1000, 1000) is None


def test_time_window_needs_integers():
    for bad in ((1000.5, 1000), ("1000", 1000), (True, 1000), (1000, None)):
        with pytest.raises(ValueError):
            check_time(*bad)


# --- Cleaning text from the other side -----------------------------------------------------


def test_clean_text_removes_controls_and_bidi():
    assert clean_text("a‮b\nc​d", 80) == "abcd"


def test_clean_text_removes_every_bidirectional_control():
    controls = "".join(chr(c) for c in [*range(0x202A, 0x202F), *range(0x2066, 0x206A), 0x200E, 0x200F, 0x061C])
    assert clean_text(f"x{controls}y\x00\x1b[31m\x7f\x85﻿z", 80) == "xy[31mz"


def test_clean_text_cuts_after_removing():
    assert clean_text("\n" * 10 + "abcdef", 3) == "abc"
    assert clean_text("abc", 0) == ""
    assert clean_text("Laptop été 漢", 80) == "Laptop été 漢"


def test_clean_text_removes_line_and_paragraph_separators():
    # U+2028 and U+2029 end a line for str.splitlines, JavaScript and many log readers,
    # so a name holding one could forge a second line in a file or a terminal.
    cleaned = clean_text("a b c", 80)
    assert cleaned == "abc"
    assert cleaned.splitlines() == ["abc"]


def test_clean_text_removes_lone_surrogates_so_the_text_can_be_written():
    # json.loads accepts "\ud800"; such a string cannot be encoded as UTF-8, so a
    # record or an answer holding it would fail to be written.
    import json

    value = json.loads('"a\\ud800b\\udfffc"')
    cleaned = clean_text(value, 80)
    assert cleaned == "abc"
    cleaned.encode("utf-8")


def test_clean_text_removes_unassigned_code_points_and_noncharacters():
    # Unassigned code points may become format characters in a later Unicode version.
    assert clean_text("a͸b￿c﷐d\U000e0080e", 80) == "abcde"


def test_clean_text_keeps_ordinary_text_of_many_scripts():
    for text in ("Laptop été 漢字", "Ελληνικά", "हिन्दी", "Tiếng Việt", "한국어", "\U0001f600 box", " private"):
        assert clean_text(text, 80) == text


def test_clean_text_caps_a_run_of_combining_marks():
    flood = "a" + "́" * 200 + "b"
    assert clean_text(flood, 300) == "a" + "́" * 8 + "b"
    # A removed character between the marks does not start a new run.
    assert clean_text("a" + "́‍" * 50, 300) == "a" + "́" * 8
    # Vietnamese stacks two marks on one letter; that is kept whole.
    assert clean_text("ế", 80) == "ế"


def test_clean_text_does_bounded_work_on_long_input(monkeypatch):
    # It stops reading once `limit` characters are kept, so a 4 MiB answer string
    # costs no more than a short one.
    import unicodedata

    from modellab.fleet import text as text_module

    looked_at = []
    real = unicodedata.category
    monkeypatch.setattr(text_module.unicodedata, "category", lambda c: looked_at.append(c) or real(c))
    assert clean_text("x" * 1_000_000, 80) == "x" * 80
    assert len(looked_at) <= 81


def test_clean_text_refuses_bad_arguments():
    for value, limit in ((None, 10), (b"abc", 10), ("abc", -1), ("abc", True), ("abc", 1.5)):
        with pytest.raises(ValueError):
            clean_text(value, limit)


def test_protocol_module_does_no_input_or_output():
    source = Path(protocol.__file__).read_text(encoding="utf-8")
    imports = {line.split()[1].split(".")[0] for line in source.splitlines() if line.startswith(("import ", "from "))}
    assert imports <= {"__future__", "hashlib", "hmac", "re", "secrets", "threading", "time", "collections", "typing"}
    names = {node.id for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Name)}
    assert not names & {"open", "print", "input", "eval", "exec", "__import__", "compile"}
