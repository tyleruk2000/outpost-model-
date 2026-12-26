"""The lab's one canonical JSON form, its ASCII variant, and the SHA-256 helpers."""
import hashlib
import math

import pytest

from modellab import canonical


def test_canonical_bytes_sorts_keys_writes_compact_utf8():
    assert canonical.canonical_bytes({"b": "é", "a": [1, None]}) == '{"a":[1,null],"b":"é"}'.encode("utf-8")


def test_canonical_ascii_escapes_everything_past_ascii():
    assert canonical.canonical_ascii({"b": "é🙂", "a": 1}) == b'{"a":1,"b":"\\u00e9\\ud83d\\ude42"}'


def test_the_two_forms_agree_on_ascii_text_and_differ_on_other_text():
    assert canonical.canonical_bytes({"a": "x"}) == canonical.canonical_ascii({"a": "x"})
    assert canonical.canonical_bytes({"a": "é"}) != canonical.canonical_ascii({"a": "é"})


@pytest.mark.parametrize("form", [canonical.canonical_bytes, canonical.canonical_ascii, canonical.digest,
                                  canonical.digest_ascii])
@pytest.mark.parametrize("number", [math.nan, math.inf, -math.inf])
def test_every_form_refuses_numbers_json_cannot_hold(form, number):
    with pytest.raises(ValueError):
        form({"loss": number})


def test_digests_are_the_sha256_of_their_form():
    value = {"z": "é", "a": 2}
    assert canonical.digest(value) == hashlib.sha256(canonical.canonical_bytes(value)).hexdigest()
    assert canonical.digest_ascii(value) == hashlib.sha256(canonical.canonical_ascii(value)).hexdigest()


def test_file_sha256_reads_the_whole_file(tmp_path):
    path = tmp_path / "data.bin"
    data = bytes(range(256)) * 10_000
    path.write_bytes(data)
    assert canonical.file_sha256(path) == hashlib.sha256(data).hexdigest()
    assert canonical.file_sha256(str(path)) == hashlib.sha256(data).hexdigest()
