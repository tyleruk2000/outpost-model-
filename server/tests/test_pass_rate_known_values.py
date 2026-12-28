"""The web's copy of the shared pass-rate known values equals the server's.

`web/src/components/passRateKnownValues.json` is what the web twin of `wilson` and `rate`
(`passRateStats.ts`) is tested against; `server/modellab/evaluation/known_values.json` is
what `stats.py` is tested against (the evaluation lesson's design, "The shared pass-rate
component"). They must be one file's content, so the two sides prove the same numbers.

The web display (phase 1b) was built beside the server statistics (phase 1). Until the
server's evaluation package exists, only the web copy's own shape is checked; once
`stats.py` is there, the server's file must exist and equal the web copy, with no skip.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
WEB = REPO / "web" / "src" / "components" / "passRateKnownValues.json"
SERVER_PACKAGE = REPO / "server" / "modellab" / "evaluation"
SERVER = SERVER_PACKAGE / "known_values.json"


def test_the_web_copy_holds_what_the_web_tests_read() -> None:
    known = json.loads(WEB.read_text(encoding="utf-8"))
    assert known["min_n"] == 5
    assert known["z95"] == 1.959963984540054
    assert len(known["wilson"]) >= 8
    assert {row["reason"] for row in known["rate"]} == {None, "nothing-scored", "too-few", "same-request"}
    assert {row["verdict"] for row in known["paired"]} >= {"a-more", "cannot-tell", "edge"}


def test_the_web_copy_equals_the_server_file() -> None:
    if not (SERVER_PACKAGE / "stats.py").is_file():
        pytest.skip("the server statistics (evaluation phase 1) are not in this tree yet")
    assert SERVER.is_file(), "stats.py is here but its known_values.json is not"
    assert json.loads(WEB.read_text(encoding="utf-8")) == json.loads(SERVER.read_text(encoding="utf-8")), (
        "copy server/modellab/evaluation/known_values.json over web/src/components/passRateKnownValues.json"
    )
