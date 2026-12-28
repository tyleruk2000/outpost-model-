"""The web's copy of the shared pass-rate known values is the server's file, byte for byte.

`server/modellab/evaluation/known_values.json` is the source: `stats.py` is tested against
it (`test_evaluation_stats.py`). `web/src/components/passRateKnownValues.json` is what the
web twin of `wilson` and `rate` (`passRateStats.ts`) and the words are tested against, so
both sides prove the same numbers (the evaluation lesson's design, "The shared pass-rate
component").

Without `MODELLAB_WRITE_PASS_RATE_KNOWN_VALUES=1` the web copy is compared with the
server's file and the test fails when they differ. With it the server's file is copied
over the web copy:

    cd server && MODELLAB_WRITE_PASS_RATE_KNOWN_VALUES=1 uv run --offline pytest tests/test_pass_rate_known_values.py -q -n0
"""

import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WEB = REPO / "web" / "src" / "components" / "passRateKnownValues.json"
SERVER = REPO / "server" / "modellab" / "evaluation" / "known_values.json"


def test_the_web_copy_is_the_server_file():
    source = SERVER.read_bytes()
    if os.environ.get("MODELLAB_WRITE_PASS_RATE_KNOWN_VALUES") == "1":
        WEB.write_bytes(source)
    assert WEB.read_bytes() == source, (
        "the web copy differs from server/modellab/evaluation/known_values.json; remake it with "
        "MODELLAB_WRITE_PASS_RATE_KNOWN_VALUES=1 (see this file's docstring)")


def test_the_file_holds_what_the_web_tests_read():
    known = json.loads(SERVER.read_text(encoding="utf-8"))
    assert known["min_n"] == 5
    assert known["z95"] == 1.959963984540054
    assert len(known["wilson"]) >= 8
    # Every reason, including nothing scored before the same request (0 of 0 repeats).
    assert {row["reason"] for row in known["rate"]} == {None, "nothing-scored", "too-few", "same-request"}
    assert any(row["n"] == 0 and row["unit"] == "same-request" and row["reason"] == "nothing-scored"
               for row in known["rate"])
    # Every rate row carries its interval's ends (null when none may be shown).
    assert all(("low" in row and "high" in row) for row in known["rate"])
    assert {row["verdict"] for row in known["paired"]} >= {"a-more", "b-more", "cannot-tell", "edge"}
