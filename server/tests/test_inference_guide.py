"""The Inside a reply guide's figures (lab-asr.3, phase 7), tied to the committed records.

`docs/concepts/inference-internals.md` is written from one set of measurements of 28
December 2026 (`server/tests/fixtures/inference/recorded.json`, the lab's own records with the
per-step rows it does not quote taken out). Every number in its prose (code blocks, code spans
and link targets left out) must be one the records hold, worked out from them as the guide
works it out, or one of a few named constants; and the sentences that carry the lead are
rebuilt here from the records, so an edit to either that makes them disagree fails. No
sentence may call the two ways identical, and no ratio is given where the ranges overlap.
"""

import json
import re
import statistics
from pathlib import Path

from modellab.inference import cache_lab

REPO = Path(__file__).resolve().parents[2]
GUIDE = REPO / "docs" / "concepts" / "inference-internals.md"
RECORDED = REPO / "server" / "tests" / "fixtures" / "inference" / "recorded.json"
# The date of the measurements, and the guide's own concept number (docs/concepts/README.md).
CONSTANTS = {"28", "2026"}
NUMBER = re.compile(r"(?<![\w.])\d(?:[\d,]*\d)?(?:\.\d+)?(?:e-\d+)?(?![\w])")


def _recorded() -> dict:
    return json.loads(RECORDED.read_text(encoding="utf-8"))


def _prose(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`]*`", " ", text)
    return re.sub(r"\]\([^)]*\)", "]", text)


def _forms(value) -> set[str]:
    """The ways the guide may write a recorded number: whole, with commas, rounded to 0 to 3
    places, and a small one as a mantissa of one decimal and its power of ten (1.6e-5)."""
    found: set[str] = set()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return found
    if isinstance(value, int) or float(value).is_integer():
        whole = int(value)
        found |= {str(abs(whole)), f"{abs(whole):,}"}
    for places in (0, 1, 2, 3):
        rounded = round(abs(float(value)), places)
        found |= {f"{rounded:.{places}f}", f"{rounded:,.{places}f}"}
    if 0 < abs(value) < 1e-3:
        mantissa, power = f"{abs(value):.1e}".split("e")
        found.add(f"{mantissa}e-{int(power[1:])}")
    return found


def _walk(value, out: set[str]) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _walk(item, out)
    elif isinstance(value, list):
        for item in value:
            _walk(item, out)
    else:
        out |= _forms(value)


def _kept(record: dict, cache: bool) -> list[dict]:
    return [rep for rep in record["result"]["repetitions"] if rep["cache"] is cache and not rep["warmup"]]


def _reply_figures(record: dict) -> dict:
    """Section 3 as the guide reads it: each way's reply total (median, lowest, highest) and its
    later steps' forward time (the median of each repetition's median)."""
    out = {}
    for cache in (True, False):
        kept = _kept(record, cache)
        totals = [rep["total_ms"] for rep in kept]
        out[cache] = {"total": cache_lab.median(totals), "low": min(totals), "high": max(totals),
                      "later": cache_lab.median([statistics.median(rep["later_forward_ms"]) for rep in kept])}
    return out


def _loads(recorded: dict) -> list[float]:
    return [reading[0] for record in recorded["records"].values()
            for reading in (record["conditions"]["load_before"], record["conditions"]["load_after"])]


def _allowed() -> set[str]:
    recorded = _recorded()
    allowed = set(CONSTANTS)
    _walk(recorded, allowed)
    for key in ("char-3-cpu-1", "char-3-cpu-4", "char-3-mps-1", "bpe-3-cpu-1"):
        _walk(_reply_figures(recorded["records"][key]), allowed)
    loads = _loads(recorded)
    allowed |= _forms(min(loads)) | _forms(max(loads))
    return allowed


def test_every_number_in_the_guide_is_in_the_records_or_worked_out_from_them():
    prose = _prose(GUIDE.read_text(encoding="utf-8"))
    allowed = _allowed()
    stray = sorted({number for number in NUMBER.findall(prose) if number not in allowed})
    assert stray == [], f"numbers in the guide that the records do not hold: {stray}"


def test_the_guard_finds_a_changed_figure():
    allowed = _allowed()
    assert "34.3" in allowed and "8,318" in allowed and "1.6e-5" in allowed
    assert "34.4" not in allowed and "8,319" not in allowed


def test_the_lead_is_rebuilt_from_the_records():
    text = " ".join(GUIDE.read_text(encoding="utf-8").split())
    recorded = _recorded()["records"]
    one = _reply_figures(recorded["char-3-cpu-1"])
    assert (f"{one[True]['later']:.2f} ms against {one[False]['later']:.2f} ms for a step's forward pass, and "
            f"{one[True]['total']:.1f} ms against {one[False]['total']:.1f} ms for a 64-token reply") in text
    assert (f"the cached reply took a median of {one[True]['total']:.1f} ms ({one[True]['low']:.1f} to "
            f"{one[True]['high']:.1f}) and the uncached one {one[False]['total']:.1f} ms ({one[False]['low']:.1f} to "
            f"{one[False]['high']:.1f})") in text
    # On MPS the ranges overlap, so the guide gives no ratio there, and says so.
    mps = _reply_figures(recorded["char-3-mps-1"])
    assert mps[True]["low"] <= mps[False]["high"] and mps[False]["low"] <= mps[True]["high"]
    assert "On the Mac's GPU (MPS) the two ways' ranges overlapped, so no difference could be measured there" in text
    batch = recorded["char-6-cpu-1"]["result"]["summary"]["by_batch_size"]
    sixteen = next(row for row in batch if row["batch_size"] == 16)
    assert sixteen["comparison"]["overlap"] is False
    assert (f"Sixteen prompts written together gave a median of {sixteen['together']['tokens_per_second']['median']:,.0f} "
            f"tokens a second, against {sixteen['alone']['tokens_per_second']['median']:,.0f}") in text
    assert f"a ratio of {sixteen['comparison']['ratio']:.1f}" in text
    one_row = next(row for row in batch if row["batch_size"] == 1)
    assert one_row["comparison"]["overlap"] is True
    nine = recorded["bpe-9-cpu-1"]["result"]["tally"]
    assert nine["forced"]["valid"] == nine["forced"]["shaped"] == nine["replies"] == 16 and nine["forced"]["right"] == 0
    assert "wrote 16 replies out of 16 that were valid and had the shape, and none of them held the right values" in text
    assert nine["free"]["valid"] == 0 and nine["forced"]["cut_off"] == 0


def test_what_the_guide_says_of_sections_2_5_and_9_is_what_was_recorded():
    text = " ".join(GUIDE.read_text(encoding="utf-8").split())
    recorded = _recorded()["records"]
    rows = {row["length"]: row for row in recorded["char-2-cpu-1"]["result"]["summary"]["by_length"]}
    longest = rows[126]
    assert (f"the first step took a median of {longest['first_cached']['median']:.3f} ms with the cache and "
            f"{longest['first_uncached']['median']:.3f} ms without") in text
    assert f"{longest['second_step']['ratio']:.1f} times as long" in text
    assert rows[8]["second_step"]["overlap"] is True
    five = recorded["char-5-cpu-1"]["result"]
    position = five["position"]
    for kind in ("keys", "values"):
        rows5 = five["difference"][kind]
        assert all(max(row[:position]) == 0 for row in rows5)  # exactly the same before the change
        assert [index for index, value in enumerate(rows5[0]) if value != 0] == [position]
        assert all(all(value != 0 for value in row[position:]) for row in rows5[1:])
    assert five["worst_gap"]["gap"] == 0.0 and five["summary"]["comparison"]["overlap"] is True
    assert f"Position {position} of a {five['positions']['rebuild']}-token prompt was changed" in text
    char = recorded["char-9-cpu-1"]["result"]["feasibility"]
    assert char["feasible"] is False and char["message"] in text
    first = recorded["bpe-9-cpu-1"]["result"]["replies"][0]
    assert first["checks"]["forced"] == {"valid": True, "shaped": True, "right": False}
    assert f"`{first['forced']}`" in GUIDE.read_text(encoding="utf-8")


def test_no_sentence_calls_the_two_ways_identical():
    assert "identical" not in _prose(GUIDE.read_text(encoding="utf-8")).replace(
        '"Cached and uncached replies are identical."', "")
    assert "valid JSON" not in _prose(GUIDE.read_text(encoding="utf-8")).replace("Forcing valid JSON", "")


def _measured() -> dict[str, str]:
    """Every measured figure the guide quotes, each worked out from its own record and written as
    the guide writes it. (The check above lets a number through if it is anywhere in the records,
    which hold thousands of per-step times, so a figure changed to another recorded value would
    pass it; this list ties each one to where it comes from.)"""
    records = _recorded()["records"]
    out: dict[str, str] = {}

    def put(name, text):
        out[text] = name

    three = {key: _reply_figures(records[key]) for key in ("char-3-cpu-1", "char-3-cpu-4", "char-3-mps-1")}
    one = three["char-3-cpu-1"]
    put("later step, cached", f"{one[True]['later']:.2f}")
    put("later step, uncached", f"{one[False]['later']:.2f}")
    for key, figures in three.items():
        for cache in (True, False):
            for part in ("total", "low", "high"):
                put(f"{key} {cache} {part}", f"{figures[cache][part]:.1f}")
    same = records["char-3-cpu-1"]["result"]["same"]["worst_gap"]
    put("section 3 worst gap", _forms(same["gap"]).intersection({"1.6e-5"}).pop())
    put("section 3 largest score", f"{same['largest_logit']:.2f}")
    two = records["char-2-cpu-1"]["result"]["summary"]
    longest = next(row for row in two["by_length"] if row["length"] == 126)
    for part in ("first_cached", "first_uncached", "second_cached", "second_uncached"):
        put(f"section 2 {part}", f"{longest[part]['median']:.3f}")
    put("section 2 ratio", f"{longest['second_step']['ratio']:.1f}")
    put("section 2 fixed", f"{two['fit']['fixed']:.3f}")
    put("section 2 per position", f"{two['fit']['per_position']:.3f}")
    four = records["char-3-cpu-1"]["result"]["cache"]
    for part in ("bytes", "bytes_per_token_formula", "full_context_bytes", "weights_bytes"):
        put(f"section 4 {part}", f"{four[part]:,}")
    five = records["char-5-cpu-1"]["result"]["summary"]
    put("section 5 reuse", f"{five['reuse']['median']:.3f}")
    put("section 5 rebuild", f"{five['rebuild']['median']:.3f}")
    batch = {row["batch_size"]: row for row in records["char-6-cpu-1"]["result"]["summary"]["by_batch_size"]}
    for way in ("together", "alone"):
        for part in ("median", "min", "max"):
            put(f"section 6 {way} {part}", f"{batch[16][way]['tokens_per_second'][part]:,.0f}")
    put("section 6 ratio", f"{batch[16]['comparison']['ratio']:.1f}")
    put("section 6 step, 16", f"{batch[16]['together']['step_wait_ms']['median']:.2f}")
    put("section 6 step, 1", f"{batch[1]['together']['step_wait_ms']['median']:.2f}")
    put("section 6 worst gap", _forms(batch[16]["same"]["worst_gap"]["gap"]).intersection({"3.5e-5"}).pop())
    for row in records["char-8-cpu-1"]["result"]["by_setting"]:
        put(f"section 8 distinct-2 {row['settings']}", f"{row['summary']['distinct_2']:.3f}")
        put(f"section 8 surprise {row['settings']}", f"{row['summary']['mean_surprise_bits']['median']:.3f}")
    nine = records["bpe-9-cpu-1"]["result"]
    put("section 9 allowed sets", f"{nine['preparation_ms']:.1f}")
    put("section 9 mask", f"{nine['summary']['forced_mask_ms']['median']:.3f}")
    put("section 9 forward", f"{nine['summary']['forced_forward_ms']['median']:.3f}")
    loads = _loads(_recorded())
    put("lowest load", f"{min(loads):.1f}")
    put("highest load", f"{max(loads):.1f}")
    for key, value in (("char parameters", records["char-3-cpu-1"]), ("bpe parameters", records["bpe-3-cpu-1"])):
        put(key, f"{value['result']['machine']['parameters']:,}" if "parameters" in value["result"].get("machine", {})
            else f"{value['run']['parameters']:,}")
    return out


def test_every_measured_figure_in_the_guide_is_worked_out_from_its_own_record():
    prose = _prose(GUIDE.read_text(encoding="utf-8"))
    measured = _measured()
    # A figure with a decimal point or a thousands comma is a measurement (or a size worked out
    # from one); whole numbers without a comma are settings, counts and dates, checked above.
    quoted = {number for number in NUMBER.findall(prose) if "." in number or "," in number}
    settings = {"0.7", "0.9", "1,500"}  # section 8's settings and the updates each model was trained for
    assert sorted(quoted - set(measured) - settings) == []
