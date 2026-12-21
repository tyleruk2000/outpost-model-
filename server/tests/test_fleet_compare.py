"""Comparing a run made here with runs made on machines (task 12 of
`docs/superpowers/plans/2026-12-20-fleet-of-machines.md`; the design's "Honest comparison
across unlike hardware").

The measures are worked out by hand on made-up rows; the route reads local runs and the
copies this lab keeps, never a machine; a hostile copy (strings for numbers, 10^300,
negative, repeated or unsorted steps, more rows than a copy holds) is set aside row by
row or read as damaged, and never breaks the answer or takes long.
"""

import json
import time

import pytest

from modellab.fleet import compare, remote_runs
from modellab.fleet.remote_runs import fleet_folder, write_json
from test_fleet_send import PAGE, make_run, pair, send_run, wait_for  # noqa: F401 (pair is a fixture)

MACHINE = "ab" * 16
REMOTE = "0123456789ab"
HASH = {"train": "1" * 64, "validation": "2" * 64, "tokeniser": "3" * 64}


def steps(durations, *, start=1, tokens=100):
    return [{"type": "run.step", "step": start + index, "loss": 3.0 - index * 0.01, "step_duration_s": duration,
             "tokens_per_s": tokens / duration, "input_tokens": tokens} for index, duration in enumerate(durations)]


def evals(pairs):
    return [{"type": "run.eval", "step": step, "train_loss": loss + 0.1, "val_loss": loss, "sample": "x"}
            for step, loss in pairs]


# ---------------------------------------------------------------- the measures by hand


def test_median_after_warm_up_leaves_out_the_first_ten_steps():
    # Steps 1 to 10 take 1 s (warm-up, left out); steps 11 to 15 take 0.5, 0.25, 0.5, 0.2, 0.4 s.
    rows = compare.clean_rows(steps([1.0] * 10 + [0.5, 0.25, 0.5, 0.2, 0.4])).steps
    # tokens/s after warm-up: 200, 400, 200, 500, 250; median 250.
    assert compare.median_after_warmup(rows) == pytest.approx(250.0)
    assert compare.median_after_warmup(rows, skip=12) == pytest.approx(250.0)  # steps 13 to 15: 200, 500, 250
    # even count: the mean of the middle two (steps 11 to 14: 200, 400, 200, 500 -> 300)
    assert compare.median_after_warmup(compare.clean_rows(steps([1.0] * 10 + [0.5, 0.25, 0.5, 0.2])).steps) \
        == pytest.approx(300.0)


def test_median_after_warm_up_needs_an_eleventh_step():
    assert compare.median_after_warmup(compare.clean_rows(steps([0.1] * 10)).steps) is None
    assert compare.median_after_warmup([]) is None
    assert compare.median_after_warmup(compare.clean_rows(steps([0.1] * 11)).steps) == pytest.approx(1000.0)


def test_harmonic_mean_is_tokens_over_time_as_the_run_summary_is():
    rows = compare.clean_rows(steps([1.0, 0.5, 0.25])).steps  # 100, 200, 400 tokens/s
    assert compare.mean_tokens_per_s(rows) == pytest.approx(3 / (1 / 100 + 1 / 200 + 1 / 400))
    assert compare.mean_tokens_per_s([]) is None


def test_step_time_to_a_loss_sums_step_seconds_up_to_the_first_evaluation_at_or_below_it():
    rows = compare.clean_rows(steps([0.5, 0.25, 0.125, 1.0, 2.0, 4.0]) + evals([(2, 3.0), (4, 2.5), (6, 2.0)]))
    assert compare.step_time_to_loss(rows.steps, rows.evals, 2.5) == pytest.approx(0.5 + 0.25 + 0.125 + 1.0)
    assert compare.step_time_to_loss(rows.steps, rows.evals, 2.7) == pytest.approx(0.5 + 0.25 + 0.125 + 1.0)
    assert compare.step_time_to_loss(rows.steps, rows.evals, 3.0) == pytest.approx(0.75)
    assert compare.step_time_to_loss(rows.steps, rows.evals, 2.0) == pytest.approx(7.875)
    assert compare.step_time_to_loss(rows.steps, rows.evals, 1.9) is None  # never reached


def test_step_time_to_a_loss_is_unknown_when_a_step_before_it_is_missing():
    rows = compare.clean_rows([row for row in steps([0.5] * 4) if row["step"] != 2] + evals([(4, 2.0)]))
    assert compare.step_time_to_loss(rows.steps, rows.evals, 2.0) is None
    rows = compare.clean_rows([{**row, "step_duration_s": None} if row["step"] == 3 else row
                               for row in steps([0.5] * 4)] + evals([(4, 2.0)]))
    assert compare.step_time_to_loss(rows.steps, rows.evals, 2.0) is None


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "1.0", 1e300, -1.0, True, None, [], {}, 0])
def test_a_step_row_with_an_unusable_number_is_set_aside(bad):
    good = steps([0.5] * 3)
    rows = compare.clean_rows([good[0], {**good[1], "step_duration_s": bad, "tokens_per_s": bad}, good[2]])
    # The loss is still usable, so the step is kept, without its time.
    assert [row["step"] for row in rows.steps] == [1, 2, 3]
    assert rows.steps[1]["step_duration_s"] is None and rows.steps[1]["tokens_per_s"] is None
    if bad == 0:
        return  # a loss of 0 is a loss
    rows = compare.clean_rows([good[0], {**good[1], "loss": bad}, good[2]])
    assert [row["step"] for row in rows.steps] == [1, 3] and rows.set_aside == 1


@pytest.mark.parametrize("step", [-1, "2", 2.0, True, None, 10**12])
def test_a_row_with_an_unusable_step_is_set_aside(step):
    rows = compare.clean_rows([{**steps([0.5])[0], "step": step}, *evals([(1, 2.0)])[:0]])
    assert rows.steps == [] and rows.set_aside == 1


def test_unsorted_and_repeated_steps_are_sorted_and_the_repeat_set_aside():
    good = steps([0.5, 0.25, 0.125])
    rows = compare.clean_rows([good[2], good[0], {**good[0], "loss": 9.0}, good[1]] + evals([(3, 2.0), (3, 1.0)]))
    assert [row["step"] for row in rows.steps] == [1, 2, 3]
    assert rows.steps[0]["loss"] == good[0]["loss"]  # the first row of a step is kept
    assert [row["val_loss"] for row in rows.evals] == [2.0]
    assert rows.set_aside == 2


# ---------------------------------------------------------------- ids, versions, settings


@pytest.mark.parametrize("text", ["aaaaaaaaaaaa,bbbbbbbbbbbb", f"aaaaaaaaaaaa,m:{MACHINE}:{REMOTE}",
                                  f"m:{MACHINE}:{REMOTE},m:{'cd' * 16}:{REMOTE}"])
def test_ids_in_full_match_forms_are_read(text):
    parsed = compare.parse_ids(text)
    assert [entry.key for entry in parsed] == text.split(",")


def test_a_repeated_id_is_read_once():
    assert [entry.key for entry in compare.parse_ids("aaaaaaaaaaaa,bbbbbbbbbbbb,aaaaaaaaaaaa")] == \
        ["aaaaaaaaaaaa", "bbbbbbbbbbbb"]


@pytest.mark.parametrize("text", [
    "", "aaaaaaaaaaaa", "aaaaaaaaaaaa,AAAAAAAAAAAA", "aaaaaaaaaaaa,bbbbbbbbbbb", "aaaaaaaaaaaa, bbbbbbbbbbbb",
    f"aaaaaaaaaaaa,m:{MACHINE}", f"aaaaaaaaaaaa,m:{MACHINE}:{REMOTE}:x", f"aaaaaaaaaaaa,M:{MACHINE}:{REMOTE}",
    f"aaaaaaaaaaaa,m:{MACHINE[:-1]}:{REMOTE}", "aaaaaaaaaaaa,../../etc", "aaaaaaaaaaaa,bbbbbbbbbbbb,",
    "aaaaaaaaaaaa,bbbbbbbbbbbb\n", ",".join(f"{index:012x}" for index in range(9)), "a" * 5000,
])
def test_anything_else_is_refused_with_a_true_message(text):
    with pytest.raises(Exception) as refused:
        compare.parse_ids(text)
    assert getattr(refused.value, "code", None) == "compare_ids"
    assert refused.value.status == 422


@pytest.mark.parametrize(("versions", "state"), [
    (["0.1.0+658a1609", "0.1.0+658a1609"], "same"),
    (["0.1.0+658a1609", "0.1.0+658a1609e2f1"], "same"),  # git's short form and the archive's 12 hex
    (["0.1.0+658a1609", "0.1.0+41c5934f"], "differ"),
    (["0.1.0", "0.1.0"], "unknown"),
    (["0.1.0+658a1609", "0.1.0"], "unknown"),
    (["0.1.0+658a1609", None], "unknown"),
    (["0.1.0+658a1609", "0.1.0+NOTHEX"], "unknown"),
])
def test_lab_versions_differ_only_when_both_name_a_commit_and_they_differ(versions, state):
    assert compare.versions_state(versions) == state


def test_same_settings_ignores_only_the_device():
    a = {"n_layer": 2, "seed": 0, "device": "auto", "learning_rate": 0.003}
    checked, differ = compare.settings_compared([a, {**a, "device": "cpu"}])
    assert differ == [] and "device" not in checked and {"n_layer", "seed", "learning_rate"} <= set(checked)
    for name, value in (("seed", 1), ("learning_rate", 0.0030000001), ("n_layer", 3)):
        assert compare.settings_compared([a, {**a, name: value}])[1] == [name]
    assert compare.settings_compared([a, {k: v for k, v in a.items() if k != "seed"}])[1] == ["seed"]


# ---------------------------------------------------------------- the route, on real runs


def test_a_local_run_and_its_copy_from_a_machine_are_compared_from_files_only(pair):
    run_id = make_run(pair.control, steps=14, eval_interval=7, checkpoint_interval=14)
    remote = send_run(pair, run_id)["remote_run"]["run_id"]

    def followed():
        body = pair.client.get(f"/api/fleet/runs/{pair.machine}/{remote}/progress", headers=PAGE).json()
        return body if body["run"]["settled"] and not any(body["more"].values()) else None

    wait_for(followed, timeout=90, interval=0.1)
    pair.seen.clear()
    answer = pair.client.get(f"/api/fleet/compare?ids={run_id},m:{pair.machine}:{remote}")
    assert answer.status_code == 200, answer.text
    assert pair.exchanges() == []  # read from the copy; no machine was asked
    body = answer.json()
    here, there = body["runs"]
    assert here["where"] == "here" and here["run_id"] == run_id and here["machine"] is None
    assert there["where"] == "machine" and there["machine"]["name"] == "Desk" and there["run_id"] == remote
    assert there["machine"]["heard_at"] and there["machine"]["removed"] is False
    assert there["status"] == "finished" and there["rows"]["steps"] == 14 and there["rows"]["complete"] is True
    assert body["like_for_like"]["settings_differ"] == [], body["like_for_like"]
    assert body["like_for_like"]["same_settings"] is True and body["like_for_like"]["same_data"] is True
    assert {"seed", "n_layer", "learning_rate", "batch_size"} <= set(body["like_for_like"]["settings_checked"])
    assert "device" not in body["like_for_like"]["settings_checked"]
    assert body["reasons"] == []
    # The same computer, the same code and settings: the losses are identical.
    match = body["losses"][0]
    assert match["run"] == f"m:{pair.machine}:{remote}" and match["against"] == run_id
    assert match["steps_compared"] == 14 and match["evals_compared"] == 2 and match["identical"] is True
    assert body["versions"]["state"] in ("same", "unknown")
    for run in body["runs"]:
        assert run["environment"]["threads"] >= 1 and run["summary"]["device"] == "cpu"
        measures = run["measures"]
        assert measures["median_tokens_per_s_after_warmup"] > 0 and measures["steps_after_warmup"] == 4
        assert measures["mean_tokens_per_s"] > 0
    # The default target is the higher final validation loss, and both reach it.
    finals = [run["final_val_loss"] for run in body["runs"]]
    assert body["target"]["value"] == max(finals) and body["target"]["default"] == max(finals)
    assert all(run["measures"]["step_time_to_target"] > 0 for run in body["runs"])
    # Worked by hand from the local run's own files.
    rows = [json.loads(line) for line in
            (pair.control.data_dir / "runs" / run_id / "metrics.jsonl").read_text().splitlines()]
    step_rows = [row for row in rows if row["type"] == "run.step"]
    reached = min(row["step"] for row in rows if row["type"] == "run.eval" and row["val_loss"] <= max(finals))
    assert here["measures"]["step_time_to_target"] == pytest.approx(
        sum(row["step_duration_s"] for row in step_rows if row["step"] <= reached))
    assert here["measures"]["target_reached_at_step"] == reached
    chosen = pair.client.get(f"/api/fleet/compare?ids={run_id},m:{pair.machine}:{remote}&target=0.0001").json()
    assert chosen["target"]["value"] == 0.0001 and chosen["runs"][0]["measures"]["step_time_to_target"] is None
    # Evaluations of the copy come back for the chart, with the tokens per step.
    assert [row["step"] for row in there["evals"]] == [7, 14]
    assert there["tokens_per_step"] == 4 * 64


def test_two_local_runs_that_differ_are_not_like_for_like(pair):
    first = make_run(pair.control)
    second = make_run(pair.control, seed=1)
    body = pair.client.get(f"/api/fleet/compare?ids={first},{second}").json()
    assert body["like_for_like"]["same_settings"] is False
    assert body["like_for_like"]["settings_differ"] == ["seed"]
    assert {"code": "different_settings", "run": None} in body["reasons"]


def test_an_id_this_lab_has_no_copy_of_has_its_own_words(lab):
    answer = lab.client.get(f"/api/fleet/compare?ids=m:{MACHINE}:{REMOTE},aaaaaaaaaaaa")
    assert answer.status_code == 404
    error = answer.json()["error"]
    assert error["code"] == "fleet_remote_run_unknown" and error["entry"] == f"m:{MACHINE}:{REMOTE}"
    refused = lab.client.get("/api/fleet/compare?ids=aaaaaaaaaaaa,nonsense")
    assert (refused.status_code, refused.json()["error"]["code"]) == (422, "compare_ids")
    missing = lab.client.get("/api/fleet/compare?ids=aaaaaaaaaaaa,bbbbbbbbbbbb")
    assert missing.status_code == 404 and missing.json()["error"]["entry"] == "aaaaaaaaaaaa"
    for target in ("nan", "inf", "-1", "1e400", "x"):
        bad = lab.client.get(f"/api/fleet/compare?ids=aaaaaaaaaaaa,bbbbbbbbbbbb&target={target}")
        assert bad.status_code == 422, target


# ---------------------------------------------------------------- hostile copies


def _copy(data_dir, lines: list[bytes], *, rows: int | None = None, report: dict | None = None, **status):
    remote_runs.create(data_dir, machine=MACHINE, machine_name="Pi", run_id=REMOTE, from_run="aaaaaaaaaaaa",
                       request_id="c" * 32, settings={"n_layer": 2, "seed": 0}, data=HASH, private=False, sent_at=1)
    data = b"".join(lines)
    with fleet_folder(data_dir, remote_runs.RUNS, MACHINE, REMOTE, create=False) as folder:
        with folder.open(remote_runs.METRICS, "wb", permissions=0o600) as file:
            file.write(data)
        kept = remote_runs._empty_status()
        kept.update(status)
        kept["report"] = report
        kept["heard_at"] = 1_700_000_000
        kept["metrics"] = {"rows": len(lines) if rows is None else rows, "bytes": len(data), "last": None}
        write_json(folder, remote_runs.STATUS, kept)


def _line(row) -> bytes:
    return json.dumps({"fetched_at": 1, "row": row}).encode() + b"\n"


def _shown(lab):
    """The copy as the comparison reads it, alone (a second entry would only repeat it)."""
    entry = compare.read_remote(lab.data_dir, MACHINE, REMOTE)
    return entry, compare.compare_entries([entry], target=None)


def test_a_hostile_copy_cannot_break_the_comparison(lab):
    rows = [
        {"type": "run.step", "step": 3, "loss": 2.0, "step_duration_s": 0.5, "tokens_per_s": 200.0},
        {"type": "run.step", "step": 1, "loss": 2.2, "step_duration_s": 1e300, "tokens_per_s": 1e-300},
        {"type": "run.step", "step": 1, "loss": 2.1, "step_duration_s": 0.5, "tokens_per_s": 200.0},
        {"type": "run.step", "step": 2, "loss": 1e300, "step_duration_s": 0.5, "tokens_per_s": 200.0},
        {"type": "run.eval", "step": 3, "train_loss": 2.0, "val_loss": 1.9, "sample": "<img src=x onerror=alert(1)>"},
    ]
    _copy(lab.data_dir, [_line(row) for row in rows])
    entry, body = _shown(lab)
    run = body["runs"][0]
    assert [row["step"] for row in entry.rows.steps] == [1, 3]
    assert entry.rows.steps[0]["loss"] == 2.2 and entry.rows.steps[0]["step_duration_s"] is None
    assert run["rows"]["set_aside"] == 2 and run["rows"]["complete"] is False
    assert run["measures"]["step_time_to_target"] is None
    assert run["evals"][0]["sample"] == "<img src=x onerror=alert(1)>"  # text, shown as text
    json.dumps(body, allow_nan=False)  # finite numbers only: no NaN or Infinity reaches the page


def test_strings_shaped_like_numbers_make_the_copy_read_as_damaged(lab):
    rows = [{"type": "run.step", "step": 1, "loss": 2.0, "step_duration_s": 0.5},
            {"type": "run.step", "step": 2, "loss": "NaN", "step_duration_s": 0.5},
            {"type": "run.step", "step": 3, "loss": 2.0, "step_duration_s": 0.5}]
    _copy(lab.data_dir, [_line(row) for row in rows])
    _, body = _shown(lab)
    run = body["runs"][0]
    assert run["rows"]["damaged"] is True and run["rows"]["steps"] == 1
    assert {"code": "copy_damaged", "run": f"m:{MACHINE}:{REMOTE}"} in body["reasons"]
    nan = [b'{"fetched_at": 1, "row": {"type": "run.step", "step": 1, "loss": NaN}}\n']
    _copy(lab.data_dir, nan)
    _, body = _shown(lab)
    assert body["runs"][0]["rows"]["damaged"] is True and body["runs"][0]["rows"]["steps"] == 0
    json.dumps(body, allow_nan=False)


def test_a_copy_claiming_a_million_rows_is_read_only_to_its_caps_and_quickly(lab):
    line = _line({"type": "run.step", "step": 1, "loss": 2.0, "step_duration_s": 0.5, "tokens_per_s": 2.0})
    lines = [line.replace(b'"step": 1,', f'"step": {index},'.encode()) for index in range(1, 300_001)]
    _copy(lab.data_dir, lines, rows=1_000_000)
    started = time.monotonic()
    _, body = _shown(lab)
    assert time.monotonic() - started < 30
    run = body["runs"][0]
    assert run["rows"]["steps"] == remote_runs.MAX_METRIC_ROWS
    assert run["rows"]["capped"] is True and run["rows"]["complete"] is False
    assert {"code": "copy_capped", "run": f"m:{MACHINE}:{REMOTE}"} in body["reasons"]


def test_many_evaluations_are_thinned_for_the_page(lab):
    rows = [{"type": "run.eval", "step": index, "train_loss": 2.0, "val_loss": 2.0, "sample": "s" * 4000}
            for index in range(1, 5001)]
    _copy(lab.data_dir, [_line(row) for row in rows])
    _, body = _shown(lab)
    shown = body["runs"][0]["evals"]
    assert len(shown) <= compare.MAX_EVALS and shown[-1]["step"] == 5000 and shown[0]["step"] == 1
    assert body["runs"][0]["evals_thinned"] is True


# ---------------------------------------------------------------- review, 21 December 2026


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_an_integer_too_large_for_a_float_is_set_aside_not_a_crash(huge):
    # A run's own metrics file edited on disk can hold any integer JSON allows.
    good = steps([0.5] * 2)
    rows = compare.clean_rows([good[0], {**good[1], "loss": huge}])
    assert [row["step"] for row in rows.steps] == [1] and rows.set_aside == 1
    rows = compare.clean_rows([good[0], {**good[1], "step_duration_s": huge, "tokens_per_s": huge}])
    assert rows.steps[1]["step_duration_s"] is None and rows.steps[1]["tokens_per_s"] is None
    rows = compare.clean_rows(evals([(1, 2.0)]) + [{**evals([(2, 2.0)])[0], "val_loss": huge}])
    assert [row["step"] for row in rows.evals] == [1] and rows.set_aside == 1


def test_a_copy_edited_to_hold_an_integer_too_large_for_a_float_reads_as_damaged(lab):
    good = _line({"type": "run.step", "step": 1, "loss": 2.0, "step_duration_s": 0.5, "tokens_per_s": 2.0})
    huge = b'{"fetched_at": 1, "row": {"type": "run.step", "step": 2, "loss": 1' + b"0" * 400 + b"}}\n"
    _copy(lab.data_dir, [good, huge])
    _, body = _shown(lab)
    assert body["runs"][0]["rows"]["damaged"] is True and body["runs"][0]["rows"]["steps"] == 1
    answer = lab.client.get(f"/api/fleet/runs/{MACHINE}/{REMOTE}/copy")
    assert answer.status_code == 200, answer.text


def test_speed_is_not_worked_out_from_only_some_of_the_steps():
    # A step whose speed is unusable would leave the mean and the median over the rest
    # only, a number for part of the run presented as the whole run's.
    good = steps([0.5] * 12)
    rows = compare.clean_rows([*good[:11], {**good[11], "tokens_per_s": "fast"}]).steps
    assert compare.mean_tokens_per_s(rows) is None
    assert compare.median_after_warmup(rows) is None
    rows = compare.clean_rows([{**good[0], "tokens_per_s": None}, *good[1:]]).steps
    assert compare.mean_tokens_per_s(rows) is None and compare.median_after_warmup(rows) is None


def test_comparisons_are_worked_out_one_at_a_time(monkeypatch):
    # Eight full copies take about a gigabyte and most of a minute to read (measured on
    # 21 December 2026); a page that asks again as a target is typed must not make that
    # several gigabytes at once.
    import threading

    inside, most = 0, 0
    lock = threading.Lock()

    def slow(state, wanted):
        nonlocal inside, most
        with lock:
            inside += 1
            most = max(most, inside)
        time.sleep(0.05)
        with lock:
            inside -= 1
        raise compare.FleetError("stop", "stop", "stop", status=404)

    monkeypatch.setattr(compare, "_read", slow)
    threads = [threading.Thread(target=lambda: pytest.raises(compare.FleetError, compare.compare, None,
                                                               "aaaaaaaaaaaa,bbbbbbbbbbbb")) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert most == 1
