"""The gateway lesson's real runs (lab-4gh.8 phase 5): the writer, and the saved file.

`modellab.agents.gateway.evidence` records the runs through a lab's own routes and builds
`web/src/features/agents/gatewayEvidence.json` from what they answered. Here the recorder
runs through the real routes in front of the tests' fake Ollama (so no figure here is a
real model's), and the saved file is checked: its shape, that it names no folder, and that
every experiment's summary is what the server's own `summarise` makes from its log lines,
so no figure in it can have been typed.
"""

import json
import subprocess
from pathlib import Path

import pytest

from modellab.agents.gateway import evidence, experiments
from test_gateway_routes import FALLBACK, FIRST, gw, lab  # noqa: F401 - gw and lab are fixtures

REPO = Path(__file__).resolve().parents[2]
SAVED = REPO / "web" / "src" / "features" / "agents" / "gatewayEvidence.json"


class Through:
    """The lab's TestClient as the recorder's client (it takes the same calls httpx's does)."""

    def __init__(self, client):
        self.client = client

    def get(self, path, **kw):
        return self.client.get(path, **kw)

    def post(self, path, **kw):
        return self.client.post(path, **kw)

    def put(self, path, **kw):
        return self.client.put(path, **kw)


def _connected(lab, monkeypatch):
    models = {"address": "http://127.0.0.1:11434", "version": "0.0.0-test", "local_only_attested": True,
              "models": [dict(FIRST, size=1, parameter_size="2.0B", quantization="Q4_K_M", capabilities=[], tools=True),
                         dict(FALLBACK, size=1, parameter_size="751.63M", quantization="Q4_K_M", capabilities=[], tools=True)]}
    monkeypatch.setattr(lab.app.state.agents.client, "models", lambda: models)


def _curl(lab):
    """Stands in for running curl: sends what the command would, prints what curl would."""
    def run(arguments, **_):
        headers = {arguments[i + 1].split(": ")[0]: arguments[i + 1].split(": ")[1]
                   for i, a in enumerate(arguments) if a == "-H"}
        body = arguments[arguments.index("--data-binary") + 1]
        reply = lab.client.post("/api/gateway/chat", content=body.encode(), headers=headers)
        printed = [f"HTTP/1.1 {reply.status_code} OK"] + [f"{k}: {v}" for k, v in reply.headers.items()]
        return subprocess.CompletedProcess(arguments, 0, "\r\n".join(printed) + "\r\n\r\n\n0.012345 s in all, timed by curl\n", "")
    return run


def test_the_lab_address_must_be_a_spare_loopback_port():
    assert evidence.lab_address("http://127.0.0.1:18650/") == "http://127.0.0.1:18650"
    for refused in ("http://127.0.0.1:8321", "http://127.0.0.1:8399", "http://192.168.1.4:18650", "https://127.0.0.1:1",
                    "http://localhost:18650", "http://127.0.0.1"):
        with pytest.raises(evidence.EvidenceError):
            evidence.lab_address(refused)


def test_the_bodies_change_only_what_each_step_names():
    plain, spaced, unseeded = evidence.body_for(None), evidence.body_for("space"), evidence.body_for("no_seed")
    assert plain["model"] == "qwen3:1.7b" and plain["messages"] == experiments.EXAMPLE["body"]["messages"]
    assert spaced["messages"][-1]["content"] == plain["messages"][-1]["content"] + " "
    assert "seed" not in unseeded["options"] and {k: v for k, v in plain["options"].items() if k != "seed"} == unseeded["options"]


def test_record_then_build_through_the_real_routes(gw, monkeypatch, tmp_path):  # noqa: F811
    lab, fake = gw
    _connected(lab, monkeypatch)
    journal_path = tmp_path / "journal.json"
    journal = evidence.record("http://127.0.0.1:18650", journal_path, client=Through(lab.client), run=_curl(lab),
                              sleep=lambda s: None)
    assert json.loads(journal_path.read_text(encoding="utf-8")) == journal
    assert [s["name"] for s in journal["steps"]] == [p[0] for p in evidence.PLAN]
    built = evidence.build(journal)
    steps = {s["name"]: s for s in built["steps"]}
    # The settings each step ran with: the defaults, the bucket at 8 for the second burst only.
    assert steps["burst-8"]["settings"]["limit"]["capacity"] == 8 and steps["burst-3"]["settings"]["limit"]["capacity"] == 3
    assert steps["burst-3"]["experiment"]["summary"]["admitted"] == 3 and steps["burst-8"]["experiment"]["summary"]["admitted"] == 8
    assert steps["same-again"]["headers"]["x-gateway-cache"] == "hit" and steps["one-space"]["headers"]["x-gateway-cache"] == "miss"
    assert steps["curl"]["status"] == 200 and steps["curl"]["time_total_s"] == 0.012345 and steps["curl"]["line"]["caller"] == "my-script"
    assert built["seed"]["seeded"] == {"steps": ["seeded-1", "seeded-2"], "same_key": True, "both_reached_the_model": True,
                                       "same_text": True}
    assert built["seed"]["unseeded"]["same_key"] is True
    assert built["about"]["models"][0]["digest"] == "a" * 64 and built["about"]["real_model"] is True
    # The lab is left with the default settings.
    assert lab.client.get("/api/gateway").json()["settings"]["limit"]["capacity"] == 3
    _summaries_recompute(built)


def test_check_names_what_is_wrong():
    with pytest.raises(evidence.EvidenceError, match="not gateway evidence"):
        evidence.check({"v": 1})
    saved = json.loads(SAVED.read_text(encoding="utf-8"))
    saved["about"]["machine"] = "made in /Users/someone/lab"
    with pytest.raises(evidence.EvidenceError, match="/Users/"):
        evidence.check(saved)


def _summaries_recompute(value: dict) -> None:
    for step in value["steps"]:
        if step["kind"] != "experiment":
            continue
        record = step["experiment"]
        lines = {line["id"]: line for line in step["lines"]}
        sent = [s for s in record["steps"] if s.get("request")]
        if record["kind"] == "burst":
            sent = sorted(sent, key=lambda s: s["offset_ms"])
        made = experiments.summarise(record["kind"], record["options"], [
            {"role": s["role"], "line": lines[s["request"]], "extra": {k: s[k] for k in ("k", "offset_ms") if k in s}}
            for s in sent])
        assert made == record["summary"], step["name"]


def test_the_saved_evidence_has_the_shape_the_page_reads_and_names_no_folder():
    text = SAVED.read_text(encoding="utf-8")
    for mark in ("/Users/", "/private/", "/home/"):
        assert mark not in text
    # Nor the address of the lab the runs went through (a loopback address and a port).
    assert "http://" not in text and "127.0.0.1" not in text and "localhost" not in text
    saved = json.loads(text)
    evidence.check(saved)
    assert [s["name"] for s in saved["steps"]] == [p[0] for p in evidence.PLAN]
    assert [s["label"] for s in saved["steps"]] == [p[1] for p in evidence.PLAN]
    assert {m["name"] for m in saved["about"]["models"]} == {"qwen3:1.7b", "qwen3:0.6b"}


def test_every_saved_summary_is_the_servers_own_from_its_lines():
    _summaries_recompute(json.loads(SAVED.read_text(encoding="utf-8")))


def test_the_saved_load_range_and_seed_pairs_recompute():
    saved = json.loads(SAVED.read_text(encoding="utf-8"))
    loads = [s[k][0] for s in saved["steps"] for k in ("load_before", "load_after") if s[k]]
    assert saved["about"]["load"] == {"lowest": min(loads), "highest": max(loads)}
    assert f"between {min(loads)} and {max(loads)}" in saved["about"]["busy"]
    steps = {s["name"]: s for s in saved["steps"]}
    for pair in ("seeded", "unseeded"):
        a, b = steps[f"{pair}-1"], steps[f"{pair}-2"]
        assert saved["seed"][pair]["same_text"] == (a["reply_text"] == b["reply_text"])


# ---- the guide's tables are the saved file's figures ----

GUIDE = REPO / "docs" / "concepts" / "an-ai-gateway.md"
NOT_SENT = ("injected", "refused_by_lab")


def _ms(value) -> str:
    return "not reported" if value is None else f"{value:,.1f}"


def _load(step) -> str:
    a, b = (step["load_before"] or [None])[0], (step["load_after"] or [None])[0]
    return "not read" if a is None and b is None else str(a) if a == b else f"{a} to {b}"


def _of(step, role):
    ids = [s["request"] for s in step["experiment"]["steps"] if s["role"] == role]
    return [line for line in step["lines"] if line["id"] in ids]


def _reached(lines) -> int:
    return sum(1 for line in lines for a in line["attempts"] if a["ended"] not in NOT_SENT)


def guide_tables(saved: dict) -> dict[str, list[list[str]]]:
    """The guide's four tables, each row as its cells, made from the saved evidence."""
    runs = [s for s in saved["steps"] if s["kind"] == "experiment"]
    tables = {"cache": [], "burst": [], "fallback": [], "sends": []}
    for step in (s for s in runs if s["experiment"]["kind"] == "cache"):
        miss = _of(step, "miss")[0]
        hits = [line["gateway_ms"] for line in _of(step, "hit")]
        tables["cache"].append([step["label"], _ms(miss["gateway_ms"]), _ms(miss["attempts"][0]["timings_ns"]["load_duration"] / 1e6),
                                ", ".join(_ms(h) for h in hits), f"{_reached(step['lines'])} of {len(step['lines'])}", _load(step)])
    for step in (s for s in runs if s["experiment"]["kind"] == "burst"):
        s = step["experiment"]["summary"]
        tables["burst"].append([f"{step['settings']['limit']['capacity']} permits", str(s["admitted"]), str(s["limited"]),
                                str(_reached(step["lines"])), _ms(s["parallel"]["span_ms"]), _ms(s["parallel"]["attempt_ms_added"]),
                                _ms(s["parallel"]["ollama_working_ns_added"] / 1e6), _load(step)])
    for step in (s for s in runs if s["experiment"]["kind"] == "fallback"):
        s = step["experiment"]["summary"]
        first = _of(step, "fallback")[0]["attempts"][0]
        ended = "refused by the lab" if first["ended"] == "injected" else f"timed out at {_ms(first['ended_ms'])}"
        tables["fallback"].append([step["label"], _ms(s["baseline_ms"]), ended, _ms(s["with_fallback_ms"]),
                                   _ms(s["fallback_load_duration"] / 1e6), str(_reached(step["lines"])), _load(step)])
    for step in saved["steps"]:
        if step["kind"] in ("send", "curl") and step.get("line"):
            tables["sends"].append([step["label"], step["line"]["cache"], _ms(step["line"]["gateway_ms"]), _load(step)])
    return tables


def _guide_rows(header: str) -> list[list[str]]:
    lines = GUIDE.read_text(encoding="utf-8").splitlines()
    start = lines.index(header)
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


HEADERS = {
    "cache": "| Run | Miss, ms | Model loading in the miss, ms | Each hit, ms | Reached the model | Load (1 min) |",
    "burst": ("| Bucket | Admitted | Refused (429) | Reached the model | First call sent to last reply, ms "
              "| Calls' times added up, ms | Ollama's working time added up, ms | Load (1 min) |"),
    "fallback": ("| Run | Straight to the fallback, ms | First attempt | Through the fallback in all, ms "
                 "| Fallback model's loading, ms | Reached the model | Load (1 min) |"),
    "sends": "| Request | Cache | Gateway's time, ms | Load (1 min) |",
}


def test_the_guide_tables_are_the_saved_runs():
    made = guide_tables(json.loads(SAVED.read_text(encoding="utf-8")))
    for name, header in HEADERS.items():
        assert _guide_rows(header) == made[name], name


def test_the_guide_gives_the_date_machine_load_and_time_limit_of_the_saved_runs():
    saved = json.loads(SAVED.read_text(encoding="utf-8"))
    text = " ".join(GUIDE.read_text(encoding="utf-8").split())
    about = saved["about"]
    for words in (about["date"], about["machine"], f"Ollama {about['ollama']['version']}",
                  f"between {about['load']['lowest']} and {about['load']['highest']}"):
        assert words in text, words
    limit = next(s for s in saved["steps"] if s["name"] == "time-limit")["experiment"]["summary"]
    assert f"ended at {_ms(limit['ended_ms'])} ms" in text
    assert f"took {_ms(limit['probe_wall_ms'])} ms" in text
    # The figures the prose gives: the hits of the cache runs, the burst's refusals, curl's time.
    runs = [s for s in saved["steps"] if s["kind"] == "experiment"]
    hits = [line["gateway_ms"] for s in runs if s["experiment"]["kind"] == "cache" for line in _of(s, "hit")]
    assert f"the {len(hits)} hits took {_ms(min(hits))} to {_ms(max(hits))} ms" in text.replace("eight", "8")
    refused = [line["gateway_ms"] for s in runs if s["experiment"]["kind"] == "burst" for line in s["lines"]
               if line["outcome"] == "limited"]
    assert f"in {_ms(min(refused))} to {_ms(max(refused))} ms" in text
    curl = next(s for s in saved["steps"] if s["kind"] == "curl")
    assert f"curl measured {curl['time_total_s'] * 1000:.1f} ms in all for its hit, against {_ms(curl['line']['gateway_ms'])} ms" in text
