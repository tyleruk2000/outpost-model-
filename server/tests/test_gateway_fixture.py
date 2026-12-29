"""The web fixture for the gateway tab (lab-4gh.8 phase 2), made by the lab's own server code.

Every reply in `web/src/features/agents/gatewayFixture.json` is made here through the real
routes, with the gateway's real upstream call in front of the tests' fake Ollama
(`test_gateway_routes.FakeOllama`, in process): the model's reply is written by hand, so its
counts (61 tokens read, 14 written, 1.79 s) are not a real model's and no claim may be made
from them, and a "slow" attempt is the fake raising a read timeout at once, so no time in
it is a real time limit's. The front door's checks, the bucket, the cache, the fallback,
the log lines, the kept bytes, the experiments' records and summaries and the deletion
preview are the code's own output. Times are from the machine that made it.

Without `MODELLAB_WRITE_GATEWAY_FIXTURE=1` everything is made again and compared with the
saved file: the same routes, statuses, outcomes and counts, and the same shape (every key,
and the type of every value) everywhere. With it the file is written again:

    cd server && MODELLAB_WRITE_GATEWAY_FIXTURE=1 uv run --offline pytest tests/test_gateway_fixture.py -q -n0
"""

import json
import os
import time
from pathlib import Path

import httpx

from modellab.agents.gateway import core
from test_gateway_routes import FALLBACK, FIRST, body, gw, lab, reply_for, settings  # noqa: F401 - gw and lab are fixtures

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "web" / "src" / "features" / "agents" / "gatewayFixture.json"
ABOUT = ("Made by the lab's own server code (server/tests/test_gateway_fixture.py) through its real routes, with the "
         "gateway's real upstream call in front of the tests' fake Ollama: the model's reply was written by hand, so "
         "its counts (61 tokens read, 14 written, 1.79 s) are not a real model's, and a slow attempt is the fake "
         "refusing to wait, so no time here is a real time limit's. The checks, the bucket, the cache, the fallback, "
         "the log, the kept bytes, the experiments' summaries and the deletion preview are the code's own output. "
         "Times are from the machine that made it. Remake it with MODELLAB_WRITE_GATEWAY_FIXTURE=1.")
HEADERS = ("x-gateway-request", "x-gateway-cache", "x-gateway-model", "x-gateway-attempts", "x-gateway-ms",
           "x-gateway-log", "retry-after")


def _answer(response) -> dict:
    return {"status": response.status_code,
            "headers": {k: response.headers[k] for k in HEADERS if k in response.headers},
            "body": response.json()}


def _make(lab, fake, monkeypatch) -> dict:
    get = lambda path: lab.client.get(path).json()  # noqa: E731

    def send(value=None, page=True, **headers):
        sent = {"content-type": "application/json", **({"x-modellab-page": "1"} if page else {}), **headers}
        return _answer(lab.client.post("/api/gateway/chat", content=json.dumps(value or body()), headers=sent))

    def experiment(**request):
        started = lab.client.post("/api/gateway/experiments", json=request).json()
        for _ in range(1000):
            record = get(f"/api/gateway/experiments/{started['id']}")
            if record["state"] not in ("running", "stopping"):
                return record
            time.sleep(0.02)
        raise AssertionError("the experiment did not finish")

    out = {"about": ABOUT, "made_with": "fake Ollama in process", "real_model": False}
    out["overview_empty"] = get("/api/gateway")
    sends = {"no_route": send()}
    out["settings_saved"] = lab.client.put("/api/gateway/settings", json=settings()).json()
    # The worked example from the page: a miss, the same again (a hit), one space more (a
    # second miss), then a fourth press finds the page's bucket of 3 empty.
    sends["miss"] = send()
    sends["hit"] = send()
    spaced = body()
    spaced["messages"][1]["content"] += " "
    sends["one_space"] = send(spaced)
    sends["limited"] = send()
    # From a program (curl): its own name and bucket.
    sends["refused_field"] = send(body(tools=[]), page=False, **{"x-gateway-caller": "my-script"})
    sends["off_route"] = send(body(model="llama3"), page=False, **{"x-gateway-caller": "my-script"})
    sends["skip"] = send(page=False, **{"x-gateway-caller": "my-script", "x-gateway-cache": "skip"})
    fake.script = lambda b: httpx.ReadTimeout("slow") if b["model"] == FIRST["name"] else reply_for(b)
    sends["fallback"] = send(body(think=True), page=False, **{"x-gateway-caller": "my-script"})
    fake.script = lambda b: (500, b'{"error":"boom"}')
    sends["failed"] = send(body(options={"num_ctx": 4096}), page=False, **{"x-gateway-caller": "other-script"})
    fake.script = reply_for
    out["sends"] = sends
    miss_id = sends["miss"]["headers"]["x-gateway-request"]
    out["requests"] = get("/api/gateway/requests")
    out["request_miss"] = get(f"/api/gateway/requests/{miss_id}")
    out["request_fallback"] = get(f"/api/gateway/requests/{sends['fallback']['headers']['x-gateway-request']}")
    out["attempt_bytes"] = {side: lab.client.get(f"/api/gateway/requests/{miss_id}/attempts/1/{side}").text
                            for side in ("request", "response")}
    out["cache"] = get("/api/gateway/cache")
    records = {"cache": experiment(kind="cache"), "burst": experiment(kind="burst", size=8)}
    fake.script = lambda b: httpx.ReadTimeout("slow") if b["model"] == FIRST["name"] else reply_for(b)
    records["fallback_time"] = experiment(kind="fallback", failure="time")
    fake.script = reply_for
    records["fallback_in_time"] = experiment(kind="fallback", failure="time")
    records["fallback_injected"] = experiment(kind="fallback", failure="injected")
    fake.script = lambda b: httpx.ReadTimeout("slow") if b["options"].get("num_predict") == 512 else reply_for(b)
    records["time_limit"] = experiment(kind="time_limit")
    fake.script = reply_for
    out["experiments"] = records
    out["experiments_list"] = get("/api/gateway/experiments")
    out["overview"] = get("/api/gateway")
    preview = get("/api/deletions/agent-gateway/records")
    out["deletion_preview"] = {k: v for k, v in preview.items() if k != "token"}
    out["flow_lines"] = _flow_lines(lab, records, send, get, monkeypatch)
    return out


def _flow_lines(lab, records, send, get, monkeypatch) -> dict:
    """Log lines for the paths the sends above do not take (the request flow's adapter is
    tested against each, lab-e5i): made after everything else, so the records above stay as
    they were. Each send is a new question, so none is answered from the cache."""
    gateway = lab.app.state.gateway
    asked = iter(range(1, 100))

    def new(caller, **headers):
        value = body()
        value["messages"][1]["content"] += f" (question {next(asked)})"
        return send(value, page=False, **{"x-gateway-caller": caller, **headers})

    def line(answer):
        return get(f"/api/gateway/requests/{answer['headers']['x-gateway-request']}")["request"]

    def logged(record, ended):
        """The log line of an experiment's request whose first attempt ended so."""
        row = next(r for r in record["summary"]["rows"] if r["attempts"] and r["attempts"][0]["ended"] == ended)
        return get(f"/api/gateway/requests/{row['request']}")["request"]

    lines = {"injected": logged(records["fallback_injected"], "injected"),
             "timed_out": logged(records["time_limit"], "timed_out")}
    # Full: as many requests as the gateway allows are with Ollama (set here, not waited for).
    gateway.in_flight = core.MAX_IN_FLIGHT
    lines["full"] = line(new("flow-full"))
    gateway.in_flight = 0
    # Refused by the lab: Ollama's cloud features are not attested off, so nothing is sent.
    with monkeypatch.context() as patch:
        patch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY", raising=False)
        lines["refused_by_lab"] = line(new("flow-lab"))
    lab.client.put("/api/gateway/settings", json=settings(cache={"on": False}))
    lines["cache_off"] = line(new("flow-off"))
    lab.client.put("/api/gateway/settings", json=settings())
    folder = lab.data_dir / "agents" / "gateway" / "cache"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "index.json").write_text("{not json", encoding="utf-8")
    gateway.reopen()
    lines["cache_damaged"] = line(new("flow-damaged"))
    # Limited for want of a bucket: one permit a minute, and new callers until none is kept for.
    lab.client.put("/api/gateway/settings", json=settings(limit={"capacity": 1, "refill_seconds": 60}))
    for n in range(core.MAX_IN_FLIGHT * 4):
        answer = new(f"flow-caller-{n}", **{"x-gateway-cache": "skip"})
        if answer["body"].get("error", {}).get("code") == "gateway_callers":
            lines["limited_callers"] = line(answer)
            break
    return lines


def shape(value):
    """Every key and the type of every value; a list's items in any order."""
    if isinstance(value, dict):
        return {k: shape(v) for k, v in value.items()}
    if isinstance(value, list):
        return sorted((shape(v) for v in value), key=lambda s: json.dumps(s, sort_keys=True))
    return "number" if isinstance(value, (int, float)) and not isinstance(value, bool) else type(value).__name__


def facts(made: dict) -> dict:
    """What must be the same however fast the machine: statuses, outcomes and counts."""
    sends = made["sends"]
    return {
        "sends": {name: (a["status"], a["headers"].get("x-gateway-cache"), a["headers"].get("x-gateway-model"),
                         a["headers"].get("x-gateway-attempts"), a["headers"].get("retry-after"),
                         a["body"].get("error", {}).get("code")) for name, a in sends.items()},
        # Where each line came from: the client is this computer, as every request the gateway now answers is (lab-jf7).
        "requests": [(x["caller"], x["source"], x["outcome"], x["status"], x["from"]) for x in made["requests"]["requests"]],
        "experiments": {name: (r["state"], [s["role"] for s in r["steps"]],
                               sorted(row["outcome"] for row in r["summary"]["rows"]))
                        for name, r in made["experiments"].items()},
        "cache_entries": len(made["cache"]["entries"]),
        "deletion": [i["path"] for i in made["deletion_preview"]["items"]],
        "flow_lines": {name: (x["outcome"], x["status"], x["error"], x["cache"], [a["ended"] for a in x["attempts"]], x["from"])
                       for name, x in made["flow_lines"].items()},
    }


def test_the_web_fixture_is_made_by_the_server_against_the_fake(gw, monkeypatch):  # noqa: F811
    lab, fake = gw
    made = _make(lab, fake, monkeypatch)
    found = facts(made)
    sends = found["sends"]
    assert sends["no_route"][0] == 409 and sends["miss"][:3] == (200, "miss", FIRST["name"])
    assert sends["hit"][:2] == (200, "hit") and sends["one_space"][:2] == (200, "miss")
    assert sends["limited"] == (429, "off", None, "0", "10", "gateway_limited")
    assert sends["fallback"][:4] == (200, "miss", FALLBACK["name"], "2") and sends["failed"][0] == 502
    burst = made["experiments"]["burst"]["summary"]
    assert (burst["admitted"], burst["limited"]) == (3, 5)
    assert made["experiments"]["fallback_injected"]["summary"]["injected"]
    assert made["experiments"]["fallback_in_time"]["summary"]["first_answered_in_time"]
    assert made["experiments"]["time_limit"]["summary"]["timed_out"]
    flow = found["flow_lines"]
    assert flow["full"][:3] == ("full", 503, "gateway_full") and flow["full"][4] == []
    assert flow["refused_by_lab"][:3] == ("failed", 403, "ollama_local_only") and flow["refused_by_lab"][4] == ["refused_by_lab"]
    assert "wall_ms" not in made["flow_lines"]["refused_by_lab"]["attempts"][0]
    assert flow["injected"][0] == "answered_by_fallback" and flow["injected"][4] == ["injected", "ok"]
    assert made["flow_lines"]["injected"]["attempts"][0]["wall_ms"] == 0
    assert flow["timed_out"][0] == "timed_out"
    assert flow["cache_off"][3] == "off" and flow["cache_damaged"][3] == "damaged"
    assert flow["limited_callers"][:3] == ("limited", 429, "gateway_callers")
    assert made["flow_lines"]["limited_callers"]["retry_after"] is None
    # Every line a client sent says this computer; an experiment's own lines name no client (lab-jf7).
    assert {x["from"] for x in made["requests"]["requests"]} == {"this computer"}
    assert {x["from"] for x in made["flow_lines"].values()} == {"this computer", None}
    if os.environ.get("MODELLAB_WRITE_GATEWAY_FIXTURE") == "1":
        FIXTURE.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["about"] == ABOUT and saved["real_model"] is False
    assert facts(saved) == found
    assert shape(saved) == shape(made)
    # The parts that hold no time or id are the same exactly.
    for name in ("settings_saved", "attempt_bytes"):
        assert saved[name] == made[name], name
    assert {k: v for k, v in saved["overview_empty"].items()} == made["overview_empty"]
