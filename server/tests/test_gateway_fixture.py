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

from test_gateway_routes import FALLBACK, FIRST, body, gw, reply_for, settings  # noqa: F401 - gw is a fixture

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


def _make(lab, fake) -> dict:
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
    return out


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
        "requests": [(x["caller"], x["source"], x["outcome"], x["status"]) for x in made["requests"]["requests"]],
        "experiments": {name: (r["state"], [s["role"] for s in r["steps"]],
                               sorted(row["outcome"] for row in r["summary"]["rows"]))
                        for name, r in made["experiments"].items()},
        "cache_entries": len(made["cache"]["entries"]),
        "deletion": [i["path"] for i in made["deletion_preview"]["items"]],
    }


def test_the_web_fixture_is_made_by_the_server_against_the_fake(gw):  # noqa: F811
    lab, fake = gw
    made = _make(lab, fake)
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
