"""The gateway lesson's real runs: recorded through a running lab, then written as evidence.

Two steps, each a command (lab-4gh.8 phase 5):

    python -m modellab.agents.gateway.evidence record <lab address> <journal file>
    python -m modellab.agents.gateway.evidence build <journal file> <evidence file>

``record`` drives a lab that was started for it (its own port and data folder, never the
owner's lab) through the lab's own routes, as the page and a program would: it presses
Connect, saves the gateway's settings, starts each experiment the design names and waits
for it, sends requests to the front door as a program does, and runs one curl command.
Around every step it reads the machine's load average (``modellab.edge.host``), because
the timings mean little without it. It writes everything the routes answered, as they
answered it, to the journal. It talks only to the lab's address, which must be loopback;
the lab alone talks to Ollama, and only because a step pressed something.

``build`` turns a journal into ``web/src/features/agents/gatewayEvidence.json``: the
machine, the date, Ollama's version, the models and their digests, the settings each step
ran with, the load before and after it, and each step's log lines and the server's own
summary. It types no figure: every number is copied from a route's answer, so a test can
recompute each experiment's summary from its lines (``experiments.summarise``), and
``check`` says whether a file has the shape the page reads.

Nothing in the evidence names a folder or a person: the journal holds no path, and
``check`` refuses one that names ``/Users/``, ``/home/`` or ``/private/``.
"""

import json
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit

from modellab.edge.host import load_average

from . import experiments as gateway_experiments

V = 1
FIRST, FALLBACK = "qwen3:1.7b", "qwen3:0.6b"
OWNER_PORTS = (8321, 8399)
PAGE = {"x-modellab-page": "1"}
WAIT_SECONDS = 600
POLL_SECONDS = 1.0
EXAMPLE = gateway_experiments.EXAMPLE
# The settings every step starts from: the gateway's defaults with the two models routed.
SETTINGS = {"v": 1, "cache": {"on": True, "ttl_seconds": 600}, "limit": {"capacity": 3, "refill_seconds": 10},
            "limits": {"attempt_seconds": 20, "overall_seconds": 45}}
# What the design's "Real runs on the Mac" lists, in the order they are run. Each is
# (name, what it is, kind, what it sends, settings changed for it).
PLAN = (
    ("cache-1", "Cache: one miss, then four hits (the first of these runs)", "experiment", {"kind": "cache"}, None),
    ("cache-2", "Cache: one miss, then four hits (run again straight after)", "experiment", {"kind": "cache"}, None),
    ("same-again", "The worked example sent again from a program, straight after the cache runs", "send",
     {"caller": "evidence-same", "change": None}, None),
    ("one-space", "The same question with one space added at the end", "send",
     {"caller": "evidence-same", "change": "space"}, None),
    ("curl", "The curl command the page shows, run from a terminal", "curl", {"caller": "my-script"}, None),
    ("seeded-1", "Seed 1, the cache skipped: first of a pair", "send", {"caller": "evidence-seeded", "skip": True}, None),
    ("seeded-2", "Seed 1, the cache skipped: second of the pair", "send", {"caller": "evidence-seeded", "skip": True}, None),
    ("unseeded-1", "No seed, the cache skipped: first of a pair", "send",
     {"caller": "evidence-unseeded", "skip": True, "change": "no_seed"}, None),
    ("unseeded-2", "No seed, the cache skipped: second of the pair", "send",
     {"caller": "evidence-unseeded", "skip": True, "change": "no_seed"}, None),
    ("burst-3", "A burst of 8 at the default bucket (3 permits)", "experiment", {"kind": "burst", "size": 8}, None),
    ("burst-8", "A burst of 8 with the bucket set to 8 permits", "experiment", {"kind": "burst", "size": 8},
     {"limit": {"capacity": 8, "refill_seconds": 10}}),
    ("fallback-time-1", "Fallback: the first attempt given 1 s", "experiment", {"kind": "fallback", "failure": "time"}, None),
    ("fallback-time-2", "Fallback: the first attempt given 1 s, again", "experiment",
     {"kind": "fallback", "failure": "time"}, None),
    ("fallback-injected-1", "Fallback: the first attempt refused by the lab itself", "experiment",
     {"kind": "fallback", "failure": "injected"}, None),
    ("fallback-injected-2", "Fallback: the first attempt refused by the lab itself, again", "experiment",
     {"kind": "fallback", "failure": "injected"}, None),
    ("time-limit", "A time limit: a long answer with 3 s, then a one-token probe", "experiment", {"kind": "time_limit"}, None),
)
LABELS = {name: label for name, label, *_ in PLAN}
STEP_KINDS = ("experiment", "send", "curl")
PATH_MARKS = ("/Users/", "/home/", "/private/")


class EvidenceError(Exception):
    """A journal or evidence file without the shape the page reads, or a lab that cannot be used."""


# ---- record ----


def lab_address(address: str) -> str:
    """The lab's address, refused unless it is loopback and not one of the owner's ports."""
    parts = urlsplit(address)
    try:
        loopback = parts.scheme == "http" and parts.hostname is not None and ip_address(parts.hostname).is_loopback
    except ValueError:
        loopback = False
    if not loopback or parts.port is None:
        raise EvidenceError("The lab's address must be http://127.0.0.1:<port>: a lab started for these runs.")
    if parts.port in OWNER_PORTS:
        raise EvidenceError(f"Port {parts.port} is the owner's lab or its try-out copy: start a lab on a spare port.")
    return f"http://{parts.hostname}:{parts.port}"


def machine() -> str:
    """The machine in words, from the system: its processor, its memory and its system."""
    words = []
    if sys.platform == "darwin":
        chip = _sysctl("machdep.cpu.brand_string")
        memory = _sysctl("hw.memsize")
        if chip:
            words.append(chip)
        if memory and memory.isdigit():
            words.append(f"{round(int(memory) / 2 ** 30)} GB")
        words.append(f"macOS {platform.mac_ver()[0]}")
    else:
        words += [w for w in (platform.processor() or platform.machine(), f"{platform.system()} {platform.release()}") if w]
    return ", ".join(words)


def _sysctl(name: str) -> str | None:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def body_for(change: str | None) -> dict:
    """The worked example's body, changed as a send step names: one space, or no seed."""
    body = json.loads(json.dumps(EXAMPLE["body"]))
    body["model"] = FIRST
    if change == "space":
        body["messages"][-1]["content"] += " "
    elif change == "no_seed":
        del body["options"]["seed"]
    elif change is not None:
        raise ValueError(change)
    return body


def record(address: str, journal_path: Path, *, client=None, plan=PLAN, clock=time.monotonic, sleep=time.sleep,
           run=subprocess.run, now=lambda: datetime.now(UTC)) -> dict:
    """Run every step of ``plan`` against the lab at ``address`` and write the journal."""
    import httpx

    base = lab_address(address)
    own = client is None
    client = client or httpx.Client(base_url=base, trust_env=False, follow_redirects=False, timeout=240)
    try:
        connect = _json(client.post("/api/agents/connect", headers=PAGE))
        models = {m["name"]: m for m in connect.get("models") or []}
        if FIRST not in models or FALLBACK not in models:
            raise EvidenceError(f"Ollama must already have {FIRST} and {FALLBACK}: these runs pull nothing.")
        if not connect.get("local_only_attested"):
            raise EvidenceError("Start the lab with MODELLAB_OLLAMA_LOCAL_ONLY=1, or the gateway refuses every miss.")
        route = {"first": {"name": FIRST, "digest": models[FIRST]["digest"]},
                 "fallback": {"name": FALLBACK, "digest": models[FALLBACK]["digest"]}}
        journal = {"v": V, "made_at": now().isoformat(timespec="seconds").replace("+00:00", "Z"), "machine": machine(),
                   "connect": {"version": connect.get("version"), "local_only_attested": True,
                               "models": [{k: models[n].get(k) for k in ("name", "digest", "parameter_size", "quantization")}
                                          for n in (FIRST, FALLBACK)]},
                   "steps": []}
        for name, label, kind, what, changed in plan:
            settings = dict(SETTINGS, route=route, **(changed or {}))
            _json(client.put("/api/gateway/settings", json=settings, headers=PAGE))
            step = {"name": name, "label": label, "kind": kind, "what": what,
                    "settings": _json(client.get("/api/gateway", headers=PAGE))["settings"],
                    "load_before": load_average(), "at": now().isoformat(timespec="seconds").replace("+00:00", "Z")}
            if kind == "experiment":
                step.update(_experiment(client, what, clock, sleep))
            elif kind == "send":
                step.update(_send(client, what))
            else:
                step.update(_curl(client, base, what, run))
            step["load_after"] = load_average()
            journal["steps"].append(step)
            _write(journal_path, journal)
        _json(client.put("/api/gateway/settings", json=dict(SETTINGS, route=route), headers=PAGE))
        return journal
    finally:
        if own:
            client.close()


def _json(reply) -> dict:
    if reply.status_code >= 400:
        raise EvidenceError(f"The lab answered {reply.status_code}: {reply.text[:400]}")
    return reply.json()


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def _line(client, request_id: str) -> dict:
    return _json(client.get(f"/api/gateway/requests/{request_id}", headers=PAGE))["request"]


def _experiment(client, what: dict, clock, sleep) -> dict:
    started = _json(client.post("/api/gateway/experiments", json=what, headers=PAGE))
    deadline = clock() + WAIT_SECONDS
    record = started
    while record["state"] in ("running", "stopping"):
        if clock() > deadline:
            raise EvidenceError(f"Experiment {started['id']} did not end within {WAIT_SECONDS} s.")
        sleep(POLL_SECONDS)
        record = _json(client.get(f"/api/gateway/experiments/{started['id']}", headers=PAGE))
    return {"experiment": record, "lines": [_line(client, s["request"]) for s in record["steps"] if s.get("request")]}


def _send(client, what: dict) -> dict:
    headers = {"content-type": "application/json", "x-gateway-caller": what["caller"]}
    if what.get("skip"):
        headers["x-gateway-cache"] = "skip"
    body = body_for(what.get("change"))
    reply = client.post("/api/gateway/chat", content=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers=headers)
    kept = {k: v for k, v in reply.headers.items() if k.startswith("x-gateway-") or k == "retry-after"}
    try:
        answer = reply.json()
    except ValueError:
        answer = None
    text = ((answer or {}).get("message") or {}).get("content") if isinstance(answer, dict) else None
    request_id = kept.get("x-gateway-request")
    return {"status": reply.status_code, "headers": kept, "reply_text": text if isinstance(text, str) else None,
            "line": _line(client, request_id) if request_id else None}


def curl_command(base: str, caller: str) -> list[str]:
    """The page's curl command (``GatewayTerminal.tsx``), as arguments, for the lab at ``base``."""
    body = body_for(None)
    return ["curl", "-sS", "-D", "-", "-o", os.devnull, "-w", "\\n%{time_total} s in all, timed by curl\\n",
            "-H", "content-type: application/json", "-H", f"x-gateway-caller: {caller}",
            "--data-binary", json.dumps(body, ensure_ascii=False, separators=(",", ":")), f"{base}/api/gateway/chat"]


def _curl(client, base: str, what: dict, run) -> dict:
    arguments = curl_command(base, what["caller"])
    done = run(arguments, capture_output=True, text=True, timeout=120, check=False)
    lines = done.stdout.replace("\r", "").split("\n")
    status = next((int(p[1]) for p in (line.split(" ") for line in lines if line.startswith("HTTP/")) if len(p) > 1
                   and p[1].isdigit()), None)
    headers = {}
    for line in lines:
        name, colon, value = line.partition(":")
        if colon and (name.lower().startswith("x-gateway-") or name.lower() == "retry-after"):
            headers[name.lower()] = value.strip()
    timed = next((line for line in reversed(lines) if line.endswith("s in all, timed by curl")), None)
    return {"exit": done.returncode, "status": status, "headers": headers,
            "time_total_s": float(timed.split(" ")[0]) if timed else None,
            "line": _line(client, headers["x-gateway-request"]) if headers.get("x-gateway-request") else None,
            "shown_without": "-o /dev/null (the reply body is not printed), as the page's command prints it"}


# ---- build ----


def _date_words(stamp: str) -> str:
    when = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    return f"{when.day} {when.strftime('%B %Y')}"


def build(journal: dict) -> dict:
    """The evidence file from a journal: nothing typed, every figure copied from a route's answer."""
    if journal.get("v") != V or not isinstance(journal.get("steps"), list):
        raise EvidenceError("This is not a gateway evidence journal.")
    loads = [s[k][0] for s in journal["steps"] for k in ("load_before", "load_after") if s.get(k)]
    low, high = (min(loads), max(loads)) if loads else (None, None)
    connect = journal["connect"]
    evidence = {
        "v": V,
        "about": {
            "what": "Real runs of the gateway's experiments and front door against the Ollama on this machine, through a lab "
                    "started for them on its own port and data folder.",
            "real_model": True,
            "date": _date_words(journal["made_at"]),
            "made_at": journal["made_at"],
            "machine": journal["machine"],
            "ollama": {"version": connect["version"], "local_only": connect["local_only_attested"]},
            "models": [{"name": m["name"], "digest": m["digest"], "parameter_size": m.get("parameter_size"),
                        "quantization": m.get("quantization")} for m in connect["models"]],
            "load": {"lowest": low, "highest": high},
            "busy": (f"The machine was busy with other work all through these runs: its 1-minute load average, read "
                     f"before and after every step, was between {low} and {high}. Every time here is of a busy machine, "
                     "not a best case.") if loads else "The load average could not be read on this machine.",
            "made_by": "python -m modellab.agents.gateway.evidence record, then build: every figure is copied from "
                       "what the lab's routes answered, and nothing is typed by hand except these words.",
        },
        "steps": [],
    }
    for step in journal["steps"]:
        out = {k: step[k] for k in ("name", "label", "kind", "what", "settings", "at", "load_before", "load_after")}
        # A step's label is words, not a figure: the plan's own, so a label corrected after the
        # runs (the first cache run is "the first of these runs", not "of the day", which the
        # recorder could not know) needs no change to the journal.
        out["label"] = LABELS.get(step["name"], step["label"])
        if step["kind"] == "experiment":
            record = step["experiment"]
            out.update({"experiment": {k: record.get(k) for k in ("id", "kind", "options", "state", "started_at", "ended_at",
                                                                   "steps", "summary", "error", "removed_first")},
                        "lines": step["lines"]})
        elif step["kind"] == "send":
            out.update({k: step[k] for k in ("status", "headers", "reply_text", "line")})
        else:
            out.update({k: step[k] for k in ("exit", "status", "headers", "time_total_s", "line", "shown_without")})
        evidence["steps"].append(out)
    evidence["seed"] = {pair: _pair(evidence["steps"], pair) for pair in ("seeded", "unseeded")}
    check(evidence)
    return evidence


def _pair(steps: list[dict], pair: str) -> dict | None:
    found = [s for s in steps if s["name"] in (f"{pair}-1", f"{pair}-2")]
    if len(found) != 2:
        return None
    texts = [s["reply_text"] for s in found]
    keys = [(s["line"] or {}).get("key") for s in found]
    reached = all(s["status"] == 200 and (s["line"] or {}).get("cache") == "skip" for s in found)
    return {"steps": [s["name"] for s in found], "same_key": keys[0] is not None and keys[0] == keys[1],
            "both_reached_the_model": reached,
            "same_text": texts[0] == texts[1] if reached and None not in texts else None}


def check(evidence: dict) -> None:
    """Raise ``EvidenceError`` naming every way ``evidence`` differs from the shape the page reads."""
    faults = []
    text = json.dumps(evidence, ensure_ascii=False)
    faults += [f"it names a path with {mark}" for mark in PATH_MARKS if mark in text]
    about = evidence.get("about") if isinstance(evidence, dict) else None
    if evidence.get("v") != V or not isinstance(about, dict):
        raise EvidenceError("not gateway evidence: no v or about")
    for key in ("what", "date", "made_at", "machine", "busy", "made_by"):
        if not isinstance(about.get(key), str) or not about[key]:
            faults.append(f"about.{key} is missing")
    if about.get("real_model") is not True:
        faults.append("about.real_model is not true")
    if not isinstance(about.get("ollama"), dict) or not isinstance(about["ollama"].get("version"), str):
        faults.append("about.ollama.version is missing")
    models = about.get("models")
    if not isinstance(models, list) or not models or any(
            not isinstance(m.get("name"), str) or not isinstance(m.get("digest"), str) or len(m["digest"]) != 64 for m in models):
        faults.append("about.models must each give a name and a 64-character digest")
    load = about.get("load")
    if not isinstance(load, dict) or set(load) != {"lowest", "highest"}:
        faults.append("about.load must give lowest and highest")
    names = set()
    for n, step in enumerate(evidence.get("steps") or []):
        where = f"step {n} ({step.get('name')})"
        if step.get("name") in names:
            faults.append(f"{where} repeats a name")
        names.add(step.get("name"))
        if step.get("kind") not in STEP_KINDS:
            faults.append(f"{where} has no known kind")
            continue
        for key in ("load_before", "load_after"):
            value = step.get(key)
            if value is not None and (not isinstance(value, list) or len(value) != 3):
                faults.append(f"{where}: {key} must be three load averages or null")
        if not isinstance(step.get("settings"), dict) or step["settings"].get("route") is None:
            faults.append(f"{where} has no settings with a route")
        if step["kind"] == "experiment":
            record, lines = step.get("experiment") or {}, step.get("lines")
            if record.get("kind") not in gateway_experiments.KINDS or not isinstance(record.get("summary"), dict):
                faults.append(f"{where} has no experiment kind or summary")
            if not isinstance(lines, list) or len(lines) != len([s for s in record.get("steps") or [] if s.get("request")]):
                faults.append(f"{where} must keep one log line per request the experiment sent")
        elif step["kind"] == "send":
            if not isinstance(step.get("status"), int) or not isinstance(step.get("line"), dict):
                faults.append(f"{where} has no status or log line")
        elif not isinstance(step.get("status"), int) or not isinstance(step.get("headers"), dict):
            faults.append(f"{where} has no status or headers")
    if not names:
        faults.append("it holds no step")
    if faults:
        raise EvidenceError("; ".join(faults))


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "record":
        record(argv[1], Path(argv[2]))
        return 0
    if len(argv) == 3 and argv[0] == "build":
        evidence = build(json.loads(Path(argv[1]).read_text(encoding="utf-8")))
        _write(Path(argv[2]), evidence)
        return 0
    print(__doc__.split("\n\n")[1], file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
