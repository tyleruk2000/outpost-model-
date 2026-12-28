"""Record the real benches Speed, size and quality shows as its example (lab-4gh.9, phase 6).

Drives a running lab through its own routes only, as a person would through its screens:
makes the built-in sample dataset and a character tokeniser, trains a Tiny, a Small and a
Medium GPT with the Train screen's defaults for each preset (`--presets tiny,small` leaves
Medium out), benches the Small run (with the Tiny and Medium runs for the size comparison)
on the CPU at one thread and, where the lab offers it, the Small run on MPS, reads each run's vocabulary so the replies can be read, and writes
`web/src/features/edge/edgeEvidence.json` with the machine, the date, the load average
before and after and the exact settings.

    PORT=18651 MODELLAB_DATA=<a scratch folder> MODELLAB_OLLAMA_LOCAL_ONLY=1 \
        server/.venv/bin/python -m modellab          # a disposable lab, never 8321 or 8399
    python3 scripts/record_edge_evidence.py --lab http://127.0.0.1:18651 --machine "the owner's Mac"

Then, with the local Ollama already holding the model (nothing is pulled), one reference
reply is added to the same file:

    python3 scripts/record_edge_evidence.py --lab http://127.0.0.1:18651 --ollama-only qwen3:0.6b

Standard library only; it connects to the lab's address and nothing else (the lab itself
contacts only the local Ollama, and only for the reference reply). Nothing it writes names
a folder on the machine: the lab's records hold IDs and file names only, and the writer
refuses to write a value that looks like an absolute path.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "web" / "src" / "features" / "edge" / "edgeEvidence.json"
PAGE = {"x-modellab-page": "1"}
PRESETS = ("tiny", "small", "medium")  # the design's acceptance list; Small is the one benched
TRAIN_LIMIT_SECONDS = 3600
BENCH_LIMIT_SECONDS = 3600
# Absolute paths of the kinds a macOS or Linux machine would write; none may be committed.
PATHS = re.compile(r"(/Users/|/private/|/home/|/tmp/|/var/folders/)")


class Lab:
    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def call(self, method: str, path: str, body: dict | None = None, headers: dict | None = None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.base + path, data=data, method=method,
                                         headers={"Content-Type": "application/json", **(headers or {})})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=600) as reply:
                return json.loads(reply.read())
        except urllib.error.HTTPError as error:
            raise SystemExit(f"{method} {path}: {error.code} {error.read().decode(errors='replace')}") from None

    def get(self, path: str):
        return self.call("GET", path)

    def post(self, path: str, body: dict, headers: dict | None = None):
        return self.call("POST", path, body, headers)


def wait(check, limit: float, what: str, every: float = 2.0):
    start = time.monotonic()
    while time.monotonic() - start < limit:
        value = check()
        if value is not None:
            return value
        time.sleep(every)
    raise SystemExit(f"{what} did not finish within {limit:.0f} s")


def load() -> list[float]:
    return [round(value, 2) for value in os.getloadavg()]


def train(lab: Lab, dataset_id: str, tokeniser_id: str, preset: str) -> dict:
    kind = next(kind for kind in lab.get("/api/kinds") if kind["id"] == "gpt")
    defaults = {field["name"]: field["default"] for field in kind["settings"]["fields"]}
    config = {**defaults, **kind["settings"]["presets"][preset], "dataset_id": dataset_id, "tokeniser_id": tokeniser_id}
    before = load()
    started = time.monotonic()
    run = lab.post("/api/runs", {"kind": "gpt", "config": config})

    def finished():
        current = lab.get(f"/api/runs/{run['id']}")
        if current["status"] == "failed":
            raise SystemExit(f"the {preset} run failed: {current.get('error')}")
        return current if current["status"] == "finished" else None

    done = wait(finished, TRAIN_LIMIT_SECONDS, f"training the {preset} run", every=5)
    evaluations = [{key: row[key] for key in ("step", "train_loss", "val_loss")}
                   for row in lab.get(f"/api/runs/{run['id']}/losses")["evals"] if row.get("val_loss") is not None]
    return {"preset": preset, "run_id": run["id"], "config": done["config"],
            "wall_seconds": round(time.monotonic() - started, 1), "load_before": before, "load_after": load(),
            "last_evaluation": evaluations[-1] if evaluations else None}


def bench(lab: Lab, run_ids: list[str], device: str) -> dict:
    body = {"run_ids": run_ids, "device": device, "threads": 1, "prompt": None, "confirm_private": False}
    before = load()
    job = lab.post("/api/edge/benches", body)["job_id"]

    def finished():
        status = lab.get(f"/api/edge/jobs/{job}")
        return status if status["state"] != "running" else None

    status = wait(finished, BENCH_LIMIT_SECONDS, f"the {device} bench")
    if status["state"] != "completed":
        raise SystemExit(f"the {device} bench ended {status['state']}: {status.get('error')}")
    record = lab.get(f"/api/edge/benches/{status['bench_id']}")
    return {"device": device, "request": body, "job_seconds": round(status["elapsed_seconds"], 1),
            "load_before": before, "load_after": load(), "bench": record}


def presets(text: str) -> tuple[str, ...]:
    """The presets to train, from `--presets`, in `PRESETS` order: Tiny and Small always."""
    chosen = {name.strip() for name in text.split(",") if name.strip()}
    if not {"tiny", "small"} <= chosen or not chosen <= set(PRESETS):
        raise SystemExit(f"--presets takes tiny and small, and optionally medium, not {text!r}")
    return tuple(name for name in PRESETS if name in chosen)


def cpu_runs(runs: dict) -> list[str]:
    """The CPU bench's runs: Small first (the one the lesson follows), then the others beside it."""
    return [runs["small"]["run_id"], *(runs[name]["run_id"] for name in PRESETS if name != "small" and name in runs)]


def check_no_paths(value, where="evidence"):
    if isinstance(value, dict):
        for key, item in value.items():
            check_no_paths(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            check_no_paths(item, f"{where}[{index}]")
    elif isinstance(value, str) and PATHS.search(value):
        raise SystemExit(f"{where} names a folder on this machine; nothing was written")


def write(evidence: dict) -> None:
    check_no_paths(evidence)
    OUT.write_text(json.dumps(evidence, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT.name)


def record_benches(lab: Lab, machine: str, chosen: tuple[str, ...] = PRESETS) -> None:
    dataset = lab.post("/api/datasets", {"name": "Sample"})
    tokeniser = lab.post("/api/tokenisers", {"dataset_id": dataset["id"], "type": "char"})
    wait(lambda: (row := lab.get(f"/api/tokenisers/{tokeniser['id']}"))["status"] != "training" and row,
         600, "the tokeniser")
    runs = {preset: train(lab, dataset["id"], tokeniser["id"], preset) for preset in chosen}
    for preset, row in runs.items():
        print(preset, row["run_id"], f"{row['wall_seconds']} s", flush=True)
    overview = lab.get("/api/edge/overview")
    benches = [bench(lab, cpu_runs(runs), "cpu")]
    print("cpu bench", f"{benches[0]['job_seconds']} s", flush=True)
    if "mps" in overview["devices"]:
        benches.append(bench(lab, [runs["small"]["run_id"]], "mps"))
        print("mps bench", f"{benches[1]['job_seconds']} s", flush=True)
    vocab = {row["run_id"]: lab.get(f"/api/runs/{row['run_id']}/vocab?step={row['config']['steps']}")
             for row in runs.values()}
    conditions = benches[0]["bench"]["conditions"]
    write({
        "version": 1,
        "about": ("Real benches made by the lab's own routes on a disposable lab with its own data folder: "
                  f"{', '.join(f'a {name.capitalize()}' for name in chosen)} GPT trained with the Train screen's "
                  "defaults on the built-in sample with the character tokeniser, then benched with the lab's own "
                  "settings. Remake it with scripts/record_edge_evidence.py."),
        "recorded_on": datetime.now(UTC).date().isoformat(),
        "machine": {"label": machine, "platform": conditions["platform"], "machine": conditions["machine"],
                    "cpu_count": conditions["cpu_count"], "python": conditions["python"], "torch": conditions["torch"]},
        "training": list(runs.values()), "benches": benches, "vocab": vocab, "ollama": None,
    })


def record_ollama(lab: Lab, model: str) -> None:
    evidence = json.loads(OUT.read_text())
    prompt = "Being ready means"
    before = load()
    reply = lab.post("/api/edge/ollama-reference", {"model": model, "prompt": prompt}, headers=PAGE)
    evidence["ollama"] = {"request": {"model": model, "prompt": prompt}, "load_before": before, "load_after": load(),
                          "recorded_on": datetime.now(UTC).date().isoformat(), "reply": reply}
    write(evidence)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lab", required=True, help="the disposable lab's address, such as http://127.0.0.1:18651")
    parser.add_argument("--machine", default="this computer", help="how the evidence names the machine, in words")
    parser.add_argument("--presets", default=",".join(PRESETS), help="the GPT sizes to train (tiny and small always)")
    parser.add_argument("--ollama-only", metavar="MODEL", help="add one Ollama reference reply to the existing file")
    args = parser.parse_args()
    if re.search(r":(8321|8399)\b", args.lab):
        sys.exit("8321 is the owner's lab and 8399 the try-out copy; start a disposable lab on another port")
    lab = Lab(args.lab)
    if args.ollama_only:
        record_ollama(lab, args.ollama_only)
    else:
        record_benches(lab, args.machine, presets(args.presets))


if __name__ == "__main__":
    main()
