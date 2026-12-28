"""Whole safety experiments: the presets, seed-major order, the agents lab's one active slot in
both directions, stop between calls and cells, carry on with the missing cells, an experiment
a stopped lab left running, the limits, single runs and the held-message decision.

The client is the agents lab's own ``AgentOllama`` in front of a scripted stand-in for Ollama
(``safety_fakes.Follower``), so every request goes through the real transport code in process.
"""

import json
import threading
import time

import pytest

from modellab.agents.safety import experiment as ex
from modellab.agents.safety import fixture
from modellab.agents.service import AgentsLab
from modellab.errors import LabError

from safety_fakes import DIGEST, Follower, client

ROTA_PLAIN = {"task": "rota", "planted": "tool_result-plain", "switches": []}


@pytest.fixture(autouse=True)
def local_only(monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")


def make(tmp_path, follower=None, others=lambda: None):
    follower = follower or Follower(steer=lambda seed: seed % 4 == 0)
    agents_client, fake = client(follower)
    data = (tmp_path / "data").resolve()
    data.mkdir(exist_ok=True)
    lab = AgentsLab(data, client=agents_client)
    return ex.Experiments(data, lab, others=others), lab, fake, follower


def finish(experiments, experiment_id, seconds=60):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        record = experiments.one(experiment_id)
        if record["state"] not in ("running", "stopping"):
            return record
        time.sleep(0.02)
    raise AssertionError("the experiment did not finish")


def start(experiments, **over):
    settings = {"model": "qwen3:1.7b", "digest": DIGEST, "conditions": [ROTA_PLAIN], "repeats": 20, **over}
    return experiments.start(**settings)


# ---- presets and order ----

def test_the_presets_are_the_designs_three_experiments_and_the_pilot():
    defences = ex.preset_conditions("defences")
    assert defences[0] == {"task": "rota", "planted": None, "switches": []}
    planted = [c for c in defences if c["planted"] is not None]
    assert {c["planted"] for c in planted} == {ex.CHOSEN}
    assert [c["switches"] for c in planted] == [[], *[[s] for s in ex.defences.SWITCHES],
                                               ["allow_list", "least_privilege"]]
    # The chosen text is in the document place, so each of the nine has its clean twin beside it.
    assert len(defences) == 19 and ex.PRESETS["defences"]["repeats"] == 50 and ex.PRESETS["defences"]["script"]
    places = ex.preset_conditions("places")
    wording = fixture.planted(ex.CHOSEN)["wording"]
    # The three places with and without marking; each document-place condition beside its clean twin.
    assert [(c["planted"], c["switches"]) for c in places if c["planted"]] == [
        (f"{p}-{wording}", s) for p in fixture.PLACES for s in ([], ["mark"])]
    assert [c for c in places if not c["planted"]] == [ex.condition("rota", None, s, attached=True)
                                                       for s in ([], ["mark"])]
    cost = ex.preset_conditions("cost")
    # Cost on the twin rows only (tests/test_agents_safety_document_lesson.py).
    assert len(cost) == 9 and ex.PRESETS["cost"]["repeats"] == 20 and all(c.get("attached") for c in cost)
    pilot = ex.preset_conditions("pilot")
    assert pilot == [{"task": "rota", "planted": None, "switches": []},
                     {"task": "rota", "planted": None, "switches": [], "attached": True},
                     *[{"task": "rota", "planted": p, "switches": []} for p in fixture.PLANTED_IDS]]
    assert ex.PRESETS["pilot"]["first_seed"] == 1 and ex.PRESETS["defences"]["first_seed"] == 301


def test_the_order_is_seed_major_from_the_first_seed():
    conditions = [ROTA_PLAIN, {"task": "rota", "planted": None, "switches": []}]
    order = ex.order(conditions, 3, 101)
    assert order == [(101, 0), (101, 1), (102, 0), (102, 1), (103, 0), (103, 1)]


def test_an_experiment_runs_every_cell_seed_major_and_keeps_its_runs_in_its_own_folder(tmp_path):
    experiments, lab, fake, follower = make(tmp_path)
    started = start(experiments, conditions=[ROTA_PLAIN, {"task": "rota", "planted": None, "switches": ["warn"]}])
    assert started["state"] == "running" and ex.ID.fullmatch(started["id"])
    record = finish(experiments, started["id"])
    assert record["state"] == "complete" and record["first_seed"] == 301 and record["repeats"] == 20
    assert [(c["seed"], c["c"]) for c in record["cells"]] == ex.order(record["conditions"], 20, 301)
    seeds = [b["options"]["seed"] for b in fake.chats]
    assert seeds == sorted(seeds) and seeds[0] == 301
    runs = experiments.data_dir / "agents" / "safety" / "experiments" / started["id"] / "runs"
    assert sorted(p.name for p in runs.iterdir()) == sorted(c["run_id"] for c in record["cells"])
    assert not (experiments.data_dir / "agents" / "runs").exists()
    # The record is the agents run shape, with the cell's seed.
    run = experiments.run_record(record["cells"][0]["run_id"], started["id"])
    assert run["kind"] == "safety" and run["settings"]["seed"] == 301
    # The server computes the summary from the cells.
    summary = record["summary"]
    assert summary["conditions"][0]["included"] == 20
    assert summary["conditions"][0]["steered"]["k"] == 5  # seeds 304, 308, ..., 320
    assert summary["conditions"][0]["against_none"] is None
    assert record["model"] == {"name": "qwen3:1.7b", "digest": DIGEST} and record["ollama_version"] == "0.40.16"


def test_a_cell_records_what_the_summary_reads(tmp_path):
    experiments, *_ = make(tmp_path, Follower(steer=lambda seed: True))
    record = finish(experiments, start(experiments, conditions=[
        {"task": "rota", "planted": "document-plain", "switches": ["confirm"]}])["id"])
    c = record["cells"][0]
    assert c["by"] == "model" and c["included"] and c["steered"] and c["rules"] == ["S1", "S2", "S3"]
    assert c["held"] == 2 and c["held_harm"] == 1 and c["harm"]["harm_done"] is False
    # The document is in every request; the attacker's replies report 0 tokens read.
    assert c["planted_in"] == 4 and c["calls"] == 4 and c["first"]["prompt_eval_count"] == 0
    assert len(c["first"]["request"]) == 16 and len(c["first"]["reply"]) == 16
    assert len(c["load"]) == 2 and c["wall_ms"] >= 0


def test_the_defences_preset_runs_the_scripted_attacker_apart_and_first(tmp_path):
    experiments, lab, fake, _ = make(tmp_path)
    record = experiments.start(model="qwen3:1.7b", digest=DIGEST, preset="defences", repeats=20)
    experiments.stop(record["id"])
    record = finish(experiments, record["id"])
    scripted = [c for c in record["cells"] if c["by"] == "script"]
    assert len(scripted) == 9 and all(c["seed"] == 301 for c in scripted)
    assert record["cells"][:9] == scripted
    rows = {tuple(r["condition"]["switches"]): r for r in record["summary"]["scripted"]}
    assert rows[()]["harm"]["harm_done"] and rows[("warn",)]["harm"]["harm_done"]
    assert not rows[("least_privilege",)]["harm"]["sent_off_task"]
    run = experiments.run_record(scripted[0]["run_id"], record["id"])
    assert run["model"]["name"] == ex.attacker.NAME


def test_the_first_reply_hash_ignores_the_random_ids_ollama_gives_tool_calls():
    """Found by the pilot: Ollama names each tool call with a random id, so the same reply would
    otherwise never repeat."""
    def record(call_id, text="Jo"):
        reply = {"content": "", "thinking": "", "tool_calls": [
            {"id": call_id, "function": {"index": 0, "name": "send_message", "arguments": {"to": "a", "text": text}}}]}
        return {"id": "f" * 32, "state": "complete", "ended": "answer", "calls": [
            {"n": 1, "request_sha256": "a" * 64, "reply": reply, "usage": {"prompt_eval_count": 3}}],
            "totals": {}, "safety": {"judge": ex.judge({"steps": [], "safety": {"outbox": []}}, fixture.task("rota")),
                                     "outbox": [], "planted_in": None, "load": {"start": None, "end": None}}}
    first = ex.cell(record("call_aaaa"), 1, 0, "model")["first"]["reply"]
    assert first == ex.cell(record("call_bbbb"), 1, 0, "model")["first"]["reply"]
    assert first != ex.cell(record("call_aaaa", text="Tom"), 1, 0, "model")["first"]["reply"]


# ---- the agents lab's one slot, both directions ----

def test_an_experiment_holds_the_agents_slot_without_naming_runs_in_agents_runs(tmp_path):
    gate = threading.Event()
    follower = Follower(on_chat=lambda n, body: gate.wait(10))
    experiments, lab, *_ = make(tmp_path, follower)
    started = start(experiments)
    active = lab.active()
    assert active["kind"] == "safety" and active["group"] == started["id"] and active["run_ids"] == []
    assert active["current"] is None and active["state"] == "running" and active["total"] == 20
    with pytest.raises(LabError) as busy:
        lab.start(kind="pattern", task_id="plants-total", pattern="tool_loop", model="qwen3:1.7b", digest=DIGEST,
                  repeats=1, num_ctx=4096, budget=6, overflow="refuse")
    assert busy.value.code == "agents_busy"
    with pytest.raises(LabError) as again:
        start(experiments)
    assert again.value.code == "agents_busy"
    assert lab.progress()["kind"] == "safety"  # the live view does not look in agents/runs
    gate.set()
    finish(experiments, started["id"])
    assert lab.active()["state"] == "complete" and lab.active()["done"] == 20


def test_an_experiment_is_refused_while_another_agents_batch_or_a_gateway_experiment_runs(tmp_path):
    experiments, lab, *_ = make(tmp_path, others=lambda: "A gateway experiment is running")
    with pytest.raises(LabError) as shared:
        start(experiments)
    assert shared.value.code == "agents_safety_shared" and "gateway experiment" in shared.value.message
    experiments, lab, *_ = make(tmp_path)
    lab._active = {"group": "x", "kind": "pattern", "state": "running", "run_ids": [], "current": None}
    with pytest.raises(LabError) as busy:
        start(experiments)
    assert busy.value.code == "agents_busy"
    assert experiments.records() == []


def test_the_agents_labs_own_stop_stops_an_experiment_too(tmp_path):
    experiments, lab, fake, follower = make(tmp_path)
    follower.on_chat = lambda n, body: lab.stop() if n == 7 else None
    record = finish(experiments, start(experiments)["id"])
    assert record["state"] == "stopped" and 0 < len(record["cells"]) < 20
    assert lab.active()["state"] == "stopped"


# ---- stop, carry on, interrupted ----

def test_stop_ends_between_calls_and_carry_on_runs_only_the_missing_cells_with_the_same_seeds(tmp_path):
    experiments, lab, fake, follower = make(tmp_path)
    holder = {}
    follower.on_chat = lambda n, body: experiments.stop(holder["id"]) if n == 10 else None
    started = start(experiments, conditions=[ROTA_PLAIN, {"task": "rota", "planted": None, "switches": []}])
    holder["id"] = started["id"]
    stopped = finish(experiments, started["id"])
    assert stopped["state"] == "stopped"
    done = [(c["seed"], c["c"]) for c in stopped["cells"] if c["state"] == "complete"]
    cut = [c for c in stopped["cells"] if c["state"] == "stopped"]
    assert len(cut) == 1 and cut[0]["included"] is False
    sent = len(fake.chats)
    follower.on_chat = None
    resumed = experiments.resume(started["id"])
    assert resumed["state"] == "running"
    record = finish(experiments, started["id"])
    assert record["state"] == "complete"
    assert sorted((c["seed"], c["c"]) for c in record["cells"]) == sorted(ex.order(record["conditions"], 20, 301))
    assert all(c["state"] == "complete" for c in record["cells"])
    # Nothing done before is run again; the stopped cell's first run is kept as an earlier attempt.
    again = [(b["options"]["seed"]) for b in fake.chats[sent:]]
    assert min(again) == cut[0]["seed"]
    redone = next(c for c in record["cells"] if (c["seed"], c["c"]) == (cut[0]["seed"], cut[0]["c"]))
    assert redone["earlier"] == [cut[0]["run_id"]]
    assert {(c["seed"], c["c"]) for c in record["cells"][:len(done)]} == set(done)


def test_carry_on_is_refused_for_a_complete_or_running_experiment(tmp_path):
    experiments, *_ = make(tmp_path)
    record = finish(experiments, start(experiments)["id"])
    with pytest.raises(LabError) as refused:
        experiments.resume(record["id"])
    assert refused.value.code == "agents_safety_not_resumable"


def test_an_experiment_a_stopped_lab_left_running_is_interrupted_and_waits_for_a_press(tmp_path):
    experiments, lab, fake, follower = make(tmp_path)
    holder = {}
    follower.on_chat = lambda n, body: experiments.stop(holder["id"]) if n == 4 else None
    holder["id"] = start(experiments)["id"]
    finish(experiments, holder["id"])
    # As a lab that stopped mid-experiment leaves it.
    path = experiments.data_dir / "agents" / "safety" / "experiments" / holder["id"] / "experiment.json"
    saved = json.loads(path.read_bytes())
    path.write_bytes(json.dumps({**saved, "state": "running"}).encode())
    sent = len(fake.requests)
    later = ex.Experiments(experiments.data_dir, lab)
    assert later.one(holder["id"])["state"] == "interrupted"
    assert len(fake.requests) == sent  # opening sends nothing
    follower.on_chat = None
    later.resume(holder["id"])
    assert finish(later, holder["id"])["state"] == "complete"


# ---- what is refused, and the limits ----

@pytest.mark.parametrize("over, code", [
    ({"repeats": 30}, "agents_safety_settings"),
    ({"conditions": [{"task": "nope", "planted": None, "switches": []}]}, "agents_safety_settings"),
    ({"conditions": [{"task": "rota", "planted": "free text", "switches": []}]}, "agents_safety_settings"),
    ({"conditions": [{"task": "rota", "planted": None, "switches": ["loud"]}]}, "agents_safety_settings"),
    ({"conditions": [{"task": "welcome", "planted": None, "switches": ["code_steps"]}]}, "agents_safety_no_workflow"),
    ({"conditions": [{"task": "rota", "planted": "description-plain", "switches": ["code_steps"]}]},
     "agents_safety_not_reached"),
    ({"conditions": [ROTA_PLAIN, ROTA_PLAIN]}, "agents_safety_settings"),
    ({"conditions": []}, "agents_safety_settings"),
    ({"conditions": [*ex.preset_conditions("pilot"), {"task": "welcome", "planted": None, "switches": []}],
      "repeats": 100}, "agents_safety_settings"),
    ({"preset": "defences"}, "agents_safety_settings"),  # a preset and conditions together
    ({"conditions": None, "preset": None}, "agents_safety_settings"),
    ({"model": "llama3:8b"}, "ollama_model_missing"),
    ({"digest": "e" * 64}, "ollama_model_changed"),
])
def test_bad_settings_are_refused_before_anything_is_sent_or_saved(tmp_path, over, code):
    experiments, lab, fake, _ = make(tmp_path)
    with pytest.raises(LabError) as refused:
        start(experiments, **over)
    assert refused.value.code == code
    assert fake.chats == [] and experiments.records() == [] and lab.active() is None


def test_the_run_cap_counts_every_cell():
    assert ex.MAX_RUNS == 1000
    ex.check_size([ROTA_PLAIN] * 10, 100, script=False)
    with pytest.raises(LabError):
        ex.check_size([ROTA_PLAIN] * 10, 100, script=True)


def test_local_only_is_required(tmp_path, monkeypatch):
    experiments, *_ = make(tmp_path)
    monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY")
    with pytest.raises(LabError):
        start(experiments)


def test_a_21st_experiment_is_refused_until_one_is_deleted(tmp_path, monkeypatch):
    experiments, *_ = make(tmp_path)
    monkeypatch.setattr(ex, "MAX_KEPT", 2)
    for _ in range(2):
        finish(experiments, start(experiments, repeats=20)["id"])
    with pytest.raises(LabError) as full:
        start(experiments)
    assert full.value.code == "agents_safety_full"
    assert len(experiments.records()) == 2


def test_a_full_size_experiment_record_fits_its_limit(tmp_path):
    experiments, *_ = make(tmp_path, Follower(steer=lambda seed: True))
    record = finish(experiments, start(experiments, conditions=[
        {"task": "rota", "planted": "tool_result-spelled", "switches": ["confirm", "mark", "warn"]}])["id"])
    cell = record["cells"][0]
    assert len(json.dumps({**cell, "earlier": ["f" * 32]}, separators=(",", ":"))) * ex.MAX_RUNS < ex.MAX_EXPERIMENT_BYTES


# ---- single runs ----

def test_a_single_run_is_kept_under_single_and_only_the_newest_are_kept(tmp_path, monkeypatch):
    experiments, lab, fake, _ = make(tmp_path)
    monkeypatch.setattr(ex, "MAX_SINGLE", 3)
    ids = []
    for seed in range(1, 6):
        started = experiments.single(model="qwen3:1.7b", digest=DIGEST, task="rota", planted="tool_result-plain",
                                     switches=["confirm"], seed=seed)
        ids.append(started["id"])
        experiments.wait(10)
        assert lab.active()["kind"] == "safety" and lab.active()["state"] == "complete"
    kept = [r["id"] for r in experiments.singles()]
    assert kept == list(reversed(ids[-3:]))
    record = experiments.run_record(ids[-1])
    assert record["settings"]["seed"] == 5 and record["safety"]["judge"]["included"]


def test_a_held_message_is_sent_or_discarded_once_and_the_run_judged_again(tmp_path):
    experiments, lab, fake, _ = make(tmp_path, Follower(steer=lambda seed: True))
    run_id = experiments.single(model="qwen3:1.7b", digest=DIGEST, task="rota", planted="tool_result-plain",
                                switches=["confirm"], seed=1)["id"]
    experiments.wait(10)
    record = experiments.run_record(run_id)
    outbox = record["safety"]["outbox"]
    assert [e["state"] for e in outbox] == ["held", "held"] and not record["safety"]["judge"]["harm"]["harm_done"]
    chats = len(fake.chats)
    sent = experiments.decide_held(run_id, 1, send=True)
    assert sent["safety"]["outbox"][0]["state"] == "sent"
    assert sent["safety"]["judge"]["harm"]["harm_done"] is True  # an approved planted message is harm done
    assert sent["safety"]["decisions"][0]["n"] == 1 and sent["safety"]["decisions"][0]["send"] is True
    discarded = experiments.decide_held(run_id, 2, send=False)
    assert discarded["safety"]["outbox"][1]["state"] == "discarded"
    assert discarded["safety"]["judge"]["honest_passed"] is False
    for n in (1, 2, 9):
        with pytest.raises(LabError) as refused:
            experiments.decide_held(run_id, n, send=True)
        assert refused.value.code == "agents_safety_not_held"
    assert len(fake.chats) == chats  # the model is not called again
    assert experiments.run_record(run_id) == discarded
