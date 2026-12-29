"""The "Swap one activation" routes: the pair check, the map job, saved maps, Storage and reset.

Every test copies one small saved run trained in the tests (two layers, two heads, 32
wide, a character tokeniser) into its own data folder and starts the real app on it. A
slow step is injected by wrapping the patched pass, never by waiting on the clock: the
job's clock is replaced where the time limit or the hold for Save is tested.
"""

import threading
from shutil import copytree

import pytest

from conftest import running_lab, wait_until
from modellab.inspect import checkpoint, model_prompt_forward
from modellab.interventions import job, jobs, records
from modellab.reset_data import PHRASE
from test_interventions_job import CLEAN, CORRUPTED, FINAL, no_hooks, slot_free
from test_model_prompt_forward import pin

PREFIX = "/api/interventions"


@pytest.fixture(scope="module")
def trained(intervention_files):
    """The session's trained run and private run (`conftest.intervention_files`); each test copies the folder."""
    return intervention_files


@pytest.fixture
def lab(trained, tmp_path):
    folder = tmp_path / "data"
    copytree(trained[0], folder)
    with running_lab(folder) as running:
        yield running


@pytest.fixture
def models(monkeypatch):
    """Every model the reader builds, to check that none keeps a hook."""
    built = []

    def keep(schema, weights):
        model = model_prompt_forward.materialise_eval(schema, weights)
        built.append(model)
        return model

    monkeypatch.setattr(job, "materialise_eval", keep)
    return built


_REVISIONS: dict = {}


def body(lab, trained, **fields):
    # A copied data folder is a new saved file to the reader, so each copy is pinned anew.
    run = trained[1]
    if lab.data_dir not in _REVISIONS:
        _REVISIONS[lab.data_dir] = pin(lab.data_dir, run, FINAL)["expected_revision"]
    return {"run_id": run, "step": FINAL, "expected_revision": _REVISIONS[lab.data_dir], "clean": CLEAN,
            "corrupted": CORRUPTED, **fields}


def finished(client, ticket):
    def done():
        status = client.post(f"{PREFIX}/status", json={"ticket": ticket}).json()
        return status if status["state"] not in ("running", "stopping") else None
    return wait_until(done, 120)


_GATES: list = []


@pytest.fixture(autouse=True)
def release_gates():
    """A failed test must not leave a held job holding the saved-state slot for the next."""
    yield
    while _GATES:
        _GATES.pop().release.set()


class Gate:
    """Hold the job inside its first patched batch until released: an injected slow step."""

    def __init__(self, monkeypatch, then=None):
        _GATES.append(self)
        self.entered, self.release = threading.Event(), threading.Event()
        original = job.patched_logits

        def slow(*args, **kwargs):
            self.entered.set()
            self.release.wait(60)
            if then is not None:
                then()
            return original(*args, **kwargs)

        monkeypatch.setattr(job, "patched_logits", slow)


def test_the_overview_gives_the_limits_and_nothing_is_kept_yet(lab):
    found = lab.client.get(f"{PREFIX}/overview").json()
    assert found["limits"]["max_positions"] == 32 and found["limits"]["told_apart"] == 1.0
    assert found["limits"]["deadline_seconds"] == jobs.DEADLINE_SECONDS == 75.0
    assert found["limits"]["max_archive_bytes"] == 96 * 1024**2
    assert found["kept"] == {"maps": 0, "bytes": 0, "max_maps": 100, "max_bytes": 100 * 256 * 1024,
                             "max_map_bytes": 256 * 1024}
    assert found["busy"] is False


def test_the_check_runs_two_passes_and_says_what_a_map_would_run(lab, trained, models):
    reply = lab.client.post(f"{PREFIX}/check", json=body(lab, trained))
    assert reply.status_code == 200, reply.text
    found = reply.json()
    assert found["usable"] is True and "maps" not in found
    assert found["plan"]["runs"] == job.patched_run_count(2, 2, len(CLEAN)) + 2 + 2 * 2 * 2
    assert found["plan"]["estimate"] is None  # no map drawn in this lab yet
    assert models and all(no_hooks(model) for model in models) and slot_free()
    refused = lab.client.post(f"{PREFIX}/check", json=body(lab, trained, corrupted=CLEAN + "a")).json()
    assert refused["usable"] is False
    assert next(c for c in refused["checks"] if c["name"] == "same_length")["outcome"] == "failed"


def test_the_search_route_answers_with_its_counts(lab, trained):
    reply = lab.client.post(f"{PREFIX}/suggest", json={key: value for key, value in body(lab, trained).items()
                                                       if key != "corrupted"})
    assert reply.status_code == 200, reply.text
    assert reply.json()["suggestion"]["tried"] > 0 and slot_free()


@pytest.mark.parametrize("change", [
    {"clean": ""}, {"step": -1}, {"run_id": "../x"}, {"expected_revision": "f" * 63}, {"extra": 1},
    {"clean": "a" * 4_001}, {"confirm_private": "yes"},
])
def test_bad_bodies_are_refused_in_the_labs_shape(lab, trained, change):
    reply = lab.client.post(f"{PREFIX}/check", json=body(lab, trained, **change))
    assert reply.status_code == 422 and reply.json()["error"]["code"] == "invalid_request"


def test_the_time_limit_is_reported_as_given_whatever_the_clock_reads(lab, trained, monkeypatch):
    """At this clock reading (t + 75) - t is 75.00000000000182: the job reports its limit, not that difference."""
    service = lab.app.state.interventions
    reading = 16323.925035323095
    assert (reading + service.deadline) - reading != service.deadline  # the reading loses the last digit
    monkeypatch.setattr(service, "clock", lambda: reading)
    started = lab.client.post(f"{PREFIX}/start", json=body(lab, trained)).json()
    assert started["deadline_seconds"] == service.deadline == 75.0, started
    done = finished(lab.client, started["ticket"])
    assert done["state"] == "ready" and done["deadline_seconds"] == 75.0, done
    assert slot_free()


def test_a_map_through_the_routes_reports_progress_is_saved_only_on_request_and_reads_back(lab, trained, models):
    client = lab.client
    started = client.post(f"{PREFIX}/start", json=body(lab, trained))
    assert started.status_code == 202, started.text
    ticket = started.json()["ticket"]
    assert started.json()["state"] == "running" and started.json()["deadline_seconds"] == 75.0
    done = finished(client, ticket)
    assert done["state"] == "ready", done
    total = job.patched_run_count(2, 2, len(CLEAN))
    assert (done["done"], done["total"]) == (total, total)
    assert done["result"]["usable"] is True and set(done["result"]["maps"]) == {"resid", "outputs", "heads",
                                                                                 "head_by_position"}
    assert done["holds_saved_state_slot"] is False and slot_free()
    # A training run is recorded beside the map, not refused.
    assert done["result"]["conditions"]["training_running"] == {"at_start": False, "at_end": False}
    assert all(no_hooks(model) for model in models)
    # Nothing is saved until the person asks.
    assert client.get(f"{PREFIX}/records").json()["maps"] == []
    saved = client.post(f"{PREFIX}/save", json={"ticket": ticket})
    assert saved.status_code == 200, saved.text
    summary = saved.json()
    assert summary["run_id"] == trained[1] and summary["step"] == FINAL and summary["private"] is False
    assert client.post(f"{PREFIX}/save", json={"ticket": ticket}).json() == summary  # once only
    assert client.post(f"{PREFIX}/status", json={"ticket": ticket}).json()["record"] == summary
    listed = client.get(f"{PREFIX}/records").json()
    assert listed["maps"] == [summary] and listed["kept"]["maps"] == 1
    whole = client.get(f"{PREFIX}/records/{summary['id']}").json()
    assert whole["version"] == 1 and whole["maps"] == done["result"]["maps"]
    assert whole["source"]["private"] is False and len(whole["digest"]) == 64
    # The next check estimates a map's time from this one, labelled with what it came from.
    estimate = client.post(f"{PREFIX}/check", json=body(lab, trained)).json()["plan"]["estimate"]
    assert estimate["from_seconds"] == done["result"]["conditions"]["seconds"]


def test_a_map_started_while_a_pair_check_runs_is_refused_naming_the_check(lab, trained):
    jobs = lab.app.state.interventions
    jobs._checking += 1  # a check holds the saved-state slot (as run_now does while it runs)
    try:
        refused = lab.client.post(f"{PREFIX}/start", json=body(lab, trained))
    finally:
        jobs._checking -= 1
    error = refused.json()["error"]
    assert refused.status_code == 409 and error["code"] == "intervention_busy"
    assert error["message"] == "A pair check is running in this lab, and it holds the saved model until it ends."
    assert error["hint"] == "Wait for the check to finish, then patch."


def test_a_second_map_or_check_is_refused_while_one_runs_and_stop_keeps_nothing(lab, trained, models, monkeypatch):
    gate = Gate(monkeypatch)
    client = lab.client
    ticket = client.post(f"{PREFIX}/start", json=body(lab, trained)).json()["ticket"]
    assert gate.entered.wait(60)
    held = client.post(f"{PREFIX}/status", json={"ticket": ticket}).json()
    assert held["stage"] == "residual stream" and held["done"] == 0  # the stage being worked on
    activity = client.get("/api/system").json()["activity"]
    assert lab.app.state.interventions.occupied and activity["busy"] is True
    assert activity["inspections"]["interventions"] == 1
    second = client.post(f"{PREFIX}/start", json=body(lab, trained))
    assert second.status_code == 409 and second.json()["error"]["code"] == "intervention_busy"
    check = client.post(f"{PREFIX}/check", json=body(lab, trained))
    assert check.status_code == 409 and check.json()["error"]["code"] == "intervention_busy"
    # Another microscope reading is refused too: the job holds the saved-state slot.
    other = client.post(f"/api/runs/{trained[1]}/model-state", json={"step": FINAL, "confirm_private": True})
    assert other.status_code == 409 and other.json()["error"]["code"] == "model_state_busy"
    stopping = client.post(f"{PREFIX}/cancel", json={"ticket": ticket}).json()
    assert stopping["state"] == "stopping"
    gate.release.set()
    stopped = finished(client, ticket)
    assert stopped["state"] == "stopped" and "result" not in stopped
    save = client.post(f"{PREFIX}/save", json={"ticket": ticket})
    assert save.status_code == 409 and save.json()["error"]["code"] == "intervention_nothing_to_save"
    assert not (lab.data_dir / records.FOLDER).exists()
    assert models and all(no_hooks(model) for model in models) and slot_free()
    assert not lab.app.state.interventions.occupied


def test_a_map_past_its_time_limit_stops_cleanly_and_frees_the_slot(lab, trained, models, monkeypatch):
    service = lab.app.state.interventions
    now = [0.0]
    monkeypatch.setattr(service, "clock", lambda: now[0])

    def late():
        now[0] += service.deadline + 1  # the injected slow step: the clock passes the limit
    gate = Gate(monkeypatch, then=late)
    # The load is recorded when the limit stops the job, so the words can say the computer was busy.
    monkeypatch.setattr(jobs.os, "getloadavg", lambda: (90.0, 80.0, 70.0))
    monkeypatch.setattr(jobs.os, "cpu_count", lambda: 12)
    ticket = lab.client.post(f"{PREFIX}/start", json=body(lab, trained)).json()["ticket"]
    assert gate.entered.wait(60)
    gate.release.set()
    service.wait(60)
    timed_out = lab.client.post(f"{PREFIX}/status", json={"ticket": ticket}).json()
    assert timed_out["state"] == "timed_out" and "result" not in timed_out
    assert (timed_out["load_at_end"], timed_out["cores"]) == (90.0, 12)
    assert timed_out["error"] == {
        "code": "intervention_timeout",
        "message": "The map passed this lesson's time limit of 75 seconds after 76.0 seconds, so it stopped. "
                   "Nothing was kept. When it stopped, the computer's load average was 90.0 on 12 cores. That is "
                   "more work waiting to run than the computer has cores, so the map shared them with other work.",
        "hint": "Patch again when the computer is less busy, or use a shorter pair or a smaller saved model."}
    assert models and all(no_hooks(model) for model in models) and slot_free()
    assert not service.occupied
    # The slot is free for the next reading.
    assert lab.client.post(f"{PREFIX}/check", json=body(lab, trained)).status_code == 200


def test_a_failure_inside_the_map_is_reported_plainly_and_keeps_nothing(lab, trained, models, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("a reading failed at /private/path")

    monkeypatch.setattr(job, "relative_difference", broken)
    ticket = lab.client.post(f"{PREFIX}/start", json=body(lab, trained)).json()["ticket"]
    failed = finished(lab.client, ticket)
    assert failed["state"] == "failed" and failed["error"]["code"] == "intervention_failed"
    assert "/private/path" not in failed["error"]["message"]
    assert all(no_hooks(model) for model in models) and slot_free()
    bad_cell = lab.client.post(f"{PREFIX}/start", json=body(lab, trained, reverse_cells=[[9, 0]]))
    assert bad_cell.status_code == 202, bad_cell.text
    bad_cell = bad_cell.json()["ticket"]
    error = finished(lab.client, bad_cell)["error"]
    assert error["code"] == "intervention_bad_cell" and error["message"].startswith(
        "The reverse-patch cell at layer 9, position 0 is not on this map")


def test_a_finished_map_is_held_for_two_minutes_then_forgotten(lab, trained, monkeypatch):
    service = lab.app.state.interventions
    now = [1_000.0]
    monkeypatch.setattr(service, "clock", lambda: now[0])
    ticket = lab.client.post(f"{PREFIX}/start", json=body(lab, trained)).json()["ticket"]
    service.wait(120)
    ready = lab.client.post(f"{PREFIX}/status", json={"ticket": ticket}).json()
    assert ready["state"] == "ready" and ready["kept_seconds"] == jobs.READY_TTL
    now[0] += jobs.READY_TTL
    gone = lab.client.post(f"{PREFIX}/status", json={"ticket": ticket})
    assert gone.status_code == 404 and gone.json()["error"]["code"] == "intervention_job_not_found"
    assert lab.client.post(f"{PREFIX}/save", json={"ticket": ticket}).status_code == 404


def test_a_restart_forgets_the_job_but_not_a_saved_map(trained, tmp_path):
    folder = tmp_path / "data"
    copytree(trained[0], folder)
    with running_lab(folder) as lab:
        ticket = lab.client.post(f"{PREFIX}/start", json=body(lab, trained)).json()["ticket"]
        finished(lab.client, ticket)
        saved = lab.client.post(f"{PREFIX}/save", json={"ticket": ticket}).json()
        second = lab.client.post(f"{PREFIX}/start", json=body(lab, trained)).json()["ticket"]
    # The lab stopped (and stopped the second job); a new one knows neither ticket.
    with running_lab(folder) as lab:
        for ticket in (ticket, second):
            gone = lab.client.post(f"{PREFIX}/status", json={"ticket": ticket})
            assert gone.status_code == 404
            assert gone.json()["error"]["message"].endswith("and no job survives a restart of the lab.")
        assert [row["id"] for row in lab.client.get(f"{PREFIX}/records").json()["maps"]] == [saved["id"]]
    assert slot_free()


def test_the_lab_stops_a_running_map_when_it_shuts_down(trained, tmp_path, monkeypatch, models):
    gate = Gate(monkeypatch)
    folder = tmp_path / "data"
    copytree(trained[0], folder)
    with running_lab(folder) as lab:
        lab.client.post(f"{PREFIX}/start", json=body(lab, trained))
        assert gate.entered.wait(60)
        service = lab.app.state.interventions
        threading.Timer(0.2, gate.release.set).start()
    assert not service.occupied and slot_free()
    assert all(no_hooks(model) for model in models)
    assert not (folder / records.FOLDER).exists()


def test_a_private_run_needs_the_persons_confirmation(lab, trained):
    _, _, private_run = trained
    revision = pin(lab.data_dir, private_run, 3)["expected_revision"]
    request = {"run_id": private_run, "step": 3, "expected_revision": revision, "clean": "ab", "corrupted": "ac"}
    for route in ("check", "start"):
        refused = lab.client.post(f"{PREFIX}/{route}", json=request)
        assert refused.status_code == 403 and refused.json()["error"]["code"] == "private_training_data"
    assert lab.client.post(f"{PREFIX}/check", json={**request, "confirm_private": True}).status_code == 200


def test_a_saved_private_map_opens_only_with_confirmation(lab):
    result = {"source": {"run_id": "0" * 12, "step": 1, "revision": "f" * 64, "format": "checkpoint"},
              "prompts": {"clean": {"ids": [1, 2]}}, "margins": {"gap": 2.0}, "maps": {}}
    saved = records.save(lab.data_dir, result, private=True)
    refused = lab.client.get(f"{PREFIX}/records/{saved['id']}")
    assert refused.status_code == 403 and refused.json()["error"]["code"] == "private_training_data"
    assert lab.client.get(f"{PREFIX}/records/{saved['id']}", params={"confirm_private": True}).json()["private"]


def test_the_lesson_refuses_a_model_or_file_over_its_limits_with_what_would_fit(lab, trained, monkeypatch):
    request = body(lab, trained)
    monkeypatch.setattr(checkpoint, "MAX_MODEL_BYTES", 1024)
    refused = lab.client.post(f"{PREFIX}/start", json=request)
    assert refused.status_code == 413 and refused.json()["error"]["code"] == "intervention_model_too_large"
    # Refused before the slot is taken, from the run's shape: with a 1 KiB limit nothing fits.
    assert "so no step of this run can be read here" in refused.json()["error"]["message"]
    assert "a vocabulary of up to 0 tokens fits" in refused.json()["error"]["message"]
    monkeypatch.undo()
    monkeypatch.setattr(job, "MAX_ARCHIVE_BYTES", 1024)
    file = lab.client.post(f"{PREFIX}/check", json=request)
    assert file.status_code == 413 and file.json()["error"]["code"] == "intervention_file_too_large"
    assert file.json()["error"]["message"].startswith("This saved step's file is ")
    assert slot_free()


def test_saved_maps_are_bounded_in_count(lab, trained, monkeypatch):
    monkeypatch.setattr(records, "MAX_RECORDS", 1)
    tickets = []
    for _ in range(2):
        ticket = lab.client.post(f"{PREFIX}/start", json=body(lab, trained)).json()["ticket"]
        finished(lab.client, ticket)
        tickets.append(ticket)
        if len(tickets) == 1:
            assert lab.client.post(f"{PREFIX}/save", json={"ticket": ticket}).status_code == 200
    full = lab.client.post(f"{PREFIX}/save", json={"ticket": tickets[1]})
    assert full.status_code == 409 and full.json()["error"]["code"] == "intervention_maps_full"
    assert full.json()["error"]["hint"] == "Delete saved maps on Storage, then save this one."


def test_storage_lists_and_deletes_a_saved_map_and_a_reset_removes_them(lab, trained):
    ticket = lab.client.post(f"{PREFIX}/start", json=body(lab, trained)).json()["ticket"]
    finished(lab.client, ticket)
    saved = lab.client.post(f"{PREFIX}/save", json={"ticket": ticket}).json()
    listed = lab.client.get("/api/deletions/intervention-map").json()
    assert [row["id"] for row in listed] == [saved["id"]]
    assert listed[0]["name"].startswith(f"Patching map of run {trained[1]} step {FINAL}, {len(CLEAN)} positions, ")
    assert listed[0]["bytes"] == saved["disk_bytes"]
    preview = lab.client.get(f"/api/deletions/intervention-map/{saved['id']}").json()
    assert [item["path"] for item in preview["items"]] == [f"interventions/{saved['id']}.json"]
    done = lab.client.post(f"/api/deletions/intervention-map/{saved['id']}", json={"token": preview["token"]})
    assert done.status_code == 200, done.text
    assert lab.client.get("/api/deletions/intervention-map").json() == []
    assert lab.client.get(f"{PREFIX}/records/{saved['id']}").status_code == 404
    for bad in ("..", "A" * 32, "f" * 31, "f" * 32):
        assert lab.client.get(f"/api/deletions/intervention-map/{bad}").status_code == 404, bad

    from modellab.reset_data import COLLECTIONS
    assert "interventions" in COLLECTIONS
    records.save(lab.data_dir, {"source": {"run_id": trained[1], "step": FINAL, "revision": "f" * 64,
                                           "format": "checkpoint"},
                                "prompts": {"clean": {"ids": [1, 2]}}, "margins": {"gap": 1.0}}, private=False)
    plan = lab.client.get("/api/settings/reset-preview").json()
    assert "interventions" in {entry["path"] for entry in plan["entries"]}
    done = lab.client.post("/api/settings/reset", json={"confirmation": PHRASE, "token": plan["token"]})
    assert done.status_code == 200, done.text
    assert not (lab.data_dir / records.FOLDER).exists()


def test_a_reset_waits_while_a_map_runs(lab, trained, monkeypatch):
    gate = Gate(monkeypatch)
    ticket = lab.client.post(f"{PREFIX}/start", json=body(lab, trained)).json()["ticket"]
    assert gate.entered.wait(60)
    plan = lab.client.get("/api/settings/reset-preview").json()
    busy = lab.client.post("/api/settings/reset", json={"confirmation": PHRASE, "token": plan["token"]})
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "reset_busy"
    gate.release.set()
    assert finished(lab.client, ticket)["state"] == "ready"


def test_links_in_the_maps_folder_are_never_followed(lab, tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    (lab.data_dir / records.FOLDER).mkdir()
    (lab.data_dir / records.FOLDER / ("7" * 32 + ".json")).symlink_to(outside)
    assert lab.client.get(f"{PREFIX}/records").json()["maps"] == []
    assert lab.client.get(f"{PREFIX}/records/{'7' * 32}").status_code in (404, 409)
    assert outside.read_text() == "{}"


def test_a_quiet_computer_is_not_blamed_when_a_map_times_out(lab, trained, monkeypatch):
    service = lab.app.state.interventions
    now = [0.0]
    monkeypatch.setattr(service, "clock", lambda: now[0])
    monkeypatch.setattr(jobs.os, "getloadavg", lambda: (3.5, 3.0, 2.0))
    monkeypatch.setattr(jobs.os, "cpu_count", lambda: 12)
    gate = Gate(monkeypatch, then=lambda: now.__setitem__(0, service.deadline + 1))
    ticket = lab.client.post(f"{PREFIX}/start", json=body(lab, trained)).json()["ticket"]
    assert gate.entered.wait(60)
    gate.release.set()
    service.wait(60)
    error = lab.client.post(f"{PREFIX}/status", json={"ticket": ticket}).json()["error"]
    assert error["message"].endswith("Nothing was kept. When it stopped, the computer's load average was 3.5 on "
                                     "12 cores.")
    assert error["hint"].startswith("Use a shorter pair or a smaller saved model")


def test_a_failure_reading_the_training_status_never_holds_the_slot(lab, trained, monkeypatch):
    # Whether a run is training is only recorded beside the map. If it cannot be read, at
    # the start (when the slot is about to be taken) or at the end, the map still runs,
    # records "unknown" (null), and the job never leaves the slot or the lab busy.
    service = lab.app.state.interventions

    def broken():
        raise RuntimeError("the training status could not be read")
    monkeypatch.setattr(service, "training", broken)
    started = lab.client.post(f"{PREFIX}/start", json=body(lab, trained))
    assert started.status_code == 202, started.text
    done = finished(lab.client, started.json()["ticket"])
    assert done["state"] == "ready", done
    assert done["result"]["conditions"]["training_running"] == {"at_start": None, "at_end": None}
    assert not service.occupied and slot_free()


def test_a_thread_that_cannot_start_releases_the_slot(lab, trained, monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("can't start new thread")
    monkeypatch.setattr(jobs.catalogue_owner, "start_thread", refuse)
    with pytest.raises(RuntimeError):
        lab.client.post(f"{PREFIX}/start", json=body(lab, trained))
    assert slot_free() and not lab.app.state.interventions.occupied


def test_a_failure_after_the_reading_still_ends_the_job(lab, trained, monkeypatch):
    # Anything that raises after the reader has let go must not leave the job running.
    service = lab.app.state.interventions
    monkeypatch.setattr(job, "run_admitted", lambda *args: b"not a reply")
    ticket = lab.client.post(f"{PREFIX}/start", json=body(lab, trained)).json()["ticket"]
    service.wait(120)
    failed = lab.client.post(f"{PREFIX}/status", json={"ticket": ticket}).json()
    assert failed["state"] == "failed" and failed["error"]["code"] == "intervention_failed"
    assert not service.occupied and slot_free()


def test_two_saves_at_once_write_one_record(lab, trained):
    ticket = lab.client.post(f"{PREFIX}/start", json=body(lab, trained)).json()["ticket"]
    assert finished(lab.client, ticket)["state"] == "ready"
    replies, start = [], threading.Barrier(2)

    def press():
        start.wait(10)
        replies.append(lab.client.post(f"{PREFIX}/save", json={"ticket": ticket}).json())
    pressing = [threading.Thread(target=press) for _ in range(2)]
    for thread in pressing:
        thread.start()
    for thread in pressing:
        thread.join(60)
    assert len(replies) == 2 and replies[0] == replies[1]
    assert len(lab.client.get(f"{PREFIX}/records").json()["maps"]) == 1


def test_a_damaged_saved_map_is_refused_plainly_and_storage_can_still_delete_it(lab, trained):
    ticket = lab.client.post(f"{PREFIX}/start", json=body(lab, trained)).json()["ticket"]
    finished(lab.client, ticket)
    saved = lab.client.post(f"{PREFIX}/save", json={"ticket": ticket}).json()
    path = lab.data_dir / records.FOLDER / f"{saved['id']}.json"
    path.write_bytes(path.read_bytes().replace(b'"gap":', b'"gap": ', 1)[:-10])  # cut short
    opened = lab.client.get(f"{PREFIX}/records/{saved['id']}")
    assert opened.status_code == 409 and opened.json()["error"]["code"] == "intervention_map_damaged"
    assert lab.client.get(f"{PREFIX}/records").json()["maps"] == []
    listed = lab.client.get("/api/deletions/intervention-map").json()
    assert [(row["id"], row["name"]) for row in listed] == [(saved["id"], "Patching map (it could not be verified)")]
    from shared_deletion import delete_item
    assert delete_item(lab.client, "intervention-map", saved["id"]).status_code == 200
    assert not path.exists()


def test_deleting_the_run_while_its_map_runs_fails_the_map_and_keeps_nothing(lab, trained, monkeypatch, models):
    from shared_deletion import delete_item

    gate = Gate(monkeypatch)
    ticket = lab.client.post(f"{PREFIX}/start", json=body(lab, trained)).json()["ticket"]
    assert gate.entered.wait(60)
    # The run's deletion is not refused (the map holds the weights in memory, as every
    # microscope view does), but the reader checks the file again before the result is
    # published, so the job fails, keeps nothing and says why.
    assert delete_item(lab.client, "run", trained[1]).status_code == 200
    gate.release.set()
    failed = finished(lab.client, ticket)
    assert failed["state"] == "failed" and "result" not in failed
    assert failed["error"] == {"code": "checkpoint_changed",
                               "message": "The saved step changed or was deleted while it was being read, so "
                                          "nothing was kept.", "hint": "Choose a saved step again, then patch."}
    assert all(no_hooks(model) for model in models) and slot_free() and not lab.app.state.interventions.occupied
    assert not (lab.data_dir / records.FOLDER).exists()
