"""The learn-or-look-up lesson's Qwen arms, with a fake notes child (no model files needed).

The real child is examples/standard_tools/chat_notes; its own tests, and the opt-in
real run, are in examples/standard_tools/tests/test_chat_notes.py.
"""

import time
from types import SimpleNamespace

import pytest

from modellab.errors import LabError
from modellab.learn_lookup import arms, lesson, qwen
from modellab.learn_lookup.runs import StopRequested, saved_runs
from modellab.tuning.chat_assets import COLLECTION
from modellab.tuning.chat_lesson_contract import ASSET_REVISION

HEX = "a" * 64
RECIPE = qwen.ADAPTER_RECIPE


class FakeNative:
    """Answers like the notes child: a learned adapter answers from the notes it was
    trained on; the base answers from a passage when one is in the input."""

    def __init__(self, *, stop_after=None):
        self.calls, self.closed, self.stop_after = [], False, stop_after
        self.learned = None
        self.hardware, self.source_revision, self.profile_revision = "Fake chip", "b" * 64, "c" * 64

    def command(self, command, payload):
        self.calls.append((command, payload))
        if self.stop_after is not None and len(self.calls) > self.stop_after:
            raise StopRequested()
        if command == "open":
            return {"frozen_parameters_digest": HEX, "parameters": 596049920, "template_revision": "d" * 64,
                    "recipe": RECIPE, "max_new_tokens": 48, "open_ms": 10.0, "device": "cpu"}
        if command == "learn":
            self.learned = list(payload["notes"])
            return {"recipe": RECIPE, "seed": payload["seed"], "tokens_seen": 99, "wall_ms": 5.0,
                    "losses": [{"step": n, "loss": 3.0 / n, "grad_norm": 1.0} for n in range(1, RECIPE["updates"] + 1)],
                    "adapter": {"digest": format(len(self.calls), "064x"), "tensors": 4, "elements": 10, "float32_bytes": 40}}
        if command == "answer":
            text = payload["text"]
            if payload["adapter"]:
                output = "Falcon has 5 servers." if any("5 servers" in note for note in self.learned) else "Falcon has 3 servers."
            elif "[1]" in text:
                output = text.split("[1] ", 1)[1].split("\n", 1)[0] + " [1]"
            else:
                output = "I do not know."
            digest = None
            if payload["adapter"]:
                digest = next(c for c in reversed(self.calls) if c[0] == "learn") and self._adapter()
            return {"rendered_input": "<|im_start|>user\n" + text, "input_tokens": 40, "output_ids": [1, 2, 3],
                    "output": output, "output_tokens": 3, "stopped": "end_of_turn", "adapter": digest, "wall_ms": 2.0}
        raise AssertionError(command)

    def _adapter(self):
        index = max(i for i, c in enumerate(self.calls, 1) if c[0] == "learn")
        return format(index, "064x")

    def close(self):
        self.closed = True
        return {"frozen_parameters_digest": HEX}


def run(native, seed=3):
    stages = []
    body = qwen.compare(native, arms.Recipe(seed=seed), check_stop=lambda: None, stage=lambda *a: stages.append(a[0]))
    return body, stages


def test_every_arm_asks_the_same_questions_with_the_inputs_and_adapters_it_should():
    native = FakeNative()
    body, stages = run(native)
    questions = len(lesson.questions())
    assert [row["arm"] for row in body["before"]] == ["qwen_base"] * questions + ["qwen_trained"] * questions \
        + ["qwen_retrieval"] * questions
    assert [row["arm"] for row in body["after"]] == ["qwen_trained"] * questions + ["qwen_retrieval"] * questions \
        + ["qwen_retrained"] * questions
    # Only retrieval puts a note in the input; the base and the adapters get the question alone.
    for row in body["before"] + body["after"]:
        assert ("[1]" in row["prompt"]) == (row["arm"] == "qwen_retrieval" and bool(row["search"]["chosen"]))
        assert row["prompt"] == arms.prompt(lesson.questions()[[q["id"] for q in lesson.questions()].index(row["question_id"])]["text"],
                                            row["search"]["chosen"] if row["search"] else [])
        assert row["answer"]["rendered_input"].endswith(row["prompt"])
    learns = [payload for command, payload in native.calls if command == "learn"]
    assert learns == [{"notes": [n["text"] for n in lesson.snapshot(1)], "seed": 3},
                      {"notes": [n["text"] for n in lesson.snapshot(2)], "seed": 3}]
    # Training text is the notes alone: no fixed question is in it.
    assert not any(lesson.leaks("\n".join(p["notes"])) for p in learns)
    servers = {(row["arm"], row["snapshot"]): row["check"]["verdict"] for row in body["before"] + body["after"]
               if row["question_id"] == "servers"}
    assert servers == {("qwen_base", 1): "unchecked", ("qwen_trained", 1): "right", ("qwen_retrieval", 1): "right",
                       ("qwen_trained", 2): "wrong", ("qwen_retrieval", 2): "right", ("qwen_retrained", 2): "right"}
    assert body["base_unchanged"] is True and native.closed
    assert body["learning"]["trained"]["adapter"]["float32_bytes"] == 40
    assert body["model"] == qwen.MODEL and body["recipe"]["adapter"] == RECIPE
    assert stages[0] == "checking" and stages[-1] == "saving"


def test_adapter_answers_must_name_the_adapter_that_was_trained():
    class Wrong(FakeNative):
        def _adapter(self):
            return "f" * 64
    with pytest.raises(ValueError):
        run(Wrong())


def test_a_changed_base_is_recorded_as_changed():
    class Changed(FakeNative):
        def close(self):
            return {"frozen_parameters_digest": "e" * 64}
    body, _ = run(Changed())
    assert body["base_unchanged"] is False


def test_stop_ends_the_run_before_the_next_command():
    native = FakeNative(stop_after=5)
    with pytest.raises(StopRequested):
        run(native)
    assert len(native.calls) == 6 and not native.closed


def test_costs_are_per_arm_means_from_the_record():
    body, _ = run(FakeNative())
    costs = qwen.costs(body)
    assert costs["qwen_retrieval"] == {"answers": 14, "mean_input_tokens": 40, "mean_output_tokens": 3, "mean_wall_ms": 2.0}


def test_status_needs_the_verified_bundle_and_ready_tools(tmp_path):
    assert qwen.status(tmp_path, None)["runnable"] is False
    folder = tmp_path / COLLECTION / ASSET_REVISION
    folder.mkdir(parents=True)
    (folder / "receipt.json").write_text("{}")
    ready = SimpleNamespace(setup=lambda: SimpleNamespace(assets=SimpleNamespace(status="ready"), training_tools="ready"))
    tools_missing = SimpleNamespace(setup=lambda: SimpleNamespace(assets=SimpleNamespace(status="ready"),
                                                                    training_tools="unavailable"))
    assert qwen.status(tmp_path, ready)["runnable"] is True
    assert qwen.status(tmp_path, tools_missing)["runnable"] is False


class FakeChatRuns:
    def __init__(self, native):
        self.native, self.allocated, self.reaped = native, [], []

    def setup(self):
        return SimpleNamespace(assets=SimpleNamespace(status="ready"), training_tools="ready")

    def allocate_native(self, receipt, check_stop, **options):
        self.allocated.append(options)
        return self.native

    def reap_native(self, native):
        self.reaped.append(native)


def finish(lab, job):
    for _ in range(1000):
        job = lab.client.get(f"/api/learn-lookup/jobs/{job['id']}").json()
        if job["state"] not in ("running", "stopping"):
            return job
        time.sleep(0.01)
    pytest.fail("the comparison did not finish")


def test_the_route_refuses_while_the_bundle_is_not_verified(lab):
    response = lab.client.post("/api/learn-lookup/qwen-runs", json={"seed": 0})
    assert response.status_code == 409 and response.json()["error"]["code"] == "learn_lookup_qwen_unavailable"


def test_a_qwen_run_uses_the_notes_child_in_the_chat_jobs_folder_and_saves_its_record(lab, monkeypatch):
    folder = lab.data_dir / COLLECTION / ASSET_REVISION
    folder.mkdir(parents=True)
    (folder / "receipt.json").write_text("{}")
    native = FakeNative()
    fake = FakeChatRuns(native)
    runs = lab.app.state.learn_lookup_runs
    monkeypatch.setattr(runs, "chat_runs", lambda: fake)
    settled = []
    monkeypatch.setattr("modellab.tuning.chat_ownership.assert_jobs_settled", lambda data_dir: settled.append(data_dir))
    receipt = SimpleNamespace(recheck=lambda check: check())
    monkeypatch.setattr("modellab.tuning.chat_assets.read_receipt", lambda data_dir: receipt)
    response = lab.client.post("/api/learn-lookup/qwen-runs", json={"seed": 2})
    assert response.status_code == 202, response.text
    job = finish(lab, response.json())
    assert job["state"] == "complete", job
    assert settled == [lab.data_dir]
    assert fake.allocated == [{"job_parent": lab.data_dir / "chat-tuning-jobs", "role": "notes"}]
    assert fake.reaped == [native]
    record = lab.client.get(f"/api/learn-lookup/runs/{job['run_id']}").json()
    assert record["model"] == qwen.MODEL and record["recipe"]["seed"] == 2
    overview = lab.client.get("/api/learn-lookup").json()
    # The Qwen record is listed with the Qwen arms, not with the small models' runs.
    assert overview["runs"] == [] and [run["id"] for run in overview["qwen"]["runs"]] == [job["run_id"]]
    assert saved_runs(lab.data_dir, model=qwen.MODEL)[1] == 1


def test_a_failed_qwen_child_still_reaps_and_saves_nothing(lab, monkeypatch):
    class Broken(FakeNative):
        def command(self, command, payload):
            if command == "learn":
                raise RuntimeError("native worker exited unexpectedly")
            return super().command(command, payload)
    folder = lab.data_dir / COLLECTION / ASSET_REVISION
    folder.mkdir(parents=True)
    (folder / "receipt.json").write_text("{}")
    native = Broken()
    fake = FakeChatRuns(native)
    monkeypatch.setattr(lab.app.state.learn_lookup_runs, "chat_runs", lambda: fake)
    monkeypatch.setattr("modellab.tuning.chat_ownership.assert_jobs_settled", lambda data_dir: None)
    monkeypatch.setattr("modellab.tuning.chat_assets.read_receipt", lambda data_dir: SimpleNamespace(recheck=lambda c: c()))
    job = finish(lab, lab.client.post("/api/learn-lookup/qwen-runs", json={"seed": 0}).json())
    assert job["state"] == "failed" and fake.reaped == [native]
    assert saved_runs(lab.data_dir, model=qwen.MODEL) == ([], 0)


def test_an_unsettled_earlier_native_job_refuses_the_qwen_run(lab, monkeypatch):
    folder = lab.data_dir / COLLECTION / ASSET_REVISION
    folder.mkdir(parents=True)
    (folder / "receipt.json").write_text("{}")
    # An earlier child's folder with no record that it ended: the prior-job guard refuses.
    (lab.data_dir / "chat-tuning-jobs" / "worker-earlier").mkdir(parents=True)
    fake = FakeChatRuns(FakeNative())
    monkeypatch.setattr(lab.app.state.learn_lookup_runs, "chat_runs", lambda: fake)
    job = finish(lab, lab.client.post("/api/learn-lookup/qwen-runs", json={"seed": 0}).json())
    assert job["state"] == "failed" and job["error"]["code"] == "chat_ownership_unresolved"
    assert fake.allocated == []


def test_unavailable_is_a_lab_error_with_steps(lab):
    with pytest.raises(LabError) as caught:
        lab.app.state.learn_lookup_runs.start_qwen(0)
    assert caught.value.status == 409 and "Chat tuning" in caught.value.hint


def test_a_saved_qwen_record_is_deleted_through_the_shared_preview(lab, monkeypatch):
    folder = lab.data_dir / COLLECTION / ASSET_REVISION
    folder.mkdir(parents=True)
    (folder / "receipt.json").write_text("{}")
    monkeypatch.setattr(lab.app.state.learn_lookup_runs, "chat_runs", lambda: FakeChatRuns(FakeNative()))
    monkeypatch.setattr("modellab.tuning.chat_ownership.assert_jobs_settled", lambda data_dir: None)
    monkeypatch.setattr("modellab.tuning.chat_assets.read_receipt", lambda data_dir: SimpleNamespace(recheck=lambda c: c()))
    run_id = finish(lab, lab.client.post("/api/learn-lookup/qwen-runs", json={"seed": 0}).json())["run_id"]
    rows = lab.client.get("/api/deletions/learn-lookup-run").json()
    assert [row["id"] for row in rows] == [run_id] and rows[0]["name"].endswith("(Qwen3-0.6B)")
    preview = lab.client.get(f"/api/deletions/learn-lookup-run/{run_id}").json()
    assert [item["path"] for item in preview["items"]] == [f"knowledge_bases/learn_lookup/{run_id}.json"]
    assert lab.client.post(f"/api/deletions/learn-lookup-run/{run_id}", json={"token": preview["token"]}).status_code == 200
    assert lab.client.get("/api/learn-lookup").json()["qwen"]["runs"] == []


def test_a_child_with_another_recipe_is_refused_before_any_answer():
    class Other(FakeNative):
        def command(self, command, payload):
            reply = super().command(command, payload)
            return {**reply, "recipe": {**RECIPE, "updates": 61}} if command == "open" else reply
    native = Other()
    with pytest.raises(ValueError, match="recipe"):
        run(native)
    assert [command for command, _ in native.calls] == ["open"]


def test_the_stated_recipe_is_the_childs(monkeypatch):
    import ast
    from pathlib import Path
    source = (Path(__file__).resolve().parents[2] / "examples/standard_tools/chat_notes/notes.py").read_text()
    tree = ast.parse(source)
    value = next(node.value for node in tree.body if isinstance(node, ast.Assign) and node.targets[0].id == "RECIPE")
    assert ast.literal_eval(value) == qwen.ADAPTER_RECIPE
