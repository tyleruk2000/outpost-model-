"""The timeline: one run's saved steps played in order, to watch the model learn.

Three routes sweep a run's checkpoints and snapshots (at most `timeline.MAX_STEPS`,
thinned evenly, and `timeline.STEPS_PER_REQUEST` loaded per request): one attention
head's row on a fixed prompt, the vocabulary map turned to match the last step's, and the
surprise of a fixed passage.
"""

import asyncio
import json
import math
import shutil
import threading
from itertools import pairwise

import pytest
import torch
from test_kinds import trained_run as train_by_hand
from test_runs_api import sample_config, start, wait_for_status

from modellab.errors import LabError
from modellab.inspect import timeline
from modellab.kinds import gpt_kind, registry
from modellab.kinds.gpt_kind import GPTKind
from modellab.training.runs import RunStore

PROMPT = "To be, or not to be"
PASSAGE = "Learn the frequencies of your local stations now and write them inside the lid of the radio."


def ok(response) -> dict:
    assert response.status_code == 200, response.json()
    return response.json()


def error(response, status: int = 400) -> dict:
    assert response.status_code == status, response.json()
    return response.json()["error"]


@pytest.fixture(scope="module")
def run(trained_lab) -> dict:
    """A tiny GPT trained for 30 steps with a snapshot every 5: steps 5 to 25 are
    snapshots and step 30 is the final checkpoint."""
    config = sample_config(trained_lab, steps=30, warmup_steps=5, eval_interval=30, snapshot_interval=5)
    finished = wait_for_status(trained_lab.client, start(trained_lab, config)["id"], "finished", "failed")
    assert finished["status"] == "finished", finished["error"]
    assert (finished["snapshots"], finished["checkpoints"]) == ([5, 10, 15, 20, 25], [30])
    return finished


def copied_run(lab, run: dict, steps: list[int], folder: str = "snapshots") -> str:
    """A new run with `run`'s config whose `folder` holds `run`'s step-5 snapshot copied
    to each of `steps`: many saved steps for the price of one file."""
    store = RunStore(lab.data_dir)
    new = store.create("gpt", run["config"])
    store.set_status(new.id, "finished")
    source = torch.load(store.snapshot_path(run["id"], 5), map_location="cpu", weights_only=True)
    target = store.root / new.id / folder
    target.mkdir(exist_ok=True)
    for step in steps:
        torch.save({**source, "run_id": new.id, "step": step}, target / f"step_{step}.pt")
    return new.id


def attention(lab, run_id: str, **body):
    return lab.client.post(f"/api/runs/{run_id}/timeline/attention", json=body)


def vocab_map(lab, run_id: str, steps: list[int] | None = None, reference_step: int | None = None):
    params = {key: value for key, value in (("steps", steps), ("reference_step", reference_step)) if value is not None}
    return lab.client.get(f"/api/runs/{run_id}/timeline/vocab-map", params=params or None)


def surprise(lab, run_id: str, **body):
    return lab.client.post(f"/api/runs/{run_id}/timeline/surprise", json=body)


# Which steps


def test_thinning_keeps_the_first_and_last_and_spreads_the_rest_by_index():
    steps = list(range(10, 1010, 10))  # 100 steps
    thinned = timeline.thin(steps)
    assert len(thinned) == timeline.MAX_STEPS == 60
    assert (thinned[0], thinned[-1]) == (10, 1000)
    assert thinned == sorted(set(thinned))
    gaps = {b - a for a, b in pairwise(thinned)}
    assert gaps <= {10, 20}  # evenly by index: each gap skips at most one step
    assert timeline.thin(steps) == thinned  # the same every time
    assert timeline.thin([4, 8]) == [4, 8]


def test_more_than_sixty_steps_are_thinned_to_sixty_with_the_first_and_last(trained_lab, run):
    run_id = copied_run(trained_lab, run, list(range(1, 71)))
    found = ok(vocab_map(trained_lab, run_id))
    assert len(found["all_steps"]) == 60
    assert (found["all_steps"][0], found["all_steps"][-1]) == (1, 70)
    # Without steps asked for, the first piece of the thinned list.
    assert found["steps"] == found["all_steps"][: timeline.STEPS_PER_REQUEST]
    assert len(found["frames"]) == timeline.STEPS_PER_REQUEST

    asked = ok(attention(trained_lab, run_id, text=PROMPT, steps=found["all_steps"][-3:]))
    assert asked["steps"] == found["all_steps"][-3:] and asked["all_steps"] == found["all_steps"]

    refused = error(attention(trained_lab, run_id, text=PROMPT, steps=found["all_steps"][:13]))
    assert refused["code"] == "bad_steps" and "12" in refused["message"]
    assert error(surprise(trained_lab, run_id, text=PROMPT, steps=[]))["code"] == "bad_steps"


def test_a_run_with_one_checkpoint_gives_one_frame(trained_lab, run):
    run_id = copied_run(trained_lab, run, [7], folder="checkpoints")
    assert len(ok(vocab_map(trained_lab, run_id))["frames"]) == 1
    found = ok(attention(trained_lab, run_id, text=PROMPT))
    assert (found["steps"], found["all_steps"], len(found["rows"])) == ([7], [7], 1)
    assert len(ok(surprise(trained_lab, run_id, text=PASSAGE))["mean_loss"]) == 1


def test_a_run_with_nothing_saved_is_refused(trained_lab, run):
    store = RunStore(trained_lab.data_dir)
    empty = store.create("gpt", run["config"])
    store.set_status(empty.id, "finished")
    assert error(vocab_map(trained_lab, empty.id), 404)["code"] == "checkpoint_not_found"


def removed_while_loading(monkeypatch, *names: str) -> None:
    """Make the step files with these names vanish as they are being opened."""
    real = GPTKind.load

    def load(self, info, checkpoint, data_dir, device):
        if checkpoint.name in names:
            checkpoint.unlink()  # deleted (with the run's snapshots, say) mid-request
            raise FileNotFoundError(checkpoint)
        return real(self, info, checkpoint, data_dir, device)

    monkeypatch.setattr(GPTKind, "load", load)


def test_a_step_that_cannot_be_opened_is_listed_as_missing(trained_lab, run, monkeypatch):
    run_id = copied_run(trained_lab, run, [1, 2, 3])
    removed_while_loading(monkeypatch, "step_2.pt")
    found = ok(attention(trained_lab, run_id, text=PROMPT))
    assert found["steps"] == [1, 3] and found["missing"] == [2]
    assert found["unreadable"] == [] and len(found["rows"]) == 2
    # A step asked for that the run does not have is missing too.
    assert ok(surprise(trained_lab, run["id"], text=PASSAGE, steps=[5, 6]))["missing"] == [6]


def unreadable_at(monkeypatch, *names: str) -> None:
    """Make the files with these names fail to load as a damaged checkpoint does."""
    real = GPTKind.load

    def load(self, info, checkpoint, data_dir, device):
        if checkpoint.name in names:
            raise LabError("checkpoint_unreadable", f"The checkpoint {checkpoint.name} cannot be read.", "")
        return real(self, info, checkpoint, data_dir, device)

    monkeypatch.setattr(GPTKind, "load", load)


def test_a_step_that_cannot_be_read_is_skipped_and_said_so(trained_lab, run, monkeypatch):
    unreadable_at(monkeypatch, "step_15.pt")
    for found in (ok(attention(trained_lab, run["id"], text=PROMPT)), ok(vocab_map(trained_lab, run["id"])),
                  ok(surprise(trained_lab, run["id"], text=PASSAGE))):
        assert found["steps"] == [5, 10, 20, 25, 30]
        assert (found["missing"], found["unreadable"]) == ([15], [15])
    # Nothing readable at all: a refusal that says why.
    refused = error(attention(trained_lab, run["id"], text=PROMPT, steps=[15]), 404)
    assert refused["code"] == "checkpoint_not_found" and "could not be read" in refused["message"]


def test_a_failure_the_whole_run_shares_fails_the_request_with_its_own_code(trained_lab, run, monkeypatch):
    def load(self, info, checkpoint, data_dir, device):
        raise LabError("tokeniser_not_ready", "The run's tokeniser is still training.", "Wait for it.", status=409)

    monkeypatch.setattr(GPTKind, "load", load)
    for response in (vocab_map(trained_lab, run["id"]), attention(trained_lab, run["id"], text=PROMPT),
                     surprise(trained_lab, run["id"], text=PASSAGE)):
        assert error(response, 409)["code"] == "tokeniser_not_ready"


def test_a_missing_shared_file_or_a_fault_in_the_code_is_not_called_a_missing_step(trained_lab, run, monkeypatch):
    def tokeniser_gone(self, info, checkpoint, data_dir, device):
        raise FileNotFoundError(data_dir / "tokenisers" / "gone.json")  # the step's own file is still there

    monkeypatch.setattr(GPTKind, "load", tokeniser_gone)
    with pytest.raises(FileNotFoundError):
        timeline.attention(trained_lab.data_dir, run["id"], PROMPT, None, None, 0, 0)

    def broken(self, info, checkpoint, data_dir, device):
        raise AttributeError("a fault in the code")

    monkeypatch.setattr(GPTKind, "load", broken)
    with pytest.raises(AttributeError):
        timeline.surprise(trained_lab.data_dir, run["id"], PASSAGE, None)


def test_an_unreadable_final_step_makes_the_latest_readable_one_the_maps_reference(trained_lab, run, monkeypatch):
    unreadable_at(monkeypatch, "step_30.pt")
    found = ok(vocab_map(trained_lab, run["id"]))
    assert found["reference_step"] == 25
    assert found["steps"] == [5, 10, 15, 20, 25]
    assert (found["missing"], found["unreadable"]) == ([30], [30])
    assert found["fit"][-1] == 0  # the reference, left as it is
    final = unaligned(trained_lab, run["id"], [25])[0]
    assert found["frames"][-1] == [{"id": point["id"], "x": point["x"], "y": point["y"]} for point in final]


def test_a_missing_or_unknown_reference_is_refused_clearly(trained_lab, run, monkeypatch):
    with pytest.raises(LabError) as caught:
        timeline.vocab_map(trained_lab.data_dir, run["id"], [5], reference_step=7)
    assert caught.value.code == "bad_reference_step" and "7" in caught.value.message
    unreadable_at(monkeypatch, "step_20.pt")
    with pytest.raises(LabError) as caught:
        timeline.vocab_map(trained_lab.data_dir, run["id"], [5], reference_step=20)
    assert caught.value.code == "timeline_reference_unavailable"
    assert "The map's reference, step 20" in caught.value.message and "could not be read" in caught.value.message


def test_a_reference_step_sent_back_keeps_every_piece_turned_to_the_same_frame(trained_lab, run):
    together = timeline.vocab_map(trained_lab.data_dir, run["id"], [5, 10, 15, 20], reference_step=20)
    first = timeline.vocab_map(trained_lab.data_dir, run["id"], [5, 10], reference_step=20)
    rest = timeline.vocab_map(trained_lab.data_dir, run["id"], [15, 20], reference_step=20)
    assert first["reference_step"] == rest["reference_step"] == 20
    assert first["frames"] + rest["frames"] == together["frames"]
    assert together["frames"] != ok(vocab_map(trained_lab, run["id"], [5, 10, 15, 20]))["frames"]


def test_what_can_be_checked_is_checked_before_any_step_is_opened(trained_lab, run, monkeypatch):
    def load(*args):
        raise AssertionError("a checkpoint was opened")

    monkeypatch.setattr(GPTKind, "load", load)
    assert error(attention(trained_lab, run["id"], text=PROMPT, layer=2))["code"] == "bad_layer"
    assert error(attention(trained_lab, run["id"], text=PROMPT, head=2))["code"] == "bad_layer"
    assert error(surprise(trained_lab, run["id"], ids=[1] * 513))["code"] == "text_too_long"


def test_the_timeline_needs_the_ability(trained_lab, run, monkeypatch):
    monkeypatch.setattr(gpt_kind, "GPT_ABILITIES", [a for a in gpt_kind.GPT_ABILITIES if a != "timeline"])
    for response in (vocab_map(trained_lab, run["id"]), attention(trained_lab, run["id"], text=PROMPT),
                     surprise(trained_lab, run["id"], text=PASSAGE)):
        assert error(response)["code"] == "ability_unavailable"


def test_the_sweep_leaves_explores_adapters_alone(trained_lab, run):
    explored = registry.load_adapter(trained_lab.data_dir, run["id"], 30)
    kept = list(registry._adapters)
    ok(attention(trained_lab, run["id"], text=PROMPT))
    ok(vocab_map(trained_lab, run["id"]))
    assert list(registry._adapters) == kept
    assert registry.load_adapter(trained_lab.data_dir, run["id"], 30) is explored


# Attention


def test_attention_rows_are_one_heads_row_at_every_step_and_sum_to_one(trained_lab, run):
    found = ok(attention(trained_lab, run["id"], text=PROMPT, position=5, layer=1, head=1))
    assert found["steps"] == found["all_steps"] == [5, 10, 15, 20, 25, 30]
    assert (found["position"], found["layer"], found["head"], found["missing"]) == (5, 1, 1, [])
    assert len(found["tokens"]) == len(PROMPT)  # a character tokeniser
    assert found["uniform_entropy"] == pytest.approx(math.log(6), abs=1e-4)
    for row, entropy in zip(found["rows"], found["entropy"], strict=True):
        assert len(row) == len(PROMPT)
        assert sum(row) == pytest.approx(1, abs=1e-3)
        assert all(p == 0 for p in row[6:])  # a token cannot look ahead
        assert entropy == pytest.approx(-sum(p * math.log(p) for p in row if p > 0), abs=1e-3)
        assert 0 <= entropy <= found["uniform_entropy"] + 1e-4
    # The final step's row is what Explore shows for that head.
    explored = ok(trained_lab.client.post("/api/inspect", json={
        "run_id": run["id"], "step": 30, "text": PROMPT, "position": 5, "parts": ["attention_row"]}))
    assert found["rows"][-1] == explored["attention_row"][1][1]
    # The rows change as the model learns.
    assert found["rows"][0] != found["rows"][-1]


def test_attention_takes_ids_and_checks_the_head(trained_lab, run):
    ids = ok(trained_lab.client.post(f"/api/runs/{run['id']}/encode", json={"text": PROMPT}))["tokens"]
    by_ids = ok(attention(trained_lab, run["id"], ids=[token["id"] for token in ids], steps=[5]))
    assert by_ids["rows"] == ok(attention(trained_lab, run["id"], text=PROMPT, steps=[5]))["rows"]
    assert error(attention(trained_lab, run["id"], text=PROMPT, head=2))["code"] == "bad_layer"
    assert error(attention(trained_lab, run["id"], text=PROMPT, position=99))["code"] == "bad_position"


# The vocabulary map


def movement(frames: list[list[dict]]) -> list[float]:
    """How far the points move on average from each frame to the next."""
    def points(frame):
        return torch.tensor([[point["x"], point["y"]] for point in frame], dtype=torch.float64)

    return [float((points(b) - points(a)).norm(dim=1).mean()) for a, b in pairwise(frames)]


def unaligned(lab, run_id: str, steps: list[int]) -> list[list[dict]]:
    """Each step's map as Explore draws it alone: its own axes, not turned to match."""
    return [ok(lab.client.get(f"/api/runs/{run_id}/vocab-map", params={"step": step})) for step in steps]


def test_the_vocab_map_has_a_frame_for_every_step_ending_at_explores_map(trained_lab, run):
    found = ok(vocab_map(trained_lab, run["id"]))
    vocab = ok(trained_lab.client.get(f"/api/runs/{run['id']}/vocab"))
    assert found["steps"] == [5, 10, 15, 20, 25, 30] and found["reference_step"] == 30
    assert (found["shown"], found["of"], found["chosen_by"]) == (len(vocab), len(vocab), "all")
    assert found["tokens"] == vocab
    assert len(found["frames"]) == len(found["explained"]) == len(found["fit"]) == 6
    assert all(0 < explained <= 1 for explained in found["explained"])
    # The reference fits itself exactly; the others as well as a turn allows.
    assert found["fit"][-1] == 0 and all(fit >= 0 for fit in found["fit"])
    assert found["unreadable"] == []
    # Every frame is turned to match the last, which is therefore Explore's own map.
    final = unaligned(trained_lab, run["id"], [30])[0]
    assert found["frames"][-1] == [{"id": point["id"], "x": point["x"], "y": point["y"]} for point in final]


def test_fetching_the_map_in_pieces_gives_the_same_coordinates(trained_lab, run):
    together = ok(vocab_map(trained_lab, run["id"]))
    first = ok(vocab_map(trained_lab, run["id"], [5, 10]))
    rest = ok(vocab_map(trained_lab, run["id"], [15, 20, 25, 30]))
    assert first["frames"] + rest["frames"] == together["frames"]
    assert first["explained"] + rest["explained"] == together["explained"]


def test_the_aligned_map_moves_no_more_than_the_unaligned_one(trained_lab, run):
    found = ok(vocab_map(trained_lab, run["id"]))
    plain = unaligned(trained_lab, run["id"], found["steps"])
    assert sum(movement(found["frames"])) <= sum(movement(plain)) + 1e-3


def test_a_mirrored_frame_is_turned_back(lab, ctx_factory):
    info = train_by_hand(lab, ctx_factory, steps=4, snapshot_interval=1)
    store = RunStore(lab.data_dir)
    assert store.get(info.id).steps_available == [1, 2, 3, 4]
    before = ok(vocab_map(lab, info.id))
    plain_before = unaligned(lab, info.id, [2])[0]
    # Reflect step 2's embedding table in the hyperplane across its second principal
    # direction: the map's y axis flips, and its fixed axis sign cannot undo that.
    path = store.snapshot_path(info.id, 2)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    table = saved["model"]["tok_emb.weight"]
    _, _, directions = torch.linalg.svd(table - table.mean(dim=0), full_matrices=False)
    second = directions[1]
    mirrored = table - 2 * torch.outer(table @ second, second)
    saved["model"]["tok_emb.weight"] = mirrored
    saved["model"]["head.weight"] = mirrored  # tied: the same table
    torch.save(saved, path)
    registry.forget_adapters(info.id)  # Explore's map of step 2 must be read again

    found = ok(vocab_map(lab, info.id))
    plain = unaligned(lab, info.id, found["steps"])
    # Drawn alone, step 2 is now upside down...
    for point, earlier in zip(plain[1], plain_before, strict=True):
        assert (point["x"], point["y"]) == pytest.approx((earlier["x"], -earlier["y"]), abs=1e-3)
    # ...and turned to match the last step, it is where it was.
    for point, earlier in zip(found["frames"][1], before["frames"][1], strict=True):
        assert (point["x"], point["y"]) == pytest.approx((earlier["x"], earlier["y"]), abs=1e-3)
    aligned_moves, plain_moves = movement(found["frames"]), movement(plain)
    # Into and out of the mirrored frame, the unaligned points jump across the map.
    assert aligned_moves[0] < plain_moves[0] and aligned_moves[1] < plain_moves[1]
    assert sum(aligned_moves) < sum(plain_moves)


def test_alignment_turns_and_reflects_points_onto_the_reference():
    generator = torch.Generator().manual_seed(0)
    reference = torch.randn(50, 2, generator=generator, dtype=torch.float64)
    angle = 0.7
    turn = torch.tensor([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]], dtype=torch.float64)
    mirror = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.float64)
    moved = reference @ mirror @ turn
    assert torch.allclose(timeline.align(moved, reference), reference)
    assert torch.allclose(timeline.align(reference, reference), reference)


def test_a_large_vocabulary_shows_its_first_two_thousand_tokens():
    assert timeline.shown_ids(300) == (list(range(300)), "all")
    assert timeline.shown_ids(8192) == (list(range(2000)), "first")


# Surprise


def test_mean_surprise_falls_from_the_first_snapshot_to_the_last(trained_lab, run):
    found = ok(surprise(trained_lab, run["id"], text=PASSAGE))
    assert found["steps"] == [5, 10, 15, 20, 25, 30] and found["missing"] == []
    assert len(found["tokens"]) == len(PASSAGE)
    assert found["mean_loss"][0] > found["mean_loss"][-1]
    for losses, mean in zip(found["losses"], found["mean_loss"], strict=True):
        assert len(losses) == len(PASSAGE) and losses[0] is None
        assert mean == pytest.approx(sum(losses[1:]) / (len(losses) - 1), abs=1e-3)
    # The last step's losses are Explore's surprise for that checkpoint.
    explored = ok(trained_lab.client.post("/api/inspect/surprise", json={"run_id": run["id"], "step": 30, "text": PASSAGE}))
    assert found["losses"][-1] == [token["loss"] for token in explored["tokens"]]
    assert found["uniform_loss"] == explored["uniform_loss"]


def test_surprise_takes_at_most_512_tokens(trained_lab, run):
    refused = error(surprise(trained_lab, run["id"], text="a" * 513))
    assert refused["code"] == "text_too_long" and "512" in refused["message"]
    assert len(ok(surprise(trained_lab, run["id"], text="a" * 512, steps=[5]))["losses"][0]) == 512


# Next-token chances for the same candidates


def chances(lab, run_id: str, **body):
    return lab.client.post(f"/api/runs/{run_id}/timeline/chances", json=body)


def test_chances_follow_the_same_candidate_ids_across_steps_after_a_whole_vocabulary_softmax(trained_lab, run):
    first = ok(chances(trained_lab, run["id"], text="Learn the", steps=[30]))
    candidates = first["candidates"]
    assert len(candidates) == 5 and first["steps"] == [30]
    later = ok(chances(trained_lab, run["id"], ids=[token["id"] for token in first["tokens"]],
                       candidates=candidates, steps=[5, 30]))
    assert later["candidates"] == candidates and later["steps"] == [5, 30]
    assert later["chances"][1] == first["chances"][0]
    for row, rest in zip(later["chances"], later["others"], strict=True):
        assert len(row) == 5 and sum(row) + rest == pytest.approx(1, abs=1e-4)
    # The final step's chances are Explore's own odds for the same prompt and checkpoint.
    explored = ok(trained_lab.client.post("/api/inspect", json={"run_id": run["id"], "step": 30, "text": "Learn the",
                                                                "parts": ["odds"]}))
    odds = {candidate["id"]: candidate["prob"] for candidate in explored["odds"]["raw"]}
    for id, chance in zip(candidates, later["chances"][1], strict=True):
        assert chance == pytest.approx(odds[id], abs=1e-4)


def test_chances_refuse_a_candidate_outside_the_vocabulary(trained_lab, run):
    refused = error(chances(trained_lab, run["id"], text="Learn", candidates=[10**6], steps=[30]))
    assert refused["code"] == "bad_candidates"


def test_chances_refuse_a_candidate_named_twice_whose_share_would_be_counted_twice(trained_lab, run):
    refused = error(chances(trained_lab, run["id"], text="Learn", candidates=[1, 1], steps=[30]))
    assert refused["code"] == "bad_candidates"


def test_the_map_route_takes_a_reference_step(trained_lab, run):
    found = ok(vocab_map(trained_lab, run["id"], [5, 10], reference_step=20))
    assert found["reference_step"] == 20
    assert found["frames"] == timeline.vocab_map(trained_lab.data_dir, run["id"], [5, 10], reference_step=20)["frames"]
    assert len(found["fit"]) == 2 and found["unreadable"] == []
    refused = error(vocab_map(trained_lab, run["id"], [5], reference_step=7))
    assert refused["code"] == "bad_reference_step" and "7" in refused["message"]


def test_fetching_in_pieces_with_the_fallback_reference_gives_one_frame_of_reference(trained_lab, run, monkeypatch):
    unreadable_at(monkeypatch, "step_30.pt")
    together = ok(vocab_map(trained_lab, run["id"], [5, 10, 15, 20, 25]))
    first = ok(vocab_map(trained_lab, run["id"], [5, 10]))
    rest = ok(vocab_map(trained_lab, run["id"], [15, 20, 25]))
    assert together["reference_step"] == first["reference_step"] == rest["reference_step"] == 25
    assert first["frames"] + rest["frames"] == together["frames"]
    assert first["fit"] + rest["fit"] == together["fit"]


def test_the_fallback_says_which_step_it_tried_and_gives_up_after_five(trained_lab, run, monkeypatch):
    run_id = copied_run(trained_lab, run, [1, 2, 3])
    unreadable_at(monkeypatch, "step_3.pt")
    removed_while_loading(monkeypatch, "step_2.pt")
    found = ok(vocab_map(trained_lab, run_id))
    assert found["reference_step"] == 1
    assert found["missing"] == [2, 3]
    assert found["unreadable"] == [3]

    run_id = copied_run(trained_lab, run, list(range(1, 8)))
    unreadable_at(monkeypatch, *(f"step_{step}.pt" for step in range(1, 8)))
    refused = error(vocab_map(trained_lab, run_id), 404)
    assert "steps 7, 6, 5, 4 and 3" in refused["message"]


def test_an_unreadable_only_reference_is_named_as_one_step(trained_lab, run, monkeypatch):
    run_id = copied_run(trained_lab, run, [1])
    unreadable_at(monkeypatch, "step_1.pt")
    refused = error(vocab_map(trained_lab, run_id), 404)
    assert "last saved step (step 1)" in refused["message"]


def test_default_reference_tries_readable_steps_outside_the_thinned_frames(trained_lab, run, monkeypatch):
    run_id = copied_run(trained_lab, run, list(range(1, 71)))
    unreadable_at(monkeypatch, "step_70.pt")
    removed_while_loading(monkeypatch, "step_69.pt", "step_68.pt")
    found = ok(vocab_map(trained_lab, run_id, [66, 67, 68, 69, 70]))
    assert 67 not in found["all_steps"]
    assert found["reference_step"] == 67
    assert found["steps"] == [66, 67]
    assert found["missing"] == [68, 69, 70]
    assert found["unreadable"] == [70]


@pytest.mark.parametrize("code,status", [
    ("checkpoint_access_denied", 403), ("out_of_memory", 503), ("checkpoint_read_failed", 503),
])
def test_reference_sweep_preserves_operational_errors(trained_lab, run, monkeypatch, code, status):
    original = registry.read_step
    tried = []

    def read_step(store, info, step, device):
        tried.append(step)
        if step == 30:
            raise LabError("checkpoint_unreadable", "Damaged.", status=400)
        if step == 25:
            raise LabError(code, "Checkpoint could not be accessed.", status=status)
        return original(store, info, step, device)

    monkeypatch.setattr(registry, "read_step", read_step)
    refused = error(vocab_map(trained_lab, run["id"]), status)
    assert refused["code"] == code
    assert tried == [30, 25]


def test_a_turned_and_mirrored_copy_of_the_reference_fits_it_exactly(trained_lab, run):
    run_id = copied_run(trained_lab, run, [1, 2])
    # Step 1 becomes step 2's embeddings turned and mirrored in all C dimensions: the
    # same picture, differently oriented, so the best turn puts it back exactly.
    path = RunStore(trained_lab.data_dir).snapshot_path(run_id, 1)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    table = saved["model"]["tok_emb.weight"]
    width = table.shape[1]
    turn, _ = torch.linalg.qr(torch.randn(width, width, generator=torch.Generator().manual_seed(1)))
    turned = table @ (turn @ torch.diag(torch.tensor([-1.0] + [1.0] * (width - 1))))
    saved["model"]["tok_emb.weight"] = saved["model"]["head.weight"] = turned
    torch.save(saved, path)

    found = ok(vocab_map(trained_lab, run_id))
    assert found["reference_step"] == 2
    assert found["fit"][0] == pytest.approx(0, abs=1e-3) and found["fit"][1] == 0
    for point, reference in zip(found["frames"][0], found["frames"][1], strict=True):
        assert (point["x"], point["y"]) == pytest.approx((reference["x"], reference["y"]), abs=1e-3)


def test_a_substituted_snapshot_loses_only_its_frame(trained_lab, run):
    from modellab.kinds.gpt_kind import load_verified_gpt

    store = RunStore(trained_lab.data_dir)
    rid = copied_run(trained_lab, run, [1, 2])
    shutil.copyfile(store.snapshot_path(run["id"], 5), store.snapshot_path(rid, 2))
    body = ok(attention(trained_lab, rid, ids=[1], steps=[1, 2]))
    assert body["steps"] == [1] and body["missing"] == body["unreadable"] == [2]
    info = store.get(rid)
    with pytest.raises(LabError) as exc:
        load_verified_gpt(store, info, 2, expected_evidence=info.config["input_evidence"], max_checkpoint_bytes=10_000_000)
    assert exc.value.code == "input_evidence_mismatch"


# A page that stops waiting stops the sweep


@pytest.mark.parametrize("view", ["attention", "vocab-map", "surprise", "chances"])
def test_a_request_the_page_stops_waiting_for_opens_no_further_step(trained_lab, run, monkeypatch, view):
    """Each route opens up to a dozen saved models. Once the page has gone (the person
    cancelled, or left), the sweep opens no further step, as Explore's prompt and the
    native fine-tuning preparation stop when their request goes."""
    opened, release = threading.Event(), threading.Event()
    loads = []
    real = GPTKind.load

    def load(self, info, checkpoint, data_dir, device):
        loads.append(checkpoint.name)
        if len(loads) == 1:
            opened.set()
            assert release.wait(10)
        return real(self, info, checkpoint, data_dir, device)

    monkeypatch.setattr(GPTKind, "load", load)
    steps = [5, 10, 15, 20, 25, 30]
    body = {"text": PASSAGE if view == "surprise" else PROMPT, "steps": steps}
    if view == "attention":
        body |= {"layer": 0, "head": 0}
    payload = b"" if view == "vocab-map" else json.dumps(body).encode()
    query = "&".join(f"steps={step}" for step in steps).encode() if view == "vocab-map" else b""

    async def exercise():
        sent, received = [], False

        async def receive():
            nonlocal received
            if not received:
                received = True
                return {"type": "http.request", "body": payload}
            assert await asyncio.to_thread(opened.wait, 10)
            # The watcher sees the disconnect before the held step is let go.
            asyncio.get_running_loop().call_soon(release.set)
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": "GET" if view == "vocab-map" else "POST",
                 "path": f"/api/runs/{run['id']}/timeline/{view}", "root_path": "", "scheme": "http",
                 "http_version": "1.1", "query_string": query,
                 "headers": [(b"host", b"testserver"), (b"content-type", b"application/json")],
                 "client": ("127.0.0.1", 1234), "server": ("testserver", 80)}
        await asyncio.wait_for(trained_lab.app(scope, receive, send), timeout=15)
        return sent

    sent = asyncio.run(exercise())
    assert sent[0]["status"] == 409
    assert json.loads(sent[1]["body"])["error"]["code"] == "timeline_stopped"
    assert len(loads) == 1  # the step being opened when the page went, and no other


def test_a_cancelled_timeline_request_stops_its_sweep_even_while_the_page_waits(monkeypatch):
    """A managed lab's worker outlives a cancelled request (`catalogue.owner` shields it),
    so the route tells the sweep to stop when it ends for any reason, as the native
    fine-tuning routes do; otherwise it would open every remaining step for nobody."""
    from modellab.inspect import routes

    async def shielded(function, *args, **kwargs):
        return await asyncio.shield(asyncio.to_thread(function, *args, **kwargs))

    monkeypatch.setattr(routes, "run_in_threadpool", shielded)
    started, saw_stop = threading.Event(), threading.Event()

    def read(*, stopped):
        started.set()
        for _ in range(500):
            if stopped():
                saw_stop.set()
                return
            threading.Event().wait(0.01)

    class Waiting:
        async def receive(self):
            await asyncio.Event().wait()  # the page is still connected

    async def exercise():
        task = asyncio.create_task(routes._until_gone(Waiting(), read))
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(exercise())
    assert saw_stop.wait(2)
