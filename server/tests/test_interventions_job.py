"""The lesson's calculation through the exact saved-state reader, on a real saved run."""

import json
from shutil import copytree

import pytest
import torch

from conftest import INTERVENTION_UPDATES
from modellab.errors import LabError
from modellab.inspect import checkpoint, model_prompt_forward
from modellab.interventions import job
from modellab.interventions.job import (
    MAX_ARCHIVE_BYTES, InterventionCalculation, InterventionRequest, outlined_cells, patched_run_count,
)
from modellab.interventions.metric import restored_share
from modellab.interventions.pairs import TOLD_APART
from modellab.model.edits import Edits
from modellab.training.runs import RunStore
from test_model_prompt_forward import native_file, pin

CLEAN, CORRUPTED = "ab cab a", "ab cab c"  # after "a" comes "b"; after "c", "a"
FINAL = INTERVENTION_UPDATES


@pytest.fixture(scope="module")
def saved(intervention_files, tmp_path_factory):
    """This module's own copy of the session's trained run (`conftest.intervention_files`)."""
    folder = tmp_path_factory.mktemp("interventions") / "data"
    copytree(intervention_files[0], folder)
    return folder, intervention_files[1]


def request(folder, run, step=FINAL, **fields):
    exact = pin(folder, run, step)
    return InterventionRequest(run_id=run, step=step, expected_revision=exact["expected_revision"],
                               clean=CLEAN, corrupted=CORRUPTED, confirm_private=True, **fields)


def no_hooks(model) -> bool:
    return all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules())


@pytest.fixture
def models(monkeypatch):
    """Every model the reader builds for a calculation, to check none keeps a hook."""
    built = []

    def keep(schema, weights):
        model = model_prompt_forward.materialise_eval(schema, weights)
        built.append(model)
        return model

    monkeypatch.setattr(job, "materialise_eval", keep)
    return built


def slot_free() -> bool:
    if not checkpoint._slot.acquire(blocking=False):
        return False
    checkpoint._slot.release()
    return True


def calculate(folder, calculation, check_stop=lambda: None) -> dict:
    return json.loads(job.run(folder, calculation, check_stop))


def test_the_untrained_step_is_refused_not_mapped(saved, models):
    # Probe 1: an untrained model drew "0.888 restored" from margins 0.002 apart. The
    # same pair on this run's step 0 (its starting weights) must get a refusal, no map.
    folder, run = saved
    result = calculate(folder, InterventionCalculation(request(folder, run, step=0)))
    assert result["usable"] is False and "maps" not in result
    told = next(check for check in result["checks"] if check["name"] == "told_apart")
    assert told["outcome"] == "failed" and told["numbers"]["gap"] < TOLD_APART
    assert told["message"].endswith("Every share on the map would be a ratio of two tiny numbers.")
    assert models and all(no_hooks(model) for model in models) and slot_free()


def test_a_refused_pair_cannot_reach_the_maps(saved):
    from modellab.interventions.pairs import JudgedPair

    weak = JudgedPair((), (1, 2), (True, True), (0.026, 0.024))
    with pytest.raises(ValueError, match="does not tell apart"):
        job.require_told_apart(weak)
    with pytest.raises(ValueError):
        job.reverse_patch(None, [1, 2], None, [(0, 0)], weak, lambda: None)


def test_the_trained_step_draws_every_map_and_each_share_comes_from_its_raw_margins(saved, models):
    folder, run = saved
    progress = []
    result = calculate(folder, InterventionCalculation(request(folder, run),
                                                       progress=lambda *item: progress.append(item)))
    assert result["usable"] is True, result["checks"]
    T, layers, heads = len(CLEAN), 2, 2
    margins = result["margins"]
    assert margins["gap"] >= TOLD_APART
    good, bad = margins["clean"], margins["corrupted"]
    maps = result["maps"]
    assert len(maps["resid"]["restored"]) == layers + 1 and all(len(row) == T for row in maps["resid"]["restored"])
    assert len(maps["outputs"]["rows"]) == 2 * layers
    assert [len(row) for row in maps["heads"]["restored"]] == [heads] * layers
    assert len(maps["head_by_position"]) == layers * heads
    for name in ("resid", "outputs", "heads"):
        for raw, shares in zip(maps[name]["margins"], maps[name]["restored"]):
            assert shares == [restored_share(m, clean=good, corrupted=bad) for m in raw]
    # Exactness on the real save: before the change nothing is restored; the embeddings
    # at the changed position, and the last block at the last position, restore 1.
    changed, = result["prompts"]["changed"]
    assert changed == T - 1
    assert maps["resid"]["restored"][0][changed] == pytest.approx(1.0, abs=1e-6)
    assert maps["resid"]["restored"][layers][T - 1] == pytest.approx(1.0, abs=1e-6)
    assert all(abs(share) <= 1e-6 for row in maps["resid"]["restored"] for share in row[:changed])

    # Progress counts every patched run of the maps, in order.
    total = patched_run_count(layers, heads, T)
    assert progress[-1][:2] == (total, total)
    assert [stage for *_, stage in progress][0] == "residual stream"

    # The ablations are the lab's own Edits on the clean prompt.
    saved_model = torch.load(native_file(folder, run, FINAL), map_location="cpu", weights_only=True)
    model = models[-1]
    a, b = result["answers"]["ids"]
    for entry in result["ablations"]:
        edits = Edits({"components": [{"kind": "head", "layer": entry["layer"], "head": entry["head"]}],
                       "mode": "mean"}, model.config)
        with torch.inference_mode():
            logits, _ = model(torch.tensor([result["prompts"]["clean"]["ids"]]), edits=edits)
        assert entry["mean"] == float(logits[0, -1, a] - logits[0, -1, b])
    assert saved_model["model"].keys()
    assert result["conditions"]["threads"] >= 1
    assert all(no_hooks(model) for model in models) and slot_free()


def test_the_reverse_patch_on_chosen_cells(saved):
    folder, run = saved
    T = len(CLEAN)
    cells = ((1, 0), (0, T - 1))
    result = calculate(folder, InterventionCalculation(request(folder, run, reverse_cells=cells)))
    first, second = result["reverse"]
    # Before the change the two runs are the same, so the corrupted vector moves nothing.
    # Both cells run in one batch of two rows, and a batched product can differ from the
    # one-row clean run in the last bits (the design's "Batching and exactness"; exactly 0
    # is asserted on one-row runs in test_interventions_hooks.py): 1.0e-7 of the gap on the
    # 40-update fixture, so the bound is the design's 1e-5.
    assert (first["layer"], first["position"]) == (1, 0)
    assert first["moved"] == pytest.approx(0.0, abs=1e-5)
    assert first["both_under"] is True
    # The embeddings at the changed position make the clean run the corrupted run.
    gap = result["margins"]["gap"]
    assert second["moved"] == pytest.approx(-1.0, abs=1e-6)
    assert second["margin"] == pytest.approx(result["margins"]["corrupted"], abs=1e-5 * gap)
    assert second["both_under"] is False


def test_outlined_cells_prefer_other_positions_and_ignore_cells_that_matter():
    differences = [[0.0, 0.0, 0.3], [0.2, 0.06, 0.4], [None, 0.9, 0.9]]
    shares = [[0.0, 0.0, 1.0], [0.01, -0.02, 0.0], [0.0, 0.7, 0.04]]
    assert outlined_cells(differences, shares, changed=(2,)) == [(1, 0), (1, 1)]
    assert outlined_cells(differences, shares, changed=(0, 1)) == [(2, 2), (1, 2)]
    assert outlined_cells([[0.01]], [[0.0]], changed=()) == []


def test_check_mode_runs_the_two_prompts_only(saved, models):
    folder, run = saved
    result = calculate(folder, InterventionCalculation(request(folder, run, mode="check")))
    assert result["usable"] is True and "maps" not in result
    assert set(result["margins"]) == {"clean", "corrupted", "gap"}


class Stop(Exception):
    pass


def test_a_stop_or_a_failure_inside_the_maps_leaves_no_hook_and_frees_the_slot(saved, models, monkeypatch):
    folder, run = saved
    calls = []

    def stop_late():
        calls.append(1)
        if len(calls) == 40:  # well inside the maps, inside a forward pass
            raise Stop

    with pytest.raises(Stop):
        job.run(folder, InterventionCalculation(request(folder, run)), stop_late)
    assert models and all(no_hooks(model) for model in models) and slot_free()

    def broken(*args, **kwargs):
        raise RuntimeError("a reading failed")

    monkeypatch.setattr(job, "relative_difference", broken)
    with pytest.raises(RuntimeError):
        job.run(folder, InterventionCalculation(request(folder, run)), lambda: None)
    assert all(no_hooks(model) for model in models) and slot_free()


def test_the_map_size_matches_the_designs_count_for_medium():
    assert patched_run_count(6, 6, 32) == 224 + 384 + 36 + 1_152 == 1_796


def test_the_lesson_reads_files_up_to_96_mib_and_the_refusal_names_the_limit(saved, tmp_path):
    root, run = saved
    folder = tmp_path / "large"
    copytree(root, folder)
    calculation = InterventionCalculation(request(folder, run))
    path = native_file(folder, run, FINAL)
    size = path.stat().st_size
    assert MAX_ARCHIVE_BYTES == 96 * 1024**2
    with path.open("r+b") as out:
        out.truncate(33 * 1024**2)  # over the microscope's 32 MiB, under the lesson's 96
    with pytest.raises(LabError) as passed:
        job.run(folder, calculation, lambda: None)
    assert passed.value.code != "checkpoint_revision_unavailable"  # read, then found changed

    with path.open("r+b") as out:
        out.truncate(1024**2 + 1)
    with checkpoint.evaluation_admission() as observe, pytest.raises(LabError) as refused:
        observe(folder, calculation.sources, max_archive_bytes=1024**2, prepare=calculation.prepare,
                materialise=model_prompt_forward.materialise_eval, evaluate=calculation.evaluate,
                finish=calculation.finish, check_stop=lambda: None)
    assert refused.value.code == "checkpoint_revision_unavailable"
    # The limit is the caller's (the microscope's prompt view passes 32 MiB, this lesson
    # 96 MiB), so the words name the file's size and the limit, not a "prompt limit".
    assert refused.value.message == ("A selected saved file is 1,048,577 bytes; this reading takes files of at "
                                     "most 1 MiB (1,048,576 bytes).")
    assert (refused.value.file_bytes, refused.value.limit_bytes) == (1024**2 + 1, 1024**2)
    assert size < 1024**2
    assert RunStore(folder).root.exists()


def test_bad_reverse_cells_and_a_bad_mode_are_lab_errors_with_plain_messages(saved):
    folder, run = saved
    T = len(CLEAN)
    with pytest.raises(LabError) as outside:
        job.run(folder, InterventionCalculation(request(folder, run, reverse_cells=((3, 0),))), lambda: None)
    assert (outside.value.code, outside.value.status) == ("intervention_bad_cell", 422)
    assert outside.value.message == (
        "The reverse-patch cell at layer 3, position 0 is not on this map: its layers run from 0 (after the "
        f"embeddings) to 2 and its positions from 0 to {T - 1}.")
    with pytest.raises(LabError) as late:
        job.run(folder, InterventionCalculation(request(folder, run, reverse_cells=((0, T),))), lambda: None)
    assert late.value.code == "intervention_bad_cell" and f"position {T} is not" in late.value.message
    with pytest.raises(LabError) as many:
        InterventionCalculation(request(folder, run, reverse_cells=((0, 0), (0, 1), (0, 2))))
    assert many.value.message == "At most 2 cells take the reverse patch; this request names 3."
    with pytest.raises(LabError) as mode:
        InterventionCalculation(request(folder, run, mode="draw"))
    assert mode.value.code == "intervention_bad_request" and mode.value.status == 422
    assert slot_free()


def test_the_reply_names_the_architecture_and_the_tokeniser(saved):
    folder, run = saved
    result = calculate(folder, InterventionCalculation(request(folder, run, mode="check")))
    assert result["architecture"]["n_layer"] == 2 and result["architecture"]["n_embd"] == 32
    assert result["tokeniser"]["type"] == "char" and len(result["tokeniser"]["sha256"]) == 64


def test_suggest_mode_searches_the_clean_prompt_through_the_reader(saved, models):
    folder, run = saved
    result = calculate(folder, InterventionCalculation(request(folder, run, mode="suggest")))
    found = result["suggestion"]
    assert found["candidates"] == 20 and found["threshold"] == TOLD_APART
    assert 0 < found["tried"] <= (len(CLEAN) - 1) * 20
    assert "maps" not in result and "corrupted" not in result["prompts"]
    if found["best"] is not None:
        assert found["best"]["gap"] >= TOLD_APART and len(found["best"]["ids"]) == len(CLEAN)
    assert all(no_hooks(model) for model in models) and slot_free()


def medium(vocab: int, tied: bool = True):
    from modellab.model.gpt import PRESETS, GPTConfig
    return GPTConfig(vocab_size=vocab, tie_weights=tied, **PRESETS["medium"])


def test_medium_with_a_large_vocabulary_is_refused_with_what_would_fit():
    # Worked out from the shape and the reader's 32 MiB of weights: 8,055 tied or 4,027
    # untied vocabulary entries fit (the phase 1 review's figures).
    assert job.too_large_for_weights(medium(8_055)) is None
    assert job.too_large_for_weights(medium(4_027, tied=False)) is None
    refused = job.too_large_for_weights(medium(8_192))
    assert (refused.code, refused.status) == ("intervention_model_too_large", 413)
    assert refused.message == (
        "This model has 8,428,032 weights, 32.2 MiB as 32-bit numbers. The lab's saved-model reader takes at most "
        "32 MiB of weights, so no step of this run can be read here. With 6 layers 288 wide with tied embeddings, "
        "a vocabulary of up to 8,055 tokens fits; this one has 8,192.")
    assert "up to 4,027 tokens fits; this one has 4,096." in job.too_large_for_weights(medium(4_096, False)).message


def test_a_full_checkpoint_over_96_mib_is_explained_with_the_measured_sizes():
    # Measured 28 December 2026: a Medium full checkpoint with a tied vocabulary of 8,000
    # (a whole-word tokeniser) was 100,684,381 bytes, over 96 MiB, though its weights
    # (31.94 MiB) fit the reader.
    refused = job.too_large_for_archive(medium(8_000), 100_684_381)
    assert (refused.code, refused.status) == ("intervention_file_too_large", 413)
    assert refused.message == (
        "This saved step's file is 96.02 MiB; this lesson reads files of at most 96 MiB. A full checkpoint holds "
        "the optimiser's two running averages of every weight beside the weights, so it is about three times "
        "their size. This model's weights are 31.9 MiB; with 6 layers 288 wide with tied embeddings, a full "
        "checkpoint fits with a vocabulary of about 7,993 tokens or fewer (this one has 8,000).")
    assert refused.hint.startswith("Choose a snapshot step of this run if it has one")
    assert job.too_large_for_archive(None, 100_684_381).message.endswith("about three times their size.")
