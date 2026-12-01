"""Check the scratch objective, immutable training selection and real next update."""

import hashlib
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from modellab.embeddings.authored import authored_bundle
from modellab.embeddings.corpus import attach, settings_from
from modellab.errors import LabError


def test_all_positives_participate_and_excluded_cells_have_zero_gradient():
    from modellab.training.embedding import contrastive_loss

    cosine = torch.tensor([[0.0, 0.5, -0.5, 10_000.0], [0.0, 1.0, -0.5, 0.5]], requires_grad=True)
    allowed = torch.tensor([[True, True, True, False], [True, False, True, True]])
    positive = torch.tensor([[True, True, False, False], [False, False, False, True]])
    result = contrastive_loss(cosine, positive, allowed, temperature=0.5)
    numerator = 1 + math.e
    denominator = numerator + math.exp(-1)
    second_denominator = 1 + math.exp(-1) + math.e
    assert result.allowed_logsumexp.tolist() == pytest.approx([math.log(denominator), math.log(second_denominator)])
    assert result.positive_logsumexp.tolist() == pytest.approx([math.log(numerator), 1])
    assert result.probabilities[0].tolist() == pytest.approx([1 / denominator, math.e / denominator, math.exp(-1) / denominator, 0])
    assert result.positive_mass.tolist() == pytest.approx([numerator / denominator, math.e / second_denominator])
    assert result.mean.item() == pytest.approx((math.log(denominator / numerator) + math.log(second_denominator) - 1) / 2)
    result.mean.backward()
    gradient = [
        [1 / denominator - 1 / numerator, math.e / denominator - math.e / numerator, math.exp(-1) / denominator, 0],
        [1 / second_denominator, 0, math.exp(-1) / second_denominator, math.e / second_denominator - 1],
    ]
    torch.testing.assert_close(cosine.grad, torch.tensor(gradient), atol=1e-7, rtol=0)


@pytest.mark.parametrize("positive,allowed", [
    ([[False, False]], [[True, True]]),
    ([[True, False]], [[True, False]]),
    ([[True, False]], [[False, True]]),
])
def test_invalid_contrastive_rows_are_refused_before_softmax(positive, allowed):
    from modellab.training.embedding import contrastive_loss

    with pytest.raises(LabError):
        contrastive_loss(torch.zeros((1, 2)), torch.tensor(positive), torch.tensor(allowed), temperature=0.2)


def test_sharing_objective_preserves_scratch_errors_and_keeps_excluded_gradient_zero():
    from modellab.training.embedding import ContrastiveLoss, contrastive_loss
    from modellab.training.embedding_math import (
        InvalidContrastiveBatch, NonfiniteContrastiveScores, masked_contrastive_loss,
    )

    cosine = torch.tensor([[0.0, 0.5, -0.5, 100.0], [0.0, 1.0, -0.5, 0.5]], requires_grad=True)
    positive = torch.tensor([[True, True, False, False], [False, False, False, True]])
    allowed = torch.tensor([[True, True, True, False], [True, False, True, True]])
    shared = masked_contrastive_loss(cosine, positive, allowed, temperature=0.5)
    scratch = contrastive_loss(cosine, positive, allowed, temperature=0.5)
    assert type(shared) is type(scratch) is ContrastiveLoss
    assert all(torch.equal(getattr(shared, field), value) for field, value in vars(scratch).items())
    assert shared.positive_mass[0].item() == pytest.approx((1 + math.e) / (1 + math.e + math.exp(-1)))
    shared.mean.backward()
    assert cosine.grad[0, 3].item() == cosine.grad[1, 1].item() == 0.0
    assert cosine.grad[0, :2].lt(0).all()

    with pytest.raises(InvalidContrastiveBatch):
        masked_contrastive_loss(cosine, positive, positive, temperature=0.5)
    with pytest.raises(LabError) as bad_batch:
        contrastive_loss(cosine, positive, positive, temperature=0.5)
    assert (bad_batch.value.code, bad_batch.value.message, bad_batch.value.status) == (
        "invalid_embedding_batch", "Every score row needs a known positive and a reviewed negative.", 400,
    )

    bad_scores = cosine.detach().clone()
    bad_scores[0, 3] = torch.inf
    with pytest.raises(NonfiniteContrastiveScores):
        masked_contrastive_loss(bad_scores, positive, allowed, temperature=0.5)
    with pytest.raises(LabError) as bad_values:
        contrastive_loss(bad_scores, positive, allowed, temperature=0.5)
    assert (bad_values.value.code, bad_values.value.message, bad_values.value.status) == (
        "embedding_unreadable", "The training score matrix contains non-finite values.", 409,
    )

    with pytest.raises(LabError) as bad_temperature:
        contrastive_loss(cosine, positive, allowed, temperature=True)
    assert (bad_temperature.value.code, bad_temperature.value.message) == (
        "invalid_embedding_config", "Temperature must be between 0.05 and 1.",
    )


def test_real_bundles_fit_only_train_text_and_keep_per_query_grade_masks():
    from modellab.training.embedding import build_training_batch, prepare_embedding_data

    base = authored_bundle()
    prime = "prime-brine-pump"
    replay = "replay-observations"
    sources = {s.id: s.path.rsplit("/", 1)[1] for s in base.sources}
    by_name = {sources[p.source_id]: p.id for p in base.passages}
    queries = [
        q.model_copy(update={"coverage": "partial", "text": q.text + ("a" * 64) + "§"})
        if q.id == prime else q.model_copy(update={"text": q.text + "🛸"})
        if q.split != "train" else q for q in base.queries
    ]
    judgements = [
        j.model_copy(update={"grade": 0}) if j.query_id == prime and j.passage_id == by_name["rinse.md"] else j
        for j in base.judgements if (j.query_id, j.passage_id) != (prime, by_name["frost.md"])
    ]
    bundle = attach(settings_from(base.header), base.header.label, False, base.corpus_id,
                    base.families, base.sources, base.passages, base.near_matches, queries, judgements)
    data = prepare_embedding_data(bundle)
    assert [row.id for row in data.queries] == ["latch-roof-vent", prime, replay]
    assert data.tokeniser.encode("🛸").ids == (0,)
    assert data.tokeniser.encode("§").ids != (0,)
    assert data.queries[1].encoding.omitted_count > 0
    manifest = data.train_manifest()
    assert set(manifest["fit"]["passage_ids"]) == {p.id for p in bundle.passages if p.split == "train"}
    assert manifest["fit"]["query_ids"] == [[x, 1] for x in ["latch-roof-vent", prime, replay]]
    assert manifest["fit"]["sha256"] != prepare_embedding_data(base).train_manifest()["fit"]["sha256"]
    batch = build_training_batch(data, (1, 2))
    columns = {p: i for i, p in enumerate(batch.passage_ids)}
    assert batch.passage_ids == tuple(sorted(set(batch.passage_ids)))
    assert len(batch.passage_ids) == 7
    assert set(batch.passage_ids).isdisjoint(p.id for p in bundle.passages if p.split != "train")
    assert batch.positive_mask.sum(dim=1).tolist() == [2, 1]
    assert not batch.allowed_mask[0, columns[by_name["rinse.md"]]]  # same family, even with grade zero
    assert not batch.allowed_mask[0, columns[by_name["frost.md"]]]  # missing grade
    assert batch.allowed_mask[1, columns[by_name["frost.md"]]]
    assert batch.allowed_mask[0, columns[by_name["queue.md"]]]
    assert not batch.allowed_mask[1, columns[by_name["queue.md"]]]  # grade 1
    assert batch.allowed_mask[0, columns[by_name["reset.md"]]]
    assert batch.positive_mask[1, columns[by_name["reset.md"]]]


def test_checkpoint_copy_and_alternate_temperature_replay_same_real_next_update(tmp_path):
    from modellab.training.embedding import (
        EmbeddingUpdateConfig, create_embedding_state, prepare_embedding_data, replay_embedding_update,
        restore_embedding_state, run_embedding_update,
    )

    data = prepare_embedding_data(authored_bundle())
    rng_before = torch.get_rng_state()
    config = EmbeddingUpdateConfig(dropout=0.15, temperature=0.05)
    control = create_embedding_state(data, config)
    first = run_embedding_update(control, data, trace=True)
    assert first.grad_norm > 1 and first.input_tokens > 0
    assert first.trace.coordinate.change != 0.0
    assert first.trace.coordinate.gradient_after_clip == pytest.approx(
        first.trace.coordinate.gradient / (first.grad_norm + 1e-6), abs=1e-9,
    )
    checkpoint = tmp_path / "arithmetic.pt"
    torch.save(control.snapshot(), checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    resumed = restore_embedding_state(data, config, saved)
    standard, alternative = replay_embedding_update(resumed, data, alternate_temperature=0.7)
    replay_embedding_update(resumed, data)
    assert resumed.completed == control.completed == 1
    live = run_embedding_update(control, data, trace=True)
    restarted = run_embedding_update(resumed, data, trace=True)
    assert live.trace.batch.query_ids == restarted.trace.batch.query_ids == standard.trace.batch.query_ids
    assert len(live.trace.batch.query_ids) == 1  # leave the short tail of epoch 0 short
    assert standard.loss == live.loss == restarted.loss
    assert standard.grad_norm == live.grad_norm == restarted.grad_norm
    assert standard.trace.coordinate == live.trace.coordinate == restarted.trace.coordinate
    torch.testing.assert_close(standard.trace.cosine, restarted.trace.cosine, rtol=0, atol=0)
    assert alternative.trace.batch.query_ids == standard.trace.batch.query_ids
    assert alternative.trace.coordinate.before == standard.trace.coordinate.before
    torch.testing.assert_close(alternative.trace.cosine, standard.trace.cosine, rtol=0, atol=0)
    assert alternative.loss != standard.loss
    for name, weight in control.model.state_dict().items():
        assert torch.equal(weight, resumed.model.state_dict()[name]), name
    assert torch.equal(control.dropout_rng, resumed.dropout_rng)
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    assert torch.equal(torch.get_rng_state(), rng_before)


def test_invalid_vector_refuses_update_without_consuming_sampler_or_dropout():
    from modellab.training.embedding import (
        EmbeddingUpdateConfig, create_embedding_state, prepare_embedding_data, run_embedding_update,
    )

    data = prepare_embedding_data(authored_bundle())
    state = create_embedding_state(data, EmbeddingUpdateConfig(dropout=0.2))
    with torch.no_grad():
        state.model.final_norm.weight.zero_()
        state.model.final_norm.bias.zero_()
    before = state.snapshot()
    with pytest.raises(LabError) as error:
        run_embedding_update(state, data)
    assert error.value.code == "embedding_invalid_vector"
    after = state.snapshot()
    assert after["completed"] == 0
    assert after["sampler"]["cursor"] == before["sampler"]["cursor"]
    assert torch.equal(after["sampler"]["rng"], before["sampler"]["rng"])
    assert torch.equal(after["dropout_rng"], before["dropout_rng"])
    assert not after["optimiser"]["state"]
    assert all(torch.equal(value, after["model"][key]) for key, value in before["model"].items())


def test_numpy_cli_repeats_real_pooling_and_contrastive_terms(tmp_path):
    from modellab.model.encoder import encode_rows
    from modellab.training.embedding import (
        EmbeddingUpdateConfig, create_embedding_state, prepare_embedding_data, replay_embedding_update,
    )

    data = prepare_embedding_data(authored_bundle())
    state = create_embedding_state(data, EmbeddingUpdateConfig(dropout=0.15))
    state.model.eval()
    with torch.no_grad():
        rows = [data.queries[0].encoding, data.tokeniser.encode("B" * 64), data.tokeniser.encode("")]
        pooling = encode_rows(state.model, rows, pad_to=64, trace=True).trace
    update, _ = replay_embedding_update(state, data)
    trace_file = tmp_path / "trace.json"
    values = {"version": 1, "pooling": pooling.to_json(), "update": update.trace.to_json()}
    trace_file.write_text(json.dumps(values), encoding="utf-8")
    script = Path(__file__).resolve().parents[2] / "examples" / "embeddings" / "embedding_numpy.py"
    args = [sys.executable, str(script), "--trace", str(trace_file), "--coordinate", "31"]
    result = subprocess.run(args, check=True, capture_output=True, text=True)
    evidence = json.loads(result.stdout)
    assert evidence["source"] == "measured_trace"
    assert evidence["pooling"]["counts"] == [55, 64, 0]
    assert evidence["pooling"]["sum_tolerances"][1] == 64 * evidence["tolerance"]
    assert evidence["max_abs_difference"]["pooling"] <= evidence["tolerance"]
    assert evidence["objective"]["mean_loss"] == pytest.approx(update.loss, abs=evidence["tolerance"])
    assert len(evidence["objective"]["allowed_logsumexp"]) == 2

    values["update"]["objective"]["positive_logsumexp"][0] += 0.5
    trace_file.write_text(json.dumps(values), encoding="utf-8")
    corrupt = subprocess.run(args, capture_output=True, text=True)
    assert corrupt.returncode != 0
    assert "positive logsumexp" in corrupt.stderr


def test_restore_refuses_modified_inputs_sampler_rng_and_adamw_evidence():
    from modellab.training.embedding import (
        EmbeddingUpdateConfig, create_embedding_state, prepare_embedding_data, restore_embedding_state,
        run_embedding_update,
    )

    data = prepare_embedding_data(authored_bundle())
    config = EmbeddingUpdateConfig(dropout=0.1)
    state = create_embedding_state(data, config)
    run_embedding_update(state, data)

    def change_id(snapshot):
        snapshot["train_manifest"]["queries"][0]["encoding"]["ids"][0] = data.tokeniser.pad_id

    def change_candidate(snapshot):
        snapshot["train_manifest"]["queries"][0]["negative_ids"].pop()

    def change_tokeniser(snapshot):
        snapshot["tokeniser"]["unknown_id"] = False

    def change_cursor(snapshot):
        snapshot["sampler"]["cursor"] = 200

    def change_dropout(snapshot):
        snapshot["dropout_rng"] = torch.zeros(2, dtype=torch.uint8)

    def change_adamw(snapshot):
        snapshot["optimiser"]["state"][0]["step"].add_(1)

    for damage in (change_id, change_candidate, change_tokeniser, change_cursor, change_dropout, change_adamw):
        saved = state.snapshot()
        damage(saved)
        with pytest.raises(LabError) as error:
            restore_embedding_state(data, config, saved)
        assert error.value.code == "checkpoint_unreadable", damage.__name__


def test_saved_encoder_rebuild_uses_weights_without_needing_corpus():
    from modellab.model.encoder import encode_rows
    from modellab.training.embedding import (
        EmbeddingUpdateConfig, create_embedding_state, load_embedding_encoder, prepare_embedding_data,
        run_embedding_update,
    )

    data = prepare_embedding_data(authored_bundle())
    state = create_embedding_state(data, EmbeddingUpdateConfig(dropout=0.1))
    run_embedding_update(state, data)
    saved = state.snapshot()
    model, tokeniser = load_embedding_encoder(saved["architecture"], saved["tokeniser"], saved["model"])
    assert not model.training
    input_text = "Evidence we can replay 🧪."
    with torch.no_grad():
        expected = encode_rows(state.model.eval(), [data.tokeniser.encode(input_text)]).vectors
        rebuilt = encode_rows(model, [tokeniser.encode(input_text)]).vectors
    torch.testing.assert_close(rebuilt, expected, atol=0, rtol=0)
    for malformed in ({"width": 64}, {"pad_id": 0}, {"version": False}):
        with pytest.raises(LabError) as error:
            load_embedding_encoder({**saved["architecture"], **malformed}, saved["tokeniser"], saved["model"])
        assert error.value.code == "checkpoint_unreadable"


def test_passage_chunks_keep_the_full_denominator_and_stable_column_order():
    from modellab.model.encoder import encode_rows
    from modellab.training.embedding import (
        EmbeddingUpdateConfig, TrainingPassage, create_embedding_state, prepare_embedding_data, run_embedding_update,
    )

    # An arithmetic fixture crosses the 32-row forward limit with individually
    # distinguishable inputs so a dropped or reordered column changes its score.
    base = prepare_embedding_data(authored_bundle())
    passages = tuple(TrainingPassage(f"p-{i:02}", base.tokeniser.encode(f"passage text {i:02}/river"))
                     for i in range(40))
    query = replace(base.queries[0], positive_ids=("p-00", "p-37"),
                    negative_ids=tuple(p.id for p in passages if p.id not in {"p-00", "p-37"}))
    data = replace(base, queries=(query,), passages=passages)
    state = create_embedding_state(data, EmbeddingUpdateConfig())
    with torch.no_grad():
        vectors = [encode_rows(state.model.eval(), [p.encoding], pad_to=64).vectors[0] for p in passages]
        question = encode_rows(state.model, [query.encoding], pad_to=64).vectors[0]
    trace = run_embedding_update(state, data, trace=True).trace
    assert trace.batch.passage_ids == tuple(p.id for p in passages)
    assert trace.batch.allowed_mask.sum() == 40
    scores = torch.tensor([float(torch.dot(v, question)) for v in vectors])
    torch.testing.assert_close(trace.cosine[0], scores, rtol=0, atol=5e-7)
    mass = sum(math.exp(float(scores[i]) / trace.temperature) for i in (0, 37))
    total = sum(math.exp(float(score) / trace.temperature) for score in scores)
    assert trace.objective.mean.item() == pytest.approx(math.log(total / mass), abs=2e-6)


def test_nonfinite_adamw_result_preserves_every_completed_update_boundary():
    from modellab.training.embedding import (
        EmbeddingUpdateConfig, create_embedding_state, prepare_embedding_data, restore_embedding_state,
        run_embedding_update,
    )

    data = prepare_embedding_data(authored_bundle())
    config = EmbeddingUpdateConfig(batch_queries=1, dropout=0.15)
    state = create_embedding_state(data, config)
    run_embedding_update(state, data)
    saved = state.snapshot()
    # These finite moments have the right shape but can overflow an AdamW
    # update when a huge first moment is divided by its tiny denominator.
    moments = saved["optimiser"]["state"][0]
    moments["exp_avg"][1, 0] = torch.finfo(torch.float32).max
    moments["exp_avg_sq"][1, 0] = 0
    resumed = restore_embedding_state(data, config, saved)
    resumed.model.eval()
    with pytest.raises(LabError, match="non-finite") as error:
        run_embedding_update(resumed, data, trace=True)
    assert error.value.code == "embedding_unreadable"

    assert not resumed.model.training
    assert all(weight.grad is None for weight in resumed.model.parameters())
    recovered = resumed.snapshot()
    assert recovered["completed"] == 1
    assert recovered["last_metrics"] == saved["last_metrics"]
    assert recovered["seen_passage_ids"] == saved["seen_passage_ids"]
    assert recovered["optimiser"]["param_groups"] == saved["optimiser"]["param_groups"]
    for key in ("cursor", "epoch", "permutation"):
        assert recovered["sampler"][key] == saved["sampler"][key]
    assert torch.equal(recovered["sampler"]["rng"], saved["sampler"]["rng"])
    assert torch.equal(recovered["dropout_rng"], saved["dropout_rng"])
    torch.testing.assert_close(recovered["model"], saved["model"], rtol=0, atol=0)
    torch.testing.assert_close(recovered["optimiser"]["state"], saved["optimiser"]["state"], rtol=0, atol=0)
    assert restore_embedding_state(data, config, recovered).completed == 1


def test_float64_default_can_restore_and_replay_its_own_fp32_checkpoint(tmp_path):
    from modellab.model.encoder import measure_padding
    from modellab.training.embedding import (
        EmbeddingUpdateConfig, create_embedding_state, prepare_embedding_data, replay_embedding_update,
        restore_embedding_state, run_embedding_update,
    )

    data = prepare_embedding_data(authored_bundle())
    config = EmbeddingUpdateConfig(dropout=0.15)
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        control = create_embedding_state(data, config)
        run_embedding_update(control, data)
        checkpoint = tmp_path / "float64-default.pt"
        torch.save(control.snapshot(), checkpoint)
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        resumed = restore_embedding_state(data, config, saved)
        assert all(row["step"].dtype == torch.float32 for row in saved["optimiser"]["state"].values())
        assert measure_padding(resumed.model, data.tokeniser, "BRINE-410", pad_to=16).within_tolerance
        replay, _ = replay_embedding_update(resumed, data)
        live = run_embedding_update(control, data, trace=True)
        restarted = run_embedding_update(resumed, data, trace=True)
        assert replay.loss == live.loss == restarted.loss
        assert replay.grad_norm == live.grad_norm == restarted.grad_norm
        assert replay.trace.coordinate == live.trace.coordinate == restarted.trace.coordinate
        expected, actual = control.snapshot(), resumed.snapshot()
        torch.testing.assert_close(expected["model"], actual["model"], rtol=0, atol=0)
        torch.testing.assert_close(expected["optimiser"]["state"], actual["optimiser"]["state"], rtol=0, atol=0)
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(original_dtype)
