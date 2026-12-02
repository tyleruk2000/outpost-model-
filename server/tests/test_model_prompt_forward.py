"""Native saved-file oracles for the prompt inspector's bounded evidence."""

import hashlib
import json

import pytest
import torch

from conftest import running_lab
from modellab.errors import LabError
from modellab.inspect import checkpoint, checkpoint_decode
from modellab.inspect.model_prompt_forward import PromptCalculation, materialise_eval
from modellab.inspect.model_prompt_types import ObservePrompt
from modellab.model.gpt import GPT
from modellab.training.loop import model_config
from modellab.training.runs import RunStore
from test_model_targets import make_run


@pytest.fixture(scope="module")
def saved_runs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("prompt-native")
    with running_lab(folder) as lab:
        normal, *_ = make_run(lab, private=True, config={"dropout": 0.35, "batch_size": 2, "n_embd": 40})
        switched, *_ = make_run(lab, config={"n_embd": 40, "use_causal_mask": False, "use_position": False,
            "use_residual": False, "use_layer_norm": False, "use_mlp": False, "tie_weights": False})
        bpe, *_ = make_run(lab, kind="bpe", texts=("é " * 150, "é " * 200), config={"batch_size": 2})
    return folder, normal, switched, bpe


def native_file(folder, run, step):
    store = RunStore(folder)
    return (store.checkpoint_path(run, step) if step != 2
            else store.root / run / "snapshots" / "step_2.pt")


def pin(folder, run, step):
    manifest = checkpoint.observe(folder, (checkpoint.Source(run, checkpoint.StateRequest(
        step=step, confirm_private=True)),), lambda view: view.manifest)[0]
    return {"run_id": run, "step": step, "expected_revision": manifest.revision, "confirm_private": True}


def request(folder, run, step=0, **overrides):
    return ObservePrompt.model_validate_json(json.dumps({
        "primary": pin(folder, run, step), "input": {"kind": "text", "text": "ab cab"},
        "position": 2, "view": {"kind": "prediction"}, **overrides,
    }))


def read(folder, calculation, exact, *, check_stop=lambda: None, modify=None):
    store = RunStore(folder)
    picked = checkpoint._select(store, exact.run_id, exact.source().request)
    with checkpoint._checked_archive(store, picked) as (archive, manifest, schema, frozen):
        plan = calculation.prepare(manifest, frozen)
        weights = checkpoint_decode.cpu_weights(archive)
    if modify is not None:
        modify(weights)
    model = materialise_eval(schema, weights)
    return calculation.evaluate(model, plan, check_stop)


def oracle(folder, run, step, ids, position, layer=0, head=1):
    saved = torch.load(native_file(folder, run, step), map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        model = GPT(model_config(saved["config"], saved["config"]["vocab_size"])).eval()
        model.load_state_dict(saved["model"])
    block = model.blocks[layer]
    out = {}

    def observe(name, value):
        out[name] = value.clone()

    hooks = [
        block.attn.register_forward_hook(lambda _, args, output: observe("attention", output[1][0, head])),
        model.tok_emb.register_forward_hook(lambda _, args, output: observe("lookup", output[0, position])),
        model.blocks[0].register_forward_hook(lambda _, args, output: observe("block", output[0][0, position])),
    ]
    if block.mlp:
        hooks += [
            block.mlp.fc.register_forward_hook(lambda _, args, output: observe("before_gelu", output[0, position])),
            block.mlp.proj.register_forward_pre_hook(lambda _, args: observe("after_gelu", args[0][0, position])),
            block.ln_2.register_forward_hook(lambda _, args, output: observe("mlp_norm_out", output[0, position])),
        ]
    if model.pos_emb:
        hooks.append(model.pos_emb.register_forward_hook(lambda _, args, output: observe("pos", output[position])))
    try:
        with torch.inference_mode():
            out["logits"] = model(torch.tensor([ids]))[0][0, position]
            out["probs"] = out["logits"].softmax(dim=-1)
    finally:
        for hook in hooks:
            hook.remove()
    return out


def test_pinned_a_and_snapshot_b_use_one_exact_id_sequence_and_native_vocab(saved_runs, monkeypatch):
    folder, run, *_ = saved_runs
    body = request(folder, run, comparison=pin(folder, run, 2))
    calculation = PromptCalculation(body)
    original = GPT.forward
    calls = []

    def count(model, *args, **kwargs):
        calls.append((model.training, torch.is_grad_enabled(), model.head.weight is model.tok_emb.weight))
        return original(model, *args, **kwargs)

    monkeypatch.setattr(GPT, "forward", count)
    rng = torch.get_rng_state().clone()
    a = read(folder, calculation, body.primary)
    b = read(folder, calculation, body.comparison)
    assert calls == [(False, False, True), (False, False, True)]
    assert torch.equal(torch.get_rng_state(), rng)
    record = json.loads(calculation.finish((a, b)))
    ids = record["input"]["ids"]
    assert record["input"]["position"] == 2
    assert record["comparison"]["source"]["format"] == "snapshot"
    for step, arm in ((0, "primary"), (2, "comparison")):
        expected = oracle(folder, run, step, ids, 2)
        observed = record[arm]
        assert observed["evidence"]["logits"] == expected["logits"].tolist()
        assert observed["evidence"]["probabilities"] == expected["probs"].tolist()
        assert observed["embedding"]["token"] == expected["lookup"].tolist()
        assert observed["embedding"]["position"] == expected["pos"].tolist()
    assert len(record["candidates"]["ids"]) == len(set(record["candidates"]["ids"]))
    assert record["candidates"]["ids"]
    for arm in ("primary", "comparison"):
        probs = record[arm]["evidence"]["probabilities"]
        shown = record["candidates"]["ids"]
        assert record["candidates"][f"{arm}_omitted_mass"] == pytest.approx(
            sum(value for index, value in enumerate(probs) if index not in shown), abs=1e-14)


@pytest.mark.parametrize("causal", [True, False])
def test_attention_reads_actual_selected_matrix_and_optional_mask(saved_runs, causal):
    folder, normal, switched, _ = saved_runs
    run = normal if causal else switched
    body = request(folder, run, view={"kind": "attention", "layer": 0, "head": 1})
    calculation = PromptCalculation(body)
    record = json.loads(calculation.finish((read(folder, calculation, body.primary),)))
    ids = record["input"]["ids"]
    observed = record["primary"]["evidence"]
    matrix = oracle(folder, run, 0, ids, 2)["attention"]
    assert observed["weights"] == matrix.tolist()
    assert observed["row_sums"] == pytest.approx(matrix.double().sum(dim=1).tolist())
    assert observed["visible_counts"] == (list(range(1, len(ids) + 1)) if causal else None)


@pytest.mark.parametrize("active", [True, False])
def test_activations_read_real_block_trace_and_actual_gelu_intermediates(saved_runs, active):
    folder, normal, switched, _ = saved_runs
    run = normal if active else switched
    window = {"feature_start": 4, "feature_count": 7} if active else {}
    body = request(folder, run, view={"kind": "activations", "layer": 0, **window})
    calculation = PromptCalculation(body)
    result = json.loads(calculation.finish((read(folder, calculation, body.primary),)))
    evidence = result["primary"]["evidence"]
    expected = oracle(folder, run, 0, result["input"]["ids"], 2)
    assert evidence["blocks"][0]["values"] == expected["block"].tolist()
    if active:
        for name in ("before_gelu", "after_gelu"):
            vector = evidence["sites"][name]
            assert vector["values"] == expected[name][4:11].tolist()
            assert vector["shape"] == [160] and vector["first"] == 4
            edges = vector["histogram"]["edges"]
            values = expected[name][4:11].tolist()
            counts = [sum(low <= value < high or (index == len(edges) - 2 and value == high) for value in values)
                      for index, (low, high) in enumerate(zip(edges, edges[1:]))]
            assert vector["histogram"]["counts"] == counts
        assert evidence["sites"]["mlp_norm_out"]["values"] == expected["mlp_norm_out"].tolist()
    else:
        assert evidence["sites"] == {}
        assert result["primary"]["embedding"]["position"] is None


def test_retained_bpe_ids_are_neither_reencoded_nor_silently_cropped(saved_runs):
    folder, _, _, run = saved_runs
    saved = torch.load(native_file(folder, run, 0), map_location="cpu", weights_only=True)
    digest = hashlib.sha256(saved["tokeniser_bytes"]).hexdigest()
    supplied = {"kind": "ids", "ids": [195, 169, 195], "tokeniser_sha256": digest,
                "supplied_window": {"first": 7, "total": 10}}
    body = request(folder, run, input=supplied)
    calculation = PromptCalculation(body)
    result = json.loads(calculation.finish((read(folder, calculation, body.primary),)))
    assert result["input"]["ids"] == supplied["ids"]
    assert result["input"]["first"] == 7 and result["input"]["absolute_position"] == 9
    assert any(piece["kind"] == "partial_utf8" for piece in result["input"]["pieces"])
    wrong = request(folder, run, input={**supplied, "tokeniser_sha256": "f" * 64})
    with pytest.raises(LabError) as failure:
        read(folder, PromptCalculation(wrong), wrong.primary)
    assert failure.value.code == "prompt_tokeniser_mismatch"

    long = request(folder, run, input={"kind": "text", "text": "é " * 40}, position=None)
    with pytest.raises(LabError) as refused:
        read(folder, PromptCalculation(long), long.primary)
    assert refused.value.code == "prompt_context_limit"
    cropped = long.model_copy(update={"window_policy": "take_suffix"})
    calculation = PromptCalculation(cropped)
    result = json.loads(calculation.finish((read(folder, calculation, cropped.primary),)))
    assert result["input"]["first"] > 0
    assert result["input"]["total"] == result["input"]["first"] + len(result["input"]["ids"])


def test_incompatible_b_is_refused_before_decode(saved_runs, monkeypatch):
    folder, run, other, _ = saved_runs
    body = request(folder, run, comparison=pin(folder, other, 0))
    calculation = PromptCalculation(body)
    a = read(folder, calculation, body.primary)
    with pytest.raises(LabError) as missing:
        calculation.finish((a,))
    assert missing.value.code == "prompt_source_incomplete"

    def forbidden(*args, **kwargs):
        pytest.fail("Incompatible B reached CPU weight decode.")

    monkeypatch.setattr(checkpoint_decode, "cpu_weights", forbidden)
    with pytest.raises(LabError) as incompatible:
        read(folder, calculation, body.comparison)
    assert incompatible.value.code == "prompt_sources_incompatible"


def test_requested_nonfinite_output_and_mid_forward_stop_refuse_results(saved_runs):
    folder, run, *_ = saved_runs
    body = request(folder, run, view={"kind": "attention", "layer": 0, "head": 0})

    def poison(weights):
        weights["tok_emb.weight"].fill_(float("nan"))

    with pytest.raises(LabError) as nonfinite:
        read(folder, PromptCalculation(body), body.primary, modify=poison)
    assert nonfinite.value.code == "prompt_nonfinite"
    visits = 0

    def stop():
        nonlocal visits
        visits += 1
        if visits == 3:
            raise LabError("prompt_cancelled", "This observation stopped.", status=409)

    with pytest.raises(LabError) as cancelled:
        read(folder, PromptCalculation(body), body.primary, check_stop=stop)
    assert cancelled.value.code == "prompt_cancelled" and visits == 3


def test_limits_refuse_before_decode_and_raw_response_stays_bounded(saved_runs, monkeypatch):
    from modellab.inspect import model_prompt_forward as forward

    folder, run, *_ = saved_runs
    body = request(folder, run)
    calculation = PromptCalculation(body)
    arm = read(folder, calculation, body.primary)
    monkeypatch.setattr(forward, "MAX_OBSERVATION_BYTES", len(calculation.finish((arm,))) - 1)
    with pytest.raises(LabError) as response_limit:
        calculation.finish((arm,))
    assert response_limit.value.code == "prompt_budget"

    def forbidden(*args, **kwargs):
        pytest.fail("An invalid scope reached CPU weight decode.")

    monkeypatch.setattr(checkpoint_decode, "cpu_weights", forbidden)
    for overrides, code in (
        ({"view": {"kind": "attention", "layer": 0, "head": 5}}, "prompt_head_invalid"),
        ({"view": {"kind": "activations", "layer": 0, "feature_start": 159, "feature_count": 2}}, "prompt_feature_invalid"),
        ({"input": {"kind": "text", "text": "é" * 2049}}, "prompt_budget"),
        ({"position": 122}, "prompt_position_invalid"),
    ):
        body = request_with_source(body.primary, **overrides)
        with pytest.raises(LabError) as denied:
            read(folder, PromptCalculation(body), body.primary)
        assert denied.value.code == code

    body = request_with_source(body.primary)
    monkeypatch.setattr(forward, "MAX_MACS", 1)
    with pytest.raises(LabError) as overwork:
        read(folder, PromptCalculation(body), body.primary)
    assert overwork.value.code == "prompt_budget"


def request_with_source(source, **overrides):
    return ObservePrompt.model_validate_json(json.dumps({
        "primary": source.model_dump(), "input": {"kind": "text", "text": "ab cab"},
        "view": {"kind": "prediction"}, **overrides,
    }))


def test_http_parsed_json_ids_are_immutable_and_strict():
    from pydantic import ValidationError

    body = {"kind": "ids", "ids": [2, 1], "tokeniser_sha256": "a" * 64}
    selected = {"run_id": "a" * 12, "step": 0, "expected_revision": "b" * 64, "confirm_private": False}
    assembled = {"input": body, "primary": selected, "view": {"kind": "prediction"}}
    exact = ObservePrompt.model_validate(assembled)
    assert exact.input.ids == (2, 1)
    for coercible in ([True], ["2"], [2.0], {"first": 2}, [0] * 1025):
        with pytest.raises(ValidationError):
            ObservePrompt.model_validate({**assembled, "input": {**body, "ids": coercible}})


def test_native_eval_during_live_dropout_training_leaves_model_rng_and_files_unchanged(saved_runs, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from time import perf_counter

    from conftest import TINY_RUN_CONFIG, train_to_completion
    from modellab.kinds import registry
    from modellab.training import loop
    from test_runs_api import start, wait_for_status

    folder, run, *_ = saved_runs
    reference_source = native_file(folder, run, 0)
    before_file = hashlib.sha256(reference_source.read_bytes()).digest()
    saved = torch.load(reference_source, weights_only=True, map_location="cpu")
    config = {key: saved["config"][key] for key in TINY_RUN_CONFIG}
    model = registry.load_adapter(folder, run, 0, device="cpu")
    before_tables = {name: value.clone() for name, value in model.model.state_dict().items()}
    body = request(folder, run, view={"kind": "attention", "layer": 0, "head": 0})
    admitted, first_update, update_done = Event(), Event(), Event()
    steps = []
    actual = loop.training_step

    def watched(*args, **kwargs):
        overlapping = len(steps) == config["steps"]
        if overlapping:
            first_update.set()
            assert admitted.wait(10)
        result = actual(*args, **kwargs)
        steps.append((result, torch.get_rng_state().clone()))
        if overlapping:
            update_done.set()
        return result

    monkeypatch.setattr(loop, "training_step", watched)
    visits = 0

    def check_stop():
        nonlocal visits
        visits += 1
        # The second callback is at the first native block's pre-hook.
        if visits == 2:
            admitted.set()
            assert update_done.wait(10)

    with running_lab(folder) as lab, ThreadPoolExecutor(1) as pool:
        control = train_to_completion(lab, config)
        current = start(lab, config)
        assert first_update.wait(10)
        calculation = PromptCalculation(body)
        began = perf_counter()
        observation = pool.submit(read, folder, calculation, body.primary, check_stop=check_stop)
        result = json.loads(calculation.finish((observation.result(15),)))
        elapsed = perf_counter() - began
        assert result["primary"]["evidence"]["kind"] == "attention"
        assert wait_for_status(lab.client, current["id"], "finished", "failed")["status"] == "finished"
        assert len(steps) == 2 * config["steps"]
        for (loss_a, rng_a), (loss_b, rng_b) in zip(steps[:config["steps"]], steps[config["steps"]:], strict=True):
            assert loss_a == loss_b
            assert torch.equal(rng_a, rng_b)
        flags = {"weights_only": True, "map_location": "cpu"}
        expected = torch.load(native_file(folder, control, config["steps"]), **flags)
        actual = torch.load(native_file(folder, current["id"], config["steps"]), **flags)
        assert torch.equal(expected["batch_rng"], actual["batch_rng"])
        assert all(torch.equal(weights, actual["model"][name]) for name, weights in expected["model"].items())
        for parameter, moments in expected["optimiser"]["state"].items():
            assert all(torch.equal(value, actual["optimiser"]["state"][parameter][key]) for key, value in moments.items())
        assert before_file == hashlib.sha256(reference_source.read_bytes()).digest()
        assert registry.load_adapter(folder, run, 0, device="cpu") is model
        assert all(torch.equal(value, model.model.state_dict()[name]) for name, value in before_tables.items())
        print(f"CPU overlap wall time including barrier: {elapsed:.4f} seconds")


def test_disconnect_discards_native_values_and_holds_admission_until_the_worker_settles(saved_runs):
    import asyncio
    from contextlib import contextmanager
    from threading import BoundedSemaphore, Event

    from modellab.inspect.model_prompt_provider import run_prompt_observation

    folder, run, *_ = saved_runs
    body = request(folder, run, view={"kind": "attention", "layer": 0, "head": 0})
    entered, release, closed = Event(), Event(), Event()
    slot = BoundedSemaphore(1)

    def observe(calculation, check_stop):
        visits = 0

        def check():
            nonlocal visits
            visits += 1
            if visits == 2:
                entered.set()
                assert release.wait(5)
            check_stop()

        assert calculation.request == body
        return calculation.finish((read(folder, calculation, body.primary, check_stop=check),))

    @contextmanager
    def admit():
        if not slot.acquire(blocking=False):
            raise LabError("model_state_busy", "This source is already being read.", status=409)
        try:
            yield observe
        finally:
            closed.set()
            slot.release()

    async def verify():
        messages = asyncio.Queue()
        handled = asyncio.Event()

        async def receive():
            event = await messages.get()
            handled.set()
            return event

        first = asyncio.create_task(run_prompt_observation(admit, body, receive))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            await messages.put({"type": "http.disconnect"})
            await asyncio.wait_for(handled.wait(), 5)
            assert not closed.is_set()
            with pytest.raises(LabError) as busy:
                await run_prompt_observation(admit, body, receive)
            assert busy.value.code == "model_state_busy"
        finally:
            release.set()
        with pytest.raises(LabError) as stopped:
            await first
        assert stopped.value.code == "prompt_cancelled" and closed.is_set()
        ready = json.loads(await run_prompt_observation(admit, body, receive))
        assert ready["primary"]["evidence"]["kind"] == "attention"

    asyncio.run(verify())


def operation_receipt(folder, run, name, *, position=2, **selectors):
    body = request(folder, run, position=position, view={"kind": "operation", "operation": name, **selectors})
    calculation = PromptCalculation(body)
    result = json.loads(calculation.finish((read(folder, calculation, body.primary),)))
    return result, result["primary"]["evidence"]


def test_operation_uses_native_fp32_values_and_accounts_for_unshown_products(saved_runs):
    folder, run, *_ = saved_runs
    result, receipt = operation_receipt(folder, run, "vocabulary_logit", coordinate=1, start=17)
    expected = oracle(folder, run, 0, result["input"]["ids"], 2)["logits"][1].item()
    assert receipt["observed"] == expected
    assert receipt["weight"] == {"name": "tok_emb.weight", "row": 1, "column": 17}
    assert receipt["observed"] == pytest.approx(receipt["reconstructed"], abs=1e-6)
    assert [term["index"] for term in receipt["terms"]] == list(range(17, 40))
    assert receipt["omitted_count"] == 17
    assert receipt["reconstructed"] == pytest.approx(
        receipt["omitted_contribution"] + sum(term["contribution"] for term in receipt["terms"]), abs=1e-14)


def test_operation_preserves_unmasked_native_score_and_reports_a_masked_cell_without_infinity(saved_runs):
    folder, run, *_ = saved_runs
    result, receipt = operation_receipt(folder, run, "attention_softmax", layer=0, head=1, key=4)
    assert receipt["state"] == "masked"
    assert receipt["observed"] == receipt["reconstructed"] == 0
    assert receipt["facts"]["permitted_keys"] == 3
    assert receipt["facts"]["shifted_denominator"] == pytest.approx(
        sum(term["contribution"] for term in receipt["terms"] if term["contribution"] is not None))
    assert receipt["terms"][4]["left"] is None
    assert receipt["terms"][4]["contribution"] is None
    assert result["input"]["position"] == 2
    _, score = operation_receipt(folder, run, "attention_score", layer=0, head=1, key=4)
    assert score["state"] == "active"
    assert score["observed"] == pytest.approx(score["reconstructed"], abs=1e-7)


def test_operation_uses_selected_occurrence_and_distinguishes_off_pass_through_and_replace(saved_runs):
    folder, normal, switched, *_ = saved_runs
    for position in (0, 5):
        result, receipt = operation_receipt(folder, normal, "position_lookup", position=position, coordinate=7)
        assert receipt["weight"]["row"] == position
        assert receipt["observed"] == oracle(folder, normal, 0, result["input"]["ids"], position)["pos"][7].item()
    _, norm = operation_receipt(folder, switched, "attention_norm", coordinate=7, layer=0)
    assert norm["state"] == "pass-through" and norm["observed"] == norm["reconstructed"]
    _, gelu = operation_receipt(folder, switched, "gelu", coordinate=0, layer=0)
    assert gelu["state"] == "disabled" and gelu["observed"] is None
    _, add = operation_receipt(folder, switched, "attention_residual", coordinate=7, layer=0)
    assert add["state"] == "replace" and add["observed"] == add["facts"]["branch"]


@pytest.mark.parametrize(("op", "fields"), [
    ("token_lookup", {"coordinate": 2}), ("embedding_sum", {"coordinate": 2}),
    ("qkv_projection", {"layer": 0, "head": 1, "coordinate": 2, "part": "query", "start": 32}),
    ("qkv_projection", {"layer": 0, "head": 1, "coordinate": 2, "part": "key", "key": 1}),
    ("attention_mask", {"layer": 0, "head": 1, "key": 1}),
    ("attention_mix", {"layer": 0, "head": 1, "coordinate": 2}),
    ("attention_projection", {"layer": 0, "coordinate": 2}),
    ("attention_residual", {"layer": 0, "coordinate": 2}),
    ("mlp_norm", {"layer": 0, "coordinate": 2}), ("mlp_expand", {"layer": 0, "coordinate": 2}),
    ("gelu", {"layer": 0, "coordinate": 2}), ("mlp_project", {"layer": 0, "coordinate": 2, "start": 128}),
    ("mlp_residual", {"layer": 0, "coordinate": 2}), ("final_norm", {"coordinate": 2}),
])
def test_selected_operation_reconstructs_the_native_output(saved_runs, op, fields):
    folder, run, *_ = saved_runs
    _, row = operation_receipt(folder, run, op, **fields)
    assert row["view"] == {"kind": "operation", "operation": op, **fields}
    assert row["state"] == "active"
    assert row["observed"] == pytest.approx(row["reconstructed"], abs=3e-6)
    assert len(row["terms"]) <= 32


def test_operation_refuses_out_of_build_coordinate_and_irrelevant_fields(saved_runs):
    folder, run, *_ = saved_runs
    with pytest.raises(LabError, match="coordinate"):
        operation_receipt(folder, run, "token_lookup", coordinate=40)
    with pytest.raises(ValueError, match="selection fields"):
        operation_receipt(folder, run, "token_lookup", coordinate=3, head=0)
