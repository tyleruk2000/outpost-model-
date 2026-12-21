"""Admission and read-only evidence for a durable, bounded native GPT lesson."""
import hashlib
import json
import re
from contextlib import ExitStack

from modellab import storage
from modellab.datasets.provenance import require_private_training_confirmation
from modellab.datasets.sources import TextSource
from modellab.datasets.store import create_dataset, get_dataset
from modellab.errors import LabError
from modellab.kinds import registry
from modellab.tiny import journal
from modellab.tiny.runner import reconcile
from modellab.tokenisers.store import create_tokeniser, get_tokeniser
from modellab.training.environment import record_environment
from modellab.training.worker import NewRun, check_can_train

RECIPE = "the red hen sat on the mat.\nthe red cat sat on the mat.\n"
ACTIVE = ("running", "paused", "queued")


def _allow(worker, run, confirmed):
    if run.config.get("tiny_laboratory") != 1:
        raise journal.problem("This run belongs to a different experiment.")
    if not confirmed:
        require_private_training_confirmation(run.config)
        if get_dataset(worker.data_dir, run.config["dataset_id"]).private:
            raise LabError("private_training_data", "This dataset is private.", "Confirm viewing its tiny model evidence.", status=403)


def _summary(worker, run):
    private = run.config["trained_on"]["dataset_private"]
    try:
        private |= get_dataset(worker.data_dir, run.config["dataset_id"]).private
    except LabError:
        private = True
    return {"id": run.id, "status": run.status, "horizon": run.total_steps, "step": max(run.checkpoints, default=-1),
            "dataset_id": run.config["dataset_id"], "dataset": run.config["trained_on"]["dataset_name"],
            "tokeniser_id": run.config["tokeniser_id"], "tokeniser_type": run.config.get("tiny_tokeniser_type"),
            "private": private, "error": run.error,
            "disk_bytes": run.disk_bytes, "checkpoints": run.checkpoints}


def list_runs(worker):
    items = [_summary(worker, worker.store.get(run.id, recover_placed=False))
             for run in worker.store.list(read_only=True) if run.config.get("tiny_laboratory") == 1]
    return {"runs": items, "total_bytes": sum(run["disk_bytes"] or 0 for run in items), "limit_bytes": journal.CAP}


def _outcome(directory, op, worker, run):
    outcome = journal.object_at(directory, f"{op.request}.done.json")
    if outcome is not None:
        return outcome
    if run.status in ACTIVE:
        return {"request": op.request, "status": "pending", "target": op.target}
    try:
        return reconcile(worker.store, run, directory, op, stopped=run.status == "stopped")
    except (LabError, OSError, ValueError, KeyError, TypeError) as error:
        # Leave the intent open so that restoring the files permits reconciliation.
        reason = error.message if isinstance(error, LabError) else "The operation’s saved files could not be verified."
        return {"request": op.request, "status": "uncertain", "target": op.target, "source": op.source, "reason": reason}


def detail(worker, run_id):
    with journal.LOCK:
        run = worker.store.get(run_id, recover_placed=False)
        if run.config.get("tiny_laboratory") != 1:
            raise journal.problem("Select a run created in Tiny model laboratory.")
        with journal.folder(worker.store, run_id) as d:
            operations = [journal.lookup(d, name[:-12]) for name in d.names() if name.endswith(".intent.json")]
            outcomes = [_outcome(d, op, worker, run) for op in sorted(operations, key=lambda item: item.source)]
            settled = min((o["source"] for o in outcomes if o["status"] == "uncertain"),
                          default=max(run.checkpoints, default=-1))
            receipts = [receipt for step in run.checkpoints if step <= settled and (receipt := journal.step_receipt(d, step))]
        return {**_summary(worker, run), "revision": receipts[-1]["revision"] if receipts else None,
                "receipts": receipts, "operations": outcomes, "limit_bytes": journal.CAP}


def _same(saved_arguments, arguments):
    if saved_arguments != arguments:
        raise LabError("tiny_request_conflict", "This request identity already belongs to a different operation.",
                       "Refresh and submit the newly chosen operation.", status=409)


def _request(worker, run_id, op):
    state = detail(worker, run_id)
    return {**state, "operation": next(item for item in state["operations"] if item["request"] == op.request)}


def _unregistered_admission(run_dir, directory, key, args):
    """Only retry registration when the native writer could never have started a worker."""
    saved = journal.object_at(directory, "admission.json")
    if saved is None:
        # Old pending intents may predate the saved recipe input identities.
        # Never register over an existing run, step, or another request's intent.
        op = journal.lookup(directory, key)
        if op:
            _same(op.arguments, args)
        if set(run_dir.names()) == {"tiny"} and set(directory.names()) <= {"reservation", f"{key}.intent.json"}:
            directory.unlink("reservation")
        raise journal.problem("This incomplete admission has no saved input identities. Initialise with a new request.")
    if saved["request"] != key:
        raise journal.problem("The initialisation identity is already occupied.")
    _same(saved["arguments"], args)
    for name in directory.names():
        if name not in {"admission.json", "reservation", f"{key}.intent.json"} and not re.fullmatch(r"\.[a-f0-9]{32}\.tmp", name):
            raise journal.problem("This admission already contains operation evidence. Restore its run catalogue before continuing.")
    # RunStore creates an empty checkpoints directory, then status.json, then
    # config.json. A published config makes it a registered run. Its worker
    # cannot have started while config.json has never been published.
    if set(run_dir.names()) - {"tiny", "checkpoints", "status.json", ".status.json.tmp", ".config.json.tmp"}:
        raise journal.problem("There are additional files in this incomplete run. Restore its catalogue before continuing.")
    native_status = journal.object_at(run_dir, "status.json")
    if native_status is not None and (native_status.get("status"), native_status.get("step")) != ("queued", 0):
        raise journal.problem("This run already left its admission queue. Restore its catalogue before continuing.")
    run_dir.remove_folder_if_empty("checkpoints")
    if run_dir.lstat("checkpoints") is not None:
        raise journal.problem("The incomplete catalogue has saved checkpoint files. Restore its catalogue before continuing.")
    # Only these unpublished native temporary names may be rewritten on retry.
    run_dir.unlink(".status.json.tmp")
    run_dir.unlink(".config.json.tmp")
    return saved


def initialise(worker, key, horizon, dataset_id, tokeniser_id, confirmed, recipe_tokeniser="char"):
    if not journal.ID.fullmatch(key) or not 1 <= horizon <= 128 or bool(dataset_id) != bool(tokeniser_id):
        raise journal.problem("Choose 1–128 updates and either both saved inputs or the authored recipe.")
    use_recipe = dataset_id is None
    if recipe_tokeniser not in ("char", "word") or (not use_recipe and recipe_tokeniser != "char"):
        raise LabError("tiny_recipe_tokeniser", "Choose a recipe tokeniser only when using the built-in sample.", status=422)
    run_id = hashlib.sha256(("tiny-v1/" + key).encode()).hexdigest()[:12]
    args = {"horizon": horizon, "dataset_id": dataset_id, "tokeniser_id": tokeniser_id}
    # The old request and an explicit character choice use the same saved identity.
    if recipe_tokeniser == "word":
        args["recipe_tokeniser"] = recipe_tokeniser
    with journal.LOCK:
        admission = None
        if (worker.store.root / run_id).exists():
            with journal.folder(worker.store, run_id, child=None) as run_dir:
                if run_dir.lstat("tiny") is None:
                    raise journal.problem("The initialisation identity is already occupied.")
                with run_dir.folder("tiny") as directory:
                    if run_dir.lstat("config.json") is not None:
                        op = journal.lookup(directory, key)
                        if op is None:
                            raise journal.problem("The initialisation identity is already occupied.")
                        _same(op.arguments, args)
                        return _request(worker, run_id, op)
                    admission = _unregistered_admission(run_dir, directory, key, args)
                    dataset_id, tokeniser_id = admission["dataset_id"], admission["tokeniser_id"]
        worker.check_queue_room()
        if dataset_id is None:
            dataset = create_dataset(worker.data_dir, "The red hen and the red cat",
                                     sources=[TextSource(type="text", text=RECIPE * 12, title="The red hen and the red cat")])
            dataset_id = dataset.id
            tokeniser_id = create_tokeniser(worker.data_dir, worker.bus, dataset_id, recipe_tokeniser, None).id
        dataset = get_dataset(worker.data_dir, dataset_id)
        if dataset.private and not confirmed:
            raise LabError("private_training_data", "This dataset is private.", "Confirm using it for the tiny lesson.", status=403)
        tok = get_tokeniser(worker.data_dir, tokeniser_id)
        if tok.status != "ready" or tok.dataset_id != dataset_id:
            raise journal.problem("Choose a ready tokeniser fitted on the selected dataset.")
        if not 1 <= tok.vocab_size <= 128:
            raise LabError("tiny_vocabulary_limit", f"The tokeniser has {tok.vocab_size} entries. This lesson allows 128.",
                           "Use ordinary Train for this vocabulary.", status=422)
        defaults = {f["name"]: f["default"] for f in registry.get("gpt").settings()["fields"]}
        config = {**defaults, "dataset_id": dataset_id, "tokeniser_id": tokeniser_id, "tiny_laboratory": 1,
                  "n_layer": 1, "n_head": 1, "n_embd": 8, "block_size": 16, "batch_size": 1, "device": "cpu",
                  "steps": horizon, "warmup_steps": min(4, horizon), "dropout": 0.0, "tie_weights": True,
                  "save_initial": True, "checkpoint_interval": 1, "eval_interval": horizon, "snapshot_interval": 0,
                  "learning_rate": 0.003, "seed": 17, "sampling": "random"}
        with ExitStack() as stack:
            inputs = check_can_train(worker.data_dir, "gpt", config)
            stack.callback(inputs.close)
            if inputs.tokeniser.vocab_size > 128:
                raise journal.problem("The loaded vocabulary exceeds 128 entries.")
            if use_recipe and inputs.tokeniser.type != recipe_tokeniser:
                raise journal.problem("The saved recipe tokeniser no longer matches this request.")
            config["tiny_tokeniser_type"] = inputs.tokeniser.type
            op = journal.Operation(key, -1, 0, None, True, args)
            with journal.folder(worker.store, run_id, create=True) as directory:
                if admission is None:
                    admission = {"request": key, "arguments": args, "dataset_id": dataset_id, "tokeniser_id": tokeniser_id}
                    journal.publish(directory, "admission.json", journal.encoded(admission))
                previous = journal.lookup(directory, key)
                if previous is None:
                    # An interrupted preallocation may have published some bytes
                    # but no intent. Nothing could have consumed this reservation.
                    directory.unlink("reservation")
                    journal.reserve(worker.store, run_id, directory, op, 0)
                elif previous != op or directory.size("reservation") != op.allowance:
                    raise journal.problem("The saved admission intent and its reservation disagree.")
            stack.pop_all()
            worker.create_runs([NewRun("gpt", config, inputs, run_id=run_id, tiny=True)])
            # The run is made; its environment record "when queued" (a failure is only logged).
            record_environment(worker.data_dir, run_id, lock=worker._changed)
        return _request(worker, run_id, op)


def advance(worker, run_id, key, revision, count, capture, confirmed):
    if not journal.ID.fullmatch(key) or not re.fullmatch("[0-9a-f]{64}", revision) or not 1 <= count <= 128 or (capture and count != 1):
        raise journal.problem("Choose one captured update or a bounded number of continued steps.")
    with journal.LOCK:
        run = worker.store.get(run_id, recover_placed=False)
        _allow(worker, run, confirmed)
        storage.require_idle(worker.store.root / run_id)
        worker.store.require_local(run_id)
        args = {"revision": revision, "count": count, "capture": capture}
        with journal.folder(worker.store, run_id) as directory:
            if previous := journal.lookup(directory, key):
                _same(previous.arguments, args)
                return _request(worker, run_id, previous)
            state = detail(worker, run_id)
            if any(o["status"] == "uncertain" for o in state["operations"]):
                raise journal.problem("A previous operation has an uncertain outcome. Further updates are blocked.")
            if run.status in ACTIVE or state["step"] < 0 or count > run.total_steps - state["step"]:
                raise journal.problem("Wait for a settled run and choose a count within its remaining training horizon.")
            if (revision != state["revision"] or journal.revision(worker.store, run_id, state["step"])[0] != revision
                    or [r["step"] for r in state["receipts"]] != list(range(state["step"] + 1))
                    or max((o.get("step", -1) for o in state["operations"]), default=-1) != state["step"]):
                raise journal.problem("The latest saved checkpoint and its receipts must agree before an update.")
            op = journal.Operation(key, state["step"], state["step"] + count, revision, capture, args)
            worker.check_queue_room()
            journal.reserve(worker.store, run_id, directory, op, state["disk_bytes"])
            worker.start(run_id, resume=True, step=state["step"], tiny_request=key)
        return _request(worker, run_id, op)


def evidence(worker, run_id, step, confirmed):
    run = worker.store.get(run_id, measure=False, recover_placed=False)
    _allow(worker, run, confirmed)
    storage.require_idle(worker.store.root / run_id)
    with journal.folder(worker.store, run_id) as directory:
        receipt = journal.step_receipt(directory, step)
        if not receipt or not receipt["trace_sha256"]:
            raise journal.problem("There is no recorded trace for this step.")
        raw = journal.read(directory, f"trace-{step}.json", journal.TRACE_LIMIT)
        if raw is None or journal.digest(raw) != receipt["trace_sha256"]:
            raise journal.problem("The trace is missing or its digest has changed.")
        if journal.revision(worker.store, run_id, step)[0] != receipt["revision"]:
            raise journal.problem("The result checkpoint has changed.")
        if step and journal.revision(worker.store, run_id, step - 1)[0] != receipt["source_revision"]:
            raise journal.problem("The source checkpoint has changed.")
    _allow(worker, worker.store.get(run_id, measure=False, recover_placed=False), confirmed)
    return json.loads(raw)


def predict(worker, run_id, trace_step, step, expected_revision, confirmed):
    """One inference forward, reusing exactly the IDs of the selected training record."""
    import torch
    from modellab.inspect import checkpoint_decode
    from modellab.model.gpt import GPT, GPTConfig
    from modellab.training.loop import GLOBAL_RNG_LOCK
    record = evidence(worker, run_id, trace_step, confirmed)
    if not record.get("inputs"):
        raise journal.problem("Choose a captured training batch for the repeated prediction.")
    raw = _checked_checkpoint(worker, run_id, step, expected_revision)
    vocab = len(record["vocabulary"])
    if not 1 <= vocab <= 128 or len(record["inputs"]) != 16:
        raise journal.problem("The saved example has an unsupported shape.")
    weights = checkpoint_decode.cpu_weights(checkpoint_decode.metadata(raw))
    with GLOBAL_RNG_LOCK, torch.random.fork_rng(devices=[]):
        model = GPT(GPTConfig(vocab, 1, 1, 8, 16))
    model.load_state_dict(weights)
    with torch.inference_mode():
        logits, _ = model.eval()(torch.tensor([record["inputs"]]))
        probabilities = logits[0].softmax(-1).tolist()
    _allow(worker, worker.store.get(run_id, measure=False, recover_placed=False), confirmed)
    return {"step": step, "revision": expected_revision, "trace_step": trace_step, "probabilities": probabilities}


def _checked_checkpoint(worker, run_id, step, expected_revision):
    with journal.folder(worker.store, run_id) as directory:
        receipt = journal.step_receipt(directory, step)
        if receipt is None or receipt["revision"] != expected_revision:
            raise journal.problem("The selected checkpoint has changed.")
    with journal.folder(worker.store, run_id, child="checkpoints") as directory:
        raw = journal.read(directory, f"step_{step}.pt", journal.CHECKPOINT_LIMIT)
    if raw is None or journal.digest(raw) != expected_revision:
        raise journal.problem("The selected checkpoint has changed.")
    return raw


def saved_values(worker, run_id, step, revision, confirmed):
    """Inspect all unique weights and actual optimiser tensors from a trace-free save."""
    import torch
    from modellab.inspect import checkpoint_decode, checkpoint_optimiser
    from modellab.model.gpt import GPT, GPTConfig
    from modellab.tiny.capture import values
    run = worker.store.get(run_id, measure=False, recover_placed=False)
    _allow(worker, run, confirmed)
    storage.require_idle(worker.store.root / run_id)
    archive = checkpoint_decode.metadata(_checked_checkpoint(worker, run_id, step, revision))
    vocab = archive.metadata["config"]["vocab_size"]
    if type(vocab) is not int or not 1 <= vocab <= 128:
        raise journal.problem("The saved vocabulary is outside the tiny limit.")
    with torch.device("meta"):
        model = GPT(GPTConfig(vocab, 1, 1, 8, 16))
    weights, optimiser = checkpoint_decode.cpu_weights_and_optimiser(archive)
    info, moments = checkpoint_optimiser.inspect(optimiser, model, weights, step, run.config["learning_rate"], run.config["weight_decay"])
    if info.status == "unavailable":
        raise journal.problem("The checkpoint's optimiser evidence is unavailable.")
    parameters = {}
    for name, p in model.named_parameters():
        if p.shape != weights[name].shape:
            raise journal.problem("The checkpoint has a different parameter shape.")
        parameters[name] = {"shape": list(p.shape), "after": values(weights[name])}
        if name in moments:
            m = moments[name]
            parameters[name].update(m_after=values(m.first_moment), v_after=values(m.second_moment), t=m.step)
    _allow(worker, worker.store.get(run_id, measure=False, recover_placed=False), confirmed)
    return {"observation": "checkpoint", "step": step, "run_id": run_id, "revision": revision,
            "weight_bytes": sum(len(p["after"]) * 4 for p in parameters.values()),
            "optimiser_bytes": sum(t.numel() * t.element_size() for entry in optimiser["state"].values() for t in entry.values()),
            "activation_bytes": 0, "parameters": parameters}
