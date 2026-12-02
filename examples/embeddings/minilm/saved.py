"""One verified safetensors training checkpoint and a separate inference export."""

import math
import os
import secrets
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from pathlib import Path

import torch
from safetensors.torch import save

import adapt
from archive import (
    ArchiveError,
    check_digest,
    check_directory_path,
    checked_archive,
    matches,
    parse_json,
    private_directory,
    publish_file,
    require,
    same_json,
    snapshot,
    tensors_from_bytes,
)
from assets import (
    BASE,
    BASE_ID,
    DIRECTORY_FLAGS,
    AssetReceipt,
    _check_names,
    _file_identity,
    _publish,
    _write_all,
)
from evaluate import (
    evaluate_adaptation,
    validate_observation,
    validate_observation_record,
)
from inputs import (
    BUNDLE_ID,
    CORPUS_ID,
    MAX_BUNDLE_BYTES,
    MAX_PREPARED_BYTES,
    MAX_QUESTIONS,
    MAX_SELECTION_BYTES,
    QUERY_ID,
    SHA,
    TOKENISER_FILES,
    _canonical,
    _decode,
    _ids,
    _int,
    _sha,
    prepare_training_input,
)
from reader import (
    EXPECTED_CONFIG,
    POLICY,
    BertModel,
    checked_config,
    encoder_from_verified,
)

WEIGHTS = "model.safetensors"
LEGACY = "embeddings.position_ids"
SMALL = {a.path: a for a in BASE.files if a.path != WEIGHTS}
BASE_WEIGHT_SHA = next(a.digest for a in BASE.files if a.path == WEIGHTS)
# SHA-256 of the canonical name -> raw tensor SHA-256 map in BASE_WEIGHT_SHA.
BASE_TENSOR_SHA = "5e25d4993db458bc0dc8319011bc0acd368d087ee1611a9d67f7f7c1b97ac180"
POOLER_SHA = {
    "pooler.dense.bias": "80422bc3d307b4a25bdafcc84ac7fb01cb55a09810e8b0f37bb12e0edb5c48ca",
    "pooler.dense.weight": "eb9e55f478fe64f53f97c83c03f1823bbd0ddc932f8431ce5dce6ae8babbe873",
}
BYTE_LIMITS = {
    "record.json": 2 * 1024**2,
    "input.selection.json": MAX_SELECTION_BYTES,
    "input.bundle.jsonl": MAX_BUNDLE_BYTES,
    "input.prepared.json": MAX_PREPARED_BYTES,
}
TUNED_PREFIX = "all-minilm-l6-v2-tuned-"
MOMENTS = ("step", "exp_avg", "exp_avg_sq")


@dataclass(frozen=True)
class CheckpointIdentity:
    run_id: str
    step: int
    bundle_id: str
    bundle_sha256: str
    selection_sha256: str
    prepared_sha256: str
    base_id: str
    base_weights_sha256: str
    tokeniser_sha256: str
    config_sha256: str


@dataclass(frozen=True)
class CheckpointReceipt:
    identity: CheckpointIdentity
    size: int
    sha256: str
    evaluation_sha256: str


def _config_sha(config):
    return _sha(_canonical({"config": asdict(config), "schedule": config.schedule}))


def _identity(run_id, step, inputs, prepared, config):
    return CheckpointIdentity(
        run_id,
        step,
        inputs.bundle_id,
        inputs.bundle_sha256,
        inputs.selection_sha256,
        prepared.prepared_sha256,
        BASE_ID,
        BASE_WEIGHT_SHA,
        prepared.tokeniser_sha256,
        _config_sha(config),
    )


def _keys(value, names, label):
    require(type(value) is dict and value.keys() == set(names.split()), label)


def _matches(value, regex):
    return type(value) is str and regex.fullmatch(value) is not None


def _record(raw, expected=None):
    rec = parse_json(raw)
    require(raw == _canonical(rec), "canonical checkpoint record")
    _keys(
        rec,
        "format version identity architecture base_receipt tokeniser_hashes config schedule runtime train_recipe "
        "sampler optimiser_parameter_names last_metrics seen_passage_ids evaluation",
        "checkpoint fields",
    )
    same_json([rec["format"], rec["version"]], ["modellab-minilm-checkpoint", 1], "checkpoint version")
    same_json(rec["architecture"], asdict(adapt._PINNED_ARCHITECTURE), "architecture")
    _keys(rec["config"], " ".join(f.name for f in fields(adapt.AdaptConfig)), "config fields")
    config = adapt.AdaptConfig(**rec["config"])
    same_json(rec["config"], asdict(config), "config types")
    same_json(rec["schedule"], config.schedule, "schedule")
    _keys(rec["identity"], " ".join(f.name for f in fields(CheckpointIdentity)), "checkpoint identity fields")
    identity = CheckpointIdentity(**rec["identity"])
    require(
        type(identity.step) is int
        and 0 <= identity.step <= config.steps
        and _matches(identity.run_id, adapt.RUN_ID)
        and _matches(identity.bundle_id, BUNDLE_ID),
        "checkpoint identity",
    )
    require(
        identity.base_id == BASE_ID
        and identity.base_weights_sha256 == BASE_WEIGHT_SHA
        and all(
            _matches(getattr(identity, k), SHA)
            for k in ("bundle_sha256", "selection_sha256", "prepared_sha256", "tokeniser_sha256", "config_sha256")
        ),
        "checkpoint identity digests",
    )
    require(identity.config_sha256 == _config_sha(config), "config digest")
    _check_provenance(rec, identity)
    _, groups, recipe = _model_schema()
    same_json(rec["optimiser_parameter_names"], groups, "optimiser parameter names")
    same_json(rec["train_recipe"], recipe, "training recipe")
    _check_runtime(rec["runtime"], False)
    _check_progress(rec, identity, config)
    if expected is not None:
        require(type(expected) is CheckpointIdentity, "expected identity")
        same_json(asdict(identity), asdict(expected), "checkpoint identity")
    return rec, config, identity


def _check_provenance(rec, identity):
    receipt = rec["base_receipt"]
    _keys(receipt, "repository revision licence total_bytes sha256", "base receipt")
    hashes = receipt["sha256"]
    require(
        type(hashes) is dict
        and hashes.keys() == {*SMALL, WEIGHTS}
        and all(_matches(h, SHA) for h in hashes.values())
        and hashes[WEIGHTS] == BASE_WEIGHT_SHA,
        "base file hashes",
    )
    same_json(
        receipt,
        asdict(AssetReceipt(BASE.repository, BASE.revision, BASE.licence, sum(a.size for a in BASE.files), hashes)),
        "base provenance",
    )
    tokeniser = {name: hashes[name] for name in TOKENISER_FILES}
    same_json(rec["tokeniser_hashes"], tokeniser, "tokeniser hashes")
    require(identity.tokeniser_sha256 == _sha(_canonical(tokeniser)), "tokeniser digest")


def _check_progress(rec, identity, config):
    _keys(rec["sampler"], "permutation cursor epoch", "sampler fields")
    permutation = rec["sampler"]["permutation"]
    require(type(permutation) is list and 1 <= len(permutation) <= MAX_QUESTIONS, "sampler permutation size")
    sampler = adapt._initial_sampler(len(permutation), config.seed)
    last_indices = ()
    for _ in range(identity.step):
        last_indices, sampler = adapt._sample(sampler, config.batch_queries)
    same_json(rec["sampler"], _sampler_record(sampler), "sampler replay")
    seen = _ids(rec["seen_passage_ids"], "seen passage IDs", allow_empty=not identity.step)
    require(identity.step > 0 or not seen, "step-zero seen passages")
    _metric_record(rec["last_metrics"], identity.step, config, len(last_indices), seen)
    validate_observation_record(rec["evaluation"], identity.step, identity.tokeniser_sha256)
    train = rec["evaluation"]["splits"]["train"]
    require(
        len(permutation) <= train["examined_queries"] and len(seen) <= train["encoding"]["unique_passages"],
        "training inventory counts",
    )
    if identity.step:
        require(
            set(rec["last_metrics"]["query_ids"]) <= {q["query_id"] for q in train["queries"]},
            "last training questions",
        )


@lru_cache(maxsize=1)
def _model_schema():
    with torch.device("meta"):
        model = BertModel(checked_config(EXPECTED_CONFIG))
    weights = {**{k: ("F32", list(v.shape)) for k, v in model.state_dict().items()}, LEGACY: ("I64", [1, 512])}
    groups = tuple(
        tuple(
            sorted(
                name
                for name, param in model.named_parameters()
                if not name.startswith("pooler.") and (param.ndim >= 2) == matrices
            )
        )
        for matrices in (True, False)
    )
    dropout = tuple(name for name, module in model.named_modules() if isinstance(module, torch.nn.Dropout))
    return weights, groups, adapt._train_recipe(dropout)


def _header(header, *, checkpoint):
    model, _, _ = _model_schema()
    if not checkpoint:
        same_json(header.get("__metadata__"), {"format": "pt"}, "weight file metadata")
        specs = dict(model)
        keys = set(header) - {"__metadata__"}
    else:
        specs = {"model." + k: v for k, v in model.items()}
        specs.update({"asset." + name: ("U8", [asset.size]) for name, asset in SMALL.items()})
        for name in ("rng.sampler", "rng.dropout"):
            specs[name] = ("U8", list(torch.Generator(device="cpu").get_state().shape))
        for name, limit in BYTE_LIMITS.items():
            row = header.get(name)
            require(
                type(row) is dict
                and type(row.get("shape")) is list
                and len(row["shape"]) == 1
                and type(row["shape"][0]) is int
                and 0 < row["shape"][0] <= limit,
                "byte tensor size",
            )
            specs[name] = ("U8", row["shape"])
        if any(key.startswith("optimiser.") for key in header):
            for key, (_, shape) in model.items():
                if key != LEGACY and not key.startswith("pooler."):
                    for moment in MOMENTS:
                        specs[f"optimiser.{moment}.{key}"] = ("F32", [] if moment == "step" else shape)
        keys = set(header)
    require(keys == specs.keys(), "safetensors names")
    for name, (dtype, shape) in specs.items():
        row = header[name]
        require(type(row) is dict and row.get("dtype") == dtype, "tensor dtype")
        same_json(row.get("shape"), shape, "tensor shape")


def _raw(t):
    return t.detach().contiguous().numpy().tobytes()


def _bytes_tensor(raw):
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8)


def _base_receipt(assets):
    require(assets.keys() == SMALL.keys(), "original asset names")
    hashes = {WEIGHTS: BASE_WEIGHT_SHA}
    for name, asset in SMALL.items():
        raw = assets[name]
        upstream = asset.hasher()
        upstream.update(raw)
        require(len(raw) == asset.size and upstream.hexdigest() == asset.digest, "original " + name)
        hashes[name] = _sha(raw)
    return AssetReceipt(BASE.repository, BASE.revision, BASE.licence, sum(a.size for a in BASE.files), hashes)


def _check_weights(weights, step):
    for key, tensor in weights.items():
        if key != LEGACY:
            require(torch.isfinite(tensor).all().item(), "finite encoder weights")
    for key, digest in POOLER_SHA.items():
        require(_sha(_raw(weights[key])) == digest, "original disconnected pooler")
    if step == 0:
        require(
            _sha(_canonical({k: _sha(_raw(t)) for k, t in weights.items()})) == BASE_TENSOR_SHA,
            "original step-zero weights",
        )


def _sampler_record(sampler):
    return {"permutation": list(sampler.permutation), "cursor": sampler.cursor, "epoch": sampler.epoch}


def _replay(prepared, config, step):
    sampler = adapt._initial_sampler(len(prepared.queries), config.seed)
    seen = set()
    last = []
    for _ in range(step):
        indices, sampler = adapt._sample(sampler, config.batch_queries)
        last = [prepared.queries[i] for i in indices]
        seen.update(pid for q in last for pid in (*q.positive_ids, *q.negative_ids))
    return sampler, seen, last


def _metric_record(record, step, config, batch_size, seen):
    if not step:
        require(record is None, "step-zero metrics")
        return
    _keys(
        record,
        "step loss grad_norm learning_rate input_tokens duration_seconds query_ids passage_ids "
        "gradient_parameter_tensors gradient_parameter_elements coordinate",
        "metrics",
    )
    queries = record["query_ids"]
    require(
        type(queries) is list
        and len(queries) == batch_size
        and all(_matches(q, QUERY_ID) for q in queries)
        and len(set(queries)) == batch_size,
        "last query IDs",
    )
    passages = _ids(record["passage_ids"], "last passage IDs")
    require(len(passages) >= 2 and set(passages) <= set(seen), "sampled passages")
    rows = batch_size + len(passages)
    _int(record["input_tokens"], 256 * rows, "last update input tokens", 3 * rows)
    fixed = {
        "step": step,
        "learning_rate": config.learning_rate,
        "gradient_parameter_tensors": 101,
        "gradient_parameter_elements": 22_565_376,
    }
    same_json({k: record[k] for k in fixed}, fixed, "metrics identity")
    for key in ("loss", "grad_norm", "duration_seconds"):
        require(type(record[key]) is float and math.isfinite(record[key]) and record[key] >= 0, "update metrics")
    coordinate = record["coordinate"]
    _keys(coordinate, "parameter index before gradient gradient_after_clip after", "coordinate fields")
    same_json([coordinate["parameter"], coordinate["index"]], [adapt.COORDINATE_PARAMETER, 0], "coordinate identity")
    for key in ("before", "gradient", "gradient_after_clip", "after"):
        require(type(coordinate[key]) is float and math.isfinite(coordinate[key]), "finite coordinate")


def _check_metric_payload(record, last, prepared, weights):
    if record is None:
        return
    ids = sorted({pid for q in last for pid in (*q.positive_ids, *q.negative_ids)})
    selected_ids = set(ids)
    tokens = sum(len(q.input_ids) for q in last) + sum(
        len(p.input_ids) for p in prepared.passages if p.id in selected_ids
    )
    same_json(
        [record["query_ids"], record["passage_ids"], record["input_tokens"]],
        [[q.id for q in last], ids, tokens],
        "metrics and prepared batch",
    )
    require(record["coordinate"]["after"] == weights[adapt.COORDINATE_PARAMETER][0].item(), "updated coordinate")


def _check_runtime(runtime, resume):
    _keys(
        runtime,
        "python torch transformers tokenizers safetensors system architecture threads device dtype attention",
        "runtime fields",
    )
    for key in ("python", "torch", "transformers", "tokenizers", "safetensors", "system", "architecture"):
        require(
            type(runtime[key]) is str
            and runtime[key].isascii()
            and runtime[key].isprintable()
            and 1 <= len(runtime[key]) <= 96,
            "runtime field",
        )
    same_json([runtime[k] for k in ("device", "dtype", "attention")], ["cpu", "float32", "eager"], "CPU FP32 runtime")
    require(type(runtime["threads"]) is int and 1 <= runtime["threads"] <= 8, "runtime threads")
    if resume:
        same_json(runtime, adapt._runtime(), "exact continuation runtime")


def _unpack(tensors, raw_digest, *, expected, resume):
    rec, config, identity = _record(_raw(tensors["record.json"]), expected)
    step = identity.step
    assets = {name: _raw(tensors["asset." + name]) for name in SMALL}
    receipt = _base_receipt(assets)
    same_json(rec["base_receipt"], asdict(receipt), "base receipt")
    same_json(rec["tokeniser_hashes"], {n: receipt.sha256[n] for n in TOKENISER_FILES}, "tokeniser receipt")
    _check_runtime(rec["runtime"], resume)
    inputs = _decode(_raw(tensors["input.bundle.jsonl"]), _raw(tensors["input.selection.json"]))
    weights = {name.removeprefix("model."): t for name, t in tensors.items() if name.startswith("model.")}
    _check_weights(weights, step)
    encoder = encoder_from_verified(
        assets,
        dict(weights),
        receipt,
        source="checkpoint",
        lineage={"identity": asdict(identity), "checkpoint_sha256": raw_digest},
    )
    prepared = prepare_training_input(inputs, encoder)
    require(prepared.queries and prepared.manifest_json == _raw(tensors["input.prepared.json"]), "prepared input")
    same_json(
        asdict(identity), asdict(_identity(identity.run_id, step, inputs, prepared, config)), "checkpoint identity"
    )
    _, groups, _ = _model_schema()
    sampler, seen, last = _replay(prepared, config, step)
    same_json(rec["sampler"], _sampler_record(sampler), "sampler replay")
    same_json(rec["seen_passage_ids"], sorted(seen), "seen passage replay")
    require(torch.equal(tensors["rng.sampler"], sampler.rng), "sampler RNG replay")
    dropout = tensors["rng.dropout"]
    try:
        generator = torch.Generator(device="cpu").set_state(dropout)
        require(generator.initial_seed() == config.seed ^ adapt.DROPOUT_SEED_MASK, "dropout seed")
        require(torch.equal(generator.get_state(), dropout), "canonical CPU dropout state")
        if config.dropout == 0 or not step:
            require(
                torch.equal(generator.manual_seed(config.seed ^ adapt.DROPOUT_SEED_MASK).get_state(), dropout),
                "initial dropout state",
            )
    except RuntimeError as error:
        raise ArchiveError("Invalid MiniLM dropout RNG state.") from error
    _check_metric_payload(rec["last_metrics"], last, prepared, weights)
    validate_observation(encoder, inputs, step, rec["evaluation"])
    moment_names = {key for key in tensors if key.startswith("optimiser.")}
    require(
        moment_names
        == ({f"optimiser.{kind}.{n}" for group in groups for n in group for kind in MOMENTS} if step else set()),
        "completed optimiser state",
    )
    for key in moment_names:
        value = tensors[key]
        require(torch.isfinite(value).all().item(), "finite optimiser moments")
        if key.startswith("optimiser.step."):
            require(value.item() == step, "optimiser step")
        if key.startswith("optimiser.exp_avg_sq."):
            require((value >= 0).all().item(), "squared optimiser moment")
    if not resume:
        return encoder, inputs, assets, rec
    state = adapt._initial_state(encoder, inputs, prepared, assets, config, run_id=identity.run_id)
    for name, parameter in state.encoder.model.named_parameters():
        if step and not name.startswith("pooler."):
            state.optimiser.state[parameter] = {k: tensors[f"optimiser.{k}.{name}"] for k in MOMENTS}
    state.completed, state.last_metrics, state.seen_passage_ids = step, rec["last_metrics"], seen
    state.sampler, state.dropout_rng = sampler, dropout
    return state


def _open(path, expected=None, expected_sha256=None, *, resume=False):
    def preflight(raw, header):
        record, _, identity = _record(raw, expected)
        _check_runtime(record["runtime"], resume)
        require((identity.step > 0) == any(n.startswith("optimiser.") for n in header), "moments for recorded step")

    tensors, digest, _ = checked_archive(
        path,
        lambda h: _header(h, checkpoint=True),
        expected_sha256=expected_sha256,
        check_record=preflight,
    )
    return _unpack(tensors, digest, expected=expected, resume=resume)


def load_adaptation(path, *, expected=None, expected_sha256=None):
    """Restore the optimiser and private streams only on the recorded runtime."""
    return _open(path, expected, expected_sha256, resume=True)


def open_checkpoint_encoder(path, *, expected=None, expected_sha256=None):
    return _open(path, expected, expected_sha256)[0]


def save_adaptation(path, state):
    """Publish the complete checkpoint and return its receipt."""
    receipt, _ = save_adaptation_observed(path, state)
    return receipt


def save_adaptation_observed(path, state):
    """Return the exact compact evaluation measured and saved with this checkpoint."""
    with adapt._CPU_RNG_LOCK:
        if state.poisoned:
            raise ArchiveError("Recover from the last complete checkpoint before saving.")
        step, encoder = state.completed, state.encoder
        identity = _identity(state.run_id, step, state.inputs, state.prepared, state.config)
        evaluation = evaluate_adaptation(encoder, state.inputs, step=step).compact
        rec = {
            "format": "modellab-minilm-checkpoint",
            "version": 1,
            "identity": asdict(identity),
            "architecture": asdict(encoder.architecture),
            "base_receipt": asdict(encoder.receipt),
            "tokeniser_hashes": {n: encoder.receipt.sha256[n] for n in TOKENISER_FILES},
            "config": asdict(state.config),
            "schedule": state.schedule,
            "runtime": state.runtime,
            "train_recipe": state.train_recipe,
            "sampler": _sampler_record(state.sampler),
            "optimiser_parameter_names": state.optimiser_parameter_names,
            "last_metrics": state.last_metrics,
            "seen_passage_ids": sorted(state.seen_passage_ids),
            "evaluation": evaluation,
        }
        blobs = {
            "record.json": _canonical(rec),
            "input.selection.json": state.inputs.selection_json,
            "input.bundle.jsonl": state.inputs.bundle_jsonl,
            "input.prepared.json": state.prepared.manifest_json,
        }
        require(all(0 < len(raw) <= BYTE_LIMITS[k] for k, raw in blobs.items()), "checkpoint metadata limits")
        tensors = {k: _bytes_tensor(v) for k, v in blobs.items()}
        tensors.update({"asset." + k: _bytes_tensor(v) for k, v in state.assets.items()})
        tensors.update({"model." + k: v for k, v in encoder.model.state_dict().items()})
        tensors["model." + LEGACY] = encoder.model.embeddings.position_ids
        tensors.update({"rng.sampler": state.sampler.rng, "rng.dropout": state.dropout_rng})
        named = dict(encoder.model.named_parameters())
        parameters = tuple(named[n] for group in state.optimiser_parameter_names for n in group)
        adapt._check_moments(state.optimiser, parameters, step)
        for n, p in named.items():
            for key, value in state.optimiser.state.get(p, {}).items():
                tensors[f"optimiser.{key}.{n}"] = value
        dtype_names = {torch.float32: "F32", torch.int64: "I64", torch.uint8: "U8"}
        require(all(v.device.type == "cpu" and v.is_contiguous() for v in tensors.values()), "CPU dense tensors")
        _header(
            {k: {"dtype": dtype_names.get(v.dtype), "shape": list(v.shape)} for k, v in tensors.items()},
            checkpoint=True,
        )
        _unpack(tensors, None, expected=identity, resume=False)
        raw = save(tensors)
        from archive import MAX_ARCHIVE

        require(len(raw) <= MAX_ARCHIVE, "checkpoint file size")
        receipt = CheckpointReceipt(identity, len(raw), _sha(raw), _sha(_canonical(evaluation)))
        publish_file(path, raw)
        return receipt, evaluation


def _file_info(raw):
    return {"size": len(raw), "sha256": _sha(raw)}


def _lineage(data):
    return TUNED_PREFIX + _sha(_canonical({k: v for k, v in data.items() if k != "id"}))


def _tree_identity(directory, names):
    children = {name.split("/")[0] for name in names}
    _check_names(directory, children)
    tree = {name: _file_identity(os.stat(name, dir_fd=directory, follow_symlinks=False)) for name in children}
    pool = os.open("1_Pooling", DIRECTORY_FLAGS, dir_fd=directory)
    try:
        _check_names(pool, {"config.json"})
        tree["1_Pooling/config.json"] = _file_identity(os.stat("config.json", dir_fd=pool, follow_symlinks=False))
    finally:
        os.close(pool)
    return tree


def _tuned_at(directory, *, expected_id=None, expected_sha256=None):
    names = {*SMALL, WEIGHTS, "lineage.json"}
    before = _tree_identity(directory, names)
    raw = snapshot(directory, "lineage.json", 64 * 1024)
    check_digest(_sha(raw), expected_sha256)
    line = parse_json(raw)
    require(_canonical(line) == raw, "canonical tuned lineage")
    _keys(
        line,
        "format version id base_id base_weights_sha256 checkpoint_sha256 run_id step bundle_id corpus_id "
        "config_sha256 prepared_sha256 policy architecture files",
        "tuned lineage fields",
    )
    same_json(
        [line["format"], line["version"], line["base_id"], line["base_weights_sha256"], line["policy"]],
        ["modellab-minilm-tuned", 1, BASE_ID, BASE_WEIGHT_SHA, POLICY],
        "tuned provenance",
    )
    require(line["id"] == _lineage(line) and (expected_id is None or expected_id == line["id"]), "tuned identity")
    require(
        _matches(line["run_id"], adapt.RUN_ID)
        and type(line["step"]) is int
        and 1 <= line["step"] <= 120
        and _matches(line["bundle_id"], BUNDLE_ID)
        and _matches(line["corpus_id"], CORPUS_ID)
        and all(_matches(line[k], SHA) for k in ("checkpoint_sha256", "config_sha256", "prepared_sha256")),
        "tuned lineage values",
    )
    same_json(line["architecture"], asdict(adapt._PINNED_ARCHITECTURE), "tuned architecture")
    require(type(line["files"]) is dict and line["files"].keys() == {*SMALL, WEIGHTS}, "tuned payload names")
    data = {n: snapshot(directory, n, a.size) for n, a in SMALL.items() if "/" not in n}
    pool = os.open("1_Pooling", DIRECTORY_FLAGS, dir_fd=directory)
    try:
        _check_names(pool, {"config.json"})
        data["1_Pooling/config.json"] = snapshot(pool, "config.json", SMALL["1_Pooling/config.json"].size)
        require(matches(directory, "1_Pooling", pool), "tuned pooling directory")
    finally:
        os.close(pool)
    base_receipt = _base_receipt(data)
    payload = snapshot(directory, WEIGHTS, 92 * 1024**2, lambda h: _header(h, checkpoint=False))
    same_json(
        line["files"],
        {**{n: _file_info(v) for n, v in data.items()}, WEIGHTS: _file_info(payload)},
        "tuned payload digest",
    )
    weights = tensors_from_bytes(payload)
    _check_weights(weights, line["step"])
    encoder = encoder_from_verified(data, weights, base_receipt, source="tuned", lineage=line)
    require(_tree_identity(directory, names) == before, "unchanged tuned payloads")
    return encoder


def load_tuned(path, *, expected_id=None, expected_sha256=None):
    path = Path(path)
    require(expected_id is None or expected_id == path.name, "expected tuned model ID")
    with private_directory(path) as directory:
        encoder = _tuned_at(directory, expected_id=path.name, expected_sha256=expected_sha256)
        check_directory_path(directory, path)
        return encoder


def _write_member(directory, name, raw):
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o400, dir_fd=directory)
    try:
        _write_all(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)


def export_tuned(checkpoint, store, *, confirm_private=False, expected_sha256=None):
    """Publish and reopen an FP32 inference directory from an exact saved file."""
    encoder, inputs, assets, rec = _open(checkpoint, expected_sha256=expected_sha256)
    return _export_opened(store, encoder, inputs, assets, rec, confirm_private=confirm_private)


def _export_opened(store, encoder, inputs, assets, rec, *, confirm_private):
    identity = rec["identity"]
    require(identity["step"] > 0, "tuned export before a completed update")
    require(not inputs.private or confirm_private is True, "private export confirmation")
    weights = encoder.model.state_dict()
    weights[LEGACY] = encoder.model.embeddings.position_ids
    model = save(weights, metadata={"format": "pt"})
    line = {
        k: identity[k]
        for k in ("base_id", "base_weights_sha256", "run_id", "step", "bundle_id", "config_sha256", "prepared_sha256")
    }
    line.update(
        format="modellab-minilm-tuned",
        version=1,
        checkpoint_sha256=encoder.lineage["checkpoint_sha256"],
        corpus_id=inputs.corpus_id,
        policy=POLICY,
        architecture=rec["architecture"],
        files={**{n: _file_info(v) for n, v in assets.items()}, WEIGHTS: _file_info(model)},
    )
    line["id"] = _lineage(line)
    with private_directory(store) as directory:
        try:
            os.stat(line["id"], dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise ArchiveError("This tuned model already exists in the selected store.")
        stage = ".minilm-" + secrets.token_hex(16)
        os.mkdir(stage, 0o700, dir_fd=directory)
        staging = os.open(stage, DIRECTORY_FLAGS, dir_fd=directory)
        try:
            for n, raw in assets.items():
                if "/" not in n:
                    _write_member(staging, n, raw)
            os.mkdir("1_Pooling", 0o700, dir_fd=staging)
            pool = os.open("1_Pooling", DIRECTORY_FLAGS, dir_fd=staging)
            try:
                _write_member(pool, "config.json", assets["1_Pooling/config.json"])
                os.fsync(pool)
            finally:
                os.close(pool)
            _write_member(staging, WEIGHTS, model)
            _write_member(staging, "lineage.json", _canonical(line))
            _tuned_at(staging, expected_id=line["id"])
            os.fsync(staging)
            require(matches(directory, stage, staging), "tuned staging identity")
            check_directory_path(directory, store)
            _publish(directory, stage, line["id"])
            require(matches(directory, line["id"], staging), "published tuned directory identity")
            os.fsync(directory)
            # Verify the published path too. Leave any ambiguous replacement alone.
            load_tuned(Path(store) / line["id"], expected_id=line["id"])
            require(matches(directory, line["id"], staging), "unchanged tuned directory")
            check_directory_path(directory, store)
        finally:
            # A failed or replaced private directory is left for its owner.
            os.close(staging)
    return Path(store).absolute() / line["id"]
