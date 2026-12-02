"""Evidence from actual saved CPU models, including a selected full step and snapshot."""
import hashlib
import json
import os
import shutil

import pytest
import torch

from conftest import TINY_RUN_CONFIG, running_lab, train_to_completion
from modellab.chat.inspector import revision
from modellab.kinds.registry import load_adapter
from modellab.training.runs import RunStore
from test_data_locations import location
from test_storage_runs import transfer
from test_training_lesson import fitted_inputs
from test_training_lesson_inspection import saved_lesson  # noqa: F401


@pytest.fixture
def fixture(saved_lesson, tmp_path):
    directory, run = saved_lesson
    copy = tmp_path / "practice"
    shutil.copytree(directory, copy)
    with running_lab(copy) as lab:
        yield lab, run["id"]


def manifest(lab, run_id, **fields):
    return lab.client.post(f"/api/runs/{run_id}/model-state", json=fields)


def read_fixture(fixture, **fields):
    lab, run_id = fixture
    return manifest(lab, run_id, **{"step": 0, "confirm_private": True, **fields})


def path_for(fixture, step=0):
    lab, run_id = fixture
    return RunStore(lab.data_dir).checkpoint_path(run_id, step)


def payload(fixture, step=0):
    return torch.load(path_for(fixture, step), weights_only=True, map_location="cpu")


def error(response, status, code):
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code
    assert response.json()["error"]["hint"]


def test_manifest_pins_real_initial_state_and_chat_identity(fixture):
    lab, run_id = fixture
    path = path_for(fixture)
    saved = payload(fixture)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    chat_revision = revision(load_adapter(lab.data_dir, run_id, 0, "cpu"))
    rng = torch.random.get_rng_state()
    response = read_fixture(fixture)
    assert response.status_code == 200, response.text
    assert response.headers["Cache-Control"] == "no-store"
    body = response.json()
    assert (body["run_id"], body["step"], body["kind"], body["format"]) == (run_id, 0, "gpt", "checkpoint")
    assert body["file_bytes"] == path.stat().st_size
    assert body["revision"] == chat_revision
    assert body["tokeniser"] == {"id": saved["config"]["tokeniser_id"], "type": "char",
                                  "sha256": hashlib.sha256(saved["tokeniser_bytes"]).hexdigest()}
    arch = body["architecture"]
    assert arch["n_layer"] == len([k for k in saved["model"] if k.endswith(".attn.qkv.weight")])
    assert arch["vocab_size"] == saved["model"]["tok_emb.weight"].shape[0]
    assert arch["head_size"] == arch["n_embd"] // arch["n_head"]
    unique = {v.data_ptr(): v for v in saved["model"].values()}.values()
    assert arch["parameter_count"] == sum(t.numel() for t in unique)
    assert arch["parameter_bytes"] == sum(t.numel() * t.element_size() for t in unique)
    assert all(arch[key] for key in ("use_position", "use_causal_mask", "use_residual",
                                     "use_layer_norm", "use_mlp", "tie_weights"))
    assert read_fixture(fixture, expected_revision=chat_revision).json() == body
    assert all(secret not in response.text for secret in (
        "Window ", "foxes", str(lab.data_dir), "sample_prompt", "dataset_name", "cpu_rng", "batch_rng",
        "tokeniser_bytes", "splits", "input_evidence", "source", "trained_on",
    ))
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_requires_private_confirmation_before_read_and_omits_private_name(fixture, monkeypatch):
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("read private checkpoint"))
    lab, run_id = fixture
    res = manifest(lab, run_id, step=0)
    error(res, 403, "private_training_data")
    assert "Private window text" not in res.text


@pytest.mark.parametrize("fields", [{}, {"step": False}, {"step": "0"}, {"step": 1.0}, {"step": -1},
                                     {"step": 0, "confirm_private": "true"}, {"step": 0, "path": "file"},
                                     {"step": 0, "expected_revision": "arbitrary"}])
def test_explicit_bounded_request(fixture, fields):
    lab, run_id = fixture
    assert manifest(lab, run_id, **fields).status_code == 422


def test_explicit_missing_step_and_stale_revision(fixture):
    error(read_fixture(fixture, step=1), 404, "checkpoint_not_found")
    expected = read_fixture(fixture).json()["revision"]
    path = path_for(fixture)
    replace = path.with_suffix(".new")
    shutil.copyfile(path, replace)
    os.replace(replace, path)
    error(read_fixture(fixture, expected_revision=expected), 409, "checkpoint_changed")
    path.unlink()
    error(read_fixture(fixture, expected_revision=expected), 409, "checkpoint_changed")


@pytest.mark.parametrize("key", ["run_id", "step", "tokeniser_bytes"])
def test_detects_wrong_payload_identity(fixture, key):
    saved = payload(fixture)
    saved[key] = {"run_id": "f" * 12, "step": False, "tokeniser_bytes": b"edited"}[key]
    torch.save(saved, path_for(fixture))
    error(read_fixture(fixture), 409, "input_evidence_mismatch")


def test_same_step_replacement_during_read(fixture, monkeypatch):
    path = path_for(fixture)
    new = path.with_suffix(".new")
    shutil.copyfile(path, new)
    read = torch.load

    def replace(*args, **kwargs):
        result = read(*args, **kwargs)
        if new.exists():
            new.replace(path)
        return result

    monkeypatch.setattr(torch, "load", replace)
    error(read_fixture(fixture), 409, "checkpoint_changed")


def test_archived_and_disconnected(fixture, tmp_path):
    lab, run_id = fixture
    archive = tmp_path / "archive"
    archive.mkdir()
    assert lab.client.put("/api/settings", json={"archive_dir": str(archive)}).status_code == 200
    transfer(lab, run_id, "archive")
    assert read_fixture(fixture).status_code == 200
    archive.rename(tmp_path / "offline")
    error(read_fixture(fixture), 409, "archive_not_connected")


def test_named_snapshots_and_disabled_build_flags(lab, tmp_path):
    drive = tmp_path / "weights"
    settings = {**TINY_RUN_CONFIG, **fitted_inputs(lab), "steps": 3, "snapshot_interval": 1,
                "checkpoint_interval": 3, "batch_size": 2, "block_size": 8, "warmup_steps": 1,
                "checkpoint_location_id": location(lab, drive), "use_mlp": False, "tie_weights": False,
                "use_position": False, "use_residual": False, "use_layer_norm": False, "use_causal_mask": False}
    run_id = train_to_completion(lab, settings)
    res = manifest(lab, run_id, step=1)
    assert res.status_code == 200, res.text
    view = res.json()
    assert view["format"] == "snapshot"
    assert set(view["capabilities"]) == {"timeline", "walkthrough"}
    assert all(view["architecture"][key] is False for key in (
        "use_causal_mask", "use_layer_norm", "use_mlp", "tie_weights", "use_position", "use_residual"))
    [snapshot] = drive.rglob("step_1.pt")
    assert view["file_bytes"] == snapshot.stat().st_size
    assert manifest(lab, run_id, step=3).json()["format"] == "checkpoint"


def test_reports_only_selected_saved_training_settings(fixture):
    saved = payload(fixture)
    result = read_fixture(fixture).json()
    assert result["settings"] == {key: saved["config"][key] for key in (
        "seed", "batch_size", "steps", "learning_rate", "weight_decay", "warmup_steps", "grad_clip", "sampling")}
    assert "sample_prompt" not in result["settings"]


def test_damaged_or_legacy_privacy_and_unsupported_kind_before_decode(fixture, monkeypatch):
    lab, run_id = fixture
    manifest_path = path_for(fixture).parent.parent / "config.json"
    initial = json.loads(manifest_path.read_text())
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("decoded without catalogue permission"))
    for change, expected in (("privacy", "input_evidence_mismatch"), ("legacy", "input_evidence_mismatch"),
                             ("kind", "model_state_unsupported")):
        record = json.loads(json.dumps(initial))
        if change == "privacy":
            del record["config"]["trained_on"]["dataset_private"]
        elif change == "legacy":
            del record["config"]["input_evidence"]
        else:
            record["kind"] = "embedding"
        manifest_path.write_text(json.dumps(record))
        error(read_fixture(fixture), 409, expected)


def test_damaged_catalogue_never_returns_local_paths(fixture):
    lab, _ = fixture
    config = path_for(fixture).parent.parent / "config.json"
    config.write_text("unreadable")
    response = read_fixture(fixture)
    assert response.status_code == 409
    assert str(lab.data_dir) not in response.text


def test_selected_file_larger_than_limit_stops_before_any_decode(fixture, monkeypatch):
    from modellab.inspect import checkpoint_decode as decode

    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("decoded an oversized file"))
    with path_for(fixture, 24).open("r+b") as stream:
        stream.truncate(decode.MAX_FILE_BYTES + 1)
    error(read_fixture(fixture, step=24), 413, "checkpoint_too_large")


def test_foreign_archive_and_oversized_metadata_before_decode(fixture, monkeypatch):
    import zipfile

    from modellab.inspect import checkpoint_decode as decode

    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("decoded a foreign archive"))
    for name, compression, data, code in (
        ("archive/data.pkl", zipfile.ZIP_DEFLATED, b"content", "checkpoint_unreadable"),
        ("archive/constants.pkl", zipfile.ZIP_STORED, b"content", "checkpoint_unreadable"),
        ("archive/data.pkl", zipfile.ZIP_STORED, bytes(decode.MAX_METADATA_BYTES + 1), "checkpoint_too_large"),
    ):
        with zipfile.ZipFile(path_for(fixture), "w", compression=compression) as archive:
            archive.writestr(name, data)
        error(read_fixture(fixture), 413 if code == "checkpoint_too_large" else 409, code)


def test_safe_parameter_types_aliases_and_config_before_cpu_allocation(fixture, monkeypatch):
    from modellab.inspect import checkpoint_decode as decode

    monkeypatch.setattr(decode, "cpu_weights", lambda *a: pytest.fail("materialised invalid weights"))
    for change in ("config", "dtype", "shape", "alias", "missing optimiser"):
        saved = payload(fixture, 24)
        if change == "config":
            saved["config"]["n_layer"] = 10**10
        elif change == "dtype":
            saved["model"]["tok_emb.weight"] = saved["model"]["tok_emb.weight"].byte()
        elif change == "shape":
            saved["model"]["blocks.0.attn.qkv.bias"] = torch.ones(2)
        elif change == "alias":
            saved["model"]["head.weight"] = saved["model"]["tok_emb.weight"].clone()
        else:
            del saved["optimiser"]
        saved["step"] = 0
        torch.save(saved, path_for(fixture))
        response = read_fixture(fixture)
        assert response.status_code in (409, 413), (change, response.text)


def test_exact_window_lifetime_busy_refusal_and_cleanup(fixture):
    from modellab.inspect.checkpoint import Source, StateRequest, observe
    from modellab.errors import LabError

    lab, run_id = fixture
    selections = tuple(Source(run_id, StateRequest(step=step, confirm_private=True)) for step in (0, 24))
    values = [tuple(payload(fixture, step)["model"]["tok_emb.weight"][0, 1:4].tolist()) for step in (0, 24)]
    retained = []

    def read(view):
        with pytest.raises(LabError, match="already") as busy:
            observe(lab.data_dir, selections, read)
        assert busy.value.code == "model_state_busy"
        if retained:
            with pytest.raises(RuntimeError, match="closed"):
                retained[0].parameter_window("tok_emb.weight", 1, 3)
        retained.append(view)
        return view.parameter_window("tok_emb.weight", 1, 3)

    assert list(observe(lab.data_dir, selections, read)) == values
    with pytest.raises(ValueError):
        observe(lab.data_dir, selections, lambda v: v.parameter_window("tok_emb.weight", 0, 1025))
    assert read_fixture(fixture).status_code == 200


def test_pair_rechecks_first_source_after_second_calculation(fixture):
    from modellab.inspect.checkpoint import Source, StateRequest, observe
    from modellab.errors import LabError

    lab, run_id = fixture
    selected = tuple(Source(run_id, StateRequest(step=i, confirm_private=True)) for i in (0, 24))

    def measure(view):
        if view.manifest.step == 24:
            path_for(fixture, 0).unlink()
        return view.parameter_window("tok_emb.weight", 0, 1)

    with pytest.raises(LabError) as failure:
        observe(lab.data_dir, selected, measure)
    assert failure.value.code == "checkpoint_changed"


@pytest.mark.parametrize("change", ["rewind", "promotion"])
def test_snapshot_rewind_or_promotion_during_calculation(fixture, change):
    from modellab.inspect.checkpoint import Source, StateRequest, observe
    from modellab.errors import LabError

    lab, run_id = fixture
    store = RunStore(lab.data_dir)
    step = 12
    full = path_for(fixture, step)
    snapshot = store.snapshot_path(run_id, step)
    snapshot.parent.mkdir(exist_ok=True)
    saved = payload(fixture, step)
    for key in ("optimiser", "batch_rng", "cpu_rng"):
        saved.pop(key, None)
    torch.save(saved, snapshot)
    original = full.with_suffix(".original")
    full.rename(original)

    def measure(view):
        assert view.manifest.format == "snapshot"
        if change == "rewind":
            store.rewind(run_id, 0)
        else:
            original.rename(full)
        return view.manifest

    with pytest.raises(LabError) as failure:
        observe(lab.data_dir, (Source(run_id, StateRequest(step=step, confirm_private=True)),), measure)
    assert failure.value.code == "checkpoint_changed"


def test_replacement_between_selection_and_read_before_torch(fixture, monkeypatch):
    from modellab.inspect import checkpoint

    path = path_for(fixture)
    replacement = path.with_suffix(".copy")
    shutil.copyfile(path, replacement)
    read = checkpoint._bytes

    def replace(*args):
        replacement.replace(path)
        return read(*args)

    monkeypatch.setattr(checkpoint, "_bytes", replace)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("decoded a replaced file"))
    error(read_fixture(fixture), 409, "checkpoint_changed")


def test_links_and_wrong_local_files_never_decode(fixture, monkeypatch):
    path = path_for(fixture)
    other = path.with_suffix(".copy")
    path.rename(other)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("decoded linked file"))
    path.symlink_to(other)
    error(read_fixture(fixture), 409, "checkpoint_unreadable")
    path.unlink()
    os.link(other, path)
    error(read_fixture(fixture), 409, "checkpoint_unreadable")


def test_inspection_preserves_interleaved_training_rng_and_live_adapter(fixture, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from modellab.inspect import checkpoint
    from modellab.training.loop import GLOBAL_RNG_LOCK

    lab, run_id = fixture
    cached = load_adapter(lab.data_dir, run_id, 0, "cpu")
    cached_weight = cached.model.tok_emb.weight
    before = cached_weight.detach().clone()
    mode = cached.model.training
    requires_grad = cached_weight.requires_grad
    schema_started, continue_read = threading.Event(), threading.Event()
    build = checkpoint.GPT

    def build_schema(*args):
        schema_started.set()
        assert continue_read.wait(5)
        schema = build(*args)
        assert all(p.device.type == "meta" for p in schema.parameters())
        return schema

    monkeypatch.setattr(checkpoint, "GPT", build_schema)
    original = torch.random.get_rng_state()
    expected = torch.Generator().set_state(original)
    with torch.random.fork_rng(devices=[]), ThreadPoolExecutor(max_workers=1) as pool:
        first = torch.rand(19, generator=expected)
        second = torch.rand(19, generator=expected)
        pending = pool.submit(read_fixture, fixture)
        try:
            assert schema_started.wait(5)
            with GLOBAL_RNG_LOCK:
                assert torch.equal(torch.rand(19), first)
            error(read_fixture(fixture), 409, "model_state_busy")
        finally:
            continue_read.set()
        assert pending.result(timeout=5).status_code == 200
        with GLOBAL_RNG_LOCK:
            assert torch.equal(torch.rand(19), second)
    assert torch.equal(torch.random.get_rng_state(), original)
    assert cached is load_adapter(lab.data_dir, run_id, 0, "cpu")
    assert cached.model.training == mode and cached_weight.requires_grad == requires_grad
    assert torch.equal(cached_weight, before)


@pytest.mark.parametrize("layout", ["expanded", "view", "unsupported_dtype"])
def test_native_storage_and_tensor_layout_checked_before_torch(fixture, monkeypatch, layout):
    saved = payload(fixture)
    if layout == "expanded":
        tensor = torch.ones(1).expand(4, 4)
    elif layout == "view":
        tensor = torch.ones(32)[2:6]
    else:
        tensor = torch.ones(4, dtype=torch.int64)
    saved["extra_record"] = tensor
    torch.save(saved, path_for(fixture))
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("decoded an unsupported saved structure"))
    error(read_fixture(fixture), 409, "checkpoint_unreadable")


def test_pair_pins_both_sizes_before_opening_first_model(fixture, monkeypatch):
    from modellab.inspect import checkpoint
    from modellab.errors import LabError

    lab, run_id = fixture
    selected = tuple(checkpoint.Source(run_id, checkpoint.StateRequest(step=i, confirm_private=True)) for i in (0, 24))
    with path_for(fixture, 24).open("r+b") as stream:
        stream.truncate(checkpoint.decode.MAX_FILE_BYTES + 1)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("decoded the first model without pair preflight"))
    with pytest.raises(LabError) as failure:
        checkpoint.observe(lab.data_dir, selected, lambda v: v.manifest)
    assert failure.value.code == "checkpoint_too_large"


def test_explicit_revision_after_incompatible_replacement_gives_stale_error(fixture):
    expected = read_fixture(fixture).json()["revision"]
    path_for(fixture).write_bytes(b"damaged saved bytes")
    error(read_fixture(fixture, expected_revision=expected), 409, "checkpoint_changed")


def test_saved_bpe_identity_without_mutable_catalogue(bpe_files, tmp_path):
    from modellab.inspect.checkpoint import Source, StateRequest, observe

    source, run_id = bpe_files
    copy = tmp_path / "frozen-bpe"
    shutil.copytree(source / "runs", copy / "runs")
    saved = torch.load(RunStore(copy).checkpoint_path(run_id, 5), map_location="cpu", weights_only=True)
    selected = (Source(run_id, StateRequest(step=5)),)
    (view, cells), = observe(copy, selected, lambda v: (
        v.manifest, v.parameter_window("tok_emb.weight", 0, 3)))
    assert view.tokeniser.type == "bpe" and view.architecture.vocab_size == 300
    assert view.tokeniser.sha256 == hashlib.sha256(saved["tokeniser_bytes"]).hexdigest()
    assert cells == tuple(saved["model"]["tok_emb.weight"][0, :3].tolist())
    assert view.revision == revision(load_adapter(copy, run_id, 5, "cpu"))


def test_request_bytes_and_private_errors_receive_no_store(fixture):
    lab, run_id = fixture
    denied = manifest(lab, run_id, step=0)
    assert denied.headers.get("Cache-Control") == "no-store"
    response = lab.client.post(f"/api/runs/{run_id}/model-state", content=b" " * 2048 + b'{"step":0}',
                               headers={"Content-Type": "application/json"})
    error(response, 413, "model_state_request_too_large")
    assert response.headers.get("Cache-Control") == "no-store"


def test_two_run_pair_checks_consent_for_each_before_read(fixture, bpe_files, monkeypatch):
    from modellab.errors import LabError
    from modellab.inspect.checkpoint import Source, StateRequest, observe

    lab, private_id = fixture
    bpe_root, public_id = bpe_files
    shutil.copytree(bpe_root / "runs" / public_id, lab.data_dir / "runs" / public_id)
    public = Source(public_id, StateRequest(step=5))
    with monkeypatch.context() as patch:
        patch.setattr(torch, "load", lambda *a, **k: pytest.fail("read before checking both runs"))
        with pytest.raises(LabError) as failure:
            observe(lab.data_dir, (public, Source(private_id, StateRequest(step=0))), lambda v: v.manifest)
        assert failure.value.code == "private_training_data"
    pair = (public, Source(private_id, StateRequest(step=0, confirm_private=True)))
    result = observe(lab.data_dir, pair, lambda v: (v.manifest.run_id, v.parameter_window("tok_emb.weight", 0, 1)))
    assert [i[0] for i in result] == [public_id, private_id]
    assert result[0][1] != result[1][1]


@pytest.mark.parametrize("field", ["optimiser", "batch_rng"])
def test_full_format_requires_saved_optimiser_groups_and_generator_state(fixture, field):
    saved = payload(fixture)
    saved[field] = {} if field == "optimiser" else torch.ones(3)
    torch.save(saved, path_for(fixture))
    error(read_fixture(fixture), 409, "checkpoint_unreadable")


@pytest.mark.parametrize("layout", ["leading", "trailing", "two_archives"])
def test_only_one_unambiguous_native_archive_before_cpu_decode(fixture, monkeypatch, layout):
    path = path_for(fixture)
    original = path.read_bytes()
    with path.open("wb") as stream:
        if layout == "leading":
            stream.write(b"ordinary file heading\n")
        stream.write(original)
        if layout == "trailing":
            stream.write(b"ordinary file footer\n")
        elif layout == "two_archives":
            stream.write(original)

    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unverified container reached native decoder"))
    error(read_fixture(fixture), 409, "checkpoint_unreadable")


def test_native_loader_receives_only_validated_republished_records(fixture, monkeypatch):
    import io
    import zipfile

    original = path_for(fixture).read_bytes()
    read = torch.load
    decoded = []

    def check(stream, *, weights_only, map_location):
        assert weights_only is True and map_location == "cpu"
        rebuilt = stream.read()
        assert rebuilt != original
        with zipfile.ZipFile(io.BytesIO(original)) as src, zipfile.ZipFile(io.BytesIO(rebuilt)) as dst:
            for name in dst.namelist():
                member = name.split("/", 1)[1]
                assert member in {"byteorder", "version", "data.pkl"} or member.startswith("data/")
                assert dst.read(name) == src.read("archive/" + member)
        decoded.append(True)
        return read(io.BytesIO(rebuilt), weights_only=True, map_location="cpu")

    monkeypatch.setattr(torch, "load", check)
    assert read_fixture(fixture).status_code == 200
    assert decoded == [True]


def test_later_arm_privacy_change_prevents_first_payload_byte(fixture, bpe_files, monkeypatch):
    from contextlib import contextmanager
    from modellab.errors import LabError
    from modellab.inspect import checkpoint

    lab, run_id = fixture
    bpe_root, other_id = bpe_files
    other = lab.data_dir / "runs" / other_id
    shutil.copytree(bpe_root / "runs" / other_id, other)
    real_descriptor = checkpoint._descriptor
    reads = []

    @contextmanager
    def watch(store, run, step):
        with real_descriptor(store, run, step) as stream:
            class ReadSpy:
                def fileno(self):
                    return stream.fileno()

                def read(self, size):
                    reads.append(run.id)
                    return stream.read(size)
            yield ReadSpy()

    def restrict_second_run(view):
        assert view.manifest.run_id == run_id
        config = other / "config.json"
        record = json.loads(config.read_text())
        record["config"]["trained_on"]["dataset_private"] = True
        config.write_text(json.dumps(record))

    monkeypatch.setattr(checkpoint, "_descriptor", watch)
    pair = (checkpoint.Source(run_id, checkpoint.StateRequest(step=0, confirm_private=True)),
            checkpoint.Source(other_id, checkpoint.StateRequest(step=5)))
    with pytest.raises(LabError) as failure:
        checkpoint.observe(lab.data_dir, pair, restrict_second_run)
    assert failure.value.code == "private_training_data"
    assert reads == [run_id]


def test_weight_inspection_does_not_advertise_training_restore(fixture):
    saved = payload(fixture)
    saved["batch_rng"] = torch.zeros(1, dtype=torch.uint8)
    torch.save(saved, path_for(fixture))
    res = read_fixture(fixture)
    assert res.status_code == 200, res.text
    assert res.json()["format"] == "checkpoint"
    assert "one_step" not in res.json()["capabilities"]


def test_pinned_oversized_source_is_unverifiable_before_read(fixture, monkeypatch):
    from modellab.inspect import checkpoint

    cap = path_for(fixture, 0).stat().st_size
    monkeypatch.setattr(checkpoint.decode, "MAX_FILE_BYTES", cap)
    previously_admitted = read_fixture(fixture).json()["revision"]
    chat_only = revision(load_adapter(fixture[0].data_dir, fixture[1], 24, "cpu"))
    larger = payload(fixture, 24)
    larger["step"] = 0
    torch.save(larger, path_for(fixture, 0))
    monkeypatch.setattr(checkpoint, "_bytes", lambda *a: pytest.fail("read oversize file"))
    for step, expected in ((0, previously_admitted), (24, chat_only)):
        error(read_fixture(fixture, step=step, expected_revision=expected), 409, "checkpoint_revision_unavailable")
        error(read_fixture(fixture, step=step), 413, "checkpoint_too_large")


def test_explicit_snapshot_keeps_its_revision_when_a_full_save_appears(fixture):
    lab, run_id = fixture
    store = RunStore(lab.data_dir)
    step = 12
    full = path_for(fixture, step)
    snapshot = store.snapshot_path(run_id, step)
    snapshot.parent.mkdir(exist_ok=True)
    saved = payload(fixture, step)
    for key in ("optimiser", "batch_rng", "cpu_rng", "training_rng"):
        saved.pop(key, None)
    torch.save(saved, snapshot)
    hidden_full = full.with_suffix(".original")
    full.rename(hidden_full)
    snapshot_view = read_fixture(fixture, step=step).json()
    assert snapshot_view["format"] == "snapshot"
    hidden_full.rename(full)

    qualified = read_fixture(fixture, step=step, format="snapshot", expected_revision=snapshot_view["revision"])
    assert qualified.status_code == 200, qualified.text
    assert qualified.json() == snapshot_view
    assert qualified.json()["file_bytes"] == snapshot.stat().st_size
    ordinary = read_fixture(fixture, step=step).json()
    assert ordinary["format"] == "checkpoint" and ordinary["revision"] != snapshot_view["revision"]
    error(read_fixture(fixture, step=step, expected_revision=snapshot_view["revision"]), 409, "checkpoint_changed")
    error(manifest(lab, run_id, step=step, format="snapshot"), 403, "private_training_data")
    snapshot.unlink()
    error(read_fixture(fixture, step=step, format="snapshot", expected_revision=snapshot_view["revision"]),
          409, "checkpoint_changed")
