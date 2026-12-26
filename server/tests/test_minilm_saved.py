"""Check the parent's commit-marker and bounded byte-copy boundaries without torch.load."""

import hashlib
import json

import pytest

from modellab.downloads.safefs import Folder
from modellab.embeddings.corpus import canonical
from modellab.errors import LabError
from modellab.training import minilm_input as inputs, minilm_saved as saved
from modellab.training.runs import RunStore
from test_retention_host import root as managed_root  # noqa: F401


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def checkpoint(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    store = RunStore(data)
    settings = inputs.minilm_settings({"pair_bundle_id": "pair_" + "a" * 64})
    preparation = inputs.MiniLMIdentity(
        run_id=inputs.PREPARATION_RUN, step=0, bundle_id=settings.pair_bundle_id, bundle_sha256="a" * 64,
        selection_sha256="b" * 64, prepared_sha256="c" * 64, base_id=inputs.BASE_ID,
        base_weights_sha256=inputs.BASE_WEIGHTS_SHA256, tokeniser_sha256=inputs.BASE_TOKENISER_SHA256,
        config_sha256=settings.training_config_sha256(),
    )
    inventory = "e" * 64
    train = inputs.SplitEvidence(families=1, passages=2, queries=1, judgements=2,
                                  inventory_sha256=inventory, evidence_sha256="6" * 64)
    empty = inputs.SplitEvidence(families=0, passages=0, queries=0, judgements=0,
                                  inventory_sha256="7" * 64, evidence_sha256="8" * 64)
    evidence = inputs.AdmissionEvidence(
        version=1, identity=preparation, private=False, corpus_id="cor_" + "9" * 64,
        corpus_label="Authored test notes", source_kind="authored", source_revision=None,
        judgements_sha256="f" * 64, split_evidence={"train": train, "validation": empty, "final": empty},
        counts=inputs.PreparedCounts(eligible_training_queries=1, retained_training_queries=1, training_passages=2,
                                    retained_training_passages=2, excluded_queries=0, excluded_passages=0,
                                    excluded_negative_edges=0),
        exclusions=inputs.PreparedExclusions(queries={}, passages={}, negative_edges={}),
    )
    run = store.create("minilm", {**settings.recorded(), inputs.INPUT_EVIDENCE: evidence.model_dump()})
    directory = store.root / run.id
    identity = evidence.identity_for(run.id, 0)
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    evaluation = {
        "version": 1, "step": 0,
        "recipe": {"version": 1, "metric": "cosine", "width": 384, "top_k": 3, "tie_break": "passage_id",
                   "inventory": "split_intersection", "tokeniser_sha256": inputs.BASE_TOKENISER_SHA256,
                   "reader_policy": "fp32-eager-rust-wordpiece-stretches-v1", "max_stretch_tokens": 256,
                   "max_utf16_units": 50_000},
        "splits": {"train": {
            "inventory_sha256": inventory, "examined_queries": 1, "known_answer_queries": 1,
            "judged_pairs": 2, "candidate_pairs": 2, "success_at_3": {"numerator": 1, "denominator": 1, "rate": 1.0},
            "encoding": {"unique_passages": 2, "queries": 1, "passage_stretches": 2, "passage_omitted_utf16_units": 0,
                         "passage_unknown_pieces": 0, "query_stretches": 1, "query_omitted_utf16_units": 0,
                         "query_unknown_pieces": 0, "invalid_passages": 0, "invalid_queries": 0},
            "queries": [{"query_id": "question-1", "query_version": 1, "inventory_sha256": inventory,
                         "inventory_count": 2, "judged_count": 2, "first_known_answer_rank": 1}],
        }},
    }
    raw = b"opaque bounded safetensors payload"
    (stage / "write-checkpoint.safetensors").write_bytes(raw)
    (stage / "evaluation.json").write_bytes(canonical(evaluation))
    result = {"checkpoint": {"identity": identity.model_dump(), "size": len(raw), "sha256": _digest(raw),
                             "evaluation_sha256": _digest(canonical(evaluation))}}
    return store, run, directory, identity, stage, result, raw


def test_original_file_is_streamed_and_visible_only_after_its_receipt(checkpoint):
    store, run, directory, identity, stage, result, raw = checkpoint
    assert saved.committed_steps(directory, [0]) == []
    receipt, observation = saved.publish_checkpoint(store, run, stage, identity, result)
    actual = store.checkpoint_path(run.id, 0)
    assert receipt.sha256 == _digest(raw) and actual.read_bytes() == raw
    assert observation["step"] == 0
    assert saved.committed_steps(directory, [0]) == [0]
    restored = stage / "read-checkpoint.safetensors"
    stamp = saved.stage_checkpoint(store, run, 0, restored, identity)
    assert restored.read_bytes() == raw and stamp.receipt == receipt
    saved.recheck_checkpoint(store, run, stamp)


def test_bad_reply_or_corrupted_evaluation_cannot_publish_a_step(checkpoint):
    store, run, directory, identity, stage, result, _ = checkpoint
    result["checkpoint"]["sha256"] = "d" * 64
    with pytest.raises(LabError) as mismatch:
        saved.publish_checkpoint(store, run, stage, identity, result)
    assert mismatch.value.code == "minilm_checkpoint"
    assert not store.checkpoint_path(run.id, 0).exists()
    assert saved.committed_steps(directory, [0]) == []


def test_replaced_path_is_refused_even_after_child_owns_a_staged_copy(checkpoint):
    store, run, directory, identity, stage, result, raw = checkpoint
    saved.publish_checkpoint(store, run, stage, identity, result)
    stamp = saved.stage_checkpoint(store, run, 0, stage / "read-checkpoint.safetensors", identity)
    actual = store.checkpoint_path(run.id, 0)
    replacement = actual.with_suffix(".other")
    replacement.write_bytes(raw)
    replacement.replace(actual)
    with pytest.raises(LabError) as mismatch:
        saved.recheck_checkpoint(store, run, stamp)
    assert mismatch.value.code == "minilm_checkpoint_changed"


def test_interruption_after_file_publication_preserves_pending_state(checkpoint, monkeypatch):
    store, run, directory, identity, stage, result, raw = checkpoint
    commit = saved._write_index

    def fail_after_path(folder, index):
        if index.pending is None:
            raise OSError("receipt could not reach disk")
        return commit(folder, index)

    monkeypatch.setattr(saved, "_write_index", fail_after_path)
    with pytest.raises(LabError):
        saved.publish_checkpoint(store, run, stage, identity, result)
    assert store.checkpoint_path(run.id, 0).read_bytes() == raw
    assert saved.committed_steps(directory, [0]) == []
    assert saved.latest_committed_step(directory) is None


def test_same_sized_replacement_between_publish_and_receipt_stays_uncommitted(checkpoint, monkeypatch):
    store, run, directory, identity, stage, result, raw = checkpoint
    save = store.save_step

    def replace_published(run_id, kind, step, writer, **kwargs):
        save(run_id, kind, step, writer, **kwargs)
        path = store.checkpoint_path(run_id, step)
        alternative = path.with_suffix(".other")
        alternative.write_bytes(b"x" * len(raw))
        alternative.replace(path)

    monkeypatch.setattr(store, "save_step", replace_published)
    with pytest.raises(LabError) as rejected:
        saved.publish_checkpoint(store, run, stage, identity, result)
    assert rejected.value.code == "minilm_checkpoint"
    assert saved.committed_steps(directory, [0]) == []


def test_uncommitted_owned_checkpoint_is_hidden_and_can_be_retried(checkpoint, monkeypatch):
    store, run, directory, identity, stage, result, _ = checkpoint
    write = saved._write_index

    def interrupt(folder, index):
        if not index.pending:
            raise OSError("did not commit")
        return write(folder, index)

    with monkeypatch.context() as guard:
        guard.setattr(saved, "_write_index", interrupt)
        with pytest.raises(LabError):
            saved.publish_checkpoint(store, run, stage, identity, result)
    assert store.get(run.id, measure=False).checkpoints == []
    saved.recover_pending_checkpoint(store, run)
    assert saved.pending_checkpoint(directory) is None
    assert not store.checkpoint_path(run.id, 0).exists()
    saved.publish_checkpoint(store, run, stage, identity, result)
    assert store.get(run.id, measure=False).checkpoints == [0]


@pytest.mark.parametrize("field, value", [
    ("encoding", {}),
    ("examined_queries", True),
    ("inventory_sha256", "0" * 64),
    ("success_at_3", {"numerator": 1, "denominator": 2, "rate": 0.5}),
])
def test_matching_digest_cannot_commit_invalid_evaluation(checkpoint, field, value):
    store, run, directory, identity, stage, result, _ = checkpoint
    path = stage / "evaluation.json"
    evaluation = json.loads(path.read_bytes())
    evaluation["splits"]["train"][field] = value
    raw = canonical(evaluation)
    path.write_bytes(raw)
    result["checkpoint"]["evaluation_sha256"] = _digest(raw)
    with pytest.raises(LabError) as refused:
        saved.publish_checkpoint(store, run, stage, identity, result)
    assert refused.value.code == "minilm_checkpoint"
    assert saved.pending_checkpoint(directory) is None
    assert saved.committed_steps(directory, [0]) == []
    assert not store.checkpoint_path(run.id, 0).exists()


def test_preserves_a_same_step_file_without_a_pending_receipt(checkpoint):
    store, run, directory, identity, stage, result, _ = checkpoint
    path = store.checkpoint_path(run.id, 0)
    foreign = b"An independent authored checkpoint"
    path.write_bytes(foreign)
    with pytest.raises(LabError) as refused:
        saved.publish_checkpoint(store, run, stage, identity, result)
    assert refused.value.code == "minilm_checkpoint"
    assert path.read_bytes() == foreign
    assert saved.pending_checkpoint(directory) is None
    assert saved.committed_steps(directory, [0]) == []


def test_exclusive_publication_preserves_a_path_that_appears_after_pending(checkpoint, monkeypatch):
    store, run, directory, identity, stage, result, _ = checkpoint
    path = store.checkpoint_path(run.id, 0)
    original = store.save_step
    foreign = b"A checkpoint owned by a competing operation"

    def conflicting_save(*args, **kwargs):
        assert saved.pending_checkpoint(directory) is not None
        path.write_bytes(foreign)
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "save_step", conflicting_save)
    with pytest.raises(LabError):
        saved.publish_checkpoint(store, run, stage, identity, result)
    assert path.read_bytes() == foreign
    assert saved.committed_steps(directory, [0]) == []
    with pytest.raises(LabError):
        saved.recover_pending_checkpoint(store, run)
    assert path.read_bytes() == foreign


def test_never_commits_when_the_checkpoint_directory_sync_fails(checkpoint, monkeypatch):
    store, run, directory, identity, stage, result, raw = checkpoint
    path = store.checkpoint_path(run.id, 0)
    original = Folder.fsync

    def interrupt(folder, *args, **kwargs):
        if folder.path == path.parent:
            raise OSError("the checkpoint directory could not reach disk")
        return original(folder, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(Folder, "fsync", interrupt)
        with pytest.raises(LabError):
            saved.publish_checkpoint(store, run, stage, identity, result)
    assert path.read_bytes() == raw
    assert saved.pending_checkpoint(directory) is not None
    assert saved.committed_steps(directory, [0]) == []
    saved.recover_pending_checkpoint(store, run)
    saved.publish_checkpoint(store, run, stage, identity, result)
    assert store.get(run.id, measure=False).checkpoints == [0]


@pytest.mark.parametrize("reader_mode", ["external", "host"])
def test_managed_lookup_reads_receipts_from_the_held_run_folder(checkpoint, managed_root, monkeypatch, reader_mode):
    import shutil

    from modellab.catalogue import admission as catalogue_admission, owner as catalogue_owner, runtime as catalogue_runtime

    _, run, original_run, identity, stage, result, _ = checkpoint
    data = managed_root
    store = RunStore(data)
    directory = store.root / run.id
    shutil.copytree(original_run, directory)
    saved.publish_checkpoint(store, run, stage, identity, result)
    moved = data.with_name("held-original")
    replacement = data.with_name("busy-replacement")
    foreign_run = replacement / "runs" / run.id
    shutil.copytree(directory, foreign_run)
    (foreign_run / "minilm-checkpoints.json").unlink()
    catalogue_admission.enrol(replacement)
    committed_steps = saved.committed_steps
    switched = False

    def during_receipt_lookup(*args, **kwargs):
        nonlocal switched
        switched = True
        data.rename(moved)
        replacement.rename(data)
        try:
            return committed_steps(*args, **kwargs)
        finally:
            data.rename(replacement)
            moved.rename(data)

    monkeypatch.setattr(saved, "committed_steps", during_receipt_lookup)
    host = catalogue_owner.elect(data) if reader_mode == "host" else None
    try:
        scope = host.active() if host is not None else catalogue_runtime.external_read(data)
        with catalogue_admission.owner(replacement) as owner, owner.exclusive(), scope:
            selected = store.get_for_inspection(run.id)
    finally:
        if host is not None:
            host.close()
    assert switched
    assert selected.checkpoints == selected.steps_available == [0]


def test_exclusive_local_publication_writes_through_the_open_directory(checkpoint, managed_root, monkeypatch):
    import shutil

    from modellab.catalogue import admission as catalogue_admission, owner as catalogue_owner

    _, run, original_run, identity, stage, result, raw = checkpoint
    data = managed_root
    store = RunStore(data)
    directory = store.root / run.id
    shutil.copytree(original_run, directory)
    moved = data.with_name("held-original")
    replacement = data.with_name("busy-replacement")
    foreign_run = replacement / "runs" / run.id
    shutil.copytree(directory, foreign_run)
    catalogue_admission.enrol(replacement)
    original = store.save_step
    switched = False

    def while_publishing(run_id, kind, step, writer, **kwargs):
        def changed_name(target):
            nonlocal switched
            switched = True
            data.rename(moved)
            replacement.rename(data)
            try:
                return writer(target)
            finally:
                data.rename(replacement)
                moved.rename(data)

        return original(run_id, kind, step, changed_name, **kwargs)

    monkeypatch.setattr(store, "save_step", while_publishing)
    host = catalogue_owner.elect(data)
    assert host is not None
    try:
        with host.active(), catalogue_admission.owner(replacement) as owner, owner.exclusive():
            saved.publish_checkpoint(store, run, stage, identity, result)
    finally:
        host.close()
    assert switched
    assert store.checkpoint_path(run.id, 0).read_bytes() == raw
    assert list((foreign_run / "checkpoints").iterdir()) == []
    assert not (foreign_run / "minilm-checkpoints.json").exists()
