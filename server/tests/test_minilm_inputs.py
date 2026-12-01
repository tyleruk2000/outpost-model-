"""Verified corpus evidence exported through the standalone preparation command."""

import json
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from modellab.downloads.safefs import Folder, UnsafeFile
from modellab.embeddings import store
from modellab.embeddings.authored import authored_bundle
from modellab.embeddings.corpus import Evidence, Extraction, Query, attach, canonical, inventory_digest, settings_from, sha
from modellab.errors import LabError


def _revision(base, queries, judgements):
    return attach(settings_from(base.header), base.header.label, True, base.corpus_id,
                  base.families, base.sources, base.passages, base.near_matches, queries, judgements)


def _prepare(data, *args):
    from importlib.util import module_from_spec, spec_from_file_location
    prepare_file = Path(__file__).resolve().parents[2] / "examples" / "embeddings" / "prepare.py"
    spec = spec_from_file_location("embedding_prepare_example", prepare_file)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._dispatch(module._parser().parse_args(["--data-dir", str(data), *map(str, args)]))


def test_projection_uses_exact_canonical_candidates():
    from modellab.embeddings.minilm_inputs import project_minilm_input

    base = authored_bundle()
    sources = {source.id: Path(source.path).stem for source in base.sources}
    ids = {sources[p.source_id]: p.id for p in base.passages}
    query_id = "prime-brine-pump"
    queries = [q.model_copy(update={"coverage": "partial", "version": 2}) if q.id == query_id else q
               for q in base.queries]
    weak = Evidence(kind="weak_heading", label="Unreviewed match")
    labels = []
    for grade in base.judgements:
        if grade.query_id != query_id:
            labels.append(grade)
        elif grade.passage_id != ids["hinge"]:
            updates = {"query_version": 2}
            if grade.passage_id == ids["queue"]:
                updates["source"] = weak
            if grade.passage_id == ids["checklist"]:
                updates["grade"] = 2
            labels.append(grade.model_copy(update=updates))
    bundle = _revision(base, queries, labels)
    raw, encoded = project_minilm_input(bundle)
    selection = json.loads(encoded)
    actual = next(q for q in selection["training"]["queries"] if q["id"] == query_id)
    assert actual == {
        "id": query_id, "version": 2, "text": "How do I fill and prime the brine pump before powering it?",
        "positive_ids": sorted([ids["primer"], ids["checklist"]]),
        "negative_ids": sorted([ids["reset"], ids["frost"]]),
    }
    assert ids["queue"] in {p["id"] for p in selection["training"]["passages"]}
    assert ids["hinge"] in {p["id"] for p in selection["training"]["passages"]}
    evaluation = next(q for q in selection["evaluation"]["queries"] if q["id"] == query_id)
    assert evaluation["grades"][ids["queue"]] == 0
    assert evaluation["grades"][ids["rinse"]] == 1
    assert ids["hinge"] in evaluation["inventory_ids"] and ids["hinge"] not in evaluation["grades"]
    assert ids["register"] not in evaluation["inventory_ids"]
    assert selection["bundle_sha256"] == sha(raw)
    assert raw == store.canonical_jsonl(bundle) and encoded == canonical(selection)


def test_projection_keeps_validation_separate_and_never_projects_final():
    from modellab.embeddings.minilm_inputs import project_minilm_input
    from modellab.training.embedding_input import prepare_frozen_embedding_inputs

    base = authored_bundle()
    query_id = "chart-jam-warning"
    queries = [q.model_copy(update={"coverage": "unknown", "version": 2, "answer_status": "undetermined",
                                    "answer_source": None}) if q.id == query_id else q for q in base.queries]
    labels = [grade for grade in base.judgements if grade.query_id != query_id]
    bundle = _revision(base, queries, labels)
    raw, encoded = project_minilm_input(bundle)
    selection = json.loads(encoded)
    assert set(selection) == {
        "format", "version", "bundle_id", "corpus_id", "bundle_sha256", "private",
        "source_kind", "source_revision", "judgements_sha256", "splits", "training", "evaluation",
    }
    assert selection["format"] == "modellab-minilm-input" and selection["version"] == 1
    assert selection["bundle_id"] == bundle.bundle_id and selection["corpus_id"] == bundle.corpus_id
    assert selection["private"] is True and selection["source_revision"] == "authored-1"
    scratch = prepare_frozen_embedding_inputs(bundle).evidence
    assert selection["splits"] == scratch["splits"]
    assert selection["judgements_sha256"] == scratch["judgements_sha256"]
    training = selection["training"]
    evaluation = selection["evaluation"]
    assert [q["id"] for q in training["queries"]] == [
        "latch-roof-vent", "prime-brine-pump", "replay-observations",
    ]
    assert [(q["id"], q["split"]) for q in evaluation["queries"]] == [
        ("align-noon-shadow", "validation"), ("chart-jam-warning", "validation"),
        ("latch-roof-vent", "train"), ("prime-brine-pump", "train"),
        ("replay-observations", "train"), ("stow-damp-slips", "validation"),
    ]
    unknown = next(q for q in evaluation["queries"] if q["id"] == query_id)
    assert unknown["answer_status"] == "undetermined" and unknown["grades"] == {}
    assert len(unknown["inventory_ids"]) == 4
    assert len(evaluation["passages"]) == 11 and len(training["passages"]) == 7
    assert b"mark-wet-arrivals" in raw and b"mark-wet-arrivals" not in encoded
    assert json.loads(raw.partition(b"\n")[0])["licence_notice"] == base.header.licence_notice
    assert project_minilm_input(bundle) == (raw, encoded)


def test_core_export_with_empty_split_inventory_reopens_in_optional_reader(tmp_path):
    # An all-corpus question is valid even when its own split has no extracted passages.
    parent = tmp_path.resolve()
    data = parent / "data"
    train = data / "docs" / "train" / "workshop"
    validation = data / "docs" / "validation" / "reserve"
    for source in (train, validation):
        source.mkdir(parents=True)
    (train / "notes.md").write_text("Store the copper tools inside the marked cabinet.", encoding="utf-8")
    (validation / "notes.md").write_text("<!-- Only a comment. -->\n", encoding="utf-8")
    root = train.parent.parent
    base = store.prepare(data, "local", Extraction(), root=str(root))
    assert [passage.split for passage in base.passages] == ["train"]
    query = Query(id="reserve-check", version=1, corpus_id=base.corpus_id, family_id="reserve",
                  split="validation", text="Which papers belong to the reserve cabin?", inventory="all",
                  inventory_sha256=inventory_digest([base.passages[0].id]), coverage="unknown",
                  answer_status="undetermined", answer_source=None, use="evaluation")
    bundle = store.publish(data, _revision(base, [query], []))
    projection = parent / "projection"
    receipt = _prepare(data, "minilm-input", bundle.bundle_id, projection, "--confirm-private")
    assert receipt["evaluation_queries"] == 1 and receipt["evaluation_passages"] == 0
    optional = Path(__file__).resolve().parents[2] / "examples" / "embeddings" / "minilm"
    run = subprocess.run(
        [sys.executable, "-I", "-S", "-c",
         "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
         "from inputs import read_minilm_input; source = read_minilm_input(Path(sys.argv[2])); "
         "question, = source.evaluation_queries; "
         "print(question.id, question.split, question.inventory_ids, source.selection_sha256)",
         str(optional), str(projection)],
        capture_output=True, text=True, timeout=20,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == f"reserve-check validation () {receipt['selection_sha256']}"


def test_terminal_export_is_private_and_exclusive(tmp_path):
    base = authored_bundle()
    bundle = _revision(base, base.queries, base.judgements)
    data = tmp_path / "data"
    store.publish(data, bundle)
    output = tmp_path.resolve() / "projection"
    script = Path(__file__).resolve().parents[2] / "examples" / "embeddings" / "prepare.py"
    argv = [sys.executable, str(script), "--data-dir", str(data), "minilm-input", bundle.bundle_id, str(output)]
    refused = subprocess.run(argv, capture_output=True, text=True, timeout=40)
    assert refused.returncode == 1 and "embedding_export_confirmation" in refused.stderr
    assert not output.exists()

    exported = subprocess.run([*argv, "--confirm-private"], capture_output=True, text=True, timeout=40)
    assert exported.returncode == 0, exported.stderr
    receipt = json.loads(exported.stdout)
    raw, selection = ((output / name).read_bytes() for name in ("bundle.jsonl", "selection.json"))
    assert receipt["bundle_id"] == bundle.bundle_id
    assert receipt["bundle_sha256"] == sha(raw)
    assert receipt["selection_sha256"] == sha(selection)
    assert receipt["training_queries"] == 3 and receipt["evaluation_queries"] == 6
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert {stat.S_IMODE((output / name).stat().st_mode) for name in ("bundle.jsonl", "selection.json")} == {0o600}
    with pytest.raises(FileExistsError):
        _prepare(data, "minilm-input", bundle.bundle_id, output, "--confirm-private")
    assert (output / "bundle.jsonl").read_bytes() == raw
    assert (output / "selection.json").read_bytes() == selection


def test_terminal_refuses_links_and_unverified_bundle(tmp_path):
    data = tmp_path / "data"
    bundle = store.publish(data, authored_bundle())
    parent = tmp_path.resolve()
    target = parent / "untouched"
    target.mkdir()
    link = parent / "link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(FileExistsError):
        _prepare(data, "minilm-input", bundle.bundle_id, link)
    with pytest.raises(OSError):
        _prepare(data, "minilm-input", bundle.bundle_id, link / "projection")
    assert link.is_symlink() and not list(target.iterdir())
    saved = next((data / "embedding_corpora" / "bundles").glob("*.jsonl"))
    saved.write_bytes(saved.read_bytes().replace(b"BRINE-410", b"BRINE-999", 1))
    with pytest.raises(LabError):
        _prepare(data, "minilm-input", bundle.bundle_id, parent / "projection")
    assert not (parent / "projection").exists()


def test_terminal_refuses_a_replaced_publication_parent(tmp_path, monkeypatch):
    data = tmp_path / "data"
    bundle = store.publish(data, authored_bundle())
    parent = tmp_path.resolve() / "parent"
    parent.mkdir()
    moved = parent.with_name("moved")
    real_fsync = Folder.fsync

    def move_during_staging(folder, **kwargs):
        if folder.path.parent == parent and folder.path.name.startswith(".minilm-input-"):
            parent.rename(moved)
            parent.mkdir()
        return real_fsync(folder, **kwargs)

    monkeypatch.setattr(Folder, "fsync", move_during_staging)
    with pytest.raises(OSError, match="private staged or published copy may remain"):
        _prepare(data, "minilm-input", bundle.bundle_id, parent / "projection")
    assert not list(parent.iterdir())
    staging, = moved.glob(".minilm-input-*")
    assert stat.S_IMODE(staging.stat().st_mode) == 0o700
    assert (staging / "bundle.jsonl").read_bytes() == store.canonical_jsonl(bundle)


def test_terminal_preserves_private_copy_if_parent_moves_during_rename(tmp_path, monkeypatch):
    data = tmp_path / "data"
    bundle = store.publish(data, authored_bundle())
    parent = tmp_path.resolve() / "parent"
    parent.mkdir()
    moved = parent.with_name("moved")
    rename = Folder.rename_exclusive

    def move_during_publication(folder, source, destination, target):
        if folder.path == parent and target == "projection":
            parent.rename(moved)
            parent.mkdir()
        return rename(folder, source, destination, target)

    monkeypatch.setattr(Folder, "rename_exclusive", move_during_publication)
    with pytest.raises(OSError, match="private staged or published copy may remain"):
        _prepare(data, "minilm-input", bundle.bundle_id, parent / "projection")
    assert not list(parent.iterdir())
    assert stat.S_IMODE((moved / "projection").stat().st_mode) == 0o700
    assert (moved / "projection" / "bundle.jsonl").read_bytes() == store.canonical_jsonl(bundle)


def test_terminal_refuses_a_parent_move_during_final_payload_read(tmp_path, monkeypatch):
    data = tmp_path / "data"
    bundle = store.publish(data, authored_bundle())
    parent = tmp_path.resolve() / "parent"
    parent.mkdir()
    output = parent / "projection"
    moved = parent.with_name("moved")
    read = store.read_bounded

    def move_on_final_read(folder, name, limit):
        raw = read(folder, name, limit)
        if folder.path == output and name == "selection.json":
            parent.rename(moved)
            parent.mkdir()
        return raw

    monkeypatch.setattr(store, "read_bounded", move_on_final_read)
    with pytest.raises(OSError, match="private staged or published copy may remain"):
        _prepare(data, "minilm-input", bundle.bundle_id, output)
    assert not output.exists()
    assert (moved / output.name / "bundle.jsonl").read_bytes() == store.canonical_jsonl(bundle)


def test_failed_publication_preserves_competing_directory_contents(tmp_path, monkeypatch):
    data = tmp_path / "data"
    bundle = store.publish(data, authored_bundle())
    parent = tmp_path.resolve()
    output = parent / "projection"
    moved = parent / "original-projection"
    replacement = parent / "competing"
    replacement.mkdir()
    (replacement / "keep.txt").write_text("Preserve this independent file.", encoding="utf-8")
    lstat = Folder.lstat
    read = store.read_bounded
    failure = False

    def fail_final_read(folder, name, limit):
        nonlocal failure
        if folder.path == output and name == "selection.json":
            failure = True
            raise UnsafeFile("Test refusal of a changed published file.")
        return read(folder, name, limit)

    def replace_after_cleanup_lookup(folder, name):
        observed = lstat(folder, name)
        if failure and folder.path == parent and name == output.name and replacement.exists():
            output.rename(moved)
            replacement.rename(output)
        return observed

    monkeypatch.setattr(store, "read_bounded", fail_final_read)
    monkeypatch.setattr(Folder, "lstat", replace_after_cleanup_lookup)
    with pytest.raises(OSError, match="private staged or published copy may remain"):
        _prepare(data, "minilm-input", bundle.bundle_id, output)
    assert failure
    surviving_directory = replacement if replacement.exists() else output
    assert (surviving_directory / "keep.txt").read_text(encoding="utf-8") == "Preserve this independent file."
    original = moved if moved.exists() else output
    assert (original / "bundle.jsonl").read_bytes() == store.canonical_jsonl(bundle)


@pytest.mark.parametrize("alteration", ["changed_bytes", "linked_member", "extra_member"])
def test_terminal_refuses_altered_staging_files(tmp_path, monkeypatch, alteration):
    data = tmp_path / "data"
    bundle = store.publish(data, authored_bundle())
    parent = tmp_path.resolve() / "parent"
    parent.mkdir()
    real_fsync = Folder.fsync

    def alter_staging(folder, **kwargs):
        if folder.path.parent == parent and folder.path.name.startswith(".minilm-input-"):
            member = folder.path / "selection.json"
            if alteration == "changed_bytes":
                member.write_bytes(b"{}")
            elif alteration == "linked_member":
                member.unlink()
                member.symlink_to(data, target_is_directory=True)
            else:
                (folder.path / "extra.json").write_bytes(b"{}")
        return real_fsync(folder, **kwargs)

    monkeypatch.setattr(Folder, "fsync", alter_staging)
    with pytest.raises(OSError, match="private staged or published copy may remain"):
        _prepare(data, "minilm-input", bundle.bundle_id, parent / "projection")
    assert not (parent / "projection").exists()
    staging, = parent.glob(".minilm-input-*")
    assert stat.S_IMODE(staging.stat().st_mode) == 0o700
    assert (staging / "bundle.jsonl").read_bytes() == store.canonical_jsonl(bundle)
    if alteration == "changed_bytes":
        assert (staging / "selection.json").read_bytes() == b"{}"
    elif alteration == "linked_member":
        assert (staging / "selection.json").is_symlink()
    else:
        assert (staging / "extra.json").read_bytes() == b"{}"
