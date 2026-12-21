"""What GPT-2 preparation reads from a dataset of the ordinary split rule, pinned byte for byte.

`gpt2_preparation.py` is source-locked: recorded acceptances name its identity. These
digests were recorded on 21 December 2026 from the file as it was before it learnt to
read a Hub split kept a row a document (the row rule), so a change for the row rule
that alters what any ordinary dataset prepares to fails here.

Each dataset is staged (`stage_documents`), and two things are pinned: the bytes the
dataset child writes (`result.json`, every complete document and its positions) and the
receipt's payload, less what differs from one machine or run to the next (the dataset's
id, the identities and digests of its files on disk, the sources' fetch times). Those
left out are checked to be copied from the manifest unchanged.
"""

import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import pytest

from modellab.datasets import store
from modellab.datasets.sources import FolderSource, TextSource
from modellab.fine_tuning import gpt2_preparation as module

FIXTURE = Path(__file__).parent / "fixtures" / "hub_one_document_dataset"

NOTE = "The mast faces north east.\n\nThe radio sits on the shelf by the door, under the barometer."
CAFE = "Café au lait 🌙 at the harbour.\n\nLanterns swing over calm water, and the boats knock gently."
FILES = {
    "tides.txt": "High water is at six.\n\nLow water follows at noon, and the sand bar shows.\n",
    "logs/winds.md": "# Winds\n\nA westerly freshens by evening.\n\n\n\nGusts reach forty knots.",
    "short.txt": "Calm.",
}

# The dataset, then sha256 of result.json and of the payload less what varies (see above).
GOLDEN = {
    "pasted": ("4971be51a0c1d9896fbebd0483cb13e2d3166604125ab3bb86092fcc84a8fac9",
               "91b359538b61534344c4f6c3df38925f0b0b3d423634620e63138b8fa1d120cd"),
    "pasted_cleaned": ("9470143592865155b49dff88a1ae9abe9d1d29bc5c3a7c7154e4df507d86360e",
                       "756451201fee5ba7852146cef2c2860caa11c4e3f2b87c6b1ca5d61e365212f9"),
    "files": ("a1277f3aad086ad988ad230208a3efd53eae94c05e4e6a47e144165bf80dedb2",
              "024a6b6b32065a7141bdc9d19c6c396deecfa0cbf7eafbe5a349aa4ab0d34138"),
    "mixed": ("1381d2bb4cf4e8fa9e4e7cc99b37fc63b9ceccf942aa90b323354b273b8a2473",
              "455f9a39e14b84b4ee6f02debc4235029b15c7ecf1a12d44a5b17084bda1b1f1"),
    "hub_one_document": ("d0e00ee488ff0d1ffef9a37088033f39b4c41d0272a5e06b606c3f81669db97d",
                         "a80a03d3b3464b0aa3d51250ff64e7f5e55de18e7f01ffe081e94696c46aabff"),
}


@pytest.fixture
def child_bytes(monkeypatch, tmp_path):
    """Runs the dataset child's reader in this process and keeps the bytes it writes."""
    from modellab.datasets import builds

    written = []

    def read(fn, options, **kwargs):
        kwargs["check_stop"]()
        out = tmp_path / f"reader-{len(written)}"
        out.mkdir()
        fn([], out, lambda *a, **k: None, **options)
        raw = (out / "result.json").read_bytes()
        written.append(raw)
        kwargs["check_stop"]()
        return json.loads(raw)

    monkeypatch.setattr(builds, "read_split_in_child", read)
    return written


def _folder(tmp_path: Path) -> Path:
    folder = tmp_path / "folder"
    for name, text in FILES.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8", newline="")
    return folder


def _make(kind: str, data: Path, tmp_path: Path):
    if kind == "hub_one_document":
        manifest = json.loads((FIXTURE / "info.json").read_text(encoding="utf-8"))
        shutil.copytree(FIXTURE, data / "datasets" / manifest["id"])
        return store.get_dataset(data, manifest["id"])
    note = TextSource(type="text", title="Field notes", text=NOTE)
    cafe = TextSource(type="text", title="Café", text=CAFE)
    folder = FolderSource(type="folder", path=str(_folder(tmp_path)))
    sources, cleaning = {
        "pasted": ([note, cafe], None),
        "pasted_cleaned": ([note, cafe], [{"name": "whitespace"}, {"name": "min_length", "min_chars": 4}]),
        "files": ([folder], None),
        "mixed": ([note, folder, cafe], None),
    }[kind]
    info = store.create_dataset(data, kind, sources=sources, cleaning=cleaning)
    assert info.status == "ready", info.error
    return info


def _stable(payload: dict) -> dict:
    stable = json.loads(json.dumps(payload))
    for key in ("dataset_id", "metadata_sha256", "revision"):
        stable.pop(key)
    for key in ("file_identities", "data_files", "sources"):
        stable["source"].pop(key)
    return stable


@pytest.mark.parametrize("kind", list(GOLDEN))
def test_an_ordinary_dataset_prepares_exactly_as_it_always_did(tmp_path, child_bytes, kind):
    data = tmp_path / "data"
    info = _make(kind, data, tmp_path)
    with module.stage_documents(data, info.id, info.fingerprint, False, lambda: None) as receipt:
        payload = receipt.payload()
    assert payload["source"]["sources"] == info.sources and payload["source"]["data_files"] == info.data_files
    assert payload["dataset_id"] == info.id and payload["revision"] == module.digest(
        {k: v for k, v in payload.items() if k != "revision"})
    (raw,) = child_bytes
    assert json.loads(raw)["documents"] == payload["documents"]
    found = (hashlib.sha256(raw).hexdigest(), hashlib.sha256(module.canonical(_stable(payload))).hexdigest())
    assert found == GOLDEN[kind], (kind, found)


def test_the_golden_datasets_are_the_kinds_they_are_named_for(tmp_path, child_bytes):
    data = tmp_path / "data"
    kinds = {kind: _make(kind, data, tmp_path) for kind in GOLDEN}
    assert {kinds[k].sources[0]["type"] for k in ("pasted", "pasted_cleaned")} == {"text"}
    assert [s["type"] for s in kinds["mixed"].sources] == ["text", "folder", "text"]
    assert kinds["pasted_cleaned"].cleaning["steps"]
    assert [s["type"] for s in kinds["hub_one_document"].sources] == ["text", "hub"]
    assert all("hub_unit" not in info.split_rule for info in kinds.values())
    assert asdict(kinds["files"])["files"] and len(kinds["files"].files) == len(FILES)
