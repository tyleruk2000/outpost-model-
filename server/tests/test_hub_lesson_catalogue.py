"""The Hub lesson's pinned manifest and its passive status route (lab-5rj.4, plan task 1)."""

import copy
import hashlib
import json
import logging
import socket
import subprocess

import pytest

from modellab.config import REPO_ROOT
from modellab.datasets import fetch
from modellab.hub_lesson import catalogue
from modellab.hub_lesson.catalogue import CLIPSEG, SAM3

# The values the plan's Global Constraints give, measured from the tagged files on
# 20 December 2026; the manifest must agree with them and the files with both.
EXCERPTS = {
    CLIPSEG: ("v4.57.6", "src/transformers/models/clipseg/modeling_clipseg.py", 1251, 1269,
              "examples/hub_models/pinned/clipseg_forward_example_v4.57.6.txt", 806,
              "9237320825b6ca010dcddfa65626e7cbad5f921ce8a053cdaa2ac471c5b833fd"),
    SAM3: ("v5.0.0", "docs/source/en/model_doc/sam3.md", 45, 77,
           "examples/hub_models/pinned/sam3_text_prompt_example_v5.0.0.txt", 1121,
           "c7a0b279be9a8fa5fd66d09fe74c9f38bf976fd266b7b1b02b4b86d2a19a4eb5"),
}


@pytest.fixture
def manifest():
    return catalogue.load_manifest()


def test_manifest_matches_the_recorded_clipseg_files(manifest):
    clipseg = manifest.models[CLIPSEG]
    assert clipseg.repository == CLIPSEG
    assert clipseg.revision == "999e0328d9e10b484360c477313983f9afdd7050"
    assert clipseg.gated is False and clipseg.runs_in_lab is True and clipseg.reason_not_run is None
    assert (clipseg.licence, clipseg.task_tag, clipseg.library) == ("Apache-2.0", "image-segmentation", "transformers")
    names = [f.name for f in clipseg.files]
    assert names == ["model.safetensors", "config.json", "preprocessor_config.json", "tokenizer_config.json",
                     "special_tokens_map.json", "vocab.json", "merges.txt", "README.md"]
    assert "pytorch_model.bin" not in names
    assert sum(f.bytes for f in clipseg.files) == clipseg.total_bytes == 604_641_231
    weights = clipseg.files[0]
    assert weights.bytes == 603_049_496
    assert weights.sha256 == "d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55"
    assert (weights.upstream_algorithm, weights.upstream_digest) == ("sha256", weights.sha256)
    assert all(f.upstream_algorithm == "git" and len(f.upstream_digest) == 40 for f in clipseg.files[1:])


def test_sam3_is_recorded_as_gated_and_not_run(manifest):
    sam3 = manifest.models[SAM3]
    assert sam3.gated == "manual"
    assert sam3.runs_in_lab is False and sam3.reason_not_run
    assert sam3.minimum_transformers == "5.0.0"
    assert sam3.task_tag == "mask-generation"
    assert sam3.revision == "3c879f39826c281e95690f02c7821c4de09afae7"
    # Nothing of SAM 3's is downloaded, so no file is pinned; the size is its weights'.
    assert sam3.files == () and sam3.total_bytes == 3_439_938_512


def test_sam3_card_headings_are_recorded(manifest):
    texts = [h.text for h in manifest.sam3_card_headings]
    assert texts[0] == "Basic Usage"
    assert "Text-Only Prompts" in texts and texts.count("Streaming Video Inference") == 2
    assert all(2 <= h.level <= 5 for h in manifest.sam3_card_headings)
    assert manifest.sam3_card_recorded_on == "2026-12-21"


@pytest.mark.parametrize("repository", [CLIPSEG, SAM3])
def test_pinned_excerpts_match_recorded_hashes(manifest, repository):
    tag, path, first, last, local, size, digest = EXCERPTS[repository]
    excerpt = manifest.examples[repository]
    assert (excerpt.tag, excerpt.path, excerpt.first_line, excerpt.last_line) == (tag, path, first, last)
    assert (excerpt.local_path, excerpt.bytes, excerpt.sha256) == (local, size, digest)
    data = (REPO_ROOT / local).read_bytes()
    assert len(data) == size
    assert hashlib.sha256(data).hexdigest() == digest
    assert data.endswith(b"\n") and not data.endswith(b"\n\n") and b"\r" not in data
    assert data.count(b"\n") == last - first + 1


def test_picture_licence_is_recorded(manifest):
    picture = manifest.picture
    assert picture.url == "http://images.cocodataset.org/val2017/000000039769.jpg"
    assert picture.bytes == 173_131
    assert picture.sha256 == "dea9e7ef97386345f7cff32f9055da4982da5471c48d575146c796ab4563b04e"
    assert (picture.title, picture.author) == ("Cats and remote controllers", "DocChewbacca")
    assert picture.licence == "CC BY-SA 2.0"
    assert picture.licence_url == "https://creativecommons.org/licenses/by-sa/2.0/"
    assert picture.source_page == "https://www.flickr.com/photo.gne?id=210383891"


def test_tour_marks_what_the_lab_runs(manifest):
    rows = {row.repository: row for row in manifest.tour}
    assert rows[CLIPSEG].in_lab is True and rows[SAM3].in_lab is False
    assert rows["openai/whisper-tiny"].in_lab is False
    assert all(len(row.revision_prefix) == 8 for row in manifest.tour)


def _raw():
    return json.loads(catalogue.MANIFEST_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("change", [
    lambda m: m.update(extra=1),
    lambda m: m["models"][CLIPSEG].update(extra=1),
    lambda m: m["models"][CLIPSEG]["files"][0].update(sha256="d00ca85d"),
    lambda m: m["models"][CLIPSEG]["files"][0].update(sha256="Z" * 64),
    lambda m: m["models"][CLIPSEG].update(total_bytes=1),
    lambda m: m["examples"][SAM3].update(sha256="0" * 63),
    lambda m: m["picture"].pop("licence"),
    # A name is published as a file in the lab's folder: a plain name, never the receipt's.
    lambda m: m["models"][CLIPSEG]["files"][1].update(name=".."),
    lambda m: m["models"][CLIPSEG]["files"][1].update(name=".config.json"),
    lambda m: m["models"][CLIPSEG]["files"][1].update(name="receipt.json"),
    lambda m: m["models"][CLIPSEG]["files"][1].update(name="config\\json"),
    lambda m: m["models"][CLIPSEG]["files"][1].update(name="config.json\n"),
    lambda m: m["models"][CLIPSEG]["files"].append(
        {"name": "pytorch_model.bin", "bytes": 1, "sha256": "0" * 64, "upstream_algorithm": "sha256",
         "upstream_digest": "0" * 64}),
])
def test_loader_refuses_a_malformed_manifest(tmp_path, change):
    raw = copy.deepcopy(_raw())
    change(raw)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        catalogue.load_manifest(path)


def _refuse(*args, **kwargs):
    raise AssertionError("the status route must start nothing and connect to nothing")


def test_status_starts_nothing(lab, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", _refuse)
    monkeypatch.setattr(fetch, "fetch", _refuse)
    monkeypatch.setattr(fetch, "open_stream", _refuse)
    before = sorted(p.relative_to(lab.data_dir) for p in lab.data_dir.rglob("*"))
    response = lab.client.get("/api/hub-lesson")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_files"] == "absent" and body["picture"] == "absent"
    assert body["latest_run"] is None
    assert body["recorded_on"] == "2026-12-20"
    assert set(body["models"]) == {CLIPSEG, SAM3}
    assert body["models"][CLIPSEG]["total_bytes"] == 604_641_231
    assert body["models"][SAM3]["gated"] == "manual"
    assert body["example_picture"]["licence"] == "CC BY-SA 2.0"
    assert body["examples"][CLIPSEG]["local_path"].endswith(".txt")
    assert body["sam3_card"]["headings"][0] == {"level": 3, "text": "Basic Usage"}
    assert isinstance(body["sandbox"], bool) and isinstance(body["tour"], list)
    assert sorted(p.relative_to(lab.data_dir) for p in lab.data_dir.rglob("*")) == before


def test_status_needs_no_network(lab, monkeypatch):
    for name in ("create_connection", "getaddrinfo"):
        monkeypatch.setattr(socket, name, _refuse)
    monkeypatch.setattr(socket.socket, "connect", _refuse)
    response = lab.client.get("/api/hub-lesson")
    assert response.status_code == 200, response.text


def test_status_reports_whether_the_environment_is_installed(lab, monkeypatch, tmp_path):
    python = tmp_path / "bin" / "python"
    monkeypatch.setenv("MODELLAB_HUB_MODELS_PYTHON", str(python))
    assert lab.client.get("/api/hub-lesson").json()["environment"] == {"present": False, "absolute": True, "python": str(python)}
    python.parent.mkdir()
    python.write_bytes(b"")
    assert lab.client.get("/api/hub-lesson").json()["environment"] == {"present": True, "absolute": True, "python": str(python)}


def test_a_relative_environment_path_is_not_present(lab, monkeypatch, tmp_path):
    """A relative `MODELLAB_HUB_MODELS_PYTHON` would be read from the model process's own
    folder, where it is not, and the process would crash: the status says it is not a full
    path rather than calling it installed, even when the file is there from here."""
    python = tmp_path / "bin" / "python"
    python.parent.mkdir()
    python.write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODELLAB_HUB_MODELS_PYTHON", "bin/python")
    assert lab.client.get("/api/hub-lesson").json()["environment"] == {"present": False, "absolute": False, "python": "bin/python"}


def test_status_gives_the_folders_step_4_needs(lab):
    """Step 4's commands need the lab's folder, the model folder and the example picture
    on this computer; the status sends them (a `stat`-free string each), so the page can
    fill the commands' placeholders."""
    paths = lab.client.get("/api/hub-lesson").json()["paths"]
    data = lab.data_dir.resolve()
    assert paths == {
        "lab_folder": str(REPO_ROOT),
        "model_folder": str(data / "hub-models" / "clipseg-rd64-refined-999e0328"),
        "example_picture": str(data / "hub-models" / "examples" / "coco-000000039769.jpg"),
    }


def test_the_folders_go_in_no_event_or_log(lab, caplog):
    """A path on the person's computer may be shown to them, but never logged or broadcast."""
    events: list = []
    lab.app.state.bus.listen(events.append)
    with caplog.at_level(logging.DEBUG):
        paths = lab.client.get("/api/hub-lesson").json()["paths"]
    said = caplog.text + json.dumps(events, default=str)
    for path in paths.values():
        assert path not in said


def test_status_reports_the_sandbox_from_the_file(lab, monkeypatch):
    monkeypatch.setattr(catalogue, "SANDBOX_EXEC", REPO_ROOT / "no-such-sandbox-exec")
    assert lab.client.get("/api/hub-lesson").json()["sandbox"] is False
