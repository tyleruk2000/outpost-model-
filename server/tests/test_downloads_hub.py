"""Starting a Hugging Face dataset split's download from the Downloads page (lab-52o, part 1).

The person names a dataset, a configuration and a split; the lab plans its Parquet
files (each file's size and the SHA-256 the Hub publishes, the licence, the total) and
starts nothing. Only a second request, naming the total the person saw, queues one
download per file in the existing download manager. Every request goes to the local
fixture Hub (`test_hub.hub_site`), never the internet.

A dataset made from the same split then reads those files where they are, instead of
fetching them again, but only a file whose recorded size and SHA-256 match what the
plan named, and only once its bytes are checked again.
"""

from test_hub import CONVERSION, DATASETS, _BYTES, downloads_api, fetched_files, hub_site, make, site, story, text_of  # noqa: F401
from test_datasets import wait_built
from shared_deletion import delete_item
import hashlib

import pytest

PLAN = "/api/downloads/hub/plan"
START = "/api/downloads/hub/start"
STORIES = {"dataset_id": "lab/stories", "config": "default", "split": "train"}


def files_of(split="train"):
    return [_BYTES[("lab/stories", split, index)] for index in range(len(DATASETS["lab/stories"]["files"][split]))]


def test_a_plan_shows_licence_files_and_total_and_starts_nothing(lab, site, downloads_api):
    reply = lab.client.post(PLAN, json=STORIES)
    assert reply.status_code == 200, reply.text
    plan = reply.json()
    contents = files_of()
    assert plan["dataset_id"] == "lab/stories" and plan["licence"] == "mit" and plan["revision"] == CONVERSION
    assert plan["url"].endswith("/datasets/lab/stories")
    assert [f["bytes"] for f in plan["files"]] == [len(c) for c in contents]
    assert [f["sha256"] for f in plan["files"]] == [hashlib.sha256(c).hexdigest() for c in contents]
    assert plan["total_bytes"] == sum(len(c) for c in contents) and plan["fits"] is True
    assert not [p for p in site.requests if p.startswith("/storage/")]
    assert downloads_api.lists()["in_progress"] == []


def test_start_queues_one_checked_download_per_file_once_the_total_is_confirmed(lab, site, downloads_api):
    plan = lab.client.post(PLAN, json=STORIES).json()
    refused = lab.client.post(START, json={**STORIES, "confirm_total_bytes": plan["total_bytes"] + 1})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "hub_plan_changed"
    started = lab.client.post(START, json={**STORIES, "confirm_total_bytes": plan["total_bytes"]})
    assert started.status_code == 200, started.text
    queued = started.json()["downloads"]
    assert [d["expected_bytes"] if "expected_bytes" in d else d["total_bytes"] for d in queued] == [f["bytes"] for f in plan["files"]]
    for download, file in zip(queued, plan["files"], strict=True):
        detail = downloads_api.wait(download["id"], lambda: False)
        assert detail.size == file["bytes"]
        record = downloads_api.detail(download["id"])
        assert record["integrity"]["verified"] is True and record["integrity"]["sha256_expected"] == file["sha256"]
        purpose = downloads_api._records[download["id"]]["purpose"]
        assert purpose["kind"] == "hub_split" and purpose["hub_dataset_id"] == "lab/stories"


def test_a_gated_dataset_is_refused_before_any_file_is_listed(lab, site, downloads_api):
    refused = lab.client.post(PLAN, json={**STORIES, "dataset_id": "lab/gated"})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "hub_gated"
    assert not [p for p in site.requests if "parquet" in p]


def test_an_unknown_split_is_named_and_a_bad_name_refused_before_any_request(lab, site, downloads_api):
    unknown = lab.client.post(PLAN, json={**STORIES, "split": "nope"})
    assert unknown.status_code == 404, unknown.text
    site.requests.clear()
    bad = lab.client.post(PLAN, json={**STORIES, "dataset_id": "../etc"})
    assert bad.status_code in (400, 422) and site.requests == []


# ---------------------------------------------------------------- Datasets reads these files


def _downloaded(lab, downloads_api, split="train"):
    """Plan and start the split's downloads from the Downloads page, and wait for each."""
    body = {**STORIES, "split": split}
    plan = lab.client.post(PLAN, json=body).json()
    started = lab.client.post(START, json={**body, "confirm_total_bytes": plan["total_bytes"]}).json()["downloads"]
    for download in started:
        downloads_api.wait(download["id"], lambda: False)
    return plan, [download["id"] for download in started]


def test_a_dataset_reads_the_files_the_downloads_page_fetched_instead_of_fetching_them_again(lab, site, downloads_api):
    plan, ids = _downloaded(lab, downloads_api)
    site.requests.clear()
    info = wait_built(lab, make(lab, id="lab/stories", split="train", column="text")["id"])
    assert info.status == "ready", info.error
    assert fetched_files(site) == []  # the Hub is asked for the listing, never for a file
    assert text_of(lab, info.id).replace("|", "\n\n") == "\n\n".join(story(i) for i in range(300))
    (summary,) = info.sources
    assert [entry["from_downloads"] for entry in summary["parquet_files"]] == ids
    assert [entry["sha256"] for entry in summary["parquet_files"]] == [file["sha256"] for file in plan["files"]]
    assert summary["note"] == ("All 3 Parquet files were read from Downloads, where they had already been "
                               "downloaded and checked against their size and SHA-256; none was fetched again.")
    for download_id in ids:  # still in Downloads, for the next dataset
        dto = downloads_api.get(download_id)
        assert dto["state"] == "completed" and dto["placed"] is None
        assert (lab.data_dir / dto["file_path"]).is_file()
        assert not downloads_api._claims.get(download_id)  # released once the dataset was made
    assert delete_item(lab.client, "dataset", info.id).status_code == 200
    assert all((lab.data_dir / downloads_api.get(i)["file_path"]).is_file() for i in ids)


def test_large_files_already_in_downloads_start_no_download_of_their_own(lab, site, downloads_api, monkeypatch):
    from modellab.datasets import hub

    monkeypatch.setattr(hub, "FILE_LIMIT", 1000)  # every fixture file would come through a download
    plan, ids = _downloaded(lab, downloads_api)
    site.requests.clear()
    info = wait_built(lab, make(lab, id="lab/stories", split="train", column="text", confirmed_bytes=plan["total_bytes"])["id"])
    assert info.status == "ready", info.error
    assert fetched_files(site) == [] and downloads_api.for_dataset(info.id) == []
    # The Hub's own published SHA-256 at this commit was read and agreed with the plan's.
    assert [path for path in site.requests if "/tree/" in path] == [f"/api/datasets/lab/stories/tree/{CONVERSION}/default/train"]
    assert [entry["from_downloads"] for entry in info.sources[0]["parquet_files"]] == ids
    assert all(downloads_api.get(i)["placed"] is None for i in ids)


def test_the_page_says_when_only_some_files_came_from_downloads(lab, site, downloads_api):
    _, ids = _downloaded(lab, downloads_api)
    downloads_api.remove(ids[1])
    site.requests.clear()
    info = wait_built(lab, make(lab, id="lab/stories", split="train", column="text")["id"])
    assert info.status == "ready", info.error
    assert fetched_files(site) == ["/storage/lab/stories/train/0001.parquet"]
    assert info.sources[0]["note"] == ("2 of the 3 Parquet files read came from Downloads, where they had already been "
                                       "downloaded and checked against their size and SHA-256; the rest were fetched.")


def test_a_download_whose_checksum_was_not_known_is_not_reused(lab, site, downloads_api):
    plan = lab.client.post(PLAN, json={**STORIES, "split": "validation"}).json()
    (file,) = plan["files"]
    started = downloads_api.start(file["url"], "no checksum", file["file_name"], expected_bytes=file["bytes"], sha256=None,
                                  purpose={"kind": "hub_split", "hub_dataset_id": "lab/stories", "config": "default",
                                           "split": "validation", "revision": plan["revision"], "file": 0})  # fmt: skip
    downloads_api.wait(started["id"], lambda: False)
    site.requests.clear()
    info = wait_built(lab, make(lab, id="lab/stories", split="validation", column="text")["id"])
    assert info.status == "ready", info.error
    assert fetched_files(site) == ["/storage/lab/stories/validation/0000.parquet"]
    (summary,) = info.sources
    assert "from_downloads" not in summary["parquet_files"][0] and summary["note"] is None


def test_a_downloaded_file_changed_since_it_was_checked_is_fetched_again_and_the_page_says_so(lab, site, downloads_api):
    _, (download_id,) = _downloaded(lab, downloads_api, "validation")
    path = lab.data_dir / downloads_api.get(download_id)["file_path"]
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF  # same size, different bytes
    path.write_bytes(bytes(raw))
    site.requests.clear()
    info = wait_built(lab, make(lab, id="lab/stories", split="validation", column="text")["id"])
    assert info.status == "ready", info.error
    assert fetched_files(site) == ["/storage/lab/stories/validation/0000.parquet"]
    assert text_of(lab, info.id).replace("|", "\n\n") == "\n\n".join(f"Valid {i}." for i in range(20))
    (summary,) = info.sources
    assert "from_downloads" not in summary["parquet_files"][0]
    assert summary["note"] == ("1 Parquet file in Downloads had changed or gone since its SHA-256 was checked, "
                               "so it was fetched again.")
    assert not downloads_api._claims.get(download_id)


@pytest.mark.parametrize("change", ["sha256_expected", "sha256_actual", "expected_bytes", "url", "state", "placed", "kind"])
def test_only_a_completed_hub_split_file_whose_size_and_hash_match_the_plan_is_offered(lab, site, downloads_api, change):
    plan, (download_id,) = _downloaded(lab, downloads_api, "validation")
    (file,) = plan["files"]
    assert downloads_api.find_hub_file(file["url"], file["bytes"])["id"] == download_id
    assert downloads_api.find_hub_file(file["url"], file["bytes"], file["sha256"])["id"] == download_id
    assert downloads_api.find_hub_file(file["url"], file["bytes"], "0" * 64) is None  # the build was told another hash
    record = downloads_api._records[download_id]
    record.update({
        "sha256_expected": {"sha256_expected": None}, "sha256_actual": {"sha256_actual": "0" * 64},
        "expected_bytes": {"expected_bytes": file["bytes"] + 1}, "url": {"url": file["url"] + "x"},
        "state": {"state": "paused"}, "placed": {"placed": "removed"},
        "kind": {"purpose": {**record["purpose"], "kind": "dataset"}},
    }[change])
    assert downloads_api.find_hub_file(file["url"], file["bytes"]) is None


# ---------------------------------------------------------------- second review: edges of the reuse


def _note(info):
    (summary,) = info.sources
    return summary["note"]


def test_a_downloaded_file_removed_from_its_folder_is_fetched_and_the_page_does_not_blame_its_checksum(lab, site, downloads_api):
    _, (download_id,) = _downloaded(lab, downloads_api, "validation")
    (lab.data_dir / downloads_api.get(download_id)["file_path"]).unlink()
    site.requests.clear()
    info = wait_built(lab, make(lab, id="lab/stories", split="validation", column="text")["id"])
    assert info.status == "ready", info.error
    assert fetched_files(site) == ["/storage/lab/stories/validation/0000.parquet"]
    assert _note(info) == ("1 Parquet file in Downloads had changed or gone since its SHA-256 was checked, "
                           "so it was fetched again.")
    assert not downloads_api._claims.get(download_id)


def test_a_download_removed_just_as_the_dataset_finds_it_is_fetched_instead(lab, site, downloads_api, monkeypatch):
    _, (download_id,) = _downloaded(lab, downloads_api, "validation")
    found = downloads_api.find_hub_file

    def then_removed(*args, **kwargs):
        offered = found(*args, **kwargs)
        downloads_api.remove(download_id)  # the person presses Remove on the Downloads page
        return offered

    monkeypatch.setattr(downloads_api, "find_hub_file", then_removed)
    site.requests.clear()
    info = wait_built(lab, make(lab, id="lab/stories", split="validation", column="text")["id"])
    assert info.status == "ready", info.error
    assert fetched_files(site) == ["/storage/lab/stories/validation/0000.parquet"]
    assert "from_downloads" not in info.sources[0]["parquet_files"][0]
    assert not downloads_api._claims.get(download_id)


def test_a_download_on_a_drive_that_is_not_connected_is_fetched_as_before(lab, site, downloads_api, monkeypatch):
    from modellab.errors import LabError

    _, (download_id,) = _downloaded(lab, downloads_api, "validation")
    waited = downloads_api.wait

    def offline(wanted, should_stop, on_update=None):
        if wanted == download_id:
            raise LabError("location_offline", "The original download folder is unavailable.",
                           "Reconnect the original drive and try again.", 409)
        return waited(wanted, should_stop, on_update)

    monkeypatch.setattr(downloads_api, "wait", offline)
    site.requests.clear()
    info = wait_built(lab, make(lab, id="lab/stories", split="validation", column="text")["id"])
    assert info.status == "ready", info.error
    assert fetched_files(site) == ["/storage/lab/stories/validation/0000.parquet"]
    assert _note(info) is None  # nothing was read from Downloads, and nothing there was found changed
    assert not downloads_api._claims.get(download_id)


def test_a_file_being_read_cannot_be_removed_and_is_released_when_reading_fails(lab, site, downloads_api, monkeypatch):
    from modellab.datasets import builds
    from modellab.errors import LabError

    _, (download_id,) = _downloaded(lab, downloads_api, "validation")
    refused = []

    def unreadable(entries, out, progress):
        assert "download" in entries[0]  # read where it is, in Downloads
        try:
            downloads_api.remove(download_id)
        except LabError as error:
            refused.append(error.code)
        raise RuntimeError("the reader failed")

    monkeypatch.setattr(builds, "HUB_READ", unreadable)
    info = wait_built(lab, make(lab, id="lab/stories", split="validation", column="text")["id"])
    assert info.status == "failed"
    assert refused == ["download_conflict"]
    assert not downloads_api._claims.get(download_id)
    downloads_api.remove(download_id)  # free again once the build has ended
