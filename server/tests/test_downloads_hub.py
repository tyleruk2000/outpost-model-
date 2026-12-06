"""Starting a Hugging Face dataset split's download from the Downloads page (lab-52o, part 1).

The person names a dataset, a configuration and a split; the lab plans its Parquet
files (each file's size and the SHA-256 the Hub publishes, the licence, the total) and
starts nothing. Only a second request, naming the total the person saw, queues one
download per file in the existing download manager. Every request goes to the local
fixture Hub (`test_hub.hub_site`), never the internet.
"""

from test_hub import CONVERSION, DATASETS, _BYTES, downloads_api, hub_site, site  # noqa: F401
import hashlib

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
