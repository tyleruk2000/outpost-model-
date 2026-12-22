"""Datasets from the Hugging Face Hub: search, a dataset's detail and preview, and
building a dataset from a split's Parquet files.

No test reaches the internet. A small HTTP server on this machine (`hub_site`) stands in
for both of the Hub's hosts (its API and its dataset viewer) and for the storage host it
sends file downloads on to; `hub.HUB_URL` and `hub.VIEWER_URL` are pointed at it, and its
address is added to the fetcher's test-only `ALLOWED_PRIVATE_ENDPOINTS`.
"""

import hashlib
import http.server
import io
import json
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import pyarrow
import pyarrow.parquet
import pytest

from modellab.app import create_app
from modellab.datasets import builds, hub, hub_rows, records
from modellab.datasets import fetch as fetching
from modellab.datasets.store import create_dataset, load_split, read_dataset
from modellab.hosts import PAGE_HEADER
from test_dataset_builds import Recorder, leftovers
from test_datasets import wait_built
from shared_deletion import delete_item

STRING = {"dtype": "string", "_type": "Value"}
# The lookups connect to the Hub, so only the lab's own page may ask (hosts.require_page).
PAGE = {PAGE_HEADER: "1"}


def parquet(table: dict) -> bytes:
    """A Parquet file holding `table` (column name -> values), as the viewer converts to."""
    buffer = io.BytesIO()
    pyarrow.parquet.write_table(pyarrow.table(table), buffer, row_group_size=40)
    return buffer.getvalue()


def story(i: int) -> str:
    return f"Story {i}: once upon a time there was a fox."


# What the fixture Hub holds. Each dataset: what the Hub's API says about it, what the
# viewer says (features and splits per configuration), and its Parquet files.
STORIES = {
    "train": [{"text": [story(i) for i in range(start, start + 100)], "title": [f"Title {i}" for i in range(start, start + 100)],
               "score": list(range(start, start + 100))} for start in (0, 100, 200)],
    "validation": [{"text": [f"Valid {i}." for i in range(20)], "title": [f"V{i}" for i in range(20)], "score": list(range(20))}],
}  # fmt: skip
# A "conversation" column whose cells are records of numbers, not lists.
ODD_CHAT = {"train": [{"messages": [{"role": i, "content": i * 2} for i in range(5)]}]}
CHAT = {
    "train": [{
        "messages": [[{"role": "user", "content": f"Hi {i}"}, {"role": "assistant", "content": f"Hello {i}"}] for i in range(10)],
        "tags": [["a", "b"] for _ in range(10)],
        "picture": [b"\x89PNG" for _ in range(10)],
    }],
}  # fmt: skip


def _info(dataset_id: str, **more) -> dict:
    return {"id": dataset_id, "sha": "0123abcd" * 5, "private": False, "gated": False, "disabled": False, "downloads": 7,
            "likes": 3, "tags": ["modality:text", "size_categories:n<1K"], "siblings": [{"rfilename": "README.md"}],
            "description": "\n\t\n\tA fixture dataset.\n\nSecond paragraph.\n\nThird.\n\nFourth.… See the full description on the dataset page: x",
            **more}  # fmt: skip


DATASETS: dict[str, dict] = {
    "lab/stories": {
        "info": _info("lab/stories", cardData={"license": "mit"}),
        "features": {"text": STRING, "title": STRING, "score": {"dtype": "int64", "_type": "Value"}},
        "files": STORIES,
    },
    "lab/chat": {
        "info": _info("lab/chat"),
        "features": {"messages": [{"content": STRING, "role": STRING}], "tags": {"_type": "Sequence", "feature": STRING},
                     "picture": {"_type": "Image"}},
        "files": CHAT,
    },  # fmt: skip
    "lab/script": {"info": _info("lab/script", siblings=[{"rfilename": "script.py"}])},  # the viewer answers 501
    "lab/unconverted": {"info": _info("lab/unconverted"), "viewer": "missing"},  # the viewer answers 404
    "lab/busy": {"info": _info("lab/busy"), "features": {"text": STRING}, "files": STORIES, "viewer": "busy"},
    "lab/gated": {"info": _info("lab/gated", gated="manual"), "features": {"text": STRING}, "files": STORIES},
    "lab/elsewhere": {"info": _info("lab/elsewhere"), "features": {"text": STRING}, "files": STORIES, "redirect": "elsewhere"},
    "lab/huge": {"info": _info("lab/huge"), "features": {"text": STRING}, "files": STORIES, "claimed": {0: 60_000_000}},
    "lab/mixed": {"info": _info("lab/mixed"), "features": {"text": STRING}, "files": STORIES, "claimed": {1: 60_000_000}},
    "lab/slow": {"info": _info("lab/slow"), "features": {"text": STRING}, "files": STORIES, "slow": True},
    "lab/pictures": {"info": _info("lab/pictures", tags=["modality:image"])},
    "lab/odd-chat": {"info": _info("lab/odd-chat"), "features": {"messages": [{"content": STRING, "role": STRING}]}, "files": ODD_CHAT},
    # The commit of the conversion cannot be had: busy, or an answer that is not JSON.
    "lab/norev-busy": {"info": _info("lab/norev-busy"), "features": {"text": STRING}, "files": STORIES, "revision": "busy"},
    "lab/norev-json": {"info": _info("lab/norev-json"), "features": {"text": STRING}, "files": STORIES, "revision": "not json"},
    # Two configurations, listed in one order by /splits and the other by /info.
    "lab/two-configs": {"info": _info("lab/two-configs"), "features": {"text": STRING},
                        "files": {"test": STORIES["validation"], "train": STORIES["validation"]},
                        "config_of": {"test": "b", "train": "a"}, "info_order": ["a", "b"]},
    # Answers of the wrong shape, one place at a time.
    "lab/liar-api": {"info": ["not", "a", "record"]},
    "lab/liar-splits": {"info": _info("lab/liar-splits"), "features": {"text": STRING}, "files": STORIES, "lie": ("/splits", {"splits": "x"})},
    "lab/liar-info": {"info": _info("lab/liar-info"), "features": {"text": STRING}, "files": STORIES, "lie": ("/info", {"dataset_info": ["x"]})},
    "lab/liar-features": {"info": _info("lab/liar-features"), "features": {"text": STRING}, "files": STORIES,
                          "lie": ("/info", {"dataset_info": {"default": {"features": "text", "splits": {}}}})},
    "lab/liar-parquet": {"info": _info("lab/liar-parquet"), "features": {"text": STRING}, "files": STORIES,
                         "lie": ("/parquet", {"parquet_files": {"a": 1}})},
}  # fmt: skip
CONVERSION = "c0ffee00" * 5  # the commit of every fixture dataset's refs/convert/parquet
BUSIER = {"error": "The server is busier than usual and the response is not ready yet. Please retry later."}
_BYTES = {
    (dataset_id, split, index): parquet(table)
    for dataset_id, entry in DATASETS.items()
    for split, tables in entry.get("files", {}).items()
    for index, table in enumerate(tables)
}


def _size(dataset_id: str, split: str, index: int) -> int:
    claimed = DATASETS[dataset_id].get("claimed", {})
    return claimed.get(index, len(_BYTES[(dataset_id, split, index)])) if split == "train" else len(_BYTES[(dataset_id, split, index)])


@dataclass
class HubSite:
    base: str
    port: int
    requests: list[str]  # every path asked for, with its query
    release: threading.Event  # lets a slow download finish


def _handler(requests: list[str], release: threading.Event, other_port: int):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def send(self, status: int, body: bytes, kind: str = "application/json", **headers: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def json(self, value: object, status: int = 200, **headers: str) -> None:
            self.send(status, json.dumps(value).encode(), **headers)

        def do_GET(self) -> None:  # noqa: N802 - the name http.server calls
            requests.append(self.path)
            parts = urlsplit(self.path)
            query = {name: values[0] for name, values in parse_qs(parts.query).items()}
            path = parts.path
            if path == "/api/datasets":
                if query.get("search") == "liar":
                    return self.json({"not": "a list"})
                found = [entry["info"] for name, entry in DATASETS.items() if query.get("search", "") in name]
                return self.json(found[: int(query.get("limit", "20"))])
            if path.startswith("/api/datasets/"):
                rest = path.removeprefix("/api/datasets/")
                if "/tree/" in rest:  # the files at a commit, with the SHA-256 of each (`lfs.oid`), as the Hub lists them
                    name, _, place = rest.partition("/tree/")
                    _, config, split = unquote(place).split("/")
                    dataset_id = unquote(name)
                    entry = DATASETS[dataset_id]
                    listed = [{"type": "file", "path": f"{config}/{split}/{index:04d}.parquet", "size": len(_BYTES[(dataset_id, split, index)]),
                               "lfs": {"oid": entry.get("oids", {}).get(index, hashlib.sha256(_BYTES[(dataset_id, split, index)]).hexdigest()),
                                       "size": len(_BYTES[(dataset_id, split, index)]), "pointerSize": 134}}
                              for index in range(len(entry["files"][split]))]  # fmt: skip
                    return self.json(listed)
                if "/revision/" in rest:  # the commit of a branch, here refs/convert/parquet
                    entry = DATASETS.get(unquote(rest.split("/revision/")[0]), {})
                    if entry.get("revision") == "busy":
                        return self.json(BUSIER, 503)
                    if entry.get("revision") == "not json":
                        return self.send(200, b"<html>not json</html>", "text/html")
                    return self.json({"id": unquote(rest.split("/revision/")[0]), "sha": entry.get("current_commit", CONVERSION)})
                name = unquote(rest)
                if name == "lab/old-name":  # as the Hub does for a renamed dataset
                    return self.send(307, b"", "text/plain", Location="/api/datasets/lab/stories")
                entry = DATASETS.get(name)
                return self.json(entry["info"]) if entry else self.json({"error": "Invalid username or password."}, 401)
            if path in ("/splits", "/info", "/parquet", "/first-rows"):
                return self.viewer(path, query)
            if path.startswith("/datasets/") and "/resolve/" in path:
                dataset_id, _, rest = path.removeprefix("/datasets/").partition("/resolve/")
                entry = DATASETS[dataset_id]
                split, name = unquote(rest).split("/")[-2:]
                if rest in entry.get("file_versions", {}):
                    return self.send(200, entry["file_versions"][rest], "application/octet-stream")
                if entry.get("conversion_changed") and rest.startswith(CONVERSION + "/"):
                    return self.send(404, b"file not found", "text/plain")
                if entry.get("redirect") == "elsewhere":  # to another server on this machine: never allowed
                    return self.send(302, b"", "text/plain", Location=f"http://127.0.0.1:{other_port}/stolen")
                # As the Hub does: on to where the file is stored.
                return self.send(307, b"", "text/plain", Location=f"/storage/{dataset_id}/{split}/{name}")
            if path.startswith("/storage/"):
                owner, name, split, file = path.removeprefix("/storage/").split("/")
                data = _BYTES[(f"{owner}/{name}", split, int(file.split(".")[0]))]
                if DATASETS[f"{owner}/{name}"].get("slow"):
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data[:1])
                    self.wfile.flush()
                    release.wait(10)
                    try:
                        self.wfile.write(data[1:])
                    except OSError:
                        pass
                    return None
                return self.send(200, data, "application/octet-stream")
            return self.send(404, b"not here", "text/plain")

        def viewer(self, path: str, query: dict) -> None:
            """The dataset viewer, answering as the live one does (checked 2026-11-29)."""
            dataset_id = query.get("dataset", "")
            entry = DATASETS.get(dataset_id)
            if dataset_id == "lab/old-name":
                return self.json({"error": "The dataset has been renamed. Please use the current dataset name."}, 404)
            if entry is None:
                return self.json({"error": "The dataset does not exist, or is not accessible without authentication."}, 401)
            if entry.get("viewer") == "busy":
                return self.json({"error": "Too many requests."}, 429, **{"Retry-After": "30"})
            if entry.get("viewer") == "missing":
                return self.json({"error": "Not found."}, 404)
            if "features" not in entry:
                return self.json({"error": "The dataset viewer doesn't support this dataset because it runs arbitrary Python code."}, 501)
            config_of = {split: entry.get("config_of", {}).get(split, "default") for split in entry["files"]}
            # The live viewer answers 503, not 404, for a configuration or split it does not know.
            asked_split = query.get("split")
            if ("config" in query and query["config"] not in config_of.values()) or (
                asked_split is not None and config_of.get(asked_split) != query.get("config")
            ):
                return self.json(BUSIER, 503, **{"Retry-After": "10"})
            lie = entry.get("lie")
            if lie and lie[0] == path:
                return self.json(lie[1])
            base = f"http://127.0.0.1:{self.server.server_address[1]}"
            if path == "/splits":
                return self.json({"splits": [{"dataset": dataset_id, "config": config_of[split], "split": split} for split in entry["files"]]})
            configs = {}
            for name in entry.get("info_order") or list(dict.fromkeys(config_of.values())):
                splits = {split: {"name": split, "num_examples": sum(len(next(iter(t.values()))) for t in tables), "num_bytes": 1000}
                          for split, tables in entry["files"].items() if config_of[split] == name}  # fmt: skip
                configs[name] = {"features": entry["features"], "splits": splits}
            if path == "/info":
                return self.json({"dataset_info": configs[query["config"]] if "config" in query else configs, "partial": False})
            if path == "/parquet":
                files = [{"dataset": dataset_id, "config": config_of[split], "split": split, "filename": f"{index:04d}.parquet",
                          "url": f"{base}/datasets/{dataset_id}/resolve/refs%2Fconvert%2Fparquet/{config_of[split]}/{split}/{index:04d}.parquet",
                          "size": _size(dataset_id, split, index)}
                         for split, tables in entry["files"].items() for index in range(len(tables))
                         if config_of[split] == query.get("config", config_of[split])]  # fmt: skip
                for file in files:
                    listed_ref = entry.get("listed_ref")
                    if listed_ref:
                        file["url"] = file["url"].replace("refs%2Fconvert%2Fparquet", listed_ref)
                # Not this dataset's files: ignored.
                files += [{"config": "default", "split": "train", "filename": "9999.parquet", "url": url, "size": 10} for url in (
                    "https://elsewhere.example/evil.parquet",
                    f"{base}/datasets/{dataset_id}/other/9999.parquet",
                    f"{base}/datasets/{dataset_id}/resolve/main/../../../other/9999.parquet",
                    f"{base}/datasets/{dataset_id}/resolve/main/%2E%2E/9999.parquet",
                )]  # fmt: skip
                return self.json({"parquet_files": files, "partial": False})
            table = pyarrow.parquet.read_table(io.BytesIO(_BYTES[(dataset_id, query["split"], 0)]))
            rows = [{"row_idx": i, "row": {k: v for k, v in row.items() if k != "picture"}, "truncated_cells": []}
                    for i, row in enumerate(table.to_pylist()) if i < 100]  # fmt: skip
            return self.json({"rows": rows})

    return Handler


@pytest.fixture(scope="module")
def hub_site():
    requests: list[str] = []
    release = threading.Event()
    other = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _handler([], release, 0))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _handler(requests, release, other.server_address[1]))
    for s in (server, other):
        s.daemon_threads = True
        threading.Thread(target=s.serve_forever, daemon=True).start()
    port = server.server_address[1]
    yield HubSite(base=f"http://127.0.0.1:{port}", port=port, requests=requests, release=release)
    release.set()
    for s in (server, other):
        s.shutdown()
        s.server_close()


@pytest.fixture
def site(hub_site, monkeypatch):
    """The fixture Hub, standing in for the real one, with its request log cleared."""
    monkeypatch.setattr(hub, "HUB_URL", hub_site.base)
    monkeypatch.setattr(hub, "VIEWER_URL", hub_site.base)
    monkeypatch.setattr(fetching, "ALLOWED_PRIVATE_ENDPOINTS", {("127.0.0.1", hub_site.port)})
    hub_site.requests.clear()
    hub_site.release.clear()
    return hub_site


def fetched_files(site: HubSite) -> list[str]:
    return [path for path in site.requests if path.startswith("/storage/")]


def make(lab, **source) -> dict:
    r = lab.client.post("/api/datasets", json={"name": "hub", "sources": [{"type": "hub", "config": "default", **source}]})
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "building"
    return r.json()


def text_of(lab, dataset_id: str) -> str:
    return load_split(lab.data_dir, dataset_id, "train") + "|" + load_split(lab.data_dir, dataset_id, "val")


# ---------------------------------------------------------------- search and detail


def test_search_lists_public_text_datasets_with_what_the_hub_reports(lab, site):
    r = lab.client.get("/api/hub/datasets", params={"search": "lab/", "limit": 20}, headers=PAGE)
    assert r.status_code == 200
    found = {entry["id"]: entry for entry in r.json()["results"]}
    assert "lab/pictures" not in found and r.json()["filtered"] == 2  # images only, and one not a record
    stories = found["lab/stories"]
    assert stories == {
        "id": "lab/stories", "description": "A fixture dataset.", "downloads": 7, "likes": 3, "licence": "mit",
        "rows": "n<1K", "modalities": ["text"], "gated": False, "gated_reason": None, "url": f"{site.base}/datasets/lab/stories",
    }  # fmt: skip
    assert found["lab/chat"]["licence"] is None
    assert found["lab/gated"]["gated"] is True and "access token" in found["lab/gated"]["gated_reason"]
    assert site.requests == ["/api/datasets?search=lab%2F&limit=20"]


def test_a_search_is_encoded_and_its_limit_bounded(lab, site):
    lab.client.get("/api/hub/datasets", params={"search": "a&limit=1 b"}, headers=PAGE)
    assert parse_qs(urlsplit(site.requests[0]).query) == {"search": ["a&limit=1 b"], "limit": ["20"]}
    assert lab.client.get("/api/hub/datasets", params={"limit": 101}, headers=PAGE).status_code == 422
    assert lab.client.get("/api/hub/datasets", params={"search": "x" * 201}, headers=PAGE).status_code == 422
    assert len(site.requests) == 1


def test_a_dataset_shows_its_configurations_columns_licence_and_card(lab, site):
    r = lab.client.get("/api/hub/datasets/lab/stories", headers=PAGE)
    assert r.status_code == 200
    detail = r.json()
    assert (detail["id"], detail["licence"], detail["licence_note"], detail["revision"]) == ("lab/stories", "mit", None, "0123abcd" * 5)
    assert detail["card"] == ["A fixture dataset.", "Second paragraph.", "Third."]
    assert (detail["usable"], detail["gated"], detail["loading_script"], detail["url"]) == (True, False, False, f"{site.base}/datasets/lab/stories")
    (config,) = detail["configs"]
    assert config["name"] == "default"
    train = config["splits"][0]
    assert (train["name"], train["rows"], train["parquet_files"], train["fetchable"]) == ("train", 300, 3, True)
    assert train["parquet_bytes"] == sum(len(_BYTES[("lab/stories", "train", i)]) for i in range(3))
    assert config["columns"] == [
        {"name": "text", "type": "text", "text": True, "rule": "string"},
        {"name": "title", "type": "text", "text": True, "rule": "string"},
        {"name": "score", "type": "not text (int64)", "text": False, "rule": None},
    ]
    preview = detail["preview"]
    assert (preview["config"], preview["split"], preview["columns"], preview["reason"]) == ("default", "train", ["text", "title"], None)
    assert len(preview["rows"]) == 20 and preview["rows"][0] == {"text": story(0), "title": "Title 0"}
    assert not fetched_files(site)  # looking is not fetching


def test_a_preview_of_a_chosen_split_and_of_a_conversation(lab, site):
    preview = lab.client.get("/api/hub/datasets/lab/stories", params={"config": "default", "split": "validation"}, headers=PAGE).json()["preview"]
    assert preview["split"] == "validation" and preview["rows"][0] == {"text": "Valid 0.", "title": "V0"}
    detail = lab.client.get("/api/hub/datasets/lab/chat", headers=PAGE).json()
    assert detail["licence"] is None and detail["licence_note"] == "The dataset's card states no licence."
    kinds = {column["name"]: (column["rule"], column["type"]) for column in detail["configs"][0]["columns"]}
    assert kinds["messages"][0] == "chat" and kinds["tags"][0] == "strings"
    assert kinds["picture"] == (None, "not text (an image)")
    assert detail["preview"]["rows"][0] == {"messages": "user: Hi 0\nassistant: Hello 0", "tags": "a\nb"}
    r = lab.client.get("/api/hub/datasets/lab/stories", params={"split": "nope"}, headers=PAGE)
    assert r.status_code == 404 and r.json()["error"]["code"] == "hub_split_not_found"


@pytest.mark.parametrize("path", ["../etc/passwd", "lab/stories/extra", "a%20b/c", "lab/%2E%2E", "x" * 97])
def test_a_name_that_is_not_a_hub_id_is_refused_before_any_request(lab, site, path):
    r = lab.client.get(f"/api/hub/datasets/{path}", headers=PAGE)
    assert r.status_code in (404, 422), r.text
    if r.status_code == 422:
        assert r.json()["error"]["code"] == "hub_bad_name"
    assert site.requests == []


def test_a_bad_configuration_name_is_refused_before_any_request(lab, site):
    r = lab.client.get("/api/hub/datasets/lab/stories", params={"config": "a/b"}, headers=PAGE)
    assert r.status_code == 422 and r.json()["error"]["code"] == "hub_bad_name" and site.requests == []


def test_an_unknown_dataset_is_not_found(lab, site):
    r = lab.client.get("/api/hub/datasets/lab/nothing", headers=PAGE)
    assert r.status_code == 404 and r.json()["error"]["code"] == "hub_not_found"


def test_a_gated_dataset_is_reported_with_a_link_and_not_looked_into(lab, site):
    detail = lab.client.get("/api/hub/datasets/lab/gated", headers=PAGE).json()
    assert detail["gated"] is True and detail["usable"] is False and "gated" in detail["reason"]
    assert detail["url"] == f"{site.base}/datasets/lab/gated" and detail["configs"] == [] and detail["preview"] is None
    assert site.requests == ["/api/datasets/lab/gated"]


def test_a_dataset_with_only_a_loading_script_is_refused_with_the_reason(lab, site):
    detail = lab.client.get("/api/hub/datasets/lab/script", headers=PAGE).json()
    assert detail["usable"] is False and detail["loading_script"] is True
    assert "loading script" in detail["reason"] and "never runs a dataset's code" in detail["reason"]


def test_a_split_with_files_over_50_mb_says_what_it_would_download(lab, site):
    train = lab.client.get("/api/hub/datasets/lab/huge", headers=PAGE).json()["configs"][0]["splits"][0]
    assert train["fetchable"] is True and train["needs_download"] is True and train["reason"] is None
    assert train["needs_confirmation"] is True and train["download_bytes_at_most"] == train["parquet_bytes"]
    assert train["first_file_bytes"] == train["largest_file_bytes"] == 60_000_000
    mixed = lab.client.get("/api/hub/datasets/lab/mixed", headers=PAGE).json()["configs"][0]["splits"][0]
    assert 0 < mixed["first_file_bytes"] < mixed["largest_file_bytes"]
    assert mixed["needs_download"] is True and mixed["download_bytes_at_most"] == mixed["parquet_bytes"] > 60_000_000
    small = lab.client.get("/api/hub/datasets/lab/stories", headers=PAGE).json()["configs"][0]["splits"][0]
    assert small["needs_download"] is False and small["needs_confirmation"] is False


def test_a_split_whose_first_file_is_larger_than_a_dataset_may_take_says_so(lab, site, monkeypatch):
    monkeypatch.setenv("MODELLAB_MAX_DATASET_BYTES", "50000000")
    train = lab.client.get("/api/hub/datasets/lab/huge", headers=PAGE).json()["configs"][0]["splits"][0]
    assert train["cap_bytes"] == 50_000_000
    assert train["fetchable"] is False and "first Parquet file is 60 MB" in train["reason"] and "a dataset may take" in train["reason"]


def test_a_busy_or_limiting_viewer_is_reported_as_busy_not_unusable(lab, site):
    r = lab.client.get("/api/hub/datasets/lab/busy", headers=PAGE)
    error = r.json()["error"]
    assert r.status_code == 503 and error["code"] == "hub_busy" and "answered 429" in error["message"]
    assert "Too many requests." in error["message"] and "30 seconds" in error["hint"]


def test_an_unknown_configuration_or_split_is_caught_by_name(lab, site):
    # The viewer answers 503 for these (as the live one does); the lab never asks it.
    r = lab.client.get("/api/hub/datasets/lab/stories", params={"config": "nope"}, headers=PAGE)
    assert r.status_code == 404 and r.json()["error"]["code"] == "hub_config_not_found"
    assert "default" in r.json()["error"]["hint"]
    r = lab.client.get("/api/hub/datasets/lab/stories", params={"split": "nope"}, headers=PAGE)
    assert r.status_code == 404 and r.json()["error"]["code"] == "hub_split_not_found"
    assert "validation" in r.json()["error"]["hint"]
    assert [path for path in site.requests if "nope" in path] == []


def test_a_dataset_the_viewer_has_not_converted_says_so_with_its_words(lab, site):
    detail = lab.client.get("/api/hub/datasets/lab/unconverted", headers=PAGE).json()
    assert detail["usable"] is False and "has not converted lab/unconverted" in detail["reason"]
    assert "Not found." in detail["reason"] and detail["loading_script"] is False


def test_a_renamed_dataset_is_asked_about_by_its_current_name(lab, site):
    detail = lab.client.get("/api/hub/datasets/lab/old-name", headers=PAGE).json()
    assert (detail["id"], detail["renamed_from"], detail["usable"]) == ("lab/stories", "lab/old-name", True)
    assert not [path for path in site.requests if "old-name" in path and not path.startswith("/api/datasets/")]


@pytest.mark.parametrize("dataset_id", ["lab/liar-api", "lab/liar-splits", "lab/liar-info", "lab/liar-features", "lab/liar-parquet"])
def test_an_answer_of_the_wrong_shape_is_unexpected_not_a_crash(lab, site, dataset_id):
    r = lab.client.get(f"/api/hub/datasets/{dataset_id}", headers=PAGE)
    assert r.status_code == 502 and r.json()["error"]["code"] == "hub_unexpected", r.text
    info = wait_built(lab, make(lab, id=dataset_id, split="train", column="text")["id"])
    assert info.status == "failed" and info.error["code"] == "hub_unexpected"


def test_a_search_answer_of_the_wrong_shape_is_unexpected(lab, site):
    r = lab.client.get("/api/hub/datasets", params={"search": "liar"}, headers=PAGE)
    assert r.status_code == 502 and r.json()["error"]["code"] == "hub_unexpected"


def test_an_answer_larger_than_the_api_limit_is_refused(lab, site, monkeypatch):
    monkeypatch.setattr(hub, "API_MAX_BYTES", 100)
    r = lab.client.get("/api/hub/datasets/lab/stories", headers=PAGE)
    assert r.json()["error"]["code"] == "fetch_failed" and "larger than the limit of 0.0001 MB" in r.json()["error"]["message"]


# ---------------------------------------------------------------- building a dataset


def test_a_build_takes_whole_rows_up_to_max_bytes_and_fetches_no_more_files(lab, site):
    made = make(lab, id="lab/stories", split="train", column="text", max_bytes=1000)
    info = wait_built(lab, made["id"])
    assert info.status == "ready", info.error
    (summary,) = info.sources
    passages = [story(i) for i in range(summary["rows"])]
    assert len("\n\n".join(passages).encode()) <= 1000 < len("\n\n".join([*passages, story(len(passages))]).encode())
    assert summary["taken"] == f"first {summary['rows']} rows of 300" and summary["complete"] is False
    assert fetched_files(site) == ["/storage/lab/stories/train/0000.parquet"]  # the rest were not needed
    # Every passage is in the dataset, a row a document: whole rows at the end are held back.
    assert text_of(lab, made["id"]).replace("|", "\n\n") == "\n\n".join(passages)


def test_a_build_records_provenance_and_licence(lab, site):
    info = wait_built(lab, make(lab, id="lab/stories", split="validation", column="text")["id"])
    (summary,) = info.sources
    assert {key: summary[key] for key in ("type", "hub_id", "revision", "config", "split", "columns", "rows", "rows_total", "licence")} == {
        "type": "hub", "hub_id": "lab/stories", "revision": "0123abcd" * 5, "config": "default", "split": "validation",
        "columns": ["text"], "rows": 20, "rows_total": 20, "licence": "mit",
    }  # fmt: skip
    assert summary["taken"] == "all 20 rows" and summary["complete"] is True and summary["fetched_at"]
    assert summary["parquet_revision"] == CONVERSION and summary["note"] is None and summary["renamed_from"] is None
    # Fetched at the conversion's commit, not by the branch's name.
    assert summary["parquet_files"] == [{"url": f"{site.base}/datasets/lab/stories/resolve/{CONVERSION}/default/validation/0000.parquet",
                                         "bytes": len(_BYTES[("lab/stories", "validation", 0)])}]  # fmt: skip
    kept = sorted(path.name for path in (lab.data_dir / "datasets" / info.id / "sources").iterdir())
    assert kept == ["1-lab-stories-default-validation.jsonl"]  # the rows taken, not the Parquet file
    lines = (lab.data_dir / "datasets" / info.id / "sources" / kept[0]).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [f"Valid {i}." for i in range(20)]  # one row a line
    assert summary["documents"] == 20 and "join" not in summary


def test_a_build_takes_files_in_order_until_the_split_ends(lab, site):
    info = wait_built(lab, make(lab, id="lab/stories", split="train", column="text")["id"])
    assert info.sources[0]["taken"] == "all 300 rows"
    assert fetched_files(site) == [f"/storage/lab/stories/train/000{i}.parquet" for i in range(3)]
    assert text_of(lab, info.id).replace("|", "\n\n") == "\n\n".join(story(i) for i in range(300))


def test_two_columns_make_one_passage_a_row_a_line_each(lab, site):
    info = wait_built(lab, make(lab, id="lab/stories", split="validation", columns=["title", "text"])["id"])
    assert text_of(lab, info.id).replace("|", "\n\n") == "\n\n".join(f"V{i}\nValid {i}." for i in range(20))


def test_rows_are_documents_and_the_last_rows_are_held_back_whole(lab, site):
    info = wait_built(lab, make(lab, id="lab/stories", split="validation", columns=["title", "text"])["id"])
    rows = [f"V{i}\nValid {i}." for i in range(20)]
    # 240 characters of rows: the last tenth starts at 216, inside row 18 ("V18\nValid 18.",
    # characters 214 to 227), nearer its start, so rows 18 and 19 are held back whole.
    assert sum(map(len, rows)) == 240 and records.RowSplit(20, 240).cut == 216
    assert load_split(lab.data_dir, info.id, "train") == "\n\n".join(rows[:18])
    assert load_split(lab.data_dir, info.id, "val") == "\n\n".join(rows[18:])
    assert info.split_rule == records.split_rule(hub_rows=True) and info.split_rule["hub_unit"] == "row"
    hashes = {name: split["text_sha256"] for name, split in info.splits.items()}
    assert info.fingerprint == records.fingerprint(hashes, [], info.split_rule)
    (entry,) = info.files
    assert entry["stored_documents"] == {"train": 18, "val": 2}
    assert entry["chars"] == info.train_chars + info.val_chars
    # Each row is a document in the records: its own document index, starting at 0.
    folder = lab.data_dir / "datasets" / info.id
    train_rows = list(records.iter_rows(records.split_files(folder, info.data_files, "train")))
    assert [row["doc_index"] for row in train_rows] == list(range(18))
    assert {row["position"] for row in train_rows} == {0} and {row["doc"] for row in train_rows} == {entry["path"]}


def test_a_split_of_one_row_trains_on_it_and_holds_back_nothing(lab, site):
    budget = len(story(0).encode())  # room for the first row only
    info = wait_built(lab, make(lab, id="lab/stories", split="train", column="text", max_bytes=budget)["id"])
    assert info.status == "ready", info.error
    assert (info.sources[0]["rows"], info.sources[0]["documents"]) == (1, 1)
    assert load_split(lab.data_dir, info.id, "train") == story(0)
    assert load_split(lab.data_dir, info.id, "val") == ""
    assert info.files[0]["stored_documents"] == {"train": 1, "val": 1}  # an empty held-back part is still a row


def test_a_hub_split_beside_other_sources_keeps_their_rule_and_its_own(lab, site):
    note = "The mast faces north east.\n\nThe radio sits on the shelf by the door, under the barometer."
    r = lab.client.post("/api/datasets", json={"name": "mixed", "sources": [
        {"type": "text", "title": "Field notes", "text": note},
        {"type": "hub", "config": "default", "id": "lab/stories", "split": "validation", "columns": ["title", "text"]},
    ]})  # fmt: skip
    info = wait_built(lab, r.json()["id"])
    assert info.status == "ready", info.error
    rows = [f"V{i}\nValid {i}." for i in range(20)]
    cut = len(note) - int(len(note) * 0.1)  # the note: its last tenth, as ever
    assert load_split(lab.data_dir, info.id, "train") == "\n\n".join([note[:cut], *rows[:18]])
    assert load_split(lab.data_dir, info.id, "val") == "\n\n".join([note[cut:], *rows[18:]])
    assert info.split_rule["hub_unit"] == "row" and "stored_documents" not in info.files[0]


def test_an_export_of_a_row_split_dataset_imports_with_the_same_rows(lab, site, tmp_path):
    r = lab.client.post("/api/datasets", json={"name": "mixed", "sources": [
        {"type": "text", "title": "Field notes", "text": "The mast faces north east.\n\nThe radio sits by the door."},
        {"type": "hub", "config": "default", "id": "lab/stories", "split": "validation", "columns": ["title", "text"]},
    ]})  # fmt: skip
    made = wait_built(lab, r.json()["id"])
    folder = tmp_path / "exported"
    exported = lab.client.post(f"/api/datasets/{made.id}/export", json={"folder": str(folder)})
    assert exported.status_code == 200, exported.text
    assert json.loads((folder / "model-lab-export.json").read_text())["stored_split_rows"] is True
    again = lab.client.post("/api/datasets", json={"name": "again", "sources": [{"type": "folder", "path": str(folder)}]})
    restored = wait_built(lab, again.json()["id"])
    assert restored.status == "ready", restored.error
    for short in records.FILE_SPLITS:
        before = records.iter_rows(records.split_files(lab.data_dir / "datasets" / made.id, made.data_files, short))
        after = records.iter_rows(records.split_files(lab.data_dir / "datasets" / restored.id, restored.data_files, short))
        assert [{k: row[k] for k in ("text", "doc", "doc_index", "position")} for row in after] == [
            {k: row[k] for k in ("text", "doc", "doc_index", "position")} for row in before]
    assert restored.splits == made.splits and restored.split_rule["stored_split_rows"] is True


def _knowledge(lab, dataset_id):
    from modellab.knowledge.source import read_snapshot
    from modellab.knowledge.types import PreviewRequest

    return read_snapshot(lab.data_dir, PreviewRequest(dataset_id=dataset_id), check_stop=lambda: None)


def _groups_follow_the_split(lab, info, snapshot, entry_rows):
    """Each grouped record is its rows exactly as the split holds them, in order, with no row
    missed, none twice, and none crossing from the training rows into the held-back rows."""
    grouped = [record for record in snapshot.records if record.origin == "hub_rows"]
    k = snapshot.row_groups.rows_per_record
    train_rows = info.files[-1]["stored_documents"]["train"]
    numbered = []
    for record in grouped:
        first, count = record.rows.first, record.rows.count
        assert count <= k and record.document == info.files[-1]["path"]
        rows = entry_rows[first - 1:first - 1 + count]
        assert record.text == "\n\n".join(rows)
        assert (first > train_rows) == (record.split == "val")
        assert first + count - 1 <= train_rows or first > train_rows
        numbered.extend(range(first, first + count))
    assert numbered == list(range(1, len(entry_rows) + 1))
    assert len({record.id for record in snapshot.records}) == len(snapshot.records)


def test_a_knowledge_source_reads_a_split_of_few_rows_a_row_a_record(lab, site):
    info = wait_built(lab, make(lab, id="lab/stories", split="validation", columns=["title", "text"])["id"])
    snapshot = _knowledge(lab, info.id)
    rows = [f"V{i}\nValid {i}." for i in range(20)]
    assert [record.text for record in snapshot.records] == rows
    assert snapshot.row_groups.model_dump() == {"rule": "consecutive_rows", "rows_per_record": 1}
    assert [(record.rows.first, record.rows.count) for record in snapshot.records] == [(i, 1) for i in range(1, 21)]
    _groups_follow_the_split(lab, info, snapshot, rows)


def test_a_knowledge_source_reads_a_split_of_many_rows_in_row_groups(lab, site):
    # 300 rows were 300 documents, more than the 128 records a knowledge source reads
    # (knowledge/limits.py). 270 rows train and 30 are held back; two rows a record would
    # make 135 + 15, three make 90 + 10, so three rows go in each record.
    info = wait_built(lab, make(lab, id="lab/stories", split="train", column="text")["id"])
    assert info.files[0]["stored_documents"] == {"train": 270, "val": 30}
    r = lab.client.post("/api/knowledge/preview", json={"dataset_id": info.id, "recipe": {"size": 600, "overlap": 80}})
    assert r.status_code == 200, r.text
    evidence = r.json()
    assert evidence["row_groups"] == {"rule": "consecutive_rows", "rows_per_record": 3}
    assert len(evidence["records"]) == 100
    assert evidence["records"][0]["rows"] == {"first": 1, "count": 3}
    assert evidence["records"][90]["rows"] == {"first": 271, "count": 3} and evidence["records"][90]["split"] == "val"
    snapshot = _knowledge(lab, info.id)
    _groups_follow_the_split(lab, info, snapshot, [story(i) for i in range(300)])
    # The blank lines inside a record are its text; those between records are not.
    totals = snapshot.totals
    assert totals.separator_characters == 2 * (90 - 1) + 2 * (10 - 1)
    assert sum(record.characters for record in snapshot.records) + totals.separator_characters == totals.characters
    # A chunk can cross a row boundary inside a record, keeping the blank line.
    assert any("\n\n" in chunk.text for chunk in snapshot.chunks)


def test_beside_other_documents_only_the_hub_rows_are_grouped(lab, site):
    # The validation split's 20 rows beside a note: 18 train, 2 held back.
    note = "The mast faces north east.\n\nThe radio sits on the shelf by the door, under the barometer."
    r = lab.client.post("/api/datasets", json={"name": "mixed", "sources": [
        {"type": "text", "title": "Field notes", "text": note},
        {"type": "hub", "config": "default", "id": "lab/stories", "split": "validation", "columns": ["title", "text"]},
    ]})  # fmt: skip
    info = wait_built(lab, r.json()["id"])
    snapshot = _knowledge(lab, info.id)
    # Few enough rows for one a record: the note keeps its two records as any document does.
    notes = [record for record in snapshot.records if record.origin == "prepared_document"]
    assert [(record.split, record.document, record.rows) for record in notes] == [
        ("train", "Field notes", None), ("val", "Field notes", None)]
    _groups_follow_the_split(lab, info, snapshot, [f"V{i}\nValid {i}." for i in range(20)])


def test_a_one_row_split_holds_back_a_record_of_no_rows(lab, site):
    budget = len(story(0).encode())
    info = wait_built(lab, make(lab, id="lab/stories", split="train", column="text", max_bytes=budget)["id"])
    snapshot = _knowledge(lab, info.id)
    assert [(record.split, record.text, record.rows.first, record.rows.count) for record in snapshot.records] == [
        ("train", story(0), 1, 1), ("val", "", 2, 0)]


def test_a_grouped_snapshot_is_saved_and_reopened_as_it_was_previewed(lab, site):
    from test_knowledge_jobs import finish

    info = wait_built(lab, make(lab, id="lab/stories", split="train", column="text")["id"])
    shown = lab.client.post("/api/knowledge/preview", json={"dataset_id": info.id}).json()
    r = lab.client.post("/api/knowledge/prepare", json={"dataset_id": info.id, "recipe": shown["recipe"],
                                                        "expected_digest": shown["digest"]})
    assert r.status_code == 202, r.text
    job = finish(lab, r.json()["id"])
    assert job["state"] == "complete", job
    assert lab.client.get(f"/api/knowledge/snapshots/{job['result_id']}").json() == shown


@pytest.mark.parametrize("damage", ["more_rows", "fewer_rows", "not_hub"])
def test_a_grouped_source_whose_row_counts_do_not_match_its_records_is_not_read(lab, site, damage):
    info = wait_built(lab, make(lab, id="lab/stories", split="train", column="text")["id"])
    manifest = lab.data_dir / "datasets" / info.id / "info.json"
    saved = json.loads(manifest.read_text())
    if damage == "not_hub":
        saved["sources"][0]["type"] = "folder"  # read a document a record: 300 are too many
    else:
        saved["files"][0]["stored_documents"]["train"] += 1 if damage == "more_rows" else -1
    manifest.write_text(json.dumps(saved))
    r = lab.client.post("/api/knowledge/preview", json={"dataset_id": info.id})
    expected = ("knowledge_record_limit", 413) if damage == "not_hub" else ("knowledge_source_unavailable", 409)
    assert (r.json()["error"]["code"], r.status_code) == expected, r.text


def test_a_dataset_without_a_hub_split_records_the_rule_it_always_did(lab):
    r = lab.client.post("/api/datasets", json={"name": "notes", "sources": [{"type": "text", "title": "n", "text": "x" * 200}]})
    info = wait_built(lab, r.json()["id"])
    assert info.split_rule == records.SPLIT_RULE and "hub_unit" not in info.split_rule


def test_cleaning_works_a_row_at_a_time_and_drops_rows_it_empties(lab, site):
    r = lab.client.post("/api/datasets", json={"name": "clean", "cleaning": [{"name": "min_length", "min_chars": 9}], "sources": [
        {"type": "hub", "config": "default", "id": "lab/stories", "split": "validation", "column": "text"},
    ]})  # fmt: skip
    info = wait_built(lab, r.json()["id"])
    assert info.status == "ready", info.error
    kept = [f"Valid {i}." for i in range(10, 20)]  # "Valid 0." to "Valid 9." are 8 characters
    assert info.files[0]["stored_documents"] == {"train": 9, "val": 1}
    assert load_split(lab.data_dir, info.id, "train") + "\n\n" + load_split(lab.data_dir, info.id, "val") == "\n\n".join(kept)
    assert not list((lab.data_dir / "datasets" / info.id).rglob(".hub-rows-*"))  # the cleaned copy is removed


def test_a_failed_request_with_an_old_separator_says_why_it_cannot_be_retried(lab, site):
    info = wait_built(lab, make(lab, id="lab/gated", split="train", column="text")["id"])
    assert info.status == "failed"
    kept = lab.data_dir / "datasets" / info.id / builds.REQUEST_FILE
    request = json.loads(kept.read_text(encoding="utf-8"))
    request["sources"][0]["join"] = " "  # as the "Between rows" choice could write it before
    kept.write_text(json.dumps(request), encoding="utf-8")
    r = lab.client.post(f"/api/datasets/{info.id}/retry")
    assert r.status_code == 409 and "document of its own" in r.json()["error"]["message"]


def test_a_separator_other_than_a_blank_line_is_refused(lab, site):
    r = lab.client.post("/api/datasets", json={"name": "hub", "sources": [
        {"type": "hub", "config": "default", "id": "lab/stories", "split": "validation", "column": "text", "join": " "},
    ]})  # fmt: skip
    assert r.status_code == 422 and "a document of its own" in r.text
    assert fetched_files(site) == []


def test_conversations_and_lists_of_texts_are_flattened(lab, site):
    info = wait_built(lab, make(lab, id="lab/chat", split="train", columns=["messages", "tags"])["id"])
    assert info.status == "ready", info.error
    assert text_of(lab, info.id).replace("|", "\n\n").startswith("user: Hi 0\nassistant: Hello 0\na\nb\n\nuser: Hi 1")


@pytest.mark.parametrize(
    ("source", "code", "words"),
    [
        ({"id": "lab/chat", "split": "train", "column": "picture"}, "hub_column_not_text", "an image"),
        ({"id": "lab/stories", "split": "train", "column": "score"}, "hub_column_not_text", "int64"),
        ({"id": "lab/stories", "split": "train", "column": "missing"}, "hub_column_not_found", "missing"),
        ({"id": "lab/script", "split": "train", "column": "text"}, "hub_no_parquet", "loading script"),
        ({"id": "lab/gated", "split": "train", "column": "text"}, "hub_gated", "gated"),
        ({"id": "lab/huge", "split": "train", "column": "text"}, "download_not_confirmed", "may fetch up to 60 MB"),
        ({"id": "lab/elsewhere", "split": "train", "column": "text"}, "fetch_failed", "not a public internet address"),
        ({"id": "lab/stories", "split": "test", "column": "text"}, "hub_split_not_found", "test"),
        ({"id": "lab/stories", "config": "nope", "split": "train", "column": "text"}, "hub_config_not_found", "nope"),
        ({"id": "lab/busy", "split": "train", "column": "text"}, "hub_busy", "busy or limiting"),
        ({"id": "lab/unconverted", "split": "train", "column": "text"}, "hub_no_parquet", "has not converted"),
    ],
)
def test_a_source_that_cannot_be_taken_fails_the_build_with_the_reason(lab, site, source, code, words):
    info = wait_built(lab, make(lab, **source)["id"])
    assert info.status == "failed" and info.error["code"] == code and words in info.error["message"], info.error
    if code != "fetch_failed":
        assert fetched_files(site) == []  # refused before any file was fetched
    if code == "hub_gated":
        assert site.requests == ["/api/datasets/lab/gated"]
    assert leftovers(lab) == []


def test_a_cut_in_the_second_file_takes_the_first_whole(lab, site):
    budget = len("\n\n".join(story(i) for i in range(150)).encode())
    info = wait_built(lab, make(lab, id="lab/stories", split="train", column="text", max_bytes=budget)["id"])
    (summary,) = info.sources
    assert (summary["rows"], summary["taken"], summary["bytes"]) == (150, "first 150 rows of 300", budget)
    assert summary["note"] == f"Stopped at the limit of {budget:,} bytes of text."
    assert fetched_files(site) == ["/storage/lab/stories/train/0000.parquet", "/storage/lab/stories/train/0001.parquet"]
    assert text_of(lab, info.id).replace("|", "\n\n") == "\n\n".join(story(i) for i in range(150))


def test_a_split_that_could_fetch_more_than_50_mb_is_refused_unconfirmed_fetching_nothing(lab, site):
    info = wait_built(lab, make(lab, id="lab/mixed", split="train", column="text")["id"])
    assert info.status == "failed" and info.error["code"] == "download_not_confirmed"
    assert "up to" in info.error["message"] and fetched_files(site) == []


def test_many_small_files_or_a_large_text_budget_need_confirming_too(lab, site, monkeypatch):
    sizes = [len(_BYTES[("lab/stories", "train", index)]) for index in range(3)]
    monkeypatch.setattr(hub, "FILE_LIMIT", max(sizes) + 1)  # no file is large, but together they are
    unconfirmed = wait_built(lab, make(lab, id="lab/stories", split="train", column="text")["id"])
    assert unconfirmed.error["code"] == "download_not_confirmed" and fetched_files(site) == []
    confirmed = wait_built(lab, make(lab, id="lab/stories", split="train", column="text", confirmed_bytes=sum(sizes))["id"])
    assert confirmed.status == "ready", confirmed.error
    monkeypatch.setattr(hub, "FILE_LIMIT", 50_000_000)
    budget = wait_built(lab, make(lab, id="lab/stories", split="validation", column="text", max_bytes=60_000_000)["id"])
    assert budget.status == "failed" and budget.error["code"] == "download_not_confirmed"


def test_a_renamed_dataset_is_built_under_its_current_name(lab, site):
    info = wait_built(lab, make(lab, id="lab/old-name", split="validation", column="text")["id"])
    assert info.status == "ready", info.error
    assert (info.sources[0]["hub_id"], info.sources[0]["renamed_from"]) == ("lab/stories", "lab/old-name")


def test_a_parquet_file_with_a_part_too_large_to_unpack_is_refused(lab, site, monkeypatch):
    from modellab.datasets import hub_rows as rows

    monkeypatch.setattr(rows, "LARGEST_PART", 100)
    info = wait_built(lab, make(lab, id="lab/stories", split="validation", column="text")["id"])
    assert info.status == "failed" and info.error["code"] == "hub_part_too_large", info.error
    assert leftovers(lab) == []


def test_cancelling_mid_decode_ends_the_child_promptly(lab, site, child_reads, monkeypatch):
    import multiprocessing

    import dataset_children

    monkeypatch.setattr(builds, "HUB_READ", dataset_children.sleeping_decode)
    bus = Recorder()
    made = create_dataset(lab.data_dir, "d", sources=[_source(id="lab/stories", split="validation", column="text")], bus=bus)
    deadline = time.monotonic() + 30
    while not any(event.get("stage") == "decode" for event in bus.events):  # the child has started decoding
        assert time.monotonic() < deadline, "the decode did not start"
        time.sleep(0.02)
    started = time.monotonic()
    builds.cancel_dataset(lab.data_dir, made.id)
    while [child for child in multiprocessing.active_children() if child.name == "modellab-dataset"]:
        assert time.monotonic() - started < 3, "the child was not ended"
        time.sleep(0.02)
    assert time.monotonic() - started < 1.5
    while leftovers(lab):
        assert time.monotonic() - started < 5, leftovers(lab)
        time.sleep(0.02)
    assert read_dataset(lab.data_dir, made.id).error["code"] == "dataset_cancelled"


def test_cancelling_a_build_mid_download_leaves_nothing_building(lab, site):
    bus = Recorder()
    made = create_dataset(lab.data_dir, "slow", sources=[_source(id="lab/slow", split="train", column="text")], bus=bus)
    deadline = time.monotonic() + 10
    while not any(event.get("stage") == "download" for event in bus.events):
        assert time.monotonic() < deadline, "the download did not start"
        time.sleep(0.02)
    r = lab.client.post(f"/api/datasets/{made.id}/cancel")
    assert r.status_code == 200 and r.json()["error"]["code"] == "dataset_cancelled"
    thread = builds._builds.get(made.id)
    assert thread is None  # no longer registered as building
    deadline = time.monotonic() + 5
    while leftovers(lab):  # the build's thread sees the stop and clears its staging folder
        assert time.monotonic() < deadline, leftovers(lab)
        time.sleep(0.02)
    site.release.set()
    assert read_dataset(lab.data_dir, made.id).status == "failed"
    assert delete_item(lab.client, "dataset", made.id).status_code == 200


def _source(**fields):
    from modellab.datasets.sources import HubSource

    return HubSource(type="hub", config="default", **fields)


def test_progress_is_published_while_downloading_and_decoding(lab, site):
    bus = Recorder()
    made = create_dataset(lab.data_dir, "d", sources=[_source(id="lab/stories", split="validation", column="text")], bus=bus)
    wait_built(lab, made.id)
    stages = {event["stage"] for event in bus.events if event["type"] == "dataset.progress"}
    assert {"download", "decode", "rows", "read"} <= stages
    rows = [event for event in bus.events if event.get("stage") == "rows"]
    assert (rows[-1]["done"], rows[-1]["total"]) == (20, 20)


@pytest.mark.parametrize("registered", [False, True])
def test_parquet_is_decoded_in_the_child_process(lab, site, child_reads, downloads_api, monkeypatch, registered):
    options = {}
    if registered:
        monkeypatch.setattr(hub, "FILE_LIMIT", 1)
        options["confirmed_bytes"] = len(_BYTES[("lab/stories", "validation", 0)])
    info = wait_built(lab, make(lab, id="lab/stories", split="validation", column="text", **options)["id"], timeout=60)
    assert info.status == "ready", info.error
    assert info.sources[0]["rows"] == 20


def test_a_hub_source_takes_no_options_it_does_not_know(lab, site):
    def post(**source):
        body = {"name": "x", "sources": [{"type": "hub", "id": "lab/stories", "config": "default", "split": "train", **source}]}
        return lab.client.post("/api/datasets", json=body)

    assert post(column="text", allow_private=True).status_code == 422
    assert post(column="text", columns=["text"]).status_code == 422
    assert post().status_code == 422
    assert post(column="text", max_bytes=20_000_000_001).status_code == 422  # over the per-dataset cap
    assert post(column="text", id="../x").status_code == 422
    assert site.requests == []


# ---------------------------------------------------------------- nothing on its own


def test_nothing_is_requested_when_the_lab_starts_or_lists_datasets(site, tmp_path):
    from fastapi.testclient import TestClient

    from conftest import TEST_HOSTS

    with TestClient(create_app(tmp_path / "data", allowed_hosts=TEST_HOSTS)) as client:
        assert client.get("/api/datasets").status_code == 200
        assert client.get("/api/system").status_code == 200
    assert site.requests == []


def test_the_server_does_not_import_pyarrow_until_a_hub_dataset_is_read():
    code = "import sys, modellab.datasets.routes, modellab.datasets.builds; assert 'pyarrow' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


# ---------------------------------------------------------------- the rules for text


def test_what_counts_as_text():
    assert hub_rows.describe_column(STRING) == ("string", "text")
    assert hub_rows.describe_column({"dtype": "large_string", "_type": "Value"})[0] == "string"
    assert hub_rows.describe_column({"_type": "List", "feature": STRING})[0] == "strings"
    assert hub_rows.describe_column([STRING])[0] == "strings"
    assert hub_rows.describe_column({"_type": "Sequence", "feature": {"role": STRING, "content": STRING}})[0] == "chat"
    assert hub_rows.describe_column({"_type": "ClassLabel", "names": ["a"]}) == (None, "not text (a class label)")
    assert hub_rows.describe_column({"_type": "Audio"}) == (None, "not text (audio)")
    assert hub_rows.describe_column({"a": STRING}) == (None, "not text (a record of several fields)")
    assert hub_rows.describe_column([{"dtype": "float32", "_type": "Value"}])[0] is None


def test_how_cells_are_flattened():
    assert hub_rows.flatten(None, "string") == "" and hub_rows.flatten("a\x00b", "string") == "ab"
    assert hub_rows.flatten(["a", None, "", "b"], "strings") == "a\nb"
    turns = {"role": ["user", "assistant"], "content": ["Hi", "Hello"]}  # stored as a record of lists
    assert hub_rows.flatten(turns, "chat") == "user: Hi\nassistant: Hello"
    assert hub_rows.flatten([{"role": "user", "content": None}, {"role": "system", "content": "Be kind"}], "chat") == "system: Be kind"
    assert hub_rows.passage({"a": "x", "b": "", "c": "z"}, [("a", "string"), ("b", "string"), ("c", "string")]) == "x\nz"


# ---------------------------------------------------------------- fix round 2


def test_files_are_fetched_at_the_conversions_commit(lab, site):
    info = wait_built(lab, make(lab, id="lab/stories", split="validation", column="text")["id"])
    assert info.sources[0]["parquet_revision"] == CONVERSION
    resolved = [path for path in site.requests if "/resolve/" in path]
    assert resolved == [f"/datasets/lab/stories/resolve/{CONVERSION}/default/validation/0000.parquet"]


@pytest.mark.parametrize("dataset_id", ["lab/norev-busy", "lab/norev-json"])
def test_a_conversion_commit_the_hub_will_not_give_does_not_fail_the_build(lab, site, dataset_id):
    info = wait_built(lab, make(lab, id=dataset_id, split="validation", column="text")["id"])
    assert info.status == "ready", info.error
    (summary,) = info.sources
    assert summary["parquet_revision"] is None and "could not be found" in summary["note"]
    assert summary["parquet_files"][0]["url"].endswith("/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet")


@pytest.mark.parametrize(
    ("retry_after", "words"),
    [("0" * 7000 + "30", " The Hub asks for 30 seconds' wait."), (None, ""), ("30", " The Hub asks for 30 seconds' wait."), ("86401", " The Hub asks to be tried again later."),
     ("9" * 7000, " The Hub asks to be tried again later."), ("soon", ""), ("Wed, 01 Jan 2020 00:00:00 GMT", " The Hub asks for 0 seconds' wait.")],
)  # fmt: skip
def test_retry_after_becomes_words_whatever_it_holds(retry_after, words):
    assert hub._wait(retry_after) == words


def test_retry_after_as_a_date_counts_down_to_it():
    from datetime import UTC, datetime, timedelta
    from email.utils import format_datetime

    when = format_datetime(datetime.now(UTC) + timedelta(seconds=120), usegmt=True)
    assert hub._wait(when) in (" The Hub asks for 119 seconds' wait.", " The Hub asks for 120 seconds' wait.")


def test_a_conversation_column_of_records_that_are_not_lists_is_not_text(lab, site):
    detail = lab.client.get("/api/hub/datasets/lab/odd-chat", headers=PAGE).json()
    assert detail["preview"]["rows"][0] == {"messages": ""}
    info = wait_built(lab, make(lab, id="lab/odd-chat", split="train", column="messages")["id"])
    assert info.status == "failed" and info.error["code"] == "hub_no_text", info.error
    assert hub_rows.flatten({"role": 1, "content": 2}, "chat") == ""
    assert hub_rows.flatten({"role": ["a"], "content": ["x", "y"]}, "chat") == ""


def test_the_default_configuration_is_the_same_for_checking_and_previewing(lab, site):
    # /splits lists b (split test) first; /info lists a (split train) first.
    r = lab.client.get("/api/hub/datasets/lab/two-configs", params={"split": "test"}, headers=PAGE)
    assert r.status_code == 200, r.text
    assert (r.json()["preview"]["config"], r.json()["preview"]["split"]) == ("b", "test")
    preview = lab.client.get("/api/hub/datasets/lab/two-configs", headers=PAGE).json()["preview"]
    assert (preview["config"], preview["split"]) == ("b", "test")


def test_chunks_are_matched_to_top_level_columns_by_the_schema():
    schema = pyarrow.schema([
        ("a", pyarrow.struct([("b", pyarrow.string()), ("c", pyarrow.int64())])),
        ("a.b", pyarrow.string()),
        ("m", pyarrow.list_(pyarrow.struct([("role", pyarrow.string()), ("content", pyarrow.string())]))),
        ("z", pyarrow.string()),
    ])  # fmt: skip
    assert hub_rows.chosen_chunks(schema, {"a.b"}, 6) == {2}
    assert hub_rows.chosen_chunks(schema, {"a"}, 6) == {0, 1}
    assert hub_rows.chosen_chunks(schema, {"m", "z"}, 6) == {3, 4, 5}
    assert hub_rows.chosen_chunks(schema, {"z"}, 7) is None  # counts that do not fit: check every chunk
    buffer = io.BytesIO()
    pyarrow.parquet.write_table(pyarrow.table({"a.b": ["x"], "a": [{"b": "y", "c": 1}]}), buffer)
    metadata = pyarrow.parquet.ParquetFile(io.BytesIO(buffer.getvalue())).metadata
    assert [metadata.row_group(0).column(i).path_in_schema for i in range(3)] == ["a.b", "a.b", "a.c"]  # why paths cannot tell


# ---------------------------------------------------------------- large files, through downloads


@pytest.fixture
def downloads_api(lab):
    """The lab's download manager, with short waits and no disk reserve."""
    from modellab.downloads import service as dl

    service = dl.open_service(lab.data_dir, None, backoff_first=0.05, reserve_bytes=0, free_bytes=lambda path: 10**12)
    service.start_scheduler()
    lab.app.state.downloads = service
    yield service
    dl.close_service(lab.data_dir)


def test_a_split_with_files_over_the_limit_is_downloaded_once_confirmed(lab, site, downloads_api, monkeypatch):
    monkeypatch.setattr(hub, "FILE_LIMIT", 1000)  # every fixture file is "large": each comes through a download
    sizes = [len(_BYTES[("lab/stories", "train", index)]) for index in range(3)]
    unconfirmed = wait_built(lab, make(lab, id="lab/stories", split="train", column="text")["id"])
    assert unconfirmed.status == "failed" and unconfirmed.error["code"] == "download_not_confirmed"
    assert f"{sum(sizes):,} would allow every file" in unconfirmed.error["hint"]
    assert "a file at a time until the text limit is reached" in unconfirmed.error["message"]
    site.requests.clear()
    info = wait_built(lab, make(lab, id="lab/stories", split="train", column="text", confirmed_bytes=sum(sizes))["id"])
    assert info.status == "ready", info.error
    assert text_of(lab, info.id).replace("|", "\n\n") == "\n\n".join(story(i) for i in range(300))
    # The checksums come from the Hub's file tree at the conversion's commit, one request.
    assert [path for path in site.requests if "/tree/" in path] == [f"/api/datasets/lab/stories/tree/{CONVERSION}/default/train"]
    downloads = downloads_api.for_dataset(info.id)
    assert [d["total_bytes"] for d in downloads] == sizes and all(d["state"] == "completed" for d in downloads)
    for download in downloads:
        detail = downloads_api.detail(download["id"])
        assert detail["integrity"]["verified"] is True
        assert download["placed"] == "removed" and not (lab.data_dir / download["file_path"]).exists()  # its text is kept
    (summary,) = info.sources
    assert all(entry.get("downloaded") and len(entry["sha256"]) == 64 for entry in summary["parquet_files"])


def test_a_downloaded_hub_file_with_the_wrong_checksum_needs_attention(lab, site, downloads_api, monkeypatch):
    from modellab.datasets import store

    monkeypatch.setattr(hub, "FILE_LIMIT", 1000)
    monkeypatch.setitem(DATASETS["lab/stories"], "oids", {0: "0" * 64})
    size = len(_BYTES[("lab/stories", "validation", 0)])
    made = make(lab, id="lab/stories", split="validation", column="text", confirmed_bytes=size)
    deadline = time.monotonic() + 10
    while not downloads_api.for_dataset(made["id"]) or downloads_api.for_dataset(made["id"])[0]["state"] != "needs_attention":
        assert time.monotonic() < deadline
        time.sleep(0.02)
    (download,) = downloads_api.for_dataset(made["id"])
    assert download["error"]["code"] == "checksum_mismatch"
    assert store.read_dataset(lab.data_dir, made["id"]).status == "building"  # waiting: the person can retry or cancel
    assert lab.client.post(f"/api/datasets/{made['id']}/cancel").status_code == 200


def test_dataset_retry_leaves_a_stale_download_checksum_behind(lab, site, downloads_api, monkeypatch):
    from test_runs_api import wait_for

    monkeypatch.setattr(hub, "FILE_LIMIT", 1)
    fixture = DATASETS["lab/stories"]
    monkeypatch.setitem(fixture, "current_commit", "b" * 40)
    monkeypatch.setitem(fixture, "oids", {0: "a" * 64})
    size = len(_BYTES[("lab/stories", "validation", 0)])
    made = make(lab, id="lab/stories", split="validation", column="text", confirmed_bytes=size)
    dataset_id = made["id"]
    try:
        wait_for(lambda: any(d["state"] == "needs_attention" for d in downloads_api.for_dataset(dataset_id)))
        (stale,) = downloads_api.for_dataset(dataset_id)
        assert stale["error"]["code"] == "checksum_mismatch"
        assert lab.client.post(f"/api/datasets/{dataset_id}/cancel").status_code == 200
        # The new listing has no published digest for this file at B.
        monkeypatch.setitem(fixture, "oids", {0: None})
        site.requests.clear()
        assert lab.client.post(f"/api/datasets/{dataset_id}/retry").status_code == 200
        info = wait_built(lab, dataset_id, timeout=5)
        assert info.status == "ready", info.error
        assert "Valid 0." in text_of(lab, dataset_id)
        old, replacement = downloads_api.for_dataset(dataset_id)
        assert old["id"] == stale["id"] and old["state"] == "needs_attention"
        assert downloads_api.detail(old["id"])["integrity"]["sha256_expected"] == "a" * 64
        assert replacement["state"] == "completed" and replacement["url"] == old["url"]
        assert downloads_api.detail(replacement["id"])["integrity"]["sha256_expected"] is None
        assert len([path for path in site.requests if "/tree/" in path]) == 1
    finally:
        if read_dataset(lab.data_dir, dataset_id).status == "building":
            lab.client.post(f"/api/datasets/{dataset_id}/cancel")
    assert delete_item(lab.client, "dataset", dataset_id).status_code == 200
    assert downloads_api.get(stale["id"])["state"] == "cancelled"


@pytest.mark.parametrize("matching_bytes", [True, False])
def test_dataset_retry_checks_a_completed_size_only_file_against_a_new_digest(
    lab, site, downloads_api, monkeypatch, matching_bytes
):
    from modellab.datasets import builds

    monkeypatch.setattr(hub, "FILE_LIMIT", 1)
    fixture = DATASETS["lab/stories"]
    file_key = ("lab/stories", "validation", 0)
    first = parquet({"text": ["A" * 80]})
    later = first if matching_bytes else parquet({"text": ["B" * 80]})
    assert len(first) == len(later)
    monkeypatch.setitem(_BYTES, file_key, first)
    monkeypatch.setitem(fixture, "oids", {0: None})
    write_json = builds._write_json

    def fail_ready(path, value, **kwargs):
        if value.get("status") == "ready":
            raise OSError("interrupted ready write")
        write_json(path, value, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builds, "_write_json", fail_ready)
        made = make(lab, id="lab/stories", split="validation", column="text", confirmed_bytes=len(first))
        assert wait_built(lab, made["id"]).status == "failed"
    (original,) = downloads_api.for_dataset(made["id"])
    integrity = downloads_api.detail(original["id"])["integrity"]
    assert original["state"] == "completed" and original["placed"] is None
    assert integrity["sha256_expected"] is None and integrity["sha256_actual"] == hashlib.sha256(first).hexdigest()

    digest = hashlib.sha256(later).hexdigest()
    monkeypatch.setitem(_BYTES, file_key, later)
    monkeypatch.setitem(fixture, "oids", {0: digest})
    site.requests.clear()
    assert lab.client.post(f"/api/datasets/{made['id']}/retry").status_code == 200
    info = wait_built(lab, made["id"])
    assert info.status == "ready", info.error
    assert ("A" if matching_bytes else "B") * 10 in text_of(lab, info.id)
    assert info.sources[0]["parquet_files"][0]["sha256"] == digest
    downloads = downloads_api.for_dataset(info.id)
    assert len(downloads) == (1 if matching_bytes else 2)
    assert downloads_api.detail(downloads[-1]["id"])["integrity"]["sha256_actual"] == digest
    assert len([path for path in site.requests if "/resolve/" in path]) == (0 if matching_bytes else 1)
    assert len([path for path in site.requests if "/tree/" in path]) == 1
    if not matching_bytes:
        held = lab.data_dir / original["file_path"]
        assert held.is_file()
        assert delete_item(lab.client, "dataset", info.id).status_code == 200
        assert not held.exists()


def test_a_confirmed_split_that_would_not_fit_on_the_disk_is_refused_before_anything_is_fetched(lab, site, monkeypatch):
    from modellab.downloads import service as dl

    service = dl.open_service(lab.data_dir, None, reserve_bytes=1_000_000, free_bytes=lambda path: 1_000_000 + 1_000)
    service.start_scheduler()
    lab.app.state.downloads = service
    try:
        monkeypatch.setattr(hub, "FILE_LIMIT", 1000)
        sizes = sum(len(_BYTES[("lab/stories", "train", index)]) for index in range(3))
        body = {"name": "hub", "sources": [{"type": "hub", "config": "default", "id": "lab/stories", "split": "train",
                                            "column": "text", "confirmed_bytes": sizes}]}  # fmt: skip
        r = lab.client.post("/api/datasets", json=body)
        assert r.status_code == 507 and r.json()["error"]["code"] == "disk_low"
        assert "the lab always leaves 1 MB" in r.json()["error"]["message"] and site.requests == []
    finally:
        dl.close_service(lab.data_dir)


def test_a_split_far_larger_than_the_cap_gives_a_small_text_a_file_at_a_time(lab, site, monkeypatch):
    sizes = [len(_BYTES[("lab/stories", "train", index)]) for index in range(3)]
    monkeypatch.setattr(hub, "FILE_LIMIT", 100)  # its files together need confirming
    monkeypatch.setenv("MODELLAB_MAX_DATASET_BYTES", str(sizes[0] + 50))  # the split is far over the cap
    made = make(lab, id="lab/stories", split="train", column="text", max_bytes=500, confirmed_bytes=sum(sizes) * 10)
    info = wait_built(lab, made["id"])
    assert info.status == "ready", info.error
    assert fetched_files(site) == ["/storage/lab/stories/train/0000.parquet"]  # only what the text needed


def test_the_confirmed_bytes_stop_the_taking_before_a_file_that_would_pass_them(lab, site, monkeypatch):
    sizes = [len(_BYTES[("lab/stories", "train", index)]) for index in range(3)]
    monkeypatch.setattr(hub, "FILE_LIMIT", 100)
    made = make(lab, id="lab/stories", split="train", column="text", confirmed_bytes=sizes[0] + sizes[1] // 2)
    info = wait_built(lab, made["id"])
    assert info.status == "ready", info.error
    assert info.sources[0]["note"].startswith("Stopped before file 2 of 3: it would pass the")
    assert fetched_files(site) == ["/storage/lab/stories/train/0000.parquet"]


def test_a_confirmation_below_the_first_file_says_so_with_both_numbers(lab, site, monkeypatch):
    first = len(_BYTES[("lab/stories", "train", 0)])
    monkeypatch.setattr(hub, "FILE_LIMIT", 100)
    info = wait_built(lab, make(lab, id="lab/stories", split="train", column="text", confirmed_bytes=first - 1)["id"])
    assert info.error["code"] == "download_not_confirmed"
    assert f"at most {first - 1:,} bytes" in info.error["message"] and f"{first:,} bytes" in info.error["message"]


def test_a_confirmation_is_the_most_a_source_may_fetch_even_when_none_was_needed(lab, site):
    sizes = [len(_BYTES[("lab/stories", "train", index)]) for index in range(3)]
    info = wait_built(lab, make(lab, id="lab/stories", split="train", column="text", confirmed_bytes=sizes[0])["id"])
    assert info.status == "ready" and info.sources[0]["note"].startswith("Stopped before file 2 of 3")
    assert fetched_files(site) == ["/storage/lab/stories/train/0000.parquet"]


def test_hub_originals_survive_failed_ready_write(lab, site, downloads_api, monkeypatch):
    from modellab.datasets import builds

    monkeypatch.setattr(hub, "FILE_LIMIT", 1000)
    sizes = [len(_BYTES[("lab/stories", "train", index)]) for index in range(3)]
    real_write = builds._write_json

    def fail_ready(path, value, **kwargs):
        if value.get("status") == "ready":
            raise OSError("interrupted ready write")
        real_write(path, value, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builds, "_write_json", fail_ready)
        info = wait_built(lab, make(lab, id="lab/stories", split="train", column="text", confirmed_bytes=sum(sizes))["id"])
    assert info.status == "failed"
    downloads = downloads_api.for_dataset(info.id)
    assert len(downloads) == 3
    for entry in downloads:
        assert entry["placed"] is None
        assert (lab.data_dir / entry["file_path"]).is_file()
    assert lab.client.post(f"/api/datasets/{info.id}/retry").status_code == 200
    assert wait_built(lab, info.id).status == "ready"
    assert [entry["id"] for entry in downloads_api.for_dataset(info.id)] == [entry["id"] for entry in downloads]


@pytest.mark.parametrize("interruption", ["before_record", "after_record", "after_removal"])
def test_restart_finishes_retiring_hub_files_for_a_ready_dataset(lab, site, downloads_api, monkeypatch, tmp_path, interruption):
    import shutil

    from fastapi.testclient import TestClient
    from modellab.app import create_app
    from tests.conftest import TEST_HOSTS

    monkeypatch.setattr(hub, "FILE_LIMIT", 1000)
    size = len(_BYTES[("lab/stories", "validation", 0)])
    interrupted = tmp_path / "interrupted"
    placed, drop_file = downloads_api.placed, downloads_api.drop_file

    def record(download_id, where, how):
        if interruption == "before_record":
            shutil.copytree(lab.data_dir, interrupted)
        placed(download_id, where, how)
        if interruption == "after_record":
            shutil.copytree(lab.data_dir, interrupted)

    def drop(download_id, completed):
        drop_file(download_id, completed)
        if interruption == "after_removal":
            shutil.copytree(lab.data_dir, interrupted)

    monkeypatch.setattr(downloads_api, "placed", record)
    monkeypatch.setattr(downloads_api, "drop_file", drop)
    info = wait_built(lab, make(lab, id="lab/stories", split="validation", column="text", confirmed_bytes=size)["id"])
    assert info.status == "ready"
    assert downloads_api.for_dataset(info.id)[0]["placed"] == "removed"
    requests = list(site.requests)
    app = create_app(interrupted, allowed_hosts=TEST_HOSTS)
    with TestClient(app) as client:
        assert client.get(f"/api/datasets/{info.id}").json()["status"] == "ready"
        entry, = app.state.downloads.for_dataset(info.id)
        assert entry["placed"] == "removed"
        assert not (interrupted / entry["file_path"]).exists()
    assert site.requests == requests

@pytest.mark.parametrize(("listed", "recorded"), [
    ("refs/convert/parquet", CONVERSION),
    ("refs%2fconvert%2fparquet", CONVERSION),
    ("%72efs%2fcon%76ert/parquet", CONVERSION),
    (CONVERSION, CONVERSION),
    ("b" * 40, "b" * 40),
    ("main", None),
])
def test_provenance_records_the_commit_of_the_fetched_url(lab, site, monkeypatch, listed, recorded):
    monkeypatch.setitem(DATASETS["lab/stories"], "listed_ref", listed)
    info = wait_built(lab, make(lab, id="lab/stories", split="validation", column="text")["id"])
    assert info.status == "ready", info.error
    summary = info.sources[0]
    assert summary["parquet_revision"] == recorded
    assert f"/resolve/{recorded or listed}/" in summary["parquet_files"][0]["url"]
    if recorded is None:
        assert "commit" in summary["note"]


def test_missing_file_at_pinned_conversion_gives_a_recovery_hint(lab, site, monkeypatch):
    monkeypatch.setitem(DATASETS["lab/stories"], "conversion_changed", True)
    info = wait_built(lab, make(lab, id="lab/stories", split="validation", column="text")["id"])
    assert info.status == "failed"
    assert "conversion" in info.error["hint"].lower() and "again" in info.error["hint"].lower()
    assert len([path for path in site.requests if "/resolve/" in path]) == 1

def test_retrying_dataset_refreshes_a_missing_large_hub_file(lab, site, downloads_api, monkeypatch):
    monkeypatch.setattr(hub, "FILE_LIMIT", 1000)
    fixture = DATASETS["lab/stories"]
    monkeypatch.setitem(fixture, "conversion_changed", True)
    size = len(_BYTES[("lab/stories", "validation", 0)])
    made = make(lab, id="lab/stories", split="validation", column="text", confirmed_bytes=size)
    deadline = time.monotonic() + 10
    while not (downloads := downloads_api.for_dataset(made["id"])) or downloads[0]["state"] != "needs_attention":
        assert time.monotonic() < deadline
        time.sleep(0.02)
    error = downloads[0]["error"]
    assert error["code"] == "not_found"
    assert lab.client.post(f"/api/datasets/{made['id']}/cancel").status_code == 200
    # Only the person's request obtains another listing and starts a new download.
    new_commit = "f" * 40
    monkeypatch.setitem(fixture, "current_commit", new_commit)
    assert lab.client.post(f"/api/datasets/{made['id']}/retry").status_code == 200
    info = wait_built(lab, made["id"])
    assert info.status == "ready", info.error
    assert info.sources[0]["parquet_revision"] == new_commit
    assert [path.split("/resolve/")[1].split("/")[0] for path in site.requests if "/resolve/" in path] == [CONVERSION, new_commit]
    assert all(word in error["hint"].lower() for word in ["cancel", "retry", "conversion"])

def test_managed_file_checksums_match_the_fetched_commit_and_path(lab, site, downloads_api, monkeypatch):
    from test_runs_api import wait_for

    monkeypatch.setattr(hub, "FILE_LIMIT", 1)
    dataset = "lab/stories"
    revisions = [CONVERSION, "b" * 40, CONVERSION, "main"]
    paths = ["default/train/0000.parquet", "default/train/0001.parquet",
             "elsewhere/train/0002.parquet", "default/train/0001.parquet"]
    listed, versions = [], {}
    for index, (revision, path) in enumerate(zip(revisions, paths, strict=True)):
        target = f"{revision}/{path}"
        # A/0001 and B/0001 contain different valid files. A/elsewhere/0002
        # and A/default/0002 also differ, despite sharing the filename.
        data = _BYTES[(dataset, "train", 0)] if index == 0 else parquet({"text": [f"edition {index}"]})
        versions[target] = data
        listed.append({"config": "default", "split": "train", "filename": path.rsplit("/", 1)[-1],
                       "url": f"{site.base}/datasets/{dataset}/resolve/{target}", "size": len(data)})
    monkeypatch.setitem(DATASETS[dataset], "file_versions", versions)
    monkeypatch.setitem(DATASETS[dataset], "lie", ("/parquet", {"parquet_files": listed}))
    made = make(lab, id=dataset, split="train", column="text", confirmed_bytes=sum(map(len, versions.values())))
    try:
        # A wrong digest makes the manager wait indefinitely for human attention.
        wait_for(lambda: read_dataset(lab.data_dir, made["id"]).status != "building" or
                 any(d["state"] == "needs_attention" for d in downloads_api.for_dataset(made["id"])))
        info = read_dataset(lab.data_dir, made["id"])
        assert info.status == "ready", [d["error"] for d in downloads_api.for_dataset(made["id"])]
        files = info.sources[0]["parquet_files"]
        expected = {f"{site.base}/datasets/{dataset}/resolve/{target}":
                    hashlib.sha256(data).hexdigest() if target == f"{CONVERSION}/{paths[0]}" else None
                    for target, data in versions.items()}
        assert {file["url"]: file.get("sha256") for file in files} == expected
        assert info.sources[0]["parquet_revision"] is None
        assert [p for p in site.requests if "/tree/" in p] == [f"/api/datasets/{dataset}/tree/{CONVERSION}/default/train"]
    finally:
        if read_dataset(lab.data_dir, made["id"]).status == "building":
            lab.client.post(f"/api/datasets/{made['id']}/cancel")


def test_the_committed_row_rule_dataset_reads_three_rows_a_record(lab):
    # `fixtures/hub_row_groups_dataset/` is the 300-row `lab/stories` train split, made by
    # this file's fixture Hub on 21 December 2026; the knowledge screen's browser test
    # (e2e/knowledge-hub-rows.spec.ts) reads it.
    fixture = Path(__file__).parent / "fixtures" / "hub_row_groups_dataset"
    manifest = json.loads((fixture / "info.json").read_text(encoding="utf-8"))
    shutil.copytree(fixture, lab.data_dir / "datasets" / manifest["id"])
    snapshot = _knowledge(lab, manifest["id"])
    assert snapshot.row_groups.rows_per_record == 3 and len(snapshot.records) == 100
    assert [(record.split, record.rows.first, record.rows.count) for record in snapshot.records[89:91]] == [
        ("train", 268, 3), ("val", 271, 3)]


def test_an_import_of_a_row_rule_export_of_many_rows_is_refused_saying_why(lab, site, tmp_path):
    # An import keeps a document for each row and is not grouped (docs/knowledge-base-lab.md,
    # "A Hub split's rows in a knowledge source"): the refusal says so, and what reads them in groups.
    made = wait_built(lab, make(lab, id="lab/stories", split="train", column="text")["id"])
    folder = tmp_path / "exported"
    assert lab.client.post(f"/api/datasets/{made.id}/export", json={"folder": str(folder)}).status_code == 200
    again = lab.client.post("/api/datasets", json={"name": "again", "sources": [{"type": "folder", "path": str(folder)}]})
    restored = wait_built(lab, again.json()["id"])
    assert restored.status == "ready", restored.error
    # The import keeps the rows as the export held them, under the rule for kept rows (no `hub_unit`).
    assert "hub_unit" not in restored.split_rule and "imported_from" in restored.sources[0]
    r = lab.client.post("/api/knowledge/preview", json={"dataset_id": restored.id})
    assert r.status_code == 413, r.text
    error = r.json()["error"]
    assert error["code"] == "knowledge_record_limit"
    assert error["message"] == (
        "This dataset holds more than 128 documents, the most a knowledge source reads: it was imported from an "
        "export, and the import keeps each row taken from a Hugging Face Hub split as a document of its own.")
    assert error["hint"] == ("Only a dataset made from the Hub split itself is read in groups of rows. Make the dataset "
                             "from the Hub again, or import an export of fewer rows.")


def test_two_hub_splits_of_very_different_sizes_beside_a_note_are_grouped_alike_and_apart(lab, site):
    # 300 rows (270 + 30) and 20 rows (18 + 2) beside a note (two records): two rows a record
    # would be 135 + 15 + 9 + 1 + 2 = 162 records, three are 90 + 10 + 6 + 1 + 2 = 109.
    r = lab.client.post("/api/datasets", json={"name": "two splits", "sources": [
        {"type": "hub", "config": "default", "id": "lab/stories", "split": "train", "columns": ["text"]},
        {"type": "text", "title": "Field notes", "text": "The mast faces north east.\n\nThe radio sits on the shelf."},
        {"type": "hub", "config": "default", "id": "lab/stories", "split": "validation", "columns": ["title", "text"]},
    ]})  # fmt: skip
    info = wait_built(lab, r.json()["id"])
    assert info.status == "ready", info.error
    snapshot = _knowledge(lab, info.id)
    assert snapshot.row_groups.rows_per_record == 3 and len(snapshot.records) == 109
    by_split = {"lab/stories (default, train)": [story(i) for i in range(300)],
                "lab/stories (default, validation)": [f"V{i}\nValid {i}." for i in range(20)]}
    for label, rows in by_split.items():
        entry = next(item for item in info.files if item["path"] == label)
        grouped = [record for record in snapshot.records if record.document == label]
        assert all(record.origin == "hub_rows" for record in grouped)
        numbered = []
        for record in grouped:
            first, count = record.rows.first, record.rows.count
            assert 1 <= count <= 3 and record.text == "\n\n".join(rows[first - 1:first - 1 + count])
            assert (record.split == "val") == (first > entry["stored_documents"]["train"])
            assert first + count - 1 <= entry["stored_documents"]["train"] or first > entry["stored_documents"]["train"]
            numbered.extend(range(first, first + count))
        assert numbered == list(range(1, len(rows) + 1))
    assert [record.split for record in snapshot.records if record.document == "Field notes"] == ["train", "val"]
    assert sum(record.characters for record in snapshot.records) + snapshot.totals.separator_characters == snapshot.totals.characters


def test_grouped_rows_are_numbered_among_the_rows_the_dataset_kept(lab, site):
    # Cleaning drops the ten shortest rows ("V0\nValid 0." to "V9\nValid 9.", 11 characters):
    # the first row kept, the Hub's eleventh, is row 1 of the dataset and of its record.
    r = lab.client.post("/api/datasets", json={"name": "cleaned", "cleaning": [{"name": "min_length", "min_chars": 12}],
                                               "sources": [{"type": "hub", "config": "default", "id": "lab/stories",
                                                            "split": "validation", "columns": ["title", "text"]}]})
    info = wait_built(lab, r.json()["id"])
    assert info.status == "ready", info.error
    snapshot = _knowledge(lab, info.id)
    assert [(record.rows.first, record.text) for record in snapshot.records[:2]] == [(1, "V10\nValid 10."), (2, "V11\nValid 11.")]
