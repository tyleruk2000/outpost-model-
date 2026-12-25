import hashlib
import os
import re
import sys
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path

import pytest


def runtime(tmp_path, **kw):
    from modellab.recorder.runtime import DockerRuntime

    return DockerRuntime(tmp_path / "state", **kw)


def test_remote_docker_endpoint_never_used(tmp_path, monkeypatch):
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    monkeypatch.setenv("DOCKER_HOST", "tcp://127.0.0.1:2375")
    with pytest.raises(ValueError, match="Unix"):
        runtime(tmp_path)._endpoint()


def test_missing_model_store_or_preparation_cannot_launch(tmp_path):
    rt = runtime(tmp_path)
    (tmp_path / "captures").mkdir()
    with pytest.raises((RuntimeError, ValueError, FileNotFoundError)):
        rt.start("demo", "local:t", tmp_path / "captures", tmp_path / "missing")
    assert not (tmp_path / "state" / "active.json").exists()


def test_unprepared_runtime_cannot_use_retargeted_handle(tmp_path):
    from modellab.recorder.runtime import RuntimeHandle

    rt = runtime(tmp_path)
    handle = RuntimeHandle("demo", "a"*32)
    with pytest.raises(ValueError):
        rt.stop(replace(handle, session_id="other"))
    with pytest.raises(ValueError):
        rt.control(handle, "status", {})


def local_fixture_images(rt, endpoint):
    """Resolve installed images before any fixture allocation. Preparation verifies Outpost's archive."""
    refs = (os.environ.get("MODELLAB_TEST_RECORDER_OUTPOST_IMAGE", rt.outpost_image),
            os.environ.get("MODELLAB_TEST_RECORDER_FIXTURE_BASE", "node:26-bookworm-slim"))
    images = [rt._inspect(endpoint, "image", ref) for ref in refs]
    assert all(image["Os"] == "linux" and re.fullmatch(r"sha256:[0-9a-f]{64}", image["Id"]) for image in images)
    assert not images[1]["Config"].get("Volumes"), "Use a cached Node base without automatic volumes."
    return images[0]["Id"], images[1]["Id"]


@contextmanager
def local_fixture_image(rt, endpoint, source, base):
    """Assemble from an exact local image without invoking a builder or registry."""
    nonce = uuid.uuid4().hex
    name = "modellab-rec-testprep-" + nonce
    key = "io.modellab.recorder.test"
    config = source / "docker-config"
    config.mkdir(mode=0o700)
    def docker(*args):
        return rt._docker(endpoint, "--config", str(config), *args, timeout=30)
    image = None
    try:
        cid = docker("container", "create", "--name", name, "--network=none", "--pull=never",
                     "--label", key+"="+nonce, "--entrypoint", "/bin/true", base)
        assert re.fullmatch(r"[0-9a-f]{64}", cid)
        for filename, target in (("fixture.cjs", "/fixture.cjs"), ("ollama", "/bin/ollama")):
            docker("container", "cp", str(source/filename), cid+":"+target)
        image = docker("container", "commit", "--change", "LABEL "+key+"="+nonce, cid)
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", image)
        built = rt._inspect(endpoint, "image", image)
        # Some Docker image stores omit the historical Parent field.
        layers = rt._inspect(endpoint, "image", base)["RootFS"]["Layers"]
        assert built["RootFS"]["Layers"][:-1] == layers
        assert built["Config"]["Labels"][key] == nonce
        yield image
    finally:
        item = rt._inspect(endpoint, "container", name, optional=True)
        if item:
            assert item["Image"] == base and item["Config"]["Labels"][key] == nonce
            docker("container", "rm", item["Id"])
        if image:
            remove_fixture_image(rt, endpoint, docker, image, nonce)


def remove_fixture_image(rt, endpoint, docker, image, nonce):
    item = rt._inspect(endpoint, "image", image, optional=True)
    if item is None:
        return
    if (not re.fullmatch(r"sha256:[0-9a-f]{64}", image) or item["Id"] != image or item.get("RepoTags")
            or (item["Config"].get("Labels") or {}).get("io.modellab.recorder.test") != nonce):
        raise ValueError("Cannot verify exclusive ownership of the untagged protocol fixture image.")
    docker("image", "rm", "--no-prune", image)


def assert_role_mounts(item, expected, tmpfs, mac_desktop):
    assert set(item["HostConfig"]["Tmpfs"]) == tmpfs
    persistent = {}
    for mount in item["Mounts"]:
        dest = mount["Destination"]
        if mount["Type"] == "tmpfs":
            assert dest in tmpfs and mount["RW"] is True
            continue
        kind = mount["Type"]
        source = mount["Name"] if kind == "volume" else mount["Source"]
        if mac_desktop and kind == "bind" and source == "/host_mnt" + expected[dest][1]:
            source = source[len("/host_mnt"):]
        assert dest not in persistent
        persistent[dest] = (kind, source, mount["RW"])
    assert persistent == expected


def assert_fixture_containers(rt, endpoint, handle, prepared, fixture_image, model_root, captures):
    """Independent expected policy, read from the running Docker containers."""
    label = "io.modellab.recorder."
    ids = rt._docker(endpoint, "container", "ls", "--all", "--no-trunc", "--filter",
                     "label="+label+"owner="+handle.nonce, "--format", "{{.ID}}").splitlines()
    assert len(ids) == len(set(ids)) == 4
    items = {}
    for cid in ids:
        item = rt._inspect(endpoint, "container", cid)
        labels = item["Config"]["Labels"]
        role = labels[label+"component"]
        assert role not in items and item["State"]["Running"] and item["Id"] == cid
        assert labels[label+"workspace"] == hashlib.sha256(os.fsencode(rt.state.resolve())).hexdigest()
        assert labels[label+"session"] == handle.session_id and labels[label+"owner"] == handle.nonce
        assert item["Name"] == "/modellab-rec-"+handle.nonce+"-"+role
        items[role] = item
    assert set(items) == {"outpost","ollama","relay","recorder"}
    networks = {"outpost":"none", "ollama":"none", "relay":"container:"+items["outpost"]["Id"],
                "recorder":"container:"+items["ollama"]["Id"]}
    images = {"outpost":prepared["outpost"], "ollama":fixture_image, "relay":prepared["helper"], "recorder":prepared["helper"]}
    volume = "modellab-rec-"+handle.nonce+"-exchange"
    exchange = rt._inspect(endpoint, "volume", volume)
    assert exchange["Driver"] == "local" and not exchange["Options"]
    assert exchange["Labels"][label+"owner"] == handle.nonce
    assert exchange["Labels"][label+"component"] == "exchange"
    mounts = {"outpost":{}, "ollama":{"/models":("bind", str(model_root.resolve()), False)},
              "relay":{"/exchange":("volume", volume, False)},
              "recorder":{"/exchange":("volume", volume, True),
                          "/captures/"+handle.session_id:("bind", str(captures.resolve()/handle.session_id), True)}}
    temporary = {"outpost":{"/tmp", "/data", "/kiwix", "/storage/internal"}, "ollama":{"/tmp", "/root/.ollama"},
                 "relay":{"/tmp"}, "recorder":{"/tmp", "/run/recorder"}}
    desktop = sys.platform == "darwin" and rt._docker(endpoint, "info", "--format", "{{.OperatingSystem}}") == "Docker Desktop"
    for role, item in items.items():
        host = item["HostConfig"]
        assert item["Image"] == images[role] and host["NetworkMode"] == networks[role]
        assert host["ReadonlyRootfs"] and not host["Privileged"] and host["PidMode"] != "host"
        assert not host["PortBindings"] and not host["PublishAllPorts"] and not host["ExtraHosts"]
        assert not host["CapAdd"] and set(host["CapDrop"]) == {"ALL"}
        assert_role_mounts(item, mounts[role], temporary[role], desktop)


@pytest.mark.skipif(os.environ.get("MODELLAB_TEST_RECORDER_DOCKER") != "1",
                    reason="Explicit local Docker fixture integration")
def test_real_docker_topology_control_and_restart_cleanup(tmp_path):
    """Real Outpost + a protocol fixture, never a claim of Ollama inference."""
    from modellab.recorder.capture import CaptureStore
    from modellab.recorder.runtime import DockerRuntime

    root = tmp_path / "models"
    for folder in ("blobs", "manifests"):
        (root/folder).mkdir(parents=True)
    capture_root = tmp_path / "captures"
    capture_root.mkdir()
    context = tmp_path / "fixture-build"
    context.mkdir()
    # This upstream only recognises the protocol replies used by the integration.
    (context/"fixture.cjs").write_text("""
        const http = require('node:http');
        const tag = {name:'fixture:local', model:'fixture:local', digest:'a'.repeat(64), size:17};
        const routes = {'/api/version':{version:'fixture'}, '/api/tags':{models:[tag]},
                        '/v1/models':{data:[{id:'fixture:local'}]}, '/api/ps':{models:[]},
                        '/v1/chat/completions':{choices:[{message:{role:'assistant',content:'ready'},finish_reason:'stop'}]}};
        http.createServer((req,res)=>{res.writeHead(routes[req.url]?200:404, {'Content-Type':'application/json'});
              res.end(JSON.stringify(routes[req.url] || {error:'unrecognised fixture route'}));}).listen(11434,'127.0.0.1');
    """)
    (context/"ollama").write_text('#!/bin/sh\nexec node /fixture.cjs\n')
    (context/"ollama").chmod(0o755)
    common = dict(model_root=root, capture_root=capture_root,
                  outpost_source=os.environ.get("MODELLAB_TEST_RECORDER_OUTPOST_SOURCE"),
                  helper_base=os.environ.get("MODELLAB_TEST_RECORDER_HELPER_BASE", "ghcr.io/astral-sh/uv:python3.13-bookworm-slim"))
    rt = DockerRuntime(tmp_path/"state", **common)
    endpoint = rt._endpoint()
    outpost_image, base = local_fixture_images(rt, endpoint)
    common["outpost_image"] = outpost_image
    with local_fixture_image(rt, endpoint, context, base) as image, ExitStack() as cleanup:
        rt = DockerRuntime(tmp_path/"state", **common, ollama_image=image)
        cleanup.callback(rt.recover)
        prepared = rt.prepare()
        print("Prepared fixture integration assets:", prepared, "fixture image:", image)
        with pytest.raises(RuntimeError, match="local model"):
            rt.start("absent", "missing:local", capture_root, root)
        assert not (capture_root/"absent").exists()
        assert not (tmp_path/"state"/"active.json").exists()
        handle = rt.start("fixture", "fixture:local", capture_root, root)
        restarted = DockerRuntime(tmp_path/"state", **common, ollama_image=image)
        try:
            assert_fixture_containers(rt, endpoint, handle, prepared, image, root, capture_root)
            report = rt.check(handle)
            print("Fixture isolation:", report)
            assert report.outpost["interfaces"] == ["lo"] == report.ollama["interfaces"]
            for result in (report.outpost, report.ollama):
                assert result["http_blocked"] and result["dns_blocked"]
            assert report.outpost["raw_ollama_blocked"]
            assert report.version == "fixture"
            assert rt.outpost(handle, "health", {})["status"] == "ok"
            assert rt.outpost(handle, "models", {})["ollama"]
            assert rt.outpost(handle, "test", {})["ok"]
            doc = rt.outpost(handle, "import", {"name":"sample.txt", "text":"The local bee lives here."})
            assert rt.outpost(handle, "document", {"document_id":doc["results"][0]["document"]["id"]})["document"]
            doc_id = doc["results"][0]["document"]["id"]
            for _ in range(20):
                if rt.outpost(handle, "document", {"document_id":doc_id})["document"]["extraction"] == "done":
                    break
                time.sleep(0.2)
            assert "local bee" in str(rt.outpost(handle, "document_text", {"document_id":doc_id}))
            c = rt.outpost(handle, "create", {"use_library":False})["conversation"]["id"]
            assert rt.outpost(handle, "set_library", {"conversation_id":c, "use_library":True})["conversation"]["useLibrary"]
            rt.control(handle, "begin", {"turn_id":"t1", "question":"anything?"})
            contender = DockerRuntime(tmp_path/"other-state", **common, ollama_image=image)
            with pytest.raises(ValueError, match="paired"):
                contender.recover()
            with pytest.raises(ValueError, match="paired"):
                contender.start("other", "fixture:local", capture_root, root)
            assert CaptureStore(capture_root).get("fixture")["active_turn_id"] == "t1"
            assert rt.outpost(handle, "send", {"conversation_id":c, "text":"anything?"})["messages"]
            assert rt.outpost(handle, "stop", {"conversation_id":c})["conversation"]["id"] == c
            assert rt.outpost(handle, "read", {"conversation_id":c})["messages"]
            with pytest.raises(ValueError):
                rt.stop(replace(handle, nonce="e"*32))
            assert rt.control(handle, "status", {})["active_turn_id"] == "t1"
        finally:
            restarted.recover()
        store = CaptureStore(capture_root)
        assert store.get("fixture")["turns"][0]["state"] == "interrupted"
        assert not (tmp_path/"state"/"active.json").exists()


def test_record_from_another_private_state_cannot_authorise_cleanup(tmp_path, monkeypatch):
    first = runtime(tmp_path / "a")
    second = runtime(tmp_path / "b")
    j = {"nonce":"f"*32, "session_id":"demo", "ids":{"outpost":"a"*64}, "endpoint":"unix:///local"}
    labels = first._labels(j, "outpost")
    item = {"Name":"/modellab-rec-" + "f"*32 + "-outpost", "Id":"a"*64, "Config":{"Labels":labels}}
    monkeypatch.setattr(second, "_inspect", lambda *args, **kwargs: item)
    with pytest.raises(ValueError, match="ownership"):
        second._owned(j, "outpost")


def test_renamed_live_recorder_prevents_recovery_from_discarding_journal(tmp_path, monkeypatch):
    rt = runtime(tmp_path)
    j = {"nonce":"f"*32, "session_id":"demo", "ids":{"recorder":"a"*64}, "endpoint":"unix:///local"}
    item = {"Name":"/renamed", "Id":"a"*64, "Config":{"Labels":rt._labels(j,"recorder")}}
    def inspect(endpoint, kind, name, optional=False):
        return item if name == "a"*64 else None
    monkeypatch.setattr(rt, "_inspect", inspect)
    with pytest.raises(ValueError, match="ownership"):
        rt._cleanup(j)


def test_desktop_mount_translation_requires_exact_trusted_path(monkeypatch):
    import sys
    from modellab.recorder.runtime import _same_source

    monkeypatch.setattr(sys, "platform", "darwin")
    assert _same_source("bind", "/Users/owner/capture", "/host_mnt/Users/owner/capture", True)
    assert not _same_source("bind", "/Users/owner/capture", "/other/Users/owner/capture", True)
    assert not _same_source("volume", "abc", "/host_mnt/abc", True)
    assert not _same_source("bind", "/Users/owner/capture", "/host_mnt/Users/owner/capture", False)
    monkeypatch.setattr(sys, "platform", "linux")
    assert not _same_source("bind", "/Users/owner/capture", "/host_mnt/Users/owner/capture", True)


def test_prepare_builds_only_archived_files_and_preserves_checkout(tmp_path, monkeypatch):
    import subprocess
    from modellab.recorder.runtime import DockerRuntime

    source = tmp_path / "source"
    source.mkdir()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()
    git("init", "-q")
    (source/"Dockerfile").write_text("FROM scratch\n")
    git("add", "Dockerfile")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-qm", "Fixture")
    revision = git("rev-parse", "HEAD")
    (source/"Dockerfile").write_text("local working change")
    (source/"private-untracked").write_text("never copy this")
    state = tmp_path / "state"
    rt = DockerRuntime(state, outpost_source=source, source_revision=revision, outpost_image="existing:tag")
    before = git("status","--porcelain")
    monkeypatch.setattr(rt, "_endpoint", lambda: "unix:///local")
    image_id = "sha256:"+"3"*64
    labels = {}
    def build(endpoint, context, temp, *options):
        assert sorted(p.name for p in context.iterdir()) == ["Dockerfile"]
        assert (context/"Dockerfile").read_text() == "FROM scratch\n"
        assert "--tag" not in options
        labels.update(dict(option.split("=", 1) for option in options if option != "--label"))
        return image_id
    def inspect(endpoint, kind, name, optional=False):
        return {"Id":image_id, "Config":{"Labels":labels if name == image_id else {}}}
    monkeypatch.setattr(rt,"_build",build)
    monkeypatch.setattr(rt,"_inspect",inspect)
    prepared = rt.prepare(["outpost"])
    assert prepared["outpost"] == image_id
    assert labels["org.opencontainers.image.revision"] == revision
    assert len(prepared["archive_sha256"]) == 64
    assert git("status","--porcelain") == before
    assert (source/"Dockerfile").read_text() == "local working change"
    rt.outpost_image = image_id
    monkeypatch.setattr(rt, "_inspect", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="configured Outpost image"):
        rt.prepare(["outpost"])


def test_prepare_names_the_missing_outpost_checkout_in_plain_words(tmp_path, monkeypatch):
    # Seen in a browser on 20 December 2026: without this, the screen showed git's own
    # "fatal: cannot change to ..." line.
    source = tmp_path / "no-outpost-here"
    rt = runtime(tmp_path, outpost_source=source)
    monkeypatch.setattr(rt, "_endpoint", lambda: "unix:///fixture")
    with pytest.raises(ValueError) as caught:
        rt.prepare()
    message = str(caught.value)
    assert message.startswith("Prepare needs a copy of Outpost's source code")
    assert str(source) in message and "fatal" not in message
    assert not (rt.state / "images.json").exists()


def test_prepare_names_the_missing_helper_base_image_and_does_not_fetch_it(tmp_path, monkeypatch):
    from modellab.recorder.runtime import RuntimeFailure

    # Checked before Outpost is built: a missing base costs no build and no download.
    rt = runtime(tmp_path, outpost_source=tmp_path)
    monkeypatch.setattr(rt, "_endpoint", lambda: "unix:///fixture")
    monkeypatch.setattr("modellab.recorder.runtime._run", lambda *a, **k: pytest.fail("nothing is archived or built"))
    def inspect(endpoint, kind, name, optional=False):
        if optional:
            return None
        raise RuntimeFailure("Error: No such image: " + name)
    monkeypatch.setattr(rt, "_inspect", inspect)
    monkeypatch.setattr(rt, "_build", lambda *a: pytest.fail("nothing is built without the base image"))
    with pytest.raises(RuntimeFailure) as caught:
        rt.prepare()
    message = str(caught.value)
    assert message.startswith("Docker does not have the image ghcr.io/astral-sh/uv:python3.13-bookworm-slim")
    assert "docker pull ghcr.io/astral-sh/uv:python3.13-bookworm-slim" in message
    assert "Prepare does not download it" in message


def test_prepare_refuses_a_helper_base_image_built_for_another_architecture(tmp_path, monkeypatch):
    from modellab.recorder.runtime import RuntimeFailure

    # From the lab-ocx review: a base image for another processor passed the pre-check, and
    # building on it could make Docker fetch another copy despite the helper's --network=none.
    rt = runtime(tmp_path, outpost_source=tmp_path)
    monkeypatch.setattr(rt, "_endpoint", lambda: "unix:///fixture")
    monkeypatch.setattr("modellab.recorder.runtime._run", lambda *a, **k: pytest.fail("nothing is archived or built"))
    monkeypatch.setattr(rt, "_inspect", lambda endpoint, kind, name, optional=False:
                        {"Id": "sha256:" + "4"*64, "Architecture": "amd64", "Os": "linux", "Config": {"Labels": {}}})
    asked = []
    def docker(endpoint, *args, **kw):
        asked.append(args)
        return "arm64\n"
    monkeypatch.setattr(rt, "_docker", docker)
    monkeypatch.setattr(rt, "_build", lambda *a: pytest.fail("nothing is built on the wrong base image"))
    with pytest.raises(RuntimeFailure) as caught:
        rt.prepare()
    assert caught.value.code == "recorder_helper_base"
    message = str(caught.value)
    assert message.startswith("Docker's copy of ghcr.io/astral-sh/uv:python3.13-bookworm-slim is built for amd64 processors, "
                              "and this Docker engine runs arm64 images.")
    assert "docker pull --platform linux/arm64 ghcr.io/astral-sh/uv:python3.13-bookworm-slim" in message
    assert "Nothing was built." in message
    assert asked == [("version", "--format", "{{.Server.Arch}}")]
    assert not (rt.state / "images.json").exists()


def test_prepare_says_when_the_outpost_folder_is_not_a_git_checkout(tmp_path, monkeypatch):
    # From the lab-ocx review: a folder that was not a Git repository showed git's own
    # "fatal: not a git repository" line.
    source = tmp_path / "outpost"
    source.mkdir()
    (source / "README.md").write_text("A copy, not a checkout.\n")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    rt = runtime(tmp_path, outpost_source=source)
    monkeypatch.setattr(rt, "_endpoint", lambda: "unix:///fixture")
    monkeypatch.setattr(rt, "_inspect", lambda *a, **k: pytest.fail("Docker is not asked"))
    monkeypatch.setattr(rt, "_build", lambda *a: pytest.fail("nothing is built"))
    with pytest.raises(ValueError) as caught:
        rt.prepare(["outpost"])
    message = str(caught.value)
    assert message == (f"The folder {source} is not a Git checkout, and Prepare builds Outpost from the commit the "
                       f"lab is pinned to ({rt.revision}). Replace it with a Git clone of Outpost that has that "
                       "commit and choose Prepare again. Nothing was built or downloaded.")
    assert not (rt.state / "images.json").exists()


def test_prepare_says_when_the_outpost_checkout_lacks_the_pinned_commit(tmp_path, monkeypatch):
    import subprocess

    source = tmp_path / "outpost"
    source.mkdir()
    subprocess.run(["git", "-C", str(source), "init", "-q"], check=True)
    rt = runtime(tmp_path, outpost_source=source)
    monkeypatch.setattr(rt, "_endpoint", lambda: "unix:///fixture")
    monkeypatch.setattr(rt, "_inspect", lambda *a, **k: pytest.fail("Docker is not asked"))
    with pytest.raises(ValueError) as caught:
        rt.prepare(["outpost"])
    message = str(caught.value)
    assert message == (f"The Outpost checkout at {source} does not have the commit the lab is pinned to "
                       f"({rt.revision}). Fetch it into that checkout and choose Prepare again; the lab does not "
                       "fetch it. Nothing was built or downloaded.")
    assert "fatal" not in message


def test_start_names_a_missing_ollama_image_in_plain_words_and_starts_nothing(tmp_path, monkeypatch):
    # Seen in a browser on 20 December 2026: Start showed Docker's "No such image: ollama/ollama:latest".
    import json
    from modellab.recorder.runtime import RuntimeFailure

    models = tmp_path / "models"
    (models / "blobs").mkdir(parents=True)
    (models / "manifests").mkdir()
    captures = tmp_path / "captures"
    captures.mkdir()
    rt = runtime(tmp_path, capture_root=captures, model_root=models)
    rt.state.mkdir(mode=0o700)
    ids = {"outpost": "sha256:" + "1"*64, "helper": "sha256:" + "2"*64}
    (rt.state / "images.json").write_text(json.dumps(
        {"endpoint": "unix:///fixture", "revision": rt.revision, "archive_sha256": "a"*64, **ids}))
    monkeypatch.setattr(rt, "_endpoint", lambda: "unix:///fixture")
    def inspect(endpoint, kind, name, optional=False):
        for role, image in ids.items():
            if name == image:
                labels = {"io.modellab.recorder.role": role, "org.opencontainers.image.revision": rt.revision,
                          "io.modellab.recorder.archive-sha256": "a"*64}
                return {"Id": image, "Config": {"Labels": labels}}
        if optional:
            return None
        raise RuntimeFailure("Error response from daemon: No such image: " + name)
    monkeypatch.setattr(rt, "_inspect", inspect)
    monkeypatch.setattr(rt, "_docker", lambda *a, **k: pytest.fail("nothing is started"))
    with pytest.raises(RuntimeFailure) as caught:
        rt.start("demo", "qwen3:0.6b", captures, models)
    message = str(caught.value)
    assert message.startswith("Docker does not have the Ollama image Start runs (ollama/ollama:latest)")
    # The download button's label depends on what is installed, so both labels it can show are named.
    assert "Start never downloads it" in message and "under Get a local model" in message
    for label in ("Download Qwen3 0.6B and Ollama", "Check or restore Qwen3 and Ollama", "Retry model download"):
        assert label in message
    assert not (rt.state / "active.json").exists()


def test_prepare_does_not_overwrite_verified_receipt_if_image_is_missing(tmp_path, monkeypatch):
    from modellab.recorder.runtime import RuntimeFailure

    rt = runtime(tmp_path)
    monkeypatch.setattr(rt, "_endpoint", lambda: "unix:///fixture")
    def missing(*args, **kw):
        raise RuntimeFailure("No such image")
    monkeypatch.setattr(rt, "_inspect", missing)
    rt.state.mkdir(mode=0o700)
    receipt = rt.state / "images.json"
    receipt.write_text('{"previous":true}')
    with pytest.raises(RuntimeFailure):
        rt.prepare(["helper"])
    assert receipt.read_text() == '{"previous":true}'


class EqualToAnyHandle:
    def __eq__(self, other):
        return True


@pytest.mark.parametrize("value", [None, EqualToAnyHandle()])
@pytest.mark.parametrize("operation,args", [
    ("stop", ()), ("check", ()), ("control", ("status", {})), ("outpost", ("health", {})),
])
def test_public_operations_require_a_concrete_matching_handle(tmp_path, monkeypatch, value, operation, args):
    import json

    rt = runtime(tmp_path)
    rt.state.mkdir(mode=0o700)
    journal = {"session_id":"demo", "nonce":"a"*32, "ids":{}, "endpoint":"unix:///fixture",
               "capture_root":str(rt.capture_root.resolve())}
    (rt.state / "active.json").write_text(json.dumps(journal))
    monkeypatch.setattr(rt, "_endpoint", lambda: "unix:///fixture")
    for name in ("_cleanup", "_control", "_outpost"):
        monkeypatch.setattr(rt, name, lambda *a: pytest.fail("An unowned handle reached a runtime operation."))
    with pytest.raises(ValueError, match="handle"):
        getattr(rt, operation)(value, *args)


def test_journalless_recovery_preserves_unclaimed_legacy_recordings(tmp_path):
    from modellab.recorder.capture import CaptureStore

    rt = runtime(tmp_path)
    store = CaptureStore(rt.capture_root)
    session = store.create("legacy", {"source_revision":"abc", "model":"fixture:t"})
    session.begin("turn", "Still writing")
    rt.recover()
    assert store.get("legacy")["active_turn_id"] == "turn"


def test_store_pairing_serialises_first_claim_and_survives_reconstruction(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from modellab.recorder.runtime import DockerRuntime

    captures = tmp_path / "captures"
    captures.mkdir()
    states = [tmp_path / "one", tmp_path / "two"]
    race = threading.Barrier(2)
    def claim(state):
        rt = DockerRuntime(state, capture_root=captures)
        with rt._locked():
            race.wait(timeout=5)
            try:
                rt._pair_store()
            except ValueError as exc:
                assert "paired" in str(exc)
                return False
            return True
    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = list(pool.map(claim, states))
    assert sorted(winners) == [False, True]
    owner = DockerRuntime(states[winners.index(True)], capture_root=captures)
    owner.recover()
    other = DockerRuntime(states[winners.index(False)], capture_root=captures)
    with pytest.raises(ValueError, match="paired"):
        other.recover()


def test_fixture_accepts_configured_local_images_without_a_machine_specific_id(monkeypatch, tmp_path):
    rt = runtime(tmp_path)
    actual = {"my-outpost:built": "sha256:"+"5"*64, "my-node:cached":"sha256:"+"6"*64}
    monkeypatch.setenv("MODELLAB_TEST_RECORDER_OUTPOST_IMAGE", "my-outpost:built")
    monkeypatch.setenv("MODELLAB_TEST_RECORDER_FIXTURE_BASE", "my-node:cached")
    monkeypatch.setattr(rt, "_inspect", lambda endpoint, kind, ref:
                        {"Id":actual[ref], "Os":"linux", "Config": {"Volumes": None}})
    assert local_fixture_images(rt, "unix:///local") == (actual["my-outpost:built"], actual["my-node:cached"])


def test_mount_regression_catches_a_writable_model_bind_even_if_layout_is_wrong(tmp_path):
    model = tmp_path / "models"
    model.mkdir()
    item = {"HostConfig":{"Tmpfs":{"/tmp":"rw", "/root/.ollama":"rw"}},
            "Mounts":[{"Type":"bind","Destination":"/models","Source":str(model),"RW":True}]}
    with pytest.raises(AssertionError):
        assert_role_mounts(item, {"/models":("bind", str(model), False)}, {"/tmp", "/root/.ollama"}, False)


def test_legacy_cleanup_recovers_only_its_confirmed_worker(tmp_path, monkeypatch):
    import json
    from modellab.recorder.capture import CaptureStore

    rt = runtime(tmp_path)
    store = CaptureStore(rt.capture_root)
    for key in ("ours", "theirs"):
        s = store.create(key, {"source_revision":"rev", "model":"fixture:t"})
        s.begin("turn", "Question")
    rt.state.mkdir(mode=0o700)
    cid = "c"*64
    journal = {"session_id":"ours", "nonce":"a"*32, "ids":{"recorder":cid}, "endpoint":"unix:///fixture",
               "capture_root":str(rt.capture_root.resolve())}
    (rt.state / "active.json").write_text(json.dumps(journal))
    monkeypatch.setattr(rt, "_endpoint", lambda: "unix:///fixture")
    item = {"Id":cid, "State":{"Running":True},
            "Mounts":[{"Type":"bind", "Destination":"/captures/ours", "RW":True, "Source":str(rt.capture_root/"ours")}]}
    monkeypatch.setattr(rt, "_owned", lambda j, role, optional=False: item if role == "recorder" else None)
    def docker(endpoint, *args):
        assert args[-1] == cid
        if "stop" in args:
            item["State"]["Running"] = False
        if "rm" in args:
            assert store.get("ours")["turns"][0]["state"] == "interrupted"
    monkeypatch.setattr(rt, "_docker", docker)
    previous = store.get("theirs")
    rt.recover()
    assert store.get("ours")["turns"][0]["state"] == "interrupted"
    assert store.get("theirs") == previous
    assert not (rt.capture_root / ".runtime-owner.json").exists()
    with rt._locked(), pytest.raises(ValueError, match="unpaired"):
        rt._pair_store()


def test_legacy_journal_alone_cannot_interrupt_an_unverified_writer(tmp_path, monkeypatch):
    import json
    from modellab.recorder.capture import CaptureStore

    rt = runtime(tmp_path)
    session = CaptureStore(rt.capture_root).create("legacy", {"model":"local:t", "source_revision":"rev"})
    session.begin("writing", "Still live")
    rt.state.mkdir(mode=0o700)
    journal = {"session_id":"legacy", "nonce":"a"*32, "ids":{"recorder":"d"*64}, "endpoint":"unix:///fixture",
               "capture_root":str(rt.capture_root.resolve())}
    (rt.state/"active.json").write_text(json.dumps(journal))
    monkeypatch.setattr(rt, "_endpoint", lambda: "unix:///fixture")
    monkeypatch.setattr(rt, "_owned", lambda *a, **kw: None)
    with pytest.raises(ValueError, match="legacy"):
        rt.recover()
    assert (rt.state/"active.json").exists()
    assert CaptureStore(rt.capture_root).get("legacy")["active_turn_id"] == "writing"


@pytest.mark.parametrize("prefix_length", [None, 11, 0])
def test_process_exit_before_pair_marker_publication_can_retry(tmp_path, prefix_length):
    import json
    import subprocess
    import textwrap

    rt = runtime(tmp_path)
    rt.capture_root.mkdir()
    child = textwrap.dedent("""
        import os
        import sys
        from pathlib import Path
        from modellab.recorder.runtime import DockerRuntime

        rt = DockerRuntime(sys.argv[1], capture_root=sys.argv[2])
        replace = os.replace
        def exit_before_publication(source, target):
            if Path(target).name == ".runtime-owner.json":
                os._exit(47)
            replace(source, target)
        os.replace = exit_before_publication
        with rt._locked():
            rt._pair_store()
    """)
    result = subprocess.run([sys.executable, "-c", child, str(rt.state), str(rt.capture_root)], timeout=10)
    assert result.returncode == 47
    saved = json.loads((rt.state / "capture-owner.json").read_text())
    stage, = rt.capture_root.iterdir()
    assert stage.name != ".runtime-owner.json"
    contender = runtime(tmp_path / "other", capture_root=rt.capture_root)
    with contender._locked(), pytest.raises(ValueError, match="unpaired"):
        contender._pair_store()
    assert stage.exists()
    stage_bytes = stage.read_bytes()
    unrelated = rt.capture_root / "kept.txt"
    unrelated.write_text("owner data")
    with rt._locked(), pytest.raises(ValueError, match="unpaired"):
        rt._pair_store()
    assert stage.read_bytes() == stage_bytes and unrelated.read_text() == "owner data"
    unrelated.unlink()
    stage.write_bytes(b"unrelated contents")
    with rt._locked(), pytest.raises(ValueError, match="cannot be verified"):
        rt._pair_store()
    assert stage.read_bytes() == b"unrelated contents"
    stage.write_bytes(stage_bytes[:prefix_length])
    rt.recover()
    with rt._locked():
        assert rt._pair_store() == saved["id"]
    marker, = rt.capture_root.iterdir()
    assert marker.name == ".runtime-owner.json" and json.loads(marker.read_text()) == saved


def test_negative_fixture_assertion_recovers_runtime_before_releasing_image(tmp_path, monkeypatch):
    from modellab.recorder.runtime import DockerRuntime

    events = []
    monkeypatch.setattr(DockerRuntime, "_endpoint", lambda self: "unix:///fixture")
    monkeypatch.setattr(DockerRuntime, "prepare", lambda self: {})
    monkeypatch.setattr(DockerRuntime, "start", lambda self, *args: events.append("unexpected successful start"))
    monkeypatch.setattr(DockerRuntime, "recover", lambda self: events.append("recover owned runtime"))
    monkeypatch.setattr(sys.modules[__name__], "local_fixture_images", lambda *args: ("outpost", "base"))

    @contextmanager
    def image(*args):
        try:
            yield "fixture"
        finally:
            events.append("release fixture image")
    monkeypatch.setattr(sys.modules[__name__], "local_fixture_image", image)
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        test_real_docker_topology_control_and_restart_cleanup(tmp_path)
    assert events == ["unexpected successful start", "recover owned runtime", "release fixture image"]


@pytest.mark.parametrize("mutation", ["none", "tagged", "foreign", "different-id"])
def test_disposable_fixture_removal_preserves_its_untagged_parent(mutation):
    base, child = "sha256:" + "a"*64, "sha256:" + "b"*64
    images = {base, child}
    owner = "io.modellab.recorder.test"
    calls = []
    class Engine:
        def _inspect(self, *args, **kwargs):
            return {"Id":base if mutation == "different-id" else child,
                    "Config":{"Labels":{owner:"other" if mutation == "foreign" else "ours"}},
                    "RepoTags":["kept:tag"] if mutation == "tagged" else []}
    def docker(*args):
        calls.append(args)
        images.remove(args[-1])
        if "--no-prune" not in args:
            images.discard(base)
    if mutation == "none":
        remove_fixture_image(Engine(), "local", docker, child, "ours")
        assert calls == [("image","rm","--no-prune",child)] and images == {base}
    else:
        with pytest.raises(ValueError):
            remove_fixture_image(Engine(), "local", docker, child, "ours")
        assert not calls and images == {base, child}
