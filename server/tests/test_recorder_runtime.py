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


@pytest.mark.skipif(__import__("os").environ.get("MODELLAB_TEST_RECORDER_DOCKER") != "1",
                    reason="Explicit local Docker fixture integration")
def test_real_docker_topology_control_and_restart_cleanup(tmp_path):
    """Real Outpost + a protocol fixture, never a claim of Ollama inference."""
    import uuid
    import subprocess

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
    (context/"Dockerfile").write_text("FROM node:26-bookworm-slim\nCOPY fixture.cjs /fixture.cjs\nCOPY --chmod=755 ollama /bin/ollama\n")
    label = "io.modellab.recorder.test=" + uuid.uuid4().hex
    common = dict(model_root=root, capture_root=capture_root, source_revision="2ff2e7f16f9c621bedce2c154d15fdc171b2ce92",
                  outpost_image="sha256:dde89a8ebb5b1fa5cc0cb02ba979c9b05c6e7b167fa68783e94b06d6f6a1dbfe")
    rt = DockerRuntime(tmp_path/"state", **common)
    endpoint = rt._endpoint()
    iid = tmp_path / "fixture.iid"
    subprocess.run(["docker", "--host", endpoint, "build", "--network=none", "--label", label, "--iidfile", str(iid), str(context)], check=True)
    image = iid.read_text().strip()
    rt = DockerRuntime(tmp_path/"state", **common, ollama_image=image)
    try:
        prepared = rt.prepare()
        print("Prepared fixture integration assets:", prepared, "fixture image:", image)
        with pytest.raises(RuntimeError, match="local model"):
            rt.start("absent", "missing:local", capture_root, root)
        assert not (capture_root/"absent").exists()
        assert not (tmp_path/"state"/"active.json").exists()
        handle = rt.start("fixture", "fixture:local", capture_root, root)
        restarted = DockerRuntime(tmp_path/"state", **common, ollama_image=image)
        try:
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
            import time
            doc_id = doc["results"][0]["document"]["id"]
            for _ in range(20):
                if rt.outpost(handle, "document", {"document_id":doc_id})["document"]["extraction"] == "done":
                    break
                time.sleep(0.2)
            assert "local bee" in str(rt.outpost(handle, "document_text", {"document_id":doc_id}))
            c = rt.outpost(handle, "create", {"use_library":False})["conversation"]["id"]
            assert rt.outpost(handle, "set_library", {"conversation_id":c, "use_library":True})["conversation"]["useLibrary"]
            rt.control(handle, "begin", {"turn_id":"t1", "question":"anything?"})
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
    finally:
        rt.recover()
        inspected = rt._inspect(endpoint, "image", image)
        assert inspected["Config"]["Labels"]["io.modellab.recorder.test"] == label.split("=")[1]
        subprocess.run(["docker", "--host", endpoint, "image", "rm", image], check=True)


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
