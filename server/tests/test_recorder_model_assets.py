"""Small local files exercise publication. The Docker boundary is replaced in lifecycle tests."""
import hashlib
import json
import os
import threading

import pytest

TAG_FILE = "manifests/registry.ollama.ai/library/qwen3/0.6b"


def fixture_model(root):
    blobs = root / "blobs"
    blobs.mkdir(parents=True)
    layers = []
    for content in (b"config", b"fixture weights"):
        digest = hashlib.sha256(content).hexdigest()
        (blobs / ("sha256-" + digest)).write_bytes(content)
        layers.append({"digest": "sha256:" + digest, "size": len(content)})
    manifest = root / TAG_FILE
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes(json.dumps({"config": layers[0], "layers": layers[1:]}).encode())
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def test_no_replace_publication_and_existing_model(tmp_path, monkeypatch):
    from modellab.recorder import model_assets as assets
    staged, shared = tmp_path / "stage", tmp_path / "models"
    shared.mkdir()
    monkeypatch.setattr(assets, "MODEL_DIGEST", fixture_model(staged))
    cancel = threading.Event()
    assert not assets.verify_store(shared, cancel)
    assets.publish(staged, shared, cancel)
    manifest = shared / TAG_FILE
    identity = manifest.stat().st_ino
    assert assets.verify_store(shared, cancel)
    assets.publish(staged, shared, cancel)
    assert manifest.stat().st_ino == identity
    manifest.write_text("a locally customised tag")
    with pytest.raises(ValueError):
        assets.publish(staged, shared, cancel)
    assert manifest.read_text() == "a locally customised tag"


@pytest.mark.parametrize("bad", ["symlink", "short", "wrong-hash", "linked-directory"])
def test_conflicting_blob_never_replaced_or_given_official_tag(tmp_path, monkeypatch, bad):
    from modellab.recorder import model_assets as assets
    staged, shared = tmp_path / "stage", tmp_path / "models"
    shared.mkdir()
    monkeypatch.setattr(assets, "MODEL_DIGEST", fixture_model(staged))
    if bad == "linked-directory":
        (shared / "blobs").symlink_to(staged / "blobs", target_is_directory=True)
    else:
        (shared / "blobs").mkdir()
        original = next((staged / "blobs").iterdir())
        target = shared / "blobs" / original.name
        if bad == "symlink":
            target.symlink_to(original)
        else:
            target.write_bytes(b"x" * (1 if bad == "short" else original.stat().st_size))
    with pytest.raises((ValueError, OSError)):
        assets.publish(staged, shared, threading.Event())
    assert not (shared / TAG_FILE).exists()


def test_native_pull_progress_and_terminal_framing():
    from modellab.recorder.model_assets import PullStream
    seen = []
    stream = PullStream(seen.append)
    for byte in (b'HTTP/1.0 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n'
                 + json.dumps({"status":"pulling layer", "digest":"sha256:" + "a"*64,
                               "completed":2,"total":7}).encode() + b'\n{"status":"verifying sha256 digest"}\n{"status":"success"}\n'):
        stream.feed(bytes([byte]))
    stream.finish()
    assert seen[0]["completed"] == 2 and seen[0]["total"] == 7
    assert seen[1]["total"] is None


@pytest.mark.parametrize("raw", [b'HTTP/1.0 307 Redirect\r\n\r\n', b'HTTP/1.0 200 OK\r\n\r\n{"status":"downloading"}\n',
                                 b'HTTP/1.0 200 OK\r\n\r\n{"error":"registry unavailable"}\n',
                                 b'HTTP/1.0 200 OK\r\n\r\n{"status":"success"}',
                                 b'HTTP/1.0 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n'])
def test_incomplete_or_redirected_pull_cannot_succeed(raw):
    from modellab.recorder.model_assets import PullStream
    stream = PullStream(lambda row: None)
    with pytest.raises((RuntimeError, ValueError)):
        stream.feed(raw)
        stream.finish()


def test_local_assets_skip_container_and_network(tmp_path, monkeypatch):
    from modellab.recorder import model_assets as assets
    from modellab.recorder.runtime import DockerRuntime
    rt = DockerRuntime(tmp_path / "state", model_root=tmp_path / "models", outpost_source=tmp_path / "source")
    monkeypatch.setattr(assets, "MODEL_DIGEST", fixture_model(rt.model_root))
    image = {"Id": "sha256:" + "a"*64, "Os":"linux", "Config":{}, "RepoDigests":["ollama/ollama@sha256:" + "b"*64]}
    monkeypatch.setattr(rt, "_endpoint", lambda: "unix:///fixture")
    monkeypatch.setattr(rt, "_inspect", lambda endpoint, kind, ref, **kw: image if kind == "image" and ref == "ollama/ollama:latest" else pytest.fail(ref))
    monkeypatch.setattr(rt, "_docker", lambda *args, **kw: pytest.fail(str(args)))
    legacy_identity = (rt.model_root / TAG_FILE).stat().st_ino
    assert assets.install(rt, threading.Event(), lambda row: None)["image_id"] == image["Id"]
    assert (rt.model_root / "manifests-v2").is_dir()
    assert (rt.model_root / TAG_FILE).stat().st_ino == legacy_identity
    assert assets.status(rt)["verified"]["model_digest"] == assets.MODEL_DIGEST


@pytest.mark.parametrize("outcome", ["success", "cancel", "fail"])
def test_cleanup_on_every_pull_outcome(tmp_path, monkeypatch, outcome):
    from modellab.recorder import model_assets as assets
    from modellab.recorder.runtime import DockerRuntime
    rt = DockerRuntime(tmp_path / "state", model_root=tmp_path / "models", outpost_source=tmp_path / "source")
    image = {"Id":"sha256:" + "a"*64,"Os":"linux","Config":{}, "RepoDigests":["ollama/ollama@sha256:"+"b"*64]}
    cid = "b"*64
    items, commands = {}, []
    monkeypatch.setattr(rt, "_endpoint", lambda: "unix:///fixture")
    monkeypatch.setattr(rt, "_inspect", lambda endpoint, kind, ref, **kw: image if kind == "image" else items.get(ref))
    def docker(endpoint, *args, **kw):
        commands.append(args)
        if "create" in args:
            name = args[args.index("--name") + 1]
            labels = dict(args[i+1].split("=",1) for i, arg in enumerate(args) if arg == "--label")
            stage = args[args.index("--mount")+1].split(",")[1].removeprefix("src=")
            assert stage != str(rt.model_root) and os.path.commonpath([stage, rt.model_root]) == str(rt.model_root)
            assert "OLLAMA_HOST=127.0.0.1:11434" in args and "OLLAMA_NOPRUNE=1" in args
            assert "--publish" not in args and "bridge" in args
            items[name] = {"Id":cid, "Image":image["Id"], "Name":"/"+name, "Config":{"Labels":labels}}
            return cid
        if "rm" in args:
            assert args[-1] == cid
            items.clear()
            return ""
        return ""
    monkeypatch.setattr(rt,"_docker",docker)
    def pull(runtime, journal, stage, cancel, report):
        if outcome == "cancel":
            raise assets.Cancelled("cancelled")
        if outcome == "fail":
            raise ValueError("fixture transfer interrupted")
        monkeypatch.setattr(assets,"MODEL_DIGEST",fixture_model(stage))
    monkeypatch.setattr(assets, "_pull_model", pull)
    if outcome == "success":
        assets.install(rt,threading.Event(),lambda row:None)
        assert assets.verify_store(rt.model_root, threading.Event())
    else:
        with pytest.raises((ValueError, assets.Cancelled)):
            assets.install(rt,threading.Event(),lambda row:None)
        assert not (rt.model_root / TAG_FILE).exists()
        assert any(child.is_dir() for child in rt.model_root.glob(".modellab-*"))
    assert not items and not (rt.state/"model-preparation.json").exists()


def test_process_cancel_while_silent_and_stream_without_buffering():
    import sys
    from modellab.recorder.runtime import _run
    from modellab.recorder.model_assets import Cancelled, check_cancel
    cancel = threading.Event()
    seen = []
    def feed(data):
        seen.append(data)
        cancel.set()
    # One write: print() makes two ("chunk", then "\n") when PYTHONUNBUFFERED is set,
    # and the stream rightly passes on whatever one read returns.
    with pytest.raises(Cancelled):
        _run([sys.executable, "-c", "import os, time; os.write(1, b'chunk\\n'); time.sleep(10)"],
             stream=feed, checkpoint=lambda:check_cancel(cancel), timeout=2)
    assert seen == [b"chunk\n"]


def test_concurrent_custom_tag_wins_publication(tmp_path, monkeypatch):
    from modellab.recorder import model_assets as assets
    staged, shared = tmp_path/"stage", tmp_path/"models"
    shared.mkdir()
    monkeypatch.setattr(assets,"MODEL_DIGEST", fixture_model(staged))
    link = os.link
    def concurrent_link(src, dst, **kwargs):
        if dst == "0.6b":
            (shared / TAG_FILE).write_text("custom model installed concurrently")
        return link(src, dst, **kwargs)
    monkeypatch.setattr(os,"link",concurrent_link)
    with pytest.raises(ValueError,match="preserved"):
        assets.publish(staged, shared, threading.Event())
    assert (shared / TAG_FILE).read_text() == "custom model installed concurrently"


def test_recovery_refuses_foreign_container_and_retries_by_original_id(tmp_path, monkeypatch):
    from modellab.recorder.runtime import DockerRuntime
    rt = DockerRuntime(tmp_path/"state")
    rt.state.mkdir(mode=0o700)
    nonce = "a"*32
    endpoint = "unix:///fixture"
    cid = "b"*64
    j = {"session_id":nonce, "nonce":nonce, "ids":{"assets":cid}, "image":"sha256:"+"f"*64, "endpoint":endpoint}
    path = rt.state/"model-preparation.json"
    path.write_text(json.dumps(j))
    item = {"Name":"/"+rt._name(j,"assets"), "Id":cid, "Config":{"Labels":{}}, "Image":j["image"]}
    monkeypatch.setattr(rt,"_endpoint",lambda:endpoint)
    monkeypatch.setattr(rt,"_inspect",lambda *args,**kw:item)
    removed = []
    monkeypatch.setattr(rt,"_docker",lambda *args,**kw:removed.append(args))
    with pytest.raises(ValueError,match="ownership"):
        rt.recover()
    assert not removed and path.exists()
    item["Config"]["Labels"] = rt._labels(j,"assets")
    rt.recover()
    assert removed == [(endpoint,"container","rm","--force",cid)] and not path.exists()


def test_missing_image_pull_leaves_mutable_docker_tag_untouched(tmp_path, monkeypatch):
    from modellab.recorder import model_assets as assets
    from modellab.recorder.runtime import DockerRuntime
    rt = DockerRuntime(tmp_path/"state")
    ref = "ollama/ollama@sha256:7e8c7ba387b11b09dcce1eff1118b1ab433564ed263434a7730c209f2ee346f4"
    image = {"Id":"sha256:"+"a"*64,"Os":"linux","Config":{}, "RepoDigests":[ref]}
    pulls = []
    monkeypatch.setattr(rt,"_inspect",lambda endpoint, kind, value, **kw:image if value==ref and pulls else None)
    monkeypatch.setattr(rt,"_docker",lambda endpoint,*args,**kw:pulls.append(args))
    assert assets._image(rt,"unix:///test",threading.Event(),lambda progress:None) == image
    assert len(pulls)==1 and pulls[0][-1] == ref


def test_captured_runtime_image_can_serve_a_manual_tag_when_latest_is_absent(tmp_path, monkeypatch):
    from modellab.recorder import model_assets as assets
    from modellab.recorder.runtime import DockerRuntime
    rt = DockerRuntime(tmp_path/"state")
    rt.state.mkdir()
    image_id = "sha256:" + "d"*64
    (rt.state/"model-verified.json").write_text(json.dumps({"model_digest":assets.MODEL_DIGEST, "image_id":image_id}))
    monkeypatch.setattr(rt, "_inspect", lambda *args, **kw: None)
    assert assets.offline_image(rt, "existing:manual", "unix:///test") == image_id
    monkeypatch.setattr(rt, "_inspect", lambda *args, **kw: {"Id":"sha256:"+"a"*64})
    assert assets.offline_image(rt, "existing:manual", "unix:///test") == "ollama/ollama:latest"


def test_status_survives_missing_shared_file_without_opening_or_hashing_weights(tmp_path, monkeypatch):
    from modellab.recorder import model_assets as assets
    from modellab.recorder.runtime import DockerRuntime
    rt = DockerRuntime(tmp_path/"state", model_root=tmp_path/"models")
    monkeypatch.setattr(assets, "MODEL_DIGEST", fixture_model(rt.model_root))
    next((rt.model_root/"blobs").iterdir()).unlink()
    monkeypatch.setattr(assets, "_verify_blob", lambda *args: pytest.fail("A read hashed model data"))
    assert assets.status(rt)["local_manifest"] == "matching" and assets.status(rt)["verified"] is None


def test_stream_refuses_unbounded_progress_and_incomplete_http_headers():
    from modellab.recorder.model_assets import PullStream
    with pytest.raises(ValueError):
        PullStream(lambda row:None).feed(b'HTTP/1.0 200 OK\r\nX: '+b'x'*65537)
    with pytest.raises(ValueError):
        PullStream(lambda row:None).feed(b'HTTP/1.0 200 OK\r\n\r\n'+b'x'*65537)


def prepare_fixture(rt, monkeypatch, canonical, digest):
    import shutil
    from modellab.recorder import model_assets as assets
    monkeypatch.setattr(assets, "MODEL_DIGEST", digest)
    monkeypatch.setattr(rt, "_endpoint", lambda: "unix:///fixture")
    monkeypatch.setattr(assets, "_image", lambda *args: {"Id":"sha256:"+"a"*64})
    def download(rt, endpoint, image, stage, cancel, report):
        if not (stage / TAG_FILE).exists():
            for child in canonical.iterdir():
                shutil.copytree(child, stage / child.name, dirs_exist_ok=True)
    monkeypatch.setattr(assets, "_download", download)


def _crash_during_install(tmp_path, digest, stop_at):
    """Fresh interpreter. Abruptly exit at the selected filesystem boundary."""
    from pathlib import Path
    from modellab.recorder import model_assets as assets
    from modellab.recorder.runtime import DockerRuntime
    rt = DockerRuntime(tmp_path/"state", model_root=tmp_path/"models")
    prepare_fixture(rt, pytest.MonkeyPatch(), tmp_path/"canonical", digest)
    mkdir, link, verify, open_fd = os.mkdir, os.link, assets._verify_blob, os.open
    def after_open(name, flags, *args, **kwargs):
        fd = open_fd(name, flags, *args, **kwargs)
        if stop_at == "new_marker" and Path(name).name.startswith(".modellab-owner-") and flags & os.O_CREAT:
            os._exit(81)
        return fd
    def after_mkdir(name, *args, **kwargs):
        result = mkdir(name, *args, **kwargs)
        if stop_at == "new_folder" and Path(name).name.startswith(".modellab-qwen3-"):
            os._exit(81)
        return result
    def after_link(src, dst, **kwargs):
        result = link(src, dst, **kwargs)
        if stop_at == "tag_link" and dst == "0.6b":
            os._exit(81)
        return result
    def during_copy(directory, layer, cancel, output=None):
        if stop_at == "copy" and output is not None:
            output.write(b"partial publication copy")
            output.flush()
            os._exit(81)
        return verify(directory, layer, cancel, output)
    os.mkdir, os.link, assets._verify_blob, os.open = after_mkdir, after_link, during_copy, after_open
    assets.install(rt, threading.Event(), lambda row:None)


@pytest.mark.parametrize("stop_at", ["new_folder", "new_marker", "copy", "tag_link"])
def test_restart_at_publication_boundaries_preserves_foreign_files_and_settles_payload(tmp_path, monkeypatch, stop_at):
    import multiprocessing
    from modellab.recorder import model_assets as assets
    from modellab.recorder.runtime import DockerRuntime
    canonical = tmp_path/"canonical"
    rt = DockerRuntime(tmp_path/"state", model_root=tmp_path/"models")
    digest = fixture_model(canonical)
    prepare_fixture(rt, monkeypatch, canonical, digest)
    # Spawn a fresh Python interpreter even when pytest's worker has live threads.
    child = multiprocessing.get_context("spawn").Process(target=_crash_during_install, args=(tmp_path, digest, stop_at))
    child.start()
    try:
        child.join(15)
        assert child.exitcode == 81, "The crash fixture did not reach its selected boundary."
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        child.close()
    stage = next(rt.model_root.glob(".modellab-qwen3-*"))
    sentinel = stage/"unrelated"
    sentinel.write_bytes(b"other owner's file")
    rt.recover()
    assets.install(rt, threading.Event(), lambda row:None)
    assert sentinel.read_bytes() == b"other owner's file"
    assert assets.verify_store(rt.model_root,threading.Event())
    assert not list(rt.model_root.rglob(".modellab-publish-*"))
    for owned in rt.model_root.glob(".modellab-qwen3-*"):
        assert not list(owned.rglob("sha256-*")) and not (owned / TAG_FILE).exists()


def test_replacement_at_cleanup_is_never_recursively_deleted(tmp_path, monkeypatch):
    from modellab.recorder import model_assets as assets
    from modellab.recorder.runtime import DockerRuntime
    canonical, away = tmp_path/"canonical", tmp_path/"renamed"
    rt = DockerRuntime(tmp_path/"state", model_root=tmp_path/"models")
    prepare_fixture(rt, monkeypatch, canonical, fixture_model(canonical))
    same = os.path.samestat
    def swap_after_check(left, right):
        matches = same(left, right)
        candidates = list(rt.model_root.glob(".modellab-qwen3-*"))
        if (matches and candidates and not away.exists() and (rt.model_root/TAG_FILE).exists()
                and right.st_ino == candidates[0].stat().st_ino):
            stage = candidates[0]
            stage.rename(away)
            stage.mkdir(mode=0o700)
            (stage/"foreign").write_text("preserve me")
            fixture_model(stage)
        return matches
    monkeypatch.setattr(os.path, "samestat", swap_after_check)
    try:
        assets.install(rt, threading.Event(), lambda row:None)
    except (ValueError, FileNotFoundError):
        pass
    assert away.exists()
    assert not (away/TAG_FILE).exists()
    assert list(rt.model_root.glob(".modellab-qwen3-*/" + TAG_FILE))
    assert next(rt.model_root.glob(".modellab-qwen3-*/foreign")).read_text() == "preserve me"


def test_substituted_private_copy_survives_retry_and_other_stage_files_survive_cleanup(tmp_path, monkeypatch):
    from modellab.recorder import model_assets as assets
    from modellab.recorder.runtime import DockerRuntime
    rt = DockerRuntime(tmp_path/"state", model_root=tmp_path/"models")
    rt.model_root.mkdir()
    scratch = ".modellab-publish-" + "a"*32
    with rt._locked(), assets._directory(rt.model_root) as rootfd:
        with assets._stage(rt, rt.model_root, rootfd, create=True) as stage:
            (stage.path / scratch).write_bytes(b"part of an owned copy")
            stage.track_copy(scratch,(stage.path / scratch).stat())
            stage.save(phase="publish")
            original = stage.path / (scratch + ".moved")
            (stage.path / scratch).rename(original)
            replacement = stage.path / scratch
            replacement.write_bytes(b"other file with the same name")
    with pytest.raises(ValueError, match="replacement"):
        rt.recover()
    assert original.read_bytes() == b"part of an owned copy"
    assert replacement.read_bytes() == b"other file with the same name"


def test_publication_refuses_copy_swapped_while_writer_holds_original_fd(tmp_path, monkeypatch):
    from modellab.recorder import model_assets as assets
    source, shared = tmp_path/"stage", tmp_path/"models"
    shared.mkdir()
    monkeypatch.setattr(assets, "MODEL_DIGEST", fixture_model(source))
    foreign = None
    def substitute(name, info):
        nonlocal foreign
        foreign = source / name
        foreign.rename(source / "moved-copy")
        foreign.write_bytes(b"foreign data")
    with pytest.raises(ValueError, match="copy"):
        assets.publish(source, shared, threading.Event(), substitute)
    assert foreign.read_bytes() == b"foreign data"
    assert not (shared / TAG_FILE).exists()


def test_copied_lab_journal_cannot_claim_the_original_download_directory(tmp_path):
    import shutil
    from modellab.recorder import model_assets as assets
    from modellab.recorder.runtime import DockerRuntime
    store = tmp_path/"models"
    store.mkdir()
    original = DockerRuntime(tmp_path/"first", model_root=store)
    copied = DockerRuntime(tmp_path/"second", model_root=store)
    with original._locked(), assets._directory(store) as rootfd:
        with assets._stage(original, store, rootfd, create=True) as stage:
            stage.save(phase="publish")
            (stage.path/"foreign-to-second-lab").write_text("keep")
    copied.state.mkdir(mode=0o700)
    shutil.copyfile(original.state/"model-stage.json", copied.state/"model-stage.json")
    with pytest.raises(ValueError, match="another"):
        copied.recover()
    assert (stage.path/"foreign-to-second-lab").read_text() == "keep"


@pytest.mark.parametrize("replacement", ["absent", "unrelated_directory", "unrelated_link"])
def test_missing_idle_stage_allows_verified_check_and_then_restore(tmp_path, monkeypatch, replacement):
    from modellab.recorder import model_assets as assets
    from modellab.recorder.runtime import DockerRuntime
    rt = DockerRuntime(tmp_path/"state", model_root=tmp_path/"models")
    canonical = tmp_path/"canonical"
    prepare_fixture(rt, monkeypatch, canonical, fixture_model(canonical))
    def install():
        return assets.install(rt, threading.Event(), lambda row:None)
    install()
    stage = next(rt.model_root.glob(".modellab-qwen3-*"))
    stage.rename(tmp_path / "moved-idle")
    unrelated = tmp_path / "someone-else"
    unrelated.mkdir()
    (unrelated / "keep").write_text("unrelated")
    if replacement == "unrelated_directory":
        unrelated.rename(stage)
        unrelated = stage
    elif replacement == "unrelated_link":
        stage.symlink_to(unrelated, target_is_directory=True)
    assert install()["model_digest"] == assets.MODEL_DIGEST
    assert install()["model_digest"] == assets.MODEL_DIGEST
    (rt.model_root / TAG_FILE).unlink()
    install()
    assert assets.verify_store(rt.model_root, threading.Event())
    assert (unrelated/"keep").read_text() == "unrelated"
    if replacement == "unrelated_link":
        assert stage.is_symlink()
    assert (tmp_path / "moved-idle").is_dir()


def test_custom_tag_preserved_during_restart_without_blocking_other_recorder_work(tmp_path, monkeypatch):
    from modellab.recorder import model_assets as assets
    from modellab.recorder.service import RecorderService
    from types import SimpleNamespace
    data = tmp_path / "lab"
    data.mkdir()
    service = RecorderService(data, SimpleNamespace(publish=lambda event:None))
    rt = service.runtime
    rt.model_root = tmp_path / "models"
    rt.model_root.mkdir()
    with rt._locked(), assets._directory(rt.model_root) as rootfd:
        with assets._stage(rt, rt.model_root, rootfd, create=True) as stage:
            saved = stage.path / "blobs"
            saved.mkdir()
            (saved / "part").write_bytes(b"resumable")
            stage.save(phase="publish")
    custom = rt.model_root / TAG_FILE
    custom.parent.mkdir(parents=True)
    custom.write_bytes(b"my local model")
    from modellab.recorder.capture import CaptureStore
    from modellab.recorder.runtime import RuntimeHandle
    def start_local(sid, model, captures, models):
        assert model == "another:local"
        CaptureStore(captures).create(sid, {"model":model, "source_revision":rt.revision})
        return RuntimeHandle(sid, "a"*32)
    monkeypatch.setattr(rt, "start", start_local)
    monkeypatch.setattr(rt, "stop", lambda handle: None)
    try:
        service.startup()
        rt.recover()
        admitted = service.submit("start", model="another:local", tools_enabled=False)
        service._thread.join(2)
        assert service.operation["state"] == "succeeded" and service.handle.session_id == admitted["session_id"]
        assert assets.status(rt)["local_manifest"] == "conflict"
        assert custom.read_bytes() == b"my local model" and (saved/"part").read_bytes() == b"resumable"
    finally:
        service.shutdown()


NATIVE_TAG = "manifests-v2/ollama.com/library/qwen3/0.6b"
MANIFEST_TYPE = "application/vnd.docker.distribution.manifest.v2+json"


def current_store(root, *, observed=False):
    """The real 858/1021-byte manifests or the same official shape with tiny fixture blobs."""
    layers = [
        ("model", "7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa", 522640096),
        ("template", "ae370d884f108d16e7cc8fd5259ebc5773a0afa6e078b11f4ed7e39a27e0dfc4", 1723),
        ("license", "d18a5cc71b84bc4af394a31116bd3932b42241de70c77d2b76d69a314ec8aa12", 11338),
        ("params", "cff3f395ef3756ab63e58b0ad1b32bb6f802905cae1472e6a12034e4246fbbdb", 120)]
    blobs = root / "blobs"
    blobs.mkdir(parents=True)
    def layer(media, digest, size):
        if not observed:
            payload = ("fixture " + media).encode()
            size = len(payload)
            digest = hashlib.sha256(payload).hexdigest()
            (blobs / ("sha256-" + digest)).write_bytes(payload)
        return {"mediaType":media,"digest":"sha256:"+digest,"size":size}
    doc = {"schemaVersion":2,"mediaType":MANIFEST_TYPE,
           "config":layer("application/vnd.docker.container.image.v1+json",
                          "b0830f4ff6a0220cfd995455206353b0ed23c0aee865218b154b7a75087b4e55", 490),
           "layers":[layer("application/vnd.ollama.image."+name, digest, size) for name,digest,size in layers]}
    compact = lambda value: json.dumps(value,separators=(",",":")).encode()
    raw = compact(doc)
    ident = hashlib.sha256(raw).hexdigest()
    (blobs / ("sha256-" + ident)).write_bytes(raw)
    native = root / NATIVE_TAG
    native.parent.mkdir(parents=True)
    native.symlink_to("../../../../blobs/sha256-" + ident)
    doc["layers"].append({"mediaType":MANIFEST_TYPE,"digest":"sha256:"+ident,"size":len(raw)})
    wrapper = root / TAG_FILE
    wrapper.parent.mkdir(parents=True)
    wrapper.write_bytes(compact(doc))
    return ident, hashlib.sha256(wrapper.read_bytes()).hexdigest()


def test_observed_current_manifests_identify_canonical_tag_without_claiming_weights(tmp_path):
    from modellab.recorder import model_assets as assets
    from modellab.recorder.runtime import DockerRuntime
    rt = DockerRuntime(tmp_path/"state", model_root=tmp_path/"models")
    ident, anchor = current_store(rt.model_root, observed=True)
    assert ident == "7df6b6e09427a769808717c0a93cadc4ae99ed4eb8bf5ca557c90846becea435"
    assert anchor == "6f76d4346c34ba89df6e137fb661b4bb4daf322c1151b6ef0dfda981070a851f"
    assert ((rt.model_root/NATIVE_TAG).stat().st_size, (rt.model_root/TAG_FILE).stat().st_size) == (858,1021)
    assert assets.status(rt)["local_manifest"] == "matching"
    assert not assets.verify_store(rt.model_root,threading.Event())


@pytest.mark.parametrize("tags", ["anchor", "native_link", "anchor_and_native_file"])
def test_status_distinguishes_missing_canonical_blob_from_missing_names(tmp_path, tags):
    from modellab.recorder import model_assets as assets
    from modellab.recorder.runtime import DockerRuntime

    root = tmp_path / "models"
    rt = DockerRuntime(tmp_path / "state", model_root=root)
    ident, _ = current_store(root, observed=True)
    native, legacy = root / NATIVE_TAG, root / TAG_FILE
    blob = root / "blobs" / ("sha256-" + ident)
    if tags == "anchor":
        native.unlink()
    elif tags == "native_link":
        legacy.unlink()
    else:
        native.unlink()
        native.write_bytes(blob.read_bytes())
    blob.unlink()

    assert assets.status(rt)["local_manifest"] == "incomplete"
    assert not assets.verify_store(root, threading.Event())
    native.unlink(missing_ok=True)
    legacy.unlink(missing_ok=True)
    assert assets.status(rt)["local_manifest"] == "missing"


@pytest.mark.parametrize("first_tag", ["none", "legacy_anchor", "legacy_canonical"])
def test_retry_completes_both_projections_from_already_pulled_stage(tmp_path, monkeypatch, first_tag):
    import shutil
    from modellab.recorder import model_assets as assets
    from modellab.recorder.runtime import DockerRuntime
    root = tmp_path/"models"
    root.mkdir()
    rt = DockerRuntime(tmp_path/"state", model_root=root)
    with rt._locked(), assets._directory(root) as fd, assets._stage(rt,root,fd,create=True) as stage:
        ident, anchor = current_store(stage.path)
        stage.save(phase="publish")
    monkeypatch.setattr(assets,"MODEL_DIGEST",ident)
    monkeypatch.setattr(assets,"LEGACY_ANCHOR_DIGEST",anchor,raising=False)
    monkeypatch.setattr(assets,"_image",lambda *args: {"Id":"sha256:"+"a"*64})
    monkeypatch.setattr(rt,"_endpoint",lambda:"unix:///fixture")
    monkeypatch.setattr(assets,"_download",lambda *args: pytest.fail("Verified staging was downloaded again"))
    # Simulate an exit after the legacy name appears but before the canonical v2 name.
    legacy = root/TAG_FILE
    if first_tag != "none":
        shutil.copytree(stage.path/"blobs",root/"blobs")
        legacy.parent.mkdir(parents=True)
        legacy.write_bytes((stage.path/(TAG_FILE if first_tag=="legacy_anchor" else NATIVE_TAG)).read_bytes())
        inode = legacy.stat().st_ino
    rt.recover()
    assert (stage.path/NATIVE_TAG).exists()
    result = assets.install(rt,threading.Event(),lambda row:None)
    assert result["model_digest"] == ident
    if first_tag == "none":
        assert hashlib.sha256(legacy.read_bytes()).hexdigest() == anchor
    else:
        assert legacy.stat().st_ino == inode
    assert (root/NATIVE_TAG).readlink().as_posix() == "../../../../blobs/sha256-" + ident
    assert assets.verify_store(root,threading.Event())
    assert not os.path.lexists(stage.path/NATIVE_TAG) and not (stage.path/TAG_FILE).exists()
    assert not list((stage.path/"blobs").iterdir())


@pytest.mark.parametrize("alter", ["native_custom", "legacy_custom", "native_escape", "blob_link"])
def test_current_publication_preserves_conflicts_in_either_projection(tmp_path,monkeypatch,alter):
    from modellab.recorder import model_assets as assets
    stage, shared = tmp_path/"stage", tmp_path/"models"
    ident, anchor = current_store(stage)
    current_store(shared)
    monkeypatch.setattr(assets,"MODEL_DIGEST",ident)
    monkeypatch.setattr(assets,"LEGACY_ANCHOR_DIGEST",anchor,raising=False)
    native, legacy = shared/NATIVE_TAG, shared/TAG_FILE
    if alter == "legacy_custom":
        legacy.write_bytes(b"custom legacy")
    elif alter == "blob_link":
        blob = shared/"blobs"/("sha256-"+ident)
        blob.unlink()
        blob.symlink_to(stage/"blobs"/blob.name)
    else:
        native.unlink()
        if alter == "native_custom":
            native.write_bytes(b"custom native")
        else:
            native.symlink_to(stage/NATIVE_TAG)
    before = (native.lstat().st_ino,legacy.lstat().st_ino)
    with pytest.raises((ValueError,OSError)):
        assets.publish(stage,shared,threading.Event())
    assert before == (native.lstat().st_ino,legacy.lstat().st_ino)


def test_local_native_only_store_prepares_readonly_scan_roots_without_download(tmp_path, monkeypatch):
    import shutil
    from modellab.recorder import model_assets as assets
    from modellab.recorder.runtime import DockerRuntime

    rt = DockerRuntime(tmp_path/"state", model_root=tmp_path/"models")
    ident, anchor = current_store(rt.model_root)
    shutil.rmtree(rt.model_root/"manifests")
    native_identity = (rt.model_root/NATIVE_TAG).lstat().st_ino
    monkeypatch.setattr(assets, "MODEL_DIGEST", ident)
    monkeypatch.setattr(assets, "LEGACY_ANCHOR_DIGEST", anchor)
    monkeypatch.setattr(rt, "_endpoint", lambda: "unix:///fixture")
    monkeypatch.setattr(assets, "_image", lambda *args: {"Id":"sha256:"+"a"*64})
    monkeypatch.setattr(assets, "_download", lambda *args: pytest.fail("Verified store was downloaded again"))
    assert assets.install(rt, threading.Event(), lambda row: None)["model_digest"] == ident
    assert (rt.model_root/"manifests").is_dir()
    assert (rt.model_root/NATIVE_TAG).lstat().st_ino == native_identity


def test_interruption_at_native_link_keeps_stage_until_both_names_are_published(tmp_path, monkeypatch):
    from modellab.recorder import model_assets as assets
    from modellab.recorder.runtime import DockerRuntime

    root = tmp_path / "models"
    root.mkdir()
    rt = DockerRuntime(tmp_path / "state", model_root=root)
    with rt._locked(), assets._directory(root) as fd, assets._stage(rt, root, fd, create=True) as stage:
        ident, anchor = current_store(stage.path)
        stage.save(phase="publish")
    monkeypatch.setattr(assets, "MODEL_DIGEST", ident)
    monkeypatch.setattr(assets, "LEGACY_ANCHOR_DIGEST", anchor)
    monkeypatch.setattr(rt, "_endpoint", lambda: "unix:///fixture")
    monkeypatch.setattr(assets, "_image", lambda *args: {"Id": "sha256:" + "a" * 64})
    monkeypatch.setattr(assets, "_download", lambda *args: pytest.fail("Verified staging was downloaded again"))

    def interrupt(target, name, *, dir_fd):
        assert name == "0.6b" and target == "../../../../blobs/sha256-" + ident
        assert (root / TAG_FILE).exists()
        raise OSError("interrupted before native tag publication")

    with monkeypatch.context() as fault:
        fault.setattr(os, "symlink", interrupt)
        with pytest.raises(OSError, match="interrupted before native"):
            assets.install(rt, threading.Event(), lambda row: None)
    rt.recover()
    assert assets.status(rt)["local_manifest"] == "incomplete"
    assert (stage.path / NATIVE_TAG).exists()
    assert (stage.path / TAG_FILE).exists()
    assert not (rt.state / "model-verified.json").exists()
    assets.install(rt, threading.Event(), lambda row: None)
    assert assets.verify_store(root, threading.Event())
    assert (root / NATIVE_TAG).is_symlink()
    assert not list((stage.path / "blobs").iterdir())
