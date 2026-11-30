"""Prepare the single curated local model without giving Ollama write access to shared models."""
import contextlib
import hashlib
import json
import os
import re
import stat
import tempfile
import time
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
import uuid

MODEL = "qwen3:0.6b"
IMAGE_TAG = "ollama/ollama:latest"
IMAGE_RELEASE = "ollama/ollama@sha256:7e8c7ba387b11b09dcce1eff1118b1ab433564ed263434a7730c209f2ee346f4"
MODEL_DIGEST = "7df6b6e09427a769808717c0a93cadc4ae99ed4eb8bf5ca557c90846becea435"
LEGACY_ANCHOR_DIGEST = "6f76d4346c34ba89df6e137fb661b4bb4daf322c1151b6ef0dfda981070a851f"
NATIVE_DIR = ("manifests-v2", "ollama.com", "library", "qwen3")
TAG_DIR = ("manifests", "registry.ollama.ai", "library", "qwen3")
TAG = "0.6b"
DIGEST = re.compile(r"sha256:[a-f0-9]{64}\Z")
LINE_LIMIT = 65536


class Cancelled(RuntimeError):
    pass


def check_cancel(cancel):
    if cancel.is_set():
        raise Cancelled("Model preparation was cancelled.")


@contextlib.contextmanager
def _directory(root, parts=(), *, create=False):
    flags = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
    fd = os.dup(root) if isinstance(root, int) else os.open(root, flags)
    try:
        for part in parts:
            if create:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, mode=0o755, dir_fd=fd)
                    os.fsync(fd)
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


@contextlib.contextmanager
def _file(directory, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as file:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected a regular model file.")
        yield file


def _small_file(folder, name):
    with _file(folder, name) as file:
        raw = file.read(LINE_LIMIT + 1)
    if len(raw) > LINE_LIMIT:
        raise ValueError("The model manifest exceeds its size limit.")
    return raw


def _named_tags(root):
    """Read only these two names. Interpret the native link text without following it."""
    tags = {}
    for directory in (TAG_DIR, NATIVE_DIR):
        try:
            with _directory(root, directory) as folder:
                info = os.stat(TAG, dir_fd=folder, follow_symlinks=False)
                if directory == NATIVE_DIR and stat.S_ISLNK(info.st_mode):
                    target = os.readlink(TAG, dir_fd=folder)
                    if target != "../../../../blobs/sha256-" + MODEL_DIGEST:
                        raise ValueError("The native Qwen3 tag points elsewhere. Its contents were preserved.")
                    tags[directory] = target
                else:
                    raw = _small_file(folder, TAG)
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest != MODEL_DIGEST and not (directory == TAG_DIR and digest == LEGACY_ANCHOR_DIGEST):
                        raise ValueError("The existing Qwen3 tag differs from the curated model. Its contents were preserved.")
                    tags[directory] = raw
        except FileNotFoundError:
            continue
    return tags


@dataclass
class _Manifest:
    tags: dict
    layers: list
    canonical_blob: dict
    usable: bool


class _MissingTag(FileNotFoundError):
    """Neither name for the curated model exists in the store."""


def _manifest(root):
    tags = _named_tags(root)
    if not tags:
        raise _MissingTag("No local Qwen3 tag.")
    legacy = tags.get(TAG_DIR)
    native = tags.get(NATIVE_DIR)
    legacy_canonical = legacy is not None and hashlib.sha256(legacy).hexdigest() == MODEL_DIGEST
    anchor = legacy is not None and not legacy_canonical
    needs_blob = anchor or isinstance(native, str)
    if needs_blob:
        # The native symlink and the legacy downgrade anchor both name this
        # one pinned blob. Its directory and its final inode must be real.
        with _directory(root, ("blobs",)) as blobs:
            raw = _small_file(blobs, "sha256-" + MODEL_DIGEST)
        if hashlib.sha256(raw).hexdigest() != MODEL_DIGEST:
            raise ValueError("The canonical Qwen3 manifest blob failed its SHA-256 check.")
    else:
        raw = native if native is not None else legacy
    document = json.loads(raw)
    layers = [document["config"], *document["layers"]]
    if not all(DIGEST.fullmatch(row["digest"]) and type(row["size"]) is int and row["size"] >= 0 for row in layers):
        raise ValueError("The curated model manifest has invalid layer descriptions.")
    canonical_blob = {"mediaType":"application/vnd.docker.distribution.manifest.v2+json",
                      "digest":"sha256:" + MODEL_DIGEST, "size":len(raw)}
    if anchor and json.loads(legacy) != dict(document, layers=[*document["layers"], canonical_blob]):
        raise ValueError("The legacy Qwen3 tag does not describe the canonical model and manifest.")
    if needs_blob:
        layers.append(canonical_blob)
    # With only the downgrade anchor, native discovery could report the anchor's
    # digest. Retry still needs to make the canonical native tag visible.
    return _Manifest(tags, layers, canonical_blob, native is not None or legacy_canonical)


def _verify_blob(directory, layer, cancel, output=None):
    name = layer["digest"].replace(":", "-")
    digest = hashlib.sha256()
    with _file(directory, name) as file:
        before = os.fstat(file.fileno())
        if before.st_size != layer["size"]:
            raise ValueError("A model file has a different size. The existing file was preserved.")
        while chunk := file.read(1024 * 1024):
            check_cancel(cancel)
            digest.update(chunk)
            if output is not None:
                output.write(chunk)
        current = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if (not os.path.samestat(before, current) or before.st_mtime_ns != current.st_mtime_ns
                or digest.hexdigest() != layer["digest"][7:]):
            raise ValueError("A model file failed its SHA-256 check. The existing file was preserved.")


def verify_store(root, cancel):
    try:
        manifest = _manifest(root)
        if not manifest.usable:
            return False
        with _directory(root, ("blobs",)) as blobs:
            for layer in manifest.layers:
                _verify_blob(blobs, layer, cancel)
    except FileNotFoundError:
        return False
    return True


def _publish_file(scratch, folder, name, write, track_copy):
    """Link a complete, fsynced temporary inode. Never replace another writer's destination."""
    temp = ".modellab-publish-" + uuid.uuid4().hex
    fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644, dir_fd=scratch)
    identity = os.fstat(fd)
    def check_copy():
        if not os.path.samestat(identity, os.stat(temp, dir_fd=scratch, follow_symlinks=False)):
            raise ValueError("The private publication copy changed identity. The replacement was preserved.")
    try:
        with os.fdopen(fd, "wb") as file:
            if track_copy:
                track_copy(temp, identity)
            write(file)
            file.flush()
            os.fsync(file.fileno())
        check_copy()
        try:
            os.link(temp, name, src_dir_fd=scratch, dst_dir_fd=folder, follow_symlinks=False)
        except FileExistsError:
            return False
        os.fsync(folder)
        return True
    finally:
        check_copy()
        os.unlink(temp, dir_fd=scratch)
        os.fsync(scratch)


def publish(staged, shared, cancel, track_copy=None):
    with _directory(staged) as scratch:
        _publish_files(scratch, shared, cancel, track_copy)


def _publish_files(staged, shared, cancel, track_copy):
    manifest = _manifest(staged)
    if not manifest.usable:
        raise ValueError("The staged model is missing its canonical native tag.")
    _named_tags(shared)  # Preserve a custom name in either layout before adding anything.
    with _directory(staged, ("blobs",)) as source, _directory(shared, ("blobs",), create=True) as target:
        for layer in manifest.layers:
            check_cancel(cancel)
            try:
                _verify_blob(target, layer, cancel)
            except FileNotFoundError:
                if not _publish_file(staged, target, layer["digest"].replace(":", "-"),
                                     lambda output: _verify_blob(source, layer, cancel, output), track_copy):
                    _verify_blob(target, layer, cancel)  # Another writer won the link race.
    # Both old canonical tags and the approved downgrade anchor are valid legacy
    # representations. Publish the native identity last, preserving existing names.
    for directory, tag in manifest.tags.items():
        check_cancel(cancel)
        if directory in _named_tags(shared):
            continue
        with _directory(shared, directory, create=True) as folder:
            if isinstance(tag, str):
                try:
                    os.symlink(tag, TAG, dir_fd=folder)
                except FileExistsError:
                    pass
                os.fsync(folder)
            else:
                _publish_file(staged, folder, TAG, lambda output: output.write(tag), track_copy)
        if directory not in _named_tags(shared):
            raise ValueError("A Qwen3 model tag changed during publication.")


def progress(label, digest=None, completed=None, total=None):
    return dict(label=label, digest=digest, completed=completed, total=total)


class PullStream:
    """Read bounded HTTP/1.0 headers and newline-delimited progress from the private Ollama."""
    def __init__(self, report):
        self.report = report
        self.buffer = bytearray()
        self.headers = False
        self.success = False

    def feed(self, data):
        self.buffer.extend(data)
        if not self.headers:
            end = self.buffer.find(b"\r\n\r\n")
            if end > LINE_LIMIT or end < 0 and len(self.buffer) > LINE_LIMIT:
                raise ValueError("The preparation HTTP headers exceeded their limit.")
            if end < 0:
                return
            lines = bytes(self.buffer[:end]).split(b"\r\n")
            if (not re.fullmatch(rb"HTTP/1\.[01] 200(?: [^\r\n]*)?", lines[0]) or
                    any(line.lower().startswith(b"transfer-encoding:") for line in lines[1:])):
                raise ValueError("Ollama did not return a successful connection-close pull response.")
            del self.buffer[:end + 4]
            self.headers = True
        while (end := self.buffer.find(b"\n")) >= 0:
            if end > LINE_LIMIT or self.success:
                raise ValueError("Unexpected data in the Ollama pull response.")
            row = json.loads(self.buffer[:end])
            del self.buffer[:end + 1]
            if not isinstance(row, dict) or row.get("error") or not isinstance(row.get("status"), str):
                raise ValueError("Ollama could not finish the pull. " + str(row.get("error", ""))[:300]
                                 if isinstance(row, dict) else "Invalid Ollama pull record.")
            status = row["status"]
            self.success = status == "success"
            digest, done, total = (row.get(k) for k in ("digest", "completed", "total"))
            if (isinstance(digest, str) and DIGEST.fullmatch(digest) and type(done) is int
                    and type(total) is int and 0 <= done <= total):
                self.report(progress("Downloading model file", digest, done, total))
            else:
                self.report(progress(status[:160]))
        if len(self.buffer) > LINE_LIMIT:
            raise ValueError("An Ollama progress record exceeded its limit.")

    def finish(self):
        if not self.success or self.buffer:
            raise ValueError("Ollama ended the transfer before confirming completion.")


# Ubuntu supplies /bin/bash (/dev/tcp support) and /bin/cat in the official image.
# Only fixed lab-constructed HTTP bytes reach stdin. Neither the listener nor a port
# forward is exposed to other containers, browsers or the host.
HTTP_PIPE = ('set -e; exec 3<>/dev/tcp/127.0.0.1/11434; '
             '/bin/cat >&3; exec /bin/cat <&3')


def _api(rt, journal, *, pull=False, **kwargs):
    body = json.dumps({"model": MODEL, "stream": True}).encode() if pull else b""
    route = "POST /api/pull" if pull else "GET /api/tags"
    request = (route + " HTTP/1.0\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\n"
               + "Content-Length: " + str(len(body)) + "\r\n\r\n").encode() + body
    return rt._docker(journal["endpoint"], "container", "exec", "-i", journal["ids"]["assets"],
                      "/bin/bash", "-c", HTTP_PIPE, data=request, **kwargs)


def _tags(rt, journal):
    response = _api(rt, journal, timeout=5)
    headers, separator, body = response.partition("\r\n\r\n")
    if not separator or not re.fullmatch(r"HTTP/1\.[01] 200(?: [^\r\n]*)?", headers.split("\r\n", 1)[0]):
        raise ValueError("The private Ollama process could not list its models.")
    return json.loads(body)["models"]


def _pull_model(rt, journal, stage, cancel, report):
    from .runtime import RuntimeFailure
    deadline = time.monotonic() + 45
    while True:
        check_cancel(cancel)
        try:
            _tags(rt, journal)
            break
        except RuntimeFailure:
            if time.monotonic() >= deadline:
                raise RuntimeFailure("The private Ollama process did not become ready.")
            cancel.wait(.25)
    stream = PullStream(report)
    _api(rt, journal, pull=True, timeout=7200, stream=stream.feed, checkpoint=lambda: check_cancel(cancel))
    stream.finish()
    if not any(row.get("name") == MODEL and row.get("digest") == MODEL_DIGEST for row in _tags(rt, journal)):
        raise ValueError("Ollama did not list the exact curated model digest after the transfer.")


def _identity(info):
    return [info.st_dev, info.st_ino]


class _Stage:
    """All host reads, publication copies and cleanup use this already validated directory."""
    def __init__(self, rt, rootfd, fd, record):
        self.rt, self.rootfd, self.fd, self.record = rt, rootfd, fd, record
        self.name = ".modellab-qwen3-" + record["nonce"]
        self.path = rt.model_root.resolve() / self.name

    def save(self, **changes):
        from .runtime import _save
        self.record.update(changes)
        _save(self.rt.state / "model-stage.json", self.record)

    def check_name(self):
        if not os.path.samestat(os.fstat(self.fd), os.stat(self.name, dir_fd=self.rootfd, follow_symlinks=False)):
            raise ValueError("The private staging directory was moved. The replacement was preserved.")

    def track_copy(self, name, info):
        # An unrecorded file can only be empty. Record its identity before writing any model bytes.
        self.save(copy={"name":name, "identity":_identity(info)})

    def settle_copy(self):
        copy = self.record.get("copy")
        if not copy:
            return
        if not re.fullmatch(r"\.modellab-publish-[a-f0-9]{32}", copy["name"]):
            raise ValueError("Invalid private publication copy record.")
        try:
            info = os.stat(copy["name"], dir_fd=self.fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(info.st_mode) or _identity(info) != copy["identity"]:
                raise ValueError("The publication copy changed identity. The replacement was preserved.")
            os.unlink(copy["name"], dir_fd=self.fd)
            os.fsync(self.fd)
        self.save(copy=None)

    def clear_published_files(self, manifest, cancel):
        # The private directory itself remains as a reusable anchor. POSIX cannot
        # condition removal of a shared parent name on its still naming this inode.
        self.check_name()
        self.settle_copy()
        for directory in _named_tags(self.fd):
            with _directory(self.fd, directory) as tags:
                os.unlink(TAG, dir_fd=tags)
                os.fsync(tags)
        known = {row["digest"]:row for row in [*manifest.layers, manifest.canonical_blob]}
        with contextlib.suppress(FileNotFoundError):
            with _directory(self.fd, ("blobs",)) as blobs:
                for layer in known.values():
                    try:
                        _verify_blob(blobs, layer, cancel)
                    except FileNotFoundError:
                        continue
                    os.unlink(layer["digest"].replace(":", "-"), dir_fd=blobs)
                os.fsync(blobs)
        self.check_name()
        self.save(phase="idle")


@contextlib.contextmanager
def _stage(rt, root, rootfd, *, create):
    """Pair an open stage inode with an intent and an atomically created marker."""
    from .runtime import _read, _save
    record_path = rt.state / "model-stage.json"
    try:
        record = _read(record_path)
    except FileNotFoundError:
        record = None
    idle = record is not None and record.get("phase") == "idle" and record.get("copy") is None
    if idle and not create:
        # The shared model already verifies and there is no owned work to settle.
        yield None
        return
    root_identity = _identity(os.fstat(rootfd))
    workspace = str(rt.state.resolve())
    if record is not None and (record.get("workspace") != workspace or record.get("root") != str(root)
            or record.get("root_identity") != root_identity
            or not re.fullmatch(r"[a-f0-9]{32}", record.get("nonce", ""))
            or record.get("phase") not in ("initialising", "download", "publish", "idle")):
        if not idle:
            raise ValueError("The private staging record belongs to another model store.")
        record = None
    with contextlib.ExitStack() as opened:
        if record is not None and record.get("identity") is not None:
            try:
                stage = opened.enter_context(_open_stage(rt, rootfd, record))
            except (OSError, ValueError):
                if not idle:
                    raise
                # An idle directory may have been removed, moved or replaced. Leave
                # that name and its contents alone when making the new private claim.
            else:
                yield stage
                return
        if not create:
            yield None
            return
        # A crash after mkdir but before binding the inode can leave an empty, unproved
        # directory. Never adopt or remove it. No payload can be written in this phase.
        nonce = uuid.uuid4().hex
        record = {"workspace":workspace, "root":str(root), "root_identity":root_identity, "nonce":nonce, "identity":None,
                  "phase":"initialising", "copy":None}
        _save(record_path, record)
        os.mkdir(".modellab-qwen3-" + nonce, 0o700, dir_fd=rootfd)
        os.fsync(rootfd)
        yield opened.enter_context(_open_stage(rt, rootfd, record))


@contextlib.contextmanager
def _open_stage(rt, rootfd, record):
    from .runtime import _save
    record_path = rt.state / "model-stage.json"
    name = ".modellab-qwen3-" + record["nonce"]
    with _directory(rootfd, (name,)) as fd:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("The private model staging directory could not be verified.")
        if record["identity"] is None:
            if os.listdir(fd):
                raise ValueError("The newly allocated staging directory is occupied.")
            record["identity"] = _identity(info)
            _save(record_path, record)
        if record["identity"] != _identity(info):
            raise ValueError("The model staging directory changed identity. The replacement was preserved.")
        stage = _Stage(rt, rootfd, fd, record)
        marker = ".modellab-owner-" + record["nonce"]
        if record["phase"] == "initialising":
            try:
                mark = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=fd)
            except FileExistsError:
                pass
            else:
                os.close(mark)
                os.fsync(fd)
        with _file(fd, marker) as file:
            info = os.fstat(file.fileno())
            if info.st_size or info.st_nlink != 1 or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise ValueError("The owned staging marker is invalid.")
        if record["phase"] == "initialising":
            stage.save(phase="download")
        yield stage


def recover(rt):
    _recover_container(rt)
    from .runtime import _read
    try:
        record = _read(rt.state / "model-stage.json")
    except FileNotFoundError:
        return
    if record.get("phase") != "publish":
        return
    root = rt.model_root.resolve()
    with _directory(root) as rootfd, _stage(rt, root, rootfd, create=False) as stage:
        if stage:
            stage.settle_copy()
            cancel = threading.Event()
            # A separate local Ollama can own or change the shared tag. Once our
            # container and private copy are settled, this is a model-job outcome.
            # Preserve staging for explicit retry and leave other recorder jobs usable.
            try:
                if not verify_store(rootfd, cancel):
                    return
                manifest = _manifest(rootfd)
            except (ValueError, OSError):
                return
            if _named_tags(stage.fd).keys() <= manifest.tags.keys():
                stage.clear_published_files(manifest, cancel)


def _recover_container(rt):
    """Must hold the runtime lock. Keep the journal on any unproved identity."""
    from .runtime import CID, _read, _sync
    path = rt.state / "model-preparation.json"
    if not os.path.lexists(path):
        return
    journal = _read(path)
    if (not isinstance(journal, dict) or not isinstance(journal.get("nonce"), str)
            or not re.fullmatch(r"[a-f0-9]{32}", journal["nonce"]) or journal.get("session_id") != journal["nonce"]
            or not isinstance(journal.get("ids"), dict) or journal["ids"].keys() - {"assets"}
            or any(not isinstance(cid, str) or not CID.fullmatch(cid) for cid in journal["ids"].values())
            or journal.get("endpoint") != rt._endpoint()):
        raise ValueError("The saved preparation identity or Docker engine does not match.")
    item = rt._owned(journal, "assets", optional=True)
    if item:
        if item["Image"] != journal["image"]:
            raise ValueError("The temporary Ollama process has a different image identity.")
        rt._docker(journal["endpoint"], "container", "rm", "--force", item["Id"])
    path.unlink()
    _sync(rt.state)


def _image(rt, endpoint, cancel, report):
    from .runtime import IMAGE
    if rt.ollama_image != IMAGE_TAG:
        raise ValueError("This installation requires the official Ollama image configured for this recorder.")
    image = rt._inspect(endpoint, "image", IMAGE_TAG, optional=True)
    if image is None:
        image = rt._inspect(endpoint, "image", IMAGE_RELEASE, optional=True)
    if image is None:
        report(progress("Downloading the official Ollama runtime image"))
        with tempfile.TemporaryDirectory(prefix="modellab-ollama-registry-") as config:
            # A nonempty anonymous auth map avoids Docker Desktop looking up personal credentials.
            with open(os.path.join(config, "config.json"), "w") as file:
                json.dump({"auths": {"https://index.docker.io/v1/": {}}}, file)
            rt._docker(endpoint, "--config", config, "image", "pull", "--quiet", IMAGE_RELEASE,
                       timeout=7200, checkpoint=lambda: check_cancel(cancel))
        image = rt._inspect(endpoint, "image", IMAGE_RELEASE)
    if (not image or not IMAGE.fullmatch(image["Id"]) or image.get("Os") != "linux"
            or not any(re.fullmatch(r"(?:docker\.io/)?ollama/ollama@sha256:[0-9a-f]{64}", digest)
                       for digest in image.get("RepoDigests") or [])):
        raise ValueError("The existing Ollama image lacks an official registry digest. Its tag was preserved.")
    if (image["Config"].get("Volumes") or {}).keys() - {"/root/.ollama"}:
        raise ValueError("The Ollama image requests an unexpected volume.")
    return image


def _download(rt, endpoint, image, stage, cancel, report):
    from .runtime import CID, _save
    nonce = uuid.uuid4().hex
    journal = {"nonce":nonce, "session_id":nonce, "endpoint":endpoint, "ids":{}, "image":image["Id"]}
    path = rt.state / "model-preparation.json"
    _save(path, journal)
    try:
        labels = [arg for k, v in rt._labels(journal, "assets").items() for arg in ("--label", k + "=" + v)]
        with tempfile.TemporaryDirectory(prefix="modellab-ollama-container-") as config:
            cid = rt._docker(endpoint, "--config", config, "container", "create", "--name", rt._name(journal, "assets"),
                             "--pull=never", "--network", "bridge", "--read-only", "--cap-drop=ALL",
                             "--security-opt=no-new-privileges", "--pids-limit=256", "--no-healthcheck",
                             "--user", f"{os.getuid()}:{os.getgid()}", "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,mode=1777,size=32m",
                             "--tmpfs", "/root/.ollama:rw,nosuid,nodev,noexec,mode=0700,size=1m",
                             "--mount", f"type=bind,src={stage},dst=/models", "-e", "HOME=/tmp",
                             "-e", "OLLAMA_MODELS=/models", "-e", "OLLAMA_HOST=127.0.0.1:11434",
                             "-e", "OLLAMA_NOPRUNE=1", "-e", "OLLAMA_NO_CLOUD=1",
                             *labels, "--entrypoint", "/bin/bash", image["Id"], "-c",
                             '[[ -f "$1" && ! -L "$1" && ! -s "$1" ]] || exit 87; exec /bin/ollama serve',
                             "modellab-preparation", "/models/.modellab-owner-" + stage.name.removeprefix(".modellab-qwen3-"))
        if not CID.fullmatch(cid):
            raise ValueError("Docker returned an invalid preparation container ID.")
        journal["ids"]["assets"] = cid
        _save(path, journal)
        rt._owned(journal, "assets")
        check_cancel(cancel)
        rt._docker(endpoint, "container", "start", cid)
        _pull_model(rt, journal, stage, cancel, report)
    finally:
        _recover_container(rt)


def offline_image(rt, model, endpoint):
    """An install by digest need not create or retarget the user's latest tag."""
    from .runtime import IMAGE, _read
    if rt.ollama_image == IMAGE_TAG:
        try:
            receipt = _read(rt.state / "model-verified.json")
        except FileNotFoundError:
            pass
        else:
            if receipt.get("model_digest") != MODEL_DIGEST or not IMAGE.fullmatch(receipt["image_id"]):
                raise ValueError("The saved Ollama runtime identity could not be verified.")
            if model == MODEL or rt._inspect(endpoint, "image", IMAGE_TAG, optional=True) is None:
                return receipt["image_id"]
    return rt.ollama_image


def status(rt):
    from .runtime import _read
    try:
        receipt = _read(rt.state / "model-verified.json")
    except FileNotFoundError:
        receipt = None
    # A receipt is historical. Reads neither probe Docker nor hash hundreds of MB.
    try:
        manifest = "matching" if _manifest(rt.model_root).usable else "incomplete"
    except _MissingTag:
        manifest = "missing"
    except FileNotFoundError:
        manifest = "incomplete"
    except (ValueError, OSError):
        manifest = "conflict"
    return {"model":MODEL, "image":IMAGE_TAG, "model_root":str(rt.model_root), "verified":receipt,
            "local_manifest":manifest}


def install(rt, cancel, report, *, finalise=None):
    from .runtime import _save
    with rt._locked():
        if any(os.path.lexists(rt.state / name) for name in ("active.json", "model-preparation.json")):
            raise ValueError("Finish or clean up the active recorder before downloading.")
        root = rt.model_root.resolve()
        if (rt.model_root.is_symlink() or root == root.parent or any(c in str(root) for c in (",", '"', "\n"))
                or any(root.is_relative_to(p) or p.is_relative_to(root)
                       for p in (rt.source.resolve(), rt.state.resolve(), rt.capture_root.resolve()))):
            raise ValueError("Choose a separate model store outside the lab and Outpost source.")
        check_cancel(cancel)
        endpoint = rt._endpoint()
        image = _image(rt, endpoint, cancel, report)
        root.mkdir(mode=0o755, exist_ok=True, parents=True)
        report(progress("Checking local model files"))
        with _directory(root) as rootfd:
            for layout in ("manifests", "manifests-v2"):
                # The current daemon enumerates both roots. Pre-create even the
                # empty alternate so offline discovery on a read-only mount works.
                with _directory(rootfd, (layout,), create=True):
                    pass
            local = verify_store(rootfd, cancel)
            with _stage(rt, root, rootfd, create=not local) as stage:
                if stage:
                    stage.settle_copy()
                    if local and stage.record["phase"] == "publish":
                        local = _named_tags(stage.fd).keys() <= _named_tags(rootfd).keys()
                    if not local:
                        if stage.record["phase"] != "publish" or not verify_store(stage.fd, cancel):
                            stage.check_name()
                            stage.save(phase="download")
                            report(progress("Preparing the model download"))
                            _download(rt, endpoint, image, stage.path, cancel, report)
                            stage.check_name()
                        report(progress("Verifying and saving the model files"))
                        stage.save(phase="publish")
                        publish(stage.fd, rootfd, cancel, stage.track_copy)
                        if not verify_store(rootfd, cancel):
                            raise ValueError("The installed model changed before verification finished.")
                    if stage.record["phase"] != "idle":
                        manifest = _manifest(rootfd)
                        if stage.record["phase"] == "publish" and not _named_tags(stage.fd).keys() <= manifest.tags.keys():
                            raise ValueError("A model tag disappeared before publication finished. Retry the download.")
                        stage.save(phase="publish")
                        stage.clear_published_files(manifest, cancel)
        check_cancel(cancel)
        if finalise:
            finalise()
        receipt = {"checked_at":datetime.now(UTC).isoformat(), "image_id":image["Id"], "model_digest":MODEL_DIGEST}
        _save(rt.state / "model-verified.json", receipt)
        return receipt
