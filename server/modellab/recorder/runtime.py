"""Start and control one disposable, offline Outpost session on a local Docker engine."""
import contextlib
import fcntl
import hashlib
import json
import os
import re
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from modellab.paths import REPOSITORY

from .capture import ID, CaptureStore
from .worker import LIMIT, MODEL, encode, validate, validate_control

REPO = REPOSITORY
ASSETS = REPO / "runtime" / "recorder"
REVISION = "2ff2e7f16f9c621bedce2c154d15fdc171b2ce92"
LABEL = "io.modellab.recorder."
IMAGE = re.compile(r"sha256:[0-9a-f]{64}\Z")
CID = re.compile(r"[0-9a-f]{64}\Z")
ROLES = ("outpost", "ollama", "probe", "recorder", "relay")
OUTPOST = {"health": (), "settings": (), "chat_status": (), "configure": ("tools",),
           "models": (), "test": (), "create": ("use_library",), "read": ("conversation_id",),
           "set_library": ("conversation_id", "use_library"), "send": ("conversation_id", "text"),
           "stop": ("conversation_id",), "import": ("name", "text"), "document": ("document_id",),
           "document_text": ("document_id",)}
WORKER = ["python", "-m", "modellab.recorder.worker"]


@dataclass(frozen=True)
class RuntimeHandle:
    session_id: str
    nonce: str


@dataclass(frozen=True)
class IsolationReport:
    outpost: dict
    ollama: dict
    version: str
    model: str
    digest: str


class RuntimeFailure(RuntimeError):
    def __init__(self, message, code="recorder_runtime", details=None):
        super().__init__(message)
        self.code = code
        self.details = details


def _run(args, *, data=b"", timeout=30, env=None, include_stderr=False, stream=None, checkpoint=None):
    """Bound both pipes, the whole process group and the elapsed time (including build plugins)."""
    with tempfile.TemporaryFile() as input_file:
        input_file.write(data)
        input_file.seek(0)
        proc = subprocess.Popen(args, stdin=input_file, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True, env=env)
        output, errors = bytearray(), bytearray()
        deadline = time.monotonic() + timeout
        try:
            with selectors.DefaultSelector() as poll:
                poll.register(proc.stdout, selectors.EVENT_READ)
                poll.register(proc.stderr, selectors.EVENT_READ)
                while poll.get_map():
                    if checkpoint:
                        checkpoint()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("The local runtime command timed out.")
                    for key, _ in poll.select(min(remaining, 0.25) if checkpoint else remaining):
                        chunk = os.read(key.fd, 65536)
                        if not chunk:
                            poll.unregister(key.fileobj)
                        elif key.fileobj is proc.stdout:
                            if stream:
                                stream(chunk)
                                continue
                            output.extend(chunk)
                            if len(output) > LIMIT + 1:
                                raise RuntimeFailure("The local runtime response exceeded its size limit.")
                        else:
                            errors.extend(chunk)
                            del errors[:-8192]
            proc.wait(timeout=max(0.001, deadline - time.monotonic()))
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
        finally:
            proc.stdout.close()
            proc.stderr.close()
    if proc.returncode:
        try:
            problem = json.loads(output)["error"]
        except (ValueError, KeyError, TypeError):
            problem = None
        if isinstance(problem, dict):
            raise RuntimeFailure(str(problem.get("message", "Outpost control failed.")),
                                 str(problem.get("code", "outpost_control")), problem.get("details"))
        raise RuntimeFailure(problem if isinstance(problem, str) else
                             errors.decode(errors="replace").strip()[-1500:] or "The local runtime command failed.")
    if include_stderr:
        output.extend(errors)
    return output.decode().strip()


def _archive_problem(exc, source, revision):
    """Git's refusal to archive the pinned commit, in plain words where it is a known one."""
    text = str(exc).lower()
    if "not a git repository" in text:
        return ValueError(
            f"The folder {source} is not a Git checkout, and Prepare builds Outpost from the commit the lab "
            f"is pinned to ({revision}). Replace it with a Git clone of Outpost that has that commit and "
            "choose Prepare again. Nothing was built or downloaded.")
    if any(words in text for words in ("not a tree object", "not a valid object name", "unknown revision")):
        return ValueError(
            f"The Outpost checkout at {source} does not have the commit the lab is pinned to ({revision}). "
            "Fetch it into that checkout and choose Prepare again; the lab does not fetch it. "
            "Nothing was built or downloaded.")
    return exc


def _save(path, value, *, stage=None):
    if stage is None:
        fd, temp = tempfile.mkstemp(dir=path.parent)
    else:
        temp = stage
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "w") as file:
            json.dump(value, file, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
        _sync(path.parent)
    finally:
        Path(temp).unlink(missing_ok=True)


def _same_source(kind, expected, observed, desktop):
    if observed == expected:
        return True
    return (kind == "bind" and desktop and sys.platform == "darwin"
            and expected.startswith("/") and observed == "/host_mnt" + expected)


def _sync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read(path, *, limit=LIMIT):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ValueError("Invalid recorder state file.")
        return json.load(source)


def capture_pair_observed(state: Path, captures: Path) -> bool:
    """Read only the small pairing records. Missing or unclear evidence stays uncertain."""
    local_file = state / "capture-owner.json"
    if not os.path.lexists(captures):
        return not os.path.lexists(local_file)
    try:
        if not stat.S_ISDIR(state.lstat().st_mode) or not stat.S_ISDIR(captures.lstat().st_mode):
            return False
        local = _read(local_file, limit=4096)
        marker = _read(captures / ".runtime-owner.json", limit=4096)
        return (isinstance(local, dict) and marker == local
                and local.get("state") == str(state.resolve())
                and local.get("captures") == str(captures.resolve())
                and isinstance(local.get("id"), str) and re.fullmatch(r"[a-f0-9]{32}", local["id"]) is not None)
    except (OSError, ValueError, RecursionError):
        return False


class DockerRuntime:
    def __init__(self, state_dir, *, capture_root=None, model_root=None, outpost_source=None,
                 source_revision=REVISION, outpost_image="modellab-recorder-outpost:2ff2e7f",
                 helper_base="ghcr.io/astral-sh/uv:python3.13-bookworm-slim", ollama_image="ollama/ollama:latest",
                 tools_enabled=False):
        self.state = Path(state_dir)
        self.capture_root = Path(capture_root or self.state.parent / "captures")
        self.model_root = Path(model_root or Path.home() / ".ollama/models")
        self.source = Path(outpost_source or REPO.parent / "outpost")
        if not re.fullmatch(r"[a-f0-9]{40}", source_revision) or type(tools_enabled) is not bool:
            raise ValueError("A pinned Outpost commit and a tools switch are required.")
        self.revision = source_revision
        self.outpost_image = outpost_image
        self.helper_base = helper_base
        self.ollama_image = ollama_image
        self.tools_enabled = tools_enabled

    @contextlib.contextmanager
    def _locked(self):
        self.state.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.state.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("The recorder state directory must be private to its owner.")
        fd = os.open(self.state / "lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def _endpoint(self):
        host = os.environ.get("DOCKER_HOST")
        if host and not host.startswith("unix:///"):
            raise ValueError("The recorder requires a local Unix Docker socket.")
        if not host or os.environ.get("DOCKER_CONTEXT"):
            host = _run(["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"])
        if not host.startswith("unix:///") or any(c in host for c in ("?", "#", "\n", "\x00")):
            raise ValueError("The recorder requires a local Unix Docker socket.")
        path = Path(host[7:]).resolve(strict=True)
        if not stat.S_ISSOCK(path.stat().st_mode):
            raise ValueError("The recorder requires a local Unix Docker socket.")
        return "unix://" + str(path)

    def _docker(self, endpoint, *args, **kw):
        env = os.environ.copy()
        for key in ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH",
                    "BUILDX_BUILDER", "BUILDX_CONFIG", "BUILDKIT_HOST"):
            env.pop(key, None)
        return _run(["docker", "--host", endpoint, *args], env=env, **kw)

    def _inspect(self, endpoint, kind, name, *, optional=False):
        try:
            return json.loads(self._docker(endpoint, kind, "inspect", "--", name))[0]
        except RuntimeFailure as exc:
            missing = ("no such " + kind, "no such object")
            if optional and any(message in str(exc).lower() for message in missing):
                return None
            raise

    def _build(self, endpoint, context, temp, *options):
        config = temp / "anonymous"
        config.mkdir(exist_ok=True)
        (config / "config.json").write_text(json.dumps({
            "auths": {"https://index.docker.io/v1/": {}},
            "cliPluginsExtraDirs": [str(Path.home() / ".docker" / "cli-plugins")],
        }))
        result = temp / ("iid-" + uuid.uuid4().hex)
        self._docker(endpoint, "--config", str(config), "build", "--quiet", "--iidfile", str(result),
                     *options, str(context), timeout=1200)
        image = result.read_text().strip()
        if not IMAGE.fullmatch(image):
            raise RuntimeFailure("Docker did not return an immutable image ID.")
        return image

    def prepare(self, assets=("outpost", "helper")):
        if not assets or not set(assets) <= {"outpost", "helper"}:
            raise ValueError("Choose the Outpost image, the helper image or both.")
        with self._locked(), tempfile.TemporaryDirectory(prefix="modellab-recorder-") as directory:
            if any(os.path.lexists(self.state / name) for name in ("active.json", "model-preparation.json")):
                raise ValueError("Stop the owned recorder before preparing images.")
            temp = Path(directory)
            if "outpost" in assets and not self.source.is_dir():
                raise ValueError(
                    "Prepare needs a copy of Outpost's source code (a Git checkout) at "
                    f"{self.source}, beside the lab's own folder, and found none there. "
                    "Nothing was built or downloaded.")
            endpoint = self._endpoint()
            receipt = self.state / "images.json"
            prepared = _read(receipt) if receipt.exists() else {}
            if prepared.get("endpoint") != endpoint or prepared.get("revision") != self.revision:
                prepared = {"endpoint": endpoint, "revision": self.revision}
            # Checked before Outpost is built, so a missing base costs no build and no download.
            base = self._inspect(endpoint, "image", self.helper_base, optional=True) if "helper" in assets else None
            if "helper" in assets and base is None:
                raise RuntimeFailure(
                    f"Docker does not have the image {self.helper_base}, which the recorder helper is "
                    "built on. Prepare does not download it: to fetch it from its registry, run "
                    f"docker pull {self.helper_base} and choose Prepare again. Nothing was built.",
                    "recorder_helper_base")
            if base is not None and base.get("Architecture"):
                # A base for another processor would make Docker look for the right one,
                # whatever the helper build's --network=none says about its own steps.
                engine = self._docker(endpoint, "version", "--format", "{{.Server.Arch}}").strip()
                if engine and base["Architecture"] != engine:
                    raise RuntimeFailure(
                        f"Docker's copy of {self.helper_base} is built for {base['Architecture']} processors, "
                        f"and this Docker engine runs {engine} images. Prepare does not download another: to "
                        f"fetch one from its registry, run docker pull --platform linux/{engine} "
                        f"{self.helper_base} and choose Prepare again. Nothing was built.",
                        "recorder_helper_base")
            if "outpost" in assets:
                archive = temp / "outpost.tar"
                try:
                    _run(["git", "-C", str(self.source), "archive", "--format=tar",
                          "--output", str(archive), self.revision], timeout=120)
                except RuntimeFailure as exc:
                    raise _archive_problem(exc, self.source, self.revision) from None
                with archive.open("rb") as file:
                    digest = hashlib.file_digest(file, "sha256").hexdigest()
                labels = {"org.opencontainers.image.revision": self.revision,
                          LABEL+"archive-sha256": digest, LABEL+"role": "outpost"}
                candidate = self._inspect(endpoint, "image", self.outpost_image, optional=True)
                if candidate is None or not labels.items() <= (candidate["Config"].get("Labels") or {}).items():
                    if IMAGE.fullmatch(self.outpost_image):
                        raise RuntimeFailure("The configured Outpost image is missing or lacks the expected source provenance.")
                    context = temp / "source"
                    context.mkdir()
                    with tarfile.open(archive) as tar:
                        if tar.pax_headers.get("comment") != self.revision:
                            raise RuntimeFailure("The Outpost archive does not identify the pinned commit.")
                        tar.extractall(context, filter="data")
                    options = [arg for key, val in labels.items() for arg in ("--label", key+"="+val)]
                    image = self._build(endpoint, context, temp, *options)
                    candidate = self._inspect(endpoint, "image", image)
                if not labels.items() <= (candidate["Config"].get("Labels") or {}).items():
                    raise RuntimeFailure("The built Outpost image lacks the expected source provenance.")
                prepared.update(outpost=candidate["Id"], archive_sha256=digest)
            if "helper" in assets:
                context = temp / "helper"
                code = context / "modellab/recorder"
                code.mkdir(parents=True)
                (code.parent / "__init__.py").write_text("")
                for name in ("__init__", "capture", "protocol", "proxy", "relay", "worker"):
                    shutil.copyfile(Path(__file__).with_name(name+".py"), code / (name+".py"))
                shutil.copyfile(ASSETS / "Dockerfile", context/"Dockerfile")
                prepared["helper"] = self._build(
                    endpoint, context, temp, "--network=none", "--build-arg", "BASE="+self.helper_base,
                    "--build-arg", f"RECORDER_UID={os.getuid()}", "--build-arg", f"RECORDER_GID={os.getgid()}",
                    "--label", LABEL+"role=helper", "--label", LABEL+"base="+base["Id"])
                if self._inspect(endpoint, "image", self.helper_base)["Id"] != base["Id"]:
                    raise RuntimeFailure("The helper base image changed during preparation.")
            _save(receipt, prepared)
            return prepared

    def _pair_store(self, *, claim=True):
        """Serialise claims by different state directories on the capture directory itself."""
        fd = os.open(self.capture_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            marker = self.capture_root / ".runtime-owner.json"
            identity = self.state / "capture-owner.json"
            owner = _read(marker) if os.path.lexists(marker) else None
            local = _read(identity) if os.path.lexists(identity) else None
            state_path = str(self.state.resolve())
            capture_path = str(self.capture_root.resolve())
            if local is not None and (
                not isinstance(local, dict) or local.get("state") != state_path
                or local.get("captures") != capture_path or not isinstance(local.get("id"), str)
                or not re.fullmatch(r"[a-f0-9]{32}", local["id"])
            ):
                raise ValueError("This runtime state is paired with a different capture store.")
            if owner is not None:
                if local is None or owner != local:
                    raise ValueError("The capture store is paired with another runtime state.")
                return local["id"]
            if not claim:
                return None
            entries = os.listdir(fd)
            if local is None:
                if entries:
                    raise ValueError("The existing capture store is unpaired. Choose an empty store for a new runtime.")
                local = {"id": uuid.uuid4().hex, "state": state_path, "captures": capture_path}
                _save(identity, local)
            stage = self.capture_root / (".runtime-owner-" + local["id"] + ".pending")
            if entries:
                if entries != [stage.name]:
                    raise ValueError("The existing capture store is unpaired. Choose an empty store for a new runtime.")
                # Only this runtime's interrupted first claim can have written
                # this private staging name. A crash may leave a partial JSON prefix.
                stage_fd = os.open(stage, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(stage_fd, "rb") as pending:
                    info = os.fstat(pending.fileno())
                    expected = json.dumps(local, allow_nan=False).encode()
                    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid()
                            or info.st_mode & 0o077 or not expected.startswith(pending.read(len(expected) + 1))):
                        raise ValueError("The pending capture store pairing cannot be verified.")
                stage.unlink()
            _save(marker, local, stage=stage)
            return local["id"]
        finally:
            os.close(fd)

    def _read_journal(self):
        try:
            j = _read(self.state / "active.json")
        except FileNotFoundError:
            raise ValueError("There is no owned active recorder.") from None
        if (not ID.fullmatch(j["session_id"]) or not re.fullmatch("[a-f0-9]{32}", j["nonce"])
                or not isinstance(j["ids"], dict) or not j["ids"].keys() <= set(ROLES)
                or any(not CID.fullmatch(i) for i in j["ids"].values())):
            raise ValueError("Invalid recorder ownership record.")
        if str(self.capture_root.resolve()) != j.get("capture_root"):
            raise ValueError("Select the original capture store before managing this recorder.")
        pairing = self._pair_store(claim=False) if self.capture_root.exists() else None
        if "store_pairing" in j and (pairing is None or j["store_pairing"] != pairing):
            raise ValueError("The runtime journal does not match the capture store pairing.")
        if self._endpoint() != j["endpoint"]:
            raise ValueError("Select the original local Docker engine to manage this recorder.")
        return j

    def _journal_for(self, handle):
        if (type(handle) is not RuntimeHandle or type(handle.session_id) is not str or type(handle.nonce) is not str
                or not ID.fullmatch(handle.session_id) or not re.fullmatch(r"[a-f0-9]{32}", handle.nonce)):
            raise ValueError("A matching active recorder handle is required.")
        j = self._read_journal()
        if handle.session_id != j["session_id"] or handle.nonce != j["nonce"]:
            raise ValueError("The handle does not own the active recorder.")
        return j

    def _write(self, j):
        _save(self.state/"active.json", j)

    def _name(self, j, role):
        return "modellab-rec-" + j["nonce"] + "-" + role

    def _labels(self, j, role):
        workspace = hashlib.sha256(os.fsencode(self.state.resolve())).hexdigest()
        return {LABEL+"workspace": workspace, LABEL+"session": j["session_id"], LABEL+"owner": j["nonce"], LABEL+"component": role}

    def _owned(self, j, role, *, optional=False):
        kind = "volume" if role == "exchange" else "container"
        name = self._name(j, role)
        item = self._inspect(j["endpoint"], kind, name, optional=optional)
        if item is None and role in j["ids"]:
            item = self._inspect(j["endpoint"], kind, j["ids"][role], optional=optional)
        if item is None:
            return None
        labels = (item["Labels"] if kind == "volume" else item["Config"]["Labels"]) or {}
        valid = self._labels(j, role).items() <= labels.items()
        if kind == "volume":
            valid = valid and (item["Name"] == name and item["Driver"] == "local" and not item["Options"]
                               and j.get("volume_created", item["CreatedAt"]) == item["CreatedAt"])
        else:
            valid = valid and (item["Name"] == "/"+name and CID.fullmatch(item["Id"])
                               and j["ids"].get(role, item["Id"]) == item["Id"])
        if not valid:
            raise ValueError("Recorder ownership mismatch for " + role + ".")
        return item

    def _settle_session(self, j, *, verified_legacy_worker=False):
        if not self.capture_root.exists():
            return
        store = CaptureStore(self.capture_root)
        try:
            record = store.get(j["session_id"])
        except FileNotFoundError:
            return  # Startup can fail before creating a capture.
        if (not record["active_turn_id"]
                and not any(e["state"] == "recording" for e in record["exchanges"])
                and not any(t["state"] == "recording" for t in record["turns"])):
            return
        proof = record["metadata"].get("runtime_owner_digest")
        if proof != hashlib.sha256(j["nonce"].encode()).hexdigest() and not (proof is None and verified_legacy_worker):
            raise ValueError("Cannot verify the owner of this unfinished or legacy capture. Its evidence was preserved.")
        store.recover(j["session_id"])

    def _cleanup(self, j):
        # Inspect ALL names first. A mismatch anywhere refuses destructive work.
        roles = ("relay", "recorder", "probe", "outpost", "ollama")
        items = {role: self._owned(j, role, optional=True) for role in roles}
        volume = self._owned(j, "exchange", optional=True)
        legacy = "store_pairing" not in j
        if legacy:
            # Older manifests have no writer digest. Keep the verified container
            # present until scoped recovery is durable, including across a crash.
            worker = items["recorder"]
            if worker:
                capture_path = str(self.capture_root.resolve() / j["session_id"])
                if not any(m["Type"] == "bind" and m["Destination"] == "/captures/" + j["session_id"]
                           and m["RW"] and _same_source("bind", capture_path, m["Source"],
                                                        j.get("docker_os") == "Docker Desktop")
                           for m in worker["Mounts"]):
                    raise ValueError("The legacy recorder does not own the journalled evidence mount.")
                if worker["State"]["Running"]:
                    self._docker(j["endpoint"], "container", "stop", "--time", "5", worker["Id"])
                if self._owned(j, "recorder")["State"]["Running"]:
                    raise ValueError("The legacy recorder is still writing.")
            self._settle_session(j, verified_legacy_worker=worker is not None)
        for role in roles:
            if items[role]:
                self._docker(j["endpoint"], "container", "rm", "--force", items[role]["Id"])
        if volume:
            self._owned(j, "exchange")
            self._docker(j["endpoint"], "volume", "rm", self._name(j, "exchange"))
        if not legacy:
            self._settle_session(j)
        (self.state/"active.json").unlink()
        _sync(self.state)

    def recover(self):
        from .model_assets import recover
        with self._locked():
            recover(self)
            if (self.state/"active.json").exists():
                self._cleanup(self._read_journal())
            elif self.capture_root.exists():
                self._pair_store(claim=False)  # Validate the binding without changing evidence.

    def stop(self, handle):
        with self._locked():
            self._cleanup(self._journal_for(handle))

    def _create(self, j, role, image, network, options, command=()):
        name = self._name(j, role)
        labels = [arg for k, v in self._labels(j, role).items() for arg in ("--label", k+"="+v)]
        with tempfile.TemporaryDirectory(prefix="modellab-local-docker-") as empty_config:
            cid = self._docker(j["endpoint"], "--config", empty_config, "container", "create",
                               "--name", name, "--pull=never", "--network", network, "--read-only",
                               "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=512",
                               "--no-healthcheck", *labels, "-e", "RECORDER_MODEL="+j["model"],
                               "-e", "RECORDER_SESSION="+j["session_id"], *options, image, *command)
        if not CID.fullmatch(cid):
            raise RuntimeFailure("Docker returned an invalid container ID.")
        j["ids"][role] = cid
        self._write(j)
        self._owned(j, role)
        return cid

    def _start_container(self, j, role):
        self._docker(j["endpoint"], "container", "start", j["ids"][role])

    def _exec(self, j, role, args, payload=None, timeout=40):
        owned = self._owned(j, role)
        if not owned["State"]["Running"]:
            raise RuntimeFailure("The owned " + role + " container has stopped.")
        return json.loads(self._docker(j["endpoint"], "exec", "-i", owned["Id"], *args,
                                       data=encode(payload) if payload is not None else b"", timeout=timeout))

    def _outpost(self, j, op, p):
        return self._exec(j, "outpost", ["node", "--input-type=module", "-e", (ASSETS/"outpost-control.mjs").read_text()],
                          {"operation": op, "payload": p}, timeout=130 if op == "test" else 40)

    def _control(self, j, op, p):
        return self._exec(j, "recorder", [*WORKER, "control"], {"operation": op, "payload": p})

    def control(self, handle, operation, payload):
        validate_control(operation, payload)
        with self._locked():
            return self._control(self._journal_for(handle), operation, payload)

    def outpost(self, handle, operation, payload):
        validate(operation, payload, OUTPOST, ("document_id",) if operation == "create" else ())
        for flag in ("use_library", "tools"):
            if flag in payload and type(payload[flag]) is not bool:
                raise ValueError("A boolean switch is required.")
        if operation == "import" and (not isinstance(payload["name"], str) or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._ -]{0,160}\.(txt|md|markdown)", payload["name"], re.I)
                or len(payload["text"].encode("utf-16-le")) > 2 * 1024 * 1024):
            raise ValueError("Supply a bounded local text document and its basename.")
        if operation == "send" and len(payload["text"].encode("utf-16-le")) > 32000:
            raise ValueError("The question exceeds Outpost's limit.")
        with self._locked():
            j = self._journal_for(handle)
            if operation == "configure" and payload["tools"] != j["tools_enabled"]:
                raise ValueError("Start a new session to change its recorded tools setting.")
            if operation in ("configure", "models", "test", "import", "send"):
                active = self._control(j, "status", {})["active_turn_id"]
                if operation == "send" and not active:
                    raise ValueError("Arm a capture turn before sending.")
                if operation != "send" and active:
                    raise ValueError("Finish the active turn before changing or testing the setup.")
            return self._outpost(j, operation, payload)

    def _layout(self, j, role):
        uid, gid = os.getuid(), os.getgid()
        common_tmp = "rw,nosuid,nodev,noexec,mode=1777,size=128m"
        tmpfs = {"/tmp": common_tmp}
        mounts, env = [], {}
        if role == "outpost":
            for dest in ("/data", "/storage/internal", "/kiwix"):
                tmpfs[dest] = "rw,nosuid,nodev,noexec,mode=0700,uid=1000,gid=1000,size=512m"
            env = {"OUTPOST_HOST":"127.0.0.1", "OUTPOST_PORT":"8080", "OUTPOST_HTTPS_PORT":"0",
                   "OUTPOST_PUBLISHED_ADDRESS":"127.0.0.1"}
        elif role == "ollama":
            env = {"OLLAMA_HOST":"127.0.0.1:11434", "OLLAMA_MODELS":"/models",
                   "HOME":"/tmp", "OLLAMA_NO_CLOUD":"1"}
            tmpfs["/root/.ollama"] = "rw,nosuid,nodev,noexec,mode=0700,size=16m"
            mounts.append(("bind", str(self.model_root.resolve(strict=True)), "/models", True))
        elif role in ("recorder", "relay"):
            mounts.append(("volume", self._name(j, "exchange"), "/exchange", role == "relay"))
            if role == "recorder":
                tmpfs["/run/recorder"] = f"rw,nosuid,nodev,noexec,mode=0700,uid={uid},gid={gid},size=1m"
                dest = "/captures/"+j["session_id"]
                mounts.append(("bind", str(self.capture_root.resolve(strict=True)/j["session_id"]), dest, False))
        return env, tmpfs, mounts

    def _launch(self, j, role):
        env, tmpfs, mounts = self._layout(j, role)
        network = "none"
        command, options = [], []
        if role == "ollama":
            options.extend(["--entrypoint", "/bin/ollama"])
            command = ["serve"]
        elif role in ("recorder", "probe", "relay"):
            base = "outpost" if role == "relay" else "ollama"
            network = "container:"+j["ids"][base]
            command = {"recorder":["serve"], "relay":["relay"], "probe":["probe", "model"]}[role]
        for k, v in env.items():
            options.extend(["-e", k+"="+v])
        for dest, settings in tmpfs.items():
            options.extend(["--tmpfs", dest+":"+settings])
        for kind, source, dest, readonly in mounts:
            options.extend(["--mount", f"type={kind},src={source},dst={dest}" + (",readonly" if readonly else "")])
        image = j["images"].get(role, j["images"]["helper"])
        # An image's VOLUME instruction can create an unlisted anonymous mount.
        declared = (self._inspect(j["endpoint"], "image", image)["Config"].get("Volumes") or {}).keys()
        if not declared <= (tmpfs.keys() | {dest for _, _, dest, _ in mounts}):
            raise ValueError("An image requests an unexpected volume.")
        self._create(j, role, image, network, options, command)
        self._verify_layout(j, role, running=False)
        if role == "probe":
            return json.loads(self._docker(j["endpoint"], "container", "start", "--attach", j["ids"][role], timeout=40))
        self._start_container(j, role)

    def _verify_layout(self, j, role, *, running=True):
        item = self._owned(j, role)
        host = item["HostConfig"]
        network = {"probe":"ollama", "relay":"outpost", "recorder":"ollama"}.get(role)
        expected_net = "container:"+j["ids"][network] if network else "none"
        if (item["Image"] != j["images"].get(role, j["images"]["helper"])
                or (running and not item["State"]["Running"])
                or host["NetworkMode"] != expected_net or host["Privileged"] or host["PidMode"]
                or host["IpcMode"] in ("host",) or host["UTSMode"] == "host" or host.get("UsernsMode") == "host"
                or host.get("PortBindings") or host.get("PublishAllPorts") or host.get("ExtraHosts")
                or host.get("Devices") or host.get("DeviceRequests") or host.get("CapAdd")
                or host.get("Binds") or host.get("VolumesFrom") or host.get("Links")
                or not host["ReadonlyRootfs"] or set(host["CapDrop"]) != {"ALL"}
                or not any(v.split(":")[0] == "no-new-privileges" for v in host["SecurityOpt"])):
            raise ValueError("Docker did not enforce the requested " + role + " isolation.")
        _, tmpfs, mounts = self._layout(j, role)
        if host.get("Tmpfs", {}) != tmpfs:
            raise ValueError("Unexpected temporary filesystem on " + role + ".")
        provided = host.get("Mounts") or []
        if len(provided) != len(mounts):
            raise ValueError("Unexpected number of mounts on " + role + ".")
        desktop = j.get("docker_os") == "Docker Desktop"
        for m in provided:
            if not any(kind == m["Type"] and dest == m["Target"] and ro == m.get("ReadOnly", False)
                       and _same_source(kind, source, m["Source"], desktop) for kind, source, dest, ro in mounts):
                raise ValueError("Unexpected mount on " + role + ".")
        for m in item["Mounts"]:
            if m["Type"] == "tmpfs" and m["Destination"] in tmpfs:
                continue
            matched = any(kind == m["Type"] and dest == m["Destination"] and ro != m["RW"]
                          and _same_source(kind, source, m.get("Name") if kind == "volume" else m["Source"], desktop)
                          for kind, source, dest, ro in mounts)
            if not matched:
                raise ValueError("Docker added an unexpected mount on " + role + ".")
        networks = item["NetworkSettings"]["Networks"] or {}
        if network is None and set(networks) != {"none"} or network is not None and networks:
            raise ValueError("Unexpected Docker network attachment on " + role + ".")

    def _check(self, j):
        for role in ("outpost", "ollama", "relay", "recorder"):
            self._verify_layout(j, role)
        self._owned(j, "exchange")
        for role in ("relay", "recorder"):
            self._exec(j, role, [*WORKER, "probe", "topology"])
        if not self._outpost(j, "boundary", {})["private_paths_absent"]:
            raise RuntimeFailure("The Outpost anchor can see private worker sockets.")
        outpost = self._exec(j, "relay", [*WORKER, "probe", "outpost"])
        ollama = self._exec(j, "recorder", [*WORKER, "probe", "ollama"])
        native = self._exec(j, "relay", [*WORKER, "probe", "relay"])
        if native["model"] != j["model"] or native["digest"] != j["model_digest"]:
            raise RuntimeFailure("The installed Ollama model identity changed.")
        return IsolationReport(outpost, ollama, native["version"], native["model"], native["digest"])

    def check(self, handle):
        with self._locked():
            j = self._journal_for(handle)
            if self._control(j, "status", {})["active_turn_id"]:
                raise ValueError("Finish the active turn before checking the setup.")
            return self._check(j)

    def start(self, session_id, model, capture_dir, model_root):
        if (not isinstance(session_id, str) or not ID.fullmatch(session_id) or not isinstance(model, str)
                or not MODEL.fullmatch(model) or "//" in model or ".." in model or model.endswith(":cloud")):
            raise ValueError("A valid session ID and exact installed local model tag are required.")
        with self._locked():
            if any(os.path.lexists(self.state / name) for name in ("active.json", "model-preparation.json")):
                raise ValueError("An owned runtime is already present. Stop or recover it first.")
            captures = self.capture_root.resolve()
            models = self.model_root.resolve(strict=True)
            if (Path(capture_dir).resolve() != captures or Path(model_root).resolve(strict=True) != models
                    or any(c in str(captures)+str(models) for c in (",", "\n", '"'))
                    or models == Path("/") or not (models/"blobs").is_dir()
                    or not any((models/d).is_dir() for d in ("manifests", "manifests-v2"))):
                raise ValueError("Use the configured capture and local Ollama model directories.")
            store = CaptureStore(captures)
            self._pair_store(claim=False)
            if os.path.lexists(captures/session_id):
                raise FileExistsError("The capture session already exists.")
            receipt = _read(self.state/"images.json")
            endpoint = self._endpoint()
            if receipt.get("endpoint") != endpoint or receipt.get("revision") != self.revision:
                raise ValueError("Prepare the images for this source and local Docker engine.")
            images = {}
            for role in ("outpost", "helper"):
                reference = receipt.get(role)
                if not isinstance(reference, str) or not IMAGE.fullmatch(reference):
                    raise RuntimeFailure("Prepare the " + role + " image before starting.")
                image = self._inspect(endpoint, "image", reference)
                labels = image["Config"].get("Labels") or {}
                if (image["Id"] != reference or labels.get(LABEL+"role") != role or role == "outpost" and
                      (labels.get("org.opencontainers.image.revision") != self.revision
                       or labels.get(LABEL+"archive-sha256") != receipt["archive_sha256"])):
                    raise ValueError("The prepared image's identity does not match its receipt.")
                images[role] = reference
            from .model_assets import offline_image
            ollama = offline_image(self, model, endpoint)
            found = self._inspect(endpoint, "image", ollama, optional=True)
            if found is None:
                raise RuntimeFailure(
                    f"Docker does not have the Ollama image Start runs ({ollama}). Start never downloads it. "
                    "Choose the download button under Get a local model (Download Qwen3 0.6B and Ollama, "
                    "Check or restore Qwen3 and Ollama, or Retry model download), which fetches Ollama's "
                    "official image, then Start again. Nothing was started.",
                    "recorder_ollama_image")
            images["ollama"] = found["Id"]
            if not IMAGE.fullmatch(images["ollama"]):
                raise ValueError("Expected a local Ollama image ID.")
            handle = RuntimeHandle(session_id, uuid.uuid4().hex)
            j = {**asdict(handle), "endpoint":endpoint, "model":model, "images":images, "ids":{},
                 "tools_enabled": self.tools_enabled, "capture_root": str(captures),
                 "docker_os": self._docker(endpoint, "info", "--format", "{{.OperatingSystem}}")}
            j["store_pairing"] = self._pair_store()
            self._write(j)  # durable intention before the first Docker allocation
            try:
                self._launch(j, "ollama")
                # Short-lived local tag reader, with no data mounts. Remove it before
                # creating a capture or starting Outpost, the recorder and its relay.
                tag = self._launch(j, "probe")
                if not isinstance(tag, dict) or tag.get("model") != model:
                    raise RuntimeFailure(tag.get("error", "The selected local model is unavailable.")
                                         if isinstance(tag, dict) else "The selected local model is unavailable.")
                j["model_digest"] = tag["digest"]
                probe = self._owned(j, "probe")
                self._docker(endpoint, "container", "rm", probe["Id"])
                j["ids"].pop("probe")
                self._write(j)
                self._launch(j, "outpost")
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline:
                    if not self._owned(j, "outpost")["State"]["Running"]:
                        logs = self._docker(endpoint, "logs", "--tail", "20", j["ids"]["outpost"], include_stderr=True)
                        raise RuntimeFailure("The isolated Outpost server stopped at startup. " + logs[-1200:])
                    try:
                        if self._outpost(j, "health", {}).get("status") == "ok":
                            break
                    except RuntimeFailure:
                        pass
                    time.sleep(0.25)
                else:
                    raise RuntimeFailure("The isolated Outpost server did not become ready.")
                settings = self._outpost(j, "configure", {"tools": self.tools_enabled})["settings"]
                expected = {"answers.endpoint":f"http://127.0.0.1:11435/capture/{session_id}/v1",
                            "answers.enabled":True, "answers.model":model, "tools.enabled":self.tools_enabled,
                            "search.semantic.enabled":False, "ocr.auto":False}
                if not expected.items() <= {k:v for k,v in settings.items() if k in expected}.items():
                    raise RuntimeFailure("Outpost did not apply the requested isolated settings.")
                store.create(session_id, {"runtime_owner_digest":hashlib.sha256(handle.nonce.encode()).hexdigest(),
                                          "model":model, "source_revision":self.revision, "images":images,
                                          "model_digest":tag["digest"], "model_bytes":tag["size"],
                                          "ollama_version":tag["version"], "settings":expected})
                volume = self._name(j, "exchange")
                labels = [arg for k,v in self._labels(j,"exchange").items() for arg in ("--label", k+"="+v)]
                self._docker(endpoint, "volume", "create", "--driver", "local", *labels, volume)
                j["volume_created"] = self._owned(j, "exchange")["CreatedAt"]
                self._write(j)
                self._launch(j, "recorder")
                self._launch(j, "relay")
                self._check(j)
                models_reply = self._outpost(j, "models", {})
                if not models_reply.get("ollama") or not any(row.get("id") == model for row in models_reply.get("models", [])):
                    raise RuntimeFailure("Outpost could not discover the selected local Ollama model.")
                test = self._outpost(j, "test", {})
                if test.get("ok") is not True:
                    raise RuntimeFailure("Outpost's setup generation failed: " + str(test.get("message") or "no reply"))
                return handle
            except BaseException:
                self._cleanup(j)
                raise
