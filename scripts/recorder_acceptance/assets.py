"""Build the acceptance-only overlay entirely from an installed helper's filesystem."""
import base64
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import stat
import tempfile
import uuid
import re
import zipfile
from pathlib import Path

from modellab.recorder.runtime import CID, IMAGE, LABEL, REPO, DockerRuntime, _save
from .parity import need

OWNER = "io.modellab.acceptance"
OUTPOST = "sha256:dde89a8ebb5b1fa5cc0cb02ba979c9b05c6e7b167fa68783e94b06d6f6a1dbfe"


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def inventory(rt, endpoint):
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(rt.source), *args], timeout=30)
    def patch(*args):
        with tempfile.TemporaryFile() as out:
            subprocess.run(["git", "--no-optional-locks", "-C", str(rt.source), "diff", "--binary", *args],
                           stdout=out, check=True, timeout=30)
            out.seek(0)
            return hashlib.file_digest(out, "sha256").hexdigest()
    def listing(*args):
        return sorted(rt._docker(endpoint, *args).splitlines())
    return {"sibling_head":git("rev-parse", "HEAD").decode().strip(),
            "sibling_status":git("status", "--porcelain=v1").decode(),
            "working_patch_sha256":patch(), "staged_patch_sha256":patch("--cached"),
            "containers":listing("container", "ls", "-a", "--no-trunc", "--format", "{{.ID}} {{.State}}"),
            "volume_names":listing("volume", "ls", "-q"), "images":listing("image", "ls", "--no-trunc",
                "--format", "{{.Repository}}:{{.Tag}} {{.ID}}")}


def instrument(code):
    hooks = {
        "relay.py":[("with socket.socket(socket.AF_UNIX) as upstream:",
                     "with socket.socket(socket.AF_UNIX) as upstream, relay_face(self.request, upstream) as face:"),
                    ("_bridge(self.request, upstream)", "_bridge(face, upstream)")],
        "proxy.py":[("with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as upstream:",
                     "with backend_face(socket.socket(socket.AF_INET, socket.SOCK_STREAM), "
                     "self.request.getpeername(), self.exchange.id, self.conn) as upstream:")],
    }
    for name, replacements in hooks.items():
        path = code / name
        text = path.read_text()
        for original, replacement in replacements:
            need(text.count(original) == 1, "The observer anchor changed in " + name)
            text = text.replace(original, replacement)
        symbol = "relay_face" if name == "relay.py" else "backend_face"
        path.write_text(text + "\nfrom .observer import " + symbol + "\n")


def remove_overlay(rt, endpoint, image, nonce):
    item = rt._inspect(endpoint, "image", image, optional=True)
    if item:
        need(IMAGE.fullmatch(image) and item["Id"] == image
             and item["Config"]["Labels"].get(OWNER) == nonce and not item.get("RepoTags"),
             "Cannot verify exclusive ownership of the untagged observation image.")
        rt._docker(endpoint, "image", "rm", "--no-prune", image)


@contextlib.contextmanager
def overlay(rt, endpoint, base, evidence):
    need(IMAGE.fullmatch(base["Id"]) and base["Config"]["Labels"].get(LABEL+"role") == "helper"
         and not base["Config"].get("Volumes") and base["Os"] == "linux"
         and base["Config"]["User"] == f"{os.getuid()}:{os.getgid()}"
         and base["Config"]["Entrypoint"] == ["python", "-m", "modellab.recorder.worker"],
         "Supply an installed recorder helper built for this account.")
    nonce = uuid.uuid4().hex
    name = "modellab-accept-" + nonce
    image = None

    def remove_preparation_container():
        item = rt._inspect(endpoint, "container", name, optional=True)
        if item:
            need(item["Config"]["Labels"].get(OWNER) == nonce and item["Image"] == base["Id"]
                 and item["State"]["Status"] == "created", "Unverified helper preparation container.")
            rt._docker(endpoint, "container", "rm", item["Id"])

    with tempfile.TemporaryDirectory(prefix="recorder-observe-") as temp:
        code = Path(temp) / "code"
        code.mkdir()
        for module in ("__init__", "capture", "protocol", "proxy", "relay", "worker"):
            shutil.copyfile(REPO / "server/modellab/recorder" / (module + ".py"), code / (module + ".py"))
        shutil.copyfile(Path(__file__).with_name("observer.py"), code / "observer.py")
        instrument(code)
        try:
            cid = rt._docker(endpoint, "container", "create", "--network=none", "--pull=never", "--name", name,
                             "--label", OWNER+"="+nonce, base["Id"])
            need(CID.fullmatch(cid), "Missing preparation container ID.")
            rt._docker(endpoint, "container", "cp", str(code)+"/.", cid+":/opt/worker/modellab/recorder/")
            image = rt._docker(endpoint, "container", "commit", "--change", "LABEL "+OWNER+"="+nonce, cid)
            built = rt._inspect(endpoint, "image", image)
            need(IMAGE.fullmatch(image) and built["RootFS"]["Layers"][:-1] == base["RootFS"]["Layers"]
                 and built["Config"]["Labels"][OWNER] == nonce, "Unverified observation overlay.")
            save(evidence / "helper.json", {"base":base["Id"], "image":image, "source_hashes":{
                p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code.iterdir())}})
            remove_preparation_container()
            yield image
        finally:
            try:
                remove_preparation_container()
            finally:
                if image:
                    remove_overlay(rt, endpoint, image, nonce)
                else:
                    # The commit may have succeeded even if its CLI receipt was lost.
                    for item in rt._docker(endpoint, "image", "ls", "--no-trunc", "--quiet",
                                           "--filter", "label="+OWNER+"="+nonce).splitlines():
                        remove_overlay(rt, endpoint, item, nonce)


class AcceptanceRuntime(DockerRuntime):
    def __init__(self, evidence, options):
        data = evidence / "lab"
        super().__init__(data / "recorder", capture_root=data / "captures", model_root=options["models"],
                         ollama_image=options["ollama"], outpost_image=OUTPOST)
        self.evidence = evidence

    def _cleanup(self, journal):
        sid = journal["session_id"]
        observations = self.evidence / sid
        failures = []
        try:
            observations.mkdir(exist_ok=True)
            for role in ("recorder", "relay"):
                dest = observations / role
                if dest.exists():
                    continue
                try:
                    item = self._owned(journal, role, optional=True)
                    if item and item["State"]["Running"]:
                        self._snapshot(journal, role, dest)
                except Exception as error:
                    failures.append(f"{role}: {error}")
                    try:
                        save(observations / (role + "-error.json"), {"error":str(error)})
                    except Exception as diagnostic:
                        failures.append(f"{role} diagnostic: {diagnostic}")
        except Exception as error:
            failures.append(str(error))
        finally:
            # Observation storage can fail independently of the ownership journal.
            try:
                super()._cleanup(journal)
            except Exception as error:
                if failures:
                    raise RuntimeError(f"Runtime cleanup failed: {error}. Observation errors: {' / '.join(failures)}") from error
                raise
        if failures:
            raise RuntimeError("Failed to preserve independent observations: " + " / ".join(failures))

    def _snapshot(self, journal, role, dest):
        command = ["python", "-m", "modellab.recorder.observer"]
        receipt = self._exec(journal, role, [*command, "snapshot"])
        total = receipt["bytes"]
        need(type(total) is int and 0 < total <= 50 * 1024 * 1024, "Invalid observation export size.")
        archive_path = dest.with_suffix(".zip")
        with archive_path.open("wb") as output:
            while output.tell() < total:
                remaining = total - output.tell()
                data = base64.b64decode(self._exec(journal, role, [*command, "block", str(output.tell())]), validate=True)
                need(len(data) == min(remaining, 512 * 1024), "Incomplete observation block.")
                output.write(data)
        with archive_path.open("rb") as file:
            need(hashlib.file_digest(file, "sha256").hexdigest() == receipt["sha256"], "Observation export differs.")
        save(dest.with_suffix(".receipt.json"), receipt)
        with zipfile.ZipFile(archive_path) as bundle:
            entries = bundle.infolist()
            need(len(entries) <= 1024 and len({i.filename for i in entries}) == len(entries) and
                 all(re.fullmatch(r"[a-f0-9]{32}\.(?:json|tmp|request|response)", i.filename)
                     and i.compress_type == zipfile.ZIP_STORED and i.file_size <= 4 * 1024 * 1024 for i in entries)
                 and sum(i.file_size for i in entries) <= 49 * 1024 * 1024, "Invalid observation archive.")
            dest.mkdir()
            for item in entries:
                with bundle.open(item) as source, (dest / item.filename).open("xb") as target:
                    shutil.copyfileobj(source, target, length=65536)
        need(receipt["settled"], "Some observed socket messages had not settled.")

    def prepare_private(self, helper):
        values = self.prepare(("outpost",))
        values["helper"] = helper
        _save(self.state / "images.json", values)
        return values


def installed_manifest(root, tag):
    """Validate only the selected tag's local manifest and its referenced content."""
    from modellab.recorder.worker import MODEL
    need(MODEL.fullmatch(tag) and ".." not in tag and "//" not in tag, "Invalid installed model tag.")
    name, version = tag.rsplit(":", 1)
    parts = name.split("/")
    if len(parts) == 1:
        parts.insert(0, "library")
    if "." not in parts[0] and parts[0] != "localhost":
        parts.insert(0, "registry.ollama.ai")
    # Use the same descriptor-safe filesystem primitives as the host, while
    # independently resolving this selected tag and checking its actual bytes.
    from modellab.recorder.model_assets import LEGACY_ANCHOR_DIGEST, TAG, TAG_DIR, _directory, _file
    host, *repository = parts
    native_host = "ollama.com" if host in ("registry.ollama.ai", "registry.ollama.com") else host
    layouts = [("manifests-v2", native_host, *repository), ("manifests", *parts)]
    for directory in layouts:
        try:
            with _directory(root, directory) as folder:
                info = os.stat(version, dir_fd=folder, follow_symlinks=False)
                if directory[0] == "manifests-v2" and stat.S_ISLNK(info.st_mode):
                    target = os.readlink(version, dir_fd=folder)
                    leaf = target.rsplit("/",1)[-1]
                    need(re.fullmatch(r"sha256-[a-f0-9]{64}", leaf)
                         and target == "../" * len(directory) + "blobs/" + leaf,
                         "Unexpected native model manifest link.")
                    try:
                        with _directory(root, ("blobs",)) as blobs, _file(blobs, leaf) as source:
                            raw = source.read(1024 * 1024 + 1)
                    except OSError as error:
                        raise ValueError("Missing or unsafe canonical native manifest blob.") from error
                    need(hashlib.sha256(raw).hexdigest() == leaf[7:], "Native manifest blob digest differs.")
                else:
                    with _file(folder, version) as source:
                        raw = source.read(1024 * 1024 + 1)
        except FileNotFoundError:
            continue
        break
    else:
        raise ValueError("Missing selected local model manifest.")
    need(len(raw) <= 1024 * 1024, "Oversized local model manifest.")
    digest = hashlib.sha256(raw).hexdigest()
    if directory == TAG_DIR and version == TAG and digest == LEGACY_ANCHOR_DIGEST:
        raise ValueError("The Qwen3 downgrade anchor is present but its native tag is missing.")
    value = json.loads(raw)
    layers = value.get("layers", [])
    need(value.get("schemaVersion") == 2 and 0 < len(layers) <= 1024 and
         any(layer.get("mediaType") == "application/vnd.ollama.image.model" for layer in layers),
         "The selected manifest does not identify local model weights.")
    checked = {}
    with _directory(root, ("blobs",)) as blobs:
        for layer in [value["config"], *layers]:
            ident, size = layer["digest"], layer["size"]
            need(IMAGE.fullmatch(ident) and type(size) is int and size >= 0, "Invalid local layer identity.")
            try:
                with _file(blobs, ident.replace(":", "-")) as src:
                    need(os.fstat(src.fileno()).st_size == size, "Missing local model layer or size mismatch.")
                    if ident not in checked:
                        need("sha256:"+hashlib.file_digest(src, "sha256").hexdigest() == ident, "Local layer digest differs.")
                        checked[ident] = size
            except OSError as error:
                raise ValueError("Missing or unsafe local model layer.") from error
    return {"manifest":"/".join([*directory[1:], version]), "layout":directory[0],
            "digest":digest, "layers":checked}
