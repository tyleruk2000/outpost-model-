"""Export ready datasets to a fresh folder or to a zipped HTTP response."""

import errno
import json
import os
import tempfile
import uuid
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from modellab.datasets import builds
from modellab.datasets.export import write_export
from modellab.datasets.export_read import MARKER_BYTES
from modellab.datasets.sources import max_dataset_bytes
from modellab.datasets.store import DatasetInfo, dataset_dir
from modellab.downloads import service as downloads
from modellab.downloads.safefs import Folder
from modellab.errors import LabError

router = APIRouter()


class ExportRequest(BaseModel):
    """An absolute, new folder, or a zip when the folder is omitted."""

    model_config = ConfigDict(extra="forbid")
    folder: str | None = Field(default=None, min_length=1, max_length=4096)
    confirm_private: StrictBool = False


def _destination_problem():
    return LabError("export_folder", "The export folder or one of its parent folders cannot be used.",
                    "Choose a new folder inside an existing, writable folder without links.", 409)


def _check_binding(parent, leaf, stage):
    found = parent.lstat(leaf)
    if found is None or not os.path.samestat(found, stage.stat()):
        raise _destination_problem()


def _room(folder, needed, reserve):
    if folder.free_bytes() < needed + reserve:
        raise LabError("disk_low", "The export would leave too little free disk space.",
                       f"Free space for the export and the lab's reserve of {reserve:,} bytes.", 507)


def _same_parent(parent):
    with Folder.anchored(parent.path) as current:
        if not os.path.samestat(parent.stat(), current.stat()):
            raise _destination_problem()


def _publish(source, parent, name, reserve, check_dataset):
    # Usually the private temporary directory already lives on the requested
    # filesystem. Publish from it directly without staging in a public parent.
    with Folder.at(source.parent) as private, private.folder(source.name) as payload:
        _same_parent(parent)
        check_dataset()
        try:
            private.rename_exclusive(source.name, parent, name)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
        else:
            try:
                _check_binding(parent, name, payload)
                _same_parent(parent)
            except (OSError, LabError) as error:
                raise LabError("export_folder", "The destination moved during publication.",
                               f"Inspect the export in the folder last named {parent.path / name} before retrying.", 409) from error
            return None

    files = [p for p in sorted(source.rglob("*")) if p.is_file()]
    _room(parent, sum(p.stat().st_size for p in files), reserve)
    temporary = ".modellab-export-" + uuid.uuid4().hex
    parent.mkdir(temporary)
    location = parent.path / temporary
    notice = (f"Inspect the export staging directory last named {location} and the requested destination {parent.path / name}. "
              "It may contain a partial copy. Remove it yourself after checking its contents.")
    try:
        with parent.folder(temporary) as wrapper:
            if wrapper.names() or wrapper.stat().st_mode & 0o077:
                raise _destination_problem()
            wrapper.mkdir("payload")
            with wrapper.folder("payload") as payload:
                payload.mkdir("data")
                with payload.folder("data") as data:
                    for file in files:
                        where = data if file.parent.name == "data" else payload
                        with file.open("rb") as src, where.open(file.name, "xb") as dst:
                            while block := src.read(4 * 1024**2):
                                _room(payload, len(block), reserve)
                                dst.write(block)
                    check_dataset()
                    _check_binding(payload, "data", data)
                    _check_binding(wrapper, "payload", payload)
                    _check_binding(parent, temporary, wrapper)
                    _same_parent(parent)
                    # Both arguments are relative to held descriptors. If someone
                    # exchanges the wrapper in the public parent at this instant,
                    # the source is still our payload in the original wrapper.
                    wrapper.rename_exclusive("payload", parent, name)
                    _check_binding(parent, name, payload)
                    _same_parent(parent)
            # POSIX cannot remove a directory only if its name still refers
            # to this inode. Leave the small empty wrapper on this filesystem.
            return (f"The export was saved. Its staging directory was last named {location}. "
                    "You may remove that directory after checking it is empty.")
    except (OSError, ValueError, LabError) as error:
        problem = error if isinstance(error, LabError) else _destination_problem()
        # In a directory the person controls an entry could have changed after
        # its last identity check. Leave every entry intact on copy failure.
        raise LabError(problem.code, problem.message, f"{problem.hint} {notice}", problem.status) from error


class _Download(FileResponse):
    """Own the zipped response's temporary files until transmission finishes or fails."""

    def __init__(self, directory, dataset_id):
        super().__init__(Path(directory.name) / "dataset.zip", media_type="application/zip", filename=f"dataset-{dataset_id}.zip")
        self.directory = directory

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.directory.cleanup()


def _info(directory, dataset_id):
    with Folder.anchored(directory) as folder, folder.open("info.json", "rb") as file:
        raw = file.read(MARKER_BYTES + 1)
        if len(raw) > MARKER_BYTES:
            raise ValueError("Oversize dataset manifest")
        info = DatasetInfo(**json.loads(raw))
        if (info.id != dataset_id or type(info.private) is not bool or not isinstance(info.name, str)
                or not isinstance(info.files, list) or not isinstance(info.data_files, list)
                or any(type(size) is not int or size < 0 for size in (info.train_chars, info.val_chars))):
            raise ValueError("Unexpected dataset manifest")
        found = folder.stat()
    if info.status != "ready":
        raise LabError("dataset_not_ready", "Only a ready dataset can be exported.", "Wait for it to finish, or retry a failed build.", 409)
    return info, (found.st_dev, found.st_ino)


def _approved(directory, dataset_id):
    try:
        return _info(directory, dataset_id)
    except (OSError, KeyError, ValueError, TypeError, RecursionError) as error:
        raise LabError("dataset_unreadable", "The dataset manifest cannot be read safely.", "Check its files or build it again.") from error


def _private(info):
    return LabError("private_dataset", f"Dataset {info.name!r} is private. Exporting it includes its original writing.",
                    "Confirm that you want to export this private dataset.", 409)


def _checker(directory, dataset_id, info, identity):
    def check_dataset():
        # The worker only exports the approved manifest. If a legacy tool or a
        # hand edit changes the private mark before release, its card no longer
        # describes that mark, even when confirmation was given for the old copy.
        try:
            current, current_id = _info(directory, dataset_id)
        except (OSError, KeyError, ValueError, TypeError, RecursionError) as error:
            raise LabError("dataset_changed", "The dataset changed while it was being exported.",
                           "Check the dataset and export it again.", 409) from error
        if current_id != identity or current.private != info.private:
            raise LabError("dataset_changed", f"The identity or private mark of dataset {info.name!r} changed during export.",
                           "Check its private mark and export the current dataset again.", 409)
    return check_dataset


def _write(data_dir, directory, info, identity, output, *, zipped):
    """Run the export child into the empty folder `output`; the disk reserve it kept."""
    service = downloads.available(data_dir)
    reserve = service.reserve() if service else downloads.DISK_RESERVE_BYTES
    chars = info.train_chars + info.val_chars
    if chars > 2 * max_dataset_bytes():
        raise LabError("dataset_unreadable", "The dataset has an invalid recorded size.", "Check its manifest.")
    # Plain text plus JSON lines and Parquet, then the zip or final copy.
    # Recheck the staging disk during the child and the destination as we copy.
    with Folder.at(output) as stage:
        _room(stage, chars * (4 if zipped else 3), reserve)
    builds._read_in_child(
        [{"file": str(directory / "info.json")}], output, lambda: False, lambda *_: None, read=write_export,
        data_dir=data_dir, disk_path=output, estimated_bytes=chars,
        options={"dataset": str(directory), "info": asdict(info), "identity": identity, "zipped": zipped},
    )
    return reserve


def export_to_outbox(data_dir: Path, dataset_id: str, folder: Path, *, confirm_private: bool) -> Path:
    """For the fleet only (`fleet/send.py`): the dataset's export ZIP, made by the same
    export child as `POST /api/datasets/{id}/export`, in `folder`, an empty folder the
    caller made private (0700) inside the data folder (`fleet/outbox/<request id>/`).

    Returns `folder/dataset.zip`, permissions 0600; the unzipped copy the child also
    writes is removed. A private dataset needs `confirm_private`, as the browser's export
    does. Nothing here connects anywhere; the caller removes the folder when it is done.
    """
    directory = dataset_dir(data_dir, dataset_id)
    info, identity = _approved(directory, dataset_id)
    if info.private and not confirm_private:
        raise _private(info)
    check_dataset = _checker(directory, dataset_id, info, identity)
    _write(data_dir, directory, info, identity, folder, zipped=True)
    check_dataset()
    with Folder.anchored(Path(folder)) as out:
        out.remove_folder("export")
        out.unlink("result.json")
        with out.open("dataset.zip", "rb") as archive:
            os.fchmod(archive.fileno(), 0o600)
    return Path(folder) / "dataset.zip"


@router.post("/api/datasets/{dataset_id}/export")
def export_dataset(dataset_id: str, options: ExportRequest, request: Request):
    """Build the local export in a resource-limited child, with the original splits."""
    directory = dataset_dir(request.app.state.data_dir, dataset_id)
    info, identity = _approved(directory, dataset_id)
    if info.private and not options.confirm_private:
        raise _private(info)
    check_dataset = _checker(directory, dataset_id, info, identity)

    with ExitStack() as stack:
        dest = Path(options.folder) if options.folder is not None else None
        if dest is not None:
            if request.app.state.network.enabled:
                from modellab.path_policy import confined_path, path_not_allowed
                # Require the *existing parent* to be inside a root. Publishing
                # to the path of a missing root would recreate its mount point.
                if confined_path(request.app.state.data_dir, dest) in request.app.state.network.roots:
                    raise path_not_allowed()
                parent_path = confined_path(request.app.state.data_dir, dest.parent)
                if parent_path.is_relative_to(request.app.state.data_dir.resolve()):
                    raise path_not_allowed()
            try:
                if not dest.is_absolute() or not dest.name or ".." in dest.parts:
                    raise _destination_problem()
                parent = stack.enter_context(Folder.anchored(dest.parent))
                if parent.lstat(dest.name) is not None:
                    raise LabError("export_exists", "The export destination already exists.", "Choose a new folder.", 409)
            except (OSError, ValueError) as error:
                raise _destination_problem() from error

        temporary = tempfile.TemporaryDirectory(prefix="modellab-export-")
        try:
            output = Path(temporary.name)
            reserve = _write(request.app.state.data_dir, directory, info, identity, output, zipped=dest is None)
            check_dataset()
            if dest is None:
                return _Download(temporary, dataset_id)
            try:
                notice = _publish(output / "export", parent, dest.name, reserve, check_dataset)
            except (OSError, ValueError) as error:
                raise _destination_problem() from error
        except BaseException:
            temporary.cleanup()
            raise
        temporary.cleanup()
        return {"folder": str(dest), **({"notice": notice} if notice else {})}
