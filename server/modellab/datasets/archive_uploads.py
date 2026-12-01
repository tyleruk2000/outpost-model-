"""Preview a local ZIP and copy chosen members into ordinary, isolated uploads.

Member names are labels only: no archive-controlled directory is ever extracted.
The existing book reader bounds directory allocation and actual inflation/CRC.
"""
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path, PurePosixPath
import shutil
from threading import BoundedSemaphore
import uuid

from modellab.datasets.extract import DEFAULT_EXTENSIONS, Unreadable
from modellab.datasets.formats import MAX_INPUT, checked_archive, member_chunks
from modellab.datasets.sources import resolve_inside, safe_file_name
from modellab.datasets.uploads import UPLOAD_INFO, UploadInfo, _now, use_upload
from modellab.errors import LabError

_READING = BoundedSemaphore(1)


@contextmanager
def _opened(data_dir, upload_id):
    if not _READING.acquire(blocking=False):
        raise LabError('archive_busy', 'Another ZIP is being read.', 'Try again when that import finishes.', status=409)
    try:
        info, path = use_upload(data_dir, upload_id)
        with path.open('rb') as source:
            data = source.read(MAX_INPUT + 1)
        with checked_archive(data) as archive:
            yield info, archive
    except (Unreadable, OSError) as error:
        raise LabError('invalid_archive', f'The ZIP could not be imported: {error}',
                       'Export a smaller Markdown & CSV ZIP, or unzip it yourself and upload selected files.') from None
    finally:
        _READING.release()


def _entry(info):
    path = PurePosixPath(info.filename)
    reason = None
    if any(part.startswith('.') or part == '__MACOSX' for part in path.parts):
        reason = 'Hidden or system file; not used as training text.'
    elif path.suffix.lower() == '.zip':
        reason = 'Nested ZIP; unzip this file separately to import its contents.'
    elif path.suffix.lower() not in DEFAULT_EXTENSIONS:
        reason = 'Unsupported attachment; no text is extracted from this file.'
    return {'path': info.filename, 'bytes': info.file_size, 'selectable': reason is None, 'reason': reason}


def preview_archive(data_dir: Path, upload_id: str) -> dict:
    """List bounded directory metadata; this does not claim the text has been decoded."""
    with _opened(data_dir, upload_id) as (info, archive):
        return {'name': info.name, 'entries': [_entry(item) for item in archive.infolist() if not item.is_dir()]}


def import_archive(data_dir: Path, upload_id: str, members: list[str]) -> dict:
    """Copy a checked selection; roll back every new upload if any member fails."""
    created = []
    staged = []
    try:
        with _opened(data_dir, upload_id) as (source, archive):
            available = {item.filename: item for item in archive.infolist() if not item.is_dir()}
            if (not members or len(set(members)) != len(members)
                    or any(name not in available or not _entry(available[name])['selectable'] for name in members)):
                raise LabError('invalid_archive_selection', 'Choose readable files listed in this ZIP, once each.',
                               'Refresh the preview and select the files you want.')
            receipts = []
            root = Path(data_dir) / 'uploads'
            for member in members:
                id = uuid.uuid4().hex[:12]
                staging = root / f'.staging-{id}'
                staging.mkdir()
                staged.append(staging)
                name = safe_file_name(PurePosixPath(member).name)
                with resolve_inside(staging, name).open('xb') as target:
                    for block in member_chunks(archive, available[member]):
                        target.write(block)
                now = _now()
                receipt = UploadInfo(id, name, available[member].file_size, now, now,
                                     archive_name=source.name, archive_path=member)
                (staging / UPLOAD_INFO).write_text(json.dumps(asdict(receipt)), encoding='utf-8')
                receipts.append(receipt)
            # Publish only after the entire selection has passed size and CRC checks.
            for staging, receipt in zip(staged, receipts, strict=True):
                destination = root / receipt.id
                staging.rename(destination)
                created.append(destination)
            return {'uploads': [{'id': r.id, 'name': r.name, 'bytes': r.bytes,
                                 'archive_name': r.archive_name, 'archive_path': r.archive_path} for r in receipts]}
    except BaseException:
        for directory in created + staged:
            shutil.rmtree(directory, ignore_errors=True)
        raise
