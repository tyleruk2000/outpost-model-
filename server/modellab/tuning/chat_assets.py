"""Explicit admission of one pinned local base. Import and setup do no heavy work.

Only trusted application wiring supplies the preparation callback. Asset receipts
contain private checked handles; browser responses use the frozen public DTOs.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from types import MappingProxyType
from typing import Callable, Mapping
import uuid

from modellab.downloads.safefs import CompletedFile, Folder, UnsafeFile
from modellab.errors import LabError
from . import chat_lesson_contract as c

MANIFEST = json.loads(Path(__file__).with_name('chat_asset_manifest.json').read_text())
if (c.digest({k: MANIFEST[k] for k in ('model', 'revision', 'licence', 'files')}) != c.ASSET_REVISION
        or sum(f['bytes'] for f in MANIFEST['files'].values()) != c.ASSET_BYTES):
    raise RuntimeError('The bundled training model manifest changed')
COLLECTION = 'chat-tuning-assets'
BLOCK = 1024 * 1024


def _failure():
    return LabError('chat_assets_invalid', 'The training model files or their receipt changed. Verify the local copy again.', status=409)


def _same_directory(folder: Folder):
    with Folder.anchored(folder.path) as current:
        a, b = folder.stat(), current.stat()
        if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
            raise UnsafeFile('Asset folder was replaced')


def _check_handle(handle: CompletedFile):
    with Folder.anchored(handle.directory) as directory:
        handle.check(directory.lstat(handle.name))
        with handle.open():
            pass


@dataclass(frozen=True)
class AssetReceipt:
    asset_revision: str
    files: Mapping[str, CompletedFile]
    receipt_file: CompletedFile

    def recheck(self, check_stop: Callable[[], None] = lambda: None):
        """Check every name and descriptor again across an admission barrier."""
        _check_handle(self.receipt_file)
        for handle in self.files.values():
            check_stop()
            _check_handle(handle)


def _payload(files):
    return {'version': 1, 'manifest': MANIFEST,
            'identities': {name: handle.identity for name, handle in files.items()}}


def _read_receipt(data_dir: Path) -> AssetReceipt:
    with Folder.anchored(data_dir) as data, data.folder(COLLECTION) as root, root.folder(c.ASSET_REVISION) as bundle:
        receipt_file = CompletedFile.capture(bundle, 'receipt.json')
        with receipt_file.open() as stream:
            raw = stream.read(c.MAX_RECEIPT_BYTES + 1)
        if len(raw) > c.MAX_RECEIPT_BYTES:
            raise _failure()
        value = json.loads(raw)
        handles = {name: CompletedFile.capture(bundle, name) for name in MANIFEST['files']}
        if value != _payload(handles):
            raise _failure()
        _same_directory(data); _same_directory(root); _same_directory(bundle)
        result = AssetReceipt(c.ASSET_REVISION, MappingProxyType(handles), receipt_file)
        result.recheck()
        return result


def read_receipt(data_dir: Path) -> AssetReceipt:
    """Local metadata-only read. Heavy callers must retain/recheck its handles."""
    try:
        return _read_receipt(data_dir)
    except (OSError, ValueError, TypeError, KeyError):
        raise _failure() from None


def _verify_handles(files, check_stop):
    for name, record in MANIFEST['files'].items():
        check_stop()
        handle = files[name]
        _check_handle(handle)
        if handle.size != record['bytes'] or handle.sha256(BLOCK, lambda _: check_stop()) != record['sha256']:
            raise _failure()
        _check_handle(handle)


def _publish(files, data_dir: Path, check_stop) -> AssetReceipt:
    """Copy retained handles, verify the staged bytes and publish receipt last."""
    with Folder.anchored(data_dir) as data, data.folder(COLLECTION, create=True) as root:
        if root.lstat(c.ASSET_REVISION) is not None:
            existing = read_receipt(data_dir)
            _verify_handles(existing.files, check_stop)
            return existing
        if root.free_bytes() < c.disk_budget()['admission_required_bytes']:
            raise LabError('chat_disk_space', 'There is not enough free space for the fixed training model and lesson budget.', status=409)
        # Record/check the source volumes too; only the destination needs new bytes.
        for path in {h.directory for h in files.values()}:
            with Folder.anchored(path) as source:
                source.free_bytes()
        stage_name = '.stage-' + uuid.uuid4().hex
        root.mkdir(stage_name)
        published = False
        try:
            with root.folder(stage_name) as stage:
                for name, record in MANIFEST['files'].items():
                    check_stop()
                    handle = files[name]
                    _check_handle(handle)
                    sha = hashlib.sha256(); count = 0
                    with handle.open() as source, stage.open(name, 'xb', permissions=0o600) as output:
                        while count < record['bytes']:
                            check_stop()
                            block = source.read(min(BLOCK, record['bytes'] - count))
                            if not block:
                                raise _failure()
                            output.write(block); sha.update(block); count += len(block)
                        if source.read(1) or count != handle.size or sha.hexdigest() != record['sha256']:
                            raise _failure()
                        output.flush(); os.fsync(output.fileno()); os.fchmod(output.fileno(), 0o444)
                    _check_handle(handle)
                staged = {name: CompletedFile.capture(stage, name) for name in MANIFEST['files']}
                _verify_handles(staged, check_stop)
                for handle in files.values():
                    _check_handle(handle)
                check_stop()
                _same_directory(data); _same_directory(root); _same_directory(stage)
                # Identity is stable across the enclosing directory's rename.
                stage.write('receipt.json', json.dumps(_payload(staged), sort_keys=True).encode(), durable=True, strict=True)
                stage.fsync(strict=True)
                check_stop()
                for handle in files.values():
                    _check_handle(handle)
                root.rename_exclusive(stage_name, root, c.ASSET_REVISION)
                published = True
                root.fsync(strict=True)
            return read_receipt(data_dir)
        finally:
            if not published:
                root.remove_folder(stage_name)


def _verification_check(check_stop: Callable[[], None]) -> Callable[[], None]:
    """Start one bounded local verification/copy stage, excluding transfer waits."""
    deadline = time.monotonic() + c.STAGE_LIMITS['verify_seconds']
    def check():
        check_stop()
        if time.monotonic() >= deadline:
            raise LabError('chat_assets_timeout', 'Training model verification reached its time limit.', status=409)
    return check


def verify_local_bundle(source: Path, data_dir: Path, check_stop: Callable[[], None]) -> AssetReceipt:
    """Read only an operator-configured canonical source; never modify its files."""
    check = _verification_check(check_stop)
    try:
        with Folder.anchored(source) as folder:
            # Capture all identities before the first cancellable admission barrier.
            handles = {name: CompletedFile.capture(folder, name) for name in MANIFEST['files']}
            check()
            _verify_handles(handles, check)
            _same_directory(folder)
            return _publish(handles, data_dir, check)
    except (OSError, ValueError, KeyError):
        raise _failure() from None


def _validate_preparation(result: c.Preparation):
    c.training_inbox(result)
    raw = result.model_dump(mode='json')
    if (result.tokeniser_revision != c.TOKENISER_REVISION or result.template_revision != c.TEMPLATE_REVISION
            or result.preparation_revision != c.digest({k: v for k, v in raw.items() if k != 'preparation_revision'})):
        raise _failure()


def read_preparation(data_dir: Path, revision: str) -> c.Preparation:
    if len(revision) != 64 or any(ch not in '0123456789abcdef' for ch in revision):
        raise _failure()
    try:
        with Folder.anchored(data_dir) as data, data.folder(COLLECTION) as root, root.folder('preparations') as prepared:
            handle = CompletedFile.capture(prepared, revision + '.json')
            with handle.open() as stream:
                raw = stream.read(c.MAX_RECEIPT_BYTES + 1)
            if len(raw) > c.MAX_RECEIPT_BYTES:
                raise _failure()
            result = c.Preparation.model_validate_json(raw)
            _validate_preparation(result)
            if result.preparation_revision != revision:
                raise _failure()
            _check_handle(handle)
            return result
    except (OSError, ValueError, KeyError, TypeError):
        raise _failure() from None


PrepareAuthored = Callable[[AssetReceipt, Callable[[], None]], c.Preparation]


class ChatAssetService:
    """One owned operation; close cancels/waits, busy protects reset until unwind."""
    def __init__(self, data_dir: Path, *, downloads=None, prepare_authored: PrepareAuthored | None = None):
        self.data_dir = Path(data_dir)
        self.downloads = downloads
        self.prepare_authored = prepare_authored
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._closed = False
        self._thread = None
        self.last_download_error: str | None = None

    def busy(self) -> bool:
        return self._lock.locked()

    def _check(self):
        if self._stop.is_set():
            raise LabError('chat_assets_cancelled', 'Training model preparation was stopped.', status=409)

    def _begin(self):
        if self._closed:
            raise LabError('chat_assets_closed', 'Training model preparation is stopping.', status=503)
        if not self._lock.acquire(blocking=False):
            raise LabError('chat_assets_busy', 'Training model preparation is already running.', status=409)
        self._stop.clear()
        if self._closed:
            self._lock.release()
            raise LabError('chat_assets_closed', 'Training model preparation is stopping.', status=503)

    @contextmanager
    def _operation(self):
        self._begin()
        try:
            yield
        finally:
            self._lock.release()

    def setup(self) -> c.Setup:
        result = c.default_setup()
        status = 'candidate' if os.environ.get('MODELLAB_QWEN3_SOURCE') else 'missing'
        try:
            with Folder.anchored(self.data_dir) as data:
                if data.lstat(COLLECTION) is not None:
                    with data.folder(COLLECTION) as root:
                        if root.lstat(c.ASSET_REVISION) is not None:
                            status = 'ready'
            if status == 'ready':
                read_receipt(self.data_dir)
        except (LabError, OSError):
            status = 'invalid'
        return result.model_copy(update={'assets': c.AssetStatus(status=status, asset_revision=c.ASSET_REVISION if status == 'ready' else None)})

    def use_local(self) -> c.AssetStatus:
        with self._operation():
            source = os.environ.get('MODELLAB_QWEN3_SOURCE')
            if not source:
                raise LabError('chat_source_missing', 'Configure a local Qwen training model before verifying it.', status=409)
            verify_local_bundle(Path(source), self.data_dir, self._check)
            return c.AssetStatus(status='ready', asset_revision=c.ASSET_REVISION)

    def prepare(self, request: c.PrepareRequest) -> c.Preparation:
        with self._operation():
            if self.prepare_authored is None:
                raise LabError('chat_tools_unavailable', 'The optional training runtime has not been admitted.', status=409)
            if request.asset_revision != c.ASSET_REVISION:
                raise LabError('chat_asset_revision', 'Select the currently verified training model.', status=409)
            receipt = read_receipt(self.data_dir)
            check = _verification_check(self._check)
            _verify_handles(receipt.files, check)
            check()
            result = c.Preparation.model_validate(self.prepare_authored(receipt, self._check))
            _validate_preparation(result)
            receipt.recheck(self._check)
            with Folder.anchored(self.data_dir) as data, data.folder(COLLECTION) as root, root.folder('preparations', create=True) as prepared:
                encoded = result.model_dump_json().encode()
                if len(encoded) > c.MAX_RECEIPT_BYTES:
                    raise _failure()
                self._check()
                prepared.write(result.preparation_revision + '.json', encoded, durable=True, strict=True)
            return result

    def _saved_download_group(self):
        """Explicit action only: rejoin exact manager records after interruption."""
        try:
            with Folder.anchored(self.data_dir) as data, data.folder(COLLECTION) as root:
                with root.open('download-group.json', 'rb') as stream:
                    raw = stream.read(c.MAX_RECEIPT_BYTES + 1)
        except FileNotFoundError:
            return None
        if len(raw) > c.MAX_RECEIPT_BYTES:
            raise _failure()
        try:
            group = c.DownloadStarted.model_validate_json(raw)
            remaining = []
            obsolete = False
            for (name, record), item in zip(MANIFEST['files'].items(), group.download_ids, strict=True):
                try:
                    detail = self.downloads.detail(item)
                except LabError as error:
                    if error.code != 'download_not_found':
                        raise
                    obsolete = True
                    continue
                # Even an obsolete group must not hide a changed remaining identity.
                if (detail['source']['url'] != f'https://huggingface.co/Qwen/Qwen3-0.6B/resolve/{c.UPSTREAM_REVISION}/{name}'
                        or detail['integrity']['expected_bytes'] != record['bytes']
                        or detail['integrity']['sha256_expected'] != record['sha256']):
                    raise _failure()
                remaining.append((item, detail['download']['state']))
                obsolete |= detail['download']['state'] == 'cancelled'
            if obsolete:
                # All remaining identities passed before any cancellation or new work.
                # Completed files/history remain available; stop unfinished old members.
                for item, state in remaining:
                    if state not in ('completed', 'cancelled'):
                        try:
                            self.downloads.cancel(item)
                        except LabError as error:
                            if error.code != 'download_conflict':
                                raise
                return None
            return group
        except (ValueError, KeyError, TypeError):
            raise _failure() from None

    def download(self, request: c.DownloadRequest) -> c.DownloadStarted:
        # Revalidate even internal callers before any outbound work is queued.
        c.DownloadRequest.model_validate(request)
        self._begin()
        ids = []
        try:
            if self.downloads is None:
                raise LabError('chat_downloads_unavailable', 'Downloads are unavailable.', status=503)
            # Respect the actual configured per-file limit before queueing any member.
            if max(x['bytes'] for x in MANIFEST['files'].values()) > self.downloads.max_bytes:
                raise LabError('download_too_large', 'The training model exceeds the configured download limit.', status=413)
            with Folder.anchored(self.data_dir) as data:
                if data.free_bytes() < c.disk_budget()['admission_required_bytes']:
                    raise LabError('chat_disk_space', 'There is not enough free space for the fixed training model and lesson budget.', status=409)
            previous = self._saved_download_group()
            if previous is not None:
                result = previous
                ids = list(previous.download_ids)
            else:
                group = uuid.uuid4().hex[:12]; job = uuid.uuid4().hex[:12]
                for name, record in MANIFEST['files'].items():
                    self._check()
                    item = self.downloads.start(
                        url=f'https://huggingface.co/Qwen/Qwen3-0.6B/resolve/{c.UPSTREAM_REVISION}/{name}',
                        title='Qwen3 training model', file_name=name, expected_bytes=record['bytes'],
                        sha256=record['sha256'], limit_bytes=record['bytes'],
                        purpose={'kind': 'chat-tuning', 'group_id': group, 'key': name})
                    ids.append(item['id'])
                result = c.DownloadStarted(group_id=group, job_id=job, download_ids=tuple(ids), status='queued')
                with Folder.anchored(self.data_dir) as data, data.folder(COLLECTION, create=True) as root:
                    root.write('download-group.json', result.model_dump_json().encode(), durable=True, strict=True)
            self._thread = threading.Thread(target=self._finish_download, args=(tuple(ids),), name='chat-tuning-assets-' + result.job_id, daemon=True)
            self._thread.start()
            return result
        except BaseException:
            try:
                for item in ids:
                    try:
                        self.downloads.cancel(item)
                    except LabError:
                        pass  # Already completed or stopped; keep its checked file.
            finally:
                self._lock.release()
            raise

    def _finish_download(self, ids):
        claimed = []
        try:
            handles = {}
            for item in ids:
                self.downloads.claim(item)
                claimed.append(item)
            for name, item in zip(MANIFEST['files'], ids, strict=True):
                handles[name] = self.downloads.wait(item, self._stop.is_set)
            check = _verification_check(self._check)
            _verify_handles(handles, check)
            _publish(handles, self.data_dir, check)
        except Exception:
            self.last_download_error = 'Training model download or verification did not complete.'
            for item in ids:
                try:
                    self.downloads.cancel(item)
                except LabError:
                    pass
        finally:
            for item in claimed:
                self.downloads.release(item)
            self._lock.release()

    def close(self, timeout: float = 5.0):
        self._closed = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
        # A synchronous operation may still be unwinding: busy remains true.
