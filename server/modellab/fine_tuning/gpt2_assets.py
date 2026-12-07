"""Local source authority and descriptor-bound streaming custody.

This module imports no optional model library. Browser receipts are views only;
only this service's retained scan handles can authorise a later admission.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import ctypes
import sys
import json
import os
import re
from pathlib import Path
import stat
import threading
import time
from typing import Callable, Protocol
from uuid import uuid4

from pydantic import Field
from . import gpt2_contracts as c


_REFUSAL_MESSAGES = {
    'unsupported_inventory': 'This folder is not a supported GPT-2 bundle. Select an unsharded FP32 safetensors model with its original tokeniser files. GGUF and Ollama files are not supported.',
    'unsupported_bundle': 'This model has unsupported or inconsistent architecture, tensor or tokeniser files. Select a compatible unsharded FP32 GPT-2 bundle with its original tokeniser.',
    'preflight_failed': 'The exact local model could not complete a finite CPU FP32 preflight. Check the model files and compatible runtime before trying again.',
    'activation_unavailable': 'Product approval or execution dependencies are unavailable. Restore the matching reviewed installation before admitting a model.',
    'policy_changed': 'The model policy changed. Scan this source again explicitly before admission.',
    'access_required': 'Current source access and explicit private-use acknowledgement are required.',
    'work_refused': 'Local work was refused. Check source access, revisions and product readiness, then try explicitly.',
}


class ProductRefusal(ValueError):
    """Only allowlisted explanatory text reaches a browser; never raw failures."""
    def __init__(self, code):
        self.reason = c.Reason(code=code, message=_REFUSAL_MESSAGES[code])
        super().__init__(self.reason.message)


def refusal_reason(error):
    if isinstance(error, ProductRefusal):
        return error.reason
    if getattr(error, 'code', None) == 'model_slot_busy':
        # The supervisor's ModelSlotBusy: fixed text from the checked supervisor.
        return c.Reason(code='model_slot_busy', message=f'{error.message} {error.hint}')
    code = 'access_required' if isinstance(error, PermissionError) else 'work_refused'
    return c.Reason(code=code, message=_REFUSAL_MESSAGES[code])


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def strict_json(raw):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError('Duplicate metadata key')
            out[key] = value
        return out
    return json.loads(raw.decode('utf-8'), object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Non-finite metadata')))


def stamp(node):
    return (node.st_dev, node.st_ino, node.st_mode, node.st_uid, node.st_gid,
            node.st_nlink, node.st_size, node.st_mtime_ns, node.st_ctime_ns)


def bounded_names(fd, limit):
    # scandir(fd) duplicates the descriptor, sharing its directory cursor.
    # Open through the held anchor instead so concurrent checks cannot consume
    # each other's inventory. dup(fd) would still share the cursor.
    cursor = os.open('.', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
    try:
        anchor = os.fstat(fd)
        node = os.fstat(cursor)
        if (node.st_dev, node.st_ino) != (anchor.st_dev, anchor.st_ino):
            raise ValueError('Directory identity changed')
        names = []
        with os.scandir(cursor) as entries:
            for entry in entries:
                if len(names) >= limit:
                    raise ValueError('Directory inventory bound')
                names.append(entry.name)
        return sorted(names)
    finally:
        os.close(cursor)


class HeldDirectory:
    """Open every ancestor without following links and retain their identities."""
    def __init__(self, path):
        self.path = Path(os.path.abspath(path))
        self.handles = []
        try:
            fd = os.open('/', os.O_RDONLY | os.O_DIRECTORY)
            self.handles.append((fd, None, '/', os.fstat(fd)))
            for name in self.path.parts[1:]:
                parent = fd
                fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                self.handles.append((fd, parent, name, os.fstat(fd)))
            self.fd = fd
            self.recheck()
        except BaseException:
            self.close()
            raise

    def recheck(self):
        for fd, parent, name, before in self.handles:
            now = os.fstat(fd)
            linked = os.stat(name, dir_fd=parent, follow_symlinks=False)
            identity = lambda n: (n.st_dev, n.st_ino, n.st_mode, n.st_uid, n.st_gid)
            if identity(now) != identity(before) or identity(linked) != identity(before):
                raise ValueError('Directory or permissions changed')

    def close(self):
        for fd, _, _, _ in reversed(self.handles):
            os.close(fd)
        self.handles = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class ProductAssetReceipt:
    """Bounded metadata plus held descriptors; hash in at most 1 MiB chunks."""
    def __init__(self, directory, check_stop, expected=None):
        self.directory = Path(directory)
        self.folder = HeldDirectory(directory)
        self.files = {}
        self.stamps = {}
        self.records = []
        self.started = time.monotonic()
        try:
            self.names = bounded_names(self.folder.fd, len(c.ALLOWLIST))
            if not {'config.json','model.safetensors','tokenizer.json','tokenizer_config.json'} <= set(self.names) or set(self.names) - set(c.ALLOWLIST):
                raise ProductRefusal('unsupported_inventory')
            total = 0
            for name in self.names:
                check_stop()
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.folder.fd)
                self.files[name] = fd
                node = os.fstat(fd)
                if not stat.S_ISREG(node.st_mode) or node.st_nlink != 1 or node.st_size > c.FILE_LIMITS[name]:
                    raise ValueError('Expected bounded plain single-link file')
                self.stamps[name] = stamp(node)
                total += node.st_size
                if total > c.MAX_BUNDLE_BYTES:
                    raise ValueError('Bundle size bound')
                sha = self.hash_file(name, check_stop)
                self.records.append(c.FileRecord(name=name, bytes=node.st_size, sha256=sha))
            self.recheck(check_stop)
            if expected is not None and self.records != expected:
                raise ValueError('Source content changed')
        except BaseException:
            self.close()
            raise

    def hash_file(self, name, check_stop):
        fd = self.files[name]
        os.lseek(fd, 0, 0)
        sha = hashlib.sha256()
        length = 0
        while True:
            check_stop()
            if time.monotonic() - self.started > 90:
                raise TimeoutError('Source verification deadline')
            block = os.read(fd, 1024 * 1024)
            if not block:
                break
            length += len(block)
            if length > c.FILE_LIMITS[name] or length > self.stamps[name][6]:
                raise ValueError('Source file grew')
            sha.update(block)
        if length != self.stamps[name][6]:
            raise ValueError('Source file changed')
        return sha.hexdigest()

    def recheck(self, check_stop):
        check_stop()
        self.folder.recheck()
        if bounded_names(self.folder.fd, len(c.ALLOWLIST)) != self.names:
            raise ValueError('Source inventory changed')
        for name, fd in self.files.items():
            check_stop()
            if stamp(os.fstat(fd)) != self.stamps[name] or stamp(os.stat(name, dir_fd=self.folder.fd, follow_symlinks=False)) != self.stamps[name]:
                raise ValueError('Source file changed')

    def copy_to(self, destination, check_stop):
        caller_check_stop = check_stop
        deadline = time.monotonic() + 90
        def check_stop():
            caller_check_stop()
            if time.monotonic() >= deadline:
                raise TimeoutError('Source copy deadline')
        self.recheck(check_stop)
        with HeldDirectory(destination) as target:
            for record in self.records:
                source = self.files[record.name]
                os.lseek(source, 0, 0)
                fd = os.open(record.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o400, dir_fd=target.fd)
                try:
                    sha = hashlib.sha256()
                    length = 0
                    while block := os.read(source, 1024 * 1024):
                        check_stop(); target.recheck(); self.recheck(check_stop)
                        length += len(block)
                        if length > record.bytes:
                            raise ValueError('Source grew during copy')
                        sha.update(block)
                        view = memoryview(block)
                        while view:
                            view = view[os.write(fd, view):]
                    if length != record.bytes or sha.hexdigest() != record.sha256:
                        raise ValueError('Source changed during copy')
                    os.fsync(fd)
                finally:
                    os.close(fd)
            target.recheck()
            os.fsync(target.fd)
        self.recheck(check_stop)

    def close(self):
        for fd in self.files.values():
            os.close(fd)
        self.files = {}
        self.folder.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


@dataclass(frozen=True)
class AssetPreparationAuthority:
    """Private revision-bound identity from an open owned asset.

    An authorisation callback must recheck the held receipt on every invocation
    and keep it open through preparation publication; this value is not a grant.
    """
    asset_id: str
    asset_revision: str
    base_digest: str

    def __post_init__(self):
        if (not isinstance(self.asset_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}', self.asset_id)
            or any(not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value)
                   for value in (self.asset_revision, self.base_digest))):
            raise ValueError('Owned preparation authority identity differs')


@dataclass(frozen=True)
class Permission:
    authorised: bool
    revision: str
    effective_private: bool


@dataclass(frozen=True)
class SourceAccess:
    source_id: str
    config_revision: str
    permission_revision: str
    effective_private: bool
    action: str
    authority: object


class AuxiliaryLease(Protocol):
    """The shared worker owns this lease and invalidates it before release."""
    def assert_active(self) -> None: ...
    def register_owner(self, worker, settled_callback) -> None: ...
    def confirm_teardown(self) -> None: ...


class ConfiguredSource(c.Strict):
    id: c.OpaqueID
    label: str = Field(min_length=1, max_length=128)
    path: str = Field(min_length=1, max_length=4096)
    private: bool
    licence: str = Field(max_length=4096)
    provenance: str = Field(max_length=4096)


@dataclass
class RetainedScan:
    request: c.ScanRequest
    receipt: c.ScanReceipt
    source: ConfiguredSource
    handles: ProductAssetReceipt


class AssetService:
    def __init__(self, data_dir, *, config_file=None, permission: Callable[[str], Permission] | None = None,
                 policy_revision, executor=None):
        self.data_dir = Path(data_dir)
        self.config_file = config_file or os.environ.get('MODELLAB_GPT2_SOURCES_FILE')
        self.permission = permission or (lambda _: Permission(False, '0' * 64, False))
        self.policy_revision = policy_revision
        self.executor = executor
        self._authority = object()
        self._lock = threading.RLock()
        self._scans = {}
        self._operations = {}
        self._private = set()
        self._assets = {}
        self._owned = {}
        self._reload_assets()

    def _config(self):
        if self.config_file is None:
            return {}, '0' * 64
        path = Path(self.config_file)
        if not path.is_absolute():
            raise ValueError('Operator configuration requires an absolute path')
        with HeldDirectory(path.parent) as parent:
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent.fd)
            try:
                node = os.fstat(fd)
                if not stat.S_ISREG(node.st_mode) or node.st_nlink != 1 or node.st_uid != os.getuid() or node.st_mode & 0o022 or node.st_size > 65536:
                    raise ValueError('Untrusted or oversized source configuration')
                raw = os.read(fd, 65537)
                if len(raw) > 65536 or stamp(os.fstat(fd)) != stamp(node) or stamp(os.stat(path.name, dir_fd=parent.fd, follow_symlinks=False)) != stamp(node):
                    raise ValueError('Source configuration changed')
                parent.recheck()
            finally:
                os.close(fd)
        values = strict_json(raw)
        if not isinstance(values, list) or len(values) > 32:
            raise ValueError('Source configuration record bound')
        result = {}
        for value in values:
            source = ConfiguredSource.model_validate(value)
            if not Path(source.path).is_absolute() or os.path.normpath(source.path) != source.path or source.id in result:
                raise ValueError('Source configuration identity')
            result[source.id] = source
        return result, digest({'bytes':hashlib.sha256(raw).hexdigest(), 'stamp':stamp(node)})

    def _current(self, source_id):
        sources, config = self._config()
        if source_id not in sources:
            raise ValueError('Configured source is unavailable')
        source = sources[source_id]
        permission = self.permission(source_id)
        private = source.private or permission.effective_private or source_id in self._private
        revision = digest({'source':source.model_dump(), 'configuration':config,
                           'permission':permission.revision, 'authorised':permission.authorised, 'private':private})
        return source, permission, private, revision

    def sources(self):
        sources, _ = self._config()
        result = []
        for source_id in sources:
            source, permission, private, revision = self._current(source_id)
            if not permission.authorised:
                continue
            result.append(c.SourceInfo(source_id=source.id, display_name=source.label,
                activation_mode=self.executor.activation_mode if isinstance(self.executor,GuardedExecutor) else 'review_approved',
                effective_private=private, status=('ready' if self._assets[source_id][0].available and self._assets[source_id][1]['execution'].get('policy_revision') == self.policy_revision and isinstance(self.executor, GuardedExecutor) and self.executor.catalogue_ready(self._assets[source_id][1]['execution']) else 'unavailable') if source_id in self._assets else 'not_admitted',
                asset_id=self._assets[source_id][0].asset_id if source_id in self._assets else None,
                revision=self._assets[source_id][0].revision if source_id in self._assets else None,
                config_revision=revision, reasons=self._older_copy(source_id), policy_version=c.POLICY_VERSION,
                runtime_status='unavailable' if self.executor is None else 'unchecked'))
        return result

    def _older_copy(self, source_id):
        """A reason when this source's copy was made by other GPT-2 code than the lab's now."""
        from modellab.deletion_model_kinds import OLDER_COPY, gpt2_copy_is_older
        if source_id in self._assets and gpt2_copy_is_older(self._assets[source_id][1]):
            return [c.Reason(code='older_copy', message=OLDER_COPY)]
        return []

    def access(self, source_id, action):
        _, permission, private, revision = self._current(source_id)
        if not permission.authorised:
            raise PermissionError('Source access is unavailable')
        return SourceAccess(source_id, revision, permission.revision, private, action, self._authority)

    def _authorise(self, access, confirm_private, action):
        current = self.access(access.source_id, action)
        if access.authority is not self._authority or access != current:
            raise PermissionError('Source access changed')
        if access.effective_private and not confirm_private:
            raise PermissionError('Private source needs explicit acknowledgement')
        return self._current(access.source_id)[0]

    def _prune(self):
        now = datetime.now(timezone.utc)
        for key, scan in list(self._scans.items()):
            if datetime.fromisoformat(scan.receipt.expires_at.replace('Z','+00:00')) <= now:
                scan.handles.close()
                del self._scans[key]

    def scan_source(self, request: c.ScanRequest, access: SourceAccess, check_stop) -> c.ScanReceipt:
        with self._lock:
            source = self._authorise(access, request.confirm_private, 'scan')
            if request.source_id != access.source_id or request.expected_config_revision != access.config_revision:
                raise ValueError('Source configuration changed; scan again')
            self._prune()
            prior = self._operations.get(request.operation_id)
            if prior:
                if prior[0] != request:
                    raise ValueError('Conflicting operation retry')
                if prior[1] not in self._scans:
                    raise ValueError('Scan expired; use a new operation')
                retained = self._scans[prior[1]]
                retained.handles.recheck(check_stop)
                return retained.receipt
            if len(self._scans) >= 32 or len(self._operations) >= 1024:
                raise ValueError('Outstanding operation limit')
            handles = ProductAssetReceipt(source.path, check_stop)
            try:
                self._authorise(access, request.confirm_private, 'scan')
                files = handles.records
                source_revision = digest({'files':[f.model_dump() for f in files],
                    'config':access.config_revision, 'permission':access.permission_revision,
                    'private':access.effective_private, 'policy':self.policy_revision})
                receipt = c.ScanReceipt(scan_id='scan_' + uuid4().hex, source_id=source.id,
                    source_revision=source_revision, config_revision=access.config_revision,
                    permission_revision=access.permission_revision, effective_private=access.effective_private,
                    files=files, bundle_bytes=sum(f.bytes for f in files),
                    expires_at=(datetime.now(timezone.utc)+timedelta(seconds=900)).isoformat().replace('+00:00','Z'),
                    policy_revision=self.policy_revision)
                self._scans[receipt.scan_id] = RetainedScan(request, receipt, source, handles)
                self._operations[request.operation_id] = (request, receipt.scan_id)
                return receipt
            except BaseException:
                handles.close()
                raise

    def _reload_assets(self):
        root = self.data_dir / 'gpt2-assets'
        if not root.exists():
            return
        with HeldDirectory(root) as folder:
            names = bounded_names(folder.fd, 1024)
            for name in sorted(names):
                if not name.startswith('asset_'):
                    continue
                info, manifest = self._asset_metadata(name)
                self._assets[info.source_id] = (info, manifest)
                self._owned[info.asset_id] = (info, manifest)
                if info.effective_private:
                    self._private.add(info.source_id)

    def forget(self, asset_id):
        """Drop a copy that was deleted (``deletion_model_kinds``) from what this
        service lists and reuses; its files are already gone."""
        with self._lock:
            self._owned.pop(asset_id, None)
            for source_id, (info, _) in list(self._assets.items()):
                if info.asset_id == asset_id:
                    del self._assets[source_id]

    def _asset_metadata(self, asset_id):
        if not isinstance(asset_id, str) or not __import__('re').fullmatch(r'asset_[0-9a-f]{32}', asset_id):
            raise ValueError('Invalid owned asset ID')
        with HeldDirectory(self.data_dir / 'gpt2-assets' / asset_id) as folder:
            raw = read_metadata(folder, 'receipt.json', 65536)
        manifest = strict_json(raw)
        if not isinstance(manifest, dict) or set(manifest) != {'info','files','execution','operation_id','request_digest'}:
            raise ValueError('Owned asset metadata differs')
        info = c.AssetInfo.model_validate(manifest['info'])
        if info.asset_id != asset_id:
            raise ValueError('Owned asset identity differs')
        revision = info.revision
        identity = {**manifest, 'info':{**manifest['info'], 'revision':'0'*64}}
        if digest(identity) != revision:
            raise ValueError('Owned asset receipt changed')
        records = [c.FileRecord.model_validate(item) for item in manifest['files']]
        if sum(item.bytes for item in records) != info.bundle_bytes:
            raise ValueError('Owned asset length differs')
        return info, manifest

    def asset_view(self, info, confirm_private=False):
        """Return current readiness without changing immutable historical lineage."""
        original, manifest = self._asset_metadata(info.asset_id)
        if original.revision != info.revision or original.source_id != info.source_id:
            raise ValueError('Owned asset response identity differs')
        self._authorise(self.access(original.source_id, 'admit'), confirm_private, 'admit')
        execution = manifest['execution']
        ready = (original.available and execution.get('policy_revision') == self.policy_revision
                 and isinstance(self.executor, GuardedExecutor) and self.executor.catalogue_ready(execution))
        if original.available and not ready:
            return original.model_copy(update={'available':False, 'reasons':[
                c.Reason(code='activation_unavailable', message='The saved asset is retained, but its current product approval or execution dependencies are unavailable.')]})
        return original

    def admit_asset(self, request: c.AdmissionRequest, *, lease, check_stop):
        if lease is None:
            raise ValueError('Shared scheduler lease is unavailable')
        lease.assert_active()
        if self.executor is None:
            raise ValueError('Guarded preflight and trusted activation are unavailable')
        with self._lock:
            access = self.access(request.source_id, 'admit')
            source = self._authorise(access, request.confirm_private, 'admit')
            for info, manifest in self._owned.values():
                if manifest['operation_id'] == request.operation_id:
                    if manifest['request_digest'] != digest(request.model_dump()):
                        raise ValueError('Conflicting operation retry')
                    with self.open_asset(info.asset_id, info.revision, request.confirm_private):
                        return self.asset_view(info, request.confirm_private)
            self._prune()
            scan = self._scans.get(request.scan_id)
            if scan is None or scan.receipt.source_id != request.source_id or scan.receipt.source_revision != request.expected_source_revision:
                raise ValueError('Unknown or expired server scan; scan again')
            if (scan.receipt.config_revision != access.config_revision
                or scan.receipt.permission_revision != access.permission_revision
                or scan.receipt.effective_private != access.effective_private):
                raise ValueError('Source configuration or permission changed; scan again')
            execution = None
            def checked():
                check_stop(); lease.assert_active()
                if isinstance(self.executor, GuardedExecutor) and not self.executor.production_lease(lease):
                    raise ValueError('Production scheduler lease is no longer held')
                if scan.receipt.policy_revision != self.policy_revision:
                    raise ProductRefusal('policy_changed')
                if isinstance(self.executor, GuardedExecutor) and self.executor.trusted_policy_revision() != scan.receipt.policy_revision:
                    raise ProductRefusal('policy_changed')
                if execution is not None:
                    if execution.get('policy_revision') != scan.receipt.policy_revision:
                        raise ProductRefusal('policy_changed')
                    if isinstance(self.executor, GuardedExecutor) and not self.executor.catalogue_ready(execution):
                        raise ProductRefusal('activation_unavailable')
                self._authorise(access, request.confirm_private, 'admit')
            checked()
            scan.handles.started = time.monotonic()
            scan.handles.recheck(checked)
            for record in scan.receipt.files:
                if scan.handles.hash_file(record.name, checked) != record.sha256:
                    raise ValueError('Source content changed')
            root = self.data_dir / 'gpt2-assets'
            self.data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            with HeldDirectory(self.data_dir) as data:
                try:
                    os.mkdir('gpt2-assets', 0o700, dir_fd=data.fd)
                except FileExistsError:
                    pass
                data.recheck()
            with HeldDirectory(root) as folder:
                stage = '.stage_' + uuid4().hex
                asset_id = 'asset_' + uuid4().hex
                os.mkdir(stage, 0o700, dir_fd=folder.fd)
                stage_node = os.stat(stage, dir_fd=folder.fd, follow_symlinks=False)
                published = False
                try:
                    with HeldDirectory(root / stage) as staged:
                        os.mkdir('base', 0o700, dir_fd=staged.fd)
                        scan.handles.copy_to(root / stage / 'base', checked)
                        with ProductAssetReceipt(root / stage / 'base', checked, scan.receipt.files) as owned:
                            execution = self.executor(owned, job_parent=self.data_dir / 'gpt2-work' / request.operation_id, lease=lease, check_stop=checked)
                            owned.recheck(checked)
                        # No successful child message alone authorises publication.
                        # GuardedExecutor returns only after a clean confirmed reap.
                        scan.handles.started = time.monotonic()
                        scan.handles.recheck(checked)
                        for record in scan.receipt.files:
                            if scan.handles.hash_file(record.name, checked) != record.sha256:
                                raise ValueError('Original source changed before publication')
                        ready = (isinstance(self.executor, GuardedExecutor)
                                 and self.executor.production_lease(lease)
                                 and execution['available'] is True)
                        info = c.AssetInfo(asset_id=asset_id, revision='0'*64, source_id=source.id,
                            family='gpt2', shape_class=execution['shape_class'], parameter_count=execution['parameter_count'],
                            activation_mode=self.executor.activation_mode if isinstance(self.executor,GuardedExecutor) else 'review_approved',
                            weight_bytes=next(f.bytes for f in scan.receipt.files if f.name=='model.safetensors'),
                            bundle_bytes=scan.receipt.bundle_bytes, tokeniser_revision=execution['tokeniser_revision'],
                            context_limit=execution['context_limit'], policy_version=c.POLICY_VERSION,
                            runtime_revision=execution['runtime_revision'], guard_revision=execution['guard_revision'],
                            source_revision=scan.receipt.source_revision, effective_private=access.effective_private,
                            provenance_status='operator_declared' if source.provenance else 'unknown', licence_text=source.licence,
                            reasons=[] if ready else [c.Reason(code='unavailable',message='Production activation is unavailable.')],
                            available=ready)
                        manifest = dict(info=info.model_dump(), files=[f.model_dump() for f in scan.receipt.files],
                                        execution=execution, operation_id=request.operation_id, request_digest=digest(request.model_dump()))
                        info = info.model_copy(update={'revision':digest(manifest)})
                        manifest['info'] = info.model_dump()
                        write_metadata(staged, 'receipt.json', manifest)
                        checked(); staged.recheck(); folder.recheck(); scan.handles.recheck(checked)
                        rename_exclusive(folder.fd, stage, asset_id)
                        os.fsync(folder.fd)
                        published = True
                    # Staged handles deliberately cease to represent a named path
                    # after the exclusive rename; reopen the published identity.
                    actual, final_manifest = self._asset_metadata(asset_id)
                    if actual != info:
                        raise ValueError('Published asset receipt differs')
                    self._assets[source.id] = (info, final_manifest)
                    self._owned[info.asset_id] = (info, final_manifest)
                    if info.effective_private:
                        self._private.add(source.id)
                    return self.asset_view(info, request.confirm_private)
                finally:
                    if not published:
                        cleanup_stage(folder, stage, stage_node)

    @contextmanager
    def open_asset(self, asset_id, revision, consent):
        info, manifest = self._asset_metadata(asset_id)
        permission = self.permission(info.source_id)
        sources, configuration_revision = self._config()
        configured_private = info.source_id in sources and sources[info.source_id].private
        if not permission.authorised or ((info.effective_private or configured_private or permission.effective_private) and not consent):
            raise PermissionError('Private owned evidence needs current access and acknowledgement')
        if info.revision != revision:
            raise ValueError('Owned asset revision differs')
        def check():
            current = self.permission(info.source_id)
            if self._config()[1] != configuration_revision:
                raise PermissionError('Owned evidence source configuration changed')
            if current != permission or not current.authorised:
                raise PermissionError('Owned evidence access changed')
            current_info, _ = self._asset_metadata(asset_id)
            if current_info != info:
                raise ValueError('Owned asset metadata changed')
        with ProductAssetReceipt(self.data_dir / 'gpt2-assets' / asset_id / 'base', check,
                                 [c.FileRecord.model_validate(f) for f in manifest['files']]) as receipt:
            receipt.authority = AssetPreparationAuthority(info.asset_id, info.revision, manifest['execution']['preflight']['base_digest'])
            original = receipt.recheck
            def recheck(stop):
                check(); original(stop)
            receipt.recheck = recheck
            yield receipt
            receipt.recheck(lambda: None)

    def close(self):
        with self._lock:
            for scan in self._scans.values():
                scan.handles.close()
            self._scans.clear()


def read_metadata(folder, name, limit):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder.fd)
    try:
        node = os.fstat(fd)
        if not stat.S_ISREG(node.st_mode) or node.st_nlink != 1 or node.st_size > limit:
            raise ValueError('Metadata file bound')
        raw = os.read(fd, limit + 1)
        if len(raw) > limit or stamp(os.fstat(fd)) != stamp(node) or stamp(os.stat(name, dir_fd=folder.fd, follow_symlinks=False)) != stamp(node):
            raise ValueError('Metadata changed')
        folder.recheck()
        return raw
    finally:
        os.close(fd)


def write_metadata(folder, name, value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if len(raw) > 65536:
        raise ValueError('Owned metadata bound')
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o400, dir_fd=folder.fd)
    try:
        view = memoryview(raw)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
        folder.recheck()
        os.fsync(folder.fd)
    finally:
        os.close(fd)


def rename_exclusive(fd, old, new):
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == 'darwin':
        operation, flag = getattr(libc, 'renameatx_np', None), 4
    elif sys.platform.startswith('linux'):
        operation, flag = getattr(libc, 'renameat2', None), 1
    else:
        operation, flag = None, 0
    if operation is None:
        raise ValueError('Exclusive publication is unavailable')
    if operation(fd, os.fsencode(old), fd, os.fsencode(new), flag):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def cleanup_stage(parent, name, original):
    """Remove only this created directory, by held parent; never source paths."""
    try:
        current = os.stat(name, dir_fd=parent.fd, follow_symlinks=False)
        if (current.st_dev, current.st_ino) != (original.st_dev, original.st_ino):
            return
        import shutil
        if not shutil.rmtree.avoids_symlink_attacks:
            return
        shutil.rmtree(name, dir_fd=parent.fd)
    except FileNotFoundError:
        pass


class CleanupUnconfirmed(RuntimeError):
    """Carry the actual worker to its scheduler owner until cleanup settles."""
    def __init__(self, worker):
        super().__init__('Product worker cleanup is unconfirmed; ownership must be retained')
        self.worker = worker


def worker_unsettled(worker):
    state = getattr(worker, '_constructor_custody', None)
    if state is not None and (state.allocation_pending or state.uncertain_launch()):return True
    with getattr(worker, '_lifecycle_lock', nullcontext()):
        process = getattr(worker, 'process', None)
        try:
            alive = process is not None and process.poll() is None
        except BaseException:
            return True
        watchdog = getattr(worker, '_watchdog_thread', None)
        return alive or getattr(worker, 'lock_fd', None) is not None or (watchdog is not None and watchdog.is_alive())


def cleanup_owned(worker):
    """Release descriptors only after execution and durable owner proof settle."""
    failure = None
    if worker_unsettled(worker):
        try:
            worker.abort()
        except BaseException as error:
            if worker_unsettled(worker):
                raise CleanupUnconfirmed(worker) from error
            failure = error
        if worker_unsettled(worker):
            raise CleanupUnconfirmed(worker)
    state = getattr(worker, '_constructor_custody', None)
    if state is not None:
        try:state.publish_terminal()
        except BaseException as error:raise CleanupUnconfirmed(worker) from error
    anchor = getattr(worker, '_job_anchor', None)
    if anchor is not None:
        anchor.close()
    if failure is not None:raise failure


def construct_owned(worker_type, *args, runtime_authority=None, **kwargs):
    """Take custody before __init__, including constructors that cannot return."""
    worker = worker_type.__new__(worker_type)
    constructing = [True]
    state = None
    if runtime_authority is not None:
        from .gpt2_constructor import ConstructorState
        state = ConstructorState(worker, runtime_authority, kwargs['lease'], kwargs['job_parent'])
        worker._constructor_custody = state
    kwargs['lease'].register_owner(worker, state.settled if state is not None else lambda: not constructing[0] and not worker_unsettled(worker))
    try:
        try:
            if state is not None:state.claim_owner()
            worker_type.__init__(worker, *args, **kwargs)
        finally:
            constructing[0] = False
            if state is not None:state.constructing = False
    except BaseException:
        cleanup_owned(worker)
        raise
    return worker


class GuardedExecutor:
    """Production execution requires an installed digest-bound review approval.

    Installing this object grants no source permission. The app still supplies
    the shared worker's live lease and the custody service's cancellation check.
    """
    def __init__(self, *, approval_file=None, production_lease_verifier=None, acceptance=None):
        self.root = Path(__file__).resolve().parents[3]
        from .gpt2_activation import IsolatedAcceptance
        if acceptance is not None and (type(acceptance) is not IsolatedAcceptance or approval_file is not None):
            raise ValueError('Isolated acceptance needs its own startup authority')
        self.acceptance = acceptance
        self.approval_file = Path(approval_file) if approval_file else None
        self.production_lease_verifier = production_lease_verifier

    def trusted_policy_revision(self):
        with HeldDirectory(self.root / 'runtime/gpt2_product') as folder:
            return hashlib.sha256(read_metadata(folder, 'policy.json', 65536)).hexdigest()

    def production_lease(self, lease):
        if self.production_lease_verifier is None or lease is None:
            return False
        lease.assert_active()
        return self.production_lease_verifier(lease) is True

    def catalogue_ready(self, execution):
        """Read only bounded installation metadata; never open model contents."""
        try:
            if self.production_lease_verifier is None:
                return False
            raw, _ = self._approval()
            if execution.get('activation_mode','review_approved')!=self.activation_mode:return False
            with HeldDirectory(self.root / 'runtime/gpt2_product') as folder:
                lock = strict_json(read_metadata(folder, 'source-hashes.json', 65536))
                policy = read_metadata(folder, 'policy.json', 65536)
            if not isinstance(lock, dict) or not lock or digest(lock) != execution['worker_source_revision']:
                return False
            for relative, expected in lock.items():
                if not isinstance(relative, str) or Path(relative).is_absolute() or '..' in Path(relative).parts:
                    return False
                path = self.root / relative
                with HeldDirectory(path.parent) as folder:
                    content = read_metadata(folder, path.name, 1024 * 1024)
                if hashlib.sha256(content).hexdigest() != expected:
                    return False
            if hashlib.sha256(policy).hexdigest() != execution['policy_revision']:
                return False
            return self.authority_matches(raw, shape_class=execution['shape_class'],
                policy_sha256=execution['policy_revision'], worker_source_revision=execution['worker_source_revision'],
                runtime_revision=execution['runtime_revision'], guard_policy_revision=execution['guard_revision'])
        except (OSError, ValueError, KeyError, TypeError):
            return False

    @property
    def activation_mode(self):
        return 'isolated_acceptance' if self.acceptance is not None else 'review_approved'

    def authority_matches(self, raw, **identity):
        if self.acceptance is None:
            return c.approval_matches(raw, **identity)
        from .gpt2_activation import matches_authority
        return matches_authority(self.acceptance, raw, **identity)

    def _approval(self):
        if self.acceptance is not None:
            from .gpt2_activation import execution_authority
            from .gpt2_runtime import _snapshot
            self.acceptance.recheck()
            _, identity = _snapshot(self, lambda: None)
            return execution_authority(self.acceptance, identity)
        if self.approval_file is None:
            raise ProductRefusal('activation_unavailable')
        with HeldDirectory(self.approval_file.parent) as parent:
            node = os.stat(self.approval_file.name, dir_fd=parent.fd, follow_symlinks=False)
            if node.st_uid != os.getuid() or node.st_mode & 0o022:
                raise ValueError('Untrusted product approval')
            raw = read_metadata(parent, self.approval_file.name, 16384)
        return raw, c.ApprovalReceipt.model_validate(strict_json(raw))

    def __call__(self, receipt, *, job_parent, lease, check_stop):
        raw, approval = self._approval()
        if lease is None:
            raise ValueError('Shared scheduler lease is unavailable')
        lease.assert_active()
        if not self.production_lease(lease):
            raise ValueError('Production scheduler lease is unavailable')
        caller_check_stop = check_stop
        def check_stop():
            caller_check_stop()
            if not self.production_lease(lease):
                raise ValueError('Production scheduler lease is no longer held')
        from .gpt2_runtime import checked_admission_runtime
        runtime = checked_admission_runtime(self, lease, check_stop=check_stop)
        identities = runtime.execution_identity
        source_revision = identities['source_revision']
        policy_revision = identities['policy_revision']
        runtime_revision = identities['runtime_revision']
        guard_revision = identities['guard_revision']
        if runtime.approval_revision != hashlib.sha256(raw).hexdigest():
            raise ValueError('Execution approval changed')
        worker = construct_owned(runtime.ProductWorker, receipt, runtime_authority=runtime, job_parent=job_parent, lease=lease, check_stop=check_stop)
        try:
            if worker.probe.get('guard') != {'outside_read_refused':True, 'outside_write_refused':True, 'network_refused':True}:
                raise ValueError('Guard probe did not confirm every fence')
            structure = worker.command('inspect', {})
            if structure.get('error') == {'code':'unsupported_bundle'}:
                raise ProductRefusal('unsupported_bundle')
            if not runtime.approves_shape(structure['shape_class']):
                raise ProductRefusal('activation_unavailable')
            measured = worker.command('preflight', {})
            if measured.get('error') == {'code':'preflight_failed'}:
                raise ProductRefusal('preflight_failed')
            weights_sha = next(f.sha256 for f in receipt.records if f.name == 'model.safetensors')
            if (measured['base_digest'] != structure['base_digest'] or measured['loaded_weights_sha256'] != weights_sha
                or measured['parameter_count'] != structure['parameter_count'] or measured['dtype'] != 'float32'
                or measured['device'] != 'cpu' or measured['updates'] != 0
                or measured['finite_logits'] is not True or measured['finite_loss'] is not True):
                raise ValueError('Exact-base finite preflight receipt differs')
            worker.close()
            if worker_unsettled(worker) or not worker.closed or worker.process.returncode != 0 or worker._failure is not None:
                raise ValueError('Clean child exit is unconfirmed')
            check_stop(); lease.assert_active(); receipt.recheck(check_stop)
            runtime.recheck()
            return {'shape_class':structure['shape_class'], 'parameter_count':structure['parameter_count'],
                    'tokeniser_revision':structure['tokeniser_revision'], 'context_limit':structure['context_limit'],
                    'runtime_revision':runtime_revision, 'guard_revision':guard_revision,
                    'worker_source_revision':source_revision, 'policy_revision':policy_revision,
                    'approval_revision':hashlib.sha256(raw).hexdigest(), 'preflight':measured,
                    'guard_profile_revision':worker.profile_revision, 'guard_probe':worker.probe['guard'],
                    'peak_sampled_rss_bytes':worker._rss_peak, 'sample_interval_ms':125,
                    'child_exit_confirmed':True, 'return_code':0,
                    'activation_mode':self.activation_mode, 'available':True}
        finally:
            cleanup_owned(worker)
