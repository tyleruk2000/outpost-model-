"""App-owned historical eligibility. Only explicit checks invoke native tools."""
from __future__ import annotations

import threading
import uuid
from pathlib import Path
from modellab.errors import LabError
from . import chat_lesson_contract as c
from .chat_assets import read_receipt


def unavailable(message='Check the training device explicitly in this app session.'):
    return LabError('chat_device_unavailable', message, status=409)


class DeviceRegistry:
    """At most one historical receipt per supported device and one active check.

    Both injected callables are trusted application wiring, never request values.
    The dependency reader authenticates the installed helper, numerical history,
    runtime and assets without executing a subprocess.
    """
    def __init__(self, data_dir: Path, *, helper=None, dependencies=None, worker_factory=None, worker_release=None):
        self.data_dir = data_dir
        self.helper = helper
        self.dependencies = dependencies
        self.worker_factory = worker_factory
        self.worker_release = worker_release
        self.app_instance_revision = c.digest(uuid.uuid4().hex)
        self._records = {}
        self._lock = threading.RLock()
        self._active = False
        self._idle = threading.Event()
        self._idle.set()
        self._closed = threading.Event()

    @property
    def busy(self):
        with self._lock:
            return self._active

    def _stop(self):
        if self._closed.is_set():
            raise InterruptedError('Device check cancelled')

    def _current(self, device):
        self._stop()
        if device not in ('cpu', 'mps') or self.helper is None or self.dependencies is None:
            raise unavailable()
        receipt = read_receipt(self.data_dir)
        receipt.recheck(self._stop)
        try:
            binding = self.dependencies(receipt, device)
        except (OSError, ValueError, RuntimeError) as error:
            raise unavailable('The current installed dependencies could not be verified.') from error
        if not isinstance(binding, dict):
            raise unavailable('The checked dependency binding is unavailable.')
        for name in ('source_revision', 'probe_revision', 'numerical_history_revision',
                     'runtime_revision', 'guard_policy_revision', 'asset_revision'):
            if not isinstance(binding.get(name), str) or len(binding[name]) != 64:
                raise unavailable('The checked dependency binding is incomplete.')
        return receipt, binding

    def check(self, request: c.DeviceCheckRequest):
        with self._lock:
            if self._active:
                raise LabError('chat_device_busy', 'A training device check is already running.', status=409)
            self._records.pop(request.device, None)
            self._active = True
            self._idle.clear()
        owned = []
        def factory(*args, **kwargs):
            child = self.worker_factory(*args, **kwargs)
            owned.append(child)
            return child
        try:
            receipt, before = self._current(request.device)
            if request.asset_revision != receipt.asset_revision:
                raise unavailable('The selected model receipt changed.')
            options = {'job_parent': self.data_dir / 'chat-tuning-jobs'}
            if self.worker_factory is not None:
                options['worker_factory'] = factory
            result = self.helper(receipt, request.device, self.app_instance_revision, self._stop, **options)
            if not isinstance(result, c.DeviceCheck):
                raise unavailable('The helper returned no verified device check.')
            _, after = self._current(request.device)
            if before != after or result.device != request.device or result.app_instance_revision != self.app_instance_revision:
                raise unavailable('The checked dependencies or app instance changed.')
            for name in ('source_revision', 'probe_revision', 'numerical_history_revision',
                         'runtime_revision', 'guard_policy_revision', 'asset_revision'):
                if getattr(result, name) != after[name]:
                    raise unavailable('The device result does not match the installed checked dependencies.')
            self._stop()
            with self._lock:
                self._stop()
                self._records[request.device] = (result, after)
            return result
        except (OSError, ValueError, RuntimeError) as error:
            raise unavailable('The current device check could not be verified. Check the installed tools and local model files.') from error
        finally:
            try:
                if self.worker_release is not None:
                    for child in owned:
                        self.worker_release(child)
            finally:
                with self._lock:
                    self._active = False
                    self._idle.set()

    def require(self, device):
        with self._lock:
            record = self._records.get(device)
        try:
            _, current = self._current(device)
            if record is None or record[1] != current:
                raise unavailable()
            return record[0]
        except BaseException:
            with self._lock:
                self._records.pop(device, None)
            raise

    def snapshot(self):
        """One passive dependency read per device, shared by tools and check status."""
        result = []
        tools_ready = False
        for device in ('cpu', 'mps'):
            check = None
            try:
                _, current = self._current(device)
                tools_ready = True
                with self._lock:
                    record = self._records.get(device)
                    if record is not None and record[1] == current:
                        check = record[0]
                    else:
                        self._records.pop(device, None)
            except (LabError, OSError, ValueError, RuntimeError):
                with self._lock:
                    self._records.pop(device, None)
            if check is None:
                result.append(c.DeviceStatus(device=device, status='unavailable',
                    reason='The current device and dependencies have not been verified in this app session.',
                    resource_scope='Sampled process memory is not a hard allocation bound.'))
            else:
                result.append(c.DeviceStatus(device=device, status='ready', reason='Checked eligibility to queue; each run needs fresh live admission.',
                    resource_scope='Sampled process memory is not a hard allocation bound.', check=check,
                    evidence_revision=check.evidence_revision, runtime_revision=check.runtime_revision,
                    guard_revision=check.profile_revision))
        return tools_ready, tuple(result)

    def statuses(self):
        return self.snapshot()[1]

    def close(self, timeout=5.0):
        self._closed.set()
        with self._lock:
            self._records.clear()
        if not self._idle.wait(max(0, timeout)):
            raise LabError("chat_device_busy", "The device check has not confirmed child exit yet.", status=409)
