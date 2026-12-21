"""Server-owned authored inputs and native execution inside the shared run slot."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import threading
import time
from modellab.downloads.safefs import CompletedFile, Folder
from modellab.errors import LabError
from . import chat_lesson_contract as c
from .chat_admission import DeviceRegistry, unavailable
from .chat_assets import read_receipt, read_preparation, _validate_preparation
from .chat_process import NativeWorker, step_evidence

MARKER = 'chat_tuning_inputs'
JOBS = 'chat-tuning-jobs'


@dataclass(frozen=True)
class ChatInputs:
    identity: c.RunIdentity
    preparation: c.Preparation

    def recorded(self):
        return {'identity': self.identity.model_dump(mode='json'),
                'preparation': self.preparation.model_dump(mode='json')}


def recorded_inputs(config):
    try:
        raw = config[MARKER]
        if set(raw) != {'identity', 'preparation'}:
            raise ValueError('typed input fields')
        identity = c.RunIdentity.model_validate(raw['identity'])
        preparation = c.Preparation.model_validate(raw['preparation'])
        _validate_preparation(preparation)
        if (identity.preparation_revision != preparation.preparation_revision
                or identity.guard_revision != c.GUARD_POLICY_SHA256
                or config != {'steps': 12, 'device': identity.device, 'checkpoint_location_id': 'local', MARKER: raw}):
            raise ValueError('fixed run settings')
        return ChatInputs(identity, preparation)
    except (ValueError, TypeError, KeyError):
        raise LabError('chat_inputs', 'The saved authored preparation or recipe changed.', status=409) from None


def make_inputs(preparation, device):
    _validate_preparation(preparation)
    return ChatInputs(c.RunIdentity(asset_revision=preparation.asset_revision,
        preparation_revision=preparation.preparation_revision, fixture_revision=c.FIXTURE_SHA256,
        rubric_revision=c.RUBRIC_SHA256, tokeniser_revision=preparation.tokeniser_revision,
        template_revision=preparation.template_revision, generation_revision=preparation.generation_revision,
        train_order_revision=c.train_order_revision(), split_revision=c.split_revision(),
        runtime_revision=c.RUNTIME_SHA256, guard_revision=c.GUARD_POLICY_SHA256,
        recipe_revision=c.RECIPE_SHA256, objective='answer-only-unshifted-labels-v1', device=device), preparation)


class ChatRunService:
    """Application lifecycle owner. No construction or passive read opens a model."""
    roots = (JOBS,)

    def __init__(self, data_dir, worker, assets, *, device_helper=None, dependencies=None, native_factory=NativeWorker):
        self.data_dir = Path(data_dir)
        self.worker = worker
        self.assets = assets
        self.devices = DeviceRegistry(self.data_dir, helper=device_helper, dependencies=dependencies,
                                      worker_factory=self.allocate_device, worker_release=self.reap_native)
        self.native_factory = native_factory
        self._active = set()
        self._lock = threading.RLock()
        self._closed = threading.Event()
        worker.chat_runs = self

    @property
    def busy(self):
        with self._lock:
            return self.devices.busy or bool(self._active)

    def setup(self):
        setup = self.assets.setup()
        tools_ready, statuses = self.devices.snapshot()
        if setup.assets.status != 'ready':
            return setup
        return c.Setup(fixture=setup.fixture, assets=setup.assets,
                       training_tools='ready' if tools_ready else 'unavailable',
                       devices=statuses)

    def start(self, request):
        from modellab.training.worker import admit_run, TrainInputs
        def prepare(data_dir, kind, config):
            if self._closed.is_set():
                raise unavailable('The chat training service is closing.')
            self.devices.require(request.device)
            preparation = read_preparation(self.data_dir, request.preparation_revision)
            inputs = make_inputs(preparation, request.device)
            config.update(steps=12, device=request.device, checkpoint_location_id='local',
                          **{MARKER: inputs.recorded()})
            return TrainInputs(None, None, None, chat=inputs)
        return admit_run(self.worker, 'chat_tuning', {}, prepare=prepare)

    def close(self, timeout=5.0):
        self._closed.set()
        began = time.monotonic()
        self.devices.close(timeout)
        while self.busy and time.monotonic()-began < timeout:
            time.sleep(0.01)
        if self.busy:
            raise LabError('chat_run_busy', 'The native worker or checkpoint writer has not relinquished ownership.', status=409)

    def allocate_native(self, receipt, check_stop, **options):
        """Own an actual child reference even across a constructor failure."""
        return self._allocate_worker(self.native_factory, receipt, check_stop, **options)

    def allocate_device(self, receipt, device, check_stop=lambda:None, *, job_parent=None):
        from .chat_device_probe import DeviceProbe
        return self._allocate_worker(DeviceProbe, receipt, device, check_stop, job_parent=job_parent)

    def allocate_evaluation(self, receipt, identity, saved, arm, check_stop=lambda:None, *, job_parent=None):
        from .chat_evaluation import EvaluationWorker
        return self._allocate_worker(EvaluationWorker, receipt, identity, saved, arm, check_stop, job_parent=job_parent)

    def _allocate_worker(self, factory, *args, **options):
        native = None
        try:
            if isinstance(factory, type) and issubclass(factory, NativeWorker):
                native = factory.__new__(factory)
                with self._lock:
                    self._active.add(native)
                factory.__init__(native, *args, **options)
            else:
                # Trusted injection seam for non-process test doubles.
                native = factory(*args, **options)
                with self._lock:
                    self._active.add(native)
            return native
        except BaseException:
            if native is not None:
                self.reap_native(native)
            raise

    def reap_native(self, native):
        """Retain custody until child exit, inherited slot and watchdog all settle."""
        from .chat_custody import unsettled
        unowned = (getattr(native, 'process', None) is None
                   and getattr(native, 'lock_fd', None) is None and not hasattr(native, 'job'))
        def settled():
            return (unowned or getattr(native, 'closed', False)) and not unsettled(native)
        while not settled():
            try:
                native.abort()
            except RuntimeError:
                if not settled():
                    time.sleep(0.05)
        with self._lock:
            self._active.discard(native)

    def prepare_authored(self, receipt, check_stop):
        """Identical accepted tokeniser command, in the app's managed job root."""
        def stopped():
            check_stop()
            if self._closed.is_set():
                raise InterruptedError('Preparation cancelled')
        stopped()
        native = self.allocate_native(receipt, stopped, weights=False, job_parent=self.data_dir/JOBS)
        try:
            result = c.Preparation.model_validate(native.command('prepare', {}))
            body = result.model_dump(mode='json'); body.pop('preparation_revision')
            result = c.Preparation.model_validate({**body, 'preparation_revision': c.digest(body)})
            _validate_preparation(result)
            native.close()
            return result
        finally:
            self.reap_native(native)

    def rebind_downloads(self, downloads):
        self.assets.downloads = downloads




def observe_open(run_id, inputs, raw, source_revision):
    if set(raw) != {'inventory', 'frozen_parameters_digest', 'adapter_inventory'}:
        raise unavailable('The native model-open reply has unexpected fields.')
    payload = dict(run_id=run_id, identity=inputs.identity.model_dump(mode='json'),
                   source_revision=source_revision, **raw)
    return c.NativeOpenObservation.model_validate({**payload, 'observation_revision': c.digest(payload)})


def restore_before_rewind(ctx, native, saved, inputs):
    """Restoration and exact rechecks precede the sole destructive history change."""
    from .chat_saved import invalid, latest
    step = saved.manifest['step']
    result = native.command('restore', {'step': step, 'sha256': saved.revision})
    if result.get('sha256') != saved.revision or result.get('manifest') != saved.manifest:
        raise invalid()
    native.check_stop()
    if ctx.should_stop():
        raise InterruptedError('Stopped before history rewind')
    service = getattr(ctx, 'chat_service', None)
    if service is not None:
        service.devices.require(inputs.identity.device)
        if read_preparation(service.data_dir, inputs.preparation.preparation_revision) != inputs.preparation:
            raise invalid()
        native.receipt.recheck(native.check_stop)
    saved.recheck()
    current = ctx.store.get(ctx.run.id, measure=False)
    if recorded_inputs(current.config) != inputs or latest(ctx.store, current) != step:
        raise invalid()
    native.check_stop()
    if ctx.should_stop():
        raise InterruptedError('Stopped before history rewind')
    ctx.store.rewind(ctx.run.id, step)


def _live_admission(service, native, observation, inputs):
    """Bind permission to this actual guarded open and its still-owned child."""
    check = service.devices.require(inputs.identity.device)
    native._check_health()
    if native.source_revision != check.source_revision:
        raise unavailable('The numerical worker source changed after the device check.')
    if (native.process is None or native.process.poll() is not None
            or not native._watchdog_thread.is_alive() or native.closed
            or set(native.probe) != {'network_errno', 'outside_read_errno', 'outside_write_errno'}
            or any(value not in (1, 13) for value in native.probe.values())):
        raise unavailable('The owned worker has no live checked guard boundary.')
    session = c.digest({'pid': native.process.pid, 'created': native.creation_time,
                        'job': str(native.job), 'source': native.source_revision})
    evidence = c.digest({'check': check.evidence_revision, 'open': observation.observation_revision,
                         'session': session, 'profile': native.profile_revision})
    admission = c.DeviceAdmission(system=check.system, machine=check.machine,
        macos_version=check.macos_version, hardware=native.hardware, device=observation.adapter_inventory.device,
        runtime_revision=inputs.identity.runtime_revision, guard_policy_revision=inputs.identity.guard_revision,
        profile_revision=native.profile_revision, session_revision=session, evidence_revision=evidence,
        asset_revision=inputs.identity.asset_revision, native_device_verified=True,
        guard_boundary_verified=True, parent_backstop_verified=True, resource_checks_verified=True)
    c.verify_admission(admission, current_session_revision=session, current_profile_revision=native.profile_revision)
    native.check_stop()
    return admission


def publish(ctx, native, inputs, saved_reply):
    from .chat_saved import read_file, read_saved, invalid
    step = saved_reply['manifest']['step']
    service = getattr(ctx, 'chat_service', None)
    if service is not None:
        service.devices.require(inputs.identity.device)
    native.check_stop()
    native.receipt.recheck(native.check_stop)
    with Folder.anchored(native.job / 'output') as folder:
        handle = CompletedFile.capture(folder, f'step-{step}.safetensors')
    if handle.size != saved_reply['bytes']:
        raise invalid()
    saved = read_file(handle, identity=inputs.identity, step=step, revision=saved_reply['sha256'])
    if saved.manifest != saved_reply['manifest']:
        raise invalid()
    def writer(out):
        digest = hashlib.sha256()
        with saved.handle.open() as stream:
            while block := stream.read(1024 * 1024):
                native.check_stop()
                out.write(block)
                digest.update(block)
        if digest.hexdigest() != saved.revision:
            raise invalid()
        native.receipt.recheck(native.check_stop)
        saved.recheck()
        native.check_stop()
    ctx.store.save_step(ctx.run.id, 'checkpoints', step, writer, exclusive=True)
    # Complete-file authority survives a crash/failure before the event. No overwrite.
    completed = read_saved(ctx.store, ctx.run, step, revision=saved.revision)
    if service is not None:
        service.devices.require(inputs.identity.device)
    native.check_stop()
    native.receipt.recheck(native.check_stop)
    ctx.report({'type':'run.checkpoint', 'run_id':ctx.run.id, 'step':step, 'checkpoint_revision':completed.revision,
                'file_bytes':completed.handle.size, 'format':'safetensors',
                'resources':c.ResourceObservation.model_validate(saved_reply['resources']).model_dump(mode='json')
                if saved_reply.get('resources') is not None else None})


def drive(ctx):
    from .chat_saved import latest, read_saved, invalid
    service = getattr(ctx, 'chat_service', None)
    if service is None or service._closed.is_set():
        raise unavailable('The chat training service is unavailable.')
    inputs = ctx.chat_inputs
    if not isinstance(inputs, ChatInputs) or recorded_inputs(ctx.run.config) != inputs:
        raise unavailable('Typed checked chat inputs are required.')
    native = None
    def forced_stop():
        if service._closed.is_set() or ctx._chat_force_stop.is_set():
            raise InterruptedError('Native execution cancelled')
    try:
        if ctx.should_stop():
            return
        service.devices.require(inputs.identity.device)
        if read_preparation(service.data_dir, inputs.preparation.preparation_revision) != inputs.preparation:
            raise unavailable('The prepared inputs changed while queued.')
        receipt = read_receipt(service.data_dir)
        run = ctx.store.get(ctx.run.id, measure=False)
        if recorded_inputs(run.config) != inputs:
            raise invalid()
        step = latest(ctx.store, run)
        if step != ctx.resume_step or step == 12:
            raise invalid()
        saved = read_saved(ctx.store, run, step) if step is not None else None
        native = service.allocate_native(receipt, forced_stop, job_parent=service.data_dir/JOBS,
                                         restore_file=saved.handle if saved else None)
        prepared = c.Preparation.model_validate(native.command('prepare', {}))
        body = prepared.model_dump(mode='json'); body.pop('preparation_revision')
        prepared = c.Preparation.model_validate({**body, 'preparation_revision': c.digest(body)})
        if prepared != inputs.preparation:
            raise unavailable('The opened tokeniser differs from the admitted preparation.')
        observation = observe_open(run.id, inputs, native.command('open', {'identity':inputs.identity.model_dump(mode='json')}), native.source_revision)
        native.probe = native.command('probe', {})
        _live_admission(service, native, observation, inputs)
        ctx.pause_health = native.check_stop
        if saved:
            restore_before_rewind(ctx, native, saved, inputs)
        else:
            forced_stop()
            if ctx.should_stop():
                return
        # Persist checked observation only after admission; no model work on GET.
        with Folder.anchored(ctx.store.root/run.id) as folder:
            folder.write('chat-open.json', observation.model_dump_json().encode(), durable=True, strict=True)
        if step is None:
            publish(ctx, native, inputs, native.command('save', {}))
            step = 0
        saved_step = step
        while step < 12:
            ctx.wait_if_paused()  # never called by NativeWorker watchdog/check_stop
            forced_stop(); native.check_stop()
            if ctx.should_stop():
                break
            service.devices.require(inputs.identity.device)
            update = native.command('update', {})
            step += 1
            if type(update.get('step')) is not int or update['step'] != step:
                raise invalid()
            if step in c.RECIPE['save_steps']:
                publish(ctx, native, inputs, native.command('save', {}))
                saved_step = step
            ctx.report({'type':'run.step', 'run_id':ctx.run.id, 'step':step, 'loss': update['loss']})
            if ctx.should_stop():
                break
        if step != saved_step:
            # Stopped between scheduled saves: keep the completed updates. The save is
            # published whole and checked, or not at all if the lab forces the child to end.
            publish(ctx, native, inputs, native.command('save', {'stop': True}))
        native.close()
        ctx.pause_health = None
        if step == 12:
            from .chat_comparison import finish_comparison
            final_run = ctx.store.get(ctx.run.id, measure=False, recover_placed=False)
            saved = read_saved(ctx.store, final_run, 12)
            finish_comparison(ctx, receipt, saved, training=native)
    except InterruptedError:
        if not ctx.should_stop() and not service._closed.is_set():
            raise
    finally:
        if native is not None:
            service.reap_native(native)
