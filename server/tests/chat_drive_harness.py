"""Drive the chat lesson's run loop (tuning/chat_run.drive) with a stand-in native child.

No model, subprocess or sandbox: the stand-in answers the fixed child's commands with
structurally valid checkpoint files (zero tensors, the real Qwen adapter shapes) so the
real publication, saved-file reader, run store and history rewind all run. What it
proves is the parent's sequence of commands, events and published files, not numbers.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace

from modellab.tuning import chat_lesson_contract as c

FIXTURES = Path(__file__).parent / 'fixtures'
SOURCE = '5' * 64  # stands in for the chat_tuning lock identity, so no lock is read


def opened():
    return json.loads((FIXTURES / 'chat_tuning_native_open.json').read_text())


def preparation():
    return c.Preparation.model_validate(json.loads((FIXTURES / 'chat_tuning_accepted_preparation.json').read_text()))


def checkpoint_bytes(step, identity, evidence):
    """One bounded safetensors container laid out as the fixed child writes it."""
    shapes = opened()['adapter_inventory']['named_shapes']
    manifest = dict(version=1, worker_revision=SOURCE, step=step, next_cursor=step,
                    identity=identity, named_shapes=shapes, evidence=evidence)
    tensors = {'rng.cpu': ('U8', [5056])}
    for name, shape in shapes.items():
        tensors['adapter.' + name] = ('F32', shape)
        if step:
            tensors[f'adam.step.{name}'] = ('F32', [])
            tensors[f'adam.exp_avg.{name}'] = ('F32', shape)
            tensors[f'adam.exp_avg_sq.{name}'] = ('F32', shape)
    header = {'__metadata__': {'manifest': json.dumps(manifest, sort_keys=True, separators=(',', ':'))}}
    cursor = 0
    for name, (dtype, shape) in tensors.items():
        length = 1
        for n in shape:
            length *= n
        length *= 1 if dtype == 'U8' else 4
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[cursor, cursor + length])
        cursor += length
    raw = json.dumps(header, sort_keys=True, separators=(',', ':')).encode()
    return len(raw).to_bytes(8, 'little') + raw + bytes(cursor), manifest


class Native:
    """Answers the fixed child's commands; `hooks[(command, step)]` runs after a reply."""

    def __init__(self, job, check_stop, *, restore_file=None, hooks=None, inputs=None, manifests=None, measured=False):
        self.measured = measured
        self.job = Path(job)
        (self.job / 'output').mkdir(parents=True, exist_ok=True)
        self.check_stop = check_stop
        self.receipt = SimpleNamespace(recheck=lambda *_: None)
        self.source_revision = SOURCE
        self.closed = False
        self.step = 0
        self.last = None
        self.log = []
        self.hooks = hooks or {}
        self.inputs = inputs
        self.manifests = manifests if manifests is not None else {}
        self.restore_file = restore_file

    def command(self, command, payload):
        self.check_stop()  # as the real supervisor does: a forced end refuses the command
        self.log.append([command, payload])
        identity = self.inputs.identity.model_dump(mode='json')
        if command == 'prepare':
            reply = self.inputs.preparation.model_dump(mode='json')
        elif command == 'open':
            reply = opened()
        elif command == 'probe':
            reply = {'network_errno': 1, 'outside_read_errno': 1, 'outside_write_errno': 1}
        elif command == 'update':
            self.step += 1
            self.last = {'step': self.step, 'loss': round(2.0 - self.step / 16, 6)}
            if self.measured:
                # Every scored label at even odds: a reader can check these without a model.
                row = self.inputs.preparation.rows[(self.step - 1) % 4]
                self.last = {'step': self.step, 'loss': math.log(2), 'targets': [
                    dict(target_position=j, predicted_by=j - 1, token_id=label, probability=0.5, nll=math.log(2))
                    for j, label in enumerate(row.labels) if label != -100]}
            reply = dict(self.last)
        elif command == 'save':
            data, manifest = checkpoint_bytes(self.step, identity, self.last)
            path = self.job / 'output' / f'step-{self.step}.safetensors'
            with path.open('xb') as out:  # the child never replaces a save
                out.write(data)
            self.manifests[self.step] = manifest
            reply = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), manifest=manifest,
                         resources=dict(child_rss_bytes=1000 + self.step, mps_driver_bytes=None, mps_active_bytes=None,
                                        elapsed_seconds=float(self.step), sample_interval_ms=125, device='cpu'))
        elif command == 'restore':
            self.step = payload['step']
            self.last = self.manifests[self.step]['evidence']
            reply = {'sha256': payload['sha256'], 'manifest': self.manifests[self.step]}
        elif command == 'close':
            reply = {}
        else:
            raise AssertionError(command)
        hook = self.hooks.get((command, self.step))
        if hook is not None:
            hook()
        return reply

    def close(self):
        self.closed = True


class Lesson:
    """A run store, a stand-in service and the context the training worker would give."""

    def __init__(self, tmp_path, monkeypatch):
        from modellab.training.runs import RunStore
        from modellab.tuning import chat_run, chat_saved, chat_comparison
        from modellab.tuning.chat_run import make_inputs, MARKER
        self.tmp = Path(tmp_path)
        self.inputs = make_inputs(preparation(), 'cpu')
        self.store = RunStore(self.tmp)
        self.run = self.store.create('chat_tuning', dict(steps=12, device='cpu', checkpoint_location_id='local',
                                                         **{MARKER: self.inputs.recorded()}))
        self.compared = []
        self.manifests = {}
        monkeypatch.setattr(chat_run, 'read_preparation', lambda *_: self.inputs.preparation)
        monkeypatch.setattr(chat_run, 'read_receipt', lambda *_: SimpleNamespace(recheck=lambda *_: None))
        monkeypatch.setattr(chat_run, '_live_admission', lambda *_: None)
        monkeypatch.setattr(chat_saved, 'checked_sources', lambda: SOURCE)
        monkeypatch.setattr(chat_comparison, 'finish_comparison',
                            lambda ctx, receipt, saved, training: self.compared.append(
                                [saved.manifest['step'], saved.revision]))
        self.natives = []

    def drive(self, *, hooks=None, stop_at_start=False, resume_step=None, measured=False):
        """Run drive once; returns the stand-in child.

        `hooks[(command, step)](stop, forced)` runs after the child answers that command at
        that step: `stop.set()` is the person pressing Stop, `forced.set()` the lab forcing
        the child to end. `measured` gives each update target odds a reader can check."""
        from modellab.tuning.chat_run import drive
        stop = threading.Event()
        if stop_at_start:
            stop.set()
        forced = threading.Event()
        lesson = self

        class Service:
            data_dir = lesson.tmp
            _closed = threading.Event()
            devices = SimpleNamespace(require=lambda _: None)

            def allocate_native(self, receipt, check_stop, *, job_parent, restore_file=None):
                native = Native(lesson.tmp / f'job-{len(lesson.natives)}', check_stop, restore_file=restore_file,
                                hooks={key: (lambda f=f: f(stop, forced)) for key, f in (hooks or {}).items()},
                                inputs=lesson.inputs, manifests=lesson.manifests, measured=measured)
                lesson.natives.append(native)
                return native

            def reap_native(self, native):
                native.closed = True

        run = self.store.get(self.run.id, measure=False)
        ctx = SimpleNamespace(
            store=self.store, run=run, chat_service=Service(), chat_inputs=self.inputs,
            resume_step=resume_step, _chat_force_stop=forced, pause_health=None,
            should_stop=stop.is_set, wait_if_paused=lambda: None,
            report=lambda row: self.store.append_metric(self.run.id, row))
        self.service = ctx.chat_service
        drive(ctx)
        return self.natives[-1] if self.natives else None

    def record(self):
        """Everything a run leaves behind, as plain values: files, events and the comparison call."""
        root = self.store.root / self.run.id
        files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in sorted((root / 'checkpoints').iterdir())} if (root / 'checkpoints').is_dir() else {}
        opened_file = root / 'chat-open.json'
        observation = json.loads(opened_file.read_bytes()) if opened_file.exists() else None
        if observation is not None:
            observation.pop('observation_revision')  # a digest over the run id, which differs per store
        return copy.deepcopy({
            'commands': [native.log for native in self.natives],
            'metrics': self.store.read_metrics(self.run.id),
            'checkpoints': files,
            'chat_open': observation,
            'compared': self.compared,
        })
