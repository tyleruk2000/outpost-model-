"""Run the export's merge, convert and reference steps from the app, one guarded child each.

The steps are the same programs as the commands in docs/export-for-ollama.md
(examples/standard_tools/chat_export/). Pressing a step's button starts one child,
with the examples' Python, under the export guard (chat_export/guard.py):

- the lab's shared model slot is held for the whole step (``auxiliary.job`` with
  kind ``export``), which first checks that every earlier native job recorded
  that its child ended (``chat_ownership.assert_jobs_settled``);
- the export's source lock is checked (``chat_export_sources``) and every other
  check that can fail runs before the job's ``launch.json`` and Popen;
- the child runs under sandbox-exec with the network denied, reading only the
  job folder and the named folders, writing only to the job's ``output/`` and
  ``cache/``, starting only the named programs, and signalling only itself;
- it inherits the shared native lock, has a time and output limit, and Stop
  kills it; teardown sees its exit with ``waitid(WNOWAIT)``, kills its group and
  every descendant seen, and collects it only then. ``supervisor.json`` is
  written only after that, and the "no earlier native job" check refuses a job
  folder without it.

The job folder is ``<data>/chat-export-jobs/export-<32 hex>``. On success the
step's output is moved into the export folder (``chat_export.folder``), and the
job's copies of its inputs and its cache are removed; ``job.json``,
``launch.json``, ``profile.sb`` and ``supervisor.json`` stay. Merging hashes the
lab's Qwen copy against its manifest before and after. Nothing here downloads,
and nothing here touches Ollama: Import stays the explicit previewed button in
``chat_export``.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import os
import shutil
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from modellab.canonical import file_sha256 as _sha256
from modellab.config import REPO_ROOT
from modellab.errors import LabError
from . import chat_export

ACTIONS = ('merge', 'convert', 'reference')
JOBS = 'chat-export-jobs'
EXPORT_DIR = REPO_ROOT / 'examples' / 'standard_tools' / 'chat_export'
EXAMPLES = REPO_ROOT / 'examples' / 'standard_tools'
VENV = EXAMPLES / '.venv'
# The six held-back lesson cases the commands use: fixed token IDs, no private text.
CASES = ('alder-crates', 'hazel-colour', 'rowan-lamps', 'aspen-paraphrase', 'spruce-absent', 'larch-citation')
INPUTS = REPO_ROOT / 'server' / 'modellab' / 'tuning' / 'authored_chat_inputs.json'
POLICY = REPO_ROOT / 'runtime' / 'chat_tuning' / 'policy.json'
MAX_ADAPTER_BYTES = 16 * 2**20
# (seconds, output byte limit, free disk needed) for each step's child.
LIMITS = {'merge': (1200, 6 * 2**30, 7 * 2**30), 'convert': (2000, 4 * 2**30, 5 * 2**30),
          'reference': (1300, 2**30, 2 * 2**30)}
MAX_JOBS = 16
# The export folders a step is writing into now, so a deletion is refused meanwhile.
_registry = threading.Lock()
_writing: set = set()


def is_writing(root, run_id, step) -> bool:
    """Whether a step is writing into that export now."""
    return (root, run_id, step) in _writing


@contextmanager
def no_export(root, run_id, step):
    """Held while the shared deletion removes an export: refused while a step writes into it,
    and no step for it starts until the deletion has finished."""
    with _registry:
        if (root, run_id, step) in _writing:
            raise LabError('deletion_busy', 'An export step is writing into this export now.',
                           'Wait for it to finish or stop it, then preview the deletion again.', status=409)
        yield


@functools.lru_cache(maxsize=None)
def _load(name):
    path = EXPORT_DIR / f'{name}.py'
    spec = importlib.util.spec_from_file_location(f'modellab_chat_export_{name}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Source:
    """One saved step to export: a chat lesson run's step, or an own-examples run's save."""
    root: str
    run_id: str
    step: int

    def folder(self, data_dir) -> Path:
        return chat_export.folder(data_dir, self.run_id, self.step, self.root)


def python():
    """The examples' interpreter, or None when that environment is not set up."""
    found = VENV / 'bin' / 'python'
    return found if found.is_file() else None


def _base_prefix():
    """The folder the examples' environment was made from (pyvenv.cfg ``home``)."""
    try:
        for line in (VENV / 'pyvenv.cfg').read_text().splitlines():
            key, _, value = line.partition('=')
            if key.strip() == 'home':
                return Path(value.strip()).resolve().parent
    except OSError:
        pass
    return None


def _unavailable(code, message, hint=''):
    return LabError(code, message, hint, status=409)


def readiness(data_dir, source: Source, adapter_ready: bool, *, sandbox=True, asset_data_dir=None) -> dict:
    """For each step: whether the app can run it now, and if not, why (in plain words)."""
    current = chat_export.status(data_dir, source.run_id, source.step, source.root)
    tools = current['tools']
    common = None
    if python() is None:
        common = 'The examples’ Python environment is not set up (examples/standard_tools/.venv).'
    elif sandbox and not _load('guard').SANDBOX.is_file():
        common = 'sandbox-exec is not on this computer, so the app will not start an export child unfenced.'
    reasons = {}
    reasons['merge'] = (common or (None if adapter_ready else 'This saved step cannot be read.')
                        or (None if _assets_ready(asset_data_dir or data_dir) else 'The lab’s Qwen3-0.6B copy is not verified on '
                            'Train, Fine-tune a chat model, Set up.')
                        or ('Done. Delete this export on Storage to merge again.' if current['merge']['state'] != 'absent'
                            else None))
    tools_reason = None if tools.get('state') == 'ready' else (tools.get('reason') or 'The converter is not ready.')
    reasons['convert'] = (common or ('Merge first.' if current['merge']['state'] != 'ready' else None)
                          or tools_reason
                          or ('Done. Delete this export on Storage to convert again.'
                              if current['convert']['state'] != 'absent' else None))
    reasons['reference'] = (common or ('Convert first.' if current['convert']['state'] != 'ready' else None)
                            or tools_reason
                            or (None if tools.get('reference') else 'The reference reader is not built: run the '
                                'reference command with --build once, as the guide says.')
                            or ('Done.' if current['reference']['state'] == 'ready' else None))
    return {action: {'available': reasons[action] is None, 'reason': reasons[action]} for action in ACTIONS}


def _assets_ready(data_dir):
    from .chat_assets import read_receipt
    try:
        read_receipt(data_dir)
        return True
    except LabError:
        return False


class ExportJob:
    def __init__(self, source: Source, action: str):
        self.id = uuid4().hex
        self.source = source
        self.action = action
        self.state = 'running'
        self.stage = 'checking'
        self.seconds = 0.0
        self.output_bytes = 0
        self.error = None
        self.started_at = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        self.stop = threading.Event()
        self.launched = False
        self.settled = False

    def status(self):
        return {'id': self.id, 'action': self.action, 'state': self.state, 'stage': self.stage,
                'seconds': self.seconds, 'output_bytes': self.output_bytes, 'error': self.error,
                'started_at': self.started_at, 'stop_requested': self.stop.is_set(),
                'run_id': self.source.run_id, 'step': self.source.step, 'root': self.source.root}


class ExportJobs:
    """One export step at a time, run in the background, with its progress and a Stop.

    ``launch`` is the guard's ``run`` (tests pass a stand-in with the same contract).
    """

    def __init__(self, data_dir, worker, *, launch=None, sandbox=True, asset_data_dir=None):
        self.data_dir = Path(data_dir)
        # Where the verified Qwen copy is: this lab's data folder, unless a practice lab
        # was opened on another folder's copy (qwen_activation.open_service).
        self.asset_data_dir = Path(asset_data_dir) if asset_data_dir is not None else self.data_dir
        self.worker = worker
        self.launch = launch
        self.sandbox = sandbox
        self._lock = threading.Lock()
        self._jobs: dict[str, ExportJob] = {}

    def active(self):
        with self._lock:
            return next((job for job in self._jobs.values() if job.state in ('running', 'stopping')), None)

    def latest(self, source: Source):
        with self._lock:
            found = [job for job in self._jobs.values() if job.source == source]
        return found[-1].status() if found else None

    def get(self, job_id):
        with self._lock:
            return self._jobs.get(job_id)

    def request_stop(self, job_id):
        job = self.get(job_id)
        if job is None:
            raise LabError('chat_export_job_missing', 'That export step is not running here.', status=404)
        job.stop.set()
        if job.state == 'running':
            job.state = 'stopping'
        return job.status()

    def start(self, source: Source, action: str, adapter) -> dict:
        """Start one step; ``adapter()`` returns the saved step's bytes (merge only)."""
        if action not in ACTIONS:
            raise LabError('chat_export_action', 'That export step does not exist.', status=404)
        ready = readiness(self.data_dir, source, True, sandbox=self.sandbox, asset_data_dir=self.asset_data_dir)[action]
        if not ready['available']:
            raise _unavailable('chat_export_unavailable', f'This step cannot run here now: {ready["reason"]}')
        job = ExportJob(source, action)
        key = (source.root, source.run_id, source.step)
        with _registry, self._lock:
            if any(item.state in ('running', 'stopping') for item in self._jobs.values()):
                raise _unavailable('chat_export_busy', 'Another export step is running.',
                                   'Wait for it to finish or stop it, then try again.')
            self._jobs[job.id] = job
            _writing.add(key)
            while len(self._jobs) > MAX_JOBS:
                oldest = next(iter(self._jobs))
                if self._jobs[oldest].state in ('running', 'stopping'):
                    break
                del self._jobs[oldest]
        threading.Thread(target=self._thread, args=(job, adapter), name='chat-export-job', daemon=True).start()
        return job.status()

    # The job ---------------------------------------------------------------

    def _thread(self, job: ExportJob, adapter):
        try:
            self._run(job, adapter)
            job.state = 'completed'
            job.stage = 'done'
        except BaseException as error:  # the thread reports every failure on the screen
            guard = _load('guard')
            if isinstance(error, guard.Refused) and str(error) == 'stopped':
                job.state = 'stopped'
                job.error = None
            else:
                job.state = 'failed'
                job.error = _describe(error)
        finally:
            with _registry:
                _writing.discard((job.source.root, job.source.run_id, job.source.step))

    def _check(self, job):
        if job.stop.is_set():
            raise _load('guard').Refused('stopped')

    def _run(self, job: ExportJob, adapter):
        from modellab.training.auxiliary import job as auxiliary_job
        from .chat_export_sources import checked_sources
        guard = _load('guard')
        operation_id = 'export-' + job.id
        with auxiliary_job(self.worker, operation_id=operation_id, kind='export',
                           check_stop=lambda: self._check(job)) as lease:
            lease.register_owner(job, lambda: (not job.launched) or job.settled)
            try:
                self._step(job, adapter, guard, checked_sources)
            finally:
                if (not job.launched) or job.settled:
                    lease.confirm_teardown()

    def _step(self, job, adapter, guard, checked_sources):
        source, action, data = job.source, job.action, self.data_dir
        checked_sources(REPO_ROOT)
        target = source.folder(data)
        interpreter = python()
        if interpreter is None:
            raise _unavailable('chat_export_unavailable', 'The examples’ Python environment is not set up.')
        seconds, max_output, disk = LIMITS[action]
        current = chat_export.status(data, source.run_id, source.step, source.root)
        tools = Path(current['tools'].get('folder') or '')
        jobs = data / JOBS
        jobs.mkdir(exist_ok=True)
        if shutil.disk_usage(jobs).free < disk:
            raise _unavailable('chat_export_disk', f'Not enough free disk: this step needs about {disk // 2**30} GiB.')
        folder = jobs / f'export-{job.id}'
        folder.mkdir()
        try:
            self._prepared(job, adapter, guard, folder, target, interpreter, seconds, max_output, current, tools)
        except BaseException:
            # The guard writes launch.json before Popen and nothing fallible between, so
            # without it no child ever ran: the folder is this job's own and holds no
            # child to account for. Removed, so it does not refuse every later native job.
            marker = folder / 'launch.json'
            if not (marker.exists() or marker.is_symlink()):
                job.launched = False
                shutil.rmtree(folder, ignore_errors=True)
            raise

    def _prepared(self, job, adapter, guard, folder, target, interpreter, seconds, max_output, current, tools):
        source, action = job.source, job.action
        (folder / 'input').mkdir()
        (folder / 'job.json').write_text(json.dumps({'version': 1, 'action': action, 'root': source.root,
                                                     'run_id': source.run_id, 'step': source.step,
                                                     'started_at': job.started_at}))
        code = [interpreter, '-I', '-B', '-X', f'pycache_prefix={folder / "cache" / "pycache"}']
        reads = [EXAMPLES, REPO_ROOT / 'runtime' / 'chat_export', REPO_ROOT / 'runtime' / 'chat_tuning']
        prefix = _base_prefix()
        if prefix is not None:
            reads.append(prefix)
        programs = guard.executables(interpreter)
        base_dir = weights = expected = None
        if action == 'merge':
            if target.joinpath('variants').exists():
                raise _unavailable('chat_export_exists', 'This step is already merged.')
            from .chat_assets import COLLECTION, MANIFEST, read_receipt
            receipt = read_receipt(self.asset_data_dir)
            base_dir = self.asset_data_dir / COLLECTION / receipt.asset_revision
            weights = receipt.files['model.safetensors']
            expected = MANIFEST['files']['model.safetensors']['sha256']
            job.stage = 'hashing the base weights'
            if weights.sha256(1 << 20, lambda _: self._check(job)) != expected:
                raise _unavailable('chat_export_base_changed', 'The lab’s Qwen copy does not match its manifest.')
            raw = adapter()
            if type(raw) is not bytes or not 8 < len(raw) <= MAX_ADAPTER_BYTES:
                raise _unavailable('chat_export_adapter', 'This saved step cannot be read.')
            (folder / 'input' / 'adapter.safetensors').write_bytes(raw)
            shutil.copyfile(INPUTS, folder / 'input' / 'inputs.json')
            shutil.copyfile(POLICY, folder / 'input' / 'policy.json')
            command = [*code, EXPORT_DIR / 'merge.py', '--base', base_dir,
                       '--adapter', folder / 'input' / 'adapter.safetensors',
                       '--adapter-sha256', hashlib.sha256(raw).hexdigest(), '--out', folder / 'output' / 'variants',
                       '--inputs', folder / 'input' / 'inputs.json', '--policy', folder / 'input' / 'policy.json',
                       '--cases', *CASES]
            reads.append(base_dir)
        elif action == 'convert':
            if current['merge']['state'] != 'ready' or target.joinpath('gguf').exists():
                raise _unavailable('chat_export_order', 'Convert needs a checked merge and no earlier conversion.')
            command = [*code, EXPORT_DIR / 'convert.py', '--variants', target / 'variants',
                       '--out', folder / 'output' / 'gguf', '--tools', tools, '--nested']
            reads += [target / 'variants', tools]
        else:
            if current['convert']['state'] != 'ready' or not current['tools'].get('reference'):
                raise _unavailable('chat_export_order', 'The reference check needs checked GGUF files and a built reader.')
            shutil.copyfile(INPUTS, folder / 'input' / 'inputs.json')
            binary = tools / _load('toolchain').REFERENCE_BINARY
            command = [*code, EXPORT_DIR / 'reference.py', '--variants', target / 'variants', '--gguf', target / 'gguf',
                       '--inputs', folder / 'input' / 'inputs.json', '--cases', *CASES, '--tools', tools,
                       '--nested', '--out', folder / 'output']
            reads += [target, tools]
            programs += guard.executables(binary)
        job.stage = 'running'

        def progress(seconds_so_far, output_bytes):
            job.seconds, job.output_bytes = seconds_so_far, output_bytes

        launch = self.launch or guard.run
        job.launched = True
        try:
            launch(folder, command, reads=reads, programs=programs, seconds=seconds, max_output_bytes=max_output,
                   sandbox=self.sandbox, stop=job.stop.is_set, progress=progress, receipt=True)
            job.settled = True
        except guard.Unsettled:
            raise
        except BaseException:
            # guard.run writes the receipt before it re-raises a limit, Stop or exit status.
            job.settled = (folder / 'supervisor.json').is_file()
            raise
        finally:
            for name in ('input', 'cache'):
                shutil.rmtree(folder / name, ignore_errors=True)
        job.stage = 'keeping the result'
        target.mkdir(parents=True, exist_ok=True)
        if action == 'merge':
            if weights.sha256(1 << 20, lambda _: None) != expected:
                raise _unavailable('chat_export_base_changed', 'The lab’s Qwen copy changed during the merge.')
            os.rename(folder / 'output' / 'variants', target / 'variants')
        elif action == 'convert':
            os.rename(folder / 'output' / 'gguf', target / 'gguf')
        else:
            os.replace(folder / 'output' / 'reference.json', target / 'gguf' / 'reference.json')
        shutil.rmtree(folder / 'output', ignore_errors=True)


def _describe(error):
    if isinstance(error, LabError):
        return {'code': error.code, 'message': error.message, 'hint': error.hint}
    name = type(error).__name__
    text = str(error)[:300]
    if name in ('Refused', 'Unsettled', 'ValueError'):
        return {'code': 'chat_export_child', 'message': f'The step stopped: {text}', 'hint':
                'Nothing it wrote was kept. The guide lists what each limit means.'}
    return {'code': 'chat_export_failed', 'message': f'The step failed ({name}).', 'hint': 'Nothing it wrote was kept.'}
