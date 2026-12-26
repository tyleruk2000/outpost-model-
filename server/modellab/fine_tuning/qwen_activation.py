"""The owner's switch for own-example Qwen preparation, and the app's service.

Preparation starts two sandboxed tokeniser processes, so it is off unless the
owner turns it on, and then only in a separate disposable practice lab:

1. ``python -m modellab.fine_tuning.qwen_activation create`` makes the lab:
   a private folder under the system's temporary folder holding the
   acceptance intent (``acceptance.json``, bound to the current sources and
   runtime) and an empty ``data`` folder.
2. Start the lab with ``MODELLAB_DATA=<that data folder>`` and
   ``MODELLAB_QWEN_PREPARATION=1``, on this computer only (loopback).
3. Verify the Qwen3-0.6B copy you already have on Train, Fine-tune a chat model
   (``MODELLAB_QWEN3_SOURCE``); nothing is downloaded.

The same switch and practice lab also allow own-example training
(``qwen_training``): one more sandboxed child that runs the chat lesson's
recipe on a completed preparation's train rows; and the held-back comparison
(``qwen_evaluation``): two more, the base alone and the base with a run's
adapter, answering the same held-back rows.

Every other case is a truthful unavailable state with its reasons; the
examples import and the template preview work everywhere, because they read
and write only the person's own files and start no process.
"""
from dataclasses import dataclass
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import platform

from modellab.paths import REPOSITORY

ROOT = REPOSITORY
FLAG = 'MODELLAB_QWEN_PREPARATION'
SANDBOX_EXEC = Path('/usr/bin/sandbox-exec')
ENVIRONMENT = ROOT / 'examples' / 'standard_tools' / '.venv'
GUARD_FILES = ('runtime/qwen_examples/policy.json', 'examples/standard_tools/qwen_examples/execution.py',
               'examples/standard_tools/qwen_examples/supervision.py')

REASONS = {
    'switch_off': 'Preparation is off. It starts a sandboxed tokeniser process on this computer, so it runs only '
                  'in a separate practice lab the owner sets up and turns on.',
    'not_loopback': 'Preparation runs only when the lab listens on this computer alone, not on a network.',
    'unsupported_platform': 'Preparation needs the macOS sandbox (sandbox-exec), which this computer does not have.',
    'runtime_missing': 'The optional standard-tools Python environment (examples/standard_tools/.venv) is not '
                       'installed, so there is no tokeniser to run.',
    'acceptance_missing': 'This lab is not a disposable practice lab made for preparation, so the switch is ignored.',
    'acceptance_changed': 'The lab\'s code or Python environment changed after this practice lab was made. '
                          'Make a new practice lab.',
    'folder_busy': 'Another Model lab process is using this data folder for preparation.',
    'model_missing': 'The Qwen3-0.6B files are not verified in this lab yet. Verify the copy you already have on '
                     'Train, Fine-tune a chat model; nothing is downloaded.',
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_inventory():
    """The interpreter, venv marker and each pinned distribution's metadata, hashed now."""
    from .qwen_contracts import digest
    from .qwen_execution import RuntimeInventory
    python = (ENVIRONMENT / 'bin' / 'python').resolve(strict=True)
    frozen = json.loads((ROOT / 'runtime' / 'chat_tuning' / 'policy.json').read_bytes())['runtime']
    paths = [python, ENVIRONMENT / 'pyvenv.cfg'] + [
        ENVIRONMENT / 'lib' / ('python' + frozen['python']) / 'site-packages' / f'{name}-{version}.dist-info' / 'METADATA'
        for name, version in frozen.items() if name != 'python']
    files = tuple((str(p), _sha(p), p.stat().st_size) for p in paths)
    return RuntimeInventory(python, files, digest([dict(path=p, sha256=s, bytes=n) for p, s, n in files]))


def execution_identity(runtime):
    """Source, runtime and guard revisions of this checkout, and the fixed asset."""
    from .qwen_contracts import digest
    from .qwen_execution import ASSET, source_paths
    inventory = {relative: _sha(ROOT / relative) for relative in source_paths()}
    return dict(source_revision=digest(inventory), runtime_revision=runtime.revision,
                guard_revision=digest({p: inventory[p] for p in GUARD_FILES}), asset_revision=ASSET)


def _loopback(network):
    if network is None:
        return True
    try:
        local = network.bind == 'localhost' or ipaddress.ip_address(network.bind).is_loopback
    except ValueError:
        local = False
    return local and not network.enabled


def reason(code):
    return dict(code=code, message=REASONS[code])


@dataclass
class QwenPreparation:
    """What the routes use: availability, and the job service when it is on."""
    data_dir: Path
    switch: bool
    static_reasons: tuple
    jobs: object = None
    acceptance: object = None
    runtime: object = None
    asset_data_dir: Path | None = None
    training: object = None
    evaluation: object = None

    def model_ready(self):
        from modellab.tuning.chat_assets import read_receipt
        try:
            read_receipt(self.asset_data_dir or self.data_dir)
            return True
        except Exception:
            return False

    def status(self):
        reasons = [reason(code) for code in self.static_reasons]
        if self.jobs is not None and not self.model_ready():
            reasons.append(reason('model_missing'))
        return dict(switch=self.switch, available=self.jobs is not None and not reasons, reasons=reasons)

    def active(self, service=None):
        service = self.jobs if service is None else service
        if service is None:
            return []
        with service._lock:
            jobs = list(service.jobs.values())
        return [job.status() for job in jobs if job.state in ('queued', 'running', 'retained')]

    def close(self):
        jobs, self.jobs = self.jobs, None
        training, self.training = self.training, None
        evaluation, self.evaluation = self.evaluation, None
        try:
            try:
                try:
                    if evaluation is not None:
                        evaluation.close()
                finally:
                    if training is not None:
                        training.close()
            finally:
                if jobs is not None:
                    jobs.close()
        finally:
            acceptance, self.acceptance = self.acceptance, None
            if acceptance is not None:
                acceptance.close()


def preparation_body(data_dir, acceptance, runtime, *, asset_data_dir=None):
    """Both tokeniser roles, the record, then the staged store; never completed early.

    The record is staged (unavailable) *before* the job writes the completed
    terminal naming its revision; only that join makes it available
    (``qwen_store.read_joined``).
    """
    from modellab.tuning.chat_assets import read_receipt
    from . import qwen_store
    from .qwen_constructor import ROLES
    from .qwen_coordinator import preparation_record, run_role
    from .qwen_execution import checked_execution

    def body(job, composite):
        asset = read_receipt(asset_data_dir or data_dir)
        outcomes = []
        for role in ROLES:
            outcomes += run_role(composite, role, composite.binding.examples, asset,
                                 lambda binding: checked_execution(acceptance, binding, asset, runtime))
        record = preparation_record(composite.binding.examples, composite.operation, outcomes)
        composite.check_active()
        revision = qwen_store.stage(data_dir, composite.operation, record, check=composite.check_active)
        return 'completed', revision
    return body


def open_service(data_dir, worker, examples, *, network=None, host=None, flag=None, asset_data_dir=None):
    """Read the switch once, at start-up; an unknown value refuses to start."""
    data_dir = Path(data_dir)
    flag = os.environ.get(FLAG, '0') if flag is None else flag
    if flag in ('', '0'):
        return QwenPreparation(data_dir, False, ('switch_off',))
    if flag != '1':
        raise ValueError(f'{FLAG} must be 0 or 1')
    reasons = []
    if not _loopback(network):
        reasons.append('not_loopback')
    if platform.system() != 'Darwin' or not SANDBOX_EXEC.is_file():
        reasons.append('unsupported_platform')
    runtime = identity = None
    try:
        runtime = runtime_inventory()
        identity = execution_identity(runtime)
    except (OSError, ValueError, KeyError):
        reasons.append('runtime_missing')
    if not (data_dir.name == 'data' and (data_dir.parent / 'acceptance.json').exists()):
        reasons.append('acceptance_missing')
    if reasons:
        return QwenPreparation(data_dir, True, tuple(reasons))
    from .qwen_execution import open_acceptance
    from .qwen_jobs import PreparationFolderBusy, PreparationJobs
    try:
        acceptance = open_acceptance(data_dir, identity)
    except (OSError, ValueError):
        return QwenPreparation(data_dir, True, ('acceptance_changed',))
    from . import qwen_evaluation, qwen_training
    jobs = training = evaluation = None
    try:
        jobs = PreparationJobs(worker, examples, identity=identity, host=host,
                               body=preparation_body(data_dir, acceptance, runtime, asset_data_dir=asset_data_dir))
        training = PreparationJobs(worker, examples, identity=identity, host=host, kind=qwen_training.KIND,
                                   request_inputs=qwen_training.request_inputs(data_dir, identity),
                                   clock_seconds=qwen_training.CLOCK_SECONDS,
                                   body=qwen_training.training_body(data_dir, acceptance, runtime,
                                                                    asset_data_dir=asset_data_dir))
        evaluation = PreparationJobs(worker, examples, identity=identity, host=host, kind=qwen_evaluation.KIND,
                                     request_inputs=qwen_evaluation.request_inputs(data_dir, identity),
                                     clock_seconds=qwen_evaluation.CLOCK_SECONDS,
                                     body=qwen_evaluation.evaluation_body(data_dir, acceptance, runtime,
                                                                          asset_data_dir=asset_data_dir))
    except PreparationFolderBusy:
        for opened in (training, jobs):
            if opened is not None:
                opened.close()
        acceptance.close()
        return QwenPreparation(data_dir, True, ('folder_busy',))
    except BaseException:
        for opened in (training, jobs):
            if opened is not None:
                opened.close()
        acceptance.close()
        raise
    return QwenPreparation(data_dir, True, (), jobs, acceptance, runtime, asset_data_dir, training, evaluation)


def create(parent):
    """Make a new disposable practice lab and return its data folder."""
    from .qwen_execution import issue_acceptance
    runtime = runtime_inventory()
    acceptance = issue_acceptance(parent, execution_identity(runtime), root_opt_in=True)
    try:
        return acceptance.data_root
    finally:
        acceptance.close()


def main(argv=None):
    import argparse
    import tempfile
    parser = argparse.ArgumentParser(prog='python -m modellab.fine_tuning.qwen_activation',
                                     description='Make a disposable practice lab for own-example Qwen preparation.')
    parser.add_argument('command', choices=['create'])
    parser.add_argument('--parent', default=tempfile.gettempdir(),
                        help='Folder to make the practice lab in (default: the system temporary folder).')
    options = parser.parse_args(argv)
    data = create(Path(options.parent).resolve())
    print(data)
    print(f'Start it with: MODELLAB_DATA={data} {FLAG}=1 scripts/start.sh')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
