"""Bounded exact saved-state reads, without importing the native model runtime."""
from dataclasses import dataclass
import hashlib
import json
from modellab.downloads.safefs import CompletedFile, Folder
from modellab.errors import LabError
from . import chat_lesson_contract as c
from .chat_process import checked_sources, step_evidence


def invalid():
    return LabError('chat_checkpoint_changed', 'The exact saved chat checkpoint is missing, changed or invalid.',
                    'Restore that complete saved file before continuing.', status=409)


def pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError('duplicate saved key')
        result[key] = value
    return result


def parse(raw):
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('non-finite JSON')))


@dataclass(frozen=True)
class Saved:
    handle: CompletedFile
    manifest: dict
    revision: str

    def recheck(self):
        if self.handle.sha256(1024 * 1024, lambda _: None) != self.revision:
            raise invalid()
        with Folder.anchored(self.handle.directory) as folder:
            self.handle.check(folder.lstat(self.handle.name))


def read_file(handle, *, identity, step, revision=None):
    try:
        if not 8 < handle.size <= c.STAGE_LIMITS['checkpoint_bytes']:
            raise ValueError('checkpoint bounds')
        with handle.open() as stream:
            raw = stream.read(c.STAGE_LIMITS['checkpoint_bytes'] + 1)
        sha = hashlib.sha256(raw).hexdigest()
        if len(raw) != handle.size or revision is not None and sha != revision:
            raise ValueError('checkpoint revision')
        size = int.from_bytes(raw[:8], 'little')
        if not 0 < size <= 262144 or size + 8 >= len(raw):
            raise ValueError('header bounds')
        header = parse(raw[8:8+size])
        if not isinstance(header, dict):
            raise ValueError('checkpoint header must be an object')
        metadata = header.pop('__metadata__')
        if not isinstance(metadata, dict) or set(metadata) != {'manifest'} or not isinstance(metadata['manifest'], str):
            raise ValueError('manifest metadata')
        manifest = parse(metadata['manifest'])
        if (not isinstance(manifest, dict) or set(manifest) != {'version', 'worker_revision', 'step', 'next_cursor', 'identity', 'named_shapes', 'evidence'}
                or type(manifest['version']) is not int or manifest['version'] != 1
                or type(manifest['step']) is not int or manifest['step'] != step
                or type(manifest['next_cursor']) is not int or manifest['next_cursor'] != step
                or step not in c.RECIPE['save_steps'] and step not in c.STOP_SAVE_STEPS or identity is None
                or not isinstance(manifest['identity'], dict)
                or manifest['identity'] != identity.model_dump(mode='json')
                or manifest['worker_revision'] != checked_sources()):
            raise ValueError('checkpoint identity/cursor/source')
        shapes = manifest['named_shapes']
        if not isinstance(shapes, dict) or any(
                not isinstance(shape, list) or len(shape) != 2
                or any(type(n) is not int or n <= 0 for n in shape)
                for shape in shapes.values()):
            raise ValueError('named tensor shapes must be an object of dimension arrays')
        c.NativeAdapterInventory(trainable_tensors=len(shapes),
            trainable_elements=sum(a*b for a,b in shapes.values()), dtype='float32',
            device=identity.device, named_shapes=shapes)
        specs = {'adapter.'+name: ('F32', shape) for name, shape in shapes.items()}
        if step:
            for name, shape in shapes.items():
                specs.update({f'adam.{field}.{name}': ('F32', [] if field == 'step' else shape)
                              for field in ('step', 'exp_avg', 'exp_avg_sq')})
        rng = {'rng.cpu'} | ({'rng.mps'} if identity.device == 'mps' else set())
        if set(header) != set(specs) | rng:
            raise ValueError('tensor inventory')
        extents = []
        for name, h in header.items():
            if not isinstance(h, dict) or set(h) != {'dtype', 'shape', 'data_offsets'}:
                raise ValueError('tensor fields')
            if (not isinstance(h['shape'], list) or not isinstance(h['data_offsets'], list)
                    or len(h['data_offsets']) != 2):
                raise ValueError('tensor dimensions and extents must be arrays')
            if name in specs and (h['dtype'], h['shape']) != specs[name]:
                raise ValueError('tensor shape/dtype')
            if name in rng and (h['dtype'] != 'U8' or len(h['shape']) != 1 or not 0 < h['shape'][0] <= 65536):
                raise ValueError('rng shape')
            count = 1
            for n in h['shape']:
                if type(n) is not int or n <= 0:
                    raise ValueError('tensor shape')
                count *= n
            a,b = h['data_offsets']
            if type(a) is not int or type(b) is not int or a < 0 or b-a != count*(4 if h['dtype']=='F32' else 1):
                raise ValueError('tensor extent')
            extents.append((a,b))
        cursor = 0
        for a,b in sorted(extents):
            if a != cursor:
                raise ValueError('tensor overlap or hole')
            cursor = b
        if cursor != len(raw)-8-size:
            raise ValueError('payload size')
        return Saved(handle, manifest, sha)
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        raise invalid() from None


def read_saved(store, run, step, *, revision=None):
    from .chat_run import recorded_inputs
    inputs = recorded_inputs(run.config)
    if run.kind != 'chat_tuning' or run.archived or run.config.get('checkpoint_location_id', 'local') != 'local':
        raise invalid()
    rows = [r for r in store.read_metrics(run.id) if r.get('type') == 'run.checkpoint' and r.get('step') == step]
    if rows:
        committed = rows[-1].get('checkpoint_revision')
        if not isinstance(committed, str) or len(committed) != 64 or revision is not None and revision != committed:
            raise invalid()
        revision = committed
    try:
        with Folder.anchored(store.root / run.id) as root, root.folder('checkpoints') as folder:
            handle = CompletedFile.capture(folder, f'step_{step}.pt')
        return read_file(handle, identity=inputs.identity, step=step, revision=revision)
    except OSError:
        raise invalid() from None


def latest(store, run):
    """Complete file authority plus recorded-event floor; never falls back silently."""
    steps = run.checkpoints
    rows = store.read_metrics(run.id)
    committed = [r['step'] for r in rows if r.get('type') == 'run.checkpoint']
    floor = max(committed, default=None)
    step = max(steps, default=None)
    if floor is not None and (step is None or step < floor):
        raise invalid()
    if step is None:
        if run.step:
            raise invalid()
        return None
    matching = [r for r in rows if r.get('type') == 'run.checkpoint' and r.get('step') == step]
    revision = matching[-1].get('checkpoint_revision') if matching else None
    read_saved(store, run, step, revision=revision)
    return step


def evidence(store, run, step, revision):
    from .chat_run import recorded_inputs
    saved = read_saved(store, run, step, revision=revision)
    inputs = recorded_inputs(run.config)
    rows = [r for r in store.read_metrics(run.id) if r.get('type') == 'run.checkpoint'
            and r.get('step') == step and r.get('checkpoint_revision') == saved.revision]
    resources = rows[-1].get('resources') if rows else None
    result = step_evidence(run.id, inputs.identity, inputs.preparation,
                          {'sha256': saved.revision, 'manifest': saved.manifest},
                          saved.manifest['evidence'], resources)
    value = result.model_dump(mode='json')
    value['checkpoint'].update(file_bytes=saved.handle.size, file_bytes_unavailable_reason=None)
    return c.StepEvidence.model_validate(value)


def run_evidence(store, run):
    from .chat_run import recorded_inputs
    if run.kind != 'chat_tuning' or run.archived:
        raise invalid()
    inputs = recorded_inputs(run.config)
    revisions = {step: read_saved(store, run, step).revision for step in run.checkpoints}
    observation = None
    try:
        with Folder.anchored(store.root/run.id) as folder:
            handle = CompletedFile.capture(folder, 'chat-open.json')
        with handle.open() as stream:
            raw = stream.read(c.MAX_RECEIPT_BYTES+1)
        if len(raw) > c.MAX_RECEIPT_BYTES:
            raise invalid()
        observation = c.NativeOpenObservation.model_validate_json(raw)
        body = observation.model_dump(mode='json'); body.pop('observation_revision')
        if (observation.observation_revision != c.digest(body)
                or observation.identity != inputs.identity or observation.run_id != run.id
                or observation.source_revision != checked_sources()):
            raise invalid()
    except FileNotFoundError:
        pass
    revision = c.digest({'identity':inputs.identity.model_dump(mode='json'),
                         'checkpoints':{str(k):v for k,v in revisions.items()},
                         'observation':observation.observation_revision if observation else None})
    from .chat_comparison import saved_comparison
    _, comparison_state, comparison_reason = saved_comparison(store, run)
    return c.RunEvidence(run_id=run.id, identity=inputs.identity, revision=revision,
        saved_steps=tuple(revisions), comparison_status=comparison_state,
        comparison_reason=comparison_reason,
        model_observation=observation,
        model_observation_unavailable_reason=None if observation else 'A native model-open observation was not recorded.'), revisions
