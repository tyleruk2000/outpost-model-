"""Versioned public lesson and bounded wire records; importing performs no model work.

The numeric examples below are schema illustrations, never measured evidence.
Readiness defaults to unavailable: historical pilot results cannot admit a new job.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal, get_origin

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Digest = Annotated[str, StringConstraints(pattern=r'^[0-9a-f]{64}$')]
RunId = Annotated[str, StringConstraints(pattern=r'^[0-9a-f]{12}$')]
CaseId = Annotated[str, StringConstraints(pattern=r'^[a-z][a-z0-9-]{0,47}$')]
Text = Annotated[str, StringConstraints(min_length=1, max_length=2048)]
Step = Annotated[int, Field(ge=0, le=40)]
Token = Annotated[int, Field(ge=0, lt=151669)]
Finite = Annotated[float, Field(allow_inf_nan=False)]
Device = Literal['cpu', 'mps']
Split = Literal['train', 'validation', 'final']
ROOT = Path(__file__).parent
FIXTURE_SHA256 = 'f19d85d4196ee07840a9e4568ab7a1f492aaab77c3254391ce0c25be0185c812'
RUBRIC_SHA256 = 'f3931f1b9f56814065afc96c0aa44bab2f741c57be021925ca95fe8ff385b87d'
ASSET_REVISION = '78c18f2779924e2f9427fd085d00022d91d7865a660777f35a047de7069cfd8f'
UPSTREAM_REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
ASSET_BYTES = 1_519_207_673
CASE_INPUTS_SHA256 = 'af030f8d1ea77bce97831da6748f8038d8b088a495c0899da7be085b1ccb6cb2'
TOKENISER_REVISION = 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
TEMPLATE_REVISION = 'a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8'

MAX_FIXTURE_BYTES = 32768
MAX_RECEIPT_BYTES = 262144
EOS = 151645
DECODING = {'version': 'qwen-greedy-no-thinking-v1', 'do_sample': False,
            'enable_thinking': False, 'max_new_tokens': 64, 'seed': 0,
            'eos_token_ids': [151645, 151643], 'pad_token_id': 151643,
            'max_input_positions': 128}
RESERVED = ('<|', '|>', '\0', '<tool_call>', '</tool_call>',
            '<tool_response>', '</tool_response>', '<think>', '</think>')
RUNTIME = {'python': '3.13', 'torch': '2.15.0', 'transformers': '4.57.6',
           'tokenizers': '0.22.2', 'peft': '0.18.1', 'safetensors': '0.8.0'}
RECIPE = {
    'version': 'qwen-answer-lora-v1', 'updates': 12, 'save_steps': [0, 1, 4, 8, 12],
    'seed': 0, 'dtype': 'float32', 'attention': 'eager', 'use_cache': False,
    'mps_fallback': False, 'cpu_threads': 4, 'cpu_interop_threads': 1,
    'batch_size': 1, 'max_positions': 128, 'clip_norm': 1.0, 'scheduler': None,
    'adapter': {'r': 8, 'lora_alpha': 16, 'lora_dropout': 0.0, 'bias': 'none',
                'target_modules': ['q_proj', 'v_proj']},
    'adamw': {'lr': 0.0002, 'betas': [0.9, 0.999], 'eps': 1e-8,
              'weight_decay': 0.01, 'amsgrad': False, 'maximize': False,
              'foreach': False, 'capturable': False, 'differentiable': False, 'fused': False},
}
# Stop saves the completed update it stopped at when the schedule has no save there.
STOP_SAVE_STEPS = tuple(step for step in range(1, RECIPE['updates']) if step not in RECIPE['save_steps'])
# These are supervisor ceilings, not performance predictions or hard allocator bounds.
# Preparation/load caps retain the accepted 600 s pilot ceiling; inference remains
# unavailable until Task 4 measures its own bounded execution and disk inventory.
STAGE_LIMITS = {
    'verify_seconds': 600, 'prepare_seconds': 600, 'load_restore_seconds': 600,
    'training_seconds': 1800, 'inference_seconds': 120,
    'sampled_child_rss_bytes': 8 * 2**30, 'sampled_mps_driver_bytes': 12 * 2**30,
    'sample_interval_ms': 125, 'checkpoint_bytes': 16 * 2**20,
    'comparison_receipt_bytes': MAX_RECEIPT_BYTES, 'cleanup_reserve_bytes': 512 * 2**20,
}


# Product admission must enforce these backstops before advertising a device.
# They describe sampled thresholds and an external deadline, never a hard bound
# on an instantaneous allocation. Native hard allocator quotas are not promised.
RESOURCE_POLICY = {
    'minimum_parent_available_bytes_before_open': 8 * 2**30,
    'parent_available_stop_below_bytes': 2 * 2**30,
    'native_hard_allocator_quota_required': False,
    'in_child_mps_driver_checks_required': True,
    'external_deadline_required': True,
    'inference_evidence': 'unavailable_until_separate_measured_rehearsal',
}


def digest(value: object) -> str:
    """Hash canonical JSON for identities, never Python object representation."""
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


RECIPE_SHA256 = digest(RECIPE)
RUNTIME_SHA256 = digest(RUNTIME)
DECODING_SHA256 = digest(DECODING)
GUARD_POLICY = {'version': 'qwen-macos-seatbelt-v1', 'network': 'deny-all',
                'outside_user_reads': 'deny', 'writes': 'owned-job-only',
                'owned_process_group': True, 'resource_policy': RESOURCE_POLICY,
                'limits': STAGE_LIMITS}
GUARD_POLICY_SHA256 = digest(GUARD_POLICY)
CAPTURE_PARAMETER = 'base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight'



class Strict(BaseModel):
    """Reject unknown fields and coercion at every nested contract boundary."""
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True, allow_inf_nan=False)

    @model_validator(mode='before')
    @classmethod
    def json_arrays(cls, value):
        # HTTP JSON arrays arrive as lists; freeze only the container, never coerce
        # scalar tokens, booleans, IDs or numerical values.
        if isinstance(value, dict):
            return {key: tuple(item) if key in cls.model_fields
                    and get_origin(cls.model_fields[key].annotation) is tuple
                    and isinstance(item, list) else item for key, item in value.items()}
        return value


class Passage(Strict):
    marker: Literal['1', '2']
    text: Text


class AuthoredRow(Strict):
    id: CaseId
    family: CaseId
    split: Split
    passages: Annotated[tuple[Passage, ...], Field(min_length=1, max_length=2)]
    system: Text
    question: Text
    reference: Annotated[str, StringConstraints(min_length=1, max_length=256)]
    rubric_case: Literal['grounded', 'paraphrase', 'absent', 'citation_adversary']

    @model_validator(mode='after')
    def markers(self):
        if len({p.marker for p in self.passages}) != len(self.passages):
            raise ValueError('duplicate passage marker')
        if any(not text.strip() or any(mark in text for mark in RESERVED) for text in
               (self.system, self.question, self.reference, *(p.text for p in self.passages))):
            raise ValueError('control marker syntax is not authored content')
        return self

    def messages(self) -> list[dict[str, str]]:
        """Render the authored message bytes, without tokenising or loading weights."""
        user = '\n'.join(f'[{p.marker}] {p.text}' for p in self.passages) + '\n' + self.question
        return [{'role': 'system', 'content': self.system}, {'role': 'user', 'content': user},
                {'role': 'assistant', 'content': self.reference}]


class LessonFixture(Strict):
    version: Literal['authored-qwen-v1']
    licence: Literal['MIT']
    status: Literal['authored public practice text']
    rows: Annotated[tuple[AuthoredRow, ...], Field(min_length=10, max_length=10)]

    @model_validator(mode='after')
    def splits(self):
        if len({row.id for row in self.rows}) != len(self.rows):
            raise ValueError('duplicate case id')
        families: dict[str, str] = {}
        for row in self.rows:
            if row.family in families and families[row.family] != row.split:
                raise ValueError('family crosses train/validation/final split')
            families[row.family] = row.split
        if [len(self.rows_for(s)) for s in ('train', 'validation', 'final')] != [4, 2, 4]:
            raise ValueError('the fixed split requires four/two/four rows')
        if len(families) != 10:
            raise ValueError('the authored fixture requires ten separate families')
        if {r.rubric_case for r in self.rows_for('final')} != {
                'grounded', 'paraphrase', 'absent', 'citation_adversary'}:
            raise ValueError('final cases must cover all four declared tasks')
        return self

    def rows_for(self, split: str) -> tuple[AuthoredRow, ...]:
        """Select a split without running any numerical evaluation."""
        return tuple(row for row in self.rows if row.split == split)


def _checked_file(name: str, expected: str) -> bytes:
    raw = (ROOT / name).read_bytes()
    if len(raw) > MAX_FIXTURE_BYTES or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('bundled lesson file differs from its frozen checksum')
    return raw


def load_fixture() -> LessonFixture:
    """Read only the checksum-pinned authored fixture."""
    return LessonFixture.model_validate_json(_checked_file('authored_chat.json', FIXTURE_SHA256))


def load_case_input(case_id: str) -> dict:
    """Read an independently tokenised, checksum-pinned exact generation prefix.

    This reference is derived only from public authored inputs, not model replies.
    Tokeniser identity is tokenizer.json SHA-256; template identity hashes the
    exact UTF-8 chat_template string in the admitted tokenizer_config.json.
    """
    reference = json.loads(_checked_file('authored_chat_inputs.json', CASE_INPUTS_SHA256))
    if (reference['fixture_revision'] != FIXTURE_SHA256 or reference['asset_revision'] != ASSET_REVISION
            or reference['tokeniser_revision'] != TOKENISER_REVISION
            or reference['template_revision'] != TEMPLATE_REVISION):
        raise ValueError('case preparation reference has changed identity')
    if case_id not in reference['cases']:
        raise ValueError('unknown case preparation reference')
    return reference['cases'][case_id]


def fixture_digest() -> str:
    """Verify the bundled fixture before returning its declared identity."""
    _checked_file('authored_chat.json', FIXTURE_SHA256)
    return FIXTURE_SHA256


def training_messages() -> list[dict]:
    """The optimiser inbox contains only the four training families."""
    return [{'id': r.id, 'family': r.family, 'messages': r.messages()}
            for r in load_fixture().rows_for('train')]


def train_order_revision() -> str:
    return digest([r.id for r in load_fixture().rows_for('train')])


def split_revision() -> str:
    return digest([(r.id, r.family, r.split) for r in load_fixture().rows])


class FixturePreview(Strict):
    version: Literal['authored-qwen-v1'] = 'authored-qwen-v1'
    revision: Digest
    rows: Annotated[tuple[AuthoredRow, ...], Field(min_length=4, max_length=4)]

    @model_validator(mode='after')
    def train_only(self):
        if any(row.split != 'train' for row in self.rows):
            raise ValueError('setup previews training rows only')
        return self


def setup_fixture() -> FixturePreview:
    """Keep held-back examples out of the passive setup payload."""
    return FixturePreview(revision=fixture_digest(), rows=load_fixture().rows_for('train'))


class LocalAssetRequest(Strict):
    pass


class DownloadRequest(Strict):
    acknowledge: bool

    @model_validator(mode='after')
    def acknowledged(self):
        if not self.acknowledge:
            raise ValueError('explicit acknowledgement required')
        return self


class PrepareRequest(Strict):
    asset_revision: Digest


class DeviceCheckRequest(Strict):
    asset_revision: Digest
    device: Device


class StartRequest(Strict):
    preparation_revision: Digest
    device: Device


class AssetStatus(Strict):
    status: Literal['missing', 'candidate', 'ready', 'invalid']
    upstream_revision: Literal['c1899de289a04d12100db370d81485cdf75e47ca'] = UPSTREAM_REVISION
    bytes: Literal[1519207673] = ASSET_BYTES
    licence: Literal['Apache-2.0'] = 'Apache-2.0'
    asset_revision: Digest | None = None

    @model_validator(mode='after')
    def receipt_required(self):
        if (self.status == 'ready') != (self.asset_revision is not None):
            raise ValueError('only ready assets carry an admitted content revision')
        if self.status == 'ready' and self.asset_revision != ASSET_REVISION:
            raise ValueError('ready asset differs from the sole admitted base')
        return self


class DeviceAdmission(Strict):
    """A current-session receipt, validated against live profile/session by the caller.

    Evidence is a digest of the actual local test record, not proof by syntax.
    Task 2 checks its file and reruns path-specific probes before calling verify_admission.
    """
    system: Literal['Darwin']
    machine: Literal['arm64']
    macos_version: Literal['15.6.1']
    hardware: Literal['Apple M2 Max']
    device: Device
    runtime_revision: Digest
    guard_policy_revision: Digest
    profile_revision: Digest
    session_revision: Digest
    evidence_revision: Digest
    asset_revision: Digest
    native_device_verified: bool
    guard_boundary_verified: bool
    parent_backstop_verified: bool
    resource_checks_verified: bool

    @model_validator(mode='after')
    def verified_environment(self):
        if (self.runtime_revision != RUNTIME_SHA256 or self.guard_policy_revision != GUARD_POLICY_SHA256
                or self.asset_revision != ASSET_REVISION or not all((self.native_device_verified,
                self.guard_boundary_verified, self.parent_backstop_verified, self.resource_checks_verified))):
            raise ValueError('unsupported or unverified current device/guard policy')
        return self


def verify_admission(record: DeviceAdmission, *, current_session_revision: str,
                     current_profile_revision: str) -> None:
    """Reject stale sessions and relocated/changed live sandbox profiles."""
    if not isinstance(record, DeviceAdmission):
        raise ValueError('live DeviceAdmission required; historical device checks cannot authorise execution')
    if record.session_revision != current_session_revision or record.profile_revision != current_profile_revision:
        raise ValueError('stale device admission or changed live profile')


class DeviceCheck(Strict):
    """Historical explicit probe: queue eligibility, never live execution authority.

    The registry checks trusted history/source receipts and current dependencies.
    These bounded fields alone do not prove that a probe or numerical run occurred.
    profile/session identify the completed check; guard_policy identifies policy.
    """
    scope: Literal['queue-eligibility-only']
    system: Literal['Darwin']
    machine: Literal['arm64']
    macos_version: Literal['15.6.1']
    hardware: Literal['Apple M2 Max']
    device: Device
    observed_device: Device
    dtype: Literal['float32']
    probe_result: Finite
    app_instance_revision: Digest
    source_revision: Digest
    # Separately reviewed lightweight helper, distinct from numerical worker source.
    probe_revision: Digest
    numerical_history_revision: Digest
    runtime_revision: Digest
    guard_policy_revision: Digest
    profile_revision: Digest
    session_revision: Digest
    evidence_revision: Digest
    asset_revision: Digest
    native_device_verified: bool
    guard_boundary_verified: bool
    parent_backstop_verified: bool
    resource_checks_verified: bool
    model_opened: bool
    training_performed: bool
    inference_available: bool

    @model_validator(mode='after')
    def checked_scope(self):
        if (self.runtime_revision != RUNTIME_SHA256 or self.guard_policy_revision != GUARD_POLICY_SHA256
                or self.asset_revision != ASSET_REVISION or self.device != self.observed_device
                or not all((self.native_device_verified, self.guard_boundary_verified,
                            self.parent_backstop_verified, self.resource_checks_verified))
                or any((self.model_opened, self.training_performed, self.inference_available))):
            raise ValueError('device check must be the supported verified lightweight probe only')
        return self


class DeviceStatus(Strict):
    """Ready means checked queue eligibility; execution needs fresh DeviceAdmission."""
    device: Device
    status: Literal['unavailable', 'ready']
    reason: Text
    evidence_revision: Digest | None = None
    runtime_revision: Digest | None = None
    # Historical check profile, not the stable guard_policy_revision.
    guard_revision: Digest | None = None
    resource_scope: Text
    check: DeviceCheck | None = None

    @model_validator(mode='after')
    def current_evidence(self):
        if self.status == 'ready':
            if self.check is None or (self.check.device, self.check.evidence_revision,
                    self.check.runtime_revision, self.check.profile_revision) != (
                    self.device, self.evidence_revision, self.runtime_revision, self.guard_revision):
                raise ValueError('ready requires its matching checked queue eligibility receipt')
        elif any(value is not None for value in (self.check, self.evidence_revision,
                                                  self.runtime_revision, self.guard_revision)):
            raise ValueError('unavailable status cannot retain cached check evidence')
        return self


class Setup(Strict):
    fixture: FixturePreview
    assets: AssetStatus
    training_tools: Literal['unavailable', 'ready']
    devices: Annotated[tuple[DeviceStatus, ...], Field(min_length=2, max_length=2)]

    @model_validator(mode='after')
    def both_devices(self):
        if {d.device for d in self.devices} != {'cpu', 'mps'}:
            raise ValueError('report each candidate device once')
        for device in self.devices:
            if device.status == 'ready' and (self.training_tools != 'ready'
                    or self.assets.status != 'ready' or device.check is None
                    or device.check.asset_revision != self.assets.asset_revision):
                raise ValueError('queue eligibility requires ready assets and tools with matching revisions')
        return self


def default_setup() -> Setup:
    """A passive absent-data response; later admission supplies checked readiness."""
    return Setup(fixture=setup_fixture(), assets=AssetStatus(status='missing'),
                 training_tools='unavailable', devices=tuple(DeviceStatus(
                     device=d, status='unavailable', reason='The training device has not been explicitly checked in this app session.',
                     resource_scope='Sampled child RSS and MPS driver bytes are separate observations, not hard allocation bounds.')
                     for d in ('cpu', 'mps')))


class SourceSpan(Strict):
    """Inclusive start/exclusive end UTF-8 byte offsets in the named source.

    Template spans refer to rendered template bytes; passage spans name the marker.
    """
    role: Literal['system', 'user', 'assistant', 'wrapper', 'padding']
    source: Literal['system', 'passage', 'question', 'reference', 'template', 'padding']
    token_start: Annotated[int, Field(ge=0, le=2048)]
    token_end: Annotated[int, Field(ge=1, le=2048)]
    passage_marker: Literal['1', '2'] | None = None
    start: Annotated[int, Field(ge=0, le=8192)]
    end: Annotated[int, Field(ge=0, le=8192)]

    @model_validator(mode='after')
    def order(self):
        if self.token_end - self.token_start != self.end - self.start:
            raise ValueError('source and token byte intersections must have equal lengths')
        if self.end <= self.start:
            raise ValueError('source span must contain actual UTF-8 bytes')
        allowed = {'system': {'system'}, 'user': {'passage', 'question'},
                   'assistant': {'reference', 'template'}, 'wrapper': {'template'}, 'padding': {'padding'}}
        if self.source not in allowed[self.role] or ((self.source == 'passage') != (self.passage_marker is not None)):
            raise ValueError('role/source mismatch or ambiguous passage marker')
        return self


class TokenSources(Strict):
    """Partition one token's original UTF-8 bytes, including mixed boundaries.

    Decoded token texts for display may contain replacement characters for partial Unicode
    code points; byte_length is the original token bytes, not that display length.
    """
    byte_length: Annotated[int, Field(ge=1, le=2048)]
    intersections: Annotated[tuple[SourceSpan, ...], Field(min_length=1, max_length=16)]

    @model_validator(mode='after')
    def exact_partition(self):
        cursor = 0
        for part in self.intersections:
            if part.token_start != cursor:
                raise ValueError('token provenance must partition every byte exactly once')
            cursor = part.token_end
        if cursor != self.byte_length:
            raise ValueError('token provenance is incomplete or extends past the token')
        return self


class PreparedRow(Strict):
    id: CaseId
    split: Split
    input_ids: Annotated[tuple[Token, ...], Field(min_length=3, max_length=128)]
    pieces: Annotated[tuple[str, ...], Field(min_length=3, max_length=128)]
    spans: Annotated[tuple[TokenSources, ...], Field(min_length=3, max_length=128)]
    labels: Annotated[tuple[int, ...], Field(min_length=3, max_length=128)]
    assistant_start: Annotated[int, Field(ge=1, le=126)]
    assistant_end: Annotated[int, Field(ge=2, le=128)]

    @model_validator(mode='after')
    def target_positions(self):
        authored = next((r for r in load_fixture().rows if r.id == self.id), None)
        if authored is None or authored.split != self.split:
            raise ValueError('prepared train/held-back identity differs from the frozen row')
        n = len(self.input_ids)
        if not (n == len(self.labels) == len(self.pieces) == len(self.spans)):
            raise ValueError('token texts, sources and unshifted labels must match actual positions')
        start, end = self.assistant_start, self.assistant_end
        if end > n or end - start < 2 or self.input_ids[end - 1] != EOS:
            raise ValueError('require at least one answer token and one terminator')
        for j, (token, label, sources) in enumerate(zip(self.input_ids, self.labels, self.spans)):
            if start <= j < end:
                if label != token:
                    raise ValueError('answer labels select actual token j predicted by j-1')
                if j == end - 1:
                    if token != EOS or self.pieces[j] != '<|im_end|>' or any(
                            (p.role, p.source) != ('assistant', 'template') for p in sources.intersections):
                        raise ValueError('terminator must be the exact template closing marker')
                elif token >= 151643 or any((p.role, p.source) != ('assistant', 'reference')
                                          for p in sources.intersections):
                    raise ValueError('answer content requires ordinary vocabulary and reference provenance')
            elif label != -100:
                raise ValueError('prefix, wrappers and padding must be masked')
            for span in sources.intersections:
                if not start <= j < end and span.source == 'reference':
                    raise ValueError('reference content cannot be silently masked')
                if token >= 151643 and span.source not in ('template', 'padding'):
                    raise ValueError('control IDs require template or padding provenance')
                if span.source == 'passage' and span.passage_marker not in {p.marker for p in authored.passages}:
                    raise ValueError('passage marker does not belong to this authored row')
                source_text = {'system': authored.system, 'question': authored.question,
                               'reference': authored.reference}.get(span.source)
                if span.source == 'passage':
                    source_text = next(p.text for p in authored.passages if p.marker == span.passage_marker)
                if source_text is not None and span.end > len(source_text.encode('utf-8')):
                    raise ValueError('UTF-8 source span extends past the named source')
        if any(len(piece.encode()) > 2048 for piece in self.pieces):
            raise ValueError('oversized token text')
        return self


class OmittedRow(Strict):
    id: CaseId
    reason: Text


class Preparation(Strict):
    preparation_revision: Digest
    asset_revision: Digest
    fixture_revision: Digest
    tokeniser_revision: Digest
    template_revision: Digest
    generation_revision: Digest
    rows: Annotated[tuple[PreparedRow, ...], Field(max_length=10)]
    omitted: Annotated[tuple[OmittedRow, ...], Field(max_length=10)]

    @model_validator(mode='after')
    def unique_rows(self):
        if self.asset_revision != ASSET_REVISION or self.fixture_revision != FIXTURE_SHA256:
            raise ValueError('published preparation differs from the fixed base or fixture')
        ids = [r.id for r in self.rows] + [r.id for r in self.omitted]
        if len(ids) != len(set(ids)):
            raise ValueError('preparation repeats an accepted or omitted case')
        return self


class RunIdentity(Strict):
    asset_revision: Digest
    preparation_revision: Digest
    fixture_revision: Literal['f19d85d4196ee07840a9e4568ab7a1f492aaab77c3254391ce0c25be0185c812']
    rubric_revision: Literal['f3931f1b9f56814065afc96c0aa44bab2f741c57be021925ca95fe8ff385b87d']
    tokeniser_revision: Digest
    template_revision: Digest
    generation_revision: Digest
    train_order_revision: Digest
    split_revision: Digest
    runtime_revision: Digest
    guard_revision: Digest
    recipe_revision: Digest
    objective: Literal['answer-only-unshifted-labels-v1']
    device: Device

    @model_validator(mode='after')
    def fixed_recipe(self):
        if (self.asset_revision != ASSET_REVISION or self.tokeniser_revision != TOKENISER_REVISION
                or self.template_revision != TEMPLATE_REVISION or self.train_order_revision != train_order_revision()
                or self.split_revision != split_revision()
                or self.recipe_revision != RECIPE_SHA256 or self.runtime_revision != RUNTIME_SHA256):
            raise ValueError('run identity differs from the fixed recipe/runtime')
        return self


class Coordinate(Strict):
    parameter: Literal['base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight']
    shape: tuple[Literal[2048], Literal[8]]
    indices: tuple[Annotated[int, Field(ge=0, lt=2048)], Annotated[int, Field(ge=0, lt=8)]]
    target_position: Annotated[int, Field(ge=1, le=127)]
    target_token_id: Token
    before: Finite
    raw_gradient: Finite
    clip_scale: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    effective_gradient: Finite
    first_moment: Finite
    second_moment: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    optimiser_step: Annotated[int, Field(ge=1, le=40)]
    after: Finite
    probability_before: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    probability_after: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class Checkpoint(Strict):
    run_id: RunId
    step: Step
    next_cursor: Step
    identity: RunIdentity
    checkpoint_revision: Digest
    format: Literal['safetensors']
    optimiser: Literal['empty', 'adamw']
    capture: Coordinate | None
    capture_unavailable_reason: Text | None
    # Derived from the completed checked descriptor, outside the native manifest.
    file_bytes: Annotated[int, Field(ge=1, le=16 * 1024 * 1024)] | None = None
    file_bytes_unavailable_reason: Text | None = 'File size was not recorded in this evidence.'

    @model_validator(mode='after')
    def complete_step(self):
        if (self.file_bytes is None) != (self.file_bytes_unavailable_reason is not None):
            raise ValueError('absent file size requires its reason; observed size has no absence reason')
        if (self.step not in RECIPE['save_steps'] and self.step not in STOP_SAVE_STEPS) or self.next_cursor != self.step:
            raise ValueError('checkpoint step/cursor must match the fixed completed cadence or a save at Stop')
        if (self.step == 0) != (self.optimiser == 'empty'):
            raise ValueError('only step zero has empty optimiser state')
        if self.capture is not None and (self.step != 1 or self.capture.optimiser_step != self.step):
            raise ValueError('the nominated update capture belongs only to step one')
        if (self.capture is None) != (self.capture_unavailable_reason is not None):
            raise ValueError('absent capture requires its reason')
        return self


Verdict = Literal['pass', 'fail', 'not_applicable', 'unreviewed']


class RubricScores(Strict):
    one_sentence: Verdict
    fact_supported: Verdict
    citation_membership: Verdict
    citation_support: Verdict
    abstention: Verdict


class ReplyArm(Strict):
    status: Literal['complete', 'incomplete', 'timeout', 'stopped', 'unavailable']
    reply: Annotated[str, StringConstraints(max_length=8192)] | None
    reason: Text | None
    loss: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None
    valid_labels: Annotated[int, Field(ge=0, le=128)]
    scores: RubricScores | None
    scores_unavailable_reason: Text | None
    loss_unavailable_reason: Text | None

    @model_validator(mode='after')
    def outcome(self):
        if (self.scores is None) != (self.scores_unavailable_reason is not None):
            raise ValueError('missing scores require a specific reason')
        if (self.loss is None) != (self.loss_unavailable_reason is not None):
            raise ValueError('missing loss requires a specific reason')
        if self.status == 'complete' and (self.reply is None or self.reason is not None):
            raise ValueError('complete reply requires actual text and no failure reason')
        if self.status != 'complete' and self.reason is None:
            raise ValueError('noncomplete operation requires a reason')
        if self.status in ('timeout', 'stopped', 'unavailable') and self.scores is not None:
            raise ValueError('operational failure has no invented rubric verdict')
        if self.loss is not None and self.valid_labels == 0:
            raise ValueError('measured loss requires a nonzero denominator')
        return self


class ObservedInput(Strict):
    """Hashes are computed independently from each reopened arm's actual input.

    Exact prompt text/markers come from fixture case lookup, pinned by fixture_revision;
    hashes cover complete rendered UTF-8 bytes and canonical full token-ID arrays.
    """
    rendered_prompt: Annotated[str, StringConstraints(min_length=1, max_length=8192)]
    input_ids: Annotated[tuple[Token, ...], Field(min_length=1, max_length=128)]
    prompt_revision: Digest
    ids_revision: Digest
    template_revision: Digest
    tokeniser_revision: Digest


    @model_validator(mode='after')
    def actual_input_hashes(self):
        if len(self.rendered_prompt.encode('utf-8')) > 8192:
            raise ValueError('rendered prompt exceeds its byte envelope')
        if (self.prompt_revision != hashlib.sha256(self.rendered_prompt.encode('utf-8')).hexdigest()
                or self.ids_revision != digest(list(self.input_ids))):
            raise ValueError('observed input bytes/IDs differ from their recorded hashes')
        return self


class ComparedCase(Strict):
    id: CaseId
    split: Literal['validation', 'final']
    base_input: ObservedInput | None
    tuned_input: ObservedInput | None
    base: ReplyArm
    tuned: ReplyArm

    @model_validator(mode='after')
    def fixed_case_and_inputs(self):
        authored = next((r for r in load_fixture().rows if r.id == self.id), None)
        if authored is None or authored.split != self.split or authored.split == 'train':
            raise ValueError('comparison case is not a frozen held-back case')
        expected = load_case_input(self.id)
        for arm, observed in ((self.base, self.base_input), (self.tuned, self.tuned_input)):
            if observed is not None and (observed.rendered_prompt != expected['rendered_prompt']
                    or list(observed.input_ids) != expected['input_ids']
                    or observed.template_revision != TEMPLATE_REVISION
                    or observed.tokeniser_revision != TOKENISER_REVISION):
                raise ValueError('observed prefix/IDs do not belong to this frozen authored case')
            if observed is None and arm.status in ('complete', 'incomplete'):
                raise ValueError('an observed reply requires its actual input identity')
        if self.base_input is not None and self.tuned_input is not None and self.base_input != self.tuned_input:
            raise ValueError('actual base/tuned prompt bytes, IDs or tokenisation differ')
        return self

    def authored_source(self) -> AuthoredRow:
        """Bounded source/markers/reference lookup without running a model."""
        return next(r for r in load_fixture().rows if r.id == self.id)


class SplitMetric(Strict):
    split: Literal['validation', 'final']
    arm: Literal['base', 'tuned']
    contributing_rows: Annotated[int, Field(ge=0, le=4)]
    contributing_labels: Annotated[int, Field(ge=0, le=512)]
    row_mean_loss: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None
    token_mean_loss: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None
    unavailable_reason: Text | None


class Comparison(Strict):
    run_id: RunId
    receipt_revision: Digest
    identity: RunIdentity
    final_step: Literal[12]
    checkpoint_revision: Digest
    evaluated_runtime_revision: Digest
    decoding_revision: Digest
    cases: Annotated[tuple[ComparedCase, ...], Field(min_length=6, max_length=6)]
    split_metrics: Annotated[tuple[SplitMetric, ...], Field(min_length=4, max_length=4)]

    @model_validator(mode='after')
    def fixed_experiment(self):
        if self.evaluated_runtime_revision != RUNTIME_SHA256 or self.decoding_revision != DECODING_SHA256:
            raise ValueError('comparison runtime/decoding differs from the frozen policy')
        expected = [(r.id, r.split) for r in load_fixture().rows if r.split != 'train']
        if [(c.id, c.split) for c in self.cases] != expected:
            raise ValueError('comparison requires every frozen held-back case in order')
        for case in self.cases:
            for observed in (case.base_input, case.tuned_input):
                if observed is not None and (observed.template_revision != self.identity.template_revision
                        or observed.tokeniser_revision != self.identity.tokeniser_revision):
                    raise ValueError('observed input differs from admitted tokeniser/template')
        expected_metrics = [(split, arm) for split in ('validation', 'final') for arm in ('base', 'tuned')]
        if [(m.split, m.arm) for m in self.split_metrics] != expected_metrics:
            raise ValueError('comparison requires each split/arm metric once')
        for metric in self.split_metrics:
            rows = [getattr(c, metric.arm) for c in self.cases if c.split == metric.split
                    and getattr(c, metric.arm).loss is not None]
            labels = sum(r.valid_labels for r in rows)
            if metric.contributing_rows != len(rows) or metric.contributing_labels != labels:
                raise ValueError('split denominator disagrees with actual contributing cases')
            if not rows:
                if metric.row_mean_loss is not None or metric.token_mean_loss is not None or not metric.unavailable_reason:
                    raise ValueError('unavailable split measurements require a reason')
            elif (metric.unavailable_reason is not None or metric.row_mean_loss is None or metric.token_mean_loss is None
                  or abs(metric.row_mean_loss - sum(r.loss for r in rows)/len(rows)) > 2e-5
                  or abs(metric.token_mean_loss - sum(r.loss*r.valid_labels for r in rows)/labels) > 2e-5):
                raise ValueError('split loss disagrees with its row/token denominator')
        return self


class ComparisonResponse(Strict):
    run_id: RunId
    status: Literal['pending', 'running', 'failed', 'available']
    reason: Text | None
    result: Comparison | None

    @model_validator(mode='after')
    def availability(self):
        if self.status == 'available':
            if self.result is None or self.reason is not None or self.result.run_id != self.run_id:
                raise ValueError('available result must belong to the requested run')
        elif self.result is not None or not self.reason:
            raise ValueError('pending/failed evaluation requires a reason, not a result')
        return self


class DownloadStarted(Strict):
    """Group is lesson-owned; download IDs are DownloadService UUID hex[:12].

    Consumers use existing GET /api/downloads/{id} dictionaries as authoritative
    transfer status; this response does not duplicate their changing progress DTO.
    """
    group_id: RunId
    job_id: RunId
    download_ids: Annotated[tuple[RunId, ...], Field(min_length=9, max_length=9)]
    status: Literal['queued']

    @model_validator(mode='after')
    def unique_transfers(self):
        if len(set(self.download_ids)) != 9:
            raise ValueError('each pinned asset has a distinct transfer')
        return self


def contract_examples() -> dict:
    """Return synthetic schema examples; these are never a measured result."""
    import copy
    h = 'a' * 64
    row = dict(id='cedar-sensor', split='train', input_ids=[1, 2, 42, EOS],
               pieces=['prefix', 'wrapper', 'answer', '<|im_end|>'], labels=[-100, -100, 42, EOS],
               spans=[dict(byte_length=1,intersections=[dict(role=r, source=source, start=0, end=1,token_start=0,token_end=1)]) for r, source in
                      [('system', 'system'), ('wrapper', 'template'),
                       ('assistant', 'reference'), ('assistant', 'template')]],
               assistant_start=2, assistant_end=4)
    identity = dict(asset_revision=ASSET_REVISION, preparation_revision=h,
                    fixture_revision=FIXTURE_SHA256, rubric_revision=RUBRIC_SHA256,
                    tokeniser_revision=TOKENISER_REVISION, template_revision=TEMPLATE_REVISION, generation_revision=h,
                    train_order_revision=train_order_revision(), split_revision=split_revision(),
                    runtime_revision=RUNTIME_SHA256, guard_revision=h, recipe_revision=RECIPE_SHA256,
                    objective='answer-only-unshifted-labels-v1', device='cpu')
    arm = dict(status='complete', reply='Schema illustration only.', reason=None, loss=0.5,
               valid_labels=2, scores={key: 'unreviewed' for key in RubricScores.model_fields},
               scores_unavailable_reason=None, loss_unavailable_reason=None)
    def observed(case_id):
        value = load_case_input(case_id)
        return dict(**value, prompt_revision=hashlib.sha256(value['rendered_prompt'].encode()).hexdigest(),
                    ids_revision=digest(value['input_ids']),template_revision=TEMPLATE_REVISION,
                    tokeniser_revision=TOKENISER_REVISION)
    comparison = dict(run_id='abcdef123456', receipt_revision=h, identity=identity,
        final_step=12, checkpoint_revision=h, evaluated_runtime_revision=RUNTIME_SHA256,
        decoding_revision=DECODING_SHA256,
        cases=[dict(id=r.id, split=r.split, base_input=observed(r.id), tuned_input=observed(r.id),
                    base=copy.deepcopy(arm), tuned=copy.deepcopy(arm))
               for r in load_fixture().rows if r.split != 'train'],
        split_metrics=[dict(split=split, arm=a, contributing_rows=n, contributing_labels=n*2,
                            row_mean_loss=0.5, token_mean_loss=0.5, unavailable_reason=None)
                       for split,n in [('validation',2),('final',4)] for a in ['base','tuned']])
    checkpoint=dict(run_id='abcdef123456', step=0, next_cursor=0, identity=identity,
                checkpoint_revision=h, format='safetensors', optimiser='empty', capture=None,
                capture_unavailable_reason='No update has occurred.')
    captured=copy.deepcopy(checkpoint)
    captured.update(step=1,next_cursor=1,optimiser='adamw',capture_unavailable_reason=None,
        capture=dict(parameter=CAPTURE_PARAMETER,shape=[2048,8],indices=[627,7],target_position=2,
                     target_token_id=42,before=0.0,raw_gradient=-0.1,clip_scale=0.1,
                     effective_gradient=-0.01,first_moment=-0.001,second_moment=0.0000001,
                     optimiser_step=1,after=0.0002,probability_before=0.5,probability_after=0.6))
    admission=dict(system='Darwin',machine='arm64',macos_version='15.6.1',hardware='Apple M2 Max',device='cpu',
        runtime_revision=RUNTIME_SHA256,guard_policy_revision=GUARD_POLICY_SHA256,profile_revision=h,
        session_revision=h,evidence_revision=h,asset_revision=ASSET_REVISION,native_device_verified=True,
        guard_boundary_verified=True,parent_backstop_verified=True,resource_checks_verified=True)
    return dict(prepared_row=row, preparation=dict(preparation_revision=h, asset_revision=ASSET_REVISION,
                fixture_revision=FIXTURE_SHA256, tokeniser_revision=TOKENISER_REVISION, template_revision=TEMPLATE_REVISION,
                generation_revision=h, rows=[{**copy.deepcopy(row), 'id':r.id}
                    for r in load_fixture().rows_for('train')], omitted=[]), identity=identity, checkpoint=checkpoint,
                run_evidence=dict(run_id='abcdef123456', identity=identity,
                                  revision=h, saved_steps=[0], comparison_status='unavailable',
                                  comparison_reason='Evaluation has not run.'),comparison=comparison,
                comparison_pending=dict(run_id='abcdef123456',status='pending',reason='Evaluation has not run.',result=None),
                comparison_available=dict(run_id='abcdef123456',status='available',reason=None,result=copy.deepcopy(comparison)),
                download_started=dict(group_id='abcdef123456',job_id='abcdef123457',
                    download_ids=[f'{i:012x}' for i in range(1,10)],status='queued'),
                local_verified=AssetStatus(status='ready',asset_revision=ASSET_REVISION).model_dump(),
                device_admission=admission,
                device_check=dict(**admission,scope='queue-eligibility-only',observed_device='cpu',
                    dtype='float32',probe_result=2.0,app_instance_revision=h,source_revision=h,
                    probe_revision=h,numerical_history_revision=h,model_opened=False,training_performed=False,
                    inference_available=False),
                step_evidence=dict(checkpoint=captured,row=copy.deepcopy(row),targets=[
                    dict(target_position=j,predicted_by=j-1,token_id=t,probability=0.5,nll=0.6931471805599453)
                    for j,t in [(2,42),(3,EOS)]],native_loss=0.6931471805599453,unavailable_reason=None,
                    resources=dict(child_rss_bytes=100,mps_driver_bytes=None,mps_active_bytes=None,
                                   elapsed_seconds=1.0,sample_interval_ms=125,device='cpu')))


class Rubric(Strict):
    version: Literal['authored-qwen-rubric-v1']
    dimensions: tuple[Literal['one_sentence', 'fact_supported', 'citation_membership',
                              'citation_support', 'abstention'], ...]
    instructions: dict[str, Text]
    semantic_review: Text
    operational_statuses: tuple[Literal['complete', 'incomplete', 'timeout', 'stopped', 'unavailable'], ...]

    @model_validator(mode='after')
    def dimensions_match(self):
        if set(self.dimensions) != set(RubricScores.model_fields) or len(self.dimensions) != 5:
            raise ValueError('rubric dimensions differ from the frozen score contract')
        if set(self.instructions) != set(self.dimensions):
            raise ValueError('each score dimension requires its own instruction')
        if len(set(self.operational_statuses)) != 5:
            raise ValueError('operational statuses must be distinct from correctness')
        return self


def load_rubric() -> Rubric:
    """Read the separately pinned literal-check and semantic-review rubric."""
    return Rubric.model_validate_json(_checked_file('authored_chat_rubric.json', RUBRIC_SHA256))


def rubric_digest() -> str:
    """Verify rubric bytes before supplying their identity."""
    _checked_file('authored_chat_rubric.json', RUBRIC_SHA256)
    return RUBRIC_SHA256


def training_inbox(preparation: Preparation) -> tuple[PreparedRow, ...]:
    """Require exactly the authored training rows, never held-back examples."""
    if preparation.asset_revision != ASSET_REVISION or preparation.fixture_revision != FIXTURE_SHA256:
        raise ValueError('prepared fixture revision differs')
    expected = [r.id for r in load_fixture().rows_for('train')]
    if (any(r.split != 'train' for r in preparation.rows)
            or [r.id for r in preparation.rows] != expected or preparation.omitted):
        raise ValueError('training inbox requires all four train rows and no held-back or omitted rows')
    return preparation.rows


# These are measured values read from a native open receipt, not estimates.
# Bounds cap public record size; validators check fixed architecture relationships.
InventoryCount = Annotated[int, Field(ge=1, le=2_000_000_000)]
TiedName = Literal['model.embed_tokens.weight', 'lm_head.weight']


class StoredAlias(Strict):
    dtype: Literal['BF16']
    shape: tuple[Annotated[int, Field(ge=151936, le=151936)], Annotated[int, Field(ge=1024, le=1024)]]
    data_offsets: tuple[Annotated[int, Field(ge=0, le=ASSET_BYTES)],
                        Annotated[int, Field(ge=0, le=ASSET_BYTES)]]

    @model_validator(mode='after')
    def byte_length(self):
        if self.data_offsets[1] - self.data_offsets[0] != self.shape[0] * self.shape[1] * 2:
            raise ValueError('stored alias offsets must span its actual BF16 elements')
        return self


class NativeBaseInventory(Strict):
    architecture: Literal['Qwen3ForCausalLM']
    layers: Annotated[int, Field(ge=28, le=28)]
    hidden_size: Annotated[int, Field(ge=1024, le=1024)]
    vocab_size: Annotated[int, Field(ge=151936, le=151936)]
    head_dim: Annotated[int, Field(ge=128, le=128)]
    query_heads: Annotated[int, Field(ge=16, le=16)]
    key_value_heads: Annotated[int, Field(ge=8, le=8)]
    stored_dtype_elements: Annotated[dict[Literal['BF16'], InventoryCount], Field(min_length=1, max_length=1)]
    stored_tensor_count: Annotated[int, Field(ge=1, le=1024)]
    unique_live_elements: InventoryCount
    live_named_elements_including_alias: InventoryCount
    unique_live_tensors: Annotated[int, Field(ge=1, le=1024)]
    tied_live_names: tuple[Literal['model.embed_tokens.weight'], Literal['lm_head.weight']]
    tied_live_object_and_storage: bool
    stored_tied_aliases: Annotated[dict[TiedName, StoredAlias], Field(min_length=2, max_length=2)]

    @model_validator(mode='after')
    def tied_counts(self):
        alias_elements = self.vocab_size * self.hidden_size
        if (not self.tied_live_object_and_storage
                or self.live_named_elements_including_alias != self.unique_live_elements + alias_elements
                or sum(self.stored_dtype_elements.values()) != self.live_named_elements_including_alias
                or self.stored_tensor_count != self.unique_live_tensors + 1):
            raise ValueError('stored and live tied inventories disagree')
        payload_bytes = sum(self.stored_dtype_elements.values()) * 2
        aliases = tuple(self.stored_tied_aliases.values())
        if (self.unique_live_elements < alias_elements + self.unique_live_tensors - 1
                or self.stored_tensor_count < len(aliases)
                or sum(alias.data_offsets[1] - alias.data_offsets[0] for alias in aliases) > payload_bytes
                or any(alias.data_offsets[1] > payload_bytes for alias in aliases)):
            raise ValueError('inventory payload must contain its unique tensors and both stored aliases')
        left, right = (self.stored_tied_aliases[name] for name in self.tied_live_names)
        if max(left.data_offsets[0], right.data_offsets[0]) < min(left.data_offsets[1], right.data_offsets[1]):
            raise ValueError('stored aliases must occupy separate stored ranges')
        return self


AdapterName = Annotated[str, StringConstraints(max_length=128,
    pattern=r'^base_model\.model\.model\.layers\.([0-9]|1[0-9]|2[0-7])\.self_attn\.(q_proj|v_proj)\.lora_[AB]\.default\.weight$')]


class NativeAdapterInventory(Strict):
    trainable_tensors: Annotated[int, Field(ge=1, le=112)]
    trainable_elements: InventoryCount
    dtype: Literal['float32']
    device: Device
    named_shapes: Annotated[dict[AdapterName, tuple[Annotated[int, Field(ge=1, le=2048)],
                                                   Annotated[int, Field(ge=1, le=2048)]]],
                             Field(min_length=112, max_length=112)]

    @model_validator(mode='before')
    @classmethod
    def json_shapes(cls, value):
        if isinstance(value, dict) and isinstance(value.get('named_shapes'), dict):
            return {**value, 'named_shapes': {name: tuple(shape) if isinstance(shape, list) else shape
                                            for name, shape in value['named_shapes'].items()}}
        return value

    @model_validator(mode='after')
    def actual_named_shapes(self):
        expected = {f'base_model.model.model.layers.{layer}.self_attn.{projection}.lora_{arm}.default.weight':
                    (8, 1024) if arm == 'A' else (2048 if projection == 'q_proj' else 1024, 8)
                    for layer in range(28) for projection in ('q_proj', 'v_proj') for arm in ('A', 'B')}
        if (self.named_shapes != expected or self.trainable_tensors != len(self.named_shapes)
                or self.trainable_elements != sum(a*b for a,b in self.named_shapes.values())):
            raise ValueError('adapter inventory differs from the fixed named recipe')
        return self


class NativeOpenObservation(Strict):
    """Read-only saved observation of one native open; does not authorise execution.

    The final three fields map the native open reply directly. Outer provenance is
    supplied by the owning controller and verified by the dedicated saved reader.
    """
    run_id: RunId
    identity: RunIdentity
    observation_revision: Digest
    source_revision: Digest
    inventory: NativeBaseInventory
    frozen_parameters_digest: Digest
    adapter_inventory: NativeAdapterInventory

    @model_validator(mode='after')
    def matching_device(self):
        if self.adapter_inventory.device != self.identity.device:
            raise ValueError('native inventory device differs from its owning run')
        return self


class RunEvidence(Strict):
    run_id: RunId
    identity: RunIdentity
    revision: Digest
    saved_steps: Annotated[tuple[Step, ...], Field(max_length=13)]
    comparison_status: Literal['pending', 'running', 'complete', 'incomplete', 'unavailable']
    comparison_reason: Text | None
    model_observation: NativeOpenObservation | None = None
    model_observation_unavailable_reason: Text | None = 'A native model-open observation was not recorded.'

    @model_validator(mode='after')
    def cadence(self):
        if (self.model_observation is None) != (self.model_observation_unavailable_reason is not None):
            raise ValueError('absent native observation requires its reason')
        if self.model_observation is not None and (self.model_observation.run_id != self.run_id
                or self.model_observation.identity != self.identity):
            raise ValueError('native observation belongs to another run or identity')
        if list(self.saved_steps) != sorted(set(self.saved_steps)) or any(
                step not in RECIPE['save_steps'] and step not in STOP_SAVE_STEPS for step in self.saved_steps):
            raise ValueError('saved step catalogue must follow the declared cadence or saves at Stop')
        if self.comparison_status in ('unavailable', 'incomplete') and not self.comparison_reason:
            raise ValueError('unavailable evidence needs a reason')
        return self


def contract_schemas() -> dict:
    """Export exact JSON schemas for independently implemented producers/readers.

    POST /runs still returns existing RunInfo. GET errors retain the existing
    LabError envelope; revision mismatch never substitutes a different selection.
    """
    return {name: cls.model_json_schema() for name, cls in {
        'setup': Setup, 'use_local': LocalAssetRequest, 'download': DownloadRequest,
        'prepare': PrepareRequest, 'start': StartRequest, 'preparation': Preparation,
        'run_identity': RunIdentity, 'checkpoint': Checkpoint, 'comparison': Comparison,
        'run_evidence': RunEvidence, 'step_evidence': StepEvidence,
        'resources': ResourceObservation, 'comparison_response': ComparisonResponse,
        'download_started': DownloadStarted, 'local_verified': AssetStatus,
        'device_admission': DeviceAdmission, 'device_check': DeviceCheck,
        'device_check_request': DeviceCheckRequest,
        'native_open_observation': NativeOpenObservation}.items()}


def disk_budget() -> dict:
    """Bound Gate 2 destination writes independently of an existing source copy.

    Two bundle-sized slots cover published and staged input. Up to thirteen
    retained checkpoints (five scheduled, eight saved at Stop) plus one atomic
    temporary use the measured sub-16-MiB cap.
    Six per-case/aggregate records and two bounded preparation envelopes reserve
    space before cleanup headroom. Caller must inspect every affected volume;
    export derivatives have a separate, not-yet-admitted budget.
    """
    components = {'asset_slots_bytes': 2 * ASSET_BYTES,
                  'checkpoint_slots_bytes': (len(RECIPE['save_steps']) + len(STOP_SAVE_STEPS) + 1)
                  * STAGE_LIMITS['checkpoint_bytes'],
                  'receipt_slots_bytes': 8 * MAX_RECEIPT_BYTES,
                  'cleanup_reserve_bytes': STAGE_LIMITS['cleanup_reserve_bytes']}
    return {**components, 'admission_required_bytes': sum(components.values()),
            'scope': 'gate2_lab_destination_peak_excludes_preexisting_source'}


class TargetMeasurement(Strict):
    """Actual target j is scored by logits at j−1, once, without shifting again."""
    target_position: Annotated[int, Field(ge=1, le=127)]
    predicted_by: Annotated[int, Field(ge=0, le=126)]
    token_id: Token
    probability: Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]
    nll: Annotated[float, Field(ge=0, allow_inf_nan=False)]

    @model_validator(mode='after')
    def causal_probability(self):
        import math
        if self.predicted_by != self.target_position - 1:
            raise ValueError('each label has exactly one causal predictor shift')
        if not math.isclose(-math.log(self.probability), self.nll, abs_tol=2e-5, rel_tol=2e-5):
            raise ValueError('probability and negative log probability disagree')
        return self


class ResourceObservation(Strict):
    """Observed scopes overlap on unified memory; no summed total is defined."""
    child_rss_bytes: Annotated[int, Field(ge=0)]
    mps_driver_bytes: Annotated[int, Field(ge=0)] | None
    mps_active_bytes: Annotated[int, Field(ge=0)] | None
    elapsed_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    sample_interval_ms: Literal[125]
    device: Device

    @model_validator(mode='after')
    def device_scope(self):
        if self.device == 'cpu' and (self.mps_driver_bytes is not None or self.mps_active_bytes is not None):
            raise ValueError('CPU observations cannot report MPS allocation')
        return self


class StepEvidence(Strict):
    """Saved exact input and native scalar; readers never calculate a new forward pass."""
    checkpoint: Checkpoint
    row: PreparedRow | None
    targets: Annotated[tuple[TargetMeasurement, ...], Field(max_length=128)]
    native_loss: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None
    unavailable_reason: Text | None
    resources: ResourceObservation | None

    @model_validator(mode='after')
    def loss_scope(self):
        if self.resources is not None and self.resources.device != self.checkpoint.identity.device:
            raise ValueError('resource device differs from the owning run')
        if self.row is None:
            if self.checkpoint.capture is not None:
                raise ValueError('capture requires its owning row and target evidence')
            if self.targets or self.native_loss is not None or self.unavailable_reason is None:
                raise ValueError('unavailable step measurements require a reason, not invented values')
            return self
        if self.checkpoint.step == 0:
            raise ValueError('step zero has no completed training update row')
        expected_row = load_fixture().rows_for('train')[(self.checkpoint.step - 1) % 4]
        if self.row.id != expected_row.id or self.row.split != 'train':
            raise ValueError('measured row differs from the owning update cursor')
        if self.resources is not None and self.resources.device != self.checkpoint.identity.device:
            raise ValueError('resource device differs from the owning run')
        capture = self.checkpoint.capture
        if capture is not None and (capture.target_position >= len(self.row.labels)
                or self.row.labels[capture.target_position] != capture.target_token_id):
            raise ValueError('before/after odds do not name the same scored target')
        expected = [(j, label) for j, label in enumerate(self.row.labels) if label != -100]
        if [(t.target_position, t.token_id) for t in self.targets] != expected:
            raise ValueError('measured targets differ from the selected prepared labels')
        if self.native_loss is None or self.unavailable_reason is not None:
            raise ValueError('a measured step requires its native loss')
        if capture is not None:
            selected = next(t for t in self.targets if t.target_position == capture.target_position)
            if abs(selected.probability - capture.probability_before) > 2e-5:
                raise ValueError('captured before odds differ from the same target measurement')
        mean = sum(t.nll for t in self.targets) / len(self.targets)
        if abs(mean - self.native_loss) > 2e-5:
            raise ValueError('native loss differs from the contributing target mean')
        return self
