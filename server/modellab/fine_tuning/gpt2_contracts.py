"""Strict metadata-only GPT-2 product contracts; no source access or model imports.

Task 2 owns authorisation, consent-before-read, source custody and rechecks.
Approval matching alone is never sufficient asset/preflight authorisation.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from typing import Annotated, ClassVar, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator

POLICY_VERSION = 'gpt2-local-product-v1'
NO_STORE_HEADERS = {'Cache-Control': 'no-store'}
SCAN_TTL_SECONDS = 900
ALLOWLIST = ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json',
             'special_tokens_map.json', 'generation_config.json', 'vocab.json', 'merges.txt',
             'split.json', 'metrics.json')
MAX_BUNDLE_BYTES = 512 * 1024 * 1024
FILE_LIMITS = {'config.json':65536, 'model.safetensors':497824776, 'tokenizer.json':8388608,
               'tokenizer_config.json':65536, 'special_tokens_map.json':65536, 'generation_config.json':65536,
               'vocab.json':8388608, 'merges.txt':4194304, 'split.json':1048576, 'metrics.json':1048576}

Digest = Annotated[str, StringConstraints(pattern=r'^[0-9a-f]{64}$')]
OpaqueID = Annotated[str, StringConstraints(pattern=r'^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$')]
CatalogueID = Annotated[str, StringConstraints(pattern=r'^[0-9a-f]{12}$')]
OperationID = Annotated[str, StringConstraints(pattern=r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')]
ShapeClass = Literal['development', 'standard124m']
RuntimeStatus = Literal['unchecked', 'ready', 'unavailable']
Positive = Annotated[int, Field(ge=1, le=262144)]
TokenID = Annotated[int, Field(ge=0, le=65535)]
FiniteLoss = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Duration = Annotated[float, Field(ge=0, le=1800, allow_inf_nan=False)]


def _piece(value: str) -> str:
    if len(value.encode('utf-8')) > 1024:
        raise ValueError('Token text exceeds 1024 UTF-8 bytes')
    return value


def _label(value: int) -> int:
    if value != -100 and not 0 <= value <= 65535:
        raise ValueError('Label must be an original ID or -100')
    return value


Piece = Annotated[str, StringConstraints(max_length=1024), AfterValidator(_piece)]
Label = Annotated[int, AfterValidator(_label)]


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True, validate_default=True)
    maximum_json_bytes: ClassVar[int] = 65536

    @model_validator(mode='after')
    def bounded_json(self):
        if len(self.model_dump_json().encode('utf-8')) > self.maximum_json_bytes:
            raise ValueError('Metadata exceeds serialised byte bound')
        return self


class Reason(Strict):
    code: Annotated[str, StringConstraints(pattern=r'^[a-z][a-z0-9_]{0,63}$')]
    message: Annotated[str, StringConstraints(min_length=1, max_length=512)]


Reasons = Annotated[list[Reason], Field(max_length=16)]


class SourceInfo(Strict):
    activation_mode: Literal['review_approved', 'isolated_acceptance'] = 'review_approved'
    source_id: OpaqueID
    display_name: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    effective_private: bool
    status: Literal['not_admitted', 'ready', 'unavailable']
    asset_id: OpaqueID | None
    revision: Digest | None
    config_revision: Digest
    reasons: Reasons
    policy_version: Literal['gpt2-local-product-v1']
    runtime_status: RuntimeStatus

    @model_validator(mode='after')
    def admitted_pair(self):
        if (self.asset_id is None) != (self.revision is None):
            raise ValueError('Asset ID/revision must occur together')
        if self.status == 'ready' and self.asset_id is None:
            raise ValueError('Ready source needs an owned asset revision')
        return self


class ScanRequest(Strict):
    source_id: OpaqueID
    expected_config_revision: Digest
    confirm_private: bool = False
    operation_id: OperationID


class FileRecord(Strict):
    name: Literal['config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json',
                  'special_tokens_map.json', 'generation_config.json', 'vocab.json', 'merges.txt',
                  'split.json', 'metrics.json']
    bytes: Annotated[int, Field(ge=0, le=497824776)]
    sha256: Digest

    @model_validator(mode='after')
    def basename_limit(self):
        if self.bytes > FILE_LIMITS[self.name]:
            raise ValueError('File exceeds its basename metadata limit')
        return self


class ScanReceipt(Strict):
    maximum_json_bytes: ClassVar[int] = 16384
    scan_id: OpaqueID
    source_id: OpaqueID
    source_revision: Digest
    config_revision: Digest
    permission_revision: Digest
    effective_private: bool
    files: Annotated[list[FileRecord], Field(min_length=4, max_length=11)]
    bundle_bytes: Annotated[int, Field(ge=1, le=MAX_BUNDLE_BYTES)]
    expires_at: Annotated[str, StringConstraints(pattern=r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z$', max_length=27)]
    policy_revision: Digest

    @model_validator(mode='after')
    def receipt_inventory(self):
        datetime.fromisoformat(self.expires_at.replace('Z', '+00:00'))
        names = [item.name for item in self.files]
        if len(set(names)) != len(names) or not {'config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json'} <= set(names):
            raise ValueError('Incomplete or duplicate file inventory')
        if sum(item.bytes for item in self.files) != self.bundle_bytes:
            raise ValueError('Bundle size differs from file inventory')
        return self


class AdmissionRequest(Strict):
    source_id: OpaqueID
    scan_id: OpaqueID
    expected_source_revision: Digest
    confirm_private: bool = False
    operation_id: OperationID


class AssetInfo(Strict):
    activation_mode: Literal['review_approved', 'isolated_acceptance'] = 'review_approved'
    asset_id: OpaqueID
    revision: Digest
    source_id: OpaqueID
    family: Literal['gpt2']
    shape_class: ShapeClass
    parameter_count: Annotated[int, Field(ge=1, le=124439808)]
    weight_bytes: Annotated[int, Field(ge=1, le=497824776)]
    bundle_bytes: Annotated[int, Field(ge=1, le=MAX_BUNDLE_BYTES)]
    tokeniser_revision: Digest
    context_limit: Annotated[int, Field(ge=2, le=64)]
    policy_version: Literal['gpt2-local-product-v1']
    runtime_revision: Digest
    guard_revision: Digest
    source_revision: Digest
    effective_private: bool
    provenance_status: Literal['unknown', 'operator_declared']
    licence_text: Annotated[str, StringConstraints(max_length=4096)]
    reasons: Reasons
    available: bool

    @model_validator(mode='after')
    def shape_counts(self):
        if self.weight_bytes > self.bundle_bytes:
            raise ValueError('Weights exceed bundle size')
        if self.shape_class == 'development' and (self.parameter_count > 16000000 or self.weight_bytes > 67108864):
            raise ValueError('Development bounds exceeded')
        if self.shape_class == 'standard124m' and (self.parameter_count != 124439808 or self.weight_bytes < 497759240):
            raise ValueError('Standard GPT-2 inventory differs')
        return self


class PrepareRequest(Strict):
    asset_id: OpaqueID
    asset_revision: Digest
    dataset_id: CatalogueID
    expected_dataset_revision: Digest
    confirm_private: bool = False
    operation_id: OperationID


class Exclusion(Strict):
    document_id: OpaqueID
    reason: Annotated[str, StringConstraints(min_length=1, max_length=256)]


class Sample(Strict):
    ids: Annotated[list[TokenID], Field(max_length=64)]
    pieces: Annotated[list[Piece], Field(max_length=64)]
    labels: Annotated[list[Label], Field(max_length=64)]

    @model_validator(mode='after')
    def same_positions(self):
        if not len(self.ids) == len(self.pieces) == len(self.labels):
            raise ValueError('Sample positions differ')
        return self


class PreparationLimits(Strict):
    block_size: Annotated[int, Field(ge=2, le=64)]
    batch_size: Annotated[int, Field(ge=4, le=4)]
    document_limit: Annotated[int, Field(ge=256, le=256)]
    token_limit: Annotated[int, Field(ge=262144, le=262144)]
    text_byte_limit: Annotated[int, Field(ge=8388608, le=8388608)]


class PreparationInfo(Strict):
    activation_mode: Literal['review_approved', 'isolated_acceptance'] = 'review_approved'
    preparation_id: OpaqueID
    revision: Digest
    asset_id: OpaqueID
    asset_revision: Digest
    dataset_id: CatalogueID
    dataset_revision: Digest
    tokeniser_revision: Digest
    objective: Literal['continued-prose-v1']
    split_version: Literal['whole-document-v1']
    train_documents: Annotated[int, Field(ge=1, le=255)]
    validation_documents: Annotated[int, Field(ge=1, le=255)]
    train_targets: Positive
    validation_targets: Positive
    exclusions: Annotated[list[Exclusion], Field(max_length=256)]
    base_training_overlap: Literal['unknown', 'no_exact_overlap_in_available_records']
    effective_private: bool
    sample: Sample
    limits: PreparationLimits
    available: bool
    reasons: Reasons

    @model_validator(mode='after')
    def corpus_counts(self):
        if self.train_documents + self.validation_documents > 256 or self.train_targets + self.validation_targets > 262144:
            raise ValueError('Combined corpus exceeds limits')
        return self


class StartRequest(Strict):
    preparation_id: OpaqueID
    preparation_revision: Digest
    steps: Annotated[int, Field(ge=1, le=40)] = 3
    learning_rate: Annotated[float, Field(ge=1e-6, le=.01, allow_inf_nan=False)] = .005
    seed: Annotated[int, Field(ge=0, le=2147483647)] = 42
    confirm_private: bool = False
    operation_id: OperationID


class ContinueRequest(Strict):
    expected_revision: Digest
    confirm_private: bool = False
    operation_id: OperationID


class SavedReadRequest(Strict):
    """Explicit read bound to immutable child lineage, with fresh private consent."""
    expected_revision: Digest
    confirm_private: bool = False


class PublicationRequest(Strict):
    """Read-only preview of an interrupted save, bound to the run's lineage."""
    expected_revision: Digest
    confirm_private: bool = False


class PublicationRecoveryRequest(Strict):
    """Finish exactly the interrupted save a preview found complete."""
    expected_revision: Digest
    confirm_private: bool = False
    operation_id: OperationID
    step: Annotated[int, Field(ge=0, le=40)]


class PublicationState(Strict):
    """What an interrupted save left: 'recoverable' can be finished; nothing else changes."""
    run_id: CatalogueID
    state: Literal['none', 'recoverable', 'incomplete', 'review', 'busy', 'running']
    step: Annotated[int, Field(ge=0, le=40)] | None
    operation_id: OperationID | None
    message: Annotated[str, StringConstraints(min_length=1, max_length=512)]


class SavedState(Strict):
    """A committed step and its full publication-receipt revision, not a byte hash."""
    step: Annotated[int, Field(ge=0, le=40)]
    revision: Digest


class SavedStateInfo(Strict):
    """Checked consecutive committed states; missing or corrupt saves must refuse."""
    run_id: CatalogueID
    lineage_revision: Digest
    effective_private: bool
    states: Annotated[list[SavedState], Field(max_length=41)]

    @model_validator(mode='after')
    def consecutive_states(self):
        if [state.step for state in self.states] != list(range(len(self.states))):
            raise ValueError('Saved states must start at zero and remain consecutive')
        return self


# The written prompt of a comparison, in UTF-8 bytes and in characters. Defined here,
# in a file the GPT-2 product lock pins; `text_limits.GPT2_COMPARE_PROMPT` reads it
# from here so the lock stays the source of truth.
MAX_COMPARE_PROMPT = 256


class CompareRequest(Strict):
    run_id: CatalogueID
    zero_revision: Digest
    step: Annotated[int, Field(ge=0, le=40)]
    expected_revision: Digest
    prompt: Annotated[str, StringConstraints(max_length=MAX_COMPARE_PROMPT)]
    confirm_private: bool = False
    operation_id: OperationID

    @model_validator(mode='after')
    def prompt_bytes(self):
        if len(self.prompt.encode('utf-8')) > MAX_COMPARE_PROMPT:
            raise ValueError(f'Prompt exceeds {MAX_COMPARE_PROMPT} UTF-8 bytes')
        return self


class NextToken(Strict):
    id: TokenID
    piece: Piece
    probability: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class Timings(Strict):
    zero_wall_seconds: Duration
    final_wall_seconds: Duration
    zero_cpu_seconds: Duration | None
    final_cpu_seconds: Duration | None


class Resources(Strict):
    scope: Literal['sampled_guarded_child']
    sample_interval_ms: Annotated[int, Field(ge=125, le=125)]
    zero_peak_sampled_rss_bytes: Annotated[int, Field(ge=0, le=2**53-1)] | None
    final_peak_sampled_rss_bytes: Annotated[int, Field(ge=0, le=2**53-1)] | None


class ComparisonInfo(Strict):
    activation_mode: Literal['review_approved', 'isolated_acceptance'] = 'review_approved'
    run_id: CatalogueID
    base_revision: Digest
    preparation_revision: Digest
    tokeniser_revision: Digest
    zero_revision: Digest
    step: Annotated[int, Field(ge=0, le=40)]
    revision: Digest
    policy_revision: Digest
    runtime_revision: Digest
    guard_revision: Digest
    source_revision: Digest
    prompt_ids: Annotated[list[TokenID], Field(min_length=1, max_length=64)]
    heldout_target_count: Positive
    zero_mean_loss: FiniteLoss
    final_mean_loss: FiniteLoss
    zero_next_tokens: Annotated[list[NextToken], Field(min_length=1, max_length=16)]
    final_next_tokens: Annotated[list[NextToken], Field(min_length=1, max_length=16)]
    timings: Timings
    resources: Resources
    effective_private: bool
    overlap_caveat: Literal['unknown_base_training_overlap']

    @model_validator(mode='after')
    def matched_observations(self):
        left = {item.id: item.piece for item in self.zero_next_tokens}
        right = {item.id: item.piece for item in self.final_next_tokens}
        if left != right or len(left) != len(self.zero_next_tokens) or len(right) != len(self.final_next_tokens):
            raise ValueError('Comparison must use the same unique union of token IDs and token texts')
        if any(sum(item.probability for item in arm) > 1.000001 for arm in (self.zero_next_tokens, self.final_next_tokens)):
            raise ValueError('Token probabilities exceed total mass')
        return self


class JobInfo(Strict):
    job_id: OpaqueID
    operation_id: OperationID
    kind: Literal['scan', 'admit', 'prepare', 'compare']
    status: Literal['queued', 'running', 'complete', 'cancelled', 'failed', 'interrupted']
    result: ScanReceipt | AssetInfo | PreparationInfo | ComparisonInfo | None
    error: Reason | None

    @model_validator(mode='after')
    def result_kind(self):
        expected = {'scan': ScanReceipt, 'admit': AssetInfo, 'prepare': PreparationInfo, 'compare': ComparisonInfo}
        if self.status == 'complete':
            if not isinstance(self.result, expected[self.kind]) or self.error is not None:
                raise ValueError('Completed job needs its matching result')
        elif self.result is not None:
            raise ValueError('Unfinished job cannot expose a result')
        if self.status == 'failed' and self.error is None:
            raise ValueError('Failed job needs a bounded error')
        return self


class ApprovalReceipt(Strict):
    maximum_json_bytes: ClassVar[int] = 16384
    schema_version: Annotated[int, Field(ge=1, le=1)]
    policy_sha256: Digest
    worker_source_revision: Digest
    runtime_revision: Digest
    guard_policy_revision: Digest
    accepted_shape_classes: Annotated[list[ShapeClass], Field(min_length=1, max_length=2)]
    maximum_start_steps: Annotated[int, Field(ge=40, le=40)]
    acceptance_report_sha256: Digest
    independent_review_sha256: Digest

    @model_validator(mode='after')
    def unique_classes(self):
        if len(set(self.accepted_shape_classes)) != len(self.accepted_shape_classes):
            raise ValueError('Duplicate accepted shape classes')
        return self


def approval_matches(raw: bytes | None, *, shape_class: str, policy_sha256: str,
                     worker_source_revision: str, runtime_revision: str, guard_policy_revision: str) -> bool:
    """Pure receipt/digest check; never read files or grant source/data access."""
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 16384:
        return False
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate approval key')
            result[key] = value
        return result
    try:
        receipt = ApprovalReceipt.model_validate(json.loads(raw, object_pairs_hook=pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Non-finite approval'))))
    except (ValueError, TypeError, RecursionError):
        return False
    return (shape_class in receipt.accepted_shape_classes and receipt.policy_sha256 == policy_sha256
            and receipt.worker_source_revision == worker_source_revision and receipt.runtime_revision == runtime_revision
            and receipt.guard_policy_revision == guard_policy_revision)


PUBLIC_MODELS = (SourceInfo, ScanRequest, ScanReceipt, AdmissionRequest, AssetInfo, PrepareRequest,
                 PreparationInfo, StartRequest, ContinueRequest, SavedReadRequest, SavedState, SavedStateInfo,
                 PublicationRequest, PublicationRecoveryRequest, PublicationState, CompareRequest, ComparisonInfo, JobInfo, ApprovalReceipt)


def contract_examples() -> dict:
    """Public authored metadata fixtures, generated through actual server models."""
    digest = 'a' * 64
    operation = '12345678-1234-4234-8234-123456789abc'
    files = [dict(name=name, bytes=1, sha256=digest) for name in ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json')]
    values = {
        'SourceInfo': dict(source_id='source_1', display_name='Local GPT-2', effective_private=False, status='not_admitted', asset_id=None, revision=None, config_revision=digest, reasons=[], policy_version=POLICY_VERSION, runtime_status='unchecked'),
        'ScanRequest': dict(source_id='source_1', expected_config_revision=digest, operation_id=operation),
        'ScanReceipt': dict(scan_id='scan_1', source_id='source_1', source_revision=digest, config_revision=digest, permission_revision=digest, effective_private=False, files=files, bundle_bytes=4, expires_at='2026-12-03T12:15:00Z', policy_revision=digest),
        'AdmissionRequest': dict(source_id='source_1', scan_id='scan_1', expected_source_revision=digest, operation_id=operation),
        'AssetInfo': dict(asset_id='asset_1', revision=digest, source_id='source_1', family='gpt2', shape_class='development', parameter_count=3016, weight_bytes=14000, bundle_bytes=30000, tokeniser_revision=digest, context_limit=8, policy_version=POLICY_VERSION, runtime_revision=digest, guard_revision=digest, source_revision=digest, effective_private=False, provenance_status='unknown', licence_text='', reasons=[], available=False),
        'PrepareRequest': dict(asset_id='asset_1', asset_revision=digest, dataset_id='0123456789ab', expected_dataset_revision=digest, operation_id=operation),
        'PreparationInfo': dict(preparation_id='preparation_1', revision=digest, asset_id='asset_1', asset_revision=digest, dataset_id='0123456789ab', dataset_revision=digest, tokeniser_revision=digest, objective='continued-prose-v1', split_version='whole-document-v1', train_documents=2, validation_documents=1, train_targets=20, validation_targets=5, exclusions=[], base_training_overlap='unknown', effective_private=False, sample=dict(ids=[1], pieces=['<|endoftext|>'], labels=[1]), limits=dict(block_size=8,batch_size=4,document_limit=256,token_limit=262144,text_byte_limit=8388608), available=False, reasons=[]),
        'StartRequest': dict(preparation_id='preparation_1', preparation_revision=digest, operation_id=operation),
        'ContinueRequest': dict(expected_revision=digest, operation_id=operation),
        'SavedReadRequest': dict(expected_revision=digest),
        'SavedState': dict(step=0, revision=digest),
        'PublicationRequest': dict(expected_revision=digest),
        'PublicationRecoveryRequest': dict(expected_revision=digest, operation_id=operation, step=3),
        'PublicationState': dict(run_id='0123456789ab', state='recoverable', step=3, operation_id=operation,
                                 message='Saving step 3 was interrupted after its file and its record were written in full; both check. Finishing adds step 3 to the run’s saved states. It removes nothing.'),
        'SavedStateInfo': dict(run_id='0123456789ab', lineage_revision=digest, effective_private=False, states=[dict(step=0, revision=digest)]),
        'CompareRequest': dict(run_id='0123456789ab', zero_revision=digest, step=3, expected_revision=digest, prompt='', operation_id=operation),
        'ComparisonInfo': dict(run_id='0123456789ab', base_revision=digest, preparation_revision=digest, tokeniser_revision=digest, zero_revision=digest, step=3, revision=digest, policy_revision=digest, runtime_revision=digest, guard_revision=digest, source_revision=digest, prompt_ids=[1], heldout_target_count=5, zero_mean_loss=5.5, final_mean_loss=5.6, zero_next_tokens=[dict(id=1,piece='<|endoftext|>',probability=.1)], final_next_tokens=[dict(id=1,piece='<|endoftext|>',probability=.09)], timings=dict(zero_wall_seconds=.1,final_wall_seconds=.2,zero_cpu_seconds=None,final_cpu_seconds=None), resources=dict(scope='sampled_guarded_child',sample_interval_ms=125,zero_peak_sampled_rss_bytes=None,final_peak_sampled_rss_bytes=None), effective_private=False, overlap_caveat='unknown_base_training_overlap'),
        'JobInfo': dict(job_id='job_1', operation_id=operation, kind='scan', status='queued', result=None, error=None),
        'ApprovalReceipt': dict(schema_version=1, policy_sha256=digest, worker_source_revision=digest, runtime_revision=digest, guard_policy_revision=digest, accepted_shape_classes=['development','standard124m'], maximum_start_steps=40, acceptance_report_sha256=digest, independent_review_sha256=digest),
    }
    return {model.__name__: model.model_validate(values[model.__name__]).model_dump(mode='json') for model in PUBLIC_MODELS}


def render_typescript() -> str:
    """Deterministic TS types and parity fixtures from Pydantic JSON schemas."""
    schemas = {}
    for model in PUBLIC_MODELS:
        schema = model.model_json_schema()
        schemas.update(schema.pop('$defs', {}))
        schemas[model.__name__] = schema
    def ts(schema):
        if '$ref' in schema:
            return schema['$ref'].split('/')[-1]
        if 'const' in schema:
            return json.dumps(schema['const'])
        if 'enum' in schema:
            return ' | '.join(json.dumps(value) for value in schema['enum'])
        if 'anyOf' in schema:
            return ' | '.join(ts(value) for value in schema['anyOf'])
        kind = schema.get('type')
        if kind == 'array':
            return 'ReadonlyArray<' + ts(schema['items']) + '>'
        if kind == 'object':
            required = set(schema.get('required', []))
            return '{\n' + ''.join('  ' + key + ('' if key in required else '?') + ': ' + ts(value) + ';\n' for key,value in schema.get('properties', {}).items()) + '}'
        return {'string':'string', 'integer':'number', 'number':'number', 'boolean':'boolean', 'null':'null'}[kind]
    canonical = json.dumps(schemas, sort_keys=True, separators=(',', ':')).encode()
    result = '// Generated by gpt2_contracts.render_typescript(); do not edit by hand.\n'
    result += '// Runtime bounds and access checks are enforced by the server.\n'
    result += 'export const gpt2SchemaSha256 = ' + json.dumps(hashlib.sha256(canonical).hexdigest()) + ';\n\n'
    for name,schema in sorted(schemas.items()):
        result += 'export type ' + name + ' = ' + ts(schema) + ';\n\n'
    result += 'export const gpt2ContractFixtures = ' + json.dumps(contract_examples(), indent=2, ensure_ascii=False) + ' as const satisfies {\n'
    result += ''.join('  ' + model.__name__ + ': ' + model.__name__ + ';\n' for model in PUBLIC_MODELS) + '};\n'
    return result
