"""Strict own-example contracts, independent of the fixed authored Qwen lesson."""
import hashlib
import json
from typing import Annotated, Literal, get_origin
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints, model_validator

MAX_UPLOAD=1048576
MAX_ROWS=256
MAX_TRAIN_ROWS=12
MAX_PAGE_ROWS=16
MAX_CANONICAL=2*MAX_UPLOAD
RESERVED=('<|','|>','\0','<tool_call>','</tool_call>','<tool_response>','</tool_response>','<think>','</think>')
Digest=Annotated[str,StringConstraints(pattern=r'^[0-9a-f]{64}$')]
CaseId=Annotated[str,StringConstraints(pattern=r'^[a-z][a-z0-9-]{0,47}$')]
ExamplesId=Annotated[str,StringConstraints(pattern=r'^examples_[0-9a-f]{32}$')]
OperationId=Annotated[str,StringConstraints(pattern=r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')]
Text=Annotated[str,StringConstraints(min_length=1,max_length=2048)]


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def digest(value):return hashlib.sha256(canonical(value)).hexdigest()


def literal_true(value):
    if value is not True:raise ValueError('Explicit review acknowledgement required')
    return value


class Strict(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,frozen=True,allow_inf_nan=False)
    @model_validator(mode='before')
    @classmethod
    def arrays(cls,value):
        if isinstance(value,dict):
            return {key:tuple(item) if key in cls.model_fields and get_origin(cls.model_fields[key].annotation) is tuple and isinstance(item,list) else item for key,item in value.items()}
        return value


class Passage(Strict):
    marker:Literal['1','2']
    text:Text


class ExampleRow(Strict):
    id:CaseId
    family:CaseId
    split:Literal['train','validation','final']
    system:Text
    passages:Annotated[tuple[Passage,...],Field(min_length=1,max_length=2)]
    question:Text
    reference:Annotated[str,StringConstraints(min_length=1,max_length=256)]
    @model_validator(mode='after')
    def content(self):
        if len({p.marker for p in self.passages})!=len(self.passages):raise ValueError('duplicate_marker')
        for text in (self.system,self.question,self.reference,*(p.text for p in self.passages)):
            text.encode('utf-8')
            if not text.strip() or any(mark in text for mark in RESERVED) or any(ord(ch)<32 and ch not in '\n\r\t' for ch in text):raise ValueError('reserved_or_empty_content')
        if self.reference.strip()!=self.reference:raise ValueError('reference_whitespace')
        return self
    def messages(self):
        user='\n'.join(f'[{p.marker}] {p.text}' for p in self.passages)+'\n'+self.question
        return [{'role':'system','content':self.system},{'role':'user','content':user},{'role':'assistant','content':self.reference}]


class ImportRequest(Strict):
    """Reviewed means the person checked targets, not that the lab verified truth."""
    display_name:Annotated[str,StringConstraints(min_length=1,max_length=80)]
    reviewed:Annotated[Literal[True],BeforeValidator(literal_true)]
    private:bool=True
    confirm_private:bool=False
    operation_id:OperationId
    @model_validator(mode='after')
    def name(self):
        self.display_name.encode('utf-8')
        if not self.display_name.strip() or any(ord(ch)<32 or ord(ch)==127 for ch in self.display_name):raise ValueError('display_name')
        return self


class ReadRequest(Strict):
    expected_revision:Digest
    confirm_private:bool=False
    operation_id:OperationId
    offset:Annotated[int,Field(ge=0,le=256)]=0
    limit:Annotated[int,Field(ge=1,le=16)]=16


class SplitCounts(Strict):
    train:Annotated[int,Field(ge=1,le=254)]
    validation:Annotated[int,Field(ge=1,le=254)]
    final:Annotated[int,Field(ge=1,le=254)]


class ExamplesInfo(Strict):
    examples_id:ExamplesId
    revision:Digest
    content_revision:Digest
    split_revision:Digest
    order_revision:Digest
    permission_revision:Digest
    display_name:Annotated[str,StringConstraints(min_length=1,max_length=80)]
    effective_private:bool
    counts:SplitCounts
    total:Annotated[int,Field(ge=3,le=256)]
    recipe_compatible:bool
    warnings:tuple[Literal['unknown_base_training_overlap','family_labels_do_not_prove_independence','training_rows_exceed_recipe'],...]
    @model_validator(mode='after')
    def consistent(self):
        expected=('unknown_base_training_overlap','family_labels_do_not_prove_independence')
        if self.counts.train>MAX_TRAIN_ROWS:expected+=('training_rows_exceed_recipe',)
        if (self.total!=sum(self.counts.model_dump().values()) or self.recipe_compatible!=(self.counts.train<=MAX_TRAIN_ROWS)
                or self.warnings!=expected):raise ValueError('Example counts or compatibility disagree')
        return self


class ExamplesPage(Strict):
    info:ExamplesInfo
    offset:Annotated[int,Field(ge=0,le=256)]
    rows:Annotated[tuple[ExampleRow,...],Field(max_length=16)]
    next_offset:Annotated[int,Field(ge=0,le=256)]|None


class SetupInfo(Strict):
    import_available:bool
    preparation_available:bool=False
    training_available:Literal[False]=False
    comparison_available:Literal[False]=False
    maximum_upload_bytes:Literal[1048576]=1048576
    maximum_rows:Literal[256]=256
    maximum_training_rows:Literal[12]=12
    @model_validator(mode='before')
    @classmethod
    def exact_literals(cls,value):
        if isinstance(value,dict):
            for key in ('training_available','comparison_available'):
                if key in value and value[key] is not False:raise ValueError('Capability unavailable')
            for key in ('maximum_upload_bytes','maximum_rows','maximum_training_rows'):
                if key in value and type(value[key]) is not int:raise ValueError('Literal integer bound required')
            if 'preparation_available' in value and type(value['preparation_available']) is not bool:raise ValueError('Boolean required')
        return value


PUBLIC_MODELS=(ExampleRow,ImportRequest,ReadRequest,ExamplesInfo,ExamplesPage,SetupInfo)


def contract_examples():
    row=dict(id='example-one',family='family-one',split='train',system='Use the notes.',passages=[dict(marker='1',text='The door is blue.')],question='What colour is the door?',reference='Blue.')
    info=dict(examples_id='examples_'+'a'*32,revision='a'*64,content_revision='b'*64,split_revision='c'*64,order_revision='d'*64,permission_revision='e'*64,display_name='Private examples',effective_private=True,counts=dict(train=1,validation=1,final=1),total=3,recipe_compatible=True,warnings=['unknown_base_training_overlap','family_labels_do_not_prove_independence'])
    values=dict(ExampleRow=row,ImportRequest=dict(display_name='Café examples',reviewed=True,private=True,confirm_private=True,operation_id='11111111-1111-4111-8111-111111111111'),ReadRequest=dict(expected_revision='a'*64,operation_id='22222222-2222-4222-8222-222222222222',confirm_private=True),ExamplesInfo=info,ExamplesPage=dict(info=info,offset=0,rows=[row],next_offset=1),SetupInfo=dict(import_available=True))
    return {model.__name__:model.model_validate(values[model.__name__]).model_dump(mode='json') for model in PUBLIC_MODELS}


def import_header_fixture():
    """ASCII JSON avoids browser Headers ByteString failures for Unicode names."""
    return json.dumps(contract_examples()['ImportRequest'],ensure_ascii=True,separators=(',',':'))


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
    result = '// Generated by qwen_contracts.render_typescript(); do not edit by hand.\n'
    result += '// Runtime bounds and access checks are enforced by the server.\n'
    result += 'export const qwenSchemaSha256 = ' + json.dumps(hashlib.sha256(canonical).hexdigest()) + ';\n\n'
    for name,schema in sorted(schemas.items()):
        result += 'export type ' + name + ' = ' + ts(schema) + ';\n\n'
    result += 'export const qwenContractFixtures = ' + json.dumps(contract_examples(), indent=2, ensure_ascii=False) + ' as const satisfies {\n'
    result += ''.join('  ' + model.__name__ + ': ' + model.__name__ + ';\n' for model in PUBLIC_MODELS) + '};\n'
    result += '\nexport const qwenImportHeaderFixture = ' + json.dumps(import_header_fixture()) + ';\n'
    result += r'''
// X-Qwen-Import uses ASCII JSON; uploaded JSONL bytes remain untouched.
export function qwenImportHeader(request: ImportRequest): string {
  const header = JSON.stringify(request).replace(/[\u007f-\uffff]/g,
    character => "\\u" + character.charCodeAt(0).toString(16).padStart(4, "0"));
  if (header.length > 2048) throw new Error("Import metadata exceeds its bound");
  return header;
}
'''
    return result
