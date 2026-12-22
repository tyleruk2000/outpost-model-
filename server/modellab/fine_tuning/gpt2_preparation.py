"""Bounded complete-document receipts. No optional numerical imports in the server.

Receipts own dataset usage until close. Their payload is an internal worker input,
never a browser response. A private-use acknowledgement is not an access grant.
"""
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re

from modellab.datasets import records, store
from modellab.downloads.safefs import CompletedFile, Folder
from modellab.errors import LabError

MAX_DOCUMENTS = 256
MAX_DOCUMENT_BYTES = 1024**2
MAX_TEXT_BYTES = 8*1024**2
MAX_TOKENS = 262144
MAX_METADATA_BYTES = 4*1024**2
MAX_SHARD_BYTES = 32*1024**2
MAX_ROWS = 262144


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _read_bounded(stream,limit):
    """Cap allocation even if a checked descriptor grows before its read."""
    raw=stream.read(limit+1)
    if len(raw)>limit:raise ValueError('JSON evidence exceeds its byte bound')
    return raw


def _refuse():
    return ValueError('Cannot reconstruct complete documents from this dataset. Rebuild it from the original documents with the current document split.')


def _admit(info, revision, consent):
    if type(consent) is not bool:
        raise ValueError('Explicit private-use acknowledgement must be boolean')
    if info.private and not consent:
        raise LabError('private_confirmation_required','Confirm use of this private dataset.','Review the dataset and acknowledge private use.',status=403)
    if info.fingerprint != revision:
        raise ValueError('Dataset revision changed; prepare it again')


def _cleaning_steps(funnel):
    # Dataset fingerprints use Cleaner.recorded(), not Cleaner.funnel(). Keep
    # the complete funnel in the document receipt, but hash only name/options.
    from modellab.datasets.cleaning import CleaningStep, LABELS, EXAMPLES, EXAMPLE_CHARS
    if (not isinstance(funnel,dict) or set(funnel)!={'steps','passages_in','passages_out'}
            or not isinstance(funnel['steps'],list) or len(funnel['steps'])>len(LABELS)
            or any(type(funnel[key]) is not int or funnel[key]<0 for key in ('passages_in','passages_out'))):
        raise _refuse()
    previous=funnel['passages_in'];result=[];seen=set()
    counts=('passages_in','passages_out','chars_in','chars_out','changed','dropped')
    for entry in funnel['steps']:
        if (not isinstance(entry,dict) or set(entry)!={'name','label','options','examples',*counts}
                or not isinstance(entry['options'],dict)
                or any(type(entry[key]) is not int or entry[key]<0 for key in counts)
                or not isinstance(entry['examples'],list) or len(entry['examples'])>EXAMPLES):raise _refuse()
        try:
            step=CleaningStep.model_validate({'name':entry['name'],**entry['options']})
            record={'name':entry['name'],'options':entry['options']}
            if canonical(record)!=canonical({'name':step.name,'options':step.options()}):raise _refuse()
        except (ValueError,TypeError):raise _refuse() from None
        if (step.name in seen or entry['label']!=LABELS[step.name] or entry['passages_in']!=previous
                or entry['passages_out']+entry['dropped']!=previous or entry['changed']>previous):raise _refuse()
        for example in entry['examples']:
            if (not isinstance(example,dict) or set(example) not in ({'before','after'},{'removed'})
                    or any(not isinstance(text,str) or len(text)>EXAMPLE_CHARS+1 for text in example.values())):raise _refuse()
        seen.add(step.name);previous=entry['passages_out'];result.append(record)
    if previous!=funnel['passages_out']:raise _refuse()
    return result


def _metadata(info):
    # The row rule: each Hub split is one entry whose rows are documents (records.RowSplit).
    rows=info.split_rule==records.split_rule(hub_rows=True)
    if (info.format_version != 2 or (info.split_rule != records.SPLIT_RULE and not rows)
            or not 1 <= len(info.files) <= MAX_DOCUMENTS or not info.sources):
        raise _refuse()
    hashes={name:info.splits[name]['text_sha256'] for name in records.FILE_SPLITS.values()}
    if records.fingerprint(hashes,_cleaning_steps(info.cleaning),info.split_rule)!=info.fingerprint:raise _refuse()
    # Historical exports can number documents/sources independently in each
    # split. Their aggregate file records cannot prove a cross-split identity.
    for entry in info.files:
        source=info.sources[entry['source']] if type(entry.get('source')) is int and 0<=entry['source']<len(info.sources) else None
        hub=rows and isinstance(source,dict) and source.get('type')=='hub'
        if (type(entry.get('chars')) is not int or not 0 <= entry['chars'] <= MAX_DOCUMENT_BYTES
                or type(entry.get('source')) is not int or not 0 <= entry['source'] < len(info.sources)
                or not isinstance(entry.get('path'),str)
                or any(k in entry for k in (('stored_rows',) if hub else ('stored_documents','source_chars','stored_rows')))
                or hub and (entry.get('source_chars')!={str(entry['source']):entry['chars']}
                            or not isinstance(entry.get('stored_documents'),dict) or set(entry['stored_documents'])!=set(records.FILE_SPLITS)
                            or any(type(n) is not int or n<1 for n in entry['stored_documents'].values()))):
            raise _refuse()
    if (not isinstance(info.data_files,list) or not 2 <= len(info.data_files) <= 512
            or sum(e['bytes'] for e in info.data_files) > MAX_SHARD_BYTES
            or sum(e['rows'] for e in info.data_files) > MAX_ROWS):
        raise _refuse()
    for split,name in records.FILE_SPLITS.items():
        files=[e for e in info.data_files if e.get('split')==name]
        if not files:raise _refuse()
        for i,e in enumerate(files):
            if (e.get('path')!=f'data/{name}-{i:05d}-of-{len(files):05d}.parquet'
                    or type(e.get('bytes')) is not int or e['bytes']<12
                    or type(e.get('rows')) is not int or e['rows']<1
                    or not re.fullmatch('[0-9a-f]{64}',e.get('sha256',''))):raise _refuse()
    if any(e['split'] not in records.FILE_SPLITS.values() for e in info.data_files):raise _refuse()


class DocumentReceipt:
    """An owned, revision-bound read; closing invalidates all further access."""
    def __init__(self,data_dir,info,consent,held,handles,check_stop):
        self.data_dir,self.info,self.consent=Path(data_dir),info,consent
        self._held,self._handles,self._check_stop=held,handles,check_stop
        self._closed=False
        self._payload=None

    def recheck(self):
        if self._closed:raise ValueError('Document receipt is closed')
        self._check_stop()
        current=store.get_dataset(self.data_dir,self.info.id,admit=lambda x:_admit(x,self.info.fingerprint,self.consent),
                                  max_metadata_bytes=MAX_METADATA_BYTES,verify_linked=False)
        if canonical(asdict(current))!=canonical(asdict(self.info)):
            raise ValueError('Dataset metadata changed; prepare it again')
        for handle,expected in self._handles:
            if handle.sha256(65536,on_block=lambda _:self._check_stop())!=expected:
                raise ValueError('Dataset file changed; prepare it again')
        self._check_stop()

    def payload(self):
        self.recheck()
        return json.loads(canonical(self._payload))

    def close(self):
        if not self._closed:
            self._closed=True
            self._held.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def stage_documents(data_dir,dataset_id,expected_revision,consent,check_stop):
    from modellab.datasets import builds
    if not re.fullmatch('[0-9a-f]{12}',dataset_id) or not re.fullmatch('[0-9a-f]{64}',expected_revision):
        raise ValueError('Invalid dataset identity')
    held=ExitStack()
    try:
        check_stop()
        info=held.enter_context(store.using_dataset(Path(data_dir),dataset_id,
             admit=lambda x:_admit(x,expected_revision,consent),max_metadata_bytes=MAX_METADATA_BYTES,verify_linked=False))
        _metadata(info)
        folder=held.enter_context(Folder.anchored(Path(data_dir).resolve()/'datasets'/dataset_id))
        data=held.enter_context(folder.folder('data'))
        meta=CompletedFile.capture(folder,'info.json')
        if meta.size>MAX_METADATA_BYTES:raise _refuse()
        with meta.open() as stream:
            if json.loads(_read_bounded(stream,MAX_METADATA_BYTES)) != asdict(info):raise ValueError('Dataset changed during admission')
        handles=[(meta,meta.sha256(65536,lambda _:check_stop()))]
        stamps=[]
        for entry in info.data_files:
            check_stop()
            handle=CompletedFile.capture(data,entry['path'].split('/')[1])
            if handle.size!=entry['bytes'] or handle.sha256(65536,on_block=lambda _:check_stop())!=entry['sha256']:
                raise ValueError('Dataset shard changed')
            handles.append((handle,entry['sha256']))
            stamps.append({**asdict(handle),'directory':str(handle.directory)})
        receipt=DocumentReceipt(data_dir,info,consent,held,handles,check_stop)
        result=builds.read_split_in_child(_read_documents,{'directory':str(data.path),'info':asdict(info),'stamps':stamps},
                                       busy_code='gpt2_dataset_busy',check_stop=check_stop)
        receipt.recheck()
        body={'version':1,'dataset_id':dataset_id,'dataset_revision':expected_revision,
              'metadata_sha256':handles[0][1], 'consent':consent,'effective_private':info.private,
              'source':{'files':info.files,'sources':info.sources,'cleaning':info.cleaning,
                        'split_rule':info.split_rule,'splits':info.splits,'data_files':info.data_files,
                        'file_identities':[{k:v for k,v in asdict(h).items() if k!='directory'} for h,_ in handles]},
              'documents':result['documents']}
        receipt._payload={**body,'revision':digest(body)}
        return receipt
    except BaseException:
        held.close()
        raise


def _read_documents(manifest,out,progress,*,directory,info,stamps):
    """Runs only in the existing limited dataset child, never parent Parquet."""
    from bisect import bisect_right
    from itertools import accumulate
    from modellab.datasets import export_read
    entries=info['files']
    # Each split's documents, entry by entry: one, or a Hub entry's rows (_metadata checked).
    starts={s:list(accumulate((e.get('stored_documents',{}).get(s,1) for e in entries),initial=0)) for s in records.FILE_SPLITS}
    texts=[{'train':[],'val':[]} for _ in entries]
    positions=[[] for _ in entries]
    byte_counts=[0]*len(entries)
    total=0;rows=0
    by_name={s['name']:CompletedFile(**{**s,'directory':Path(s['directory'])}) for s in stamps}
    with Folder.anchored(Path(directory)) as folder:
        for split,name in records.FILE_SPLITS.items():
            files=[e for e in info['data_files'] if e['split']==name]
            @contextmanager
            def guard(index,stream):
                handle=by_name[files[index]['path'].split('/')[1]]
                handle.check(os.fstat(stream.fileno()))
                yield
                handle.check(os.fstat(stream.fileno()))
            for group,_ in export_read.record_groups(folder,files,split,{'file':0,'group':0},guard=guard,with_source=True,with_chars=True):
                for row in group:
                    rows+=1
                    if rows>MAX_ROWS:raise _refuse()
                    index=row['doc_index']
                    if type(index) is not int or not 0<=index<starts[split][-1]:raise _refuse()
                    index=bisect_right(starts[split],index)-1;local=row['doc_index']-starts[split][index]
                    entry=entries[index];text=row['text'];start=row['position'];chars=row['chars']
                    if (type(row['source']) is not int or row['source']!=entry['source'] or row['doc']!=entry['path']
                            or not isinstance(text,str) or type(start) is not int or start<0
                            or type(chars) is not int or chars!=len(text)):raise _refuse()
                    size=len(text.encode('utf-8'));byte_counts[index]+=size;total+=size
                    if byte_counts[index]>MAX_DOCUMENT_BYTES or total>MAX_TEXT_BYTES or total+2*len(entries)>MAX_TOKENS:
                        raise ValueError('Complete document preparation exceeds its byte or pretoken bound')
                    texts[index][split].append((local,start,text) if 'stored_documents' in entry else (start,text))
                    positions[index].append({'split':split,'start':start,'chars':chars})
    documents=[]
    for index,entry in enumerate(entries):
        cut=entry['chars']-int(entry['chars']*.1)
        full=[_hub_rows(entry,texts[index])] if 'stored_documents' in entry else []
        for split,start,end in () if 'stored_documents' in entry else (('train',0,cut),('val',cut,entry['chars'])):
            parts=texts[index][split]
            if not parts:raise _refuse()
            at=start
            for position,text in parts:
                if position!=at or (not text and (len(parts)!=1 or start!=end)):raise _refuse()
                full.append(text);at+=len(text)
            if at!=end:raise _refuse()
        text=''.join(full)
        documents.append({'document_id':digest({'dataset':info['fingerprint'],'index':index,'source':entry['source'],'path':entry['path']}),
                          'text':text,'source_sha256':hashlib.sha256(text.encode()).hexdigest(),
                          'source_length':len(text.encode()),'document_index':index,'source_index':entry['source'],
                          'positions':positions[index]})
    # Rebuilt Hub entries gain the blank lines between their rows.
    if any(d['source_length']>MAX_DOCUMENT_BYTES for d in documents) or sum(d['source_length'] for d in documents)>min(MAX_TEXT_BYTES,MAX_TOKENS-2*len(entries)):
        raise ValueError('Complete document preparation exceeds its byte or pretoken bound')
    # The catalogue's text digests independently bind document order and splits.
    for split,name in records.FILE_SPLITS.items():
        joined=records.SEPARATOR.join(''.join(t for _,t in parts[split]) for parts in texts)
        if hashlib.sha256(joined.encode()).hexdigest()!=info['splits'][name]['text_sha256']:
            raise _refuse()
    (out/'result.json').write_bytes(canonical({'documents':documents}))


def _hub_rows(entry,parts):
    """A Hub entry's rows joined by a blank line, held back where records.RowSplit cuts.
    parts[split] is (row, position, text) per record and becomes that split's text."""
    rows={}
    for split in records.FILE_SPLITS:
        found=rows[split]=[]
        for local,start,text in parts[split]:
            if text and local==len(found) and start==0:found.append(text)
            elif text and found and local==len(found)-1 and start==len(found[-1]):found[-1]+=text
            # One row trains; its held-back part is one empty record after it.
            elif not (split=='val' and len(rows['train'])==1 and parts[split]==[(0,len(rows['train'][0]),'')]):raise _refuse()
    every=rows['train']+rows['val'];cut=records.RowSplit(len(every),sum(map(len,every)))
    if ([cut.held_back(len(row)) for row in every]!=[False]*len(rows['train'])+[True]*len(rows['val'])
            or entry['stored_documents']!={'train':len(rows['train']),'val':len(rows['val']) or len(parts['val'])}
            or entry['chars']!=sum(len(records.SEPARATOR.join(rows[s])) for s in records.FILE_SPLITS)):raise _refuse()
    for split in records.FILE_SPLITS:parts[split]=[(0,records.SEPARATOR.join(rows[split]))]
    return records.SEPARATOR.join(every)


MAX_PREPARATION_BYTES=128*1024**2


def policy_revision():
    path=Path(__file__).resolve().parents[3]/'runtime/gpt2_product/policy.json'
    with path.open('rb') as stream:raw=stream.read(65537)
    if len(raw)>65536:raise ValueError('Product policy exceeds bound')
    return digest(json.loads(raw))


def _authority(asset,authorize_asset):
    # Task 2 returns a frozen AssetPreparationAuthority from an owned asset
    # receipt AFTER its current permission and exact file rechecks. A bool or
    # historical public AssetInfo is never an authorisation credential.
    value=authorize_asset(asset)
    if (getattr(value,'asset_id',None)!=asset.asset_id or getattr(value,'asset_revision',None)!=asset.revision
            or not isinstance(getattr(value,'base_digest',None),str)
            or not re.fullmatch('[0-9a-f]{64}',value.base_digest)):
        raise ValueError('Current revision-bound asset authority is required')
    return value.base_digest


def _validate_result(document,asset,result,base_digest):
    import random
    if (not isinstance(result,dict) or digest({k:v for k,v in result.items() if k!='revision'})!=result.get('revision')
            or result.get('base_digest')!=base_digest or result.get('document_revision')!=document['revision']
            or result.get('tokeniser_revision')!=asset.tokeniser_revision or result.get('policy_revision')!=policy_revision()
            or result.get('block_size')!=asset.context_limit or result.get('split_seed')!=42):
        raise ValueError('Prepared evidence does not match current source, policy or asset')
    unique=[];seen=set();excluded=[]
    for row in sorted(document['documents'],key=lambda d:d['document_id']):
        text=row['text'].strip();sha=hashlib.sha256(text.encode()).hexdigest()
        if not text:excluded.append({'path':row['document_id'],'reason':'empty'});continue
        if sha in seen:excluded.append({'path':row['document_id'],'reason':'duplicate'});continue
        seen.add(sha)
        unique.append({'path':row['document_id'],'text':text,'sha256':sha,'source_sha256':row['source_sha256'],'source_length':row['source_length']})
    if len(unique)<2:raise ValueError('Need two distinct complete documents')
    random.Random(42).shuffle(unique);count=max(1,len(unique)//5)
    if result.get('train')!=unique[count:] or result.get('validation')!=unique[:count] or result.get('excluded')!=excluded:
        raise ValueError('Prepared document split differs from complete source documents')
    windows=result.get('windows')
    if not isinstance(windows,list) or not 2<=len(windows)<=MAX_TOKENS:raise ValueError('Invalid prepared windows')
    counts={'train':0,'validation':0};actual=0
    from collections import deque
    remaining=deque(windows)
    for split,docs in (('train',unique[count:]),('validation',unique[:count])):
        for doc in docs:
            at=0;previous=None;found=0
            while remaining and remaining[0].get('split')==split and remaining[0].get('document_sha256')==doc['sha256']:
                w=remaining.popleft();ids=w.get('ids');labels=w.get('labels')
                if (not isinstance(ids,list) or not 2<=len(ids)<=asset.context_limit or labels!=ids
                        or any(type(i) is not int or not 0<=i<=65535 for i in ids)
                        or type(w.get('start')) is not int or w['start']!=at
                        or type(w.get('stop')) is not int or w['stop']!=at+len(ids)
                        or type(w.get('targets')) is not int or w['targets']!=len(ids)-1
                        or (previous is not None and ids[0]!=previous)):
                    raise ValueError('Invalid target windows or labels')
                counts[split]+=len(ids)-1;at+=len(ids)-1;previous=ids[-1];found+=1
                if remaining and remaining[0].get('document_sha256')==doc['sha256'] and len(ids)!=asset.context_limit:
                    raise ValueError('Invalid overlapping window boundary')
            if not found:raise ValueError('Document has no prepared targets')
            actual+=at+1
    if remaining or actual>MAX_TOKENS or any(result.get(k+'_targets')!=v or v<=0 for k,v in counts.items()):
        raise ValueError('Prepared target counts differ')
    sample=result.get('sample',{})
    if sample.get('ids')!=windows[0]['ids'] or sample.get('labels')!=windows[0]['labels']:
        raise ValueError('Preview differs from actual first training window')
    if result.get('base_training_scope') not in ('unknown','no_exact_overlap_in_available_records'):
        raise ValueError('Unsupported base-training overlap claim')


def _public_info(preparation_id,revision,asset,document,result):
    from modellab.fine_tuning.gpt2_contracts import PreparationInfo
    return PreparationInfo(preparation_id=preparation_id,revision=revision,asset_id=asset.asset_id,asset_revision=asset.revision,
        activation_mode=asset.activation_mode,
        dataset_id=document['dataset_id'],dataset_revision=document['dataset_revision'],tokeniser_revision=asset.tokeniser_revision,
        objective='continued-prose-v1',split_version='whole-document-v1',train_documents=len(result['train']),
        validation_documents=len(result['validation']),train_targets=result['train_targets'],validation_targets=result['validation_targets'],
        exclusions=[{'document_id':e['path'],'reason':e['reason']} for e in result['excluded']],
        base_training_overlap=result['base_training_scope'],effective_private=asset.effective_private or document['effective_private'],
        sample=result['sample'],limits={'block_size':result['block_size'],'batch_size':4,'document_limit':256,
        'token_limit':MAX_TOKENS,'text_byte_limit':MAX_TEXT_BYTES},available=True,reasons=[])


def publish_preparation(data_dir,receipt,asset,result,consent,*,authorize_asset,check_stop=lambda:None):
    """Publish only validated owned-worker output after its supervisor has reaped.

    Caller holds scheduler ownership before this function takes transfer_lock.
    authorize_asset must recheck a held Task 2 receipt on EVERY invocation and
    return its AssetPreparationAuthority, retaining that receipt until return.
    Lifecycle/custody and operation-id idempotency belong to Tasks 4 and 6.
    """
    import uuid
    from modellab import storage
    document=receipt.payload()
    if type(consent) is not bool or consent!=document['consent']:raise ValueError('Preparation acknowledgement changed')
    if not asset.available or ((asset.effective_private or document['effective_private']) and not consent):
        raise ValueError('Current ready asset and private-use acknowledgement required')
    expected_base=_authority(asset,authorize_asset)
    # Normalise tuples from the optional dataclass before strict validation.
    result=json.loads(canonical(result))
    _validate_result(document,asset,result,expected_base)
    body={'version':1,'asset':asset.model_dump(mode='json'),'document':document,'preparation':result,'consent':consent}
    revision=digest(body);raw=canonical({**body,'revision':revision})
    if len(raw)>MAX_PREPARATION_BYTES:raise ValueError('Prepared evidence exceeds storage bound')
    preparation_id=uuid.uuid4().hex
    info=_public_info(preparation_id,revision,asset,document,result)
    with storage.transfer_lock,Folder.anchored(Path(data_dir).resolve()) as root:
        check_stop();receipt.recheck()
        if _authority(asset,authorize_asset)!=expected_base:raise ValueError('Asset authorisation changed')
        try:root.mkdir('gpt2-preparations')
        except FileExistsError:pass
        with root.folder('gpt2-preparations') as preparations:
            preparations.mkdir(preparation_id)
            with preparations.folder(preparation_id) as folder:
                with folder.open('prepared.json','xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
                receipt.recheck();check_stop()
                if _authority(asset,authorize_asset)!=expected_base:raise ValueError('Asset authorisation changed')
                marker=canonical({'preparation_id':preparation_id,'revision':revision,'asset':asset.model_dump(mode='json'),
                    'dataset_id':document['dataset_id'],'dataset_revision':document['dataset_revision'],
                    'effective_private':info.effective_private})
                if len(marker)>65536:raise ValueError('Preparation preview exceeds metadata bound')
                try:
                    with folder.open('info.json','xb') as stream:stream.write(marker);stream.flush();os.fsync(stream.fileno())
                    receipt.recheck();check_stop()
                    if _authority(asset,authorize_asset)!=expected_base:raise ValueError('Asset authorisation changed')
                except BaseException:
                    folder.unlink('info.json')
                    raise
    return info


class PreparedGpt2Inputs:
    """Owned immutable preparation plus current dataset/asset authority checks."""
    def __init__(self,held,receipt,info,asset,body,handles,authorize_asset,check_stop):
        self._held,self._receipt,self._info,self._asset=held,receipt,info,asset
        self._body,self._handles,self._authorize,self._stop=body,handles,authorize_asset,check_stop
        self._closed=False

    @property
    def info(self):
        self.recheck()
        return self._info.model_copy(deep=True)

    def recheck(self):
        if self._closed:raise ValueError('Prepared inputs are closed')
        self._stop();self._receipt.recheck()
        if _authority(self._asset,self._authorize)!=self._body['preparation']['base_digest']:
            raise ValueError('Asset authority changed')
        for handle,sha in self._handles:
            if handle.sha256(65536,lambda _:self._stop())!=sha:raise ValueError('Owned preparation changed')
        self._stop()

    def payload(self):
        self.recheck()
        return json.loads(canonical(self._body))

    def close(self):
        if not self._closed:self._closed=True;self._held.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def open_preparation(data_dir,preparation_id,revision,consent,*,authorize_asset,check_stop=lambda:None):
    """Fresh use/preview admission. Child restore uses Task 6's pinned copy."""
    from modellab.fine_tuning.gpt2_contracts import AssetInfo
    if not re.fullmatch('[0-9a-f]{32}',preparation_id) or not re.fullmatch('[0-9a-f]{64}',revision):
        raise ValueError('Invalid preparation identity')
    if type(consent) is not bool:raise ValueError('Explicit private acknowledgement required')
    held=ExitStack()
    try:
        folder=held.enter_context(Folder.anchored(Path(data_dir).resolve()/'gpt2-preparations'/preparation_id))
        info_handle=CompletedFile.capture(folder,'info.json')
        if info_handle.size>65536:raise ValueError('Preparation metadata exceeds bound')
        with info_handle.open() as stream:marker_raw=_read_bounded(stream,65536)
        marker=json.loads(marker_raw)
        if canonical(marker)!=marker_raw:raise ValueError('Preparation metadata is not canonical')
        if set(marker)!={'preparation_id','revision','asset','dataset_id','dataset_revision','effective_private'}:
            raise ValueError('Invalid preparation metadata')
        asset=AssetInfo.model_validate(marker['asset'])
        if marker['preparation_id']!=preparation_id or marker['revision']!=revision or type(marker['effective_private']) is not bool:
            raise ValueError('Preparation revision changed')
        if (marker['effective_private'] or asset.effective_private) and not consent:raise ValueError('Confirm private preparation use')
        # Check current dataset authority BEFORE opening prepared private text.
        held.enter_context(store.using_dataset(Path(data_dir),marker['dataset_id'],
             admit=lambda x:_admit(x,marker['dataset_revision'],consent),max_metadata_bytes=MAX_METADATA_BYTES,verify_linked=False))
        # The immutable asset identity in the small public record is sufficient
        # to ask the caller to check permission before prepared text is read.
        expected_base=_authority(asset,authorize_asset)
        handle=CompletedFile.capture(folder,'prepared.json')
        if handle.size>MAX_PREPARATION_BYTES:raise ValueError('Prepared evidence exceeds bound')
        with handle.open() as stream:body_raw=_read_bounded(stream,MAX_PREPARATION_BYTES)
        body=json.loads(body_raw)
        if canonical(body)!=body_raw:raise ValueError('Preparation bytes changed')
        if body.get('revision')!=revision or digest({k:v for k,v in body.items() if k!='revision'})!=revision:
            raise ValueError('Owned preparation digest changed')
        if AssetInfo.model_validate(body['asset'])!=asset:raise ValueError('Asset metadata changed')
        if _authority(asset,authorize_asset)!=expected_base:raise ValueError('Asset authorisation changed')
        # Restage through the bounded reader to prove current records. Dataset
        # removal therefore refuses fresh Start; already-owned descendants are
        # intentionally a separate lifecycle interface.
        receipt=held.enter_context(stage_documents(data_dir,marker['dataset_id'],marker['dataset_revision'],body['consent'],check_stop))
        if receipt.payload()!=body['document']:raise ValueError('Dataset evidence changed since preparation')
        _validate_result(body['document'],asset,body['preparation'],expected_base)
        info=_public_info(preparation_id,revision,asset,body['document'],body['preparation'])
        if info.effective_private!=marker['effective_private']:raise ValueError('Preparation privacy differs')
        prepared=PreparedGpt2Inputs(held,receipt,info,asset,body,
            [(info_handle,info_handle.sha256(65536,lambda _:check_stop())),(handle,handle.sha256(65536,lambda _:check_stop()))],authorize_asset,check_stop)
        prepared.recheck()
        return prepared
    except BaseException:
        held.close()
        raise


def read_preparation_info(data_dir,preparation_id,revision,consent,*,authorize_asset,check_stop=lambda:None):
    """Read an immutable saved preview without a dataset child or retokenisation.

    Current dataset metadata and asset authority still gate private text. This
    reads recorded preparation evidence; fresh Start uses open_preparation's
    stronger source-content reconstruction and comparison.
    """
    from modellab.fine_tuning.gpt2_contracts import AssetInfo
    if (not isinstance(preparation_id,str) or not re.fullmatch('[0-9a-f]{32}',preparation_id)
            or not isinstance(revision,str) or not re.fullmatch('[0-9a-f]{64}',revision) or type(consent) is not bool):
        raise ValueError('Invalid saved preparation request')
    with ExitStack() as held:
        folder=held.enter_context(Folder.anchored(Path(data_dir).resolve()/'gpt2-preparations'/preparation_id))
        marker_file=CompletedFile.capture(folder,'info.json')
        if marker_file.size>65536:raise ValueError('Preparation metadata exceeds bound')
        with marker_file.open() as stream:marker_raw=_read_bounded(stream,65536)
        marker=json.loads(marker_raw)
        if (not isinstance(marker,dict) or canonical(marker)!=marker_raw or set(marker)!={'preparation_id','revision','asset','dataset_id','dataset_revision','effective_private'}
                or marker['preparation_id']!=preparation_id or marker['revision']!=revision
                or type(marker['effective_private']) is not bool):raise ValueError('Saved preparation metadata differs')
        asset=AssetInfo.model_validate(marker['asset'])
        if (marker['effective_private'] or asset.effective_private) and not consent:raise PermissionError('Confirm private preparation use')
        def admit(info):
            _admit(info,marker['dataset_revision'],consent)
            if info.status!='ready':raise ValueError('Selected dataset is not ready')
        info=held.enter_context(store.using_dataset(Path(data_dir),marker['dataset_id'],admit=admit,
            max_metadata_bytes=MAX_METADATA_BYTES,verify_linked=False))
        expected_metadata=asdict(info)
        base=_authority(asset,authorize_asset)
        body_file=CompletedFile.capture(folder,'prepared.json')
        if body_file.size>MAX_PREPARATION_BYTES:raise ValueError('Saved preparation exceeds bound')
        with body_file.open() as stream:raw=_read_bounded(stream,MAX_PREPARATION_BYTES)
        body=json.loads(raw)
        if (not isinstance(body,dict) or canonical(body)!=raw or set(body)!={'version','asset','document','preparation','consent','revision'}
                or type(body['version']) is not int or body['version']!=1 or type(body['consent']) is not bool
                or body['revision']!=revision or digest({k:v for k,v in body.items() if k!='revision'})!=revision
                or AssetInfo.model_validate(body['asset'])!=asset
                or not isinstance(body['document'],dict)
                or body['document'].get('dataset_id')!=marker['dataset_id']
                or body['document'].get('dataset_revision')!=marker['dataset_revision']):
            raise ValueError('Saved preparation bytes differ')
        try:
            _validate_result(body['document'],asset,body['preparation'],base)
        except (KeyError,TypeError,AttributeError,IndexError,OverflowError):
            raise ValueError('Malformed saved preparation evidence') from None
        result=_public_info(preparation_id,revision,asset,body['document'],body['preparation'])
        if result.effective_private!=marker['effective_private']:raise ValueError('Saved preparation privacy differs')
        check_stop()
        for handle,content in ((marker_file,marker_raw),(body_file,raw)):
            if handle.sha256(65536,lambda _:check_stop())!=hashlib.sha256(content).hexdigest():
                raise ValueError('Saved preparation changed during read')
        current=store.get_dataset(Path(data_dir),marker['dataset_id'],admit=admit,
            max_metadata_bytes=MAX_METADATA_BYTES,verify_linked=False)
        if asdict(current)!=expected_metadata or _authority(asset,authorize_asset)!=base:
            raise ValueError('Saved preparation authority changed')
        check_stop()
        return result
