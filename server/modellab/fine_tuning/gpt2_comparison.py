"""Matched owned saved-state observations; models run only on explicit execution."""
import math
import struct

from . import gpt2_contracts as c
from .gpt2_training import recorded_inputs
from .gpt2_runtime import checked_runtime
from .gpt2_comparison_authority import CheckedComparisonAccess

MAX_PROBABILITY_BYTES=262144


def probability_values(raw,vocab_size):
    """Read bounded little-endian measurements without normalising or clipping."""
    if (type(vocab_size) is not int or not 1<=vocab_size<=65536
            or not isinstance(raw,bytes) or len(raw)!=4*vocab_size or len(raw)>MAX_PROBABILITY_BYTES):
        raise ValueError('Probability byte bound differs')
    values=struct.unpack('<'+'f'*vocab_size,raw)
    if any(not math.isfinite(value) or not 0<=value<=1 for value in values) or not math.isclose(math.fsum(values),1.,rel_tol=0.,abs_tol=1e-6):
        raise ValueError('Invalid probability mass')
    return values


class ComparisonJobs:
    """Resolve current authority before bytes; keep result reads model-free."""
    def __init__(self,runs,*,lease_verifier):
        self.runs,self.assets,self.lease_verifier=runs,runs.assets,lease_verifier

    def _selected(self,request):
        if type(request) is not c.CompareRequest:raise ValueError('Strict comparison request required')
        c.CompareRequest.model_validate(request.model_dump(mode='json'))
        if not request.prompt or len(request.prompt.encode('utf-8'))>c.MAX_COMPARE_PROMPT:raise ValueError('A bounded written prompt is required')
        run=self.runs.worker.store.get(request.run_id,measure=False)
        if run.kind!='gpt2_lora':raise ValueError('An owned GPT-2 descendant is required')
        inputs=recorded_inputs(run.config)
        if request.step>inputs.identity['goal']:raise ValueError('Selected state exceeds original goal')
        asset,_=self.assets._asset_metadata(inputs.identity['asset_id'])
        if asset.revision!=inputs.identity['asset_revision']:raise ValueError('Selected owned asset changed')
        access=self.assets.access(asset.source_id,'compare')
        self.assets._authorise(access,request.confirm_private,'compare')
        private=inputs.effective_private or asset.effective_private or access.effective_private
        if private and not request.confirm_private:raise PermissionError('Private comparison needs acknowledgement')
        return run,inputs,asset,access,private

    def metadata(self,request):
        """Source and inherited/current privacy only; no saved weight reads."""
        _,_,asset,_,private=self._selected(request)
        return asset.source_id,private

    def execute(self,request,*,lease,check_stop,publish,check_cancel=None):
        """Measure sequential arms and publish while every checked input stays held."""
        import hashlib
        import os
        import time
        from contextlib import ExitStack
        from .gpt2_assets import strict_json
        from modellab.training.custody import PendingCustody
        from .gpt2_publication import open_checkpoint,pending_publication
        from .gpt2_preparation import digest
        if not callable(publish):raise ValueError('A trusted publication callback is required')
        run,inputs,selected,access,private=self._selected(request)
        identity=inputs.identity
        cancel=check_stop if check_cancel is None else check_cancel
        budget=None
        def health():
            cancel();lease.assert_active()
            if budget is not None:budget.check()
            custody=getattr(lease,'custody',None)
            if (self.lease_verifier(lease) is not True or getattr(lease,'operation_id',None)!=request.operation_id
                    or type(custody) is not PendingCustody or custody.operation_id!=request.operation_id
                    or custody.kind!='compare' or custody.matches_lease(lease) is not True):
                raise ValueError('Exact comparison ownership required')
        def authority():
            check_stop();health()
            current,current_inputs,current_asset,current_access,current_private=self._selected(request)
            if (current.config!=run.config or current_inputs!=inputs or current_asset!=selected
                    or current_access!=access or current_private!=private):raise ValueError('Comparison selection changed')
            self.assets._authorise(access,request.confirm_private,'compare');self.runs.recheck_run(run)
        authority()
        with ExitStack() as held:
            asset,receipt,preparation_path,_=held.enter_context(self.runs.open_owned(run,confirm_private=request.confirm_private))
            current_access=held.enter_context(CheckedComparisonAccess(self.runs,run,selected,access,private,request.confirm_private,health))
            runtime=checked_runtime(self.assets.executor,asset,lease,lease_verifier=self.lease_verifier,check_stop=health)
            if any(identity[k]!=v for k,v in runtime.execution_identity.items()):raise ValueError('Comparison execution identity changed')
            started=time.monotonic();budget=runtime.SessionBudget(request.operation_id.replace('-',''),started,started+900)
            preparation=runtime.InputFile.capture(preparation_path,limit=128*1024**2)
            body=strict_json(preparation.read());product=body['preparation']
            numerical=digest(dict(base=identity['base_digest'],documents=product['train']+product['validation'],
                exclusions=product['excluded'],windows=product['windows'],scope=product['base_training_scope'],split_seed=42))
            targets=product['validation_targets']
            heldout=digest(dict(version=1,windows=[w for w in product['windows'] if w['split']=='validation'],
                                targets=targets,numerical_preparation_revision=numerical))
            raw=os.pread(receipt.files['config.json'],65537,0)
            if len(raw)>65536:raise ValueError('Owned config exceeds bound')
            vocab=strict_json(raw)['vocab_size']
            if type(vocab) is not int or not 1<=vocab<=65536:raise ValueError('Original dictionary bound differs')
            if pending_publication(self.runs.worker.store,run):raise ValueError('Checkpoint publication is unresolved')
            sources=[];outputs=[]
            runtime_poll=held.enter_context(runtime.polling())
            def poll():
                # Copy/health callbacks must not repeatedly hash both saved
                # states. Keep current source, permission and descriptor checks.
                health();current_access();runtime_poll();receipt.recheck(health)
                preparation.recheck()
                for source in sources:source.check_identity()
                for output in outputs:output.recheck()
            def recheck():
                authority();poll();runtime.recheck();preparation.recheck()
                for source in sources:source.recheck()
                for output in outputs:output.recheck()
            zero=held.enter_context(open_checkpoint(self.runs.worker.store,run,0,request.zero_revision,identity=identity,check_stop=health))
            sources.append(zero)
            chosen=held.enter_context(open_checkpoint(self.runs.worker.store,run,request.step,request.expected_revision,identity=identity,check_stop=health))
            sources.append(chosen)
            arms=[];prompt_ids=None
            for source in (zero,chosen):
                recheck()
                restore=runtime.InputFile.capture(source.path,limit=16*1024**2)
                operation=dict(version=1,mode='compare',asset_id=identity['asset_id'],asset_revision=identity['asset_revision'],
                    base_digest=identity['base_digest'],files={'preparation':preparation.record('preparation.json'),'restore':restore.record('restore.safetensors')},
                    training=identity,restore_step=source.record.step,observation={'prompt':request.prompt,'prompt_ids':prompt_ids})
                arm,output=self._arm(runtime,receipt,lease,budget,operation,{'preparation':preparation,'restore':restore},
                    poll,identity,asset,numerical,heldout,targets,vocab)
                outputs.append(output);recheck()
                arms.append(arm);prompt_ids=arm['receipt']['prompt_ids']
            first,last=arms
            pieces={}
            for arm in arms:
                for token in arm['receipt']['top_tokens']:
                    if token['id'] in pieces and pieces[token['id']]!=token['piece']:raise ValueError('The two saved states give different text for the same token ID')
                    pieces[token['id']]=token['piece']
            union=sorted(pieces)
            def tokens(arm):return [c.NextToken(id=i,piece=pieces[i],probability=arm['values'][i]) for i in union]
            result=c.ComparisonInfo(run_id=run.id,base_revision=identity['asset_revision'],preparation_revision=identity['preparation_revision'],
                tokeniser_revision=asset.tokeniser_revision,zero_revision=request.zero_revision,step=request.step,revision=request.expected_revision,
                policy_revision=identity['policy_revision'],runtime_revision=identity['runtime_revision'],guard_revision=identity['guard_revision'],source_revision=identity['source_revision'],
                prompt_ids=prompt_ids,heldout_target_count=targets,zero_mean_loss=first['receipt']['mean_loss'],final_mean_loss=last['receipt']['mean_loss'],
                zero_next_tokens=tokens(first),final_next_tokens=tokens(last),
                timings=c.Timings(zero_wall_seconds=first['receipt']['operation_wall_seconds'],final_wall_seconds=last['receipt']['operation_wall_seconds'],
                    zero_cpu_seconds=first['receipt']['operation_cpu_seconds'],final_cpu_seconds=last['receipt']['operation_cpu_seconds']),
                resources=c.Resources(scope='sampled_guarded_child',sample_interval_ms=125,zero_peak_sampled_rss_bytes=first['rss'],final_peak_sampled_rss_bytes=last['rss']),
                effective_private=private,overlap_caveat='unknown_base_training_overlap',
                activation_mode=getattr(self.assets.executor,'activation_mode',asset.activation_mode))
            recheck();lease.confirm_teardown()
            published=publish(result,recheck)
            if published is not result:raise ValueError('Publication must return the exact checked result')
            return result

    def view(self,request,result,confirm_private):
        """Reopen exact current evidence without rerunning either observation."""
        from contextlib import ExitStack
        from .gpt2_publication import open_checkpoint,pending_publication
        from .gpt2_assets import HeldDirectory,read_metadata,strict_json
        if type(confirm_private) is not bool or type(result) is not c.ComparisonInfo:raise ValueError('Strict comparison receipt required')
        result=c.ComparisonInfo.model_validate(result.model_dump(mode='json'))
        current=request.model_copy(update={'confirm_private':confirm_private})
        run,inputs,asset,access,private=self._selected(current)
        if result.effective_private and not confirm_private:raise PermissionError('Private comparison needs acknowledgement')
        identity=inputs.identity
        expected=dict(run_id=run.id,base_revision=identity['asset_revision'],preparation_revision=identity['preparation_revision'],
            tokeniser_revision=asset.tokeniser_revision,zero_revision=request.zero_revision,step=request.step,revision=request.expected_revision,
            policy_revision=identity['policy_revision'],runtime_revision=identity['runtime_revision'],guard_revision=identity['guard_revision'],source_revision=identity['source_revision'])
        if any(getattr(result,key)!=value for key,value in expected.items()):raise ValueError('Stored comparison identity differs')
        def check():
            self.assets._authorise(access,confirm_private,'compare');self.runs.recheck_run(run)
            if not self.assets.asset_view(asset,confirm_private).available:raise ValueError('Current comparison approval is unavailable')
        check()
        with ExitStack() as held:
            _,receipt,path,_=held.enter_context(self.runs.open_owned(run,confirm_private=confirm_private))
            if pending_publication(self.runs.worker.store,run):raise ValueError('Checkpoint publication is unresolved')
            zero=held.enter_context(open_checkpoint(self.runs.worker.store,run,0,request.zero_revision,identity=identity,check_stop=check))
            chosen=held.enter_context(open_checkpoint(self.runs.worker.store,run,request.step,request.expected_revision,identity=identity,check_stop=check))
            with HeldDirectory(path.parent) as folder:body=strict_json(read_metadata(folder,path.name,128*1024**2))
            if result.heldout_target_count!=body['preparation']['validation_targets']:raise ValueError('Stored held-back target count differs')
            receipt.recheck(check);zero.recheck();chosen.recheck();check()
            return result.model_copy(update={'effective_private':result.effective_private or private})

    def _arm(self,runtime,asset_receipt,lease,budget,operation,inputs,check,identity,asset,numerical,heldout,targets,vocab):
        import hashlib
        import re
        from .gpt2_assets import construct_owned,CleanupUnconfirmed,HeldDirectory,read_metadata,strict_json,worker_unsettled
        from .gpt2_prepare_jobs import _settle
        from .gpt2_preparation import digest
        worker=None
        try:
            worker=construct_owned(runtime.ProductWorker,asset_receipt,runtime_authority=runtime,job_parent=self.runs.data_dir/'gpt2-work'/lease.operation_id,
                lease=lease,check_stop=check,operation=operation,inputs=inputs,session_budget=budget)
            guard=worker.probe.get('guard')
            if (not isinstance(guard,dict) or set(guard)!={'outside_read_refused','outside_write_refused','network_refused'}
                    or any(value is not True for value in guard.values())):
                raise ValueError('Comparison guard was not confirmed')
            structure=worker.command('inspect',{})
            if structure.get('base_digest')!=identity['base_digest'] or structure.get('shape_class')!=asset.shape_class:
                raise ValueError('Inspected comparison base differs')
            result=worker.command('compare',{})
            worker.close()
            if (worker_unsettled(worker) or not worker.closed or worker.process is None
                    or worker.process.poll()!=0 or worker._failure is not None or worker.stop_reason is not None):
                raise ValueError('Comparison exit is unconfirmed')
            lease.confirm_teardown();check()
            with HeldDirectory(worker.job) as folder:terminal=strict_json(read_metadata(folder,'supervisor.json',4*1024**2))
            if (not isinstance(worker.profile_revision,str) or not re.fullmatch('[0-9a-f]{64}',worker.profile_revision)
                    or terminal.get('child_exit_confirmed') is not True or type(terminal.get('return_code')) is not int or terminal['return_code']!=0
                    or terminal.get('stop_reason') is not None or terminal.get('source_revision')!=identity['source_revision']
                    or terminal.get('profile_revision')!=worker.profile_revision or digest(terminal.get('session_budget'))!=digest(budget.as_dict())):
                raise ValueError('Comparison terminal evidence differs')
            count=terminal.get('rss_sample_count');peak=terminal.get('peak_sampled_child_rss_bytes')
            if (type(count) is not int or count<0 or type(peak) is not int or not 0<=peak<=2**53-1
                    or type(terminal.get('sample_interval_ms')) is not int or terminal['sample_interval_ms']!=125):
                raise ValueError('Comparison resource evidence differs')
            _validate_receipt(result,identity,asset,operation,numerical,heldout,targets,vocab)
            vector=result['probability_vector']
            output=runtime.InputFile.capture(worker.job/'output/probabilities.f32',limit=MAX_PROBABILITY_BYTES)
            if (output.length,output.sha256)!=(vector['length'],vector['sha256']):raise ValueError('Probability output bytes differ')
            raw=output.read()
            if hashlib.sha256(raw).hexdigest()!=vector['sha256']:raise ValueError('Probability digest differs')
            values=probability_values(raw,vocab)
            expected=sorted(range(vocab),key=lambda i:(-values[i],i))[:8]
            if [token['id'] for token in result['top_tokens']]!=expected:raise ValueError('Reported top tokens differ from measured probabilities')
            output.recheck();check()
            return {'receipt':result,'values':values,'rss':peak if count else None},output
        except CleanupUnconfirmed as error:
            _settle(error.worker)
            raise
        finally:
            if worker is not None:_settle(worker)


def _validate_receipt(result,identity,asset,operation,numerical,heldout,targets,vocab):
    import hashlib
    import re
    fields={'run_id','lineage_revision','step','base_digest','preparation_revision','product_preparation_revision',
        'numerical_preparation_revision','tokeniser_revision','source_revision','runtime_revision','guard_revision','policy_revision',
        'heldout_revision','heldout_target_count','mean_loss','prompt_sha256','prompt_ids','top_tokens','probability_vector','available',
        'operation_cpu_seconds','operation_wall_seconds'}
    if not isinstance(result,dict) or set(result)!=fields or result['available'] is not False:raise ValueError('Comparison receipt fields differ')
    expected={key:identity[key] for key in ('run_id','lineage_revision','base_digest','preparation_revision','product_preparation_revision',
                                          'source_revision','runtime_revision','guard_revision','policy_revision')}
    expected.update(numerical_preparation_revision=numerical,tokeniser_revision=asset.tokeniser_revision,heldout_revision=heldout,
                    prompt_sha256=hashlib.sha256(operation['observation']['prompt'].encode('utf-8')).hexdigest())
    if any(result[key]!=value for key,value in expected.items()):raise ValueError('Comparison identity differs')
    if type(result['step']) is not int or result['step']!=operation['restore_step'] or type(result['heldout_target_count']) is not int or result['heldout_target_count']!=targets:
        raise ValueError('Comparison saved step or held-back targets differ')
    for key in ('mean_loss','operation_cpu_seconds','operation_wall_seconds'):
        value=result[key]
        if type(value) not in (int,float) or not math.isfinite(value) or value<0 or (key!='mean_loss' and value>900):raise ValueError('Comparison measurement bound differs')
    ids=result['prompt_ids'];pinned=operation['observation']['prompt_ids']
    if (not isinstance(ids,list) or not 1<=len(ids)<=asset.context_limit or any(type(i) is not int or not 0<=i<vocab for i in ids)
            or (pinned is not None and ids!=pinned)):raise ValueError('Comparison prompt IDs differ')
    tokens=result['top_tokens']
    if not isinstance(tokens,list) or len(tokens)!=min(vocab,8):raise ValueError('Top token bound differs')
    for token in tokens:
        if (not isinstance(token,dict) or set(token)!={'id','piece'} or type(token['id']) is not int or not 0<=token['id']<vocab
                or not isinstance(token['piece'],str) or len(token['piece'].encode('utf-8'))>1024):raise ValueError('Top token identity differs')
    vector=result['probability_vector']
    if (not isinstance(vector,dict) or set(vector)!={'name','length','sha256','vocab_size','dtype'} or vector['name']!='probabilities.f32'
            or type(vector['length']) is not int or vector['length']!=vocab*4 or type(vector['vocab_size']) is not int or vector['vocab_size']!=vocab
            or vector['dtype']!='float32-le' or not isinstance(vector['sha256'],str) or not re.fullmatch('[0-9a-f]{64}',vector['sha256'])):
        raise ValueError('Probability vector receipt differs')
