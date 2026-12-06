"""Sequential fresh guarded comparison arms, separate from the training worker."""
from __future__ import annotations
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import uuid
import psutil
from . import chat_lesson_contract as c
from . import chat_process as p
from .chat_device_probe import dependency_fingerprint,_bounded_file,platform_fingerprint
from .chat_custody import construct_owned,cleanup_owned
from .chat_results import heldout_rows,literal_scores,failed_arm,split_metrics,make_envelope
ROOT=Path(__file__).resolve().parents[3]
HELPER='examples/standard_tools/chat_tuning_evaluator/worker.py'
LOCK_PATH='runtime/chat_tuning_evaluator/source-hashes.json'
LOCK_MEMBERS=frozenset((HELPER,'examples/standard_tools/chat_tuning/evaluate.py',
    'server/modellab/tuning/chat_evaluation.py','server/modellab/tuning/chat_results.py',
    'server/modellab/tuning/chat_custody.py',
    'server/modellab/tuning/chat_process.py','server/modellab/tuning/chat_protocol.py',
    'server/modellab/tuning/chat_lesson_contract.py',
    'server/modellab/tuning/authored_chat.json','server/modellab/tuning/authored_chat_rubric.json',
    'server/modellab/tuning/authored_chat_inputs.json'))


def verified_evaluator_sources():
    manifest=json.loads(_bounded_file(ROOT/LOCK_PATH,16384))
    if set(manifest)!=LOCK_MEMBERS:raise ValueError('evaluator source inventory mismatch')
    for name,expected in manifest.items():
        if hashlib.sha256(_bounded_file(ROOT/name,262144)).hexdigest()!=expected:
            raise ValueError('evaluator source changed')
    return c.digest(manifest)


def checked_identity(identity,saved):
    identity=c.RunIdentity.model_validate(identity)
    if identity.guard_revision!=c.GUARD_POLICY_SHA256 or identity.generation_revision!=c.DECODING_SHA256:
        raise ValueError('evaluation guard or decoding identity changed')
    if (saved.manifest['identity']!=identity.model_dump(mode='json') or saved.manifest['step']!=12
        or saved.manifest['next_cursor']!=12 or saved.manifest['worker_revision']!=p.checked_sources()):
        raise ValueError('evaluation requires the exact final accepted checkpoint')
    saved.recheck()
    return identity


class EvaluationWorker(p.NativeWorker):
    """Accepted watchdog/ownership implementation, independently locked new entry."""
    def __init__(self,receipt,identity,saved,arm,check_stop=lambda:None,*,job_parent=None):
        self.process=None;self.creation_time=None;self.lock_fd=None;self.sequence=0;self.buffer=b'';self.stderr=b''
        self.samples=[];self.checkpoint_observations=[];self._caller_check_stop=check_stop;self.receipt=receipt;self.closed=False
        self.started=time.monotonic();self.signal_outcome=None;self.stop_reason=None;self.profile_revision=None
        self.stage_deadline=self.started+c.STAGE_LIMITS['verify_seconds'];self._ensure_lifetime()
        self._inference_deadline=None
        platform_fingerprint();self.hardware='Apple M2 Max'
        self.source_revision=p.checked_sources();self.evaluator_revision=verified_evaluator_sources()
        self.identity=checked_identity(identity,saved);self.arm=arm
        if arm not in ('base','tuned'):raise ValueError('invalid arm')
        if receipt.asset_revision!=c.ASSET_REVISION:raise ValueError('asset revision mismatch')
        self.python=ROOT/'examples/standard_tools/.venv/bin/python'
        if not self.python.is_file():raise ValueError('optional runtime missing')
        if psutil.virtual_memory().available<c.RESOURCE_POLICY['minimum_parent_available_bytes_before_open']:
            raise ValueError('insufficient parent available memory')
        parent=Path(job_parent) if job_parent else Path(tempfile.mkdtemp(prefix='modellab-evaluation-'))
        parent.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(parent).free<c.disk_budget()['admission_required_bytes']:raise ValueError('insufficient job volume space')
        self.job=Path(tempfile.mkdtemp(prefix=arm+'-',dir=parent)).resolve()
        (self.job/'output').mkdir();(parent/'outside-sentinel').write_bytes(b'authored disposable boundary sentinel')
        self.session_revision=c.digest({'job':self.job.name,'nonce':uuid.uuid4().hex})
        try:
            self._acquire_model_slot()
            p.copy_receipt(receipt,self.job/'model',self.check_stop,weights=True)
            with saved.handle.open() as source,(self.job/'restore.safetensors').open('xb') as out:
                raw=source.read(c.STAGE_LIMITS['checkpoint_bytes']+1)
                if len(raw)>c.STAGE_LIMITS['checkpoint_bytes'] or hashlib.sha256(raw).hexdigest()!=saved.revision:
                    raise ValueError('checkpoint copy identity mismatch')
                out.write(raw)
            saved.recheck()
            (self.job/'fixture.json').write_bytes(c._checked_file('authored_chat.json',c.FIXTURE_SHA256))
            (self.job/'case_inputs.json').write_bytes(c._checked_file('authored_chat_inputs.json',c.CASE_INPUTS_SHA256))
            config=dict(identity=self.identity.model_dump(mode='json'),arm=arm,checkpoint_revision=saved.revision,evaluator_revision=self.evaluator_revision)
            (self.job/'evaluation.json').write_text(json.dumps(config))
            roots=[self.job,ROOT/'examples/standard_tools/chat_tuning',ROOT/'examples/standard_tools/chat_tuning_evaluator',
                ROOT/'runtime/chat_tuning',self.python.parent.parent.resolve(),self.python.resolve().parent.parent]
            self.profile=p.seatbelt_profile(roots,self.job,executables=p.interpreter_executables(self.python));self.profile_revision=hashlib.sha256(self.profile.encode()).hexdigest()
            # Recorded; passed inline (-p) so nothing is re-read from disk.
            (self.job/'profile.sb').write_text(self.profile)
            self.process=subprocess.Popen(['/usr/bin/sandbox-exec','-p',self.profile,str(self.python),'-I',str(ROOT/HELPER),str(self.job)],
                cwd=self.job,env=evaluation_environment(self.job),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                start_new_session=True,bufsize=0,pass_fds=(self.lock_fd,))
            self.creation_time=psutil.Process(self.process.pid).create_time();self._start_watchdog()
            self.probe=self.command('probe',{})
            if set(self.probe)!={'network_errno','outside_read_errno','outside_write_errno'} or any(type(x) is not int or x not in (errno.EACCES,errno.EPERM) for x in self.probe.values()):
                raise ValueError('evaluation native guard evidence missing')
        except BaseException:
            self.abort();raise

    def check_stop(self):
        super().check_stop()
        if self._inference_deadline is not None and time.monotonic()>=self._inference_deadline:
            raise TimeoutError('fixed per-arm inference deadline')

    def evaluate(self):
        # One 120 s budget for all six cases in this arm, including idle time.
        if self._inference_deadline is not None:raise ValueError('arm evaluation already attempted')
        self._inference_deadline=time.monotonic()+c.STAGE_LIMITS['inference_seconds']
        return self.command('evaluate',{})


def validate_report(report,identity,revision,evaluator_revision,arm):
    if not isinstance(report,dict) or set(report)-{'arm','identity','checkpoint_revision','evaluator_revision','cases','adapter_digest'}:
        raise ValueError('arm report fields')
    if any(report.get(k)!=v for k,v in dict(arm=arm,identity=identity.model_dump(mode='json'),
        checkpoint_revision=revision,evaluator_revision=evaluator_revision).items()):raise ValueError('arm report identity changed')
    rows=heldout_rows();items=report.get('cases')
    if not isinstance(items,list) or len(items)>6:raise ValueError('arm case count')
    for item,row in zip(items,rows):
        if set(item)!={'id','split','input','loss','generation'} or (item['id'],item['split'])!=(row.id,row.split):
            raise ValueError('arm case identity/order changed')
        observed=c.ObservedInput.model_validate(item['input']);expected=c.load_case_input(row.id)
        if observed.rendered_prompt!=expected['rendered_prompt'] or list(observed.input_ids)!=expected['input_ids'] or observed.template_revision!=c.TEMPLATE_REVISION or observed.tokeniser_revision!=c.TOKENISER_REVISION:
            raise ValueError('arm exact input differs')
        loss=item['loss']
        if loss is not None:
            if (set(loss)!={'nll_sum','valid_labels','target_observation'} or type(loss['nll_sum']) is not float
                or not math.isfinite(loss['nll_sum']) or loss['nll_sum']<0 or type(loss['valid_labels']) is not int or not 1<=loss['valid_labels']<=128):raise ValueError('arm NLL measurement invalid')
            target=loss['target_observation']
            if set(target)!={'target_position','token_id','probability','candidates'} or target['target_position']!=len(observed.input_ids):raise ValueError('target observation mismatch')
            candidates=target['candidates']
            if not isinstance(candidates,list) or len(candidates)!=5 or len({v['token_id'] for v in candidates})!=5:raise ValueError('candidate observations invalid')
            for value in [target,*candidates]:
                if type(value['token_id']) is not int or not 0<=value['token_id']<151669 or type(value['probability']) is not float or not math.isfinite(value['probability']) or not 0<=value['probability']<=1:raise ValueError('candidate observation invalid')
        generation=item['generation']
        if generation is not None:
            if set(generation)!={'status','reply','generated_ids','stop_token_id','reason'}:raise ValueError('generation fields')
            ids=generation['generated_ids']
            if not isinstance(ids,list) or len(ids)>64 or any(type(i) is not int or not 0<=i<151669 for i in ids):raise ValueError('generation IDs bound')
            if not isinstance(generation['reply'],str) or len(generation['reply'].encode())>8192:raise ValueError('reply bound')
            stopped=bool(ids) and ids[-1] in c.DECODING['eos_token_ids']
            if any(i in c.DECODING['eos_token_ids'] for i in ids[:-1]) or (stopped!=(generation['status']=='complete')) or generation['status'] not in ('complete','incomplete'):
                raise ValueError('generation stop policy differs')
            if generation['stop_token_id']!=(ids[-1] if stopped else None) or ((generation['reason'] is None)!=stopped):raise ValueError('generation stop reason differs')
    return report


def observed_arm(item,row,failure):
    if item is None:return None,failed_arm(failure or 'unavailable','No reply observation was completed.')
    loss=item['loss'];generation=item['generation'];observed=c.ObservedInput.model_validate(item['input'])
    status=generation['status'] if generation else failure or 'unavailable'
    if failure and (not generation or (status=='incomplete' and len(generation['generated_ids'])<64)):status=failure
    text=generation['reply'] if generation else None
    reason=None if status=='complete' else ('The fixed generation cap was reached.' if status=='incomplete' else 'The guarded arm ended before this reply completed.')
    scores=literal_scores(text,row) if text is not None and status in ('complete','incomplete') else None
    return observed,c.ReplyArm(status=status,reply=text,reason=reason,
        loss=loss['nll_sum']/loss['valid_labels'] if loss else None,valid_labels=loss['valid_labels'] if loss else 0,
        scores=scores,scores_unavailable_reason=None if scores else 'No completed reply to review.',
        loss_unavailable_reason=None if loss else 'No completed answer-only loss observation.')


def evaluate_comparison(receipt,run_id,identity,saved,*,job_parent,check_stop=lambda:None,phase_changed=lambda phase:None,worker_factory=None):
    """Run under the queue's existing ownership; never starts or publishes training."""
    identity=checked_identity(identity,saved)
    # Validate IDs even when both native arms cannot start.
    c.ComparisonResponse(run_id=run_id,status='running',reason='Comparison is running.',result=None)
    dependencies=dependency_fingerprint(receipt,identity.device);source=verified_evaluator_sources()
    reports={};proofs={};failures={}
    def recheck():
        check_stop();saved.recheck();receipt.recheck(check_stop)
        checked_identity(identity,saved)
        if verified_evaluator_sources()!=source:raise ValueError('evaluator source changed')
        check_dependencies(dependency_fingerprint(receipt,identity.device),dependencies)
    for arm in ('base','tuned'):
        recheck();phase_changed(arm);check_stop()
        worker=None;report=None;failure=None;open_observation=None;close_observation=None;error_text=None
        # Constructor failures remain fatal: the factory owns the instance before
        # __init__ and must retain custody until cleanup is confirmed.
        worker=(construct_owned(EvaluationWorker,receipt,identity,saved,arm,check_stop,job_parent=job_parent)
                if worker_factory is None else worker_factory(receipt,identity,saved,arm,check_stop,job_parent=job_parent))
        try:
            open_observation=worker.command('open',{})
            expected=dict(device=identity.device,dtype='float32',checkpoint_revision=saved.revision,
                source_revision=dependencies['source_revision'],training_performed=False)
            if set(open_observation)!=set(expected)|{'base_digest'} or any(open_observation[k]!=v for k,v in expected.items()):raise ValueError('actual evaluator open identity mismatch')
            report=worker.evaluate();worker.check_stop();close_observation=worker.close()
        except (InterruptedError,TimeoutError,RuntimeError,OSError,ValueError) as error:
            failure=operational_failure(error)
            error_text=str(error)[:2048]
        finally:
            if worker is not None:cleanup_owned(worker)
        # Identity/validation errors are deliberately fatal, never converted to a successful receipt.
        if worker is not None:
            supervisor_bytes=_bounded_file(worker.job/'supervisor.json',2**20)
            supervisor=json.loads(supervisor_bytes)
            if not supervisor['child_exit_confirmed'] or worker._watchdog_thread.is_alive():raise ValueError('evaluation child reap unconfirmed')
            progress=worker.job/'output/progress.json'
            if report is None and progress.exists():report=json.loads(_bounded_file(progress,c.MAX_RECEIPT_BYTES))
            if failure is None and (supervisor['return_code']!=0 or supervisor['stop_reason'] is not None or supervisor['rss_sample_count']<1):raise ValueError('successful arm lacks complete supervisor evidence')
            proofs[arm]=dict(profile_revision=worker.profile_revision,session_revision=worker.session_revision,
                probe=worker.probe,open=open_observation,close=close_observation,
                supervisor={k:v for k,v in supervisor.items() if k not in ('samples','checkpoint_observations')},
                supervisor_sha256=hashlib.sha256(supervisor_bytes).hexdigest(),error=error_text)
        else:proofs[arm]=dict(error=error_text)
        recheck()
        if report is not None:validate_report(report,identity,saved.revision,source,arm)
        reports[arm]=report;failures[arm]=failure
        # Cancellation still belongs to the queue; never start the next arm after stop.
        check_stop()
    cases=[]
    for index,row in enumerate(heldout_rows()):
        values={}
        for arm in ('base','tuned'):
            report=reports[arm];item=report['cases'][index] if report and len(report['cases'])>index else None
            observed,result=observed_arm(item,row,failures[arm]);values[arm+'_input']=observed;values[arm]=result
        cases.append(c.ComparedCase(id=row.id,split=row.split,**values))
    body=dict(run_id=run_id,identity=identity.model_dump(mode='json'),final_step=12,checkpoint_revision=saved.revision,
        evaluated_runtime_revision=c.RUNTIME_SHA256,decoding_revision=c.DECODING_SHA256,
        cases=[v.model_dump(mode='json') for v in cases],split_metrics=[v.model_dump(mode='json') for v in split_metrics(cases)])
    body['receipt_revision']=c.digest(body)
    evidence=dict(evaluator_revision=source,dependencies=dependencies,checkpoint_revision=saved.revision,
        inference_scope='120 seconds per arm across all six cases',arms=proofs,raw_reports=reports,failures=failures)
    check_raw_comparison(c.Comparison.model_validate(body),reports,failures)
    result=make_envelope(body,evidence);recheck();phase_changed('measured');check_stop()
    return result


def check_dependencies(current,recorded):
    if current!=recorded:raise ValueError('evaluation dependencies changed')


def read_verified_comparison(directory,receipt,run_id,identity,saved):
    """GET seam: bounded saved reads and passive identity checks; never spawns."""
    from .chat_results import read_envelope,checked_comparison
    identity=checked_identity(identity,saved)
    before=dependency_fingerprint(receipt,identity.device)
    source=verified_evaluator_sources()
    value=read_envelope(directory);evidence=value['evidence']
    if evidence['evaluator_revision']!=source or evidence['checkpoint_revision']!=saved.revision:
        raise ValueError('saved evaluation source or checkpoint changed')
    check_dependencies(before,evidence['dependencies'])
    result=checked_comparison(value['comparison'])
    if result.run_id!=run_id or result.identity!=identity or result.checkpoint_revision!=saved.revision:
        raise ValueError('saved comparison identity mismatch')
    for arm in ('base','tuned'):
        report=evidence['raw_reports'][arm]
        if report is not None:validate_report(report,identity,saved.revision,source,arm)
    check_raw_comparison(result,evidence['raw_reports'],evidence['failures'])
    saved.recheck();receipt.recheck()
    check_dependencies(dependency_fingerprint(receipt,identity.device),before)
    if verified_evaluator_sources()!=source:raise ValueError('evaluator source changed')
    return c.ComparisonResponse(run_id=run_id,status='available',reason=None,result=result)


def check_raw_comparison(result,reports,failures):
    if set(reports)!= {'base','tuned'} or set(failures)!= {'base','tuned'}:raise ValueError('raw arm inventory')
    for index,row in enumerate(heldout_rows()):
        for arm in ('base','tuned'):
            if failures[arm] not in (None,'timeout','stopped','unavailable'):raise ValueError('raw failure state')
            report=reports[arm]
            item=report['cases'][index] if report and len(report['cases'])>index else None
            observed,outcome=observed_arm(item,row,failures[arm])
            if getattr(result.cases[index],arm)!=outcome or getattr(result.cases[index],arm+'_input')!=observed:
                raise ValueError('published reply differs from raw arm observation')


def evaluation_environment(job):
    # Foundation's user-cache location ignores XDG_CACHE_HOME. Redirect its
    # native cache into the same already-authorised job cache; widen no fence.
    return {**p.runtime_environment(job),'CFFIXED_USER_HOME':str(job/'cache')}


def recheck_comparison_inputs(receipt,saved,envelope,check_stop=lambda:None):
    """The publication callback: recheck every authority immediately before rename."""
    from .chat_results import checked_envelope,checked_comparison
    value=checked_envelope(envelope);result=checked_comparison(value['comparison']);evidence=value['evidence']
    check_stop();saved.recheck();receipt.recheck(check_stop)
    checked_identity(result.identity,saved)
    if saved.revision!=result.checkpoint_revision or saved.revision!=evidence['checkpoint_revision']:
        raise ValueError('comparison checkpoint changed before publication')
    if verified_evaluator_sources()!=evidence['evaluator_revision']:raise ValueError('evaluator source changed')
    check_dependencies(dependency_fingerprint(receipt,result.identity.device),evidence['dependencies'])
    check_stop();saved.recheck();receipt.recheck(check_stop)


def operational_failure(error):
    # Bounds raised by the reused supervisor are operational refusals. Identity,
    # source and schema ValueErrors remain fatal and cannot publish a comparison.
    if isinstance(error,ValueError) and str(error) not in ('native stderr bound','native reply bound'):raise error
    return 'stopped' if isinstance(error,InterruptedError) else 'timeout' if isinstance(error,TimeoutError) else 'unavailable'
