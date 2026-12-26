import { TableScroll } from '../../components/TableScroll';
import type { ComparisonInfo, PreparationInfo } from './gpt2Types';

export function Gpt2AcceptanceNotice({mode}:{mode?:string}) {
 return mode==='isolated_acceptance'?<p role="status">Isolated acceptance lab. These measurements await independent review before use in your main lab.</p>:null;
}

export function Gpt2PreparationReadout({preparation:p}:{preparation:PreparationInfo}) {
 return <section className="gpt2-stack" aria-label="Prepared prose targets"><Gpt2AcceptanceNotice mode={p.activation_mode}/><h2>Your text in the original dictionary</h2>
 <p>The split keeps whole documents together, after reconstruction and duplicate checks. This is not the catalogue’s usual 90/10 text split.</p>
 <p>{p.train_documents} training documents · {p.validation_documents} held-back documents. {p.train_targets} training targets · {p.validation_targets} held-back targets.</p>
 <p>Context up to {p.limits.block_size} positions · {p.limits.batch_size} windows per batch. The dictionary and its IDs stay fixed.</p>
 <TableScroll label="Actual prepared IDs and labels"><table className="data-table"><caption>Actual prepared IDs and labels</caption><thead><tr><th>Position</th><th>Input ID</th><th>Decoded token</th><th>Stored label</th></tr></thead><tbody>{p.sample.ids.map((id,i)=><tr key={i}><th scope="row">{i}</th><td>{id}</td><td><code>{JSON.stringify(p.sample.pieces[i])}</code></td><td>{p.sample.labels[i]===-100?'Ignored (−100)':p.sample.labels[i]}</td></tr>)}</tbody></table></TableScroll>
 <p>Labels are stored at their original positions. During training, each prediction is compared with the label at the next position. An ignored label contributes no loss. The end-of-text token can mark a real document ending; padding can use the same input ID while its label is ignored.</p>
 <p>{p.base_training_overlap==='unknown'?'It is unknown whether the original model saw this writing before.':'No exact overlap was found in the available records; that does not prove the original model never saw similar writing.'} Held-back documents are excluded from these new updates.</p>
 {p.exclusions.length>0&&<details><summary>{p.exclusions.length} excluded documents</summary><ul>{p.exclusions.map((e,i)=><li key={`${e.document_id}-${i}`}>{e.document_id}: {e.reason}</li>)}</ul></details>}
 {p.reasons.map((r,i)=><p role="status" key={`${r.code}-${i}`}>{r.message}</p>)}
 </section>;
}

export function Gpt2FineTuningResult({result:r}:{result:ComparisonInfo}) {
 const delta=r.final_mean_loss-r.zero_mean_loss;
 return <section className="gpt2-stack" aria-label="Saved GPT-2 comparison"><Gpt2AcceptanceNotice mode={r.activation_mode}/><h2>What changed on the same held-back text?</h2>
 <p>Run {r.run_id}: compare the zero-effect adapter at step 0 with saved step {r.step}. Both use the same original base, dictionary, prompt IDs and {r.heldout_target_count} held-back next-token targets.</p>
 <TableScroll label="Same held-back text, two saved states"><table className="data-table"><caption>Same held-back text, two saved states</caption><thead><tr><th>Saved state</th><th>Mean next-token loss</th><th>Observed wall time (s)</th><th>Peak sampled child memory (bytes)</th></tr></thead><tbody><tr><th scope="row">Step 0</th><td>{r.zero_mean_loss}</td><td>{r.timings.zero_wall_seconds}</td><td>{r.resources.zero_peak_sampled_rss_bytes??'Not measured'}</td></tr><tr><th scope="row">Step {r.step}</th><td>{r.final_mean_loss}</td><td>{r.timings.final_wall_seconds}</td><td>{r.resources.final_peak_sampled_rss_bytes??'Not measured'}</td></tr></tbody></table></TableScroll>
 <p>{delta>0?'The selected state has higher loss on these held-back targets.':delta<0?'The selected state has lower loss on these held-back targets.':'The two saved states have equal loss on these held-back targets.'} This is not a general measure of writing quality.</p>
 <p>It is unknown whether the original model saw this text during its earlier training. No text was generated: these are measured next-token probabilities for your fixed prompt.</p>
 <p>Exact prompt IDs: <code>{r.prompt_ids.join(', ')}</code></p>
 <TableScroll label="Measured next-token probabilities"><table className="data-table"><caption>Measured next-token probabilities</caption><thead><tr><th>State</th><th>ID</th><th>Token</th><th>Probability</th></tr></thead><tbody>{([['Step 0',r.zero_next_tokens],[`Step ${r.step}`,r.final_next_tokens]] as const).flatMap(([name,tokens])=>tokens.map((t,i)=><tr key={`${name}-${i}`}><th scope="row">{name}</th><td>{t.id}</td><td><code>{JSON.stringify(t.piece)}</code></td><td>{t.probability}</td></tr>))}</tbody></table></TableScroll>
 <p>Memory was sampled every {r.resources.sample_interval_ms} ms in the guarded child. This observation is not a guaranteed allocation limit or whole-machine measurement.</p>
 </section>;
}

import { type ChangeEvent, type ReactNode, useEffect, useId, useRef, useState } from 'react';
import { useLimits } from '../../api/limits';
import { describedBy } from '../../components/GenerationSettings';
import { fitsTextLimit, TextLimitNote } from '../../components/TextLimitNote';
import { useQuery } from '@tanstack/react-query';
import { Link } from 'react-router';
import { ApiError } from '../../api/client';
import type { RunInfo } from '../../api/types';
import { readOnlyRunsQuery } from '../../api/queries';
import { ControlHelp, Explained, useExplained } from '../../components/ControlHelp';
import { Loading, Empty, ErrorState } from '../../components/StateViews';
import { accessRequired, sessionGeneration, useAccessRequired } from '../../api/accessSession';
import { isActive, runAction } from '../../api/runQueries';
import type { JobInfo, PublicationState, SavedStateInfo } from './gpt2Types';
import { gpt2Api, waitForPoll } from './gpt2Api';

export function Gpt2SavedRun({id}:{id:string}){
 const catalogue=useQuery({...readOnlyRunsQuery,refetchInterval:q=>q.state.data?.some(r=>r.id===id&&isActive(r))?1000:false});
 const locked=useAccessRequired();const run=catalogue.data?.find(r=>r.id===id);
 if(catalogue.isPending)return <Loading label="Loading GPT-2 child metadata"/>;
 if(catalogue.isError)return <ErrorState error={catalogue.error} retry={()=>void catalogue.refetch()}/>;
 if(!run||run.kind!=='gpt2_lora')return <Empty title="GPT-2 child unavailable" action={<button className="button" data-no-explain="view" onClick={()=>void catalogue.refetch()}>Refresh child metadata</button>}/>;
 const marker=run.config.gpt2_product as {identity?:{lineage_revision?:unknown};effective_private?:unknown}|undefined;
 const lineage=marker?.identity?.lineage_revision;
 if(typeof lineage!=='string'||!/^[a-f0-9]{64}$/.test(lineage))return <Empty title="Verified child lineage unavailable" hint="No saved state or continuation can be requested without the recorded lineage."/>;
 return <section className="section gpt2-stack" aria-label="GPT-2 saved child"><h2>Your new adapter run</h2><p><Link to={`/runs/${encodeURIComponent(id)}`}>{id}</Link> · {run.status} · {run.step} of {run.total_steps} updates.</p>
 <p>The original base is unchanged. Step 0 has no adapter effect; later saved states belong to this child. Progress can include work that is not yet committed: only checked saved states can be reopened.</p>
 {locked?<Empty title="Access required"/>:<SavedActions key={JSON.stringify([id,lineage,marker?.effective_private,run.status,run.checkpoints,run.checkpoint_operation_pending,sessionGeneration()])} run={run} lineage={lineage} privateSource={marker?.effective_private!==false} refresh={()=>void catalogue.refetch()}/>}
 </section>;
}
function SavedActions({run,lineage,privateSource,refresh}:{run:RunInfo;lineage:string;privateSource:boolean;refresh:()=>void}){
 const [saved,setSaved]=useState<SavedStateInfo>(),[selected,setSelected]=useState(''),[prompt,setPrompt]=useState(''),[result,setResult]=useState<ComparisonInfo>();
 // The route counts UTF-8 bytes and characters (`GET /api/limits`), so the page counts the same.
 const promptLimit=useLimits().data?.text.gpt2_compare_prompt,promptOver=!!promptLimit&&!fitsTextLimit(prompt,promptLimit),promptCount=useId();
 const [consent,setConsent]=useState({read:false,compare:false,continue:false}),[busy,setBusy]=useState(false),[error,setError]=useState<unknown>(),[job,setJob]=useState<JobInfo>();
 const controller=useRef<AbortController|null>(null),mounted=useRef(true),retry=useRef<{key:string;id:string}|undefined>(undefined),stopPending=useRef(false);const generation=sessionGeneration();
 useEffect(()=>{mounted.current=true;return()=>{mounted.current=false;controller.current?.abort();};},[]);
 const help={read:useExplained('fineTuning.gpt2.read','action'),compare:useExplained('fineTuning.gpt2.compare','action'),continue:useExplained('fineTuning.gpt2.continue','action')};
 const consentHelp={read:useExplained('fineTuning.gpt2.read_private'),compare:useExplained('fineTuning.gpt2.compare_private'),continue:useExplained('fineTuning.gpt2.continue_private')};
 const stopRunHelp=useExplained('fineTuning.gpt2.stop_run','action'),stopComparisonHelp=useExplained('fineTuning.gpt2.stop_comparison','action');
 const later=saved?.states.find(s=>String(s.step)===selected),zero=saved?.states.find(s=>s.step===0);
 const privateRead=privateSource||saved?.effective_private===true;
 const live=(c:AbortController)=>mounted.current&&!c.signal.aborted&&controller.current===c&&!accessRequired()&&generation===sessionGeneration();
 const recoverable=['stopped','interrupted','failed'].includes(run.status);
 const canContinue=recoverable&&!!zero&&!!saved?.states.length&&saved.states.at(-1)!.step<run.total_steps;
 const unavailable=run.checkpoint_operation_pending||run.checkpoint_location_connected===false||run.archived;
 async function perform(action:'read'|'compare'|'continue'){
  if(controller.current||accessRequired()||unavailable||(privateRead&&!consent[action]))return;
  if(action==='continue'&&!canContinue)return;
  if(action==='compare'&&(!later||!zero||!prompt.trim()||promptOver))return;
  const c=new AbortController();controller.current=c;setBusy(true);setError(undefined);setJob(undefined);setConsent({read:false,compare:false,continue:false});
  const body=action==='compare'?{run_id:run.id,zero_revision:zero!.revision,step:later!.step,expected_revision:later!.revision,prompt,confirm_private:privateRead}:{expected_revision:lineage,confirm_private:privateRead};
  const key=JSON.stringify([action,body]);if(retry.current?.key!==key)retry.current={key,id:crypto.randomUUID()};
  try{
   if(action==='read'){
    setSaved(undefined);setResult(undefined);setSelected('');
    const r=await gpt2Api.saved(run.id,{expected_revision:lineage,confirm_private:privateRead},c.signal);
    if(!live(c))return;if(r.run_id!==run.id||r.lineage_revision!==lineage)throw new Error('Saved states do not match this child lineage.');setSaved(r);
   }else if(action==='continue'){
    await gpt2Api.continue(run.id,{expected_revision:lineage,confirm_private:privateRead,operation_id:retry.current.id},c.signal);if(live(c))refresh();
   }else{
    setResult(undefined);let current=await gpt2Api.compare({...body,operation_id:retry.current.id} as Parameters<typeof gpt2Api.compare>[0],c.signal);
    while(live(c)&&(current.status==='queued'||current.status==='running')){setJob(current);await waitForPoll(c.signal);if(!live(c))return;current=await gpt2Api.job(current.job_id,privateRead,c.signal);}
    if(!live(c))return;setJob(current);
    if(current.kind==='compare'&&current.operation_id===retry.current?.id&&['complete','failed','cancelled','interrupted'].includes(current.status))retry.current=undefined;
    if(current.kind!=='compare'||current.status!=='complete'||!current.result||!('zero_mean_loss'in current.result))throw new Error(current.error?.message??'Comparison is unavailable; no measured result is ready.');
    if(current.result.run_id!==run.id||current.result.step!==later!.step||current.result.zero_revision!==zero!.revision||current.result.revision!==later!.revision)throw new Error('Comparison does not match the selected states.');setResult(current.result);
   }
   if(live(c))retry.current=undefined;
  }catch(e){if(live(c)){setError(e);if(e instanceof ApiError&&(e.status===401||e.status===403)){setSaved(undefined);setSelected('');setResult(undefined);setJob(undefined);setPrompt('');}}}
  finally{if(live(c)){setBusy(false);controller.current=null;}}
 }
 // Each stop names its own target: the run, or the comparison job (lab-12e). The server can
 // accept a comparison while the run trains and refuse it the slot a moment later, so both
 // can be shown at once, and Stop GPT-2 run must still stop the run.
 async function stop(target:'run'|'comparison'){if(stopPending.current||accessRequired())return;if(target==='comparison'&&!(job&&controller.current))return;stopPending.current=true;try{if(target==='comparison')await gpt2Api.stopJob(job!.job_id,privateRead,controller.current!.signal);else await runAction(run.id,'stop');if(mounted.current)refresh();}catch(e){if(mounted.current)setError(e);}finally{stopPending.current=false;}}
 // Each acknowledgement's checkbox carries its own registry id, written out where it is used.
 const box=(action:'read'|'compare'|'continue')=>({type:'checkbox',checked:consent[action],disabled:busy,'aria-describedby':consentHelp[action].help.describedId,
  onChange:(e:ChangeEvent<HTMLInputElement>)=>setConsent(v=>({...v,[action]:e.target.checked}))});
 function acknowledgement(action:'read'|'compare'|'continue',label:string,checkbox:ReactNode){return privateRead?<><label className="choice">{checkbox}{label}</label><ControlHelp {...consentHelp[action].help}/></>:null;}
 return <div className="gpt2-stack">
 {isActive(run)&&<><button className="button" data-action="fineTuning.gpt2.stop_run" aria-describedby={stopRunHelp.help.describedId} onClick={()=>void stop('run')}>Stop GPT-2 run</button><ControlHelp {...stopRunHelp.help}/></>}
 {run.error&&<p role="alert">{run.error.message}{run.error.hint?` ${run.error.hint}`:''}</p>}
 {run.checkpoint_operation_pending&&!isActive(run)&&run.checkpoint_location_connected!==false&&!run.archived?<InterruptedSave run={run} lineage={lineage} privateSource={privateSource} refresh={refresh}/>
 :unavailable?<Empty title="Saved weights unavailable" hint="Reconnect storage and resolve the pending publication before reading or continuing."/>:<>
 {acknowledgement('read','Allow private saved files for this read',<input {...box('read')} data-explain="fineTuning.gpt2.read_private"/>)}<button className="button" data-action="fineTuning.gpt2.read" aria-describedby={help.read.help.describedId} disabled={busy||privateRead&&!consent.read} onClick={()=>void perform('read')}>Read saved states</button><ControlHelp {...help.read.help}/>
 {saved&&<><p>{saved.states.length?`Last committed step: ${saved.states.at(-1)!.step}. ${Math.max(0,run.total_steps-saved.states.at(-1)!.step)} updates remain towards the original goal.`:'No state is committed yet. No update is recorded in a saved state.'}</p>
 <Explained id="fineTuning.gpt2.saved_state">{control=><label className="field"><span className="field__label">Saved state to compare</span><select className="field__input" {...control} disabled={busy} value={selected} onChange={e=>{setSelected(e.target.value);setResult(undefined);setConsent(v=>({...v,compare:false}));}}><option value="">Choose an exact saved state</option>{saved.states.filter(s=>s.step>0).map(s=><option key={s.step} value={s.step}>Step {s.step}</option>)}</select></label>}</Explained>
 <Explained id="fineTuning.gpt2.prompt">{control=><><label className="field"><span className="field__label">Fixed prompt</span><textarea className="field__input" {...control} disabled={busy} value={prompt} aria-invalid={promptOver||undefined} aria-describedby={describedBy(control,promptLimit&&promptCount)} onChange={e=>{setPrompt(e.target.value);setResult(undefined);setConsent(v=>({...v,compare:false}));}}/></label>{promptLimit&&<TextLimitNote id={promptCount} text={prompt} limit={promptLimit}/>}</>}</Explained>
 <p>This prompt is used to measure next-token probabilities in both states. No reply is generated.</p>{acknowledgement('compare','Allow private sources for this comparison',<input {...box('compare')} data-explain="fineTuning.gpt2.compare_private"/>)}
 <button className="button" data-action="fineTuning.gpt2.compare" aria-describedby={help.compare.help.describedId} disabled={busy||!later||!zero||!prompt.trim()||promptOver||privateRead&&!consent.compare} onClick={()=>void perform('compare')}>Compare saved states</button><ControlHelp {...help.compare.help}/></>}
 {recoverable&&!saved&&<p>Read saved states to check whether this child has a committed state to continue from.</p>}
 {canContinue&&<><p>Continue restores the latest committed state towards the same {run.total_steps}-update goal. It does not use the reader’s selected step or change the settings.</p>{acknowledgement('continue','Allow private sources for this continuation',<input {...box('continue')} data-explain="fineTuning.gpt2.continue_private"/>)}<button className="button" data-action="fineTuning.gpt2.continue" aria-describedby={help.continue.help.describedId} disabled={busy||privateRead&&!consent.continue} onClick={()=>void perform('continue')}>{`Continue towards ${run.total_steps} updates`}</button><ControlHelp {...help.continue.help}/></>}
 </>}
 {busy&&<Loading label={job?`Comparison ${job.status}`:'Checking the exact saved operation'}/>}{busy&&job&&(job.status==='queued'||job.status==='running')&&<><button className="button" data-action="fineTuning.gpt2.stop_comparison" aria-describedby={stopComparisonHelp.help.describedId} onClick={()=>void stop('comparison')}>Stop comparison</button><ControlHelp {...stopComparisonHelp.help}/></>}
 {error!==undefined&&<ErrorState error={error}/>}{result&&<Gpt2FineTuningResult result={result}/>}
 </div>;
}

/** An interrupted save: a read-only check first, then, only if the save's file and
 * record are complete, an explicit second press that adds that one step to the run's
 * saved states (server: gpt2_publication.publication_state, recover_operation). */
function InterruptedSave({run,lineage,privateSource,refresh}:{run:RunInfo;lineage:string;privateSource:boolean;refresh:()=>void}){
 const [state,setState]=useState<PublicationState>(),[busy,setBusy]=useState(false),[error,setError]=useState<unknown>();
 const [consent,setConsent]=useState({check:false,finish:false});
 const controller=useRef<AbortController|null>(null),mounted=useRef(true);
 useEffect(()=>{mounted.current=true;return()=>{mounted.current=false;controller.current?.abort();};},[]);
 const help={check:useExplained('fineTuning.gpt2.check_save','action'),finish:useExplained('fineTuning.gpt2.finish_save','action')};
 const consentHelp={check:useExplained('fineTuning.gpt2.check_save_private'),finish:useExplained('fineTuning.gpt2.finish_save_private')};
 async function send(action:'check'|'finish'){
  if(controller.current||accessRequired()||(privateSource&&!consent[action]))return;
  if(action==='finish'&&(state?.state!=='recoverable'||state.step===null||state.operation_id===null))return;
  const c=new AbortController();controller.current=c;setBusy(true);setError(undefined);setConsent({check:false,finish:false});
  try{
   const body={expected_revision:lineage,confirm_private:privateSource};
   const next=action==='check'?await gpt2Api.publication(run.id,body,c.signal)
    :await gpt2Api.finishPublication(run.id,{...body,operation_id:state!.operation_id!,step:state!.step!},c.signal);
   if(!mounted.current||c.signal.aborted)return;
   if(next.run_id!==run.id)throw new Error('The check does not match this run.');
   setState(next);if(action==='finish')refresh();
  }catch(e){if(mounted.current&&!c.signal.aborted){setError(e);setState(undefined);}}
  finally{if(mounted.current){setBusy(false);controller.current=null;}}
 }
 const box=(action:'check'|'finish')=>({type:'checkbox',checked:consent[action],disabled:busy,'aria-describedby':consentHelp[action].help.describedId,
  onChange:(e:ChangeEvent<HTMLInputElement>)=>setConsent(v=>({...v,[action]:e.target.checked}))});
 return <section className="gpt2-stack" aria-label="Interrupted save"><h3>A save was interrupted</h3>
 <p>Reading, comparing and continuing wait until the lab knows what the interrupted save left. The check only reads; it changes nothing.</p>
 {privateSource&&<><label className="choice"><input {...box('check')} data-explain="fineTuning.gpt2.check_save_private"/>Allow private saved files for this check</label><ControlHelp {...consentHelp.check.help}/></>}
 <button className="button" data-action="fineTuning.gpt2.check_save" aria-describedby={help.check.help.describedId} disabled={busy||privateSource&&!consent.check} onClick={()=>void send('check')}>Check the interrupted save</button><ControlHelp {...help.check.help}/>
 {busy&&<Loading label="Checking the interrupted save"/>}
 {state&&<p role="status">{state.message}</p>}
 {state?.state==='recoverable'&&state.step!==null&&<>
  {privateSource&&<><label className="choice"><input {...box('finish')} data-explain="fineTuning.gpt2.finish_save_private"/>Allow private saved files to finish this save</label><ControlHelp {...consentHelp.finish.help}/></>}
  <button className="button" data-action="fineTuning.gpt2.finish_save" aria-describedby={help.finish.help.describedId} disabled={busy||privateSource&&!consent.finish} onClick={()=>void send('finish')}>{`Finish saving step ${state.step}`}</button><ControlHelp {...help.finish.help}/></>}
 {error!==undefined&&<ErrorState error={error}/>}
 </section>;
}
