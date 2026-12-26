import { useCallback, useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Link } from 'react-router';
import { ApiError } from '../../api/client';
import { readOnlyRunsQuery } from '../../api/queries';
import type { RunInfo } from '../../api/types';
import { runPrivacyWarning } from '../../components/PrivateModelConsent';
import { ControlHelp, Explained, useExplained } from '../../components/ControlHelp';
import { Empty, ErrorState, Loading } from '../../components/StateViews';
import { accessRequired, sessionGeneration, useAccessRequired } from '../../api/accessSession';
import { observeStep, type SavedObservation } from '../microscope/modelState';
import { ComparedPrompts } from '../runs/ComparedPrompts';
import { MatchedValidation } from '../runs/MatchedValidation';
import { isActive, runAction } from '../../api/runQueries';
import { savedChoices, type SaveChoice } from '../runs/savedComparison';
import { archiveOffline } from '../../components/ArchiveNotice';
import '../runs/runs.css';

export function NativeFineTuningResult({id}:{id:string}) {
 const catalogue=useQuery({...readOnlyRunsQuery,refetchInterval:query=>query.state.data?.some(run=>run.id===id&&isActive(run))?1000:false});
 const run=catalogue.data?.find(run=>run.id===id);
 const [requested,setRequested]=useState<string>();
 const choices=run?savedChoices(run):[];
 const later=choices.find(s=>String(s.step)===(requested??String(choices.at(-1)?.step)));
 const [error,setError]=useState<unknown>();const [stopping,setStopping]=useState(false);
 const locked=useAccessRequired();
 const stopHelp=useExplained('fineTuning.native.stop','action');
 async function stop() {if(locked||stopping)return;setStopping(true);setError(undefined);try{await runAction(id,'stop');await catalogue.refetch();}catch(e){setError(e);}finally{setStopping(false);}}
 if(catalogue.isPending)return <Loading label="Loading the child run"/>;
 if(catalogue.isError)return <ErrorState error={catalogue.error} retry={()=>void catalogue.refetch()}/>;
 if(!run)return <Empty title="Child run unavailable" hint="Refresh the catalogue or open Runs to find its saved record." action={<button className="button" data-no-explain="view" onClick={()=>void catalogue.refetch()}>Refresh child record</button>}/>;
 if(!run.config.native_fine_tuning)return <Empty title="No native fine-tuning record" hint="This run does not record a verified native parent."/>;
 return <section className="section native-stack" aria-label="Fine-tuning before and after">
 <h2>Child run · before and after</h2><p><Link to={`/runs/${id}`}>Open child {id}</Link> · {run.status} · {run.step} of {run.total_steps} updates.</p>
 <p>Child step 0 holds the selected parent’s exact weights before this run. Later steps use the new text and a fresh optimiser. Its saves belong to this child; Continue in Runs resumes this child’s state.</p>
 {run.error&&<p role="alert">{run.error.message}{run.error.hint?` ${run.error.hint}`:''}</p>}
 {isActive(run)&&<><button className="button" data-action="fineTuning.native.stop" aria-describedby={stopHelp.help.describedId} disabled={stopping||locked} onClick={()=>void stop()}>Stop child run</button><ControlHelp {...stopHelp.help}/></>}
 {error!==undefined&&<ErrorState error={error}/>}
 <Explained id="fineTuning.native.later_save">{control=><label className="field"><span className="field__label">Later child save</span><select className="field__input" {...control} value={requested??(later?String(later.step):'')} onChange={e=>setRequested(e.target.value)}><option value="">Choose a saved step</option>{requested&&!later&&<option value={requested}>Requested save unavailable</option>}{choices.filter(s=>s.step>0).map(s=><option key={s.step} value={s.step}>Step {s.step} · {s.format}</option>)}</select></label>}</Explained>
 <p>Compare A: child zero with B: the selected later child save. Both record the new validation split. The original parent may record a different split; direct matched scoring would then refuse. We do not know whether the parent encountered this text earlier.</p>
 {!run.checkpoints.includes(0)||!later||later.step===0 ? <Empty title="Waiting for before and after saves" hint="A full child zero and a later saved step are needed. A stopped run can be continued from Runs."/> : archiveOffline(run)||run.checkpoint_location_connected===false||run.checkpoint_operation_pending ? <Empty title="Child weights unavailable" hint="Reconnect the recorded storage and finish any storage operation."/> : locked ? <Empty title="Access required"/> : <ChildComparison key={JSON.stringify([id,later,runPrivacyWarning(run),sessionGeneration()])} run={run} later={later}/>}
 </section>;
}
function ChildComparison({run,later}:{run:RunInfo;later:SaveChoice}) {
 const [record,setRecord]=useState<{before:SavedObservation;after:SavedObservation;deadline:number}>();
 const [confirmed,setConfirmed]=useState(false),[refused,setRefused]=useState(false),[busy,setBusy]=useState(false),[error,setError]=useState<unknown>();
 const privateSource=!!runPrivacyWarning(run)||refused;
 const active=useRef<AbortController|null>(null);const generation=sessionGeneration();
 const consentHelp=useExplained('fineTuning.native.compare_private'),verifyHelp=useExplained('fineTuning.native.verify','action');
 useEffect(()=>()=>active.current?.abort(),[]);
 useEffect(()=>{if(!record)return;const timer=window.setTimeout(()=>setRecord(undefined),Math.max(0,record.deadline-Date.now()));return()=>window.clearTimeout(timer);},[record]);
 const authorise=useCallback(()=>!!record&&Date.now()<record.deadline&&!accessRequired()&&sessionGeneration()===generation,[record,generation]);
 const failed=useCallback((e:unknown)=>{setError(e);setRecord(undefined);setConfirmed(false);if(e instanceof ApiError&&e.code==='private_training_data')setRefused(true);},[]);
 async function verify(){
 if(busy||(privateSource&&!confirmed)||accessRequired())return;
 const controller=new AbortController();active.current=controller;setBusy(true);setRecord(undefined);setError(undefined);
 const authorised=()=>!controller.signal.aborted&&!accessRequired()&&sessionGeneration()===generation;
 try{const before=await observeStep(run.id,0,privateSource&&confirmed,undefined,controller.signal,undefined,'checkpoint');
 if(!authorised())return;
 const after=await observeStep(run.id,later.step,privateSource&&confirmed,undefined,controller.signal,undefined,later.format);
 if(authorised())setRecord({before,after,deadline:Date.now()+15*60_000});
 }catch(e){if(authorised())failed(e);}finally{if(authorised())setBusy(false);}
 }
 return <div className="native-stack">
 {privateSource&&<><label className="choice"><input type="checkbox" checked={confirmed} disabled={busy} data-explain="fineTuning.native.compare_private" aria-describedby={consentHelp.help.describedId} onChange={e=>{setConfirmed(e.target.checked);setRecord(undefined);}}/>Allow private child weights for this comparison</label><ControlHelp {...consentHelp.help}/></>}
 <button className="button" data-action="fineTuning.native.verify" aria-describedby={verifyHelp.help.describedId} disabled={busy||(privateSource&&!confirmed)} onClick={()=>void verify()}>Verify before and after</button><ControlHelp {...verifyHelp.help}/>
 {busy&&<Loading label="Verifying child zero and the selected later save"/>}{error!==undefined&&<ErrorState error={error}/>}
 {record&&<div className="native-stack" key={record.deadline}>
 <p>Verified A: step 0 · B: step {later.step}. The buttons below recalculate evidence from these exact saves. Verification alone does not generate text or score targets.</p>
 <ComparedPrompts left={{run,observation:record.before}} right={{run,observation:record.after}} authorise={authorise} onFailure={(_side,error)=>failed(error)}/>
 <MatchedValidation left={{run,observation:record.before}} right={{run,observation:record.after}} authorise={authorise} onFailure={failed}/>
 </div>}
 </div>;
}
