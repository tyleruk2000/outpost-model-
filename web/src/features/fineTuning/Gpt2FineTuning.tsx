import { Gpt2AcceptanceNotice } from './Gpt2FineTuningResult';
import { useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Link, useSearchParams } from 'react-router';
import { Page } from '../../components/Page';
import { Loading, Empty, ErrorState } from '../../components/StateViews';
import { ApiError } from '../../api/client';
import type { DatasetInfo } from '../../api/types';
import { datasetsQuery, datasetIsUsable } from '../datasets/queries';
import { accessRequired, sessionGeneration, useAccessRequired } from '../access/session';
import type { AssetInfo, JobInfo, PreparationInfo, ScanReceipt, SourceInfo } from './gpt2Types';
import { gpt2Api, waitForPoll } from './gpt2Api';
import { Gpt2PreparationReadout, Gpt2SavedRun } from './Gpt2FineTuningResult';
import './gpt2FineTuning.css';

type Action='scan'|'admit'|'prepare'|'start';
const labels:Record<Action,string>={scan:'scan',admit:'admission',prepare:'preparation',start:'new run'};
export function Gpt2FineTuning(){
 const [params,setParams]=useSearchParams();const savedRun=params.get('gpt2_run');
 const locked=useAccessRequired();const sources=useQuery({queryKey:['gpt2-sources'],queryFn:({signal})=>gpt2Api.sources(signal),staleTime:0});
 const datasets=useQuery(datasetsQuery);const [sourceId,setSourceId]=useState(''),[datasetId,setDatasetId]=useState(''),[visit,setVisit]=useState(0);
 const source=sources.data?.find(s=>s.source_id===sourceId),dataset=datasets.data?.find(d=>d.id===datasetId);
 return <Page title="Fine-tune a local GPT-2 model" lede="Keep the original model. Train a separate adapter on your prose, then measure two saved states on the same held-back text."><div className="gpt2-fine-tuning"><Gpt2AcceptanceNotice mode={sources.data?.some(s=>s.activation_mode==='isolated_acceptance')?'isolated_acceptance':undefined}/>
 <ol className="gpt2-flow"><li>Scan and admit the original</li><li>Prepare your prose</li><li>Train a new adapter</li><li>Compare saved states</li></ol>
 <p>This recipe learns next pieces throughout prose. It is not answer-only chat training. Own Qwen chat examples are still pending. GGUF and Ollama files are not supported.</p>
 <p>No model is downloaded here. <Link to="/guides/fine-tune-your-model">Read the local-model guide</Link>. Selecting a source or dataset does not scan, prepare or train.</p>
 {sources.isPending||datasets.isPending?<Loading label="Loading local sources and datasets"/>:sources.isError||datasets.isError?<ErrorState error={sources.error??datasets.error} retry={()=>{void sources.refetch();void datasets.refetch();}}/>:<>
 {!sources.data.length&&<Empty title="No configured local model sources" hint="Ask the operator to configure an existing supported GPT-2 bundle. This page cannot browse arbitrary paths or download a model."/>}
 {!datasets.data.length&&<Empty title="No prose dataset yet" action={<Link to="/datasets">Make a dataset</Link>}/>}
 <div className="gpt2-fields"><label className="field"><span className="field__label">Local model source</span><select className="field__input" value={sourceId} onChange={e=>setSourceId(e.target.value)}><option value="">Choose a local source</option>{sources.data.map(s=><option key={s.source_id} value={s.source_id}>{s.display_name}{s.effective_private?' · private':''}</option>)}</select></label>
 <label className="field"><span className="field__label">Prose dataset</span><select className="field__input" value={datasetId} onChange={e=>setDatasetId(e.target.value)}><option value="">Choose prose</option>{datasets.data.map(d=><option key={d.id} value={d.id} disabled={!datasetIsUsable(d)||!d.fingerprint}>{d.name}{d.private?' · private':''}{!datasetIsUsable(d)||!d.fingerprint?' · unavailable':''}</option>)}</select></label></div>
 <button className="button" onClick={()=>{setVisit(v=>v+1);void sources.refetch();void datasets.refetch();}}>Refresh source status</button>
 {locked?<Empty title="Access required" hint="Unlock the lab before reading or starting private work."/>:<Operations key={JSON.stringify([source,dataset?.id,dataset?.fingerprint,dataset?.private,dataset?.status,dataset?.source_availability?.connected,visit,sessionGeneration()])} source={source} dataset={dataset} onStarted={id=>{const next=new URLSearchParams(params);next.set('gpt2_run',id);setParams(next);}}/>}
 </>}
 {savedRun&&<Gpt2SavedRun key={savedRun} id={savedRun}/>}
 </div></Page>;
}

function Operations({source,dataset,onStarted}:{source?:SourceInfo;dataset?:DatasetInfo;onStarted:(id:string)=>void}){
 const [scan,setScan]=useState<ScanReceipt>(),[asset,setAsset]=useState<AssetInfo>(),[prepared,setPrepared]=useState<PreparationInfo>();
 const [consent,setConsent]=useState<Partial<Record<Action,boolean>>>({});const [busy,setBusy]=useState(false),[job,setJob]=useState<JobInfo>(),[error,setError]=useState<unknown>(),[child,setChild]=useState<string>();
 const [steps,setSteps]=useState('3'),[rate,setRate]=useState('0.005'),[seed,setSeed]=useState('42');
 const childLink=useRef<HTMLAnchorElement|null>(null);
 useEffect(()=>{if(child)childLink.current?.focus();},[child]);
 const active=useRef<AbortController|null>(null),mounted=useRef(true),operation=useRef<{key:string;id:string}|undefined>(undefined);const stopping=useRef(false),activeConfirmation=useRef(false);const generation=sessionGeneration();
 useEffect(()=>{mounted.current=true;return()=>{mounted.current=false;active.current?.abort();};},[]);
 const privateSource=source?.effective_private||asset?.effective_private||false;
 const privateData=privateSource||dataset?.private||prepared?.effective_private||false;
 const assetId=asset?.asset_id??source?.asset_id,assetRevision=asset?.revision??source?.revision;
 const ready=asset?asset.available:source?.status==='ready';
 const canPrepare=!!(ready&&assetId&&assetRevision&&dataset?.fingerprint&&datasetIsUsable(dataset));
 const valid=steps.trim()!==''&&Number.isInteger(Number(steps))&&Number(steps)>=1&&Number(steps)<=40&&seed.trim()!==''&&Number.isInteger(Number(seed))&&Number(seed)>=0&&Number(seed)<=2147483647&&rate.trim()!==''&&Number.isFinite(Number(rate))&&Number(rate)>=.000001&&Number(rate)<=.01;
 const needs=(action:Action)=>action==='scan'||action==='admit'?privateSource:privateData;
 const live=(controller:AbortController)=>mounted.current&&active.current===controller&&!controller.signal.aborted&&!accessRequired()&&sessionGeneration()===generation;
 const clearPrivate=()=>{setScan(undefined);setAsset(undefined);setPrepared(undefined);setConsent({});setJob(undefined);};
 async function perform(action:Action){
  if(!source||active.current||accessRequired()||(needs(action)&&!consent[action]))return;
  if(action==='admit'&&!scan||action==='prepare'&&!canPrepare||action==='start'&&(!prepared?.available||!valid))return;
  const controller=new AbortController();active.current=controller;setBusy(true);setError(undefined);setConsent({});setChild(undefined);setJob(undefined);
  const confirm=!!needs(action);activeConfirmation.current=confirm;let body:Record<string,unknown>;
  if(action==='scan')body={source_id:source.source_id,expected_config_revision:source.config_revision,confirm_private:confirm};
  else if(action==='admit')body={source_id:source.source_id,scan_id:scan!.scan_id,expected_source_revision:scan!.source_revision,confirm_private:confirm};
  else if(action==='prepare')body={asset_id:assetId,asset_revision:assetRevision,dataset_id:dataset!.id,expected_dataset_revision:dataset!.fingerprint,confirm_private:confirm};
  else body={preparation_id:prepared!.preparation_id,preparation_revision:prepared!.revision,steps:Number(steps),seed:Number(seed),learning_rate:Number(rate),confirm_private:confirm};
  const key=JSON.stringify([action,body]);if(operation.current?.key!==key)operation.current={key,id:crypto.randomUUID()};
  try{
   if(action==='start'){
    const r=await gpt2Api.start({...body,operation_id:operation.current.id} as Parameters<typeof gpt2Api.start>[0],controller.signal);
    if(live(controller)){setChild(r.id);onStarted(r.id);setPrepared(undefined);operation.current=undefined;}return;
   }
   if(action==='scan'){setScan(undefined);setAsset(undefined);setPrepared(undefined);}else if(action==='admit'){setAsset(undefined);setPrepared(undefined);}else setPrepared(undefined);
   let current=await gpt2Api[action]({...body,operation_id:operation.current.id} as never,controller.signal);
   if(!live(controller))return;
   while(current.status==='queued'||current.status==='running'){
    setJob(current);await waitForPoll(controller.signal);if(!live(controller))return;
    current=await gpt2Api.job(current.job_id,confirm,controller.signal);if(!live(controller))return;
   }
   setJob(current);
   if(current.kind===action&&current.operation_id===operation.current?.id&&['complete','failed','cancelled','interrupted'].includes(current.status))operation.current=undefined;
   if(current.status!=='complete'||!current.result)throw new Error(current.error?.message??`This job is ${current.status}. No result is ready.`);
   const r=current.result;
   if(current.kind!==action)throw new Error('The returned job does not match this operation.');
   if(action==='scan'&&'scan_id'in r&&r.source_id===source.source_id)setScan(r);
   else if(action==='admit'&&'asset_id'in r&&'parameter_count'in r&&r.source_id===source.source_id)setAsset(r);
   else if(action==='prepare'&&'preparation_id'in r&&r.asset_id===assetId&&r.asset_revision===assetRevision&&r.dataset_id===dataset?.id&&r.dataset_revision===dataset.fingerprint)setPrepared(r);
   else throw new Error('The saved result does not match the selected sources.');
   operation.current=undefined;
  }catch(e){if(live(controller)){setError(e);if(e instanceof ApiError&&(e.status===401||e.status===403))clearPrivate();}}
  finally{if(live(controller)){setBusy(false);active.current=null;}}
 }
 async function stopJob(){
  if(!job||!active.current||stopping.current)return;stopping.current=true;const controller=active.current;
  try{await gpt2Api.stopJob(job.job_id,activeConfirmation.current,controller.signal);}catch(e){if(live(controller))setError(e);}finally{stopping.current=false;}
 }
 function button(action:Action,title:string,disabled=false){return <div className="gpt2-stack">{needs(action)&&<label className="choice"><input type="checkbox" checked={!!consent[action]} disabled={busy} onChange={e=>setConsent(v=>({...v,[action]:e.target.checked}))}/>{`Allow private files for this ${labels[action]}`}</label>}<button className={`button${action==='start'?' button--primary':''}`} disabled={busy||disabled||!!needs(action)&&!consent[action]} onClick={()=>void perform(action)}>{title}</button></div>;}
 return <section className="gpt2-stack" aria-label="Explicit GPT-2 actions">
 {!source?<p role="status">Choose a configured model source first.</p>:<>
 {source.reasons.map((r,i)=><p role="status" key={`${r.code}-${i}`}>{r.message}</p>)}
 {source.status==='unavailable'&&<p role="status">This source is unavailable for training. Admission cannot bypass missing approval or an unsupported runtime.</p>}
 {button('scan','Scan local model')}{scan&&<><p>Scanned {scan.files.length} files · {scan.bundle_bytes} bytes. A scan is an inventory, not proof the model can train.</p>{button('admit','Admit this model',Date.parse(scan.expires_at)<=Date.now())}</>}
 {asset?<><h2>Admitted model evidence</h2><p>GPT-2 · {asset.parameter_count} parameters · {asset.weight_bytes} weight bytes · {asset.bundle_bytes} bundle bytes.</p><p>Original dictionary <code>{asset.tokeniser_revision}</code>. Model context {asset.context_limit}; this prose recipe uses at most 64 positions. CPU FP32 eligibility is separately checked; a size limit is not a memory measurement.</p>{asset.reasons.map((r,i)=><p role="status" key={`${r.code}-${i}`}>{r.message}</p>)}</>:source.asset_id&&<p>Model details are not loaded in this visit.</p>}
 {assetId&&<>{button('prepare','Prepare prose targets',!canPrepare)}{!dataset&&<p>Choose a ready prose dataset before preparation.</p>}</>}
 {prepared&&<><Gpt2PreparationReadout preparation={prepared}/><p>Start creates a new child adapter with a fresh AdamW optimiser. Step 0 has no adapter effect; the original model stays unchanged. Continue restores this child’s saved optimiser and random state towards its original goal.</p>
 <div className="gpt2-fields">{([['Updates',steps,setSteps,1,40],['Learning rate',rate,setRate,.000001,.01],['Seed',seed,setSeed,0,2147483647]] as const).map(([name,value,set,min,max])=><label className="field" key={name}><span className="field__label">{name}</span><input className="field__input" type="number" value={value} min={min} max={max} step={name==='Learning rate'?'any':1} disabled={busy} onChange={e=>{set(e.target.value);setConsent({});}}/></label>)}</div>
 <p>Save step 0 and every completed update, up to 41 states. The 900-second session limit includes reopening each saved state; it does not guarantee every dataset can finish 40 updates.</p>
 {button('start','Start new GPT-2 run',!prepared.available||!valid)}</>}
 </>}
 {busy&&<Loading label={job?`GPT-2 job ${job.status}`:'Submitting explicit action'}/>}
 {busy&&job&&(job.status==='queued'||job.status==='running')&&<><button className="button" onClick={()=>void stopJob()}>Stop job</button><p>Changing selection stops waiting on this page; it does not stop server work. Stop job asks the server to cancel and confirm cleanup.</p></>}
 {job?.status==='complete'&&<p role="status">{job.kind} completed. The checked result is shown above.</p>}
 {error!==undefined&&<ErrorState error={error}/>}{child&&<p role="status">New run created: <Link ref={childLink} to={`/runs/${encodeURIComponent(child)}`}>{child}</Link>. </p>}
 </section>;
}
