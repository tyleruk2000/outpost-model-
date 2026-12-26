import { Gpt2AcceptanceNotice } from './Gpt2FineTuningResult';
import { type ChangeEvent, type ReactNode, useEffect, useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { ConfirmDeletion, serverDeletion } from '../../components/ConfirmDeletion';
import { Link, useSearchParams } from 'react-router';
import { ControlHelp, Explained, useExplained } from '../../components/ControlHelp';
import { AskFirst } from '../../components/AskFirst';
import { Page } from '../../components/Page';
import { guideHref } from '../../content/guideSlugs';
import { Loading, Empty, ErrorState } from '../../components/StateViews';
import { ApiError } from '../../api/client';
import type { DatasetInfo } from '../../api/types';
import { datasetsQuery, datasetIsUsable } from '../../api/datasetQueries';
import { accessRequired, sessionGeneration, useAccessRequired } from '../../api/accessSession';
import type { AssetInfo, JobInfo, PreparationInfo, ScanReceipt, SourceInfo } from './gpt2Types';
import { gpt2Api, waitForPoll } from './gpt2Api';
import { Gpt2PreparationReadout, Gpt2SavedRun } from './Gpt2FineTuningResult';
import './gpt2FineTuning.css';
import { MacOnly } from '../../components/MacOnly';

type Action='scan'|'admit'|'prepare'|'start';
const labels:Record<Action,string>={scan:'scan',admit:'admission',prepare:'preparation',start:'new run'};
/** "scan and admission": the results a refresh would clear, in the order they are made. */
/** Fewer than two documents: preparation reads each entry of `files` (a file, a page, a
 * pasted text or a Hub split) as one complete document and refuses fewer than two distinct
 * (`gpt2_preparation._validate_result`). A record without `files` is not judged here. */
function tooFewDocuments(dataset:DatasetInfo):boolean{return Array.isArray(dataset.files)&&dataset.files.length<2;}
function documentCount(dataset:DatasetInfo):string{return dataset.files.length?'one document':'no documents';}
function listed(names:string[]):string{return names.length<2?names.join(''):`${names.slice(0,-1).join(', ')} and ${names[names.length-1]}`;}
export function Gpt2FineTuning({navigation}:{navigation?:ReactNode}={}){
 const [params,setParams]=useSearchParams();const savedRun=params.get('gpt2_run');
 const locked=useAccessRequired();const sources=useQuery({queryKey:['gpt2-sources'],queryFn:({signal})=>gpt2Api.sources(signal),staleTime:0});
 const datasets=useQuery(datasetsQuery);const [sourceId,setSourceId]=useState(''),[datasetId,setDatasetId]=useState(''),[visit,setVisit]=useState(0);
 const source=sources.data?.find(s=>s.source_id===sourceId),dataset=datasets.data?.find(d=>d.id===datasetId);
 const refreshHelp=useExplained('fineTuning.gpt2.refresh','action');
 // What a refresh would clear from Operations, so it can ask first; empty when nothing is held.
 const [holding,setHolding]=useState<{results:string[];waiting:boolean}>({results:[],waiting:false}),[asking,setAsking]=useState(false);
 const refresh=()=>{setAsking(false);setVisit(v=>v+1);void sources.refetch();void datasets.refetch();};
 return <Page title="Fine-tune a local GPT-2 model" lede="Keep the original model. Train a separate adapter on your prose, then measure two saved states on the same held-back text.">{navigation}<div className="gpt2-fine-tuning"><Gpt2AcceptanceNotice mode={sources.data?.some(s=>s.activation_mode==='isolated_acceptance')?'isolated_acceptance':undefined}/>
 <MacOnly feature="GPT-2 fine-tuning" why="its worker runs under macOS’s sandbox-exec, which keeps it offline, and it is pinned to the Mac its numbers were measured on (Apple M2 Max, macOS 15.6.1, in runtime/gpt2_product/policy.json)."/>
 <ol className="gpt2-flow"><li>Scan and admit the original</li><li>Prepare your prose</li><li>Train a new adapter</li><li>Compare saved states</li></ol>
 <p>GPT-2 is an existing pretrained text model whose files may already be on this computer. <Link to={guideHref('docs/glossary.md','fine-tuning')}>Fine-tuning</Link> here keeps its weights <Link to={guideHref('docs/glossary.md','frozen-weights')}>frozen</Link> and trains only an adapter (<Link to={guideHref('docs/glossary.md','lora-low-rank-adaptation')}>LoRA</Link>): small extra matrices beside them. This recipe learns next tokens throughout prose. It is not answer-only chat training: that is the Own chat examples for Qwen tab, which runs only when the owner turns it on. GGUF and Ollama files are not supported.</p>
 <p>No model is downloaded here. <Link to="/guides/fine-tune-your-model">Read the local-model guide</Link>. Selecting a source or dataset does not scan, prepare or train.</p>
 {sources.isPending||datasets.isPending?<Loading label="Loading local sources and datasets"/>:sources.isError||datasets.isError?<ErrorState error={sources.error??datasets.error} retry={()=>{void sources.refetch();void datasets.refetch();}}/>:<>
 {!sources.data.length&&<Empty title="No configured local model sources" hint={<>To list a GPT-2 folder already on this computer, write a short JSON file naming it, then start the lab with <code>MODELLAB_GPT2_SOURCES_FILE</code> set to that file’s full path. This page cannot browse folders or download a model.</>} action={<Link to={guideHref('docs/fine-tune-your-model.md','configure-an-existing-local-source')}>How to list a GPT-2 folder</Link>}/>}
 {!datasets.data.length&&<Empty title="No prose dataset yet" action={<Link to="/datasets">Make a dataset</Link>}/>}
 <div className="gpt2-fields"><Explained id="fineTuning.gpt2.source">{control=><label className="field"><span className="field__label">Local model source</span><select className="field__input" {...control} value={sourceId} onChange={e=>setSourceId(e.target.value)}><option value="">Choose a local source</option>{sources.data.map(s=><option key={s.source_id} value={s.source_id}>{s.display_name}{s.effective_private?' · private':''}</option>)}</select></label>}</Explained>
 <Explained id="fineTuning.gpt2.dataset">{control=><label className="field"><span className="field__label">Prose dataset</span><select className="field__input" {...control} value={datasetId} onChange={e=>setDatasetId(e.target.value)}><option value="">Choose prose</option>{datasets.data.map(d=><option key={d.id} value={d.id} disabled={!datasetIsUsable(d)||!d.fingerprint}>{d.name}{d.private?' · private':''}{!datasetIsUsable(d)||!d.fingerprint?' · unavailable':tooFewDocuments(d)?` · ${documentCount(d)}: needs two`:''}</option>)}</select></label>}</Explained></div>
 {dataset&&tooFewDocuments(dataset)&&<p role="note">Preparation reads each file, page, pasted text or Hugging Face Hub split of a dataset as one complete document, and needs two distinct documents. This dataset holds {documentCount(dataset)}, so it cannot be prepared. Make a dataset from two or more of them.</p>}
 <button className="button" data-action="fineTuning.gpt2.refresh" aria-describedby={refreshHelp.help.describedId} onClick={()=>{if(holding.results.length||holding.waiting)setAsking(true);else refresh();}}>Refresh source status</button><ControlHelp {...refreshHelp.help}/>
 {asking&&<AskFirst title="Clear this page’s results?" onKeep={()=>setAsking(false)} confirm={<Explained action="fineTuning.gpt2.refresh_confirm">{control=><button {...control} type="button" className="button" onClick={refresh}>Clear and refresh</button>}</Explained>}>
  <p>Refreshing reads the sources and datasets again. {holding.results.length?<>The {listed(holding.results)} results on this page will be cleared, so {holding.results.length===1?'that step':'those steps'} must be pressed again. </>:null}{holding.waiting?<>This page will stop waiting for the running job; that does not stop the work on the server. </>:null}</p>
  <p>Nothing on the server changes: an admitted model stays admitted.</p>
 </AskFirst>}
 {locked?<Empty title="Access required" hint="Unlock the lab before reading or starting private work."/>:<Operations key={JSON.stringify([source,dataset?.id,dataset?.fingerprint,dataset?.private,dataset?.status,dataset?.source_availability?.connected,visit,sessionGeneration()])} source={source} dataset={dataset} onHolding={setHolding} onStarted={id=>{const next=new URLSearchParams(params);next.set('gpt2_run',id);setParams(next);}}/>}
 </>}
 {savedRun&&<Gpt2SavedRun key={savedRun} id={savedRun}/>}
 </div></Page>;
}

function Operations({source,dataset,onStarted,onHolding}:{source?:SourceInfo;dataset?:DatasetInfo;onStarted:(id:string)=>void;onHolding?:(held:{results:string[];waiting:boolean})=>void}){
 const [scan,setScan]=useState<ScanReceipt>(),[asset,setAsset]=useState<AssetInfo>(),[prepared,setPrepared]=useState<PreparationInfo>();
 const [consent,setConsent]=useState<Partial<Record<Action,boolean>>>({});const [busy,setBusy]=useState(false),[job,setJob]=useState<JobInfo>(),[error,setError]=useState<unknown>(),[child,setChild]=useState<string>();
 const [steps,setSteps]=useState('3'),[rate,setRate]=useState('0.005'),[seed,setSeed]=useState('42');
 const childLink=useRef<HTMLAnchorElement|null>(null);const client=useQueryClient();
 // Tells the page what a refresh would clear, so it can ask before clearing it.
 useEffect(()=>{onHolding?.({results:[scan&&'scan',asset&&'admission',prepared&&'preparation'].filter((name):name is string=>!!name),waiting:busy});},[scan,asset,prepared,busy,onHolding]);
 // Once this part is gone (the lab locked, or a fresh visit), it holds nothing a refresh could clear.
 useEffect(()=>()=>onHolding?.({results:[],waiting:false}),[onHolding]);
 useEffect(()=>{if(child)childLink.current?.focus();},[child]);
 const active=useRef<AbortController|null>(null),mounted=useRef(true),operation=useRef<{key:string;id:string}|undefined>(undefined);const stopping=useRef(false),activeConfirmation=useRef(false);const generation=sessionGeneration();
 useEffect(()=>{mounted.current=true;return()=>{mounted.current=false;active.current?.abort();};},[]);
 const help={
  scan:useExplained('fineTuning.gpt2.scan','action'),admit:useExplained('fineTuning.gpt2.admit','action'),
  prepare:useExplained('fineTuning.gpt2.prepare','action'),start:useExplained('fineTuning.gpt2.start','action'),
 };
 const consentHelp={
  scan:useExplained('fineTuning.gpt2.scan_private'),admit:useExplained('fineTuning.gpt2.admit_private'),
  prepare:useExplained('fineTuning.gpt2.prepare_private'),start:useExplained('fineTuning.gpt2.start_private'),
 };
 const stepsHelp=useExplained('fineTuning.gpt2.steps'),rateHelp=useExplained('fineTuning.gpt2.learning_rate'),seedHelp=useExplained('fineTuning.gpt2.seed');
 const stopHelp=useExplained('fineTuning.gpt2.stop_job','action');
 const privateSource=source?.effective_private||asset?.effective_private||false;
 const privateData=privateSource||dataset?.private||prepared?.effective_private||false;
 const assetId=asset?.asset_id??source?.asset_id,assetRevision=asset?.revision??source?.revision;
 const ready=asset?asset.available:source?.status==='ready';
 const canPrepare=!!(ready&&assetId&&assetRevision&&dataset?.fingerprint&&datasetIsUsable(dataset)&&!tooFewDocuments(dataset));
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
 // Each action's checkbox and button carry their own registry ids, written out so the
 // controls inventory can see them.
 const box=(action:Action)=>({type:'checkbox',checked:!!consent[action],disabled:busy,'aria-describedby':consentHelp[action].help.describedId,
  onChange:(e:ChangeEvent<HTMLInputElement>)=>setConsent(v=>({...v,[action]:e.target.checked}))});
 const press=(action:Action,disabled:boolean)=>({className:`button${action==='start'?' button--primary':''}`,'aria-describedby':help[action].help.describedId,
  disabled:busy||disabled||!!needs(action)&&!consent[action],onClick:()=>void perform(action)});
 const number=(value:string,set:(value:string)=>void,min:number,max:number,increment:number|'any')=>({className:'field__input',type:'number',value,min,max,step:increment,disabled:busy,
  onChange:(e:ChangeEvent<HTMLInputElement>)=>{set(e.target.value);setConsent({});}});
 function step(action:Action,checkbox:ReactNode,control:ReactNode){return <div className="gpt2-stack">{needs(action)&&<><label className="choice">{checkbox}{`Allow private files for this ${labels[action]}`}</label><ControlHelp {...consentHelp[action].help}/></>}{control}<ControlHelp {...help[action].help}/></div>;}
 return <section className="gpt2-stack" aria-label="Explicit GPT-2 actions">
 {!source?<p role="status">Choose a configured model source first.</p>:<>
 {source.reasons.map((r,i)=><p role="status" key={`${r.code}-${i}`}>{r.message}</p>)}
 {/* A copy made by earlier GPT-2 code (gpt2_assets.py `_older_copy`): its deletion, through the shared preview (deletion_model_kinds.py). */}
 {source.asset_id&&source.reasons.some(r=>r.code==='older_copy')&&<ConfirmDeletion label="Delete this older copy" title="Delete this older GPT-2 copy?"
  {...serverDeletion('gpt2-copy',source.asset_id)} onDeleted={()=>{void client.invalidateQueries({queryKey:['gpt2-sources']});}}/>}
 {source.status==='unavailable'&&<p role="status">This source is unavailable for training. Admission cannot bypass missing approval or an unsupported runtime.</p>}
 {step('scan',<input {...box('scan')} data-explain="fineTuning.gpt2.scan_private"/>,<button {...press('scan',false)} data-action="fineTuning.gpt2.scan">Scan local model</button>)}{scan&&<><p>Scanned {scan.files.length} files · {scan.bundle_bytes} bytes. A scan is an inventory, not proof the model can train.</p>{step('admit',<input {...box('admit')} data-explain="fineTuning.gpt2.admit_private"/>,<button {...press('admit',Date.parse(scan.expires_at)<=Date.now())} data-action="fineTuning.gpt2.admit">Admit this model</button>)}</>}
 {asset?<><h2>Admitted model evidence</h2><p>GPT-2 · {asset.parameter_count} parameters · {asset.weight_bytes} weight bytes · {asset.bundle_bytes} bundle bytes.</p><p>Original dictionary <code>{asset.tokeniser_revision}</code>. Model context {asset.context_limit}; this prose recipe uses at most 64 positions. CPU FP32 eligibility is separately checked; a size limit is not a memory measurement.</p>{asset.reasons.map((r,i)=><p role="status" key={`${r.code}-${i}`}>{r.message}</p>)}</>:source.asset_id&&<p>Model details are not loaded in this visit.</p>}
 {assetId&&<>{step('prepare',<input {...box('prepare')} data-explain="fineTuning.gpt2.prepare_private"/>,<button {...press('prepare',!canPrepare)} data-action="fineTuning.gpt2.prepare">Prepare prose targets</button>)}{!dataset&&<p>Choose a ready prose dataset before preparation.</p>}</>}
 {prepared&&<><Gpt2PreparationReadout preparation={prepared}/><p>Start creates a new child adapter with a fresh AdamW optimiser. Step 0 has no adapter effect; the original model stays unchanged. Continue restores this child’s saved optimiser and random state towards its original goal.</p>
 <div className="gpt2-fields">
 <div className="explained"><label className="field"><span className="field__label">Updates</span><input {...number(steps,setSteps,1,40,1)} data-explain="fineTuning.gpt2.steps" aria-describedby={stepsHelp.help.describedId}/></label><ControlHelp {...stepsHelp.help}/></div>
 <div className="explained"><label className="field"><span className="field__label">Learning rate</span><input {...number(rate,setRate,.000001,.01,'any')} data-explain="fineTuning.gpt2.learning_rate" aria-describedby={rateHelp.help.describedId}/></label><ControlHelp {...rateHelp.help}/></div>
 <div className="explained"><label className="field"><span className="field__label">Seed</span><input {...number(seed,setSeed,0,2147483647,1)} data-explain="fineTuning.gpt2.seed" aria-describedby={seedHelp.help.describedId}/></label><ControlHelp {...seedHelp.help}/></div>
 </div>
 {/* examples/standard_tools/gpt2_tuning/recipe.py (locked): AdamW(lr=learning_rate, weight_decay=.01) with no scheduler; clip_grad_norm_(adapter, CLIP_NORM=1.0) before each step; update draws torch.randint(len(train_windows), (4,)). */}
 <p>Before each AdamW update, the adapter’s gradients are scaled down together if their combined size (norm) is over 1.0: gradient clipping, at Train’s default limit. Every update uses the same learning rate: there is no warm-up and no decay. Train warms up because its weights start random; here the original weights are already trained and the adapter starts with no effect, and a run is only 1 to 40 updates. Each update draws 4 training windows at random, and the same window can be drawn twice. AdamW’s weight decay is 0.01.</p>
 <p>Save step 0 and every completed update, up to 41 states. The 900-second session limit includes reopening each saved state; it does not guarantee every dataset can finish 40 updates.</p>
 {step('start',<input {...box('start')} data-explain="fineTuning.gpt2.start_private"/>,<button {...press('start',!prepared.available||!valid)} data-action="fineTuning.gpt2.start">Start new GPT-2 run</button>)}</>}
 </>}
 {busy&&<Loading label={job?`GPT-2 job ${job.status}`:'Submitting explicit action'}/>}
 {busy&&job&&(job.status==='queued'||job.status==='running')&&<><button className="button" data-action="fineTuning.gpt2.stop_job" aria-describedby={stopHelp.help.describedId} onClick={()=>void stopJob()}>Stop job</button><ControlHelp {...stopHelp.help}/><p>Changing selection stops waiting on this page; it does not stop server work. Stop job asks the server to cancel and confirm cleanup.</p></>}
 {job?.status==='complete'&&<p role="status">{job.kind} completed. The checked result is shown above.</p>}
 {error!==undefined&&<ErrorState error={error}/>}{child&&<p role="status">New run created: <Link ref={childLink} to={`/runs/${encodeURIComponent(child)}`}>{child}</Link>. </p>}
 </section>;
}
