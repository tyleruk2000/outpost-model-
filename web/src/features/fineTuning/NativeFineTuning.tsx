import { type ChangeEvent, useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Link, useSearchParams } from 'react-router';
import { ApiError } from '../../api/client';
import { readOnlyRunsQuery } from '../../api/queries';
import type { DatasetInfo, RunInfo } from '../../api/types';
import { ControlHelp, Explained, useExplained } from '../../components/ControlHelp';
import { Page } from '../../components/Page';
import { Loading, Empty, ErrorState } from '../../components/StateViews';
import { TableScroll } from '../../components/TableScroll';
import { runPrivacyWarning } from '../../components/PrivateModelConsent';
import { accessRequired, sessionGeneration, useAccessRequired } from '../access/session';
import { datasetsQuery, datasetIsUsable } from '../datasets/queries';
import { observeStep } from '../microscope/modelState';
import { savedChoices, type SaveChoice } from '../runs/savedComparison';
import { archiveOffline } from '../storage/ArchiveNotice';
import { previewNative, startNative, type NativePreview, type NativeSelection } from './nativeApi';
import { NativeFineTuningResult } from './NativeFineTuningResult';
import './fineTuning.css';

export function NativeFineTuning() {
 const runs=useQuery(readOnlyRunsQuery), datasets=useQuery(datasetsQuery);
 const [params,setParams]=useSearchParams();
 const locked=useAccessRequired();
 const runId=params.get('run')??'', datasetId=params.get('dataset')??'', step=params.get('step')??'';
 const run=runs.data?.find(r=>r.id===runId), dataset=datasets.data?.find(d=>d.id===datasetId);
 const choices=run?savedChoices(run):[];
 const preferred=choices.find(s=>String(s.step)===step);
 const choice:SaveChoice|undefined=params.get('format')==='snapshot'&&run?.snapshots?.includes(Number(step))&&step!=='' ? {step:Number(step),format:'snapshot'} : preferred&&(!params.has('format')||preferred.format===params.get('format'))?preferred:undefined;
 function change(key:string,value:string) {const next=new URLSearchParams(params);next.delete('child');next.set(key,value);if(key==='run'){next.delete('step');next.delete('format');}if(key==='step'){const save=choices.find(s=>String(s.step)===value);if(save)next.set('format',save.format);}setParams(next);}
 const unavailable=!run ? 'Choose an available saved run.' : run.kind!=='gpt' ? 'Only saved lab GPT models are supported here. Encoder models cannot use this recipe.' : !choice ? 'Choose an available exact saved step.' : archiveOffline(run)||run.checkpoint_location_connected===false||run.checkpoint_operation_pending ? 'Reconnect the saved weights and finish any storage operation before previewing.' : !dataset||!datasetIsUsable(dataset) ? 'Choose a ready, connected dataset.' : undefined;
 return <Page title="Fine-tune a saved model" lede="Keep the model you have. Teach a separate copy with new text, then compare its saved steps.">
 <div className="native-fine-tuning">
 <p><Link to="/train">Train from new starting weights</Link> · <Link to="/runs">Saved runs and Continue</Link></p>
 <p>This flow supports saved lab GPT models. The supported local pretrained branch uses GPT-2 prose training; own Qwen chat examples remain pending.</p>
 <ol className="native-flow"><li>Exact parent save</li><li>New text, original dictionary</li><li>Fresh learning run</li><li>Child saved steps</li></ol>
 <p>Fine-tuning starts a separate run with the selected weights and a fresh AdamW optimiser. Continue resumes an existing run with its own training state.</p>
 {runs.isPending||datasets.isPending ? <Loading label="Loading saved models and datasets"/> : runs.isError||datasets.isError ? <ErrorState error={runs.error??datasets.error} retry={()=>{void runs.refetch();void datasets.refetch();}}/> : <>
 {!runs.data.length && <Empty title="No saved model yet" hint="Train a lab GPT and save a step before fine-tuning."/>}
 {!datasets.data.length && <Empty title="No new text yet" action={<Link to="/datasets">Make a dataset</Link>}/>}
 <div className="native-fields">
 <Explained id="fineTuning.native.parent_run">{control=><label className="field"><span className="field__label">Parent run</span><select className="field__input" {...control} value={runId} onChange={e=>change('run',e.target.value)}><option value="">Choose a saved run</option>{runId&&!run&&<option value={runId}>Requested run unavailable</option>}{runs.data.map(r=><option key={r.id} value={r.id}>{r.id} · {r.kind}</option>)}</select></label>}</Explained>
 <Explained id="fineTuning.native.saved_step">{control=><label className="field"><span className="field__label">Saved step</span><select className="field__input" {...control} value={step} onChange={e=>change('step',e.target.value)}><option value="">Choose a saved step</option>{step&&!choice&&<option value={step}>Requested step unavailable</option>}{choices.map(s=><option key={s.step} value={s.step}>Step {s.step} · {choice?.step===s.step?choice.format:s.format}</option>)}</select></label>}</Explained>
 <Explained id="fineTuning.native.dataset">{control=><label className="field"><span className="field__label">New dataset</span><select className="field__input" {...control} value={datasetId} onChange={e=>change('dataset',e.target.value)}><option value="">Choose new text</option>{datasetId&&!dataset&&<option value={datasetId}>Requested dataset unavailable</option>}{datasets.data.map(d=><option key={d.id} value={d.id} disabled={!datasetIsUsable(d)}>{d.name}{d.private?' · private':''}{!datasetIsUsable(d)?' · unavailable':''}</option>)}</select></label>}</Explained>
 </div>
 {locked?<Empty title="Access required" hint="Unlock the lab before previewing or starting."/>:<Preparation key={JSON.stringify([runId,step,choice?.format,datasetId,unavailable,run&&runPrivacyWarning(run),dataset?.private,sessionGeneration()])}
 run={run} choice={choice} dataset={dataset} unavailable={unavailable} onStarted={id=>{const next=new URLSearchParams(params);next.set('child',id);setParams(next);}}/>}
 </>}
 {params.get('child')&&<NativeFineTuningResult key={params.get('child')} id={params.get('child')!}/>}
 </div></Page>;
}

function Preparation({run,choice,dataset,unavailable,onStarted}:{run?:RunInfo;choice?:SaveChoice;dataset?:DatasetInfo;unavailable?:string;onStarted:(id:string)=>void}) {
 const [prepared,setPrepared]=useState<{selection:NativeSelection;result:NativePreview}>();
 const [error,setError]=useState<unknown>();const [busy,setBusy]=useState(false);const [refused,setRefused]=useState(false);
 const [previewConsent,setPreviewConsent]=useState(false),[startConsent,setStartConsent]=useState(false);
 const [steps,setSteps]=useState('25'),[rate,setRate]=useState('0.001'),[seed,setSeed]=useState('0');
 const active=useRef<AbortController|null>(null);const generation=sessionGeneration();
 useEffect(()=>()=>active.current?.abort(),[]);
 const previewHelp=useExplained('fineTuning.native.preview','action'),startHelp=useExplained('fineTuning.native.start','action');
 const stepsHelp=useExplained('fineTuning.native.steps'),rateHelp=useExplained('fineTuning.native.learning_rate'),seedHelp=useExplained('fineTuning.native.seed');
 const previewConsentHelp=useExplained('fineTuning.native.preview_private'),startConsentHelp=useExplained('fineTuning.native.start_private');
 const number=(value:string,set:(value:string)=>void,bounds:{min:number;max:number},step:number|'any')=>({className:'field__input',type:'number',value,min:bounds.min,max:bounds.max,step,required:true,disabled:busy,
  onChange:(e:ChangeEvent<HTMLInputElement>)=>{set(e.target.value);setStartConsent(false);}});
 const privateSource=!!(run&&runPrivacyWarning(run))||dataset?.private===true||refused;
 const needsStartConsent=privateSource||prepared?.result.privacy.private;
 const valid=!!prepared&&[[steps,prepared.result.recipe.steps,true],[rate,prepared.result.recipe.learning_rate,false],[seed,prepared.result.recipe.seed,true]].every(([v,b,integer])=>{
 const value=String(v),bounds=b as {min:number;max:number},n=Number(value);return value.trim()!==''&&Number.isFinite(n)&&(!integer||Number.isSafeInteger(n))&&n>=bounds.min&&n<=bounds.max;
 });
 async function operate(start:boolean) {
 if(unavailable||busy||!run||!choice||!dataset||accessRequired()||sessionGeneration()!==generation)return;
 if(start? !prepared?.result.available||!prepared.result.preparation_id||!valid||(needsStartConsent&&!startConsent) : privateSource&&!previewConsent)return;
 const controller=new AbortController();active.current=controller;setBusy(true);setError(undefined);
 const authorised=()=>!controller.signal.aborted&&active.current===controller&&!accessRequired()&&sessionGeneration()===generation;
 try {
 if(start&&prepared&&prepared.result.preparation_id) {
 const result=await startNative({...prepared.selection,confirm_private:!!needsStartConsent&&startConsent},prepared.result.preparation_id,{steps:Number(steps),learning_rate:Number(rate),seed:Number(seed)},controller.signal);
 if(authorised()){setPrepared(undefined);setStartConsent(false);setPreviewConsent(false);onStarted(result.id);}
 } else {
 setPrepared(undefined);setStartConsent(false);
 const source=await observeStep(run.id,choice.step,privateSource&&previewConsent,undefined,controller.signal,undefined,choice.format);
 if(!authorised())return;
 const selection:NativeSelection={run_id:run.id,step:choice.step,format:choice.format,expected_revision:source.manifest.revision,dataset_id:dataset.id,confirm_private:privateSource&&previewConsent};
 const result=await previewNative(selection,controller.signal);
 if(authorised()){setPrepared({selection,result});setPreviewConsent(false);}
 }
 } catch(e){if(authorised()){setError(e);setPrepared(undefined);setStartConsent(false);setPreviewConsent(false);if(e instanceof ApiError&&e.code==='private_training_data')setRefused(true);}}
 finally{if(authorised())setBusy(false);}
 }
 return <section className="section native-stack" aria-label="Prepare a new learning run">
 {unavailable&&<p role="status">{unavailable}</p>}
 {privateSource&&<><label className="choice"><input type="checkbox" checked={previewConsent} disabled={busy} data-explain="fineTuning.native.preview_private" aria-describedby={previewConsentHelp.help.describedId} onChange={e=>{setPreviewConsent(e.target.checked);setPrepared(undefined);setStartConsent(false);}}/>Allow private text for this preview</label><ControlHelp {...previewConsentHelp.help}/></>}
 {privateSource&&<p>The parent or new text is private. Preview reads the selected weights and text. A child inherits privacy and may repeat private writing.</p>}
 <button className="button" data-action="fineTuning.native.preview" aria-describedby={previewHelp.help.describedId} disabled={busy||!!unavailable||(privateSource&&!previewConsent)} onClick={()=>void operate(false)}>Preview new text</button><ControlHelp {...previewHelp.help}/>
 {busy&&<Loading label="Checking the exact sources"/>}{error!==undefined&&<ErrorState error={error}/>}
 {prepared&&<>
 <PreviewReadout result={prepared.result}/>
 {prepared.result.available&&<>
 <div className="native-fields">
 <div className="explained"><label className="field"><span className="field__label">Updates</span><input {...number(steps,setSteps,prepared.result.recipe.steps,1)} data-explain="fineTuning.native.steps" aria-describedby={stepsHelp.help.describedId}/></label><ControlHelp {...stepsHelp.help}/></div>
 <div className="explained"><label className="field"><span className="field__label">Learning rate</span><input {...number(rate,setRate,prepared.result.recipe.learning_rate,'any')} data-explain="fineTuning.native.learning_rate" aria-describedby={rateHelp.help.describedId}/></label><ControlHelp {...rateHelp.help}/></div>
 <div className="explained"><label className="field"><span className="field__label">Seed</span><input {...number(seed,setSeed,prepared.result.recipe.seed,1)} data-explain="fineTuning.native.seed" aria-describedby={seedHelp.help.describedId}/></label><ControlHelp {...seedHelp.help}/></div>
 </div>
 {!valid&&<p role="status">Use whole updates and seed values and a finite learning rate within the shown limits.</p>}
 <p>CPU · {prepared.result.recipe.batch_size} windows per batch. Learn the next piece throughout the prose; this is not answer-only chat training. Saved weights belong to a new child run in Runs. The parent stays unchanged.</p>
 {needsStartConsent&&<><label className="choice"><input type="checkbox" disabled={busy} checked={startConsent} data-explain="fineTuning.native.start_private" aria-describedby={startConsentHelp.help.describedId} onChange={e=>setStartConsent(e.target.checked)}/>Allow private sources for this new run</label><ControlHelp {...startConsentHelp.help}/></>}
 <button className="button button--primary" data-action="fineTuning.native.start" aria-describedby={startHelp.help.describedId} disabled={busy||!valid||(!!needsStartConsent&&!startConsent)} onClick={()=>void operate(true)}>Start new learning run</button><ControlHelp {...startHelp.help}/>
 </>}
 </>}
 </section>;
}
function PreviewReadout({result}:{result:NativePreview}) {
 return <div className="native-stack"><h2>Actual new text in the original dictionary</h2>
 <p>{result.source.architecture.n_layer} layers · {result.source.architecture.n_head} heads per layer · width {result.source.architecture.n_embd} · {result.source.architecture.parameter_count} unique parameters · {result.source.architecture.parameter_bytes} weight bytes.</p>
 <p>{result.source.architecture.vocab_size} vocabulary entries · {result.source.tokeniser.type} · context {result.source.architecture.block_size}. The dictionary and its IDs stay fixed. Unknown pieces remain in both inputs and targets.</p>
 <p>Child step 0 copies parent {result.source.run_id}, saved step {result.source.step}, before this new run makes an update. These are already the parent’s weights, not fresh random weights. The optimiser starts without the parent’s learning history.</p>
 {(['train','val'] as const).map(split=>{const row=result.split_preview[split];return <section key={split}>
 <h3>{split==='train'?'Training':'Held-back'} text</h3><p>{row.tokens} tokens · {row.unknown_tokens} unknown · {row.known_target_tokens} known next-piece targets.</p>
 <TableScroll label={`${split==='train'?'Training':'Held-back'} input and next pieces`}><table className="data-table"><caption>{split==='train'?'Training':'Held-back'} input and next pieces</caption><thead><tr><th>Position</th><th>Input ID</th><th>Input piece</th><th>Next ID</th><th>Next piece</th></tr></thead><tbody>{row.first_pairs.map(pair=><tr key={pair.position}><th scope="row">{pair.position}</th><td>{pair.input.id}</td><td><code>{JSON.stringify(pair.input.text)}</code>{pair.input.unknown?' · unknown':''}</td><td>{pair.target.id}</td><td><code>{JSON.stringify(pair.target.text)}</code>{pair.target.unknown?' · unknown':''}</td></tr>)}</tbody></table></TableScroll>
 </section>})}
 <p>These are measured prefix pairs, not the randomly drawn training batch. The held-back split is excluded from child updates. Whether the parent has seen this text before is unknown.</p>
 {result.unavailable.map(reason=><p role="status" key={reason.code}>{reason.message} {reason.hint}</p>)}
 <details><summary>Exact preparation record</summary><pre>{JSON.stringify(result,null,2)}</pre></details>
 </div>;
}
