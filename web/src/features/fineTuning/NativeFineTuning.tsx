import { type ChangeEvent, type ReactNode, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Link, useSearchParams } from 'react-router';
import { ApiError } from '../../api/client';
import { readOnlyRunsQuery } from '../../api/queries';
import type { DatasetInfo, RunInfo } from '../../api/types';
import { ControlHelp, Explained, useExplained } from '../../components/ControlHelp';
import { newest } from '../../components/newest';
import { Page } from '../../components/Page';
import { Loading, Empty, ErrorState } from '../../components/StateViews';
import { TableScroll } from '../../components/TableScroll';
import { runPrivacyWarning } from '../../components/PrivateModelConsent';
import { accessRequired, sessionGeneration, useAccessRequired } from '../../api/accessSession';
import { datasetsQuery, datasetIsUsable } from '../../api/datasetQueries';
import { observeStep } from '../microscope/modelState';
import { savedChoices, type SaveChoice } from '../runs/savedComparison';
import { shortId, trainedOnName } from '../../api/runQueries';
import { archiveOffline } from '../../components/ArchiveNotice';
import { guideHref } from '../../content/guideSlugs';
import { previewNative, startNative, type NativePreview, type NativeSelection } from './nativeApi';
import { NativeFineTuningResult } from './NativeFineTuningResult';
import './fineTuning.css';

const glossary=(anchor:string)=>guideHref('docs/glossary.md',anchor);
const count=(value:number)=>value.toLocaleString('en-GB');
/** A parent run as a person can recognise it: the text it trained on, how far it got, and its short id. */
function parentRunLabel(run:RunInfo):string {
 const name=trainedOnName(run.config)??(run.experiment?`Guided experiment ${run.experiment.name}`:'Text not recorded');
 const steps=run.step===run.total_steps?`${count(run.step)} steps`:`step ${count(run.step)} of ${count(run.total_steps)}`;
 return `${name} · ${steps} · ${shortId(run.id)}`;
}

export function NativeFineTuning({navigation}:{navigation?:ReactNode}={}) {
 const runs=useQuery(readOnlyRunsQuery), datasets=useQuery(datasetsQuery);
 const [params,setParams]=useSearchParams();
 const locked=useAccessRequired();
 const runId=params.get('run')??'', datasetId=params.get('dataset')??'', step=params.get('step')??'';
 const gptRuns=runs.data?.filter(r=>r.kind==='gpt')??[];
 const run=runs.data?.find(r=>r.id===runId), dataset=datasets.data?.find(d=>d.id===datasetId);
 const choices=run?savedChoices(run):[];
 const preferred=choices.find(s=>String(s.step)===step);
 const choice:SaveChoice|undefined=params.get('format')==='snapshot'&&run?.snapshots?.includes(Number(step))&&step!=='' ? {step:Number(step),format:'snapshot'} : preferred&&(!params.has('format')||preferred.format===params.get('format'))?preferred:undefined;
 function change(key:string,value:string) {const next=new URLSearchParams(params);next.delete('child');next.set(key,value);if(key==='run'){next.delete('step');next.delete('format');}if(key==='step'){const save=choices.find(s=>String(s.step)===value);if(save)next.set('format',save.format);}setParams(next);}
 // With nothing chosen in the address, start from the newest saved model, its latest save
 // and the newest ready dataset it was not trained on, so one model and two texts need no
 // choosing. A link that names a run keeps its own choices.
 useLayoutEffect(()=>{
  if(params.has('run')||params.has('child')||!runs.data||!datasets.data) return;
  const parentRun=newest(runs.data.filter(r=>r.kind==='gpt'&&savedChoices(r).length>0));
  if(!parentRun) return;
  const save=savedChoices(parentRun).at(-1)!;
  const own=(parentRun.config as {dataset_id?:unknown}).dataset_id;
  const text=newest(datasets.data.filter(d=>datasetIsUsable(d)&&d.id!==own));
  const next=new URLSearchParams(params);next.set('run',parentRun.id);next.set('step',String(save.step));next.set('format',save.format);
  if(text&&!params.has('dataset'))next.set('dataset',text.id);
  setParams(next,{replace:true});
 },[params,runs.data,datasets.data,setParams]);
 const unavailable=!run ? 'Choose an available saved run.' : run.kind!=='gpt' ? 'Only saved lab GPT models are supported here. Encoder models cannot use this recipe.' : !choice ? 'Choose an available exact saved step.' : archiveOffline(run)||run.checkpoint_location_connected===false||run.checkpoint_operation_pending ? 'Reconnect the saved weights and finish any storage operation before previewing.' : !dataset||!datasetIsUsable(dataset) ? 'Choose a ready, connected dataset.' : undefined;
 const parentText=run?(run.config as {dataset_id?:unknown}).dataset_id:undefined;
 const onlyOwnText=!!run&&!dataset&&!!datasets.data?.some(d=>datasetIsUsable(d))&&!datasets.data.some(d=>datasetIsUsable(d)&&d.id!==parentText);
 return <Page title="Fine-tune a saved model" lede="Keep the model you have. Teach a separate copy with new text, then compare its saved steps.">
 {navigation}
 <div className="native-fine-tuning">
 <p className="native-intro"><Link to={glossary('fine-tuning')}>Fine-tuning</Link> means training a model that has already learnt something, starting from its saved <Link to={glossary('parameter-weight')}>weights</Link> (the numbers it learnt) instead of random ones. The lab copies one save of a run you trained into a new child run and trains that copy on new text. The original run is not changed. <strong>First:</strong> choose a parent run, one of its saves and the new text, then press Preview new text.</p>
 <ol className="native-flow" aria-label="What this page does with your choices">
  <li><strong>Parent save</strong><span>{run&&choice?<>{trainedOnName(run.config)??'run'} (<code>{shortId(run.id)}</code>), step {choice.step}</>:'Choose a run and a save below.'}</span></li>
  <li><strong>New text</strong><span>{dataset?<>{dataset.name}, cut into tokens by the parent’s own dictionary</>:'Choose the new text below.'}</span></li>
  <li><strong>Child run</strong><span>Copies those weights and trains them with a fresh optimiser.</span></li>
  <li><strong>Child saves</strong><span>Step 0 is the parent’s weights. Later saves show what the new text changed.</span></li>
 </ol>
 <p>A fresh <Link to={glossary('adamw')}>AdamW optimiser</Link> is the rule that decides how far each weight moves after each batch; fresh means it has no memory of the parent’s earlier updates. <Link to="/runs">Continue in Runs</Link> is different: it resumes an existing run with its own training state. To start from random weights instead, use <Link to="/train">A run of your own</Link>. To fine-tune a model you did not train here, use Supported local pretrained model (GPT-2) or the Fine-tune a chat model tab (Qwen3-0.6B, authored examples only).</p>
 {runs.isPending||datasets.isPending ? <Loading label="Loading saved models and datasets"/> : runs.isError||datasets.isError ? <ErrorState error={runs.error??datasets.error} retry={()=>{void runs.refetch();void datasets.refetch();}}/> : <>
 {!gptRuns.length && <Empty title="No saved model yet" hint="Fine-tuning needs a model to start from. Train a lab GPT first; the steps it saves appear here." action={<Link to="/train">Train a model</Link>}/>}
 {!datasets.data.length && <Empty title="No new text yet" action={<Link to="/datasets">Make a dataset</Link>}/>}
 <div className="native-fields">
 <Explained id="fineTuning.native.parent_run">{control=><label className="field"><span className="field__label">Parent run</span><select className="field__input" {...control} value={runId} onChange={e=>change('run',e.target.value)}><option value="">Choose a saved run</option>{runId&&!gptRuns.some(r=>r.id===runId)&&<option value={runId}>Requested run unavailable</option>}{gptRuns.map(r=><option key={r.id} value={r.id}>{parentRunLabel(r)}</option>)}</select></label>}</Explained>
 <Explained id="fineTuning.native.saved_step">{control=><label className="field"><span className="field__label">Saved step</span><select className="field__input" {...control} value={step} onChange={e=>change('step',e.target.value)}><option value="">Choose a saved step</option>{step&&!choice&&<option value={step}>Requested step unavailable</option>}{choices.map(s=><option key={s.step} value={s.step}>Step {s.step} · {choice?.step===s.step?choice.format:s.format}</option>)}</select></label>}</Explained>
 <Explained id="fineTuning.native.dataset">{control=><label className="field"><span className="field__label">New dataset</span><select className="field__input" {...control} value={datasetId} onChange={e=>change('dataset',e.target.value)}><option value="">Choose new text</option>{datasetId&&!dataset&&<option value={datasetId}>Requested dataset unavailable</option>}{datasets.data.map(d=><option key={d.id} value={d.id} disabled={!datasetIsUsable(d)}>{d.name}{d.private?' · private':''}{!datasetIsUsable(d)?' · unavailable':''}</option>)}</select></label>}</Explained>
 </div>
 {locked?<Empty title="Access required" hint="Unlock the lab before previewing or starting."/>:<Preparation key={JSON.stringify([runId,step,choice?.format,datasetId,unavailable,run&&runPrivacyWarning(run),dataset?.private,sessionGeneration()])}
 run={run} choice={choice} dataset={dataset} unavailable={unavailable} onlyOwnText={onlyOwnText} onStarted={id=>{const next=new URLSearchParams(params);next.set('child',id);setParams(next);}}/>}
 </>}
 {params.get('child')&&<NativeFineTuningResult key={params.get('child')} id={params.get('child')!}/>}
 </div></Page>;
}

function Preparation({run,choice,dataset,unavailable,onlyOwnText=false,onStarted}:{run?:RunInfo;choice?:SaveChoice;dataset?:DatasetInfo;unavailable?:string;onlyOwnText?:boolean;onStarted:(id:string)=>void}) {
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
 {unavailable&&<p role="status">{unavailable}{onlyOwnText&&<> The only ready dataset is the one this model learnt from, and fine-tuning needs different text. To make one: in <Link to="/datasets">Datasets</Link>, press New dataset, choose Paste text and paste a few paragraphs of different writing, press Make dataset, then choose it here as New dataset.</>}</p>}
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
 <p>CPU · {prepared.result.recipe.batch_size} windows per batch. Learn the next token throughout the prose; this is not answer-only chat training. Saved weights belong to a new child run in Runs. The parent stays unchanged.</p>
 {/* server/modellab/fine_tuning/native.py _config: warmup_steps 0, batch min(parent, MAX_BATCH 8), the parent's weight_decay and grad_clip; schedule.py lr_at decays to FINAL_FRACTION 0.1. */}
 <p>The recipe has no warm-up: the first update uses almost the full learning rate, which then falls smoothly, fastest in the middle, to a tenth of it at the last update (a cosine schedule). Each batch holds {prepared.result.recipe.batch_size} windows: the parent run's batch size, capped at 8. Weight decay and gradient clipping are the parent run's own settings.</p>
 {needsStartConsent&&<><label className="choice"><input type="checkbox" disabled={busy} checked={startConsent} data-explain="fineTuning.native.start_private" aria-describedby={startConsentHelp.help.describedId} onChange={e=>setStartConsent(e.target.checked)}/>Allow private sources for this new run</label><ControlHelp {...startConsentHelp.help}/></>}
 <button className="button button--primary" data-action="fineTuning.native.start" aria-describedby={startHelp.help.describedId} disabled={busy||!valid||(!!needsStartConsent&&!startConsent)} onClick={()=>void operate(true)}>Start new learning run</button><ControlHelp {...startHelp.help}/>
 </>}
 </>}
 </section>;
}
function PreviewReadout({result}:{result:NativePreview}) {
 return <div className="native-stack"><h2>Actual new text in the original dictionary</h2>
 <p>{result.source.architecture.n_layer} layers · {result.source.architecture.n_head} heads per layer · width {result.source.architecture.n_embd} · {count(result.source.architecture.parameter_count)} unique parameters (the learned numbers) · {count(result.source.architecture.parameter_bytes)} weight bytes.</p>
 <p>{result.source.architecture.vocab_size} vocabulary entries · {result.source.tokeniser.type} · context {result.source.architecture.block_size}. The dictionary and its IDs stay fixed. Unknown tokens remain in both inputs and targets.</p>
 <UnknownPieces result={result}/>
 <p>Child step 0 copies parent {result.source.run_id}, saved step {result.source.step}, before this new run makes an update. These are already the parent’s weights, not fresh random weights. The optimiser starts without the parent’s learning history.</p>
 {(['train','val'] as const).map(split=>{const row=result.split_preview[split];return <section key={split}>
 <h3>{split==='train'?'Training':'Held-back'} text</h3><p>{row.tokens} tokens · {row.unknown_tokens} unknown · {row.known_target_tokens} known next-token targets.</p>
 <TableScroll label={`${split==='train'?'Training':'Held-back'} input and next tokens`}><table className="data-table"><caption>{split==='train'?'Training':'Held-back'} input and next tokens</caption><thead><tr><th>Position</th><th>Input ID</th><th>Input token</th><th>Next ID</th><th>Next token</th></tr></thead><tbody>{row.first_pairs.map(pair=><tr key={pair.position}><th scope="row">{pair.position}</th><td>{pair.input.id}</td><td><code>{JSON.stringify(pair.input.text)}</code>{pair.input.unknown?' · unknown':''}</td><td>{pair.target.id}</td><td><code>{JSON.stringify(pair.target.text)}</code>{pair.target.unknown?' · unknown':''}</td></tr>)}</tbody></table></TableScroll>
 </section>})}
 <p>These are measured prefix pairs, not the randomly drawn training batch. The held-back split is excluded from child updates. Whether the parent has seen this text before is unknown.</p>
 {result.unavailable.map(reason=><p role="status" key={reason.code}>{reason.message} {reason.hint}{reason.code==='native_same_data'&&<> To make one: in <Link to="/datasets">Datasets</Link>, press New dataset, choose Paste text and paste a few paragraphs of different writing, press Make dataset, then choose it here as New dataset.</>}</p>)}
 <details><summary>Exact preparation record</summary><pre>{JSON.stringify(result,null,2)}</pre></details>
 </div>;
}

/** What the unknown count means for this child, in the preview's own numbers. */
export function UnknownPieces({result}:{result:NativePreview}) {
 const train=result.split_preview.train;
 if(!train.unknown_tokens||!train.tokens)return null;
 const share=(100*train.unknown_tokens/train.tokens).toLocaleString('en-GB',{maximumFractionDigits:1});
 const piece=[...train.first_pairs,...result.split_preview.val.first_pairs].flatMap(pair=>[pair.input,pair.target]).find(p=>p.unknown);
 return <p className="note" data-testid="native-unknown"><strong>{count(train.unknown_tokens)} of {count(train.tokens)} training tokens ({share}%) are not in the parent’s dictionary.</strong> The parent’s tokeniser turns each into the <Link to={glossary('unknown-token')}>unknown token</Link>{piece&&<> (id {piece.id}, shown as <code>{JSON.stringify(piece.text)}</code>)</>}. They stay in the text, so the child is still trained to predict the unknown token at those places, and it can never write the missing tokens: the dictionary cannot grow in this flow.</p>;
}
