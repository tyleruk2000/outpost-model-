import { useEffect, useRef, useState, type ReactNode } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Link, useSearchParams } from 'react-router';
import { ApiError } from '../../api/client';
import { Page } from '../../components/Page';
import { Empty, ErrorState, Loading } from '../../components/StateViews';
import { ContextHelp } from '../../components/ContextHelp';
import { ControlHelp, Explained, useExplained } from '../../components/ControlHelp';
import { RunStatusWord } from '../runs/RunStatusWord';
import { isActive, RESUMABLE, runAction, runQuery, type RunAction } from '../../api/runQueries';
import { checkDevice, comparisonQuery, deviceReady, digest, download, evidenceQuery, prepare, setupQuery, start, stepQuery, useLocal, type Device, type Preparation, type Setup } from './chatTuningApi';
import { chatTuningPath, lessonSearch, lessonSelection } from './chatTuningPaths';
import { ModelInventory, Replies, StepReadout, Tokens } from './ChatTuningEvidence';
import { ChatTuningExport } from './ChatTuningExport';
import { AnswerOnlyLabels, ChatTuningIntro } from './ChatTuningIntro';
import './chatTuning.css';
import { MacOnly, useNotMac } from '../../components/MacOnly';

export default function ChatTuning({navigation}:{navigation?:ReactNode}){
 const [params,setParams]=useSearchParams();const selection=lessonSelection(params);const setup=useQuery(setupQuery);
 const select=(changes:Record<string,string>)=>setParams(lessonSearch(params,changes));
 return <Page title='Fine-tune a chat model' lede='Can a small existing model learn to answer from a supplied passage? Follow one authored example into a real adapter update, then read saved held-back replies.'>
 {navigation}<div className='chat-tuning'>
 <ChatTuningIntro/>
 <LearningStages hasRun={!!selection.run} inspect={selection.mode==='inspect'}/>
 <nav className='train-tabs' aria-label='Lesson depth'>{(['learn','explore','inspect'] as const).map(mode=><Link key={mode} className='train-tabs__tab' aria-current={selection.mode===mode?'page':undefined} to={'/train/chat-tuning?'+lessonSearch(params,{mode})}>{mode.charAt(0).toUpperCase()+mode.slice(1)}</Link>)}</nav>
 <p>Learn follows the reason for each step. Explore separates the saved model parts. Inspect reads the exact recorded numbers. Changing depth or selection does not train or generate.</p>
 {!selection.valid?<Empty title='Invalid lesson selection' hint='Run IDs must be 12 lowercase hexadecimal characters; steps 0–40 and positions 0–127 must be whole numbers. The requested URL has been preserved.' action={<Link to='/train/chat-tuning'>Open lesson setup</Link>}/>:<>
 {setup.isPending?<Loading label='Checking local lesson readiness'/>:setup.isError?<ErrorState error={setup.error} retry={()=>void setup.refetch()}/>:<SetupPanel setup={setup.data} mode={selection.mode} selectedCase={selection.selectedCase} position={selection.position} onSelect={select}/>}
 {selection.run&&<SavedRun key={selection.run} id={selection.run} selection={selection} select={select}/>}
 </>}
 </div></Page>;
}

/**
 * The six stages, in a learner's words (goesIn, happens, next), with the exact inputs and
 * where the numbers come from kept for Inspect. Facts: server/modellab/tuning/chat_lesson_contract.py
 * (RECIPE save_steps 0, 1, 4, 8, 12; training uses the four train rows and never a held-back row),
 * server/modellab/fine_tuning/qwen_preparation.py (answer-only labels).
 */
const stages = [
 {name:'Source passage', goesIn:'A short passage written for this lesson, with a marker the answer can cite.', happens:'Nothing is measured yet: this is text a person wrote.', next:'The passage and a question become the user’s message.',
  inputs:'The public authored passage and its source marker.', provenance:'Authored teaching text, not a model observation.', target:'chat-tuning-source', link:'Read the authored source'},
 {name:'Chat messages', goesIn:'An instruction for the model, the passage with the question, and the answer we want it to give.', happens:'The chat template joins the messages into one sequence, and the model’s tokeniser cuts it into tokens.', next:'Each token is marked as answer or context.',
  inputs:'The system instruction, passage, question and reference answer.', provenance:'Authored messages before preparation; exact template tokens are available only after the local tokeniser prepares them.', target:'chat-tuning-messages', link:'Read the message inputs'},
 {name:'Answer targets', goesIn:'The tokens of one joined example.', happens:'Only the answer tokens and the end marker get a target. Every other token is context the model reads but is not scored on.', next:'At each answer token, the model’s prediction from the token before it is scored against that token.',
  inputs:'Prepared token positions and the unshifted answer-only label vector.', provenance:'Measured local tokenisation with each token’s UTF-8 source intersections. Probabilities require a saved update; authored text alone supplies none.', target:'chat-tuning-targets', link:'Read the prepared target evidence'},
 {name:'Adapter update', goesIn:'The score (the loss) on the answer tokens.', happens:'The gradient says which way to move each adapter number, and the AdamW optimiser moves them a little. The model’s own weights stay frozen.', next:'The adapter is saved at step 0 (before any update) and after updates 1, 4, 8 and 12.',
  inputs:'The selected saved step’s answer targets and frozen base with its adapter.', provenance:'Saved gradient, clipping and AdamW operands are measured in the training child. Only the nominated captured step has coordinate evidence.', target:'chat-tuning-update', link:'Read the saved update evidence'},
 {name:'Saved model', goesIn:'The original Qwen3-0.6B, unchanged, and a saved adapter.', happens:'Loading the two together gives the tuned model.', next:'The tuned model and the original each answer questions held back from training.',
  inputs:'The exact original base identity and the selected complete adapter checkpoint.', provenance:'Verified safetensors state and recorded identities. Counts and file bytes come only from saved native observations and completed-file receipts; missing records remain unavailable.', target:'chat-tuning-saved', link:'Read the saved model evidence'},
 {name:'Held-back reply', goesIn:'Passages and questions the training never used.', happens:'The original model and the tuned model each reply to the same ones, and both replies are saved.', next:'You compare the replies. Finishing training does not by itself show that the tuned model is better.',
  inputs:'The same held-back passage and question, supplied to independently reopened base and tuned arms.', provenance:'Saved actual replies, input bytes/IDs, operational statuses and separate rubric judgements. An absent or failed result supplies no invented reply.', target:'chat-tuning-replies', link:'Read the held-back comparison'},
] as const;
function LearningStages({hasRun,inspect}:{hasRun:boolean;inspect:boolean}) {
 const [index,setIndex]=useState(0);const stage=stages[index]!;const needsRun=index>=3;
 return <>
  <ol className='chat-tuning__flow' aria-label='From source to saved reply'>{stages.map((s,i)=><li key={s.name}><button type='button' className='chat-tuning__stage selectable' data-no-explain='view' aria-pressed={index===i} aria-controls='chat-tuning-stage-reading' onClick={()=>setIndex(i)}>{s.name}</button></li>)}</ol>
  <section id='chat-tuning-stage-reading' className='chat-tuning__panel' aria-label='Selected learning stage'>
   <h2>{stage.name}</h2><dl><dt>What goes in</dt><dd>{stage.goesIn}</dd><dt>What happens</dt><dd>{stage.happens}</dd><dt>What comes next</dt><dd>{stage.next}</dd>
   {inspect&&<><dt>Exact inputs</dt><dd>{stage.inputs}</dd><dt>Where the numbers come from</dt><dd>{stage.provenance}</dd></>}</dl>
   {!inspect&&<p className='section__note'>Inspect shows where each number comes from.</p>}
   {needsRun&&!hasRun?<p>Saved evidence for this stage is unavailable until you start and select a lesson run.</p>:<a href={'#'+stage.target}>{stage.link}</a>}
  </section>
 </>;
}

function SetupPanel({setup,mode,selectedCase,position,onSelect}:{setup:Setup;mode:'learn'|'explore'|'inspect';selectedCase:string;position:string;onSelect:(changes:Record<string,string>)=>void}){
 const client=useQueryClient();const [prepared,setPrepared]=useState<Preparation|null>(null);const [device,setDevice]=useState<Device>('cpu');const [ack,setAck]=useState(false);
 const [unverifiedDevices,setUnverifiedDevices]=useState<Device[]>([]);
 const [pending,setPending]=useState(''),[error,setError]=useState<unknown>(null),[notice,setNotice]=useState('');const controller=useRef<AbortController|null>(null);
 useEffect(()=>()=>{controller.current?.abort();},[]);
 const help={useLocal:useExplained('tuning.setup.use_local','action'),ack:useExplained('tuning.setup.download_ack'),download:useExplained('tuning.setup.download','action'),
  check:useExplained('tuning.setup.check_device','action'),prepare:useExplained('tuning.setup.prepare','action'),start:useExplained('tuning.setup.start','action'),wait:useExplained('tuning.setup.stop_waiting','action')};
 const notMac=useNotMac();
 const preview=setup.fixture.rows.find(r=>r.id===selectedCase)??setup.fixture.rows[0];
 const preparedRow=prepared?.rows.find(r=>r.id===(selectedCase||prepared.rows[0]?.id));
 const revision=setup.assets.asset_revision;const assetsReady=setup.assets.status==='ready'&&revision!==null&&digest(revision);
 const eligible=(d:Setup['devices'][number])=>assetsReady&&setup.training_tools==='ready'&&deviceReady(d)&&d.check?.asset_revision===revision&&!unverifiedDevices.includes(d.device);
 const currentPreparation=prepared&&assetsReady&&prepared.asset_revision===revision&&prepared.fixture_revision===setup.fixture.revision;
 const canStart=currentPreparation&&prepared.omitted.length===0&&prepared.rows.length===4&&setup.training_tools==='ready'&&setup.devices.some(d=>d.device===device&&eligible(d));
 async function action(name:string,work:(signal:AbortSignal)=>Promise<void>){controller.current?.abort();const c=new AbortController();controller.current=c;setPending(name);setError(null);setNotice('');try{await work(c.signal);}catch(e){if(!c.signal.aborted){setError(e);if(e instanceof ApiError&&e.status===409)setPrepared(null);}}finally{if(controller.current===c){setPending('');controller.current=null;}}}
 function cancel(){controller.current?.abort();controller.current=null;setPending('');setPrepared(null);setNotice('Stopped waiting for this request. The server may still be finishing an admitted job. Check local readiness or Downloads and tasks before retrying.');}
 return <section className='chat-tuning__panel' aria-label='Lesson setup'>
 <MacOnly feature='Chat-model fine-tuning' why='its worker runs under macOS’s sandbox-exec, which keeps it offline, and it is pinned to the Mac its numbers were measured on (Apple M2 Max, macOS 15.6.1). The model download is turned off here, so 1.5 GB is not fetched for nothing.'/>
 <h2 id='chat-tuning-source' tabIndex={-1}>Public authored practice</h2><p>This passage, question and reference answer were written for teaching. The reference is a training target, not a model reply.</p>
 {preview&&<dl><dt>Source passage</dt><dd>{preview.passages.map(p=><p key={p.marker}>[{p.marker}] <span>{p.text}</span></p>)}</dd><dt id='chat-tuning-messages' tabIndex={-1}>System message</dt><dd>{preview.system}</dd><dt>Question</dt><dd>{preview.question}</dd><dt>Authored reference answer</dt><dd>{preview.reference}</dd></dl>}
 <p>The target labels tell the optimiser which answer tokens to learn. Without true answer labels, a plausible-looking update would not demonstrate learning this answer.</p>
 {preview&&<AnswerOnlyLabels row={preview}/>}
 <h3>The original training model</h3><p>Qwen/Qwen3-0.6B · {setup.assets.status}. Original training bundle: {setup.assets.bytes.toLocaleString('en-GB')} bytes · {setup.assets.licence}.</p>
 <p className='chat-tuning__identity'>Source: Hugging Face, Qwen/Qwen3-0.6B, upstream revision {setup.assets.upstream_revision}.</p>
 <p>This is the original training-model copy. An installed Ollama GGUF is a separate inference package and cannot replace it.</p>
 {setup.assets.asset_revision&&<p className='chat-tuning__identity'>Verified asset content: {setup.assets.asset_revision}</p>}
 <div className='chat-tuning__actions'><button className='button' data-action='tuning.setup.use_local' aria-describedby={help.useLocal.help.describedId} disabled={!!pending||notMac} onClick={()=>void action('Verifying local model',async signal=>{const receipt=await useLocal(signal);if(signal.aborted)return;setPrepared(null);setAck(false);client.setQueryData<Setup>(setupQuery.queryKey,old=>old?{...old,assets:receipt}:old);await client.invalidateQueries({queryKey:setupQuery.queryKey});setNotice('Local asset verification finished. Readiness is shown above.');})}>Use a verified local copy</button>
 <button className='button' data-no-explain='view' disabled={!!pending} onClick={()=>void client.invalidateQueries({queryKey:setupQuery.queryKey})}>Refresh local readiness</button></div>
 <ControlHelp {...help.useLocal.help}/>
 <label className='chat-tuning__ack'><input type='checkbox' checked={ack} disabled={!!pending||notMac} data-explain='tuning.setup.download_ack' aria-describedby={help.ack.help.describedId} onChange={e=>setAck(e.target.checked)}/>Allow this fixed model download</label>
 <ControlHelp {...help.ack.help}/>
 <button className='button' data-action='tuning.setup.download' aria-describedby={help.download.help.describedId} disabled={!!pending||!ack||notMac} onClick={()=>void action('Queueing model download',async signal=>{await download(signal);if(signal.aborted)return;setAck(false);setNotice('Nine model files queued. Follow their status in Downloads and tasks, then refresh local readiness.');})}>Download the training model</button>
 <ControlHelp {...help.download.help}/>
 <p><Link to='/downloads'>Downloads and tasks</Link> · Training tools: {setup.assets.status==='ready'?setup.training_tools:'not checked until the model files are ready'}. <Link to='/guides/standard-tools'>Fixed local installation guidance</Link></p>
 <h3>Check a training device</h3><p>This explicit lightweight check tests queue eligibility. It does not open the model, train, or establish inference support. Model and resource admission are checked again in the shared training slot after Start.</p>
 <Explained id='tuning.setup.device'>{control=><label className='field'><span className='field__label'>Training device</span><select className='field__input' {...control} value={device} disabled={!!pending} onChange={e=>setDevice(e.target.value as Device)}>{setup.devices.map(d=><option key={d.device} value={d.device}>{d.device.toUpperCase()}</option>)}</select></label>}</Explained>
 <button className='button' data-action='tuning.setup.check_device' aria-describedby={help.check.help.describedId} disabled={!!pending||!assetsReady||setup.training_tools!=='ready'} onClick={()=>void action(`Checking ${device.toUpperCase()} queue eligibility`,async signal=>{setUnverifiedDevices(previous=>[...new Set([...previous,device])]);await checkDevice(revision!,device,signal);if(signal.aborted)return;await client.invalidateQueries({queryKey:setupQuery.queryKey});if(!signal.aborted){setUnverifiedDevices(previous=>previous.filter(d=>d!==device));setNotice('Device check finished. Current queue eligibility is shown below.');}})}>Check training device</button>
 <ControlHelp {...help.check.help}/>
 <ul className='chat-tuning__devices'>{setup.devices.map(d=><li key={d.device}><strong>{d.device.toUpperCase()} · {eligible(d)?'eligible to queue':'unavailable'}</strong><p>{unverifiedDevices.includes(d.device)?'The latest requested check has not established queue eligibility. Check this device again.':d.reason}</p><details><summary>About the memory figures</summary><p>{d.resource_scope}</p></details>{eligible(d)&&d.check&&<details><summary>{d.device.toUpperCase()} completed check provenance</summary><p>Historical check only · {d.check.dtype} · observed {d.check.observed_device} · lightweight probe result {d.check.probe_result}. No model was opened; no training or inference was performed.</p><dl className='chat-tuning__identity'>{[['Lightweight helper source',d.check.probe_revision],['Numerical worker source',d.check.source_revision],['Historical numerical proof',d.check.numerical_history_revision],['App instance',d.check.app_instance_revision],['Completed check evidence',d.check.evidence_revision],['Completed check profile',d.check.profile_revision],['Completed check session',d.check.session_revision],['Stable guard policy',d.check.guard_policy_revision],['Runtime',d.check.runtime_revision],['Asset',d.check.asset_revision]].map(([label,value])=><div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl></details>}</li>)}</ul>
 <h3 id='chat-tuning-targets' tabIndex={-1}>Prepare the authored examples</h3><p>Preparation uses the local tokeniser to record exact tokens, roles and labels. It does not open the model for a reply.</p>
 <button className='button' data-action='tuning.setup.prepare' aria-describedby={help.prepare.help.describedId} disabled={!!pending||!assetsReady||setup.training_tools!=='ready'} onClick={()=>void action('Preparing authored examples',async signal=>{setPrepared(null);const result=await prepare(revision!,signal);if(signal.aborted)return;if(result.asset_revision!==revision||result.fixture_revision!==setup.fixture.revision||!digest(result.preparation_revision))throw new Error('Preparation identity changed. Refresh readiness and prepare again.');setPrepared(result);})}>Prepare authored examples</button>
 <ControlHelp {...help.prepare.help}/>
 {!prepared?<p>Exact tokens, target labels and measured probabilities are unavailable until preparation and a saved update exist.</p>:<>
 {!currentPreparation&&<p role='status'>The prepared source changed. Prepare again before starting; your selection is preserved.</p>}
 <Explained id='tuning.setup.case'>{control=><label className='field'><span className='field__label'>Prepared training case</span><select className='field__input' {...control} value={selectedCase||prepared.rows[0]?.id||''} onChange={e=>onSelect({case:e.target.value})}>{selectedCase&&!prepared.rows.some(r=>r.id===selectedCase)&&<option value={selectedCase}>{selectedCase} · not a prepared training case</option>}{prepared.rows.map(r=><option key={r.id} value={r.id}>{r.id}</option>)}</select></label>}</Explained>
 {prepared.omitted.map(r=><p key={r.id}>{r.id} omitted: {r.reason}</p>)}
 {mode==='inspect'&&preparedRow&&currentPreparation&&<Tokens row={preparedRow} position={position} onPosition={p=>onSelect({position:String(p)})}/>}

 <p>The fixed recipe performs 12 updates with FP32, rank 8, alpha 16, no adapter dropout, and AdamW at 0.0002. Saves are at steps 0, 1, 4, 8 and 12. Quality is a measured outcome, not a promise.</p>
 <button className='button button--primary' data-action='tuning.setup.start' aria-describedby={help.start.help.describedId} disabled={!!pending||!canStart} onClick={()=>void action('Starting training',async signal=>{const run=await start(prepared.preparation_revision,device,signal);if(signal.aborted)return;onSelect({run:run.id,step:'',case:'',position:''});await client.invalidateQueries({queryKey:['runs']});})}>Start training</button>
 <ControlHelp {...help.start.help}/>
 </>}
 {pending&&<><p role='status'>{pending}… <button className='button' data-action='tuning.setup.stop_waiting' aria-describedby={help.wait.help.describedId} onClick={cancel}>Stop waiting</button></p><ControlHelp {...help.wait.help}/></>}{error!==null&&<ErrorState error={error}/>} {notice&&<p role='status'>{notice}</p>}
 </section>;
}
/**
 * The recipe's scheduled saves (server/modellab/tuning/chat_lesson_contract.py RECIPE save_steps).
 * Any other saved step was saved when Stop was pressed between them (STOP_SAVE_STEPS, tuning/chat_run.drive).
 */
const SCHEDULED_SAVES=[0,1,4,8,12];
const savedAtStop=(step:number)=>!SCHEDULED_SAVES.includes(step);
/** Said before Stop: what Stop keeps, from the saved steps as read. */
function StopLoss({step,saved}:{step:number;saved:number[]}){
 // Shown only once the saved steps are read: before then nothing true can be said about them.
 const latest=Math.max(-1,...saved.filter(s=>s<=step));
 const recipe='The recipe saves at steps 0, 1, 4, 8 and 12, and Stop adds a save where it stops.';
 if(latest<0)return <p>Completed step {step}. No save is published yet and no update has been made, so stopping now loses no training. {recipe}</p>;
 if(step===latest)return <p>Completed step {step}. The latest save is step {latest}, so stopping now loses no updates. {recipe}</p>;
 return <p>Completed step {step}. The latest save is step {latest}. Stop lets the update in progress finish, then saves the step it has reached, so no completed update is lost. {recipe}</p>;
}
/** Said once a run has stopped short of its goal: where Continue starts, and that it has no comparison yet. */
function StoppedShort({status,saved}:{status:string;saved:number[]}){
 const latest=Math.max(-1,...saved);
 if(latest<0||latest>=12||!RESUMABLE.has(status))return null;
 return <p>The latest save is step {latest}{savedAtStop(latest)?', saved when Stop was pressed':''}. This is not the recipe’s result: the held-back comparison runs only after all 12 updates. Continue from latest save carries on from step {latest}.</p>;
}
/** In place of export for a save made at Stop: where the next exportable save is, or that Continue reaches it. */
function NoStopSaveExport({step,saved}:{step:number;saved:number[]}){
 const next=SCHEDULED_SAVES.find(s=>s>step);
 return <p>Only the recipe’s scheduled saves (steps 0, 1, 4, 8 and 12) can be exported. {next!==undefined&&saved.includes(next)
  ?<>Step {step} was saved at Stop; the scheduled save after it, step {next}, can be chosen above.</>
  :<>Step {step} was saved at Stop: continue the run to reach step {next}.</>}</p>;
}
function SavedRun({id,selection,select}:{id:string;selection:ReturnType<typeof lessonSelection>;select:(changes:Record<string,string>)=>void}){
 const client=useQueryClient(),meta=useQuery(evidenceQuery(id)),run=useQuery(runQuery(id));
 const [pinned,setPinned]=useState<string|null>(null),[receipt,setReceipt]=useState<string|null>(null);const [busy,setBusy]=useState(false),[error,setError]=useState<unknown>(null);
 const help={stop:useExplained('tuning.run.stop','action'),pause:useExplained('tuning.run.pause','action'),resume:useExplained('tuning.run.resume','action'),continue:useExplained('tuning.run.continue','action')};
 if(meta.data&&pinned===null)setPinned(meta.data.revision);
 const stale=!!meta.data&&pinned!==null&&pinned!==meta.data.revision;
 const step=selection.step===''?null:Number(selection.step),exists=step!==null&&meta.data?.saved_steps.includes(step);
 const saved=useQuery({...stepQuery(id,step??0,pinned??'',meta.data?.identity),enabled:!!pinned&&!stale&&!!exists});
 const comparison=useQuery({...comparisonQuery(id,meta.data?.identity),enabled:!!meta.data&&!stale});
 const comparisonRevision=comparison.data?.result?.receipt_revision;
 if(comparisonRevision&&receipt===null)setReceipt(comparisonRevision);
 const changedComparison=!!comparisonRevision&&receipt!==null&&receipt!==comparisonRevision;
 async function perform(action:RunAction){setBusy(true);setError(null);try{const info=await runAction(id,action);client.setQueryData(runQuery(id).queryKey,info);await client.invalidateQueries({queryKey:['runs',id]});}catch(e){setError(e);}finally{setBusy(false);}}
 return <section id='chat-tuning-saved' tabIndex={-1} className='chat-tuning__saved' aria-label='Saved lesson run'><h2>Your training run</h2><p><Link to={'/runs/'+id}>Open run {id}</Link></p>
 {run.isPending?<Loading label='Reading run status'/>:run.isError?<ErrorState error={run.error} retry={()=>void run.refetch()}/>:<><p><RunStatusWord status={run.data.status}/> · completed step {run.data.step}</p>{run.data.error&&<ErrorState error={new Error(run.data.error.message)}/>}{isActive(run.data)&&meta.data&&<StopLoss step={run.data.step} saved={meta.data.saved_steps}/>}{meta.data&&<StoppedShort status={run.data.status} saved={meta.data.saved_steps}/>}<div className='chat-tuning__actions'>
 {isActive(run.data)&&<button className='button' data-action='tuning.run.stop' aria-describedby={help.stop.help.describedId} disabled={busy} onClick={()=>void perform('stop')}>Stop</button>}{run.data.status==='running'&&<button className='button' data-action='tuning.run.pause' aria-describedby={help.pause.help.describedId} disabled={busy} onClick={()=>void perform('pause')}>Pause</button>}{run.data.status==='paused'&&<button className='button' data-action='tuning.run.resume' aria-describedby={help.resume.help.describedId} disabled={busy} onClick={()=>void perform('resume')}>Resume paused training</button>}{RESUMABLE.has(run.data.status)&&<button className='button' data-action='tuning.run.continue' aria-describedby={help.continue.help.describedId} disabled={busy} onClick={()=>void perform('continue')}>Continue from latest save</button>}</div>
 {isActive(run.data)&&<ControlHelp {...help.stop.help}/>}{run.data.status==='running'&&<ControlHelp {...help.pause.help}/>}{run.data.status==='paused'&&<ControlHelp {...help.resume.help}/>}{RESUMABLE.has(run.data.status)&&<ControlHelp {...help.continue.help}/>}<p>Stop takes effect at a completed update boundary. Continue uses the latest verified save; it does not start from the step selected for reading.</p></>}
 {error!==null&&<ErrorState error={error}/>}
 {meta.isPending?<Loading label='Reading saved lesson evidence'/>:meta.isError?<ErrorState error={meta.error} retry={()=>void meta.refetch()}/>:<>
 {!stale&&selection.mode!=='learn'&&<ModelInventory observation={meta.data.model_observation} reason={meta.data.model_observation_unavailable_reason}/>}
 <h3 id='chat-tuning-update' tabIndex={-1}>Read a saved update</h3><Explained id='tuning.run.step'>{control=><label className='field'><span className='field__label'>Saved step</span><select className='field__input' {...control} value={selection.step} onChange={e=>select({step:e.target.value})}><option value=''>Choose an exact saved step</option>{step!==null&&!exists&&<option value={selection.step}>{selection.step} · unavailable</option>}{meta.data.saved_steps.map(s=><option key={s} value={s}>{savedAtStop(s)?`${s} · saved at Stop`:s}</option>)}</select></label>}</Explained>
 {exists&&step!==null&&savedAtStop(step)&&<p>Step {step} was saved when Stop was pressed; the recipe’s schedule has no save here.</p>}
 {!meta.data.saved_steps.length&&<p>No complete checkpoint has been published yet.</p>}
 {stale?<p role='status'>Saved evidence changed. The requested selection is preserved. <button className='button' data-no-explain='view' onClick={()=>{setPinned(meta.data.revision);setReceipt(null);void client.invalidateQueries({queryKey:['runs',id,'chat-tuning']});}}>Reopen current evidence</button></p>:<>
 {step!==null&&!exists?<p role='status'>The selected step is unavailable. Choose a saved step explicitly.</p>:exists?(saved.isPending?<Loading label='Reading the exact saved step'/>:saved.isError?<><ErrorState error={saved.error}/><button className='button' data-no-explain='view' onClick={()=>void meta.refetch().then(result=>{if(result.data){setPinned(result.data.revision);setReceipt(null);void client.invalidateQueries({queryKey:['runs',id,'chat-tuning','step']});}})}>Reopen current evidence</button></>:<StepReadout evidence={saved.data} mode={selection.mode} position={selection.position} onPosition={p=>select({position:String(p)})}/>):null}
 <h3 id='chat-tuning-replies' tabIndex={-1}>Read the saved comparison</h3><ContextHelp term='saved comparisons'><p>Opening this record only reads saved evidence. Both replies must come from independent reopened model arms on the same exact question and passage. Failed evaluation does not erase verified training saves.</p></ContextHelp>
 {comparison.isPending?<Loading label='Reading saved comparison status'/>:comparison.isError?<ErrorState error={comparison.error} retry={()=>void comparison.refetch()}/>:changedComparison?<p role='status'>Saved comparison changed. <button className='button' data-no-explain='view' onClick={()=>setReceipt(comparisonRevision!)}>Reopen current comparison</button></p>:comparison.data.result?<>{meta.data.comparison_status==='incomplete'&&<p role='status'>Comparison incomplete: {meta.data.comparison_reason}</p>}<Replies comparison={comparison.data.result} selectedCase={selection.selectedCase} mode={selection.mode} onCase={value=>select({case:value})}/></>:<p role='status'>Comparison {comparison.data.status}: {comparison.data.reason}</p>}
 </>}
 </>}
 {exists&&!stale&&step!==null&&(savedAtStop(step)
  ?<NoStopSaveExport step={step} saved={meta.data?.saved_steps??[]}/>
  :<ChatTuningExport runId={id} step={step}/>)}
 <p><Link to={chatTuningPath(id)}>Return to this run’s saved step selection</Link> · <Link to='/train/chat-tuning'>Open setup without a run</Link></p>
 </section>;
}
