import { useEffect, useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Link } from 'react-router';
import { ErrorState, Loading } from '../../components/StateViews';
import { ControlHelp, useExplained } from '../../components/ControlHelp';
import { GlossaryTerm } from '../../components/GlossaryTerm';
import { guideHref } from '../../content/guideSlugs';
import { exportKey, exportQuery, previewImport, runImport, startStep, stopStep, type ExportAction, type ExportSource, type ExportStatus, type ImportPreview, type Imported, type StepState } from './chatTuningExportApi';

const bytes = (n:number) => `${n.toLocaleString('en-GB')} bytes`;
const num = (n:number, digits=6) => Number(n.toPrecision(digits)).toLocaleString('en-GB', {maximumSignificantDigits:digits});
const word: Record<StepState,string> = {absent:'Not done yet', ready:'Done and checked', invalid:'Failed its check'};

/**
 * The export of one saved step, drawn as its three steps (merge, convert, import) with
 * what each produced and the measured checks. Reading it runs nothing: the server reads
 * the receipts each step wrote. Merge, Convert and the reference check each start one
 * guarded process from here, with its progress and a Stop. Only Import changes anything
 * outside the lab, and only after Preview has shown the name, size and how to remove it.
 */
export function ChatTuningExport({runId, step, source='lesson'}:{runId:string;step:number;source?:ExportSource}) {
 const status = useQuery({...exportQuery(runId, step, source),
  refetchInterval:(query:{state:{data?:ExportStatus}})=>{const job=query.state.data?.job;return job&&(job.state==='running'||job.state==='stopping')?1000:false;}});
 return <section id='chat-tuning-export' tabIndex={-1} className='chat-tuning__panel chat-tuning-export' aria-labelledby='chat-tuning-export-title'>
  <h3 id='chat-tuning-export-title'>Export {source==='own'?'save':'step'} {step} to Ollama</h3>
  <p><GlossaryTerm term='Ollama'>Ollama</GlossaryTerm> runs one <GlossaryTerm term='GGUF'>GGUF</GlossaryTerm> file and knows nothing about <GlossaryTerm term='LoRA'>adapters</GlossaryTerm>, so the export takes three steps. The first two run from this page, each as one guarded process with no network that writes only into this lab’s data folder (or as commands in Terminal). Reading this page changes nothing, and nothing reaches your Ollama until you press Import.</p>
  {status.isPending?<Loading label='Reading this step’s export'/>:status.isError?<ErrorState error={status.error} retry={()=>void status.refetch()}/>:<ExportSteps status={status.data} runId={runId} step={step} source={source}/>}
 </section>;
}

const JOB_STATE: Record<string,string> = {running:'Running', stopping:'Stopping', completed:'Finished', failed:'Failed', stopped:'Stopped; nothing it wrote was kept'};

/** One step's button, its progress while it runs, and Stop. Hidden for a step that is already done. */
function StepAction({status, action, runId, step, source}:{status:ExportStatus;action:ExportAction;runId:string;step:number;source:ExportSource}) {
 const client = useQueryClient();
 const help = {run:useExplained('tuning.export.'+action,'action'), stop:useExplained('tuning.export.stop','action')};
 const [error, setError] = useState<unknown>(null), [pending, setPending] = useState(false);
 const ready = status.actions?.[action];
 const job = status.job?.action===action ? status.job : null;
 const live = job && (job.state==='running'||job.state==='stopping');
 const refresh = () => client.invalidateQueries({queryKey:exportKey(runId, step, source)});
 async function act(work:()=>Promise<unknown>) {
  setPending(true);setError(null);
  try{await work();await refresh();}catch(e){setError(e);}finally{setPending(false);}
 }
 if (!ready) return null;
 return <div className='chat-tuning-export__action'>
  {!live&&ready.available&&<>{(()=>{
   const props = {className:'button', 'aria-describedby':help.run.help.describedId, disabled:pending||!!(status.job&&(status.job.state==='running'||status.job.state==='stopping')),
    onClick:()=>void act(()=>startStep(runId, step, action, source))};
   return action==='merge'?<button {...props} data-action='tuning.export.merge'>Merge</button>
    :action==='convert'?<button {...props} data-action='tuning.export.convert'>Convert to GGUF</button>
    :<button {...props} data-action='tuning.export.reference'>Run the reference check</button>;
  })()}<ControlHelp {...help.run.help}/></>}
  {!live&&!ready.available&&ready.reason&&!ready.reason.startsWith('Done')&&<p>The app cannot run this step here now: {ready.reason}</p>}
  {job&&<p role='status'>{JOB_STATE[job.state]??job.state}{live?<> · {job.seconds.toLocaleString('en-GB')} s · {job.output_bytes.toLocaleString('en-GB')} bytes written so far</>:null}{job.error?<> · {job.error.message}</>:null}</p>}
  {live&&job.state==='running'&&<><button className='button' data-action='tuning.export.stop' aria-describedby={help.stop.help.describedId} disabled={pending}
   onClick={()=>void act(()=>stopStep(job.id))}>Stop</button><ControlHelp {...help.stop.help}/></>}
  {error!==null&&<ErrorState error={error}/>}
 </div>;
}

function State({state, reason}:{state:StepState;reason?:string|null}) {
 return <p className={'chat-tuning-export__state chat-tuning-export__state--'+state}><strong>{word[state]}</strong>{reason?<> · {reason}</>:null}</p>;
}

function Command({text}:{text:string}) {
 return <pre className='chat-tuning-export__command'><code>{text}</code></pre>;
}

function ExportSteps({status, runId, step, source}:{status:ExportStatus;runId:string;step:number;source:ExportSource}) {
 const {merge, convert, reference, ollama_check: check, tools} = status;
 const coordinate = merge.coordinate;
 return <>
  <p className={status.verified?'chat-tuning-export__verdict chat-tuning-export__verdict--ok':'chat-tuning-export__verdict'} role='status'>
   {status.verified
    ?<><strong>Verified for Ollama.</strong> The GGUF files passed the reference check, and in a separate, temporary Ollama {check.ollama_version} on {check.date} {check.same} of {check.replies} replies matched the lab’s own saved replies word for word. That check left your Ollama store unchanged.</>
    :<><strong>Not verified for Ollama.</strong> {merge.state==='absent'?'No step has run for this saved step yet.':'A step below is not done or did not pass.'}</>}
  </p>
  {tools.state!=='ready'&&<div className='chat-tuning-export__tools' role='note'>
   <p><strong>{tools.state==='missing'?'The converter is not on this computer.':'The converter on this computer is not the recorded one.'}</strong> {tools.reason} Converting needs llama.cpp’s source at release {tools.tag} (commit {tools.commit}, {tools.licence} licence) in the lab’s <code>tools/llama.cpp</code> folder. Nothing is installed. From the repository’s top folder:</p>
   <Command text={status.commands.tools}/>
   <p>Then build the reference reader once with the reference command below (it adds <code>--build</code>, and builds llama.cpp’s library with this computer’s own compiler and CMake, with the network turned off). After that, Convert and the reference check run from this page.</p>
  </div>}
  <ol className='chat-tuning-export__steps' aria-label='The three export steps'>
   <li className='chat-tuning-export__step'>
    <h4>1 · Merge</h4>
    <p>Adds the adapter into a full copy (a <GlossaryTerm term='Merged adapter'>merged adapter</GlossaryTerm>): W′ = W + scale × (B × A). Produces two <GlossaryTerm term='FP32'>FP32</GlossaryTerm> copies, the untouched base and the merged model.</p>
    <State state={merge.state} reason={merge.reason}/>
    <StepAction status={status} action='merge' runId={runId} step={step} source={source}/>
    {merge.state==='ready'&&merge.variants&&merge.merge_parity&&merge.tuned_versus_base?<>
     <dl>{Object.entries(merge.variants).map(([name, v], index)=><div key={name}><dt>{name}</dt><dd>{bytes(v.bytes)}, {v.tensors} {index===0?<GlossaryTerm term='Tensor'>tensors</GlossaryTerm>:'tensors'}</dd></div>)}</dl>
     <p>Merged against the unmerged adapter on {merge.merge_parity.positions} positions: largest <GlossaryTerm term='Logit'>logit</GlossaryTerm> difference {num(merge.merge_parity.max_abs,3)} (limit {merge.merge_parity.tolerances.max_abs}), top <GlossaryTerm term='Token'>token</GlossaryTerm> changed at {merge.merge_parity.top_id_differences}. Tuned against base: top token changed at {merge.tuned_versus_base.top_id_differences} positions.</p>
     {coordinate&&<p className='chat-tuning__identity'>{coordinate.parameter} [{coordinate.row}, {coordinate.column}]: {num(coordinate.base,9)} + {coordinate.scale} × ({num(coordinate.b_times_a,6)}) = {num(coordinate.merged,9)}</p>}
    </>:merge.state==='absent'&&!status.actions?.merge.available?<><p>Or run, with <code>$bundle</code> set to the verified Qwen3-0.6B folder:</p><Command text={status.commands.merge}/><p>It needs about 5 GB of free disk for the two copies.</p></>:null}
   </li>
   <li className='chat-tuning-export__step'>
    <h4>2 · Convert</h4>
    <p>Turns both copies into GGUF files with the same pinned converter, in <GlossaryTerm term='F16'>F16</GlossaryTerm>, then reads them back two ways: by hand against the copies, and through llama.cpp itself.</p>
    <State state={convert.state} reason={convert.reason}/>
    <StepAction status={status} action='convert' runId={runId} step={step} source={source}/>
    {convert.state==='ready'&&convert.files?<>
     <dl>{Object.entries(convert.files).map(([name, f])=><div key={name}><dt>{name}</dt><dd>{bytes(f.bytes)} · {f.checks.filter(c=>c.passed).length} of {f.checks.length} checks passed · {num(f.seconds,3)} s</dd></div>)}</dl>
     {convert.toolchain&&<p>Converter: llama.cpp {convert.toolchain.tag} ({convert.toolchain.licence}){convert.sandboxed?', run with no network and writes only to its own folder':''}.</p>}
     {convert.coordinate&&<p className='chat-tuning__identity'>The same weight in the F16 file: {num(convert.coordinate.gguf,9)} (FP32 {num(convert.coordinate.fp32,9)})</p>}
     <details><summary>What the file checks compare</summary><ul>{convert.files['merged-f16.gguf']?.checks.map(c=><li key={c.check}>{c.passed?'Passed':'Failed'}: {c.check}</li>)}</ul></details>
    </>:convert.state==='absent'&&merge.state==='ready'&&!status.actions?.convert.available?<Command text={status.commands.convert}/>:null}
    <h5>Reference check</h5>
    <State state={reference.state} reason={reference.reason}/>
    <StepAction status={status} action='reference' runId={runId} step={step} source={source}/>
    {reference.state==='ready'&&reference.models&&reference.tolerances&&reference.update?<>
     <ul>{(['base','merged'] as const).map(name=>{const m=reference.models![name];return <li key={name}>{name}: prompt token IDs {m.prompt_ids_identical?'identical':'different'}, chat template {m.template_identical?'identical':'different'}; largest logit difference {num(m.max_abs,3)}, average {num(m.mean_abs,3)} (limits {reference.tolerances!.max_abs} and {reference.tolerances!.mean_abs}); top token changed at {m.top_id_differences} of {m.positions} positions.</li>;})}</ul>
     <p>The update itself: training changed the top token at {reference.update.fp32_top_changes} positions in PyTorch and {reference.update.gguf_top_changes} in llama.cpp, {reference.update.same_positions} of them the same positions.</p>
    </>:reference.state==='absent'&&convert.state==='ready'&&!status.actions?.reference.available?<Command text={status.commands.reference}/>:null}
   </li>
   <li className='chat-tuning-export__step'>
    <h4>3 · Import</h4>
    <p>Adds the merged GGUF file to your Ollama as one model, built from a <GlossaryTerm term='Modelfile'>Modelfile</GlossaryTerm>. Only the Import button below does this.</p>
    <p>Separate Ollama check: <strong>{word[check.state]}</strong>{check.state==='ready'?<> · {check.same} of {check.replies} replies identical, your store unchanged ({check.date}).</>:check.reason?<> · {check.reason}</>:null}</p>
    {check.state==='absent'&&reference.state==='ready'&&source==='lesson'&&<><p>To check in a temporary Ollama that never touches yours:</p><Command text={status.commands.check}/></>}
    <ImportPanel status={status} runId={runId} step={step} source={source}/>
   </li>
  </ol>
  <p>This step’s export files can be deleted on <Link to='/storage'>Storage</Link>, under {source==='own'?'Own-examples exports':'Chat model exports'}; that leaves any model you imported in Ollama. <Link to='/guides/export-for-ollama'>Read the export guide</Link>, with what was measured and what was not.</p>
 <p>To run this adapter on someone else’s servers instead, <Link to='/train/run-elsewhere'>Train, Run elsewhere</Link> checks it against Cloudflare Workers AI’s recorded rules: Workers AI does not offer Qwen3-0.6B, so it cannot apply an adapter trained on it. <Link to={guideHref('docs/run-an-adapter-elsewhere.md')}>Read the guide to running an adapter elsewhere</Link>.</p>
 </>;
}

function ImportPanel({status, runId, step, source}:{status:ExportStatus;runId:string;step:number;source:ExportSource}) {
 const client = useQueryClient();
 const help = {preview:useExplained('tuning.export.preview','action'), run:useExplained('tuning.export.import','action')};
 const [plan, setPlan] = useState<ImportPreview|null>(null), [done, setDone] = useState<Imported|null>(null);
 const [pending, setPending] = useState(''), [error, setError] = useState<unknown>(null);
 const controller = useRef<AbortController|null>(null);
 useEffect(()=>()=>{controller.current?.abort();},[]);
 const imported = done ?? status.ollama.imported;
 const ready = status.reference.state==='ready';
 async function act(label:string, work:(signal:AbortSignal)=>Promise<void>) {
  controller.current?.abort();const c=new AbortController();controller.current=c;setPending(label);setError(null);
  try{await work(c.signal);}catch(e){if(!c.signal.aborted)setError(e);}finally{if(controller.current===c)setPending('');}
 }
 if (!status.ollama.available) return <p>Ollama is not installed on this computer, so there is nothing to import into. The GGUF files stay in <code className='chat-tuning__identity'>{status.folder}</code>.</p>;
 if (imported) return <div role='status'><p><strong>Imported as {imported.name}</strong> ({bytes(imported.bytes)}, {num(imported.seconds,3)} s, into the Ollama at {imported.host}). Ask it with thinking off, as the lesson does: <code>ollama run --think=false {imported.name}</code>. Neither deleting this export on Storage nor resetting the lab’s data removes it. To remove it from your Ollama store:</p><Command text={imported.remove}/></div>;
 return <>
  {!ready&&<p>Import becomes available once the reference check has passed.</p>}
  <button className='button' data-action='tuning.export.preview' aria-describedby={help.preview.help.describedId} disabled={!ready||!!pending}
   onClick={()=>void act('Reading your Ollama’s model list', async signal=>{setPlan(null);const p=await previewImport(runId,step,signal,source);if(!signal.aborted)setPlan(p);})}>Preview import</button>
  <ControlHelp {...help.preview.help}/>
  {plan&&<div className='chat-tuning-export__preview' aria-label='Import preview' role='region'>
   <dl>
    <dt>Model name it will create</dt><dd className='chat-tuning__identity'>{plan.name}</dd>
    <dt>Size</dt><dd>{bytes(plan.bytes)} (copied into your Ollama store)</dd>
    <dt>Ollama</dt><dd>{plan.host}</dd>
    <dt>To remove it later</dt><dd><code>{plan.remove}</code></dd>
   </dl>
   {plan.exists
    ?<p role='alert'>Your Ollama already has a model called {plan.name}. The lab never replaces a model, so Import is off. Remove the old one first with <code>{plan.remove}</code>, then preview again.</p>
    :<p>Import adds this one model to your Ollama store. Nothing else in Ollama changes.</p>}
   <details><summary>The Modelfile it will use</summary><pre className='chat-tuning-export__command'><code>{plan.modelfile}</code></pre></details>
   <button className='button button--primary' data-action='tuning.export.import' aria-describedby={help.run.help.describedId} disabled={plan.exists||!!pending}
    onClick={()=>void act('Importing into Ollama', async signal=>{const r=await runImport(runId,step,plan,signal,source);if(signal.aborted)return;setDone(r);setPlan(null);await client.invalidateQueries({queryKey:exportKey(runId,step,source)});})}>Import into Ollama</button>
   <ControlHelp {...help.run.help}/>
  </div>}
  {pending&&<p role='status'>{pending}…</p>}
  {error!==null&&<ErrorState error={error}/>}
 </>;
}
