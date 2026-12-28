import { act, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, it, vi } from 'vitest';
import { Routes, Route, useLocation } from 'react-router';
import { renderWithApp } from '../../test/render';
import { expectEveryControlExplained } from '../../test/explained';
import { eventSources, fakeEventSource, fakeFetch, type Routes as FakeRoutes } from '../../test/fakes';
import { TrainScreen } from '../train/TrainScreen';
import f from './contractExamples.test.json';
import nativeOpen from './nativeOpen.test.json';
import { Layout } from '../../app/Layout';
const id = f.run_evidence.run_id;
const root = '/api/chat-tuning';
const run = { id,kind:'chat_tuning',status:'running',step:1,checkpoints:[0,1],config:{}, snapshots:[],error:null };
const ready = {...f.setup, assets:f.local_verified, training_tools:'ready', devices:[{...f.setup.devices[0],status:'ready',check:f.device_check,evidence_revision:f.device_check.evidence_revision,runtime_revision:f.device_check.runtime_revision,guard_revision:f.device_check.profile_revision},f.setup.devices[1]]};
function Location(){return <output data-testid='location'>{useLocation().search}</output>}
function setup(extra:FakeRoutes={}, search='', liveLayout=false) {
 const fetch=fakeFetch({'/api/system':{body:{device:'cpu',devices:['cpu'],torch_version:'2.15.0',threads:4}},'/api/runs':{body:[]},[root+'/setup']:{body:f.setup},[root+'/runs/'+id]:{body:{...f.run_evidence,saved_steps:[0,1]}},
 [`${root}/runs/${id}/steps/1?revision=${f.run_evidence.revision}`]:{body:f.step_evidence},
 [`${root}/runs/${id}/comparison`]:{body:f.comparison_pending},['/api/runs/'+id]:{body:run},...extra});
 const rendered=renderWithApp(<><Routes>{liveLayout?<Route element={<Layout/>}><Route path='/train/*' element={<TrainScreen/>}/></Route>:<Route path='/train/*' element={<TrainScreen/>}/>}</Routes><Location/></>,{path:'/train/chat-tuning'+search});
 return {fetch,...rendered};
}
const writes=(fetch:ReturnType<typeof fakeFetch>)=>fetch.mock.calls.filter(([,init])=>init?.method!=='GET');
beforeEach(()=>{vi.restoreAllMocks();fakeEventSource();});
it('shows setup without mutation and preserves the native lesson tab',async()=>{
 const {fetch}=setup();await screen.findByRole('heading',{name:'Fine-tune a chat model'});
 expect(await screen.findByText(f.setup.fixture.rows[0]!.passages[0]!.text)).toBeVisible();
 expect(screen.getByRole('link',{name:'Fine-tune a saved model'})).toHaveAttribute('href','/train/fine-tune');
 expect(screen.getByRole('button',{name:'Prepare authored examples'})).toBeDisabled();
 expect(screen.getAllByText(f.setup.devices[0]!.reason)).toHaveLength(2);
 expect(writes(fetch)).toHaveLength(0);
});
it('prepares and selects the exact role and label positions by keyboard without additional model calls',async()=>{
 const {fetch}=setup({[root+'/setup']:{body:ready},['POST '+root+'/prepare']:{body:f.preparation}},'?mode=inspect');const user=userEvent.setup();
 await user.click(await screen.findByRole('button',{name:'Prepare authored examples'}));
 const strip=await screen.findByRole('listbox',{name:'Prepared token positions'});const options=within(strip).getAllByRole('option');
 options[0]!.focus();await user.keyboard('{ArrowRight}{ArrowRight}{Enter}');
 expect(options[2]).toHaveAttribute('aria-selected','true');expect(screen.getByText('Predictor 1 → target 2')).toBeVisible();
 expect(screen.getByText('Scored label: 42')).toBeVisible();expect(screen.getByText(/assistant · reference/)).toBeVisible();
 expectEveryControlExplained();
 expect(writes(fetch)).toHaveLength(1);expect(JSON.parse(String(writes(fetch)[0]![1]?.body))).toEqual({asset_revision:f.local_verified.asset_revision});
});
it('reopens the same run step and case across modes without mutation',async()=>{
 const {fetch}=setup({},`?run=${id}&step=1&case=cedar-sensor&position=2&mode=inspect`);const user=userEvent.setup();
 await screen.findByRole('table',{name:'Measured update operands'});
 await user.click(screen.getByRole('link',{name:'Explore'}));expect(screen.getByTestId('location')).toHaveTextContent(`run=${id}&step=1&case=cedar-sensor&position=2&mode=explore`);
 await user.click(screen.getByRole('link',{name:'Inspect'}));await screen.findByText('Scored label: 42');
 expect(writes(fetch)).toHaveLength(0);
});
it('stop and continue use exact existing lifecycle',async()=>{
 let stopped=false;const {fetch}=setup({['/api/runs/'+id]:()=>({body:{...run,status:stopped?'stopped':'running'}}),['POST /api/runs/'+id+'/stop']:()=>{stopped=true;return {body:{...run,status:'stopped'}}},['POST /api/runs/'+id+'/continue']:{body:{...run,status:'queued'}}},`?run=${id}&step=1`);
 const user=userEvent.setup();await screen.findByRole('button',{name:'Stop'});expectEveryControlExplained();await user.click(screen.getByRole('button',{name:'Stop'}));await user.click(await screen.findByRole('button',{name:'Continue from latest save'}));
 await waitFor(()=>expect(writes(fetch).map(([url])=>url)).toEqual(['/api/runs/'+id+'/stop','/api/runs/'+id+'/continue']));
});
it('compares unavailable and wrong replies distinctly',async()=>{
 const comparison=structuredClone(f.comparison_available);const c=comparison.result.cases[0]!;c.base.scores.fact_supported='fail';
 comparison.result.split_metrics.find(m=>m.split==='validation'&&m.arm==='tuned')!.contributing_rows=1;comparison.result.split_metrics.find(m=>m.split==='validation'&&m.arm==='tuned')!.contributing_labels=2;
 Object.assign(c.tuned,{status:'unavailable',reply:null,reason:'No reply was produced.',loss:null,valid_labels:0,scores:null,scores_unavailable_reason:'No reply to assess.',loss_unavailable_reason:'No loss was measured.'});
 setup({[`${root}/runs/${id}/comparison`]:{body:comparison}},`?run=${id}&step=1&case=${c.id}&mode=inspect`);
 await screen.findByText('No reply was produced.');expect(screen.getByText('fact supported: fail')).toBeVisible();expect(screen.getByText('No reply to assess.')).toBeVisible();expect(screen.getByLabelText('Held-back case')).toHaveValue(c.id);
 expectEveryControlExplained();
});
it('says when an arm ended early although every saved reply completed',async()=>{
 // Seen on 28 December 2026: the tuned arm's child was ended after its six replies were saved,
 // so every case read "complete" while the run's comparison status was incomplete.
 const reason='The tuned arm ended unavailable; inspect the retained observations.';
 setup({[root+'/runs/'+id]:{body:{...f.run_evidence,saved_steps:[0,1],comparison_status:'incomplete',comparison_reason:reason}},
  [`${root}/runs/${id}/comparison`]:{body:f.comparison_available}},`?run=${id}&step=1&mode=learn`);
 await screen.findByLabelText('Held-back case');
 expect(screen.getByText(`Comparison incomplete: ${reason}`)).toBeVisible();
});
it('says nothing extra when the comparison completed',async()=>{
 setup({[root+'/runs/'+id]:{body:{...f.run_evidence,saved_steps:[0,1],comparison_status:'complete',comparison_reason:null}},
  [`${root}/runs/${id}/comparison`]:{body:f.comparison_available}},`?run=${id}&step=1&mode=learn`);
 await screen.findByLabelText('Held-back case');
 expect(screen.queryByText(/^Comparison incomplete/)).toBeNull();
});
it('invalid run and step selections remain visible and make no evidence requests',async()=>{
 const {fetch}=setup({},'?run=ABC&step=1.5&mode=inspect');await screen.findByText(/Invalid lesson selection/);
 expect(fetch.mock.calls.some(([url])=>String(url).includes('/runs/'))).toBe(false);expect(writes(fetch)).toHaveLength(0);
});
it('changed revision requires explicit reopen and preserves the requested step and position',async()=>{
 let revision=f.run_evidence.revision;const {fetch,client}=setup({[root+'/runs/'+id]:()=>({body:{...f.run_evidence,revision,saved_steps:[0,1]}})},`?run=${id}&step=1&position=2&mode=inspect`);
 await screen.findByRole('table',{name:'Measured update operands'});revision='b'.repeat(64);await client.invalidateQueries({queryKey:['runs']});
 await screen.findByText(/Saved evidence changed/);expect(screen.queryByRole('table',{name:'Measured update operands'})).not.toBeInTheDocument();expect(screen.getByTestId('location')).toHaveTextContent('step=1&position=2');expect(writes(fetch)).toHaveLength(0);
});
it('download requires a fresh explicit acknowledgement',async()=>{
 const {fetch}=setup({['POST '+root+'/assets/download']:{body:f.download_started}});const user=userEvent.setup();const download=await screen.findByRole('button',{name:'Download the training model'});
 expect(download).toBeDisabled();await user.click(screen.getByLabelText('Allow this fixed model download'));await user.click(download);await screen.findByText(/Nine model files queued/);
 expect(JSON.parse(String(writes(fetch)[0]![1]?.body))).toEqual({acknowledge:true});
});
it('local use is an explicit separate action, and cancellation discards a late preparation',async()=>{
 let release!:(x:{body:unknown})=>void;
 const {fetch}=setup({[root+'/setup']:{body:ready},['POST '+root+'/assets/use-local']:{body:f.local_verified},['POST '+root+'/prepare']:()=>new Promise(resolve=>{release=resolve;})});
 const user=userEvent.setup();await user.click(await screen.findByRole('button',{name:'Use a verified local copy'}));await screen.findByText(/Local asset verification finished/);
 expect(JSON.parse(String(writes(fetch)[0]![1]?.body))).toEqual({});
 await user.click(screen.getByRole('button',{name:'Prepare authored examples'}));await waitFor(()=>expect(release).toBeDefined());await user.click(screen.getByRole('button',{name:'Stop waiting'}));release({body:f.preparation});
 await waitFor(()=>expect(fetch.mock.calls.find(([url])=>url===root+'/prepare')![1]?.signal?.aborted).toBe(true));
 expect(screen.queryByRole('button',{name:'Start training'})).not.toBeInTheDocument();
});
it('a ready label without an actual matching device receipt cannot start',async()=>{
 setup({[root+'/setup']:{body:{...ready,devices:ready.devices.map(d=>({...d,check:null}))}},['POST '+root+'/prepare']:{body:f.preparation}});
 const user=userEvent.setup();await user.click(await screen.findByRole('button',{name:'Prepare authored examples'}));expect(await screen.findByRole('button',{name:'Start training'})).toBeDisabled();
});
it('starts only the fixed preparation and chosen ready device',async()=>{
 const {fetch}=setup({[root+'/setup']:{body:ready},['POST '+root+'/prepare']:{body:f.preparation},['POST '+root+'/runs']:{body:run}});const user=userEvent.setup();
 await user.click(await screen.findByRole('button',{name:'Prepare authored examples'}));await user.click(await screen.findByRole('button',{name:'Start training'}));
 await waitFor(()=>expect(screen.getByTestId('location')).toHaveTextContent('run='+id));
 expect(JSON.parse(String(fetch.mock.calls.find(([url])=>url===root+'/runs')![1]?.body))).toEqual({preparation_revision:f.preparation.preparation_revision,device:'cpu'});
});
it('later measured loss has no invented coordinate',async()=>{
 const step=structuredClone(f.step_evidence);step.row.id=f.preparation.rows[3]!.id;Object.assign(step.checkpoint,{step:4,next_cursor:4,capture:null,capture_unavailable_reason:'Only step 1 owns the coordinate capture.'});
 setup({[root+'/runs/'+id]:{body:{...f.run_evidence,saved_steps:[0,1,4]}},[`${root}/runs/${id}/steps/4?revision=${f.run_evidence.revision}`]:{body:step}},`?run=${id}&step=4&mode=inspect`);
 await screen.findByText(/Only step 1 owns the coordinate capture/);expect(screen.getByText(/Native mean loss/)).toBeVisible();expect(screen.queryByRole('table',{name:'Measured update operands'})).not.toBeInTheDocument();
});
it('mixed source bytes remain separate intersections, never a single guessed role',async()=>{
 const prepared=structuredClone(f.preparation);prepared.rows[0]!.spans[0]={byte_length:2,intersections:[{role:'wrapper',source:'template',token_start:0,token_end:1,start:0,end:1},{role:'system',source:'system',token_start:1,token_end:2,start:0,end:1}]} as typeof prepared.rows[0]['spans'][0];
 setup({[root+'/setup']:{body:ready},['POST '+root+'/prepare']:{body:prepared}},'?mode=inspect&position=0');await userEvent.setup().click(await screen.findByRole('button',{name:'Prepare authored examples'}));
 await screen.findByText('wrapper · template · token bytes [0, 1) → source bytes [0, 1)');expect(screen.getByText('system · system · token bytes [1, 2) → source bytes [0, 1)')).toBeVisible();
});
it('missing exact step stays selected and help never runs a model',async()=>{
 const {fetch}=setup({},`?run=${id}&step=8&position=2&mode=inspect`);const user=userEvent.setup();
 await screen.findByText('The selected step is unavailable. Choose a saved step explicitly.');expect(screen.getByLabelText('Saved step')).toHaveValue('8');
 await user.click(screen.getByRole('button',{name:'Help with saved comparisons'}));expect(screen.getByRole('region',{name:'About saved comparisons'})).toBeVisible();expect(fetch.mock.calls.some(([url])=>String(url).includes('/steps/'))).toBe(false);expect(writes(fetch)).toHaveLength(0);
});
it('Learn keeps the actual held-back source and question accessible beside each reply',async()=>{
 setup({[`${root}/runs/${id}/comparison`]:{body:f.comparison_available}},`?run=${id}&step=1&mode=learn`);
 const original=await screen.findByRole('region',{name:'Original base'});expect(within(original).getByText('Actual source and question sent to original base')).toBeVisible();
 await userEvent.setup().click(within(original).getByText('Actual source and question sent to original base'));
 expect(original.querySelector('pre')).toBeVisible();expect(original.querySelector('pre')?.textContent).toBe(f.comparison.cases[0]!.base_input.rendered_prompt);
});
it.each(['pending','running','failed'])('saved comparison %s stays an operational state without a reply',async status=>{
 setup({[`${root}/runs/${id}/comparison`]:{body:{...f.comparison_pending,status,reason:'Evaluation record is not available.'}}},`?run=${id}&step=1`);
 await screen.findByText(`Comparison ${status}: Evaluation record is not available.`);expect(screen.queryByRole('region',{name:'Original base'})).not.toBeInTheDocument();
});
it('a changed exact-step response cannot substitute a different checkpoint',async()=>{
 setup({[`${root}/runs/${id}/steps/1?revision=${f.run_evidence.revision}`]:{body:{...f.step_evidence,checkpoint:{...f.step_evidence.checkpoint,step:4}}}},`?run=${id}&step=1&position=2&mode=inspect`);
 await screen.findByText('Saved evidence changed. Reopen it explicitly to read the current revision.');expect(screen.queryByRole('table',{name:'Measured update operands'})).not.toBeInTheDocument();expect(screen.getByLabelText('Saved step')).toHaveValue('1');
});
it('empty evidence revisions cannot turn a device label into admission',async()=>{
 const invalid=structuredClone(ready);Object.assign(invalid.devices[0]!,{evidence_revision:'',check:{...f.device_check,evidence_revision:''}});
 setup({[root+'/setup']:{body:invalid},['POST '+root+'/prepare']:{body:f.preparation}});
 await userEvent.setup().click(await screen.findByRole('button',{name:'Prepare authored examples'}));expect(await screen.findByRole('button',{name:'Start training'})).toBeDisabled();
});
it('explicit reopen reads the new revision once while keeping the chosen step and token',async()=>{
 let reads=0;const next='b'.repeat(64);
 setup({[root+'/runs/'+id]:()=>({body:{...f.run_evidence,saved_steps:[0,1],revision:reads++?next:f.run_evidence.revision}}),[`${root}/runs/${id}/steps/1?revision=${f.run_evidence.revision}`]:{status:409,body:{error:{code:'chat_revision_changed',message:'The requested revision changed.'}}},[`${root}/runs/${id}/steps/1?revision=${next}`]:{body:f.step_evidence}},`?run=${id}&step=1&position=2&mode=inspect`);
 await screen.findByText('The requested revision changed.');await userEvent.setup().click(screen.getByRole('button',{name:'Reopen current evidence'}));
 await screen.findByRole('table',{name:'Measured update operands'});expect(screen.getByLabelText('Saved step')).toHaveValue('1');expect(screen.getByText('Scored label: 42')).toBeVisible();
});
it('actual checkpoint events refresh the catalogue while the run stays running and preserve its pinned selection',async()=>{
 let published=false;
 const {fetch}=setup({[root+'/runs/'+id]:()=>({body:{...f.run_evidence,saved_steps:published?[0,1,4]:[0,1],revision:published?'b'.repeat(64):f.run_evidence.revision}})},`?run=${id}&step=1&position=2&mode=inspect`,true);
 await screen.findByRole('table',{name:'Measured update operands'});published=true;
 act(()=>eventSources[0]!.emit({type:'run.checkpoint',run_id:id,step:4}));
 await waitFor(()=>expect(within(screen.getByLabelText('Saved step')).getByRole('option',{name:'4'})).toBeInTheDocument());
 expect(screen.getByLabelText('Saved step')).toHaveValue('1');expect(screen.getByTestId('location')).toHaveTextContent('position=2');await screen.findByText(/Saved evidence changed. The requested selection is preserved/);
 expect(screen.queryByRole('table',{name:'Measured update operands'})).not.toBeInTheDocument();expect(writes(fetch)).toHaveLength(0);
 expect(fetch.mock.calls.some(([url])=>String(url).includes('/steps/4'))).toBe(false);expect(screen.getByText('Running')).toBeVisible();
});
it('comparison publication uses run.status to refresh the saved outcome even when status is unchanged',async()=>{
 let published=false;const {fetch}=setup({[`${root}/runs/${id}/comparison`]:()=>({body:published?f.comparison_available:f.comparison_pending})},`?run=${id}&step=1`,true);
 await screen.findByText(/Comparison pending/);published=true;
 act(()=>eventSources[0]!.emit({type:'run.status',run_id:id,status:'running',error:null}));
 await screen.findByRole('region',{name:'Original base'});expect(screen.getByText('Running')).toBeVisible();expect(writes(fetch)).toHaveLength(0);
});
it('keyboard stage navigation exposes inputs provenance and next consumer without changing depth or selected evidence',async()=>{
 const {fetch}=setup({},`?run=${id}&step=1&case=cedar-sensor&position=2&mode=inspect`);const user=userEvent.setup();
 await screen.findByRole('table',{name:'Measured update operands'});const stage=screen.getByRole('button',{name:'Adapter update'});stage.focus();await user.keyboard('{Enter}');
 expect(stage).toHaveAttribute('aria-pressed','true');const panel=screen.getByRole('region',{name:'Selected learning stage'});expect(within(panel).getByText(/Saved gradient, clipping and AdamW operands/)).toBeVisible();expect(within(panel).getByRole('link',{name:'Read the saved update evidence'})).toHaveAttribute('href','#chat-tuning-update');
 expect(screen.getByTestId('location')).toHaveTextContent(`run=${id}&step=1&case=cedar-sensor&position=2&mode=inspect`);await user.click(screen.getByRole('link',{name:'Explore'}));expect(stage).toHaveAttribute('aria-pressed','true');expect(screen.getByTestId('location')).toHaveTextContent(`run=${id}&step=1&case=cedar-sensor&position=2&mode=explore`);expect(writes(fetch)).toHaveLength(0);
});
it('checking a device is explicit and refreshes queue eligibility without opening a model',async()=>{
 let checked=false;const {fetch}=setup({[root+'/setup']:()=>({body:checked?ready:{...ready,devices:f.setup.devices}}),['POST '+root+'/devices/check']:()=>{checked=true;return {body:f.device_check}}});const user=userEvent.setup();
 const button=await screen.findByRole('button',{name:'Check training device'});expect(writes(fetch)).toHaveLength(0);
 await user.selectOptions(screen.getByLabelText('Training device'),'mps');await user.selectOptions(screen.getByLabelText('Training device'),'cpu');expect(writes(fetch)).toHaveLength(0);
 await user.click(button);await screen.findByText('CPU · eligible to queue');
 expect(JSON.parse(String(writes(fetch)[0]![1]?.body))).toEqual({asset_revision:f.local_verified.asset_revision,device:'cpu'});
 expect(screen.getByText(/Model and resource admission are checked again/)).toBeVisible();expect(writes(fetch)).toHaveLength(1);
});
it('device checking exposes pending cancellation and cannot publish a late response',async()=>{
 let release!:(value:{body:unknown})=>void;const {fetch}=setup({[root+'/setup']:{body:{...ready,devices:f.setup.devices}},['POST '+root+'/devices/check']:()=>new Promise(resolve=>{release=resolve;})});const user=userEvent.setup();
 await user.click(await screen.findByRole('button',{name:'Check training device'}));await screen.findByText(/Checking CPU queue eligibility/);expect(screen.getByRole('button',{name:'Check training device'})).toBeDisabled();
 await user.click(screen.getByRole('button',{name:'Stop waiting'}));release({body:f.device_check});await waitFor(()=>expect(fetch.mock.calls.find(([url])=>url===root+'/devices/check')![1]?.signal?.aborted).toBe(true));expect(screen.queryByText('CPU · eligible to queue')).not.toBeInTheDocument();
});
it.each([[409,'A device check is already running.'],[422,'This hardware is unsupported.'],[503,'The device probe failed.']])('device refusal %s keeps unavailable state with an explicit retry action',async(status,message)=>{
 setup({[root+'/setup']:{body:{...ready,devices:f.setup.devices}},['POST '+root+'/devices/check']:{status:Number(status),body:{error:{code:'device_check_refused',message}}}});
 await userEvent.setup().click(await screen.findByRole('button',{name:'Check training device'}));await screen.findByText(String(message));expect(screen.queryByText('CPU · eligible to queue')).not.toBeInTheDocument();expect(screen.getByRole('button',{name:'Check training device'})).toBeEnabled();
});
it('a lightweight check missing its distinct helper revision never enables Start',async()=>{
 const invalid=structuredClone(ready);delete (invalid.devices[0]!.check as Partial<typeof f.device_check>).probe_revision;
 setup({[root+'/setup']:{body:invalid},['POST '+root+'/prepare']:{body:f.preparation}});await userEvent.setup().click(await screen.findByRole('button',{name:'Prepare authored examples'}));expect(await screen.findByRole('button',{name:'Start training'})).toBeDisabled();
});
it('renders saved native inventory and actual checkpoint bytes in their separate scopes',async()=>{
 const observation={...nativeOpen,run_id:id,identity:f.identity,observation_revision:'c'.repeat(64),source_revision:'d'.repeat(64)};
 setup({[root+'/runs/'+id]:{body:{...f.run_evidence,saved_steps:[0,1],model_observation:observation,model_observation_unavailable_reason:null}},[`${root}/runs/${id}/steps/1?revision=${f.run_evidence.revision}`]:{body:{...f.step_evidence,checkpoint:{...f.step_evidence.checkpoint,file_bytes:16384,file_bytes_unavailable_reason:null}}}},`?run=${id}&step=1&mode=explore`);
 const inventory=await screen.findByRole('region',{name:'Observed model inventory'});expect(within(inventory).getByText('751,632,384 stored BF16 elements in 311 tensors')).toBeVisible();expect(within(inventory).getByText('596,049,920 unique live elements in 310 tensors')).toBeVisible();expect(within(inventory).getByText('112 trainable tensors · 1,146,880 elements · float32 · cpu')).toBeVisible();
 await userEvent.setup().click(within(inventory).getByText('Actual named adapter shapes'));expect(within(inventory).getByText('base_model.model.model.layers.27.self_attn.v_proj.lora_B.default.weight')).toBeVisible();expect(screen.getByText('Stored checkpoint: 16,384 bytes (safetensors).')).toBeVisible();
});
it('keeps missing native observations and saved-byte reasons visible without inferred counts',async()=>{
 setup({},`?run=${id}&step=1&mode=explore`);await screen.findByText('A native model-open observation was not recorded.');expect(screen.getByText('File size was not recorded in this evidence.')).toBeVisible();expect(screen.queryByText(/596,049,920/)).not.toBeInTheDocument();
});
it('a failed recheck cannot keep advertising an earlier successful device check',async()=>{
 setup({[root+'/setup']:{body:ready},['POST '+root+'/prepare']:{body:f.preparation},['POST '+root+'/devices/check']:{status:503,body:{error:{code:'device_probe_failed',message:'The latest probe failed.'}}}});const user=userEvent.setup();
 await user.click(await screen.findByRole('button',{name:'Prepare authored examples'}));expect(await screen.findByRole('button',{name:'Start training'})).toBeEnabled();await user.click(screen.getByRole('button',{name:'Check training device'}));await screen.findByText('The latest probe failed.');expect(screen.getByRole('button',{name:'Start training'})).toBeDisabled();expect(screen.queryByText('CPU · eligible to queue')).not.toBeInTheDocument();
});
it('a device-check response alone does not make the refreshed setup eligible',async()=>{
 setup({[root+'/setup']:{body:{...ready,devices:f.setup.devices}},['POST '+root+'/devices/check']:{body:f.device_check},['POST '+root+'/prepare']:{body:f.preparation}});const user=userEvent.setup();await user.click(await screen.findByRole('button',{name:'Check training device'}));await screen.findByText(/Device check finished/);expect(screen.queryByText('CPU · eligible to queue')).not.toBeInTheDocument();
 await user.click(screen.getByRole('button',{name:'Prepare authored examples'}));expect(await screen.findByRole('button',{name:'Start training'})).toBeDisabled();
});
it('wrong-device check and mismatched native observation identities are refused',async()=>{
 setup({[root+'/setup']:{body:ready},['POST '+root+'/devices/check']:{body:{...f.device_check,device:'mps',observed_device:'mps'}},[root+'/runs/'+id]:{body:{...f.run_evidence,model_observation:{...nativeOpen,run_id:'111111111111',identity:f.identity},model_observation_unavailable_reason:null}}},`?run=${id}&step=1&mode=explore`);
 await screen.findByText(/Saved evidence changed. Reopen it explicitly/);await userEvent.setup().click(screen.getByRole('button',{name:'Check training device'}));await screen.findByText('The device check did not match this selection. Refresh local readiness and check again.');expect(screen.queryByText(/596,049,920/)).not.toBeInTheDocument();
});
it('opens in plain words and shows which parts of the authored example are scored',async()=>{
 setup();await screen.findByRole('heading',{name:'Fine-tune a chat model'});
 const intro=screen.getByRole('region',{name:'This lesson in plain words'});
 expect(intro).toHaveTextContent('1,146,880 numbers in all');
 expect(within(intro).getByRole('link',{name:'Fine-tuning'})).toHaveAttribute('href','/guides/glossary#fine-tuning');
 expect(within(intro).getByRole('link',{name:'adapter (LoRA)'})).toHaveAttribute('href','/guides/glossary#lora-low-rank-adaptation');
 expect(within(intro).getByRole('link',{name:'frozen'})).toHaveAttribute('href','/guides/glossary#frozen-weights');
 const parts=within(await screen.findByRole('list',{name:'Which parts of this example are scored'})).getAllByRole('listitem');
 expect(parts.map(part=>part.textContent)).toEqual([
  expect.stringContaining('Not scored'),expect.stringContaining('Not scored'),expect.stringContaining('Not scored'),
  expect.stringContaining(`“${f.setup.fixture.rows[0]!.reference}” and the end marker`)]);
 expect(parts[3]).toHaveTextContent('Scored: each token is a target');
});
it('does not report the training tools as unavailable before the model files are ready',async()=>{
 setup();await screen.findByRole('button',{name:'Prepare authored examples'});
 expect(f.setup.assets.status).not.toBe('ready');
 expect(screen.getByText(/Training tools: not checked until the model files are ready\./)).toBeVisible();
});
it('the stage panel speaks to a learner and keeps where the numbers come from for Inspect',async()=>{
 setup();const user=userEvent.setup();
 const stage=await screen.findByRole('button',{name:'Adapter update'});await user.click(stage);
 const panel=screen.getByRole('region',{name:'Selected learning stage'});
 expect(within(panel).getByText('What goes in')).toBeVisible();
 expect(within(panel).getByText('What happens')).toBeVisible();
 expect(within(panel).getByText('What comes next')).toBeVisible();
 expect(panel).toHaveTextContent(/frozen/);
 expect(within(panel).queryByText('Where the numbers come from')).not.toBeInTheDocument();
 expect(within(panel).getByText(/Inspect shows where each number comes from/)).toBeVisible();
 await user.click(screen.getByRole('link',{name:'Inspect'}));
 expect(within(panel).getByText('Where the numbers come from')).toBeVisible();
 expect(within(panel).getByText(/Saved gradient, clipping and AdamW operands/)).toBeVisible();
});
it('says the answer-targets stage takes the tokens of one joined example',async()=>{
 setup();const user=userEvent.setup();
 await user.click(await screen.findByRole('button',{name:'Answer targets'}));
 expect(screen.getByRole('region',{name:'Selected learning stage'})).toHaveTextContent('The tokens of one joined example.');
});
it('says before Stop that it saves the completed updates after the latest save',async()=>{
 setup({['/api/runs/'+id]:{body:{...run,step:3}}},`?run=${id}&step=1`);
 expect(await screen.findByText('Completed step 3. The latest save is step 1. Stop lets the update in progress finish, then saves the step it has reached, so no completed update is lost. The recipe saves at steps 0, 1, 4, 8 and 12, and Stop adds a save where it stops.')).toBeVisible();
});
it('says Stop loses nothing when the latest save is the completed step',async()=>{
 setup({},`?run=${id}&step=1`);
 expect(await screen.findByText('Completed step 1. The latest save is step 1, so stopping now loses no updates. The recipe saves at steps 0, 1, 4, 8 and 12, and Stop adds a save where it stops.')).toBeVisible();
});
it('before the first save says only that no update has been made, since the step 0 save may still be published after Stop',async()=>{
 setup({['/api/runs/'+id]:{body:{...run,step:0,checkpoints:[]}},[root+'/runs/'+id]:{body:{...f.run_evidence,saved_steps:[]}}},`?run=${id}`);
 expect(await screen.findByText('Completed step 0. No save is published yet and no update has been made, so stopping now loses no training. The recipe saves at steps 0, 1, 4, 8 and 12, and Stop adds a save where it stops.')).toBeVisible();
});
it('says nothing about saves before Stop while the saves cannot be read, rather than claiming any',async()=>{
 setup({[root+'/runs/'+id]:{status:500,body:{code:'internal',message:'Saved evidence could not be read.'}},['/api/runs/'+id]:{body:{...run,step:3}}},`?run=${id}`);
 expect(await screen.findByRole('button',{name:'Stop'})).toBeVisible();
 expect(screen.queryByText(/No save is published yet/)).toBeNull();
 expect(screen.queryByText(/The latest save is/)).toBeNull();
});
const stopSaved={...f.step_evidence,checkpoint:{...f.step_evidence.checkpoint,step:6,next_cursor:6,capture:null,capture_unavailable_reason:'The selected step has no nominated coordinate capture.'}};
function stoppedAtSix(search=`?run=${id}&step=6`){
 return setup({['/api/runs/'+id]:{body:{...run,status:'stopped',step:6,checkpoints:[0,1,4,6]}},
  [root+'/runs/'+id]:{body:{...f.run_evidence,saved_steps:[0,1,4,6]}},
  [`${root}/runs/${id}/steps/6?revision=${f.run_evidence.revision}`]:{body:stopSaved}},search);
}
it('labels a save made at Stop and says the stopped run is not the recipe result',async()=>{
 const {fetch}=stoppedAtSix();
 expect(await screen.findByText('The latest save is step 6, saved when Stop was pressed. This is not the recipe’s result: the held-back comparison runs only after all 12 updates. Continue from latest save carries on from step 6.')).toBeVisible();
 expect(screen.getByRole('option',{name:'6 · saved at Stop'})).toBeInTheDocument();
 expect(screen.getByRole('option',{name:'4'})).toBeInTheDocument();
 expect(await screen.findByText('Step 6 was saved when Stop was pressed; the recipe’s schedule has no save here.')).toBeVisible();
 expect(screen.getByRole('button',{name:'Continue from latest save'})).toBeVisible();
 expectEveryControlExplained();
 expect(writes(fetch)).toHaveLength(0);
});
it('does not offer to export a save made at Stop',async()=>{
 const {fetch}=stoppedAtSix();
 expect(await screen.findByText('Only the recipe’s scheduled saves (steps 0, 1, 4, 8 and 12) can be exported. Step 6 was saved at Stop: continue the run to reach step 8.')).toBeVisible();
 expect(fetch.mock.calls.some(([url])=>String(url).includes('/export'))).toBe(false);
});
it('points a save made at Stop to the scheduled save after it when that save exists, not to Continue',async()=>{
 setup({['/api/runs/'+id]:{body:{...run,status:'stopped',step:10,checkpoints:[0,1,4,6,8,10]}},
  [root+'/runs/'+id]:{body:{...f.run_evidence,saved_steps:[0,1,4,6,8,10]}},
  [`${root}/runs/${id}/steps/6?revision=${f.run_evidence.revision}`]:{body:stopSaved}},`?run=${id}&step=6`);
 expect(await screen.findByText('Only the recipe’s scheduled saves (steps 0, 1, 4, 8 and 12) can be exported. Step 6 was saved at Stop; the scheduled save after it, step 8, can be chosen above.')).toBeVisible();
 expect(screen.queryByText(/continue the run to reach step 8/)).toBeNull();
});
it('chooses a save made at Stop by keyboard',async()=>{
 stoppedAtSix(`?run=${id}`);const user=userEvent.setup();
 const select=await screen.findByRole('combobox',{name:'Saved step'});
 select.focus();await user.selectOptions(select,'6');
 expect(await screen.findByText('Step 6 was saved when Stop was pressed; the recipe’s schedule has no save here.')).toBeVisible();
});

it('on Linux, as in the Docker image, says the lesson cannot run here and turns the model download off (lab-9bu)',async()=>{
 const {fetch}=setup({'/api/system':{body:{device:'cpu',devices:['cpu'],torch_version:'2.15.0',threads:4,operating_system:'Linux',container:true}}});
 expect(await screen.findByRole('heading',{name:'Not available on this computer'})).toBeVisible();
 expect(screen.getByText(/running on Linux, inside a Docker container\. Chat-model fine-tuning runs only on macOS/)).toBeVisible();
 expect(screen.getByRole('checkbox',{name:'Allow this fixed model download'})).toBeDisabled();
 expect(screen.getByRole('button',{name:'Download the training model'})).toBeDisabled();
 expect(screen.getByRole('button',{name:'Use a verified local copy'})).toBeDisabled();
 expect(writes(fetch)).toHaveLength(0);
});
