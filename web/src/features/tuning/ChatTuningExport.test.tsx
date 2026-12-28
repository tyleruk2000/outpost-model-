import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, it, vi } from 'vitest';
import { renderWithApp } from '../../test/render';
import { expectEveryControlExplained } from '../../test/explained';
import { expectGlossaryAtFirstUseSoon } from '../../test/glossaryFirstUse';
import { fakeFetch, type Routes } from '../../test/fakes';
import { ChatTuningExport } from './ChatTuningExport';
import real from './exportStatus.test.json';

// The status the server returned for the real export of run 477ead963295, step 12, on
// 6 December 2026 (paths shortened). Nothing here runs Ollama or reads a model.
const id = '477ead963295';
const path = `/api/chat-tuning/runs/${id}/steps/12/export`;
const plan = {name:real.ollama.name, exists:false, host:'127.0.0.1:11434', gguf:'/x/merged-f16.gguf', bytes:1198182240,
 sha256:real.convert.files['merged-f16.gguf'].sha256, remove:'ollama rm '+real.ollama.name, modelfile:'FROM ../gguf/merged-f16.gguf\n'};
const absent = {...real, verified:false, merge:{state:'absent'}, convert:{state:'absent'}, reference:{state:'absent'}, ollama_check:{state:'absent'},
 tools:{...real.tools, state:'missing', reason:'No llama.cpp checkout in this folder.', reference:false}};

function show(routes:Routes) {
 const fetch = fakeFetch(routes);
 renderWithApp(<ChatTuningExport runId={id} step={12}/>);
 return {fetch, writes:()=>fetch.mock.calls.filter(([,init])=>init?.method==='POST').map(([url])=>url)};
}
beforeEach(()=>{vi.restoreAllMocks();});

it('draws the three steps with the measured sizes and checks, and runs nothing', async()=>{
 const {writes} = show({[path]:{body:real}});
 expect(await screen.findByText(/Verified for Ollama\./)).toBeVisible();
 const steps = screen.getByRole('list', {name:'The three export steps'});
 expect(within(steps).getAllByRole('listitem').filter(li=>li.parentElement===steps)).toHaveLength(3);
 expect(screen.getByText('merged-fp32')).toBeVisible();
 expect(screen.getAllByText(/2,384,234,968 bytes/)).toHaveLength(2);
 expect(screen.getAllByText(/1,198,182,240 bytes · 16 of 16 checks passed/)).toHaveLength(2);
 expect(screen.getByText(/0\.021484375 \+ 2 × \(-0\.000254835\) = 0\.020974705/)).toBeVisible();
 expect(screen.getByText(/12 of 12 replies identical/)).toBeVisible();
 expect(screen.getByText(/45 positions in PyTorch and 45 in llama.cpp, 45 of them the same positions/)).toBeVisible();
 expect(screen.getByRole('button', {name:'Preview import'})).toBeEnabled();
 expect(screen.queryByRole('button', {name:'Import into Ollama'})).toBeNull();
 expectEveryControlExplained();
 await expectGlossaryAtFirstUseSoon(document.body);
 for (const [name, anchor] of [['GGUF','gguf'],['adapters','lora-low-rank-adaptation'],['merged adapter','merged-adapter-folded-adapter'],['FP32','fp32-float32'],['F16','f16-float16-half-precision'],['Modelfile','modelfile']])
  expect(screen.getByRole('link', {name})).toHaveAttribute('href', '/guides/glossary#'+anchor);
 expect(screen.getByRole('link', {name:'Storage'})).toHaveAttribute('href', '/storage');
 expect(screen.getByRole('link', {name:'Train, Run elsewhere'})).toHaveAttribute('href', '/train/run-elsewhere');
 expect(screen.getByText(/Workers AI does not offer Qwen3-0.6B, so it cannot apply an adapter trained on it/)).toBeVisible();
 expect(screen.getByRole('link', {name:'Read the guide to running an adapter elsewhere'})).toHaveAttribute('href', '/guides/run-an-adapter-elsewhere');
 expect(writes()).toEqual([]);
});

it('previews, then imports only on the second press, with the remove command shown', async()=>{
 const user = userEvent.setup();
 const {fetch, writes} = show({[path]:{body:real}, ['POST '+path+'/ollama-preview']:{body:plan},
  ['POST '+path+'/ollama-import']:{body:{name:plan.name, sha256:plan.sha256, bytes:plan.bytes, seconds:2.4, host:plan.host, imported_at:'2026-12-06T19:15:20Z', remove:plan.remove}}});
 await user.click(await screen.findByRole('button', {name:'Preview import'}));
 const preview = await screen.findByRole('region', {name:'Import preview'});
 expect(within(preview).getByText(plan.name)).toBeVisible();
 expect(within(preview).getByText(/1,198,182,240 bytes \(copied into your Ollama store\)/)).toBeVisible();
 expect(within(preview).getAllByText(plan.remove).length).toBeGreaterThan(0);
 expect(writes()).toEqual([path+'/ollama-preview']);
 expectEveryControlExplained();
 await expectGlossaryAtFirstUseSoon(document.body);
 await user.click(within(preview).getByRole('button', {name:'Import into Ollama'}));
 expect(await screen.findByText(/Imported as/)).toBeVisible();
 expect(screen.getByText(/Neither deleting this export on Storage nor resetting the lab’s data removes it/)).toBeVisible();
 expect(writes()).toEqual([path+'/ollama-preview', path+'/ollama-import']);
 const body = JSON.parse(String(fetch.mock.calls.find(([url])=>url===path+'/ollama-import')![1]!.body));
 expect(body).toEqual({name:plan.name, sha256:plan.sha256});
});

it('refuses to import over an existing model', async()=>{
 const user = userEvent.setup();
 const {writes} = show({[path]:{body:real}, ['POST '+path+'/ollama-preview']:{body:{...plan, exists:true}}});
 await user.click(await screen.findByRole('button', {name:'Preview import'}));
 expect(await screen.findByRole('alert')).toHaveTextContent('The lab never replaces a model');
 expect(screen.getByRole('button', {name:'Import into Ollama'})).toBeDisabled();
 expect(writes()).toEqual([path+'/ollama-preview']);
});

it('says exactly what to run when nothing is done and the tools are missing', async()=>{
 show({[path]:{body:absent}});
 expect(await screen.findByText('The converter is not on this computer.')).toBeVisible();
 expect(screen.getByText(real.commands.tools)).toBeVisible();
 expect(screen.getByText(real.commands.merge)).toBeVisible();
 expect(screen.getByText(/Not verified for Ollama\./)).toBeVisible();
 expect(screen.getByRole('button', {name:'Preview import'})).toBeDisabled();
 await expectGlossaryAtFirstUseSoon(document.body);
});

it('shows a failed check as failed, not as done', async()=>{
 show({[path]:{body:{...real, verified:false, reference:{state:'invalid', reason:'The reference check failed or was made on other files.'}}}});
 expect(await screen.findByText('The reference check failed or was made on other files.', {exact:false})).toBeVisible();
 expect(screen.getAllByText('Failed its check').length).toBeGreaterThan(0);
 expect(screen.getByRole('button', {name:'Preview import'})).toBeDisabled();
});

it('shows a read error with a retry and Ollama missing plainly', async()=>{
 show({[path]:{status:500, body:{error:{code:'x', message:'Could not read the export.', hint:null}}}});
 expect(await screen.findByText('Could not read the export.')).toBeVisible();
 expect(screen.getByRole('button', {name:'Try again'})).toBeVisible();
});

it('says when Ollama is not installed instead of offering import', async()=>{
 show({[path]:{body:{...real, ollama:{...real.ollama, available:false}}}});
 expect(await screen.findByText(/Ollama is not installed on this computer/)).toBeVisible();
 expect(screen.queryByRole('button', {name:'Preview import'})).toBeNull();
});

const ready = {available:true, reason:null};
const actions = {merge:ready, convert:{available:false, reason:'Merge first.'}, reference:{available:false, reason:'Convert first.'}};

it('starts Merge from the page, shows its progress and stops it', async()=>{
 const user = userEvent.setup();
 const job = {id:'f'.repeat(32), action:'merge', state:'running', stage:'running', seconds:3.5, output_bytes:1048576, error:null, stop_requested:false};
 const {writes} = show({[path]:{body:{...absent, actions, job:null}}, ['POST '+path+'/steps/merge']:{body:job},
  ['POST /api/chat-tuning/export-jobs/'+job.id+'/stop']:{body:{...job, state:'stopping', stop_requested:true}}});
 await user.click(await screen.findByRole('button', {name:'Merge'}));
 expect(writes()).toEqual([path+'/steps/merge']);
 expect(screen.getByText(/The app cannot run this step here now: Merge first\./)).toBeVisible();
 expectEveryControlExplained();
 await expectGlossaryAtFirstUseSoon(document.body);
});

it('shows a running step with its seconds and bytes and offers Stop', async()=>{
 const user = userEvent.setup();
 const job = {id:'f'.repeat(32), action:'merge', state:'running', stage:'running', seconds:3.5, output_bytes:1048576, error:null, stop_requested:false};
 const {writes} = show({[path]:{body:{...absent, actions, job}},
  ['POST /api/chat-tuning/export-jobs/'+job.id+'/stop']:{body:{...job, state:'stopping', stop_requested:true}}});
 expect(await screen.findByText(/3\.5 s · 1,048,576 bytes written so far/)).toBeVisible();
 expect(screen.queryByRole('button', {name:'Merge'})).toBeNull();
 await user.click(screen.getByRole('button', {name:'Stop'}));
 expect(writes()).toEqual(['/api/chat-tuning/export-jobs/'+job.id+'/stop']);
 expectEveryControlExplained();
});

it('says why a step failed and that nothing it wrote was kept', async()=>{
 const job = {id:'f'.repeat(32), action:'convert', state:'failed', stage:'running', seconds:9, output_bytes:0, stop_requested:false,
  error:{code:'chat_export_child', message:'The step stopped: the child stopped with exit status 4', hint:'Nothing it wrote was kept.'}};
 show({[path]:{body:{...real, convert:{state:'absent'}, reference:{state:'absent'}, verified:false, actions:{...actions, merge:{available:false, reason:'Done. Delete this export on Storage to merge again.'}, convert:ready}, job}}});
 expect(await screen.findByText(/Failed · The step stopped: the child stopped with exit status 4/)).toBeVisible();
 expect(screen.getByRole('button', {name:'Convert to GGUF'})).toBeEnabled();
 expect(screen.queryByText(/Done\. Delete this export/)).toBeNull();
});

it('reads an own-examples save from its own address', async()=>{
 const own = '12345678-1234-4234-8234-123456789abc';
 const ownPath = `/api/fine-tuning/qwen/training/${own}/steps/12/export`;
 fakeFetch({[ownPath]:{body:{...absent, actions, job:null}}});
 renderWithApp(<ChatTuningExport runId={own} step={12} source='own'/>);
 expect(await screen.findByRole('heading', {name:'Export save 12 to Ollama'})).toBeVisible();
 expect(await screen.findByRole('button', {name:'Merge'})).toBeEnabled();
 expect(screen.getByText(/Own-examples exports/)).toBeVisible();
});
