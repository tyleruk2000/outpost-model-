import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, it, vi } from "vitest";
import { Route, Routes } from "react-router";
import { renderWithApp } from "../../test/render";
import { fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { TrainScreen } from "../train/TrainScreen";
import { nativeFixture as f } from "./nativeFixtures";
import { expectEveryControlExplained } from "../../test/explained";
const P = 'POST /api/fine-tuning/native/preview';
const S = 'POST /api/fine-tuning/native/runs';
const parent = { ...f.start_response, id:f.preview_request.run_id, config:{}, checkpoints:[1], snapshots:[] };
const dataset = { id:f.preview_request.dataset_id,name:'New notes',status:'ready',private:false };
function setup(extra:FakeRoutes={}, path=`/train/fine-tune?run=${parent.id}&step=1&format=checkpoint&dataset=${dataset.id}`) {
 const fetch=fakeFetch({ '/api/runs?read_only=true':{body:[parent]}, '/api/datasets':{body:[dataset,{...dataset,id:'aaaaaaaaaaaa',name:'Other notes'}]},
 [`POST /api/runs/${parent.id}/model-state`]:{body:{...f.preview_response.source,format:'checkpoint'}},
 [P]:{body:{...f.preview_response,source:{...f.preview_response.source,format:'checkpoint'}}}, [S]:{body:f.start_response}, ...extra });
 renderWithApp(<Routes><Route path='/train/*' element={<TrainScreen/>}/></Routes>,{path}); return fetch;
}
beforeEach(()=>vi.restoreAllMocks());
it('entry and selection are passive; Preview pins the verified source and Start uses that preparation',async()=>{
 const fetch=setup(); const user=userEvent.setup();
 await screen.findByRole('button',{name:'Preview new text'});
 expect(fetch.mock.calls.filter(([,init])=>init?.method==='POST')).toHaveLength(0);
 await user.click(screen.getByRole('button',{name:'Preview new text'}));
 await screen.findByRole('table',{name:'Training input and next tokens'});
 expect(screen.getByText(/22 unknown/)).toBeVisible();
 expectEveryControlExplained();
 await user.click(screen.getByRole('button',{name:'Start new learning run'}));
 await waitFor(()=>expect(fetch.mock.calls.some(([url])=>url==='/api/fine-tuning/native/runs')).toBe(true));
 const body=JSON.parse(String(fetch.mock.calls.find(([url])=>url==='/api/fine-tuning/native/runs')![1]!.body));
 expect(body).toMatchObject({preparation_id:f.preview_response.preparation_id,expected_revision:f.preview_response.source.revision,step:1,format:'checkpoint',confirm_private:false});
});
it('dataset changes discard preparation and cannot reuse it after switching back',async()=>{
 setup();const user=userEvent.setup();await user.click(await screen.findByRole('button',{name:'Preview new text'}));
 await screen.findByRole('button',{name:'Start new learning run'});
 await user.selectOptions(screen.getByLabelText('New dataset'),'aaaaaaaaaaaa');
 expect(screen.queryByRole('button',{name:'Start new learning run'})).not.toBeInTheDocument();
 await user.selectOptions(screen.getByLabelText('New dataset'),dataset.id);
 expect(screen.queryByRole('button',{name:'Start new learning run'})).not.toBeInTheDocument();
});
it('private access is separate for Preview and Start and reset on selection',async()=>{
 setup({'/api/datasets':{body:[{...dataset,private:true},{...dataset,id:'aaaaaaaaaaaa',name:'Other notes',private:true}]},[P]:{body:{...f.preview_response,privacy:{parent_private:false,dataset_private:true,private:true},source:{...f.preview_response.source,format:'checkpoint'}}}});
 const user=userEvent.setup();const preview=await screen.findByRole('button',{name:'Preview new text'});expect(preview).toBeDisabled();
 await user.click(screen.getByLabelText('Allow private text for this preview'));await user.click(preview);
 const start=await screen.findByRole('button',{name:'Start new learning run'});expect(start).toBeDisabled();
 await user.click(screen.getByLabelText('Allow private sources for this new run'));expect(start).toBeEnabled();
 expectEveryControlExplained();
 await user.selectOptions(screen.getByLabelText('New dataset'),'aaaaaaaaaaaa');
 expect(screen.getByLabelText('Allow private text for this preview')).not.toBeChecked();
});
it.each(['','1.2','0','1001','Infinity'])('rejects invalid update count %s before Start',async value=>{
 const fetch=setup();const user=userEvent.setup();await user.click(await screen.findByRole('button',{name:'Preview new text'}));await screen.findByRole('button',{name:'Start new learning run'});
 fireEvent.change(screen.getByLabelText('Updates'),{target:{value}});
 expect(screen.getByRole('button',{name:'Start new learning run'})).toBeDisabled();
 expect(fetch.mock.calls.some(([url])=>url==='/api/fine-tuning/native/runs')).toBe(false);
});
it('missing explicit step stays unavailable instead of falling back',async()=>{
 const fetch=setup({},`/train/fine-tune?run=${parent.id}&step=99&format=checkpoint&dataset=${dataset.id}`);
 expect(await screen.findByRole('button',{name:'Preview new text'})).toBeDisabled();
 expect(screen.getByLabelText('Saved step')).toHaveValue('99');
 expect(fetch.mock.calls.filter(([,init])=>init?.method==='POST')).toHaveLength(0);
});
it('unsupported model is unavailable',async()=>{
 setup({'/api/runs?read_only=true':{body:[{...parent,kind:'embedding'}]}});
 expect(await screen.findByRole('button',{name:'Preview new text'})).toBeDisabled();
 expect(screen.getByText(/Only saved lab GPT/)).toBeVisible();
});
it('stale Start discards preparation, keeps choices and requires Preview again',async()=>{
 setup({[S]:{status:409,body:{error:{code:'native_preparation_changed',message:'The prepared source has changed. Preview again.'}}}});
 const user=userEvent.setup();await user.click(await screen.findByRole('button',{name:'Preview new text'}));await user.click(await screen.findByRole('button',{name:'Start new learning run'}));
 await screen.findByText('The prepared source has changed. Preview again.');
 expect(screen.queryByRole('button',{name:'Start new learning run'})).not.toBeInTheDocument();
 expect(screen.getByLabelText('New dataset')).toHaveValue(dataset.id);
});
it('reopened child is passive and explicitly verifies child zero and its later save for matched scoring',async()=>{
 const calls:number[]=[];
 const child={...f.start_response,status:'finished',step:4,checkpoints:[0,4]};
 const fetch=setup({'/api/runs?read_only=true':{body:[parent,child]},
 [`POST /api/runs/${child.id}/model-state`]:init=>{const b=JSON.parse(String(init?.body));calls.push(b.step);return {body:{...f.preview_response.source,run_id:child.id,step:b.step,format:'checkpoint'}};}},`/train/fine-tune?child=${child.id}`);
 const user=userEvent.setup();await screen.findByRole('button',{name:'Verify before and after'});
 expect(fetch.mock.calls.filter(([,init])=>init?.method==='POST')).toHaveLength(0);
 await user.click(screen.getByRole('button',{name:'Verify before and after'}));
 await screen.findByRole('button',{name:'Score the matched validation prefix'});
 expectEveryControlExplained();
 expect(calls).toEqual([0,4]);
 expect(fetch.mock.calls.some(([url])=>String(url).includes('score-matched'))).toBe(false);
});
it('an unavailable measured preparation shows its reason without offering Start',async()=>{
 setup({[P]:{body:{...f.preview_response,available:false,preparation_id:null,unavailable:[{code:'native_too_few_known_targets',message:'Not enough known targets.',hint:'Choose more recognisable text.'}]}}});
 await userEvent.setup().click(await screen.findByRole('button',{name:'Preview new text'}));
 await screen.findByText(/Not enough known targets/,{selector:'p'});expect(screen.queryByRole('button',{name:'Start new learning run'})).not.toBeInTheDocument();
});
it('the parent\'s own text is refused with the steps to make a second dataset',async()=>{
 setup({[P]:{body:{...f.preview_response,available:false,preparation_id:null,unavailable:[{code:'native_same_data',message:'The selected dataset has the parent\'s recorded split text.',hint:'Choose a different dataset for fine-tuning.'}]}}});
 await userEvent.setup().click(await screen.findByRole('button',{name:'Preview new text'}));
 const reason=await screen.findByText(/recorded split text/,{selector:'p'});
 expect(reason).toHaveTextContent(/press New dataset, choose Paste text/);
 expect(within(reason).getByRole('link',{name:'Datasets'})).toHaveAttribute('href','/datasets');
});
it('late Preview responses cannot publish after switching dataset',async()=>{
 let release!:(value:{body:unknown})=>void;const fetch=setup({[P]:()=>new Promise(resolve=>{release=resolve;})});const user=userEvent.setup();
 await user.click(await screen.findByRole('button',{name:'Preview new text'}));await waitFor(()=>expect(release).toBeDefined());
 await user.selectOptions(screen.getByLabelText('New dataset'),'aaaaaaaaaaaa');release({body:f.preview_response});
 await waitFor(()=>expect(fetch.mock.calls.find(([url])=>url==='/api/fine-tuning/native/preview')![1]?.signal?.aborted).toBe(true));
 expect(screen.queryByRole('button',{name:'Start new learning run'})).not.toBeInTheDocument();
});
it('a private refusal asks for deliberate consent before retrying',async()=>{
 setup({[P]:{status:403,body:{error:{code:'private_training_data',message:'This source now uses private text.'}}}});
 await userEvent.setup().click(await screen.findByRole('button',{name:'Preview new text'}));await screen.findByText('This source now uses private text.');
 expect(screen.getByRole('button',{name:'Preview new text'})).toBeDisabled();expect(screen.getByLabelText('Allow private text for this preview')).not.toBeChecked();
});
it('a pinned snapshot remains selectable when a full save shares its step',async()=>{
 const fetch=setup({'/api/runs?read_only=true':{body:[{...parent,snapshots:[1]}]},[`POST /api/runs/${parent.id}/model-state`]:{body:f.preview_response.source}},`/train/fine-tune?run=${parent.id}&step=1&format=snapshot&dataset=${dataset.id}`);
 const button=await screen.findByRole('button',{name:'Preview new text'});expect(button).toBeEnabled();await userEvent.setup().click(button);
 await screen.findByRole('button',{name:'Start new learning run'});expect(JSON.parse(String(fetch.mock.calls.find(([url])=>url===`/api/runs/${parent.id}/model-state`)![1]?.body)).format).toBe('snapshot');
});
it.each([['Learning rate',''],['Learning rate','0'],['Learning rate','0.02'],['Seed','-1'],['Seed','0.5'],['Seed','2147483648']])('rejects invalid %s = %s',async(label,value)=>{
 setup();const user=userEvent.setup();await user.click(await screen.findByRole('button',{name:'Preview new text'}));await screen.findByRole('button',{name:'Start new learning run'});
 fireEvent.change(screen.getByLabelText(label),{target:{value}});expect(screen.getByRole('button',{name:'Start new learning run'})).toBeDisabled();
});
it('a source change discards prepared inputs and keeps the new selection',async()=>{
 setup({'/api/runs?read_only=true':{body:[parent,{...parent,id:'bbbbbbbbbbbb'}]}});const user=userEvent.setup();await user.click(await screen.findByRole('button',{name:'Preview new text'}));await screen.findByRole('button',{name:'Start new learning run'});
 await user.selectOptions(screen.getByLabelText('Parent run'),'bbbbbbbbbbbb');expect(screen.queryByRole('button',{name:'Start new learning run'})).not.toBeInTheDocument();expect(screen.getByLabelText('Parent run')).toHaveValue('bbbbbbbbbbbb');expect(screen.getByRole('button',{name:'Preview new text'})).toBeDisabled();
});
it('catalogue failure offers a read-only retry',async()=>{
 const fetch=setup({'/api/runs?read_only=true':{status:503,body:{error:{code:'unavailable',message:'Catalogue unavailable'}}}});await screen.findByText('Catalogue unavailable');expect(fetch.mock.calls.filter(([,init])=>init?.method==='POST')).toHaveLength(0);
});
it('empty catalogues explain the missing model and text',async()=>{
 setup({'/api/runs?read_only=true':{body:[]},'/api/datasets':{body:[]}});await screen.findByText('No saved model yet');expect(screen.getByText('No new text yet')).toBeVisible();expect(screen.getByRole('button',{name:'Preview new text'})).toBeDisabled();
});
it('consumes the private Preview acknowledgement without authorising a second preview or Start',async()=>{
 setup({'/api/datasets':{body:[{...dataset,private:true}]},[P]:{body:{...f.preview_response,privacy:{parent_private:false,dataset_private:true,private:true}}}});
 const user=userEvent.setup();await user.click(await screen.findByLabelText('Allow private text for this preview'));await user.click(screen.getByRole('button',{name:'Preview new text'}));
 await screen.findByRole('button',{name:'Start new learning run'});expect(screen.getByLabelText('Allow private text for this preview')).not.toBeChecked();expect(screen.getByRole('button',{name:'Preview new text'})).toBeDisabled();expect(screen.getByRole('button',{name:'Start new learning run'})).toBeDisabled();
});
it('opens with what fine-tuning is, keeps the Train tabs and shows the selection in the steps',async()=>{
 setup();
 await screen.findByRole('button',{name:'Preview new text'});
 expect(screen.getByText(/means training a model that has already learnt something/)).toBeVisible();
 expect(screen.getByRole('link',{name:'Fine-tuning'})).toHaveAttribute('href','/guides/glossary#fine-tuning');
 expect(screen.getByRole('navigation',{name:'Train'})).toBeVisible();
 const steps=screen.getByRole('list',{name:'What this page does with your choices'});
 expect(steps).toHaveTextContent(`run (${parent.id.slice(0,6)}), step 1`);
 expect(steps).toHaveTextContent('New notes, cut into tokens by the parent’s own dictionary');
});
it('explains the unknown tokens with the preview’s own numbers',async()=>{
 setup();const user=userEvent.setup();
 await user.click(await screen.findByRole('button',{name:'Preview new text'}));
 const note=await screen.findByTestId('native-unknown');
 expect(note).toHaveTextContent('22 of 225 training tokens (9.8%) are not in the parent’s dictionary.');
 expect(note).toHaveTextContent('it can never write the missing tokens');
 expect(screen.getByText(/The dictionary and its IDs stay fixed\./)).toHaveTextContent('Unknown tokens remain in both inputs and targets.');
});
it('the empty state links to Train when there is no saved model',async()=>{
 fakeFetch({'/api/runs?read_only=true':{body:[]},'/api/datasets':{body:[]}});
 renderWithApp(<Routes><Route path='/train/*' element={<TrainScreen/>}/></Routes>,{path:'/train/fine-tune'});
 expect(await screen.findByText('No saved model yet')).toBeVisible();
 expect(screen.getByRole('link',{name:'Train a model'})).toHaveAttribute('href','/train');
});
it('lists parent runs by what they trained on and their steps, and leaves encoder runs out',async()=>{
 const named={...parent,step:120,total_steps:120,config:{trained_on:{dataset_name:'Review hen story'}}};
 const partway={...parent,id:'cccccccccccc',step:40,total_steps:1200,config:{trained_on:{dataset_name:'Practice lines'}}};
 const encoder={...parent,id:'eeeeeeeeeeee',kind:'embedding',config:{}};
 setup({'/api/runs?read_only=true':{body:[named,partway,encoder]}},'/train/fine-tune');
 const select=await screen.findByLabelText('Parent run');
 const options=[...select.querySelectorAll('option')].map(o=>o.textContent);
 expect(options).toEqual(['Choose a saved run',`Review hen story · 120 steps · ${parent.id.slice(0,6)}`,'Practice lines · step 40 of 1,200 · cccccc']);
});
it('a parent run with no recorded text is not named after its guided experiment as if that were the text',async()=>{
 const tagged={...parent,step:5,total_steps:5,config:{},experiment:{id:'x',name:'Wider model',role:'baseline' as const}};
 setup({'/api/runs?read_only=true':{body:[tagged]}},'/train/fine-tune');
 const select=await screen.findByLabelText('Parent run');
 expect([...select.querySelectorAll('option')].map(o=>o.textContent)).toContain(`Guided experiment Wider model · 5 steps · ${parent.id.slice(0,6)}`);
});
it('an empty catalogue of GPT runs shows the empty state even when encoder runs exist',async()=>{
 setup({'/api/runs?read_only=true':{body:[{...parent,kind:'embedding'}]}},'/train/fine-tune');
 expect(await screen.findByText('No saved model yet')).toBeVisible();
});
it('states the fine-tuning recipe beside the settings: no warm-up, cosine to a tenth, capped batch, parent decay and clipping',async()=>{
 setup(); const user=userEvent.setup();
 await user.click(await screen.findByRole('button',{name:'Preview new text'}));
 await screen.findByRole('table',{name:'Training input and next tokens'});
 expect(screen.getByText(/^The recipe has no warm-up: the first update uses almost the full learning rate/)).toHaveTextContent(
  `The recipe has no warm-up: the first update uses almost the full learning rate, which then falls smoothly, fastest in the middle, to a tenth of it at the last update (a cosine schedule). Each batch holds ${f.preview_response.recipe.batch_size} windows: the parent run's batch size, capped at 8. Weight decay and gradient clipping are the parent run's own settings.`);
});
it('with nothing in the address, preselects the newest saved model, its latest save and a different ready dataset',async()=>{
 const older={...parent,id:'bbbbbbbbbbbb',created_at:'2026-01-01T00:00:00Z',checkpoints:[3],config:{dataset_id:dataset.id}};
 const newer={...parent,created_at:'2026-02-01T00:00:00Z',checkpoints:[0,1],config:{dataset_id:dataset.id}};
 setup({'/api/runs?read_only=true':{body:[older,newer]},'/api/datasets':{body:[
  {...dataset,created_at:'2026-01-01T00:00:00Z'},{...dataset,id:'aaaaaaaaaaaa',name:'Other notes',created_at:'2025-01-01T00:00:00Z'}]}},'/train/fine-tune');
 await waitFor(()=>expect(screen.getByLabelText('Parent run')).toHaveValue(newer.id));
 expect(screen.getByLabelText('Saved step')).toHaveValue('1');
 expect(screen.getByLabelText('New dataset')).toHaveValue('aaaaaaaaaaaa');
 expect(screen.getByRole('button',{name:'Preview new text'})).toBeEnabled();
});
it('a link that names a parent run is kept as it is',async()=>{
 setup({},`/train/fine-tune?run=${parent.id}`);
 expect(await screen.findByLabelText('Parent run')).toHaveValue(parent.id);
 expect(screen.getByLabelText('Saved step')).toHaveValue('');
});
it('when the only ready dataset is the one the model learnt from, says how to make another',async()=>{
 const own={...parent,created_at:'2026-02-01T00:00:00Z',checkpoints:[1],config:{dataset_id:dataset.id}};
 setup({'/api/runs?read_only=true':{body:[own]},'/api/datasets':{body:[dataset]}},'/train/fine-tune');
 await waitFor(()=>expect(screen.getByLabelText('Parent run')).toHaveValue(own.id));
 const note=screen.getByText(/the only ready dataset is the one this model learnt from/i,{selector:'p'});
 expect(note).toHaveTextContent(/press New dataset, choose Paste text/);
 expect(within(note).getByRole('link',{name:'Datasets'})).toHaveAttribute('href','/datasets');
 expect(screen.getByRole('button',{name:'Preview new text'})).toBeDisabled();
});
