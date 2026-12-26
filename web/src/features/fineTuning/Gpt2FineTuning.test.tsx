import { act, fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, it, vi } from 'vitest';
import { renderWithApp } from '../../test/render';
import { fakeFetch, type Routes } from '../../test/fakes';
import { requireAccess } from '../../api/accessSession';
import { gpt2ContractFixtures as f } from './gpt2Types';
import { Gpt2FineTuning } from './Gpt2FineTuning';
import { expectEveryControlExplained } from '../../test/explained';
const source={...f.SourceInfo,source_id:'local',display_name:'My local model'};
const dataset={id:'0123456789ab',name:'My notes',status:'ready',private:false,fingerprint:'a'.repeat(64)};
const done=(kind:'scan'|'admit'|'prepare',result:unknown)=>({...f.JobInfo,kind,status:'complete',result});
function setup(extra:Routes={}) {
 const fetch=fakeFetch({'/api/fine-tuning/gpt2/sources':{body:[source]},'/api/datasets':{body:[dataset,{...dataset,id:'bbbbbbbbbbbb',name:'Other notes'}]},
 'POST /api/fine-tuning/gpt2/scan':{body:done('scan',{...f.ScanReceipt,source_id:'local',expires_at:'2099-01-01T00:00:00Z'})},
 'POST /api/fine-tuning/gpt2/admit':{body:done('admit',{...f.AssetInfo,source_id:'local',available:true})},
 'POST /api/fine-tuning/gpt2/prepare':{body:done('prepare',{...f.PreparationInfo,available:true})},...extra});
 renderWithApp(<Gpt2FineTuning/>);return fetch;
}
async function select(){const u=userEvent.setup();await u.selectOptions(await screen.findByLabelText('Local model source'),'local');await u.selectOptions(screen.getByLabelText('Prose dataset'),dataset.id);return u;}
beforeEach(()=>{vi.restoreAllMocks();requireAccess(false);});
it('page and selectors are passive; explicit actions advance scan, admit and preparation',async()=>{
 const fetch=setup();const u=await select();expect(fetch.mock.calls.filter(([,i])=>i?.method==='POST')).toHaveLength(0);
 await u.click(screen.getByRole('button',{name:'Scan local model'}));await u.click(await screen.findByRole('button',{name:'Admit this model'}));
 expect(await screen.findByText(/3016 parameters/)).toBeVisible();await u.click(screen.getByRole('button',{name:'Prepare prose targets'}));
 expect(await screen.findByRole('table',{name:'Actual prepared IDs and labels'})).toBeVisible();
 const request=fetch.mock.calls.find(([url])=>url==='/api/fine-tuning/gpt2/prepare');expect(JSON.parse(String(request?.[1]?.body))).toMatchObject({asset_id:'asset_1',asset_revision:'a'.repeat(64),expected_dataset_revision:dataset.fingerprint,confirm_private:false});
});
it('ready-source revisit uses opaque identities without inventing model statistics',async()=>{
 const fetch=setup({'/api/fine-tuning/gpt2/sources':{body:[{...source,status:'ready',asset_id:'asset_1',revision:'a'.repeat(64)}]}});await select();
 expect(screen.getByText('Model details are not loaded in this visit.')).toBeVisible();expect(screen.queryByText(/3016 parameters/)).not.toBeInTheDocument();
 expect(screen.getByRole('button',{name:'Prepare prose targets'})).toBeEnabled();expect(fetch.mock.calls.filter(([,i])=>i?.method==='POST')).toHaveLength(0);
});
it('private scan, admission, preparation and Start each require their own acknowledgement',async()=>{
 setup({'/api/fine-tuning/gpt2/sources':{body:[{...source,effective_private:true}]},'POST /api/fine-tuning/gpt2/admit':{body:done('admit',{...f.AssetInfo,source_id:'local',available:true,effective_private:true})}});const u=await select();
 expect(screen.getByRole('button',{name:'Scan local model'})).toBeDisabled();await u.click(screen.getByLabelText('Allow private files for this scan'));await u.click(screen.getByRole('button',{name:'Scan local model'}));
 expect(await screen.findByRole('button',{name:'Admit this model'})).toBeDisabled();await u.click(screen.getByLabelText('Allow private files for this admission'));await u.click(screen.getByRole('button',{name:'Admit this model'}));
 expect(await screen.findByRole('button',{name:'Prepare prose targets'})).toBeDisabled();await u.click(screen.getByLabelText('Allow private files for this preparation'));await u.click(screen.getByRole('button',{name:'Prepare prose targets'}));
 expect(await screen.findByRole('button',{name:'Start new GPT-2 run'})).toBeDisabled();
 expectEveryControlExplained();
});
it('synchronously blocks duplicate actions and discards a late result after selection changes',async()=>{
 let release!:(value:{body:unknown})=>void;const fetch=setup({'POST /api/fine-tuning/gpt2/scan':()=>new Promise(resolve=>{release=resolve;})});await select();const scan=screen.getByRole('button',{name:'Scan local model'});fireEvent.click(scan);fireEvent.click(scan);
 await waitFor(()=>expect(release).toBeDefined());expect(fetch.mock.calls.filter(([url])=>url==='/api/fine-tuning/gpt2/scan')).toHaveLength(1);
 fireEvent.change(screen.getByLabelText('Prose dataset'),{target:{value:'bbbbbbbbbbbb'}});release({body:done('scan',f.ScanReceipt)});
 await waitFor(()=>expect(screen.queryByRole('button',{name:'Admit this model'})).not.toBeInTheDocument());
});
it('shows empty catalogues without permitting work',async()=>{
 setup({'/api/fine-tuning/gpt2/sources':{body:[]},'/api/datasets':{body:[]}});
 expect(await screen.findByText('No configured local model sources')).toBeVisible();
 expect(screen.getByText('No prose dataset yet')).toBeVisible();
 expect(screen.queryByRole('button',{name:'Scan local model'})).not.toBeInTheDocument();
});
it('reports a failed action and retains its operation ID for an identical retry',async()=>{
 let calls=0;const fetch=setup({'POST /api/fine-tuning/gpt2/scan':()=>{calls++;return calls===1?{status:503,body:{detail:'Unavailable now'}}:{body:done('scan',{...f.ScanReceipt,source_id:'local',expires_at:'2099-01-01T00:00:00Z'})};}});const u=await select();
 await u.click(screen.getByRole('button',{name:'Scan local model'}));expect(await screen.findByRole('alert')).toHaveTextContent('status 503');
 await u.click(screen.getByRole('button',{name:'Scan local model'}));await screen.findByRole('button',{name:'Admit this model'});
 const requests=fetch.mock.calls.filter(([url])=>url==='/api/fine-tuning/gpt2/scan').map(([,init])=>JSON.parse(String(init?.body)));
 expect(requests).toHaveLength(2);expect(requests[0].operation_id).toBe(requests[1].operation_id);
});
it('Stop uses the active action consent, not the unrelated selected dataset',async()=>{
 const job={...f.JobInfo,job_id:'scan_job',kind:'scan',status:'running',result:null};
 const fetch=setup({'/api/datasets':{body:[{...dataset,private:true}]},'POST /api/fine-tuning/gpt2/scan':{body:job},'POST /api/fine-tuning/gpt2/jobs/scan_job/stop?confirm_private=false':{body:{...job,status:'cancelled'}},'/api/fine-tuning/gpt2/jobs/scan_job?confirm_private=false':{body:{...job,status:'cancelled'}}});const u=await select();
 await u.click(screen.getByRole('button',{name:'Scan local model'}));expectEveryControlExplained();await u.click(await screen.findByRole('button',{name:'Stop job'}));
 expect(fetch.mock.calls.some(([url])=>url==='/api/fine-tuning/gpt2/jobs/scan_job/stop?confirm_private=false')).toBe(true);
});
it('starts only the prepared identity and returns keyboard focus to the new child link',async()=>{
 const fetch=setup({'POST /api/fine-tuning/gpt2/runs':{body:{id:'cccccccccccc'}},'/api/runs?read_only=true':{body:[]}});const u=await select();
 await u.click(screen.getByRole('button',{name:'Scan local model'}));await u.click(await screen.findByRole('button',{name:'Admit this model'}));await u.click(await screen.findByRole('button',{name:'Prepare prose targets'}));
 await u.click(await screen.findByRole('button',{name:'Start new GPT-2 run'}));const link=await screen.findByRole('link',{name:'cccccccccccc'});expect(link).toHaveFocus();
 const request=fetch.mock.calls.find(([url])=>url==='/api/fine-tuning/gpt2/runs')!;expect(JSON.parse(String(request[1]?.body))).toMatchObject({preparation_id:f.PreparationInfo.preparation_id,preparation_revision:f.PreparationInfo.revision,steps:3,seed:42,learning_rate:.005});
});
it.each(['scan','admit','prepare'] as const)('retires confirmed terminal operation IDs for %s while keeping the selected inputs',async action=>{
 const ids:string[]=[];const title={scan:'Scan local model',admit:'Admit this model',prepare:'Prepare prose targets'}[action];
 setup({[`POST /api/fine-tuning/gpt2/${action}`]:init=>{const id=JSON.parse(String(init?.body)).operation_id;ids.push(id);return {body:{...f.JobInfo,kind:action,operation_id:id,status:['failed','cancelled','interrupted'][ids.length-1]??'failed',result:null,error:{code:'cancelled',message:'Known terminal result'}}};}});
 const u=await select();if(action!=='scan')await u.click(screen.getByRole('button',{name:'Scan local model'}));if(action==='prepare')await u.click(await screen.findByRole('button',{name:'Admit this model'}));
 for(let i=0;i<3;i++){await u.click(await screen.findByRole('button',{name:title}));await screen.findByRole('alert');}
 expect(ids).toHaveLength(3);expect(new Set(ids).size).toBe(3);
});
it('defines fine-tuning, frozen weights and LoRA where the local GPT-2 page first names them',async()=>{
 fakeFetch({'/api/fine-tuning/gpt2/sources':{body:[]},'/api/datasets':{body:[]}});
 renderWithApp(<Gpt2FineTuning/>);
 expect(await screen.findByText(/GPT-2 is an existing pretrained text model/)).toBeVisible();
 expect(screen.getByRole('link',{name:'LoRA'})).toHaveAttribute('href','/guides/glossary#lora-low-rank-adaptation');
 expect(screen.getByRole('link',{name:'frozen'})).toHaveAttribute('href','/guides/glossary#frozen-weights');
});
it('with no source listed, shows the setup step itself and links to how to do it',async()=>{
 setup({'/api/fine-tuning/gpt2/sources':{body:[]}});
 expect(await screen.findByText('No configured local model sources')).toBeVisible();
 expect(screen.getByText(/write a short JSON file naming it/)).toHaveTextContent('MODELLAB_GPT2_SOURCES_FILE');
 expect(screen.queryByText(/operator/)).not.toBeInTheDocument();
 expect(screen.getByRole('link',{name:'How to list a GPT-2 folder'})).toHaveAttribute('href','/guides/fine-tune-your-model#configure-an-existing-local-source');
});
it('asks before Refresh source status clears this page’s scan and admission, and keeps them when kept',async()=>{
 const fetch=setup();const u=await select();
 // With nothing to lose, refreshing reads the lists again at once.
 await u.click(screen.getByRole('button',{name:'Refresh source status'}));expect(screen.queryByRole('group')).toBeNull();
 await u.click(screen.getByRole('button',{name:'Scan local model'}));await u.click(await screen.findByRole('button',{name:'Admit this model'}));
 expect(await screen.findByText(/3016 parameters/)).toBeVisible();
 const reads=fetch.mock.calls.filter(([url])=>url==='/api/fine-tuning/gpt2/sources').length;
 await u.click(screen.getByRole('button',{name:'Refresh source status'}));
 const question=screen.getByRole('group',{name:'Clear this page’s results?'});
 expect(question).toHaveTextContent('scan and admission results on this page will be cleared');expectEveryControlExplained();
 await u.click(screen.getByRole('button',{name:'Keep it'}));
 expect(screen.getByText(/3016 parameters/)).toBeVisible();expect(fetch.mock.calls.filter(([url])=>url==='/api/fine-tuning/gpt2/sources')).toHaveLength(reads);
 await u.click(screen.getByRole('button',{name:'Refresh source status'}));await u.click(screen.getByRole('button',{name:'Clear and refresh'}));
 await waitFor(()=>expect(screen.queryByText(/3016 parameters/)).not.toBeInTheDocument());
 await waitFor(()=>expect(fetch.mock.calls.filter(([url])=>url==='/api/fine-tuning/gpt2/sources').length).toBeGreaterThan(reads));
});
it('states the LoRA recipe beside its settings: a constant rate and gradient clipping at 1.0',async()=>{
 setup();const u=await select();
 await u.click(screen.getByRole('button',{name:'Scan local model'}));await u.click(await screen.findByRole('button',{name:'Admit this model'}));
 await u.click(await screen.findByRole('button',{name:'Prepare prose targets'}));
 expect(await screen.findByText(/^Before each AdamW update/)).toHaveTextContent('Before each AdamW update, the adapter’s gradients are scaled down together if their combined size (norm) is over 1.0: gradient clipping, at Train’s default limit. Every update uses the same learning rate: there is no warm-up and no decay. Train warms up because its weights start random; here the original weights are already trained and the adapter starts with no effect, and a run is only 1 to 40 updates. Each update draws 4 training windows at random, and the same window can be drawn twice. AdamW’s weight decay is 0.01.');
});
it('does not ask about results the page no longer holds once the lab is locked',async()=>{
 setup();const u=await select();
 await u.click(screen.getByRole('button',{name:'Scan local model'}));await u.click(await screen.findByRole('button',{name:'Admit this model'}));
 expect(await screen.findByText(/3016 parameters/)).toBeVisible();
 act(()=>requireAccess(true));
 expect(await screen.findByText('Access required')).toBeVisible();
 await u.click(screen.getByRole('button',{name:'Refresh source status'}));
 expect(screen.queryByRole('group',{name:'Clear this page’s results?'})).toBeNull();
});

it('on Linux says GPT-2 fine-tuning runs only on macOS, and why (lab-9bu)',async()=>{
 setup({'/api/system':{body:{device:'cpu',devices:['cpu'],torch_version:'2',threads:1,operating_system:'Linux',container:false}}});
 expect(await screen.findByRole('heading',{name:'Not available on this computer'})).toBeVisible();
 expect(screen.getByText(/This lab is running on Linux\. GPT-2 fine-tuning runs only on macOS: .*Apple M2 Max, macOS 15\.6\.1/)).toBeVisible();
});

it('says a copy made by earlier GPT-2 code can no longer be opened, and deletes it after the shared preview',async()=>{
 const message="This copy was made by other GPT-2 code than the lab has now, so it can no longer be opened. You can delete it here, then admit the model again.";
 const older={...source,status:'unavailable',asset_id:'asset_'+'a'.repeat(32),revision:'a'.repeat(64),reasons:[{code:'older_copy',message}]};
 const path=`/api/deletions/gpt2-copy/asset_${'a'.repeat(32)}`;
 const preview={kind:'gpt2-copy',id:older.asset_id,noun:'GPT-2 copy',items:[{kind:'GPT-2 copy',id:older.asset_id,name:'GPT-2 copy aaaaaaaaaaaa of source local (made by earlier code)',path:`gpt2-assets/${older.asset_id}`,files:12,bytes:498_000_000,used_by:[]}],
  files:12,bytes:498_000_000,used_by:[],working:null,blocked:false,token:'1.abc',expires_in:600};
 const fetch=setup({'/api/fine-tuning/gpt2/sources':{body:[older]},[path]:{body:preview},[`POST ${path}`]:{body:{deleted:preview.items,files:12,bytes:498_000_000,finished:[]}}});
 const u=await select();
 expect(await screen.findByText(message)).toBeVisible();
 await u.click(screen.getByRole('button',{name:'Delete this older copy'}));
 const question=await screen.findByRole('region',{name:'Delete this older GPT-2 copy?'});
 await u.click(within(question).getByRole('button',{name:'Delete what is listed'}));
 await waitFor(()=>expect(fetch.mock.calls.some(([url,init])=>String(url).endsWith(path)&&(init as RequestInit|undefined)?.method==='POST')).toBe(true));
 expectEveryControlExplained();
});
it('offers a dataset made with whole Hub rows held back, as any other, with no note',async()=>{
 // gpt2_preparation.py reads the row rule (records.split_rule(hub_rows=True)): each Hub split is one complete document.
 const rows={...dataset,id:'cccccccccccc',name:'Hub rows',split_rule:{rule:'x',unit:'document',validation_fraction:0.1,seed:null,hub_unit:'row'}};
 setup({'/api/datasets':{body:[dataset,rows]}});
 const option=await screen.findByRole('option',{name:'Hub rows'});
 expect(option).toBeEnabled();
 await userEvent.setup().selectOptions(screen.getByRole('combobox',{name:'Prose dataset'}),'cccccccccccc');
 expect(screen.getByRole('combobox',{name:'Prose dataset'})).toHaveValue('cccccccccccc');
 expect(screen.queryByText(/Hub/,{selector:'p'})).toBeNull();
});
it('marks a dataset of one document, such as one Hub split alone, and says why it cannot be prepared',async()=>{
 // gpt2_preparation.py reads each entry of `files` as one complete document and refuses fewer than two distinct.
 const file=(path:string)=>({path,chars:100,source:0});
 const one={...dataset,id:'dddddddddddd',name:'One split',files:[{...file('lab/stories (default, train)'),format:'parquet',stored_documents:{train:9,val:1}}]};
 const two={...dataset,files:[file('a.txt'),file('b.txt')]};
 const fetch=setup({'/api/datasets':{body:[two,one]},'/api/fine-tuning/gpt2/sources':{body:[{...source,status:'ready',asset_id:'asset_1',revision:'a'.repeat(64)}]}});
 expect(await screen.findByRole('option',{name:'One split · one document: needs two'})).toBeEnabled();
 expect(screen.getByRole('option',{name:'My notes'})).toBeEnabled();
 const u=userEvent.setup();await u.selectOptions(screen.getByLabelText('Local model source'),'local');
 await u.selectOptions(screen.getByLabelText('Prose dataset'),'dddddddddddd');
 const why=await screen.findByText(/This dataset holds one document/);
 expect(why).toHaveTextContent('Preparation reads each file, page, pasted text or Hugging Face Hub split of a dataset as one complete document, and needs two distinct documents. This dataset holds one document, so it cannot be prepared. Make a dataset from two or more of them.');
 expect(screen.getByRole('button',{name:'Prepare prose targets'})).toBeDisabled();
 await u.selectOptions(screen.getByLabelText('Prose dataset'),dataset.id);
 expect(screen.queryByText(/This dataset holds one document/)).toBeNull();
 expect(screen.getByRole('button',{name:'Prepare prose targets'})).toBeEnabled();
 expect(fetch.mock.calls.some(([url])=>url==='/api/fine-tuning/gpt2/prepare')).toBe(false);
 expectEveryControlExplained();
});
