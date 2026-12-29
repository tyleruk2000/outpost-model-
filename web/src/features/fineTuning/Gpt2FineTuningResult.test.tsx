import { expect, it } from 'vitest';
import { screen } from '@testing-library/react';
import { renderWithApp } from '../../test/render';
import { gpt2ContractFixtures as f } from './gpt2Types';
import { Gpt2FineTuningResult, Gpt2PreparationReadout } from './Gpt2FineTuningResult';

it('shows the actual worse comparison without generation or quality claims', () => {
 renderWithApp(<Gpt2FineTuningResult result={f.ComparisonInfo}/>);
 expect(screen.getByRole('table', {name:'Same held-back text, two saved states'})).toBeVisible();
 expect(screen.getByText('5.6')).toBeVisible();
 expect(screen.getByText(/higher loss on these held-back targets/)).toBeVisible();
 expect(screen.getByText(/not a general measure of writing quality/)).toBeVisible();
 expect(screen.getByText(/No text was generated/)).toBeVisible();
 expect(screen.getByText(/unknown whether the original model/)).toBeVisible();
});
it('renders actual unshifted labels and explains next-position targets and padding', () => {
 renderWithApp(<Gpt2PreparationReadout preparation={{...f.PreparationInfo, sample:{ids:[10,1,1],pieces:['rain','<|endoftext|>','<|endoftext|>'],labels:[10,1,-100]}}}/>);
 expect(screen.getByRole('table',{name:'Actual prepared IDs and labels'})).toBeVisible();
 expect(screen.getByText('Ignored (−100)')).toBeVisible();
 expect(screen.getByText(/whole documents/)).toBeVisible();
 expect(screen.getByText(/next position/)).toBeVisible();
 expect(screen.getByText(/not the catalogue/)).toBeVisible();
});

import { fireEvent, waitFor } from '@testing-library/react';
import { vi } from 'vitest';
import { fakeFetch } from '../../test/fakes';
import { Gpt2SavedRun } from './Gpt2FineTuningResult';
import { expectEveryControlExplained } from '../../test/explained';
const run={id:'0123456789ab',kind:'gpt2_lora',status:'stopped',step:1,total_steps:3,checkpoints:[0,1],config:{gpt2_product:{identity:{lineage_revision:'c'.repeat(64)},effective_private:false}}};
it('saved state access and comparison are explicit and send exact publication revisions',async()=>{
 const fetch=fakeFetch({'/api/runs?read_only=true':{body:[run]},
 'POST /api/fine-tuning/gpt2/runs/0123456789ab/saved':{body:{run_id:run.id,lineage_revision:'c'.repeat(64),effective_private:false,states:[{step:0,revision:'d'.repeat(64)},{step:1,revision:'e'.repeat(64)}]}},
 'POST /api/fine-tuning/gpt2/compare':{body:{...f.JobInfo,kind:'compare',status:'complete',result:{...f.ComparisonInfo,run_id:run.id,step:1,zero_revision:'d'.repeat(64),revision:'e'.repeat(64)}}}});
 renderWithApp(<Gpt2SavedRun id={run.id}/>);
 const read=await screen.findByRole('button',{name:'Read saved states'});expect(fetch.mock.calls.filter(([,i])=>i?.method==='POST')).toHaveLength(0);
 expectEveryControlExplained();fireEvent.click(read);await screen.findByRole('option',{name:'Step 1'});expectEveryControlExplained();fireEvent.change(screen.getByLabelText('Saved state to compare'),{target:{value:'1'}});fireEvent.change(screen.getByLabelText('Fixed prompt'),{target:{value:'Rain falls'}});
 expect(fetch.mock.calls.some(([u])=>u==='/api/fine-tuning/gpt2/compare')).toBe(false);fireEvent.click(screen.getByRole('button',{name:'Compare saved states'}));
 await screen.findByRole('table',{name:'Same held-back text, two saved states'});
 const req=fetch.mock.calls.find(([u])=>u==='/api/fine-tuning/gpt2/compare')!;expect(JSON.parse(String(req[1]?.body))).toMatchObject({zero_revision:'d'.repeat(64),expected_revision:'e'.repeat(64),step:1,prompt:'Rain falls'});
 vi.restoreAllMocks();
});
it('Stop GPT-2 run stops the run even while a comparison job is queued, and Stop comparison stops only the job (lab-12e)',async()=>{
 // The server accepts a comparison while the run trains, then refuses it the slot
 // (training_busy); until the next poll the page holds a queued comparison job.
 const active={...run,status:'running'};
 const fetch=fakeFetch({'/api/runs?read_only=true':{body:[active]},
 'POST /api/fine-tuning/gpt2/runs/0123456789ab/saved':{body:{run_id:run.id,lineage_revision:'c'.repeat(64),effective_private:false,states:[{step:0,revision:'d'.repeat(64)},{step:1,revision:'e'.repeat(64)}]}},
 'POST /api/fine-tuning/gpt2/compare':{body:{...f.JobInfo,job_id:'job_1',kind:'compare',status:'queued',result:null,error:null}},
 [`/api/fine-tuning/gpt2/jobs/job_1?confirm_private=false`]:()=>new Promise(()=>{}),
 'POST /api/fine-tuning/gpt2/jobs/job_1/stop?confirm_private=false':{body:{...f.JobInfo,job_id:'job_1',kind:'compare',status:'cancelled',result:null,error:null}},
 'POST /api/runs/0123456789ab/stop':{body:{...active,status:'stopped'}}});
 renderWithApp(<Gpt2SavedRun id={run.id}/>);fireEvent.click(await screen.findByRole('button',{name:'Read saved states'}));await screen.findByRole('option',{name:'Step 1'});
 fireEvent.change(screen.getByLabelText('Saved state to compare'),{target:{value:'1'}});fireEvent.change(screen.getByLabelText('Fixed prompt'),{target:{value:'Rain falls'}});fireEvent.click(screen.getByRole('button',{name:'Compare saved states'}));
 await screen.findByRole('button',{name:'Stop comparison'});
 const posted=()=>fetch.mock.calls.filter(([,i])=>i?.method==='POST').map(([u])=>String(u));
 fireEvent.click(screen.getByRole('button',{name:'Stop GPT-2 run'}));
 await waitFor(()=>expect(posted()).toContain('/api/runs/0123456789ab/stop'));
 expect(posted().some(u=>u.includes('/jobs/job_1/stop'))).toBe(false);
 fireEvent.click(screen.getByRole('button',{name:'Stop comparison'}));
 await waitFor(()=>expect(posted().some(u=>u.includes('/jobs/job_1/stop'))).toBe(true));
 expect(posted().filter(u=>u==='/api/runs/0123456789ab/stop')).toHaveLength(1);
 vi.restoreAllMocks();
});
it('Continue uses lineage and original goal, never the reader-selected saved step',async()=>{
 const fetch=fakeFetch({'/api/runs?read_only=true':{body:[run]},'POST /api/fine-tuning/gpt2/runs/0123456789ab/saved':{body:{run_id:run.id,lineage_revision:'c'.repeat(64),effective_private:false,states:[{step:0,revision:'d'.repeat(64)},{step:1,revision:'e'.repeat(64)}]}},'POST /api/runs/0123456789ab/continue':{body:{...run,status:'queued'}}});
 renderWithApp(<Gpt2SavedRun id={run.id}/>);fireEvent.click(await screen.findByRole('button',{name:'Read saved states'}));fireEvent.click(await screen.findByRole('button',{name:'Continue towards 3 updates'}));
 await waitFor(()=>expect(fetch.mock.calls.some(([u])=>String(u).endsWith('/continue'))).toBe(true));const req=fetch.mock.calls.find(([u])=>String(u).endsWith('/continue'))!;
 expect(JSON.parse(String(req[1]?.body))).toMatchObject({expected_revision:'c'.repeat(64),confirm_private:false});expect(String(req[1]?.body)).not.toContain('"step"');vi.restoreAllMocks();
});
it('a Continue refused for memory shows the server’s reason and what to do as an error',async()=>{
 const refusal={code:'gpt2_memory_not_started',message:'Not started: this needs 8 GiB of free memory and 7.8 GiB is free now.',hint:'Saved states up to step 1 are kept. Close other apps, then Continue.'};
 fakeFetch({'/api/runs?read_only=true':{body:[run]},'POST /api/fine-tuning/gpt2/runs/0123456789ab/saved':{body:{run_id:run.id,lineage_revision:'c'.repeat(64),effective_private:false,states:[{step:0,revision:'d'.repeat(64)},{step:1,revision:'e'.repeat(64)}]}},'POST /api/runs/0123456789ab/continue':{status:409,body:{error:refusal}}});
 renderWithApp(<Gpt2SavedRun id={run.id}/>);fireEvent.click(await screen.findByRole('button',{name:'Read saved states'}));fireEvent.click(await screen.findByRole('button',{name:'Continue towards 3 updates'}));
 const alert=await screen.findByText(refusal.message);expect(alert.closest('[role="alert"]')).not.toBeNull();
 expect(screen.getByText(refusal.hint)).toBeVisible();expect(screen.getByText('gpt2_memory_not_started')).toBeVisible();
 expect(screen.getByRole('button',{name:'Continue towards 3 updates'})).toBeEnabled();vi.restoreAllMocks();
});
it('refuses a comparison for different selected saved bytes',async()=>{
 fakeFetch({'/api/runs?read_only=true':{body:[run]},
 'POST /api/fine-tuning/gpt2/runs/0123456789ab/saved':{body:{run_id:run.id,lineage_revision:'c'.repeat(64),effective_private:false,states:[{step:0,revision:'d'.repeat(64)},{step:1,revision:'e'.repeat(64)}]}},
 'POST /api/fine-tuning/gpt2/compare':{body:{...f.JobInfo,kind:'compare',status:'complete',result:{...f.ComparisonInfo,run_id:run.id,step:1,zero_revision:'d'.repeat(64),revision:'f'.repeat(64)}}}});
 renderWithApp(<Gpt2SavedRun id={run.id}/>);fireEvent.click(await screen.findByRole('button',{name:'Read saved states'}));await screen.findByRole('option',{name:'Step 1'});
 fireEvent.change(screen.getByLabelText('Saved state to compare'),{target:{value:'1'}});fireEvent.change(screen.getByLabelText('Fixed prompt'),{target:{value:'Rain falls'}});fireEvent.click(screen.getByRole('button',{name:'Compare saved states'}));
 expect(await screen.findByRole('alert')).toHaveTextContent('Comparison does not match');expect(screen.queryByRole('table',{name:'Same held-back text, two saved states'})).not.toBeInTheDocument();vi.restoreAllMocks();
});
it('keeps private saved reading and continuation separately gated',async()=>{
 const fetch=fakeFetch({'/api/runs?read_only=true':{body:[{...run,config:{gpt2_product:{identity:{lineage_revision:'c'.repeat(64)},effective_private:true}}}]},
 'POST /api/fine-tuning/gpt2/runs/0123456789ab/saved':{body:{run_id:run.id,lineage_revision:'c'.repeat(64),effective_private:true,states:[{step:0,revision:'d'.repeat(64)}]}}});
 renderWithApp(<Gpt2SavedRun id={run.id}/>);expect(await screen.findByRole('button',{name:'Read saved states'})).toBeDisabled();expect(screen.queryByRole('button',{name:'Continue towards 3 updates'})).not.toBeInTheDocument();
 fireEvent.click(screen.getByLabelText('Allow private saved files for this read'));expect(fetch.mock.calls.filter(([,i])=>i?.method==='POST')).toHaveLength(0);
 fireEvent.click(screen.getByRole('button',{name:'Read saved states'}));expect(await screen.findByRole('button',{name:'Continue towards 3 updates'})).toBeDisabled();
 fireEvent.click(screen.getByLabelText('Allow private sources for this continuation'));expect(screen.getByRole('button',{name:'Continue towards 3 updates'})).toBeEnabled();expectEveryControlExplained();vi.restoreAllMocks();
});
it.each(['failed','stopped','interrupted'])('offers %s recovery from committed state despite goal progress',async status=>{
 fakeFetch({'/api/runs?read_only=true':{body:[{...run,status,step:3}]},'POST /api/fine-tuning/gpt2/runs/0123456789ab/saved':{body:{run_id:run.id,lineage_revision:'c'.repeat(64),effective_private:false,states:[{step:0,revision:'d'.repeat(64)},{step:1,revision:'e'.repeat(64)},{step:2,revision:'f'.repeat(64)}]}}});
 renderWithApp(<Gpt2SavedRun id={run.id}/>);fireEvent.click(await screen.findByRole('button',{name:'Read saved states'}));await screen.findByText('Last committed step: 2. 1 updates remain towards the original goal.');
 expect(screen.getByRole('button',{name:'Continue towards 3 updates'})).toBeEnabled();vi.restoreAllMocks();
});
it.each(['failed','cancelled','interrupted','transport'])('uses appropriate comparison retry identity after %s',async status=>{
 const ids:string[]=[];fakeFetch({'/api/runs?read_only=true':{body:[run]},'POST /api/fine-tuning/gpt2/runs/0123456789ab/saved':{body:{run_id:run.id,lineage_revision:'c'.repeat(64),effective_private:false,states:[{step:0,revision:'d'.repeat(64)},{step:1,revision:'e'.repeat(64)}]}},
 'POST /api/fine-tuning/gpt2/compare':init=>{const id=JSON.parse(String(init?.body)).operation_id;ids.push(id);return status==='transport'?{status:503}:{body:{...f.JobInfo,kind:'compare',operation_id:id,status,result:null,error:{code:'cancelled',message:'Known terminal result'}}};}});
 renderWithApp(<Gpt2SavedRun id={run.id}/>);fireEvent.click(await screen.findByRole('button',{name:'Read saved states'}));await screen.findByRole('option',{name:'Step 1'});fireEvent.change(screen.getByLabelText('Saved state to compare'),{target:{value:'1'}});fireEvent.change(screen.getByLabelText('Fixed prompt'),{target:{value:'Rain'}});
 for(let i=0;i<2;i++){fireEvent.click(screen.getByRole('button',{name:'Compare saved states'}));await screen.findByRole('alert');await waitFor(()=>expect(screen.getByRole('button',{name:'Compare saved states'})).toBeEnabled());}
 expect(ids).toHaveLength(2);expect(ids[0]===ids[1]).toBe(status==='transport');vi.restoreAllMocks();
});
it.each(['empty','goal_committed','finished'])('does not offer restoration with %s evidence',async condition=>{
 const states=condition==='empty'?[]:Array.from({length:condition==='goal_committed'?4:2},(_,step)=>({step,revision:'d'.repeat(64)}));
 fakeFetch({'/api/runs?read_only=true':{body:[{...run,status:condition==='finished'?'finished':'failed'}]},'POST /api/fine-tuning/gpt2/runs/0123456789ab/saved':{body:{run_id:run.id,lineage_revision:'c'.repeat(64),effective_private:false,states}}});
 renderWithApp(<Gpt2SavedRun id={run.id}/>);fireEvent.click(await screen.findByRole('button',{name:'Read saved states'}));await screen.findByLabelText('Saved state to compare');expect(screen.queryByRole('button',{name:'Continue towards 3 updates'})).not.toBeInTheDocument();vi.restoreAllMocks();
});
it('labels disposable acceptance observations as awaiting independent approval', () => {
 renderWithApp(<Gpt2FineTuningResult result={{...f.ComparisonInfo,activation_mode:'isolated_acceptance'}}/>);
 expect(screen.getByText(/Isolated acceptance lab/)).toBeVisible();
 expect(screen.getByText(/await independent review/)).toBeVisible();
});
it('shows a failed run’s message and what to do when the model slot is held', async () => {
 const busy={code:'model_slot_busy',message:'Another local model job, or a process left running by an earlier one, still holds the model slot, so this job could not start. Wait for it to finish, or restart the lab, then try again.',
  hint:'If the slot is still held after a restart, a process left by an earlier job holds it; restarting the lab does not end that process, and restarting the computer does.'};
 fakeFetch({'/api/runs?read_only=true':{body:[{...run,status:'failed',error:busy}]}});
 renderWithApp(<Gpt2SavedRun id={run.id}/>);
 const alert=await screen.findByRole('alert');
 expect(alert).toHaveTextContent(busy.message);expect(alert).toHaveTextContent(busy.hint);
 vi.restoreAllMocks();
});
it.each([
 ['memory while running',{code:'gpt2_memory_stopped',message:'Stopped: free memory fell below 4 GiB. Saved states up to step 21 are kept.',hint:'Close other apps, then Continue.'}],
 ['memory before opening',{code:'gpt2_memory_not_started',message:'Not started: this needs 8 GiB of free memory and 6.4 GiB is free now.',hint:'Saved states up to step 3 are kept. Close other apps, then Continue.'}],
 ['storage',{code:'gpt2_storage_stopped',message:'Stopped: free disk space fell below 4 GiB (3.2 GiB free).',hint:'Saved states up to step 5 are kept. Free some space, then Continue.'}],
 ['the time limit',{code:'gpt2_deadline',message:'Stopped: this attempt reached its 15-minute time limit. Saved states up to step 12 are kept.',hint:'Continue starts a new attempt with a new time limit.'}],
])('says when %s stopped a run, with its numbers and what to do',async(_,reason)=>{
 fakeFetch({'/api/runs?read_only=true':{body:[{...run,status:'failed',error:reason}]}});
 renderWithApp(<Gpt2SavedRun id={run.id}/>);
 const alert=await screen.findByRole('alert');
 expect(alert).toHaveTextContent(reason.message);expect(alert).toHaveTextContent(reason.hint);
 expect(alert).not.toHaveTextContent('available space');
 expect(screen.getByRole('button',{name:'Read saved states'})).toBeVisible();
 vi.restoreAllMocks();
});

const pendingRun={...run,checkpoint_operation_pending:true};
const OP='12345678-1234-4234-8234-123456789abc';
const recoverable={run_id:run.id,state:'recoverable',step:2,operation_id:OP,message:'Saving step 2 was interrupted after its file and its record were written in full; both check. Finishing adds step 2 to the run’s saved states. It removes nothing.'};
it('an interrupted save is previewed first, then finished only on an explicit second press',async()=>{
 const fetch=fakeFetch({'/api/runs?read_only=true':{body:[pendingRun]},
  'POST /api/fine-tuning/gpt2/runs/0123456789ab/publication':{body:recoverable},
  'POST /api/fine-tuning/gpt2/runs/0123456789ab/publication/finish':{body:{run_id:run.id,state:'none',step:null,operation_id:null,message:'No save was interrupted. Every finished save is in the run’s saved states.'}}});
 renderWithApp(<Gpt2SavedRun id={run.id}/>);
 const check=await screen.findByRole('button',{name:'Check the interrupted save'});
 expect(fetch.mock.calls.filter(([,i])=>i?.method==='POST')).toHaveLength(0);
 expect(screen.queryByRole('button',{name:'Read saved states'})).toBeNull();
 expectEveryControlExplained();fireEvent.click(check);
 expect(await screen.findByText(recoverable.message)).toBeVisible();
 expect(fetch.mock.calls.some(([u])=>String(u).endsWith('/publication/finish'))).toBe(false);
 expectEveryControlExplained();fireEvent.click(screen.getByRole('button',{name:'Finish saving step 2'}));
 expect(await screen.findByText('No save was interrupted. Every finished save is in the run’s saved states.')).toBeVisible();
 const req=fetch.mock.calls.find(([u])=>String(u).endsWith('/publication/finish'))!;
 expect(JSON.parse(String(req[1]?.body))).toEqual({expected_revision:'c'.repeat(64),confirm_private:false,operation_id:OP,step:2});
});
it('an incomplete interrupted save offers no finish button and says nothing is removed',async()=>{
 fakeFetch({'/api/runs?read_only=true':{body:[pendingRun]},
  'POST /api/fine-tuning/gpt2/runs/0123456789ab/publication':{body:{run_id:run.id,state:'incomplete',step:2,operation_id:OP,message:'Saving step 2 was interrupted before its record was complete, so the lab cannot finish it. It removes nothing; Continue stays unavailable for this run.'}}});
 renderWithApp(<Gpt2SavedRun id={run.id}/>);
 fireEvent.click(await screen.findByRole('button',{name:'Check the interrupted save'}));
 expect(await screen.findByText(/the lab cannot finish it/)).toBeVisible();
 expect(screen.queryByRole('button',{name:/Finish saving/})).toBeNull();
});
it('a failed check shows the error and can be tried again',async()=>{
 fakeFetch({'/api/runs?read_only=true':{body:[pendingRun]},
  'POST /api/fine-tuning/gpt2/runs/0123456789ab/publication':{status:409,body:{error:{code:'gpt2_unavailable',message:'Lineage changed.',hint:'Use the dedicated local GPT-2 flow.'}}}});
 renderWithApp(<Gpt2SavedRun id={run.id}/>);
 fireEvent.click(await screen.findByRole('button',{name:'Check the interrupted save'}));
 expect(await screen.findByText(/Lineage changed/)).toBeVisible();
 expect(screen.getByRole('button',{name:'Check the interrupted save'})).toBeEnabled();
});
it('a private run asks for acknowledgement before the check and again before finishing',async()=>{
 const privateRun={...pendingRun,config:{gpt2_product:{identity:{lineage_revision:'c'.repeat(64)},effective_private:true}}};
 const fetch=fakeFetch({'/api/runs?read_only=true':{body:[privateRun]},
  'POST /api/fine-tuning/gpt2/runs/0123456789ab/publication':{body:recoverable}});
 renderWithApp(<Gpt2SavedRun id={run.id}/>);
 const check=await screen.findByRole('button',{name:'Check the interrupted save'});expect(check).toBeDisabled();
 fireEvent.click(screen.getByLabelText('Allow private saved files for this check'));fireEvent.click(check);
 const finish=await screen.findByRole('button',{name:'Finish saving step 2'});expect(finish).toBeDisabled();
 fireEvent.click(screen.getByLabelText('Allow private saved files to finish this save'));expect(finish).toBeEnabled();
 expect(JSON.parse(String(fetch.mock.calls.find(([u])=>String(u).endsWith('/publication'))![1]?.body))).toEqual({expected_revision:'c'.repeat(64),confirm_private:true});
});
