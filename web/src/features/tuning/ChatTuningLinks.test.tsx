import { screen } from '@testing-library/react';
import { beforeEach, expect, it } from 'vitest';
import { Route, Routes } from 'react-router';
import { renderWithApp } from '../../test/render';
import { fakeEventSource, fakeFetch } from '../../test/fakes';
import { RunsScreen } from '../runs/RunsScreen';
const run={id:'abcdef123456',kind:'chat_tuning',config:{},status:'finished',step:12,total_steps:12,error:null,created_at:'2026-12-03T10:00:00+00:00',checkpoints:[0,1,4,8,12],snapshots:[],last_train_loss:null,last_val_loss:null};
beforeEach(()=>fakeEventSource());
it.each(['/runs','/runs/abcdef123456'])('ordinary %s links to the dedicated exact saved lesson',async path=>{
 fakeFetch({'/api/runs':{body:[run]},['/api/runs/'+run.id]:{body:run},['/api/runs/'+run.id+'/metrics']:{body:{steps:[],evals:[]}},['/api/runs/'+run.id+'/hardware']:{body:[]},'/api/kinds':{body:[{id:'chat_tuning',name:'Qwen3 adapter lesson',capabilities:[],abilities:[],settings:{fields:[]}}]}});
 renderWithApp(<Routes><Route path='/runs/*' element={<RunsScreen/>}/></Routes>,{path});
 const links=await screen.findAllByRole('link',{name:'Open chat model lesson'});for(const link of links)expect(link).toHaveAttribute('href','/train/chat-tuning?run=abcdef123456&step=12');
});
