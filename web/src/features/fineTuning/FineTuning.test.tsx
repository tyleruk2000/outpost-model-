import { fireEvent, screen } from '@testing-library/react';
import { expect, it } from 'vitest';
import { renderWithApp } from '../../test/render';
import { fakeFetch } from '../../test/fakes';
import { FineTuning } from './FineTuning';
import { expectEveryControlExplained } from '../../test/explained';
it('keeps saved lab models as the default and switches to the passive local branch',async()=>{
 const fetch=fakeFetch({'/api/runs?read_only=true':{body:[]},'/api/datasets':{body:[]},'/api/fine-tuning/gpt2/sources':{body:[]}});
 renderWithApp(<FineTuning/>,{path:'/train/fine-tune'});
 expect(await screen.findByRole('heading',{name:'Fine-tune a saved model'})).toBeVisible();
 fireEvent.click(screen.getByRole('button',{name:'Supported local pretrained model'}));
 expect(await screen.findByRole('heading',{name:'Fine-tune a local GPT-2 model'})).toBeVisible();
 expect(await screen.findByText('No configured local model sources')).toBeVisible();
 expectEveryControlExplained();
 expect(fetch.mock.calls.filter(([,i])=>i?.method==='POST')).toHaveLength(0);
});
it('opens the own Qwen examples page as a third origin without posting anything',async()=>{
 const fetch=fakeFetch({'/api/runs?read_only=true':{body:[]},'/api/datasets':{body:[]},'/api/fine-tuning/qwen/examples':{body:[]},'/api/fine-tuning/qwen/preparation':{body:{switch:false,available:false,reasons:[{code:'switch_off',message:'Preparation is off.'}],preparations:[],active:[],maximum_preview_rows:8}}});
 renderWithApp(<FineTuning/>,{path:'/train/fine-tune'});
 fireEvent.click(await screen.findByRole('button',{name:'Own chat examples for Qwen'}));
 expect(await screen.findByRole('heading',{name:'Prepare your own chat examples for Qwen'})).toBeVisible();
 expect(await screen.findByText('Preparation is off.')).toBeVisible();
 expectEveryControlExplained();
 expect(fetch.mock.calls.filter(([,i])=>i?.method==='POST')).toHaveLength(0);
});
