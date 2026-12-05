import { expect, test, type APIRequestContext } from '@playwright/test';
import { createHash } from 'node:crypto';
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { execFileSync } from 'node:child_process';
import type { RunInfo } from '../web/src/api/types';
import type { NativePreview } from '../web/src/features/fineTuning/nativeApi';
function inventory(root:string):Record<string,string> { const out:Record<string,string>={}; function walk(dir:string){for(const e of readdirSync(dir,{withFileTypes:true})){const path=join(dir,e.name);if(e.isDirectory())walk(path);else out[path.slice(root.length)]=createHash('sha256').update(readFileSync(path)).digest('hex');}}walk(root);return out; }
async function post(request:APIRequestContext,path:string,data:unknown) {const r=await request.post(path,{data});expect(r.ok(),await r.text()).toBe(true);return r.json();}
test('real native child keeps the parent, shows actual original IDs and compares child zero with its final weights',async({page,request,baseURL},info)=>{
 test.setTimeout(120_000);
 const errors:string[]=[];page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
 await page.route('**/*',route=>new URL(route.request().url()).origin===new URL(baseURL!).origin?route.continue():route.abort());
 const source=await post(request,'/api/datasets',{name:'Original alphabet',sources:[{type:'text',title:'Original notes',text:'abcdef '.repeat(500)}]});
 await expect.poll(async()=>(await(await request.get(`/api/datasets/${source.id}`)).json()).status).toBe('ready');
 const tokeniser=await post(request,'/api/tokenisers',{dataset_id:source.id,type:'char'});
 await expect.poll(async()=>(await(await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe('ready');
 const parent=await post(request,'/api/runs',{kind:'gpt',config:{dataset_id:source.id,tokeniser_id:tokeniser.id,n_layer:1,n_head:2,n_embd:16,block_size:8,dropout:0.35,batch_size:2,steps:2,learning_rate:0.003,warmup_steps:0,weight_decay:0.1,grad_clip:1,seed:0,sampling:'random',eval_interval:2,checkpoint_interval:2,snapshot_interval:1,sample_prompt:'abc',device:'cpu',save_initial:true}});
 await expect.poll(async()=>(await(await request.get(`/api/runs/${parent.id}`)).json()).status).toBe('finished');
 const notes=await post(request,'/api/datasets',{name:'New alphabet notes',sources:[{type:'text',title:'New notes',text:'fed cba ☀ '.repeat(300)}]});
 await expect.poll(async()=>(await(await request.get(`/api/datasets/${notes.id}`)).json()).status).toBe('ready');
 const data=process.env.MODELLAB_E2E_DATA!;const parentDir=join(data,'runs',parent.id);const before=inventory(parentDir);
 const writes:string[]=[];page.on('request',r=>{if(r.method()==='POST')writes.push(new URL(r.url()).pathname);});
 await page.setViewportSize({width:1440,height:1000});
 await page.goto(`/train/fine-tune?run=${parent.id}&step=1&format=snapshot&dataset=${notes.id}`);
 await expect(page).toHaveTitle('Fine-tune a saved model · Model lab');
 const previewButton=page.getByRole('button',{name:'Preview new text',exact:true});await expect(previewButton).toBeEnabled();expect(writes).toEqual([]);
 const previewResponse=page.waitForResponse(r=>r.url().endsWith('/api/fine-tuning/native/preview'));
 await previewButton.press('Enter');const preview:NativePreview=await(await previewResponse).json();expect(preview.available).toBe(true);
 const table=page.getByRole('table',{name:'Training input and next pieces'});
 await expect(table).toBeVisible();
 for(const pair of preview.split_preview.train.first_pairs){const cells=table.locator('tbody tr').nth(pair.position);await expect(cells.locator('td').nth(0)).toHaveText(String(pair.input.id));await expect(cells.locator('td').nth(2)).toHaveText(String(pair.target.id));}
 await expect(page.getByText(`${preview.split_preview.train.tokens} tokens · ${preview.split_preview.train.unknown_tokens} unknown · ${preview.split_preview.train.known_target_tokens} known next-piece targets.`)).toBeVisible();
 for(const width of [1440,390])for(const theme of ['Light','Dark']){await page.setViewportSize({width,height:1000});await page.getByRole('button',{name:theme,exact:true}).press('Enter');await expect.poll(()=>page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);await page.evaluate(()=>window.scrollTo(0,0));await page.screenshot({path:info.outputPath(`preview-${width}-${theme}.png`),fullPage:true});}
 await page.getByLabel('Updates',{exact:true}).fill('4');
 const startResponse=page.waitForResponse(r=>r.url().endsWith('/api/fine-tuning/native/runs'));await page.getByRole('button',{name:'Start new learning run',exact:true}).press('Enter');const child:RunInfo=await(await startResponse).json();
 await expect.poll(async()=>(await(await request.get(`/api/runs/${child.id}`)).json()).status).toBe('finished');
 await page.goto(`/train/fine-tune?child=${child.id}`);const afterNavigation=writes.length;
 await expect(page.getByRole('button',{name:'Verify before and after',exact:true})).toBeVisible();expect(writes.length).toBe(afterNavigation);
 await page.getByRole('button',{name:'Verify before and after',exact:true}).press('Enter');
 await page.getByLabel('Maximum held-back targets',{exact:true}).fill('8');
 const matchedResponse=page.waitForResponse(r=>r.url().endsWith('/api/model-prompt/score-matched'));
 await page.getByRole('button',{name:'Score the matched validation prefix',exact:true}).press('Enter');const matched=await(await matchedResponse).json();
 expect(matched.primary.source.step).toBe(0);expect(matched.comparison.source.step).toBe(4);expect(matched.primary.source.run_id).toBe(child.id);
 await expect(page.getByRole('region',{name:'Validation score A'})).toContainText(String(Number(matched.primary.mean_nats_per_target.toPrecision(6))));
 for(const width of [1440,390])for(const theme of ['Light','Dark']){await page.setViewportSize({width,height:1000});await page.getByRole('button',{name:theme,exact:true}).press('Enter');await expect.poll(()=>page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);await page.evaluate(()=>window.scrollTo(0,0));await page.screenshot({path:info.outputPath(`comparison-${width}-${theme}.png`),fullPage:true});}
 await page.getByLabel('Text for both models', { exact: true }).fill('abc');
 const promptResponses:unknown[]=[];page.on('response',async response=>{if(response.url().endsWith('/api/model-prompt/observe'))promptResponses.push(await response.json());});
 await page.getByRole('button',{name:'Compare this input',exact:true}).press('Enter');await expect.poll(()=>promptResponses.length).toBe(2);
 expect(writes.some(path=>path.endsWith('/generate'))).toBe(false);
 await page.goto(`/train/fine-tune?run=${parent.id}&step=1&format=snapshot&dataset=${notes.id}`);
 await page.getByRole('button',{name:'Preview new text',exact:true}).press('Enter');await page.getByLabel('Updates',{exact:true}).fill('1000');
 const stoppingResponse=page.waitForResponse(r=>r.url().endsWith('/api/fine-tuning/native/runs'));
 await page.getByRole('button',{name:'Start new learning run',exact:true}).press('Enter');const stoppingChild:RunInfo=await(await stoppingResponse).json();
 await page.getByRole('button',{name:'Stop child run',exact:true}).press('Enter');
 await expect.poll(async()=>(await(await request.get(`/api/runs/${stoppingChild.id}`)).json()).status).toBe('stopped');
 const stopped=await(await request.get(`/api/runs/${stoppingChild.id}`)).json();expect(stopped.checkpoints.length).toBeGreaterThan(0);
 await page.goto(`/train/fine-tune?child=${stoppingChild.id}`);const passive=writes.length;
 await expect(page.getByRole('region',{name:'Fine-tuning before and after'})).toContainText('stopped');expect(writes.length).toBe(passive);
 await page.goto(`/train/fine-tune?run=${parent.id}&step=999&format=snapshot&dataset=${notes.id}`);
 await expect(page.getByRole('button',{name:'Preview new text',exact:true})).toBeDisabled();
 expect(inventory(parentDir)).toEqual(before);
 const proof=execFileSync('../server/.venv/bin/python',['-c',`import json,sys,torch\nfrom pathlib import Path\np=Path(sys.argv[1]);parent=torch.load(p/'runs'/sys.argv[2]/'snapshots/step_1.pt',map_location='cpu',weights_only=True);zero=torch.load(p/'runs'/sys.argv[3]/'checkpoints/step_0.pt',map_location='cpu',weights_only=True);final=torch.load(p/'runs'/sys.argv[3]/'checkpoints/step_4.pt',map_location='cpu',weights_only=True)\nequal=all(torch.equal(parent['model'][k],v) for k,v in zero['model'].items());changed=[k for k,v in zero['model'].items() if not torch.equal(v,final['model'][k])];assert equal;assert changed;assert len(zero['optimiser']['state'])==0;assert parent['tokeniser_bytes']==zero['tokeniser_bytes'];print(json.dumps({'child_zero_equals_parent':equal,'changed_arrays':changed,'fresh_optimiser_records':len(zero['optimiser']['state']),'original_dictionary_unchanged':True}))`,data,parent.id,child.id],{encoding:'utf8'});
 writeFileSync(info.outputPath('native-browser-evidence.json'),JSON.stringify({preview,matched,parentHashes:before,child:child.id,stopped,promptResponses,proof,writes},null,2));
 expect(errors).toEqual([]);
});
