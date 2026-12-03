import { boundedStep, caseId, runId } from './chatTuningApi';
export type Mode='learn'|'explore'|'inspect';
export function lessonSelection(params:URLSearchParams){
 const run=params.get('run')??'', step=params.get('step')??'', selectedCase=params.get('case')??'', position=params.get('position')??'', mode=params.get('mode')??'learn';
 const valid=(!run||runId(run))&&(!step||boundedStep(step))&&(!selectedCase||caseId(selectedCase))&&(!position||(/^(0|[1-9][0-9]{0,2})$/.test(position)&&Number(position)<128))&&['learn','explore','inspect'].includes(mode)&&(!step||!!run);
 return {run,step,selectedCase,position,mode:mode as Mode,valid};
}
export function chatTuningPath(run:string,step?:number){const params=new URLSearchParams({run});if(step!==undefined)params.set('step',String(step));return '/train/chat-tuning?'+params;}
/** Only public selection coordinates survive navigation; acknowledgement is never persisted. */
export function lessonSearch(params:URLSearchParams,changes:Record<string,string>){const next=new URLSearchParams();for(const key of ['run','step','case','position','mode']){const value=params.get(key);if(value!==null)next.set(key,value);}for(const [key,value] of Object.entries(changes)){if(value)next.set(key,value);else next.delete(key);}return next;}
