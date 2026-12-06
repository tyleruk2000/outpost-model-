import { api } from '../../api/client';
import type { RunInfo } from '../../api/types';
import type { AdmissionRequest, CompareRequest, ContinueRequest, JobInfo, PrepareRequest, PublicationRecoveryRequest, PublicationRequest, PublicationState, ScanRequest, SavedReadRequest, SavedStateInfo, SourceInfo, StartRequest } from './gpt2Types';
const root='/api/fine-tuning/gpt2';
const post=<T,>(path:string,body:unknown,signal?:AbortSignal):Promise<T>=>api.postJsonText(path,body,{signal,cache:'no-store'}).then(JSON.parse);
export const gpt2Api={
 saved:(id:string,body:SavedReadRequest,signal:AbortSignal)=>post<SavedStateInfo>(`${root}/runs/${encodeURIComponent(id)}/saved`,body,signal),
 publication:(id:string,body:PublicationRequest,signal:AbortSignal)=>post<PublicationState>(`${root}/runs/${encodeURIComponent(id)}/publication`,body,signal),
 finishPublication:(id:string,body:PublicationRecoveryRequest,signal:AbortSignal)=>post<PublicationState>(`${root}/runs/${encodeURIComponent(id)}/publication/finish`,body,signal),
 sources:(signal:AbortSignal)=>api.get<SourceInfo[]>(`${root}/sources`,{signal}),
 scan:(body:ScanRequest,signal:AbortSignal)=>post<JobInfo>(`${root}/scan`,body,signal),
 admit:(body:AdmissionRequest,signal:AbortSignal)=>post<JobInfo>(`${root}/admit`,body,signal),
 prepare:(body:PrepareRequest,signal:AbortSignal)=>post<JobInfo>(`${root}/prepare`,body,signal),
 start:(body:StartRequest,signal:AbortSignal)=>post<RunInfo>(`${root}/runs`,body,signal),
 compare:(body:CompareRequest,signal:AbortSignal)=>post<JobInfo>(`${root}/compare`,body,signal),
 continue:(run:string,body:ContinueRequest,signal:AbortSignal)=>post<RunInfo>(`/api/runs/${encodeURIComponent(run)}/continue`,body,signal),
 job:(id:string,confirm:boolean,signal:AbortSignal)=>api.get<JobInfo>(`${root}/jobs/${encodeURIComponent(id)}?confirm_private=${confirm}`,{signal}),
 stopJob:(id:string,confirm:boolean,signal:AbortSignal)=>post<JobInfo>(`${root}/jobs/${encodeURIComponent(id)}/stop?confirm_private=${confirm}`,{},signal),
};
export function waitForPoll(signal:AbortSignal,ms=500):Promise<void>{
 return new Promise((resolve,reject)=>{
  if(signal.aborted){reject(signal.reason);return;}
  const abort=()=>{clearTimeout(timer);reject(signal.reason);};
  const timer=setTimeout(()=>{signal.removeEventListener('abort',abort);resolve();},ms);
  signal.addEventListener('abort',abort,{once:true});
 });
}
