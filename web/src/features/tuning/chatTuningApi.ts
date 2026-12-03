/** The frozen v1 wire records. No example replies or synthetic measurements ship here. */
import { api, ApiError } from '../../api/client';
import type { RunInfo } from '../../api/types';
export type Device = 'cpu' | 'mps';
export interface AuthoredRow {id:string; family:string; split:string; passages:{marker:string;text:string}[]; system:string; question:string; reference:string; rubric_case:string}
export interface AssetStatus {status:'missing'|'candidate'|'ready'|'invalid';upstream_revision:string;bytes:number;licence:string;asset_revision:string|null}
export interface DeviceCheck {
 scope:'queue-eligibility-only';system:'Darwin';machine:'arm64';macos_version:'15.6.1';hardware:'Apple M2 Max';device:Device;observed_device:Device;dtype:'float32';probe_result:number;
 app_instance_revision:string;source_revision:string;probe_revision:string;numerical_history_revision:string;runtime_revision:string;guard_policy_revision:string;profile_revision:string;session_revision:string;evidence_revision:string;asset_revision:string;
 native_device_verified:boolean;guard_boundary_verified:boolean;parent_backstop_verified:boolean;resource_checks_verified:boolean;model_opened:boolean;training_performed:boolean;inference_available:boolean;
}
export interface DeviceStatus {device:Device;status:'unavailable'|'ready';reason:string;resource_scope:string;evidence_revision:string|null;runtime_revision:string|null;guard_revision:string|null;check:DeviceCheck|null}
export interface Setup {fixture:{version:string;revision:string;rows:AuthoredRow[]};assets:AssetStatus;training_tools:'unavailable'|'ready';devices:DeviceStatus[]}
export interface TokenSources {byte_length:number;intersections:{role:string;source:string;token_start:number;token_end:number;passage_marker:string|null;start:number;end:number}[]}
export interface PreparedRow {id:string;split:string;input_ids:number[];pieces:string[];spans:TokenSources[];labels:number[];assistant_start:number;assistant_end:number}
export interface Preparation {preparation_revision:string;asset_revision:string;fixture_revision:string;tokeniser_revision:string;template_revision:string;generation_revision:string;rows:PreparedRow[];omitted:{id:string;reason:string}[]}
export interface Identity {asset_revision:string;preparation_revision:string;fixture_revision:string;rubric_revision:string;tokeniser_revision:string;template_revision:string;generation_revision:string;train_order_revision:string;split_revision:string;runtime_revision:string;guard_revision:string;recipe_revision:string;objective:string;device:Device}
export interface RunEvidence {run_id:string;identity:Identity;revision:string;saved_steps:number[];comparison_status:string;comparison_reason:string|null;model_observation:NativeOpenObservation|null;model_observation_unavailable_reason:string|null}
export interface Coordinate {parameter:string;shape:number[];indices:number[];target_position:number;target_token_id:number;before:number;raw_gradient:number;clip_scale:number;effective_gradient:number;first_moment:number;second_moment:number;optimiser_step:number;after:number;probability_before:number;probability_after:number}
export interface StepEvidence {checkpoint:{run_id:string;step:number;next_cursor:number;identity:Identity;checkpoint_revision:string;format:'safetensors';optimiser:'empty'|'adamw';capture:Coordinate|null;capture_unavailable_reason:string|null;file_bytes:number|null;file_bytes_unavailable_reason:string|null};row:PreparedRow|null;targets:{target_position:number;predicted_by:number;token_id:number;probability:number;nll:number}[];native_loss:number|null;unavailable_reason:string|null;resources:{child_rss_bytes:number;mps_driver_bytes:number|null;mps_active_bytes:number|null;elapsed_seconds:number;sample_interval_ms:number;device:Device}|null}
export interface ObservedInput {rendered_prompt:string;input_ids:number[];prompt_revision:string;ids_revision:string;template_revision:string;tokeniser_revision:string}
export interface ReplyArm {status:'complete'|'incomplete'|'timeout'|'stopped'|'unavailable';reply:string|null;reason:string|null;loss:number|null;valid_labels:number;scores:Record<string,string>|null;scores_unavailable_reason:string|null;loss_unavailable_reason:string|null}
export interface ComparedCase {id:string;split:string;base_input:ObservedInput|null;tuned_input:ObservedInput|null;base:ReplyArm;tuned:ReplyArm}
export interface Comparison {run_id:string;receipt_revision:string;identity:Identity;final_step:number;checkpoint_revision:string;evaluated_runtime_revision:string;decoding_revision:string;cases:ComparedCase[];split_metrics:{split:string;arm:string;contributing_rows:number;contributing_labels:number;row_mean_loss:number|null;token_mean_loss:number|null;unavailable_reason:string|null}[]}
export interface ComparisonResponse {run_id:string;status:'pending'|'running'|'failed'|'available';reason:string|null;result:Comparison|null}
export const digest = (value:string) => /^[0-9a-f]{64}$/.test(value);
export const runId = (value:string) => /^[0-9a-f]{12}$/.test(value);
export const boundedStep = (value:string) => /^(0|[1-9][0-9]?)$/.test(value) && Number(value)<=40;
export const caseId = (value:string) => /^[a-z][a-z0-9-]{0,47}$/.test(value);
export const basePath='/api/chat-tuning';
/** This is historical queue eligibility, never live training or inference authority. */
export function checkedDevice(a:DeviceCheck|undefined|null):a is DeviceCheck {
 return !!a && a.scope==='queue-eligibility-only' && a.system==='Darwin' && a.machine==='arm64' && a.macos_version==='15.6.1' && a.hardware==='Apple M2 Max' && a.device===a.observed_device && a.dtype==='float32' && Number.isFinite(a.probe_result)
  && [a.app_instance_revision,a.source_revision,a.probe_revision,a.numerical_history_revision,a.runtime_revision,a.guard_policy_revision,a.profile_revision,a.session_revision,a.evidence_revision,a.asset_revision].every(digest)
  && a.native_device_verified===true && a.guard_boundary_verified===true && a.parent_backstop_verified===true && a.resource_checks_verified===true && a.model_opened===false && a.training_performed===false && a.inference_available===false;
}
export function deviceReady(d:DeviceStatus) {const a=d.check;return d.status==='ready' && checkedDevice(a) && a.device===d.device && a.evidence_revision===d.evidence_revision && a.runtime_revision===d.runtime_revision && a.profile_revision===d.guard_revision;}
export const setupQuery={queryKey:['chat-tuning','setup'],queryFn:({signal}:{signal:AbortSignal})=>api.get<Setup>(basePath+'/setup',{signal})};
export function evidenceQuery(id:string) {return {queryKey:['runs',id,'chat-tuning'],queryFn:async({signal}:{signal:AbortSignal})=>{const r=await api.get<RunEvidence>(basePath+'/runs/'+id,{signal});if(r.run_id!==id||!digest(r.revision)||(r.model_observation&&(r.model_observation.run_id!==id||!sameIdentity(r.model_observation.identity,r.identity))))throw changed();return r;}};}
export function stepQuery(id:string,step:number,revision:string,identity?:Identity){return {queryKey:['runs',id,'chat-tuning','step',step,revision],queryFn:async({signal}:{signal:AbortSignal})=>{const r=await api.get<StepEvidence>(`${basePath}/runs/${id}/steps/${step}?revision=${revision}`,{signal});if(r.checkpoint.run_id!==id||r.checkpoint.step!==step||!sameIdentity(r.checkpoint.identity,identity))throw changed();return r;}};}
export function comparisonQuery(id:string,identity?:Identity){return {queryKey:['runs',id,'chat-tuning','comparison'],queryFn:async({signal}:{signal:AbortSignal})=>{const r=await api.get<ComparisonResponse>(`${basePath}/runs/${id}/comparison`,{signal});if(r.run_id!==id||(r.result&&(r.result.run_id!==id||!sameIdentity(r.result.identity,identity))))throw changed();return r;}};}
function sameIdentity(a:Identity,b?:Identity){return !!b && (Object.keys(b) as (keyof Identity)[]).every(k=>a[k]===b[k]);}
export function changed(){return new ApiError({status:409,code:'chat_evidence_changed',message:'Saved evidence changed. Reopen it explicitly to read the current revision.'});}
export const useLocal=(signal:AbortSignal)=>api.post<AssetStatus>(basePath+'/assets/use-local',{}, {signal});
export const download=(signal:AbortSignal)=>api.post<{group_id:string;job_id:string;download_ids:string[];status:'queued'}>(basePath+'/assets/download',{acknowledge:true},{signal});
export const prepare=(revision:string,signal:AbortSignal)=>api.post<Preparation>(basePath+'/prepare',{asset_revision:revision},{signal});
export const start=(revision:string,device:Device,signal:AbortSignal)=>api.post<RunInfo>(basePath+'/runs',{preparation_revision:revision,device},{signal});

export interface NativeOpenObservation {
 run_id:string;identity:Identity;observation_revision:string;source_revision:string;frozen_parameters_digest:string;
 inventory:{architecture:'Qwen3ForCausalLM';layers:number;hidden_size:number;vocab_size:number;head_dim:number;query_heads:number;key_value_heads:number;stored_dtype_elements:{BF16:number};stored_tensor_count:number;unique_live_elements:number;live_named_elements_including_alias:number;unique_live_tensors:number;tied_live_names:string[];tied_live_object_and_storage:boolean;stored_tied_aliases:Record<string,{dtype:'BF16';shape:number[];data_offsets:number[]}>};
 adapter_inventory:{trainable_tensors:number;trainable_elements:number;dtype:'float32';device:Device;named_shapes:Record<string,number[]>};
}
export async function checkDevice(asset_revision:string,device:Device,signal:AbortSignal){
 const check=await api.post<DeviceCheck>(basePath+'/devices/check',{asset_revision,device},{signal});
 if(!checkedDevice(check)||check.asset_revision!==asset_revision||check.device!==device)throw new ApiError({status:409,code:'device_check_changed',message:'The device check did not match this selection. Refresh local readiness and check again.'});
 return check;
}
