/**
 * The export status of one saved step (a chat lesson run's, or an own-examples run's), the
 * merge, convert and reference steps run from the app (server/modellab/tuning/chat_export_jobs.py)
 * and the explicit Ollama import (server/modellab/tuning/chat_export.py).
 */
import { api } from '../../api/client';
import { basePath } from './chatTuningApi';

export type StepState = 'absent' | 'ready' | 'invalid';
export interface Parity {max_abs:number;mean_abs:number;positions:number;top_id_differences:number}
export interface MergeStatus {state:StepState;reason?:string|null;step?:number;adapter_sha256?:string;
 variants?:Record<string,{bytes:number;sha256:string;tensors:number}>;
 merge_parity?:Parity&{tolerances:Record<string,number>;passed:boolean};tuned_versus_base?:Parity;
 coordinate?:{parameter:string;row:number;column:number;scale:number;b_times_a:number;base:number;merged:number}}
export interface GgufFile {bytes:number;sha256:string;seconds:number;present:boolean;passed:boolean;checks:{check:string;passed:boolean}[]}
export interface ConvertStatus {state:StepState;reason?:string|null;outtype?:string;files?:Record<string,GgufFile>;
 toolchain?:{url:string;tag:string;commit:string;licence:string};sandboxed?:boolean;coordinate?:{fp32:number;gguf:number}|null}
export interface ReferenceModel extends Parity {passed:boolean;prompt_ids_identical:boolean;pieces_rebuild_prompt:boolean;template_identical:boolean}
export interface ReferenceStatus {state:StepState;reason?:string|null;tolerances?:{max_abs:number;mean_abs:number;tie_margin:number};
 models?:Record<'base'|'merged',ReferenceModel>;update?:{fp32_top_changes:number;gguf_top_changes:number;same_positions:number}}
export interface CheckStatus {state:StepState;reason?:string|null;ollama_version?:string;date?:string;replies?:number;same?:number;your_store_unchanged?:boolean;template?:string|null}
export interface Imported {name:string;sha256:string;bytes:number;seconds:number;host:string;imported_at:string;remove:string}
export type ExportAction = 'merge'|'convert'|'reference';
export interface ExportJob {id:string;action:ExportAction;state:'running'|'stopping'|'completed'|'failed'|'stopped';stage:string;
 seconds:number;output_bytes:number;error:{code:string;message:string;hint?:string|null}|null;stop_requested:boolean}
export interface ExportStatus {run_id:string;step:number;folder:string;verified:boolean;
 actions:Record<ExportAction,{available:boolean;reason:string|null}>;job:ExportJob|null;
 tools:{state:'ready'|'missing'|'different';reason:string|null;folder?:string;tag?:string;commit?:string;licence?:string;reference?:boolean};
 merge:MergeStatus;convert:ConvertStatus;reference:ReferenceStatus;ollama_check:CheckStatus;
 ollama:{available:boolean;name:string;imported:Imported|null};
 commands:{merge:string;convert:string;reference:string;check:string;tools:string}}
export interface ImportPreview {name:string;exists:boolean;host:string;gguf:string;bytes:number;sha256:string;remove:string;modelfile:string}

/** Whose saved step: a chat lesson run, or an own-examples training run (behind the owner's switch). */
export type ExportSource = 'lesson'|'own';
const path = (id:string, step:number, source:ExportSource='lesson') => source==='own'
 ? `/api/fine-tuning/qwen/training/${encodeURIComponent(id)}/steps/${step}/export`
 : `${basePath}/runs/${id}/steps/${step}/export`;
export const exportKey = (id:string, step:number, source:ExportSource='lesson') =>
 source==='own' ? ['qwen-training', id, 'export', step] : ['runs',id,'chat-tuning','export',step];
export function exportQuery(id:string, step:number, source:ExportSource='lesson') {
 return {queryKey:exportKey(id,step,source), queryFn:({signal}:{signal:AbortSignal})=>api.get<ExportStatus>(path(id,step,source),{signal})};
}
export const startStep = (id:string, step:number, action:ExportAction, source:ExportSource='lesson') =>
 api.post<ExportJob>(`${path(id,step,source)}/steps/${action}`, {});
export const stopStep = (jobId:string) => api.post<ExportJob>(`${basePath}/export-jobs/${encodeURIComponent(jobId)}/stop`, {});
export const previewImport = (id:string, step:number, signal:AbortSignal, source:ExportSource='lesson') => api.post<ImportPreview>(path(id,step,source)+'/ollama-preview', {}, {signal});
export const runImport = (id:string, step:number, plan:ImportPreview, signal:AbortSignal, source:ExportSource='lesson') =>
 api.post<Imported>(path(id,step,source)+'/ollama-import', {name:plan.name, sha256:plan.sha256}, {signal});
