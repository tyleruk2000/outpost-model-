import { api } from '../../api/client';
import type { RunInfo, SavedModelFormat } from '../../api/types';
import type { ModelManifest } from '../microscope/modelState';
export interface NativeSelection { run_id:string; step:number; format:SavedModelFormat; expected_revision:string; dataset_id:string; confirm_private:boolean }
type Bounds = {min:number;max:number};
export interface NativePreview {
 version:1; source:ModelManifest; dataset:{id:string;name:string;private:boolean};
 input_evidence:{version:number;dataset_id:string;dataset_fingerprint:string;tokeniser_id:string;tokeniser_sha256:string;splits:Record<'train'|'val',{text_sha256:string;ids_sha256:string;tokens:number}>};
 privacy:{parent_private:boolean;dataset_private:boolean;private:boolean};
 recipe:{objective:string;optimiser:string;start_step:number;device:string;steps:Bounds;learning_rate:Bounds;seed:Bounds;batch_size:number;sampling:string;unknown_tokens:string;min_known_targets_per_split:number;checkpoint_interval:number};
 parent_training_overlap:'unknown'; available:boolean; preparation_id:string|null;
 split_preview:Record<'train'|'val',{tokens:number;unknown_tokens:number;known_target_tokens:number;first_pairs:{position:number;input:{id:number;text:string;unknown:boolean};target:{id:number;text:string;unknown:boolean}}[]}>;
 unavailable:{code:string;message:string;hint:string}[];
}
export const previewNative = async (selection:NativeSelection,signal:AbortSignal):Promise<NativePreview> => JSON.parse(await api.postJsonText('/api/fine-tuning/native/preview',selection,{signal,cache:'no-store'}));
export const startNative = async (selection:NativeSelection, preparation_id:string, values:{steps:number;learning_rate:number;seed:number},signal:AbortSignal):Promise<RunInfo> => JSON.parse(await api.postJsonText('/api/fine-tuning/native/runs',{...selection,preparation_id,...values},{signal,cache:'no-store'}));
export function fineTunePath(run:string,step:number,format:SavedModelFormat) {return `/train/fine-tune?${new URLSearchParams({run,step:String(step),format})}`;}
