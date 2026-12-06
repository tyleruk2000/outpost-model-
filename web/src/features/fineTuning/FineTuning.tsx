import type { ReactNode } from 'react';
import { useSearchParams } from 'react-router';
import { NativeFineTuning } from './NativeFineTuning';
import { Gpt2FineTuning } from './Gpt2FineTuning';
import { QwenOwnExamples } from './QwenOwnExamples';
import './gpt2FineTuning.css';

/** Shared entry only; root registers it in the existing Fine-tune route. */
export function FineTuning({navigation}:{navigation?:ReactNode}={}){
 const [params,setParams]=useSearchParams();const origin_=params.get('origin');const local=origin_==='local',qwen=origin_==='qwen';
 function choose(next:''|'local'|'qwen'){const query=new URLSearchParams(params);if(next)query.set('origin',next);else query.delete('origin');setParams(query);}
 const origin=<nav className="gpt2-origin" aria-label="Model origin"><button className="button" data-no-explain="navigation" aria-pressed={!local&&!qwen} onClick={()=>choose('')}>Saved lab model</button><button className="button" data-no-explain="navigation" aria-pressed={local} onClick={()=>choose('local')}>Supported local pretrained model</button><button className="button" data-no-explain="navigation" aria-pressed={qwen} onClick={()=>choose('qwen')}>Own chat examples for Qwen</button></nav>;
 const top=<>{navigation}{origin}</>;
 return <div className="gpt2-stack">{qwen?<QwenOwnExamples navigation={top}/>:local?<Gpt2FineTuning navigation={top}/>:<NativeFineTuning navigation={top}/>}</div>;
}
