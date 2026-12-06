import type { ReactNode } from 'react';
import { useSearchParams } from 'react-router';
import { NativeFineTuning } from './NativeFineTuning';
import { Gpt2FineTuning } from './Gpt2FineTuning';
import './gpt2FineTuning.css';

/** Shared entry only; root registers it in the existing Fine-tune route. */
export function FineTuning({navigation}:{navigation?:ReactNode}={}){
 const [params,setParams]=useSearchParams();const local=params.get('origin')==='local';
 function choose(next:boolean){const query=new URLSearchParams(params);if(next)query.set('origin','local');else query.delete('origin');setParams(query);}
 const origin=<nav className="gpt2-origin" aria-label="Model origin"><button className="button" data-no-explain="navigation" aria-pressed={!local} onClick={()=>choose(false)}>Saved lab model</button><button className="button" data-no-explain="navigation" aria-pressed={local} onClick={()=>choose(true)}>Supported local pretrained model</button></nav>;
 const top=<>{navigation}{origin}</>;
 return <div className="gpt2-stack">{local?<Gpt2FineTuning navigation={top}/>:<NativeFineTuning navigation={top}/>}</div>;
}
