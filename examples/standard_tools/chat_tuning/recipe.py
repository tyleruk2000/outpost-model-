"""Fixed FP32 Qwen3 + named q/v LoRA recipe, using accepted pilot mathematics."""
import importlib.metadata
import os
import sys
import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig,TaskType,get_peft_model
from .common import policy
from .maths import architecture,tensor_digest,step_model,AcceleratorSamples

class Recipe:
    def __init__(self,base_dir,device,recipe):
        frozen=policy()
        if recipe!=frozen['recipe'] or device not in ('cpu','mps'):raise ValueError('unapproved recipe or device')
        versions={k:importlib.metadata.version(k) for k in frozen['runtime'] if k!='python'}
        if versions!={k:v for k,v in frozen['runtime'].items() if k!='python'} or f'{sys.version_info.major}.{sys.version_info.minor}'!=frozen['runtime']['python']:
            raise ValueError('runtime mismatch')
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')!='0':raise ValueError('MPS fallback must be disabled')
        if device=='mps' and not torch.backends.mps.is_available():raise ValueError('native MPS unavailable')
        torch.set_num_threads(4);torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(device=='cpu');torch.manual_seed(0)
        if device=='mps':torch.mps.manual_seed(0)
        self.samples=AcceleratorSamples(device=='mps');self.samples.__enter__()
        try:
            base=AutoModelForCausalLM.from_pretrained(base_dir,local_files_only=True,trust_remote_code=False,
                use_safetensors=True,attn_implementation='eager',dtype=torch.float32)
            if type(base).__name__!='Qwen3ForCausalLM':raise ValueError('unexpected model class')
            base.config.use_cache=False
            self.inventory=architecture(base,base_dir/'model.safetensors')
            self.model=get_peft_model(base,LoraConfig(task_type=TaskType.CAUSAL_LM,**recipe['adapter'])).to(device).train()
            if base.get_input_embeddings().weight is not base.get_output_embeddings().weight:raise ValueError('live weight tie lost')
            self.named={n:p for n,p in self.model.named_parameters() if p.requires_grad}
            expected={f'base_model.model.model.layers.{layer}.self_attn.{projection}.lora_{arm}.default.weight' for layer in range(28) for projection in ('q_proj','v_proj') for arm in ('A','B')}
            if set(self.named)!=expected or sum(p.numel() for p in self.named.values())!=1146880:
                raise ValueError('adapter inventory mismatch')
            if any((p.device.type,p.dtype)!=(device,torch.float32) for p in self.model.parameters()):raise ValueError('weight placement mismatch')
            self.frozen={n:p for n,p in self.model.named_parameters() if not p.requires_grad}
            self.base_digest=tensor_digest(self.frozen)
            self.optimizer=torch.optim.AdamW(self.named.values(),**{**recipe['adamw'],'betas':tuple(recipe['adamw']['betas'])})
            self.device=device;self.step=0;self.capture=None;self.last=None
        except BaseException:
            self.samples.__exit__();raise
    def update(self,row):
        if self.step>=12:raise ValueError('fixed update ceiling')
        self.last=step_model(self.model,self.named,self.optimizer,row,self.step+1,self.device,self.samples)
        self.step+=1
        if self.last['capture'] is not None:self.capture=self.last['capture']
        return self.last
    def close(self):
        self.samples.__exit__()
        if tensor_digest(self.frozen)!=self.base_digest:raise ValueError('frozen base changed')
        readings=self.samples.samples
        return {'frozen_parameters_digest':self.base_digest,'adapter_digest':tensor_digest(self.named),
                'mps_sample_count':self.samples.total_count,
                'peak_sampled_mps_driver_bytes':self.samples.peak_driver_bytes if readings else None,
                'peak_sampled_mps_active_bytes':self.samples.peak_active_bytes if readings else None,
                'mps_recommended_max_bytes':readings[-1]['recommended_max_bytes'] if readings else None}

def open_recipe(base_dir,device,recipe):return Recipe(base_dir,device,recipe)
