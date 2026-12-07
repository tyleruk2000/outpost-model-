"""Versioned CPU-only prose LoRA proof; no app or hardware readiness claim."""
from dataclasses import asdict, dataclass
from contextlib import contextmanager
import importlib.metadata
import math
import sys

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load
from transformers import GPT2LMHeadModel

from .inputs import (RECIPE_JSON, BaseReceipt, Preparation, _checked_config,
                     _decode, _digest, _file, _json)

# Sampling and execution details supplement, never change, the admitted recipe.
EXECUTION = {'version': 'gpt2-checkpoint-v1', 'sampler': 'torch-randint-with-replacement-v1',
             'attention': 'eager', 'loss': 'target-weighted-next-token-v1'}
# Before each AdamW step the adapter gradients are scaled together so their combined
# (L2) norm is at most this, as the lab's own Train does with its default of 1.0.
# The learning rate is the same for every update (RECIPE_JSON says 'constant').
CLIP_NORM = 1.0


@contextmanager
def _cpu_float32():
    """The optional worker owns one recipe at a time; restore caller defaults."""
    previous=torch.get_default_dtype()
    previous_threads=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.set_default_dtype(torch.float32)
        with torch.device("cpu"):
            yield
    finally:
        torch.set_default_dtype(previous)
        torch.set_num_threads(previous_threads)


def runtime():
    return (('python',sys.version.split()[0]),)+tuple((n,importlib.metadata.version(n)) for n in ('torch','transformers','tokenizers','peft','safetensors'))


def validate_inputs(base, preparation):
    if base.runtime != runtime() or base.recipe_json != RECIPE_JSON:
        raise ValueError('Runtime or recipe identity differs')
    manifest={'files':[(f.name,f.length,f.sha256) for f in base.files], 'runtime':base.runtime,'recipe':RECIPE_JSON}
    if (base.digest != _digest(_json(manifest).encode())
        or any(f.length != len(f.data) or f.sha256 != _digest(f.data) for f in base.files)
        or preparation.base_digest != base.digest):
        raise ValueError('Base identity differs')
    manifest={'base':base.digest,'documents':[asdict(d) for d in preparation.train+preparation.validation],
              'exclusions':[asdict(e) for e in preparation.excluded], 'windows':[asdict(w) for w in preparation.windows],
              'scope':preparation.base_training_scope,'split_seed':42}
    if preparation.digest != _digest(_json(manifest).encode()):
        raise ValueError('Preparation identity differs')
    config=_checked_config(_decode(_file(base,'config.json')))
    if base.config_json != _json(_decode(_file(base,'config.json'))): raise ValueError('Config identity differs')
    if not preparation.train_targets or not preparation.validation_targets:
        raise ValueError('Both scored splits required')
    for w in preparation.windows:
        if (w.split not in {'train','validation'} or not 2<=len(w.ids)<=base.block_size
            or w.labels != w.ids or w.targets!=len(w.ids)-1
            or any(type(i)!=int or not 0<=i<config.vocab_size for i in w.ids)):
            raise ValueError('Invalid prepared window')
    for split in ('train','validation'):
        if sum(w.targets for w in preparation.windows if w.split==split)!=getattr(preparation,split+'_targets'):
            raise ValueError('Target count differs')
    return config


@dataclass(frozen=True)
class UpdateReceipt:
    step: int
    windows: tuple[int,...]
    targets: int
    loss: float
    target_id: int
    target_probability: float
    target_loss: float
    math: dict


class Recipe:
    @_cpu_float32()
    def __init__(self,base,preparation,seed,learning_rate):
        self.base=base; self.preparation=preparation
        self.seed=seed; self.learning_rate=learning_rate; self.step=0
        config=validate_inputs(base,preparation)
        config._attn_implementation='eager'
        # Each recipe owns its RNG stream. No model construction or update consumes
        # the caller's global stream; CPU fork_rng restores it even on exceptions.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model=GPT2LMHeadModel(config)
            weights=load(_file(base,'model.safetensors'))
            weights['lm_head.weight']=weights['transformer.wte.weight']
            model.load_state_dict(weights,strict=True)
            self.model=get_peft_model(model,LoraConfig(r=4,lora_alpha=8,target_modules=['c_attn'],
                fan_in_fan_out=True,bias='none',lora_dropout=0.0,task_type='CAUSAL_LM'))
            self.cpu_rng=torch.get_rng_state().clone()
        self.parameters=dict((n,p) for n,p in self.model.named_parameters() if p.requires_grad)
        if not self.parameters or any('lora_' not in n for n in self.parameters): raise ValueError('Unexpected trainable parameters')
        self.optimiser=torch.optim.AdamW(self.parameters.values(),lr=learning_rate,betas=(.9,.999),eps=1e-8,
            weight_decay=.01,amsgrad=False,foreach=False,fused=False,maximize=False,capturable=False,differentiable=False)
        self.sampler=torch.Generator(device='cpu').manual_seed(seed)
        self.train_windows=tuple(w for w in preparation.windows if w.split=='train')

    def batch(self,windows):
        width=max(len(w.ids) for w in windows)
        ids=torch.full((len(windows),width),self.base.pad_id,dtype=torch.long,device="cpu")
        labels=torch.full_like(ids,-100); mask=torch.zeros_like(ids)
        for i,w in enumerate(windows):
            ids[i,:len(w.ids)]=torch.tensor(w.ids,device="cpu")
            labels[i,:len(w.ids)]=torch.tensor(w.labels,device="cpu")
            mask[i,:len(w.ids)]=1
        return ids,labels,mask

    @_cpu_float32()
    def update(self):
        if self.step>=1000: raise ValueError('Completed-step limit reached')
        indices=tuple(torch.randint(len(self.train_windows),(4,),generator=self.sampler,device="cpu").tolist())
        windows=[self.train_windows[i] for i in indices]
        ids,labels,mask=self.batch(windows)
        self.model.train(); self.optimiser.zero_grad(set_to_none=True)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.cpu_rng)
            result=self.model(input_ids=ids,attention_mask=mask,labels=labels,use_cache=False)
            loss=result.loss
            if not torch.isfinite(loss): raise ValueError('Non-finite training loss')
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in self.parameters.values()):
                raise ValueError('Invalid adapter gradient')
            norm=float(torch.nn.utils.clip_grad_norm_(list(self.parameters.values()),CLIP_NORM,
                foreach=False,error_if_nonfinite=True))
            selected=next(((n,p) for n,p in self.parameters.items() if torch.count_nonzero(p.grad)),None)
            if selected is None: raise ValueError('No observed adapter gradient')
            name,p=selected; index=int(torch.nonzero(p.grad.flatten(),as_tuple=False)[0,0])
            state=self.optimiser.state.get(p,{})
            operand={'name':name,'index':index,'before':p.flatten()[index].item(),'gradient':p.grad.flatten()[index].item(),
                'moment_before':state['exp_avg'].flatten()[index].item() if state else 0.,
                'variance_before':state['exp_avg_sq'].flatten()[index].item() if state else 0.,
                'gradient_norm':norm,'clipped':norm>CLIP_NORM}
            self.optimiser.step()
            operand['after']=p.flatten()[index].item()
            if any(not torch.isfinite(p).all() for p in self.parameters.values()): raise ValueError('Non-finite adapter')
            self.cpu_rng=torch.get_rng_state().clone()
        self.step+=1
        target=labels[0,1].item(); log_probs=result.logits[0,0].detach().log_softmax(-1)
        return UpdateReceipt(self.step,indices,sum(w.targets for w in windows),loss.item(),target,
            log_probs[target].exp().item(),-log_probs[target].item(),operand)

    def save(self,path):
        from .checkpoint import save_recipe
        return save_recipe(self,path)

    @_cpu_float32()
    def compare(self,prompt_ids):
        config=self.model.config
        if (not prompt_ids or len(prompt_ids)>self.base.block_size
            or any(type(i)!=int or not 0<=i<config.vocab_size for i in prompt_ids)):
            raise ValueError('Invalid fixed prompt IDs')
        was_training=self.model.training; self.model.eval(); total=0.; count=0
        try:
            with torch.no_grad():
                for w in self.preparation.windows:
                    if w.split!='validation': continue
                    ids,labels,mask=self.batch([w])
                    logits=self.model(input_ids=ids,attention_mask=mask,use_cache=False).logits
                    losses=-logits[:,:-1].log_softmax(-1).gather(-1,labels[:,1:,None]).squeeze(-1)
                    total+=losses.double().sum().item(); count+=w.targets
                logits=self.model(input_ids=torch.tensor([prompt_ids],device="cpu"),use_cache=False).logits[0,-1]
                probs=logits.softmax(-1); next_id=int(probs.argmax())
            return {'base':self.base.digest,'preparation':self.preparation.digest,'step':self.step,
                'targets':count,'loss':total/count,'prompt_ids':list(prompt_ids),
                'next_token_id':next_id,'next_token_probability':probs[next_id].item(),
                'generated_text':None,'base_training_scope':self.preparation.base_training_scope}
        finally: self.model.train(was_training)


def validate_controls(seed,learning_rate):
    if type(seed)!=int or not 0<=seed<=2147483647: raise ValueError('Invalid seed')
    if type(learning_rate) not in (float,int) or not math.isfinite(learning_rate) or not 1e-6<=learning_rate<=.01:
        raise ValueError('Invalid learning rate')


def open_recipe(base:BaseReceipt,preparation:Preparation,seed:int,learning_rate:float)->Recipe:
    validate_controls(seed,learning_rate)
    return Recipe(base,preparation,seed,float(learning_rate))
