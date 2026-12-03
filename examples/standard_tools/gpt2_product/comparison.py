"""Read-only saved-state observations; no update/save command or text generation."""
from dataclasses import asdict
import hashlib
import math
import struct

from gpt2_product import admission, training
from gpt2_product.execution import InputFile, MAX_CHECKPOINT, digest
from gpt2_tuning import checkpoint, inputs, recipe

MAX_PROBABILITY_BYTES=262144


def prompt_ids(base,prompt,expected):
    if not isinstance(prompt,str) or not prompt or len(prompt.encode('utf-8'))>256:
        raise ValueError('Prompt must contain 1 to 256 UTF-8 bytes')
    tokenizer=admission.open_product_tokeniser(base)
    ids=tokenizer.encode(prompt,add_special_tokens=False)
    config=inputs._checked_config(inputs._decode(base.config_json))
    if (config.vocab_size*4>MAX_PROBABILITY_BYTES or not ids or len(ids)>min(64,base.block_size)
            or any(type(i) is not int or not 0<=i<config.vocab_size for i in ids)):
        raise ValueError('Prompt must fit the unchanged dictionary and context without truncation')
    if expected is not None and (not isinstance(expected,list) or len(expected)!=len(ids)
            or any(type(i) is not int for i in expected) or expected!=ids):
        raise ValueError('Pinned prompt IDs differ from the original dictionary')
    return tokenizer,ids


def probability_bytes(probabilities):
    import torch
    if (probabilities.ndim!=1 or probabilities.dtype!=torch.float32 or probabilities.numel()<1
            or probabilities.numel()*4>MAX_PROBABILITY_BYTES or not torch.isfinite(probabilities).all()
            or (probabilities<0).any() or (probabilities>1).any()
            or not math.isclose(float(probabilities.double().sum()),1.,rel_tol=0.,abs_tol=1e-6)):
        raise ValueError('Invalid bounded probability vector')
    return struct.pack('<'+'f'*probabilities.numel(),*probabilities.tolist())


@recipe._cpu_float32()
def measure(value,ids):
    """Sum actual per-target negative log probabilities, then divide by count."""
    import torch
    was_training=value.model.training;value.model.eval();total=0.;count=0
    try:
        with torch.inference_mode(),torch.random.fork_rng(devices=[]):
            for window in value.preparation.windows:
                if window.split!='validation':continue
                tokens=torch.tensor([window.ids],dtype=torch.long,device='cpu')
                logits=value.model(input_ids=tokens,use_cache=False).logits
                if not torch.isfinite(logits).all():raise ValueError('Nonfinite held-back logits')
                labels=torch.tensor(window.labels[1:],dtype=torch.long,device='cpu')
                losses=-logits[0,:-1].log_softmax(-1).gather(-1,labels[:,None]).squeeze(-1)
                if not torch.isfinite(losses).all() or (losses<0).any():raise ValueError('Invalid held-back losses')
                total+=float(losses.double().sum());count+=losses.numel()
            if count<1 or count!=value.preparation.validation_targets or not math.isfinite(total):
                raise ValueError('Held-back target identity differs')
            logits=value.model(input_ids=torch.tensor([ids],dtype=torch.long,device='cpu'),use_cache=False).logits[0,-1]
            if not torch.isfinite(logits).all():raise ValueError('Nonfinite prompt logits')
            # Accumulate normalisation in float64 before one float32 rounding.
            # A 50,257-way float32 softmax can exceed the strict mass bound.
            probabilities=logits.float().softmax(-1,dtype=torch.float64).float()
            probability_bytes(probabilities)
        return total/count,count,probabilities
    finally:value.model.train(was_training)


def observe_saved(base,body,identity,saved,*,prompt,expected_prompt_ids,source_revision):
    """Open exact zero/intermediate/completed state for observation only.

    Training.restore deliberately retains its stricter completed-goal refusal.
    Validate prompt, named tensors and all identities before model allocation.
    """
    import torch
    numerical=training.numerical_inputs(base,body,identity,source_revision=source_revision)
    tokenizer,ids=prompt_ids(base,prompt,expected_prompt_ids)
    if not isinstance(saved,checkpoint.CheckpointReceipt) or type(saved.step) is not int or not 0<=saved.step<=identity['goal']:
        raise ValueError('Exact observation checkpoint required')
    owned=InputFile.capture(saved.path,limit=MAX_CHECKPOINT)
    if owned.length!=saved.length or owned.sha256!=saved.sha256:raise ValueError('Saved observation differs')
    tensors=training._validated_state(owned.read(),base,numerical,identity,saved.step)
    value=recipe.open_recipe(base,numerical,identity['seed'],identity['learning_rate'])
    with torch.no_grad():
        for name,parameter in value.parameters.items():parameter.copy_(tensors['adapter/'+name])
        for parameter in value.model.parameters():parameter.requires_grad_(False)
    value.step=saved.step
    loss,count,probabilities=measure(value,ids)
    raw=probability_bytes(probabilities)
    top=sorted(range(probabilities.numel()),key=lambda i:(-float(probabilities[i]),i))[:8]
    tokens=[{'id':i,'piece':tokenizer.decode([i],skip_special_tokens=False)} for i in top]
    if any(not isinstance(t['piece'],str) or len(t['piece'].encode('utf-8'))>1024 for t in tokens):
        raise ValueError('Decoded original token piece exceeds receipt bound')
    windows=[asdict(w) for w in numerical.windows if w.split=='validation']
    heldout=digest({'version':1,'windows':windows,'targets':count,'numerical_preparation_revision':numerical.digest})
    owned.read()
    result={key:identity[key] for key in ('run_id','lineage_revision','preparation_revision','product_preparation_revision',
        'source_revision','runtime_revision','guard_revision','policy_revision')}
    result.update(step=saved.step,base_digest=base.digest,numerical_preparation_revision=numerical.digest,
        tokeniser_revision=base.tokeniser_sha256,heldout_revision=heldout,heldout_target_count=count,mean_loss=loss,
        prompt_sha256=hashlib.sha256(prompt.encode('utf-8')).hexdigest(),prompt_ids=ids,top_tokens=tokens,available=False)
    return result,raw
