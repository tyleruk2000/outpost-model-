"""Fixed held-back arithmetic. No optimiser calls and no training examples."""
import hashlib
import torch
from .common import digest
from .targets import admit


def prepare_case(tokenizer,row,frozen):
    if row['split'] not in ('validation','final'):raise ValueError('training case refused by evaluator')
    messages=[{'role':'system','content':row['system']},{'role':'user','content':'\n'.join(
        f"[{p['marker']}] {p['text']}" for p in row['passages'])+'\n'+row['question']},
        {'role':'assistant','content':row['reference']}]
    prepared=admit(tokenizer,dict(id=row['id'],family=row['family'],messages=messages))
    prefix=prepared['generation_prefix'];ids=tokenizer(prefix,add_special_tokens=False)['input_ids']
    if dict(rendered_prompt=prefix,input_ids=ids)!=frozen['case_inputs'][row['id']]:
        raise ValueError('held-back input differs from frozen exact bytes/IDs')
    return prepared,dict(rendered_prompt=prefix,input_ids=ids,
        prompt_revision=hashlib.sha256(prefix.encode()).hexdigest(),ids_revision=digest(ids),
        template_revision=frozen['template_revision'],tokeniser_revision=frozen['tokeniser_revision'])


@torch.inference_mode()
def measure_loss(model,row,device):
    ids=torch.tensor([row['input_ids']],device=device,dtype=torch.long)
    labels=torch.tensor(row['labels'][1:],device=device,dtype=torch.long)
    valid=labels!=-100;count=int(valid.sum().item())
    if not count:raise ValueError('held-back row has no answer targets')
    logits=model(input_ids=ids,use_cache=False).logits[0,:-1,:]
    total=torch.nn.functional.cross_entropy(logits,labels,ignore_index=-100,reduction='sum')
    position=int(valid.nonzero()[0].item());token=int(labels[position].item())
    probabilities=torch.softmax(logits[position].float(),dim=-1)
    values,candidates=probabilities.topk(min(5,probabilities.numel()))
    return dict(nll_sum=float(total.item()),valid_labels=count,
        target_observation=dict(target_position=position+1,token_id=token,
            probability=float(probabilities[token].item()),
            candidates=[dict(token_id=int(i),probability=float(p)) for i,p in zip(candidates.tolist(),values.tolist())]))


@torch.inference_mode()
def greedy_reply(model,tokenizer,prefix,device,decoding,progress):
    ids=list(prefix);generated=[]
    result=dict(status='incomplete',reply='',generated_ids=[],stop_token_id=None,
        reason='The fixed generation cap was reached.')
    progress(dict(result))
    for _ in range(decoding['max_new_tokens']):
        inputs=torch.tensor([ids],device=device,dtype=torch.long)
        token=int(model(input_ids=inputs,use_cache=False).logits[0,-1].argmax().item())
        generated.append(token);ids.append(token)
        stopped=token in decoding['eos_token_ids']
        result=dict(status='complete' if stopped else 'incomplete',
            reply=tokenizer.decode(generated[:-1] if stopped else generated,skip_special_tokens=False,clean_up_tokenization_spaces=False),
            generated_ids=list(generated),stop_token_id=token if stopped else None,
            reason=None if stopped else 'The fixed generation cap was reached.')
        if len(result['reply'].encode())>8192:raise ValueError('reply byte bound')
        progress(result)
        if stopped:break
    return result
