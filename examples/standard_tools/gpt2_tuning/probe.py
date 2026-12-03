"""Structural preparation for a supervisor-gated, randomly authored GPT-2 proof.

Nothing here admits a model for training. The reviewed development policy in
inputs.py remains unchanged. Proposed full-size bounds require supervised proof.
"""
import hashlib
import json
import math
from pathlib import Path
import struct

from .inputs import _decode

FULL_CONFIG={'vocab_size':50257,'n_positions':1024,'n_embd':768,'n_layer':12,'n_head':12,
             'n_inner':3072,'bos_token_id':50256,'eos_token_id':50256,'pad_token_id':50256,
             'attn_pdrop':.1,'embd_pdrop':.1,'resid_pdrop':.1,'tie_word_embeddings':True}
FULL_PARAMETER_COUNT=124439808
FULL_TENSOR_BYTES=497759232
PROPOSED_HEADER_LIMIT=65536
CHUNK_ELEMENTS=262144


def fullsize_inventory():
    shapes={'transformer.wte.weight':(50257,768),'transformer.wpe.weight':(1024,768),
            'transformer.ln_f.weight':(768,),'transformer.ln_f.bias':(768,)}
    for layer in range(12):
        prefix=f'transformer.h.{layer}.'
        for norm in ('ln_1','ln_2'):
            for suffix in ('weight','bias'):shapes[prefix+norm+'.'+suffix]=(768,)
        for module,shape in [('attn.c_attn',(768,2304)),('attn.c_proj',(768,768)),
                             ('mlp.c_fc',(768,3072)),('mlp.c_proj',(3072,768))]:
            shapes[prefix+module+'.weight']=shape
            shapes[prefix+module+'.bias']=(shape[1],)
    return dict(sorted(shapes.items()))


def fullsize_header():
    offset=0;header={}
    for name,shape in fullsize_inventory().items():
        end=offset+4*math.prod(shape)
        header[name]={'dtype':'F32','shape':list(shape),'data_offsets':[offset,end]}
        offset=end
    return header


def encode_header(header):
    raw=json.dumps(header,separators=(',',':'),sort_keys=True).encode()
    return raw+b' '*((-len(raw))%8)


def validate_fullsize_header(raw,payload_bytes):
    """Validate proposed exact architecture without model/tensor allocation."""
    if not 0<len(raw)<=PROPOSED_HEADER_LIMIT or payload_bytes!=FULL_TENSOR_BYTES:
        raise ValueError('Outside proposed full-size bounds')
    header=_decode(raw)
    expected=fullsize_header()
    if header!=expected:
        raise ValueError('Missing, extra or malformed full-size tensor inventory')
    # Equality alone treats bool and int alike; canonical JSON also checks types.
    if json.dumps(header,sort_keys=True)!=json.dumps(expected,sort_keys=True):
        raise ValueError('Invalid structural field types')
    return header


def policy_proposal():
    return {'version':'gpt2-standard-f32-proposal-v1','available':False,
            'config':FULL_CONFIG.copy(),'unique_parameters':FULL_PARAMETER_COUNT,
            'parameter_limit':FULL_PARAMETER_COUNT,'tensor_bytes':FULL_TENSOR_BYTES,
            'weights_limit':FULL_TENSOR_BYTES+PROPOSED_HEADER_LIMIT+8,
            'header_limit':PROPOSED_HEADER_LIMIT,'metadata_limits':'unchanged development limits proposed',
            'resource_measurement':'pending_accepted_supervisor',
            'quality_claim':'none_random_authored_fixture',
            'broader_architectures':'unavailable'}


def authored_tokeniser():
    from tokenizers import Tokenizer,models,pre_tokenizers,decoders
    from transformers import PreTrainedTokenizerFast
    alphabet=sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab={piece:i for i,piece in enumerate(alphabet)}; merges=[]
    # All merged pieces must be reachable from ordinary literal text, not
    # merely concatenations of byte symbols that cannot occur in valid UTF-8.
    letters='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
    for left in letters:
        for right in letters:
            vocab[left+right]=len(vocab);merges.append((left,right))
    for first in letters:
        for second in letters:
            if first>=second:continue
            for third in letters:
                if len(vocab)==50256:break
                # first < second makes the first pair's merge rank earlier
                # than the second pair's; bare three-letter text reaches it.
                vocab[first+second+third]=len(vocab)
                merges.append((first+second,third))
            if len(vocab)==50256:break
        if len(vocab)==50256:break
    vocab['<|endoftext|>']=50256
    backend=Tokenizer(models.BPE(vocab=vocab,merges=merges))
    backend.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder=decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend,bos_token='<|endoftext|>',
        eos_token='<|endoftext|>',unk_token='<|endoftext|>',pad_token='<|endoftext|>')


def authored_config_json(tokeniser):
    from transformers import GPT2Config
    from train import tokeniser_identity
    config=GPT2Config(**FULL_CONFIG)
    config.standard_tools_tokeniser_sha256=tokeniser_identity(tokeniser)
    # Match save_pretrained's diff configuration surface; a full generic config
    # serialises unsupported fields outside the reviewed structural allowlist.
    return config.to_json_string(use_diff=True)
