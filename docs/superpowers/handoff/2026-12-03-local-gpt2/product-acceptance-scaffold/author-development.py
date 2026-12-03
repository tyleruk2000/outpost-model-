from pathlib import Path
import hashlib,json
import torch
from tokenizers import processors
from transformers import GPT2Config,GPT2LMHeadModel
from train import Document,train_tokeniser,tokeniser_identity
from gpt2_product.admission import inspect_product_base,open_product_tokeniser,product_policy
root=Path('/private/tmp/gpt2-product-development-authored');root.mkdir(mode=0o700)
base=root/'base';base.mkdir(mode=0o700)
torch.set_num_threads(1);torch.manual_seed(42)
tok=train_tokeniser([Document('authored','A quiet harbour café. Boats cross still water. 🌙', '')])
tok.pad_token=tok.eos_token;tok.bos_token=tok.eos_token
tok.backend_tokenizer.post_processor=processors.ByteLevel(trim_offsets=True)
tok.save_pretrained(base)
config=GPT2Config(vocab_size=len(tok),n_positions=64,n_embd=8,n_layer=1,n_head=2,bos_token_id=tok.eos_token_id,eos_token_id=tok.eos_token_id,pad_token_id=tok.eos_token_id)
config.standard_tools_tokeniser_sha256=tokeniser_identity(tok)
model=GPT2LMHeadModel(config);model.save_pretrained(base)
receipt=inspect_product_base(base,policy=product_policy());reopened=open_product_tokeniser(receipt)
texts=['café 🌙',' rain\twater\n','<|endoftext|>rain','aé中z','\r\n','A quiet harbour café\n',tok.eos_token]
parity=[]
for text in texts:
 expected=tok.encode(text,add_special_tokens=False);actual=reopened.encode(text,add_special_tokens=False)
 assert expected==actual
 parity.append({'text':text,'original_ids':expected,'reopened_ids':actual})
assert tok.get_vocab()==reopened.get_vocab()
files={p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in base.iterdir()}
(root/'authorship.json').write_text(json.dumps({'scope':'Locally authored random development fixture; no model quality or guarded execution claim','seed':42,'parameters':model.num_parameters(),'tokeniser_revision':tokeniser_identity(tok),'files':files,'serializer_parity':parity},indent=2,ensure_ascii=False)+'\n')
print(json.dumps({'root':str(root),'parameters':model.num_parameters(),'files':len(files),'parity_cases':len(parity)}))
