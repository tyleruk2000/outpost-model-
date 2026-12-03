from pathlib import Path
import json,hashlib
from transformers import PreTrainedTokenizerFast
from train import tokeniser_identity
from gpt2_product.admission import inspect_product_base,open_product_tokeniser,product_policy
root=Path("/private/tmp/gpt2-product-development-authored")
base=root/"base"
tok=PreTrainedTokenizerFast.from_pretrained(base,local_files_only=True)
receipt=inspect_product_base(base,policy=product_policy());reopened=open_product_tokeniser(receipt)
texts=['café 🌙',' rain\twater\n','<|endoftext|>rain','aé中z','\r\n','A quiet harbour café\n',tok.eos_token]
parity=[]
for text in texts:
 expected=tok.encode(text,add_special_tokens=False);actual=reopened.encode(text,add_special_tokens=False)
 assert expected==actual
 parity.append({'text':text,'original_ids':expected,'reopened_ids':actual})
assert tok.get_vocab()==reopened.get_vocab()
files={p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in base.iterdir()}
(root/'authorship.json').write_text(json.dumps({'scope':'Locally authored random development fixture; no model quality or guarded execution claim','seed':42,'parameters':receipt.parameter_count,'tokeniser_revision':tokeniser_identity(tok),'files':files,'serializer_parity':parity},indent=2,ensure_ascii=False)+'\n')
print(json.dumps({'root':str(root),'parameters':receipt.parameter_count,'files':len(files),'parity_cases':len(parity)}))
