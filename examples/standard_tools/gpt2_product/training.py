"""Product lineage around unchanged reviewed CPU FP32 numerical recipe/state.

Only the guarded child imports this module. No activation or publication claim.
"""
from dataclasses import asdict
import hashlib
import os
from pathlib import Path
import struct
import tempfile

from gpt2_product import admission, preparation
from gpt2_product.execution import canonical, digest, exact, opaque, sha, InputFile, MAX_CHECKPOINT
from gpt2_tuning import inputs, recipe, checkpoint

IDENTITY_FIELDS=('run_id','lineage_revision','asset_id','asset_revision','base_digest','preparation_revision','product_preparation_revision',
                 'goal','seed','learning_rate','runtime_revision','source_revision','guard_revision','policy_revision')


def execution_identity(source_revision):
    sha(source_revision)
    policy=admission.product_policy()
    policy_revision=hashlib.sha256(InputFile.capture(admission.POLICY_FILE,limit=65536).read()).hexdigest()
    return {'source_revision':source_revision,'runtime_revision':digest(policy['runtime']),'policy_revision':policy_revision,
            'guard_revision':digest({'platform':policy['platform'],'source_revision':source_revision,'policy_revision':policy_revision})}


def validate_identity(identity,*,source_revision):
    exact(identity,IDENTITY_FIELDS);opaque(identity['asset_id'])
    import re
    if not isinstance(identity['run_id'],str) or not re.fullmatch('[0-9a-f]{12}',identity['run_id']):raise ValueError('Invalid run identity')
    for name in IDENTITY_FIELDS:
        if name.endswith(('revision','digest')):sha(identity[name])
    recipe.validate_controls(identity['seed'],identity['learning_rate'])
    if type(identity['goal']) is not int or not 1<=identity['goal']<=40:raise ValueError('Invalid original goal')
    if any(identity[k]!=v for k,v in execution_identity(source_revision).items()):raise ValueError('Execution identity differs')


def numerical_inputs(base,body,identity,*,source_revision):
    validate_identity(identity,source_revision=source_revision)
    exact(body,('version','asset','document','preparation','consent','revision'))
    if type(body['version']) is not int or body['version']!=1 or type(body['consent']) is not bool:
        raise ValueError('Invalid prepared envelope')
    if body['revision']!=digest({k:v for k,v in body.items() if k!='revision'}) or body['revision']!=identity['preparation_revision']:
        raise ValueError('Parent preparation revision differs')
    asset=body['asset']
    if (asset.get('asset_id')!=identity['asset_id'] or asset.get('revision')!=identity['asset_revision']
            or asset.get('tokeniser_revision')!=base.tokeniser_sha256 or identity['base_digest']!=base.digest
            or body['preparation'].get('revision')!=identity['product_preparation_revision']
            or body['document'].get('consent')!=body['consent']):raise ValueError('Source identity differs')
    # Re-run only bounded tokenisation, not model execution, to prove the exact
    # approved split, dictionary, EOS, target and policy semantics before load.
    product=preparation.prepare_documents(body['document'],base)
    if canonical(product.payload())!=canonical(body['preparation']):raise ValueError('Prepared tokens or policy differ')
    manifest={'base':base.digest,'documents':[asdict(d) for d in product.train+product.validation],
              'exclusions':[asdict(e) for e in product.excluded],'windows':[asdict(w) for w in product.windows],
              'scope':product.base_training_scope,'split_seed':42}
    numerical=inputs.Preparation(digest(manifest),base.digest,product.train,product.validation,product.windows,product.excluded,
                                product.train_targets,product.validation_targets,product.base_training_scope)
    recipe.validate_inputs(base,numerical)
    return numerical


def checkpoint_budget(base,goal):
    """Conservative named-container budget before allocating a model/child run."""
    if type(goal) is not int or not 1<=goal<=40:raise ValueError('Invalid original goal')
    config=inputs._checked_config(inputs._decode(base.config_json))
    shapes=checkpoint._adapter_shapes(config)
    import math
    # Adapter + two moments + each scalar optimiser counter, two CPU RNG states.
    import torch
    tensor_bytes=sum(math.prod(shape)*12+4 for shape in shapes.values())+2*torch.Generator(device='cpu').get_state().numel()
    maximum=8+checkpoint.MAX_HEADER+tensor_bytes
    if maximum>MAX_CHECKPOINT:raise ValueError('Checkpoint allocation exceeds bound')
    return {'checkpoint_bytes':maximum,'retained_bytes':maximum*(goal+1),'temporary_bytes':maximum*2,
            'checkpoint_count':goal+1}


def _product_manifest(identity,numerical):
    return {'version':1,'identity':identity,'numerical_preparation_revision':numerical.digest}


def _validated_state(data,base,numerical,identity,step):
    if not 8<len(data)<=MAX_CHECKPOINT:raise ValueError('Checkpoint byte bound')
    size=struct.unpack('<Q',data[:8])[0]
    if not 1<=size<=checkpoint.MAX_HEADER or size>len(data)-8:raise ValueError('Checkpoint header bound')
    header=inputs._decode(data[8:8+size]);metadata=header.get('__metadata__')
    if not isinstance(metadata,dict) or set(metadata)!={'manifest','product'}:raise ValueError('Product checkpoint metadata differs')
    if any(not isinstance(v,str) or len(v.encode())>checkpoint.MAX_METADATA for v in metadata.values()):
        raise ValueError('Product checkpoint metadata bound')
    if canonical(inputs._decode(metadata['product']))!=canonical(_product_manifest(identity,numerical)):
        raise ValueError('Product checkpoint lineage, goal or settings differ')
    if type(step) is not int or not 0<=step<=identity['goal']:raise ValueError('Checkpoint cursor differs')
    # Preserve every numerical tensor byte/offset. Remove only the additional
    # product metadata for the immutable proof validator, which accepts exactly
    # its original manifest key. This is not a relabelled proof checkpoint.
    header['__metadata__']={'manifest':metadata['manifest']}
    encoded=canonical(header);encoded+=b' '*((-len(encoded))%8)
    numerical_bytes=struct.pack('<Q',len(encoded))+encoded+data[8+size:]
    return checkpoint._decode_container(numerical_bytes,base,numerical,identity['seed'],identity['learning_rate'],step)


class Training:
    def __init__(self,base,body,identity,*,source_revision):
        self.identity=inputs._decode(canonical(identity))
        self.numerical=numerical_inputs(base,body,self.identity,source_revision=source_revision)
        self.budget=checkpoint_budget(base,self.identity['goal'])
        self.recipe=recipe.open_recipe(base,self.numerical,self.identity['seed'],self.identity['learning_rate'])
        self._saved_step=None

    def update(self):
        if self._saved_step!=self.recipe.step:raise ValueError('save current state before update')
        if self.recipe.step>=self.identity['goal']:raise ValueError('Original goal already complete')
        return self.recipe.update()

    def save(self,path):
        path=Path(path)
        if path.name!=f'step-{self.recipe.step}.safetensors':raise ValueError('Saved name differs from actual cursor')
        if self._saved_step==self.recipe.step:raise ValueError('State already saved in this segment')
        ancestors=inputs._plain_ancestors(path.parent)
        from safetensors.torch import save
        data=save(checkpoint._state(self.recipe),metadata={
            'manifest':inputs._json(checkpoint._manifest(self.recipe)),
            'product':canonical(_product_manifest(self.identity,self.numerical)).decode()})
        _validated_state(data,self.recipe.base,self.numerical,self.identity,self.recipe.step)
        if len(data)>self.budget['checkpoint_bytes']:raise ValueError('Actual checkpoint exceeds budget')
        temporary=None
        try:
            fd,temporary=tempfile.mkstemp(prefix='.product-gpt2-',dir=path.parent)
            with os.fdopen(fd,'wb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
            if inputs._plain_ancestors(path.parent)!=ancestors:raise ValueError('Output ancestors changed')
            os.link(temporary,path,follow_symlinks=False)
        finally:
            if temporary is not None:os.unlink(temporary)
        self._saved_step=self.recipe.step
        return checkpoint.CheckpointReceipt(path,hashlib.sha256(data).hexdigest(),len(data),self.recipe.step)

    @classmethod
    def restore(cls,base,body,identity,saved,*,source_revision):
        numerical=numerical_inputs(base,body,identity,source_revision=source_revision)
        budget=checkpoint_budget(base,identity['goal'])
        if not isinstance(saved,checkpoint.CheckpointReceipt):raise ValueError('Exact checkpoint receipt required')
        if type(saved.step) is not int or not 0<=saved.step<identity['goal']:raise ValueError('Completed or invalid original cursor')
        owned=InputFile.capture(saved.path,limit=MAX_CHECKPOINT)
        if owned.length!=saved.length or owned.sha256!=saved.sha256:raise ValueError('Saved checkpoint differs')
        tensors=_validated_state(owned.read(),base,numerical,identity,saved.step)
        # All product and numerical identities, named tensors and RNG metadata
        # are validated above. Allocate exactly one original base only now.
        value=object.__new__(cls)
        value.identity=inputs._decode(canonical(identity));value.numerical=numerical;value.budget=budget
        value.recipe=recipe.open_recipe(base,numerical,identity['seed'],identity['learning_rate'])
        value.recipe.step=saved.step
        import torch
        with torch.no_grad():
            for name,parameter in value.recipe.parameters.items():
                parameter.copy_(tensors['adapter/'+name])
                if saved.step:
                    value.recipe.optimiser.state[parameter]={k:tensors['optim/'+name+'/'+k].clone() for k in ('step','exp_avg','exp_avg_sq')}
        value.recipe.cpu_rng=tensors['rng/cpu'].clone();value.recipe.sampler.set_state(tensors['rng/sampler'])
        owned.read()
        value._saved_step=saved.step
        return value
