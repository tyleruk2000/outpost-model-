"""Shared opaque launch contract; no process/source authority or native imports."""
from dataclasses import dataclass
import json
import re
from .qwen_contracts import canonical,digest
VERSION="qwen-examples-v1"
MAX_REQUEST=8192
MAX_FRAME=262144

FIELDS=frozenset(('version','protocol','role','device','operation_revision','binding_revision',
 'source_revision','runtime_revision','guard_revision','profile_revision','acceptance_session',
 'interpreter_sha256','startup_sha256','argv_revision','environment_revision','deadline_ns',
 'request_bytes','reply_bytes','inherited','reads_weights','weights_verified'))
FD_ROLES=('startup','job','input','output','model','native_lock')
# Tokeniser-only preparation roles, then the roles that open the weights: one
# training child, and the two held-back evaluation arms (base, then tuned).
PREPARE_ROLES=('prepare-train','prepare-heldout')
WEIGHT_ROLES=('train','evaluate-base','evaluate-tuned')
ROLES=PREPARE_ROLES+WEIGHT_ROLES


def require(ok):
    if not ok:raise ValueError('invalid_qwen_launch_description')


@dataclass(frozen=True,init=False)
class LaunchDescription:
    _raw:bytes
    def __init__(self):raise TypeError('Use validated launch description')
    @classmethod
    def from_record(cls,value):
        require(type(value) is dict and set(value)==FIELDS)
        require(type(value['version']) is int and value['version']==1 and value['protocol']==VERSION
                and value['role'] in ROLES and value['device']=='cpu')
        for key in FIELDS:
            if key.endswith(('_revision','_sha256')):
                require(type(value[key]) is str and re.fullmatch('[0-9a-f]{64}',value[key]))
        require(type(value['acceptance_session']) is str and re.fullmatch('[0-9a-f]{32}',value['acceptance_session']))
        # Whether the child reads the weights (the pinned policy) and whether the
        # execution hashed every byte of them: a job that reads them needs both.
        require(type(value['reads_weights']) is bool and type(value['weights_verified']) is bool
                and (value['weights_verified'] or not value['reads_weights']))
        # A role that opens the model must say so, so it always needs the full check.
        require(value['role'] not in WEIGHT_ROLES or value['reads_weights'])
        require(type(value['deadline_ns']) is int and 0<value['deadline_ns']<2**63)
        require(type(value['request_bytes']) is int and value['request_bytes']==MAX_REQUEST
                and type(value['reply_bytes']) is int and value['reply_bytes']==MAX_FRAME)
        inherited=value['inherited'];require(type(inherited) is list and len(inherited)==len(FD_ROLES))
        fds=set()
        for item,role in zip(inherited,FD_ROLES):
            require(type(item) is dict and set(item)=={'role','fd','device','inode','mode'} and item['role']==role)
            require(all(type(item[k]) is int for k in ('fd','device','inode','mode')))
            require(3<=item['fd']<2**31 and item['fd'] not in fds and item['device']>=0 and item['inode']>0)
            mode=0o100400 if role=='startup' else 0o100600 if role=='native_lock' else 0o40700
            require(item['mode']==mode);fds.add(item['fd'])
        raw=canonical(value);require(len(raw)<=8192)
        result=object.__new__(cls);object.__setattr__(result,'_raw',raw);return result
    @property
    def record(self):return json.loads(self._raw)
    @property
    def revision(self):return digest(self.record)
    def match(self,plan_revision,profile_revision,weights_verified):
        require(plan_revision==self.revision and profile_revision==self.record['profile_revision']
                and type(weights_verified) is bool and weights_verified is self.record['weights_verified'])

