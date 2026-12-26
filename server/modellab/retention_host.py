"""The old name of `modellab.catalogue.owner`, for the source-locked files that import it.

`fine_tuning/gpt2_services.py` and `training/worker.py` are source-locked and import
`modellab.retention_host`; they cannot change until their locks are accepted again.
This name is the same module object as `modellab.catalogue.owner`, so its state is
shared and a name replaced on one is replaced on both. New code imports
`modellab.catalogue.owner`.
"""
import sys

from modellab.catalogue import owner

sys.modules[__name__] = owner
