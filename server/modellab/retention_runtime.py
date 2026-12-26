"""The old name of `modellab.catalogue.runtime`, for the source-locked file that imports it.

`fine_tuning/gpt2_publication.py` is source-locked and imports `modellab.retention_runtime`;
it cannot change until its lock is accepted again. This name is the same module object
as `modellab.catalogue.runtime`. New code imports `modellab.catalogue.runtime`.
"""
import sys

from modellab.catalogue import runtime

sys.modules[__name__] = runtime
