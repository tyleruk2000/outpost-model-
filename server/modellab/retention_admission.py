"""The old name of `modellab.catalogue.admission`, for the enrolment command people run.

The Storage page and `docs/saved-file-limits.md` show the owner the one-time command
`from modellab.retention_admission import enrol`, and a person may have kept a copy of
it, so that import keeps working. This name is the same module object as
`modellab.catalogue.admission`. New code imports `modellab.catalogue.admission`.
"""
import sys

from modellab.catalogue import admission

sys.modules[__name__] = admission
