"""Children that read dataset files start without loading PyTorch.

A dataset build that reads in a child, an export and a prepared-text read each start a
fresh "spawn" interpreter, which imports the module that holds its read function. None
of them computes with PyTorch. Importing it took about 2.4 s of the 3 s such a child
needed to start on the owner's Mac, and `modellab/__main__.py` already keeps it out of
the children's `__mp_main__` for the same reason.
"""

import subprocess
import sys

# The modules a dataset-reading child imports: the child's entry point
# (`build_process.read_in_child`) and the modules of the read functions it is given.
CHILD_MODULES = (
    "modellab.datasets.build_process",
    "modellab.datasets.export",
    "modellab.inspect.model_target_text",
)


def test_dataset_reading_children_do_not_import_pytorch():
    code = "".join(f"import {name}\n" for name in CHILD_MODULES) + (
        "import sys\nprint(sorted(name for name in sys.modules if name.split('.')[0] == 'torch'))\n"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"
