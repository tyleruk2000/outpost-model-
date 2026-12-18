"""Children that read dataset files start without loading PyTorch.

A dataset build that reads in a child, an export and a prepared-text read each start a
fresh "spawn" interpreter, which imports the module that holds its read function. None
of them computes with PyTorch. Importing it took about 2.4 s of the 3 s such a child
needed to start on the owner's Mac, and `modellab/__main__.py` already keeps it out of
the children's `__mp_main__` for the same reason.
"""

import re
import subprocess
import sys
from pathlib import Path

MODELLAB = Path(__file__).resolve().parents[1] / "modellab"

# The modules a dataset-reading child imports: the child's entry point
# (`build_process.read_in_child`) and the modules of the read functions it is given,
# and the tokeniser children, which `bpe_process` and `encode_process` start the same way.
CHILD_MODULES = (
    "modellab.datasets.build_process",
    "modellab.datasets.hub_rows",
    "modellab.datasets.export",
    "modellab.datasets.pages",
    "modellab.datasets.search",
    "modellab.datasets.store",
    "modellab.inspect.model_target_text",
    "modellab.knowledge.source",
    "modellab.tokenisers.fitting_input",
    "modellab.fine_tuning.gpt2_preparation",
    "modellab.tokenisers.bpe_process",
    "modellab.tokenisers.encode_process",
)


def test_dataset_reading_children_do_not_import_pytorch():
    code = "".join(f"import {name}\n" for name in CHILD_MODULES) + (
        "import sys\nprint(sorted(name for name in sys.modules if name.split('.')[0] == 'torch'))\n"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_every_module_that_hands_a_read_to_a_child_is_checked():
    # `read_split_in_child(read, ...)` runs a function of the calling module in a child,
    # and a module that starts a "spawn" context is a child's entry point: either kind
    # added later must join CHILD_MODULES, or it could bring PyTorch back unnoticed.
    found = set()
    for path in MODELLAB.rglob("*.py"):
        text = path.read_text()
        if re.search(r"(?<!def )\bread_split_in_child\(", text) or 'get_context("spawn")' in text:
            found.add(".".join(path.relative_to(MODELLAB.parent).with_suffix("").parts))
    assert found, "no child launches found: the patterns above no longer match the code"
    assert sorted(found - set(CHILD_MODULES)) == []
