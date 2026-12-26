"""Where the lab's own folders are, worked out once from where this package is.

The server runs from a folder that holds `server/modellab/` beside the repository's other
folders (`runtime/`, `examples/`, `web/`): a git checkout, a copy unpacked with
`git archive`, or `/app` in the container. A module that reads one of those folders starts
from `REPOSITORY` (or `SERVER`, `PACKAGE`) here rather than counting `parents` from its
own file. Each is the resolved folder, so a lab started through a link to its folder
names the folder itself (`tests/test_repository_paths.py`).

Not here: the source-locked modules, which keep their own computation of the same folder
(the tests check they agree); `knowledge/minilm_worker.py`, which the pinned MiniLM
interpreter runs in isolated mode before this package can be imported; and the scripts in
`scripts/`, which find `server/` to make this package importable at all.
"""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
"""`server/modellab`."""
SERVER = PACKAGE.parent
"""`server`: the folder a lab child process is given as its `PYTHONPATH`."""
REPOSITORY = SERVER.parent
"""The folder holding `server/`, `runtime/`, `examples/` and `web/`."""
