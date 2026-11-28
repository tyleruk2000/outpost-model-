"""Find the marked teaching regions in the lab's code, so a screen can show where it happens.

A region is the code between a comment line `# [excerpt: NAME]` and a comment line
`# [/excerpt]`, each on a line of its own. `# [/excerpt]` closes the region opened
most recently; `# [/excerpt: NAME]` closes that one by name, which lets two regions
overlap (both BPE excerpts show the merge helper they share). Markers may be
indented. Marker lines are never part of an excerpt's code, and the code is
dedented, so it reads from the margin.
"""

import re
import textwrap
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from modellab.errors import LabError

PACKAGE_DIR = Path(__file__).resolve().parent.parent  # server/modellab
REPO_ROOT = PACKAGE_DIR.parent.parent

# A short title for each excerpt, as a screen heads it. Every name here is one the web
# app or the docs may ask for, so each must have a region (a test checks it).
TITLES: dict[str, str] = {
    "dataset_split": "Splitting a dataset for training and validation",
    "char_tokeniser": "The character tokeniser",
    "bpe_train": "Learning byte-pair merges",
    "bpe_encode": "Encoding text with byte-pair merges",
    "embeddings": "Token and position embeddings",
    "attention": "Causal self-attention",
    "mlp": "The feed-forward layer",
    "block": "A transformer block",
    "unembed": "From vectors back to next-token scores",
    "loss": "The loss: how wrong the guesses were",
    "temperature": "Temperature",
    "top_k": "Top-k",
    "sample": "Picking a token at random",
    "kv_cache": "The key-value cache",
    "generate_loop": "The generation loop",
    "get_batch": "Drawing a training batch",
    "training_step": "One training step",
    "lr_schedule": "The learning-rate schedule",
    "evaluate": "Measuring the validation loss",
}

REQUIRED: list[str] = list(TITLES)

_OPEN = re.compile(r"^\s*# \[excerpt: (\w+)\]\s*$")
_CLOSE = re.compile(r"^\s*# \[/excerpt(?:: (\w+))?\]\s*$")


@dataclass(frozen=True)
class Excerpt:
    """One region: where it is and its code."""

    name: str
    file: str  # relative to the repository root, with forward slashes
    start_line: int  # 1-based line, in `file`, of the first line of `code`
    code: str
    title: str


def _excerpt(name: str, file: str, lines: list[tuple[int, str]], titles: dict[str, str]) -> Excerpt:
    """Build one excerpt from its (line number, text) pairs, trimmed of blank lines at either end."""
    while lines and not lines[0][1].strip():
        lines.pop(0)
    while lines and not lines[-1][1].strip():
        lines.pop()
    if not lines:
        raise ValueError(f"The excerpt {name!r} in {file} has no code.")
    if name not in titles:
        raise ValueError(f"The excerpt {name!r} in {file} has no title; add one to TITLES.")
    code = textwrap.dedent("\n".join(text for _, text in lines))
    return Excerpt(name=name, file=file, start_line=lines[0][0], code=code, title=titles[name])


def scan(root: Path, package_dir: Path, titles: dict[str, str]) -> dict[str, Excerpt]:
    """Every region in the `.py` files under `package_dir`, by name, each titled from
    `titles`; files are named relative to `root`. Raises ValueError for a name used
    twice, a name without a title, or a broken region."""
    found: dict[str, Excerpt] = {}
    for path in sorted(package_dir.rglob("*.py")):
        file = path.relative_to(root).as_posix()
        # The regions open at this point in the file, in the order they were opened,
        # each with its (line number, text) pairs so far.
        open_regions: dict[str, list[tuple[int, str]]] = {}
        for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if opened := _OPEN.match(text):
                name = opened.group(1)
                if name in found or name in open_regions:
                    raise ValueError(f"The excerpt name {name!r} is used twice (again at {file}:{number}).")
                open_regions[name] = []
            elif closed := _CLOSE.match(text):
                if not open_regions:
                    raise ValueError(f"{file}:{number} closes an excerpt, but none is open.")
                name = closed.group(1) or list(open_regions)[-1]
                if name not in open_regions:
                    raise ValueError(f"{file}:{number} closes the excerpt {name!r}, which is not open.")
                found[name] = _excerpt(name, file, open_regions.pop(name), titles)
            else:
                for lines in open_regions.values():
                    lines.append((number, text))
        if open_regions:
            raise ValueError(f"In {file}, the excerpt {list(open_regions)[0]!r} is never closed.")
    return found


@cache
def all_excerpts() -> dict[str, Excerpt]:
    """Every region in the lab's own code, scanned once; `create_app` calls it, so a
    broken region stops the app starting rather than failing a request."""
    return scan(REPO_ROOT, PACKAGE_DIR, TITLES)


def get(name: str) -> Excerpt:
    """The excerpt called `name`; raises `excerpt_not_found` if there is none."""
    excerpt = all_excerpts().get(name)
    if excerpt is None:
        raise LabError(
            "excerpt_not_found",
            f"There is no code excerpt called {name!r}.",
            "Choose one of the excerpts the lab lists.",
            status=404,
        )
    return excerpt
