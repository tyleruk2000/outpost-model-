"""The documentation and the teaching code keep their promises.

The repository is a teaching resource, so its docs are checked like code: the code a
learner reads has docstrings, every excerpt the app or a guide names exists, every
link and picture in the docs resolves, the glossary covers the app's terms, and the
model code uses no ready-made black box.
"""

import ast
import re
from pathlib import Path

import pytest

from modellab.kinds.gpt_kind import FIELDS
from modellab.source import excerpts

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE = REPO_ROOT / "server" / "modellab"
DOCS = REPO_ROOT / "docs"
EXPLAIN = REPO_ROOT / "web" / "src" / "content" / "explain.ts"


def _explain_text() -> str:
    """The teaching text: `explain.ts` and the parts it loads, `content/explain/*.ts`."""
    parts = [EXPLAIN, *sorted((EXPLAIN.parent / "explain").glob("*.ts"))]
    return "\n".join(path.read_text(encoding="utf-8") for path in parts)

# The code a learner reads; every public function and class in it has a docstring.
TEACHING_PACKAGES = ["model", "tokenisers", "training", "classic", "model_tree", "inference", "evaluation", "distil"]

CONCEPTS = [
    "tokens",
    "embeddings",
    "attention",
    "residual-stream",
    "loss-and-gradients",
    "optimiser-and-learning-rate",
    "sampling",
    "kv-cache",
    "context",
    "thinking-models",
    "learn-or-look-up",
    "context-and-comparison",
    "agents",
    "agentic-workflows",
    "agents-that-sleep",
    "designing-an-agentic-workload",
    "what-runs-this-in-real-work",
    "classic-models",
    "agents-and-mcp",
    "an-ai-gateway",
    "agent-safety",
    "activation-patching",
]

# Every Markdown file a reader of the repository is pointed to.
MARKDOWN = sorted(
    [REPO_ROOT / "README.md", REPO_ROOT / "CONTRIBUTING.md", REPO_ROOT / "THIRD-PARTY.md", *DOCS.rglob("*.md")]
)

# Archived hand-over evidence: working notes, reviews and receipts kept as they were
# written. Its links are checked like the rest, with two exceptions. An absolute path
# names a file on the machine the evidence was recorded on (`/private/tmp/...`, an SDK
# manual page), never a file in this repository, so it cannot be checked here and is
# allowed only in the archive. And the links below name evidence folders that were
# never committed; they are listed so that any other broken link still fails.
ARCHIVE = DOCS / "superpowers" / "handoff"
ARCHIVE_EVIDENCE_NOT_IN_THE_REPOSITORY = {
    ("docs/superpowers/handoff/2026-12-03-local-gpt2/product-fault-acceptance/README.md", "recovery-helper/"),
    ("docs/superpowers/handoff/2026-12-03-local-gpt2/product-fault-acceptance/README.md", "successor/"),
}


def _archived(path: Path) -> bool:
    return ARCHIVE in path.parents


def _relative(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


# Docstrings


def _undocumented(path: Path, root: Path = REPO_ROOT) -> list[str]:
    """The public functions, classes and methods in `path` that have no docstring, as
    `"<file>:<line> <name>"` with the file relative to `root`.

    Read from the source, not by importing: a dataclass without a docstring is given
    one made from its fields, which would hide the gap.
    """
    file = path.relative_to(root).as_posix()
    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    missing = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if not isinstance(node, defs) or node.name.startswith("_"):
            continue
        if ast.get_docstring(node) is None:
            missing.append(f"{file}:{node.lineno} {node.name}")
        if isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, defs) and not member.name.startswith("_") and ast.get_docstring(member) is None:
                    missing.append(f"{file}:{member.lineno} {node.name}.{member.name}")
    return missing


def test_every_public_function_and_class_in_the_teaching_code_has_a_docstring():
    paths = [path for package in TEACHING_PACKAGES for path in sorted((PACKAGE / package).rglob("*.py"))]
    assert len(paths) >= 10, "the teaching packages hold too few files; have they moved?"
    missing = [name for path in paths for name in _undocumented(path)]
    assert missing == []


def test_the_docstring_check_finds_a_gap(tmp_path):
    source = tmp_path / "example.py"
    source.write_text(
        '"""A module."""\n'
        "from dataclasses import dataclass\n"
        "def public():\n    pass\n"
        "def _private():\n    pass\n"
        "@dataclass\nclass Point:\n    x: int\n"
        'class Shape:\n    """Has one."""\n    def area(self):\n        return 0\n',
        encoding="utf-8",
    )
    found = [entry.split(" ", 1)[1] for entry in _undocumented(source, root=tmp_path)]
    assert found == ["public", "Point", "Shape.area"]


# Excerpts


def test_every_excerpt_the_teaching_text_names_is_required():
    named = re.findall(r'excerpt: "(\w+)"', _explain_text())
    assert named, "explain.ts names no excerpts; has its format changed?"
    assert sorted(set(named) - set(excerpts.REQUIRED)) == []


def _section(text: str, heading: str) -> str:
    """The body of the `## heading` section of a Markdown text, or "" if it has none."""
    match = re.search(rf"^## {re.escape(heading)}\s*$(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    return match.group(1) if match else ""


# A "Read it" entry: [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `attention`
_READ_IT_ENTRY = re.compile(r"\[`([^`]+)`\]\([^)]*\), excerpt `(\w+)`")


@pytest.mark.parametrize("name", CONCEPTS)
def test_each_concept_guide_shows_where_to_see_it_and_read_it(name):
    path = DOCS / "concepts" / f"{name}.md"
    assert path.is_file(), f"{_relative(path)} is missing"
    text = path.read_text(encoding="utf-8")
    assert _section(text, "See it").strip(), "no 'See it' section"
    entries = _READ_IT_ENTRY.findall(_section(text, "Read it"))
    assert entries, "no 'Read it' section naming a file and an excerpt"
    found = excerpts.all_excerpts()
    for file, excerpt in entries:
        assert excerpt in excerpts.REQUIRED, f"excerpt {excerpt!r} is not in excerpts.REQUIRED"
        assert found[excerpt].file == file, f"excerpt {excerpt!r} is in {found[excerpt].file}, not {file}"


def test_the_concepts_index_lists_every_guide():
    index = (DOCS / "concepts" / "README.md").read_text(encoding="utf-8")
    for name in CONCEPTS:
        assert f"({name}.md)" in index, f"the index does not link {name}.md"


# Links and pictures


def _slug(heading: str) -> str:
    """The anchor GitHub gives a heading: lower case, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"[`*]|\[|\]\([^)]*\)", "", heading).strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    """Every heading anchor in a Markdown file, with GitHub's -1, -2 for repeats."""
    seen: dict[str, int] = {}
    anchors = set()
    in_code = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if in_code or not re.match(r"#{1,6} ", line):
            continue
        slug = _slug(line.lstrip("#"))
        count = seen.get(slug, 0)
        anchors.add(slug if count == 0 else f"{slug}-{count}")
        seen[slug] = count + 1
    return anchors


def _links(path: Path) -> list[str]:
    """Every link and image target in a Markdown file, outside code blocks and spans."""
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    text = re.sub(r"`[^`\n]*`", "", text)
    targets = re.findall(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", text)
    targets += re.findall(r"<img [^>]*src=\"([^\"]+)\"", text)
    return targets


def test_every_relative_link_in_the_docs_resolves():
    broken = []
    checked = 0
    for path in MARKDOWN:
        for target in _links(path):
            checked += 1
            if re.match(r"[a-z]+:", target):
                continue  # a web address: not checked, and never fetched
            if target.startswith("/"):
                if not _archived(path):
                    broken.append(f"{_relative(path)}: {target} (an absolute path works on one machine only)")
                continue  # archived evidence naming a file on the machine it was recorded on
            if (_relative(path), target) in ARCHIVE_EVIDENCE_NOT_IN_THE_REPOSITORY:
                continue
            file, _, anchor = target.partition("#")
            resolved = (path.parent / file).resolve() if file else path
            if not resolved.exists():
                broken.append(f"{_relative(path)}: {target}")
            elif anchor and resolved.suffix == ".md" and anchor not in _anchors(resolved):
                broken.append(f"{_relative(path)}: {target} (no such heading)")
    assert checked > 50, "too few links found; has the link pattern stopped matching?"
    assert broken == []


def test_a_heading_slug_keeps_underscores_and_drops_punctuation():
    assert _slug(" The `kv_cache` excerpt: what's in it?") == "the-kv_cache-excerpt-whats-in-it"


def test_every_screenshot_the_docs_show_exists_and_is_small():
    # Absolute paths are left to the link test above: it allows them only in the archive.
    shown = {
        (path.parent / target).resolve()
        for path in MARKDOWN
        for target in _links(path)
        if target.endswith(".png") and not target.startswith("/")
    }
    assert shown, "the docs show no screenshots"
    for picture in sorted(shown):
        assert picture.is_file(), f"{picture} is missing"
        assert picture.stat().st_size < 600_000, f"{_relative(picture)} is over 600 kB"
    # And every screenshot kept is shown somewhere.
    kept = set((DOCS / "screenshots").glob("*.png"))
    assert sorted(_relative(p) for p in kept - shown) == []


# The glossary


def _glossary_names() -> set[str]:
    """Every name a glossary entry goes by: its `###` heading, and any names in brackets after it."""
    names = set()
    for heading in re.findall(r"^### (.+)$", (DOCS / "glossary.md").read_text(encoding="utf-8"), re.MULTILINE):
        heading = heading.replace("`", "")
        main, _, rest = heading.partition(" (")
        names.add(main.strip().lower())
        names.update(alias.strip().lower() for alias in rest.rstrip(")").split(",") if alias.strip())
    return names


# Words the teaching text emphasises that are not terms, and the entry that covers each
# inflected term.
_NOT_TERMS = {"after", "before clipping", "computed", "reused", "dog bites man", "man bites dog", "earliest", "is",
              "emphasis"}
_TERM_ENTRY = {"tokens": "token", "blocks": "block", "evaluates": "evaluation", "branches": "branching",
               "forced": "forced token", "chunks": "chunk", "training": "training split",
               "validation": "validation split", "id": "token id"}


def test_the_glossary_has_every_term_the_teaching_text_uses():
    body = _explain_text()
    emphasised = {term.lower() for term in re.findall(r"(?<![*\w])\*([^*\s][^*]*?)\*(?![*\w])", body)}
    terms = {_TERM_ENTRY.get(term, term) for term in emphasised - _NOT_TERMS}
    assert len(terms) > 20, "too few terms found; has explain.ts's format changed?"
    assert sorted(terms - _glossary_names()) == []


def test_the_glossary_has_every_setting():
    assert len(FIELDS) > 10, "the GPT kind lists too few settings; have they moved?"
    names = _glossary_names()
    missing = [f"{field['label']} ({field['name']})" for field in FIELDS
               if field["label"].lower() not in names or field["name"].lower() not in names]
    assert missing == []


# No black boxes


# Ready-made pieces the lab must write out itself (see CONTRIBUTING.md), in the teaching
# code only: the model, the tokenisers and the training loop. Elsewhere (a later kind
# that loads open models through `transformers`, say) they are allowed.
FORBIDDEN_MODULES = {"transformers", "peft", "tokenizers", "tiktoken", "sentencepiece", "sklearn", "xgboost"}
FORBIDDEN_NAMES = re.compile(r"^(Transformer\w*|MultiheadAttention|scaled_dot_product_attention|\w*Trainer)$")


def _black_boxes(source: str) -> list[str]:
    """The forbidden modules imported and forbidden names used in `source`, by line."""
    found = []
    for node in ast.walk(ast.parse(source)):
        modules: list[str] = []
        names: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.Attribute):
            names = [node.attr]
        elif isinstance(node, ast.Name):
            names = [node.id]
        found += [f"{node.lineno}: import {m}" for m in modules if m.split(".")[0] in FORBIDDEN_MODULES]
        found += [f"{node.lineno}: {n}" for n in names if FORBIDDEN_NAMES.match(n)]
    return found


def test_the_black_box_check_finds_each_forbidden_name():
    source = "\n".join([
        "import torch.nn as nn",
        "import transformers",
        "from tokenizers import Tokenizer",
        "from torch.nn.functional import scaled_dot_product_attention",
        "layer = nn.TransformerEncoderLayer(8, 2)",
        "attn = nn.MultiheadAttention(8, 2)",
        "trainer = Trainer()",
        "ok = nn.Linear(8, 8)  # nn.Transformer in a comment is fine",
    ])
    assert sorted({entry.split(":")[0] for entry in _black_boxes(source)}) == ["2", "3", "4", "5", "6", "7"]


TEACHING_CODE = ["model", "tokenisers", "training", "classic", "model_tree", "inference", "evaluation", "distil"]


def test_the_teaching_code_uses_no_black_boxes():
    found = [
        f"{_relative(path)}:{entry}"
        for folder in TEACHING_CODE
        for path in sorted((PACKAGE / folder).rglob("*.py"))
        for entry in _black_boxes(path.read_text(encoding="utf-8"))
    ]
    assert found == []


def test_the_black_box_check_covers_only_the_teaching_code():
    # Every folder it reads is there, and a kind's own folder is not among them.
    assert all((PACKAGE / folder).is_dir() for folder in TEACHING_CODE)
    assert "kinds" not in TEACHING_CODE


def _python_blocks(path: Path) -> list[str]:
    """Every ```python block of a guide, without its fences."""
    return re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), re.S)


def test_the_model_kind_guide_quotes_the_dummy_kind_and_the_registry_as_they_are():
    """docs/adding-a-model-kind.md shows `DummyKind`, `DummyAdapter` and `register_builtin`
    as code. Each block must match the code it quotes, so a reader copying it gets every
    member the socket calls (such as `describe()`) and every kind the lab registers."""
    import inspect
    import textwrap

    import test_kinds
    from modellab.kinds import registry

    blocks = _python_blocks(DOCS / "adding-a-model-kind.md")
    quoted = {
        "def settings": inspect.getsource(test_kinds.DummyKind.settings),
        "def validate": inspect.getsource(test_kinds.DummyKind.validate),
        "def train": inspect.getsource(test_kinds.DummyKind.train),
        "class DummyAdapter": inspect.getsource(test_kinds.DummyAdapter),
    }
    for start, source in quoted.items():
        block = next((b for b in blocks if b.startswith(start)), None)
        assert block is not None, f"no block starting {start!r}"
        assert block.rstrip() == textwrap.dedent(source).rstrip(), f"the {start!r} block differs from the code"

    # The registry block is the real function plus the two lines a new kind adds.
    block = next(b for b in blocks if b.startswith("def register_builtin"))
    added = [line for line in block.splitlines() if "MyKind" in line or "my_kind" in line]
    assert len(added) == 2, "the registry block should add one import and one register call"
    kept = "\n".join(line for line in block.splitlines() if line not in added)
    assert kept.rstrip() == inspect.getsource(registry.register_builtin).rstrip()
