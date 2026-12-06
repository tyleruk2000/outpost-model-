"""The Guides catalogue and its local links match the lab."""

import json
import subprocess
from pathlib import Path, PurePosixPath

from modellab.app import create_app
from modellab.config import Network

REPO_ROOT = Path(__file__).resolve().parents[2]
GUIDES = REPO_ROOT / "web/src/features/guides"


# Markdown in the repository that is deliberately not a reader guide, each with its reason.
# Every other Markdown file must be in the Guides catalogue, so a new README or guide
# fails this test until someone decides where it belongs.
NOT_READER_MARKDOWN = {
    # Design records, plans and hand-over history for the people and agents building the lab.
    "docs/superpowers/**",
    # Instructions for coding agents, not for a learner.
    "AGENTS.md",
    # The web app's design system for people changing how it looks: tokens, component
    # patterns and chart rules, derived from the shipped CSS. A contributor's reference.
    "DESIGN.md",
    # Skills and their licences used by coding agents (see .agents/skills/UPSTREAM.md).
    ".agents/**",
    # The issue tracker's own files.
    ".beads/**",
    # How to write a control's explanation entry: a contributor's checklist for the
    # control registry, kept beside the code it governs.
    "web/src/content/controls/README.md",
    # Packages installed into local folders; never tracked, listed in case git ignores fail.
    "**/node_modules/**",
    "**/.venv/**",
}


def _repository_markdown():
    """Markdown files git tracks or would track (untracked but not ignored)."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.md"],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    ).stdout
    return {path for path in listed.split("\0") if path and (REPO_ROOT / path).is_file()}


def test_every_reader_markdown_file_is_in_the_guides_catalogue():
    groups = json.loads((GUIDES / "guideCatalogue.json").read_text(encoding="utf-8"))
    listed = [path for group in groups for path in group["paths"]]
    assert len(listed) == len(set(listed)), "A guide is listed twice"
    readers = {
        path for path in _repository_markdown()
        if not any(PurePosixPath(path).full_match(rule) for rule in NOT_READER_MARKDOWN)
    }
    assert sorted(readers - set(listed)) == [], (
        "Add these to web/src/features/guides/guideCatalogue.json and catalogue.ts, "
        "or to NOT_READER_MARKDOWN with a reason"
    )
    assert sorted(set(listed) - readers) == [], "The catalogue lists files that are missing or excluded"


def test_the_exclusion_list_still_matches_something():
    markdown = _repository_markdown()
    unused = sorted(
        rule for rule in NOT_READER_MARKDOWN
        if not rule.startswith("**/") and not any(PurePosixPath(path).full_match(rule) for path in markdown)
    )
    assert unused == []


def test_guide_api_links_match_the_registered_get_endpoints(tmp_path):
    network = Network(
        enabled=True, bind="127.0.0.1", hosts=("127.0.0.1",), roots=(tmp_path,), machine="Test lab"
    )
    app = create_app(tmp_path / "data", network=network)
    readable = sorted(
        path
        for path, methods in app.openapi()["paths"].items()
        if "get" in methods and path.startswith(("/api/", "/v1/"))
    )
    listed = json.loads((GUIDES / "guideApiPaths.json").read_text(encoding="utf-8"))
    assert sorted(listed) == readable
