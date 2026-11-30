"""The Guides catalogue and its local links match the lab."""

import json
from pathlib import Path

from modellab.app import create_app
from modellab.config import Network

REPO_ROOT = Path(__file__).resolve().parents[2]
GUIDES = REPO_ROOT / "web/src/features/guides"


def test_every_reader_markdown_file_is_in_the_guides_catalogue():
    expected = ["README.md", "CONTRIBUTING.md", "THIRD-PARTY.md"]
    expected.extend(
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "docs").rglob("*.md")
        if not path.is_relative_to(REPO_ROOT / "docs/superpowers")
    )
    groups = json.loads((GUIDES / "guideCatalogue.json").read_text(encoding="utf-8"))
    listed = [path for group in groups for path in group["paths"]]
    assert sorted(listed) == sorted(expected)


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
