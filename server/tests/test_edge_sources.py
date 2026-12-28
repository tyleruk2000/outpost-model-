"""The edge-inference guide quotes outside pages only as edgeSources.json records them (lab-4gh.9, phase 5).

The pages were read once, on the date the file gives; nothing here reads them again.
Each quotation must appear word for word in the guide, each page the guide links to
outside the lab must be one the file lists, and each listed page must name the saved
copy its quotations were checked against.
"""

import json
import re
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOURCES = json.loads((REPO / "web" / "src" / "features" / "edge" / "edgeSources.json").read_text())
GUIDE = (REPO / "docs" / "real-world" / "edge-inference.md").read_text()
ONE_LINE = re.sub(r"\s+", " ", GUIDE)


def test_every_quotation_is_in_the_guide_word_for_word_and_names_a_listed_page():
    assert SOURCES["facts"]
    for fact in SOURCES["facts"]:
        assert fact["page"] in SOURCES["pages"], fact["id"]
        assert fact["quote"] in ONE_LINE, fact["id"]


def test_every_page_has_its_address_date_and_saved_copy_and_is_linked_from_the_guide():
    read = date.fromisoformat(SOURCES["read"])
    assert read.strftime("%-d %B %Y") in ONE_LINE
    for key, page in SOURCES["pages"].items():
        assert page["address"].startswith("https://"), key
        assert f"]({page['address']})" in GUIDE, key
        copy = page["saved_copy"]
        assert re.fullmatch(r"[0-9a-f]{64}", copy["sha256"]) and copy["bytes"] > 0, key
        assert copy["fetched"].startswith("https://"), key
        if page["date_modified"] is not None:
            assert date.fromisoformat(page["date_modified"]) <= read, key
    used = {fact["page"] for fact in SOURCES["facts"]}
    assert used == set(SOURCES["pages"]), "a listed page with no quotation, or a quotation with no page"


def test_the_guide_links_outside_the_lab_only_to_pages_it_read():
    outside = {address for address in re.findall(r"\]\((https?://[^)\s]+)\)", GUIDE)
               if not address.startswith("http://127.0.0.1")}
    assert outside == {page["address"] for page in SOURCES["pages"].values()}
