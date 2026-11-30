"""Source excerpts: the marked regions of the teaching code, for "where this happens in the code"."""

from pathlib import Path

import pytest

from modellab.app import create_app
from modellab.source import excerpts

REPO_ROOT = Path(__file__).resolve().parents[2]
TITLES = {"outer": "Outer", "inner": "Inner", "twice": "Twice", "open": "Open", "a": "A", "empty": "Empty"}


def test_every_required_name_resolves_to_code(lab):
    listed = lab.client.get("/api/source").json()
    assert {item["name"] for item in listed} == set(excerpts.REQUIRED)
    assert all(set(item) == {"name", "file", "title"} and item["title"] for item in listed)
    for name in excerpts.REQUIRED:
        response = lab.client.get(f"/api/source/{name}")
        assert response.status_code == 200, (name, response.json())
        excerpt = response.json()
        assert set(excerpt) - {"line_numbers"} == {"name", "file", "start_line", "code"}
        assert excerpt["name"] == name and excerpt["code"].strip()
        # `start_line` is the real line of the first line of code in that file.
        lines = (REPO_ROOT / excerpt["file"]).read_text(encoding="utf-8").splitlines()
        first = excerpt["code"].splitlines()[0]
        assert lines[excerpt["start_line"] - 1].strip() == first.strip()
        assert "[excerpt" not in excerpt["code"] and "[/excerpt" not in excerpt["code"]
        # Step markers anchor the walkthrough to lines; learners do not see them.
        assert "[step" not in excerpt["code"]


def test_excerpts_are_dedented_and_files_are_relative(lab):
    excerpt = lab.client.get("/api/source/top_k").json()
    assert excerpt["file"] == "server/modellab/model/sampling.py"
    assert "line_numbers" not in excerpt
    # The region is indented inside `adjust`; the excerpt starts at the margin.
    assert excerpt["code"].startswith("# Top-k")


def test_the_bpe_excerpts_show_the_helpers_they_call(lab):
    train = lab.client.get("/api/source/bpe_train").json()["code"]
    assert "def _count_pairs(" in train and "def _merge_pair(" in train and "def train(" in train
    encode = lab.client.get("/api/source/bpe_encode").json()["code"]
    assert "def _merge_pair(" in encode and "def encode(" in encode
    assert "def train(" not in encode and "def _count_pairs(" not in encode


@pytest.mark.parametrize("name", ["bpe_train", "bpe_encode"])
def test_overlapping_bpe_excerpt_lines_point_to_the_real_python_file(lab, name):
    excerpt = lab.client.get(f"/api/source/{name}").json()
    actual = (REPO_ROOT / excerpt["file"]).read_text(encoding="utf-8").splitlines()
    numbers = excerpt["line_numbers"]
    assert numbers[0] == excerpt["start_line"] and numbers[-1] - numbers[0] >= len(numbers)
    for number, code in zip(numbers, excerpt["code"].splitlines(), strict=True):
        assert actual[number - 1].strip() == code.strip()


def test_dataset_record_shows_the_columns_the_writer_uses(lab):
    response = lab.client.get("/api/source/dataset_record")
    assert response.status_code == 200
    excerpt = response.json()
    assert excerpt["file"] == "server/modellab/datasets/records.py"
    for column in ("text", "source", "doc", "doc_index", "position", "chars"):
        assert f'("{column}",' in excerpt["code"]


def test_dataset_reader_shows_how_files_are_routed(lab):
    response = lab.client.get("/api/source/dataset_reader")
    assert response.status_code == 200
    code = response.json()["code"]
    assert "book_text(data, kind)" in code
    assert "table_text(data, kind, encoding, text_column)" in code


def test_timeline_alignment_excerpt_contains_the_rotation_calculation(lab):
    response = lab.client.get("/api/source/timeline_align")
    assert response.status_code == 200
    excerpt = response.json()
    assert excerpt["file"] == "server/modellab/inspect/timeline.py"
    assert excerpt["code"].startswith("def align(")
    assert "torch.linalg.svd(cross)" in excerpt["code"]
    assert "points @ (u @ vt)" in excerpt["code"]


def test_unknown_name_is_not_found(lab):
    response = lab.client.get("/api/source/no_such_thing")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "excerpt_not_found"


def write(root: Path, name: str, text: str) -> None:
    path = root / "pkg" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_regions_nest_and_overlap(tmp_path):
    write(tmp_path, "a.py", "\n".join([
        "x = 0",
        "    # [excerpt: outer]",
        "    a = 1",
        "    # [excerpt: inner]",
        "    b = 2",
        "    # [/excerpt: outer]",
        "    c = 3",
        "    # [/excerpt]",
        "",
    ]))
    found = excerpts.scan(tmp_path, tmp_path / "pkg", TITLES)
    assert found["outer"].code == "a = 1\nb = 2"
    assert (found["outer"].file, found["outer"].start_line) == ("pkg/a.py", 3)
    assert found["inner"].code == "b = 2\nc = 3"
    assert found["inner"].start_line == 5
    assert found["outer"].title == "Outer"


def test_step_markers_are_stripped_and_resolve_to_their_line(tmp_path):
    write(tmp_path, "a.py", "\n".join([
        "# [excerpt: outer]",
        "a = 1  # [step: first]",
        "b = a + 1  # (1,) [step: second, other]",
        "# [/excerpt]",
        "",
    ]))
    found = excerpts.scan(tmp_path, tmp_path / "pkg", TITLES)
    assert found["outer"].code == "a = 1\nb = a + 1  # (1,)"
    assert dict(found["outer"].steps) == {"first": 2, "second": 3, "other": 3}


def test_a_step_mentioned_in_a_string_is_not_a_marker(tmp_path):
    write(tmp_path, "a.py", '"""Mark a line with `# [step: id]`."""\n# [excerpt: outer]\ns = "# [step: no]"\n# [/excerpt]\n')
    found = excerpts.scan(tmp_path, tmp_path / "pkg", TITLES)
    assert found["outer"].steps == () and found["outer"].code == 's = "# [step: no]"'


@pytest.mark.parametrize("text", [
    "a = 1  # [step: loose]\n",  # outside any excerpt
    "# [excerpt: outer]\na = 1  # [step: twice]\nb = 1  # [step: twice]\n# [/excerpt]\n",
    "# [excerpt: outer]\na = 1  # [step: a,b]\n# [/excerpt]\n",  # malformed: no space after the comma
    "# [excerpt: outer]\na = 1  # [step: a] and more\n# [/excerpt]\n",  # not at the end
])
def test_a_misplaced_or_repeated_step_is_an_error(tmp_path, text):
    write(tmp_path, "a.py", text)
    with pytest.raises(ValueError):
        excerpts.scan(tmp_path, tmp_path / "pkg", TITLES)


def test_a_region_without_a_title_is_an_error(tmp_path):
    write(tmp_path, "a.py", "# [excerpt: untitled]\nx = 1\n# [/excerpt]\n")
    with pytest.raises(ValueError, match="untitled"):
        excerpts.scan(tmp_path, tmp_path / "pkg", TITLES)


def test_a_broken_region_stops_the_app_starting(tmp_path, monkeypatch):
    package = tmp_path / "pkg"
    write(tmp_path, "a.py", "# [excerpt: twice]\nx = 1\n# [/excerpt]\n# [excerpt: twice]\ny = 1\n# [/excerpt]\n")
    monkeypatch.setattr(excerpts, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(excerpts, "PACKAGE_DIR", package)
    excerpts.all_excerpts.cache_clear()
    try:
        with pytest.raises(ValueError, match="twice"):
            create_app(tmp_path / "data")
    finally:
        excerpts.all_excerpts.cache_clear()


def test_a_duplicated_name_is_an_error(tmp_path):
    write(tmp_path, "a.py", "# [excerpt: twice]\nx = 1\n# [/excerpt]\n")
    write(tmp_path, "b.py", "# [excerpt: twice]\ny = 1\n# [/excerpt]\n")
    with pytest.raises(ValueError, match="twice"):
        excerpts.scan(tmp_path, tmp_path / "pkg", TITLES)


@pytest.mark.parametrize("text", [
    "# [excerpt: open]\nx = 1\n",  # never closed
    "x = 1\n# [/excerpt]\n",  # closed but never opened
    "# [excerpt: a]\nx = 1\n# [/excerpt: b]\n",  # closes a different name
    "# [excerpt: empty]\n\n# [/excerpt]\n",  # no code
])
def test_a_broken_region_is_an_error(tmp_path, text):
    write(tmp_path, "a.py", text)
    with pytest.raises(ValueError):
        excerpts.scan(tmp_path, tmp_path / "pkg", TITLES)
