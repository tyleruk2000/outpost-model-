"""The ONNX export's weight scale is chosen the same way from the page and from a terminal.

The route used to pass `--per-channel` only when it was chosen, while the export tool
defaulted to one scale per matrix; a terminal run without the flag then used the recipe
docs/embedding-training.md records as missing the cosine floor. Both now default to one
scale per output channel, and the route names its choice either way.
"""

from pathlib import Path

import pytest

from modellab.embeddings import export_routes

EXPORT = Path(__file__).resolve().parents[2] / "examples" / "embeddings" / "minilm" / "export.py"


class _Stop(Exception):
    pass


@pytest.mark.parametrize(("per_channel", "flag"), [(True, "--per-channel"), (False, "--no-per-channel")])
def test_the_route_names_the_chosen_scale_to_the_export_tool(tmp_path, per_channel, flag):
    seen = []

    class Session:
        data_dir = tmp_path

        def run_command(self, command, timeout):
            seen.append(command)
            raise _Stop

    publication = tmp_path / "publication"
    publication.mkdir()
    with pytest.raises(_Stop):
        export_routes._invoke(Session(), {"python": "python", "node": "node"}, {"lineage_sha256": "a" * 64, "folder": "f"},
                              publication, per_channel)
    assert seen[0][-1] == flag


def test_the_export_tool_defaults_to_one_scale_per_output_channel():
    source = EXPORT.read_text(encoding="utf-8")
    assert '"--per-channel", action=argparse.BooleanOptionalAction, default=True' in source
    assert "per_channel: bool = True" in source


def test_the_trace_starts_at_the_first_word_piece_as_the_page_does():
    # Position 0 is the [CLS] marker; the page starts at 1, the first word piece, and an
    # omitted position now means the same thing.
    from modellab.embeddings.minilm_routes import TracePosition

    assert TracePosition().position == 1
    assert TracePosition(position=0).position == 0
