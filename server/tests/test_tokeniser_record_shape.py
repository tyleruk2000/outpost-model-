"""A tokeniser's `info.json` keeps exactly the shape the lab has always written.

`TokeniserInfo` is read with `TokeniserInfo(**record)` (`tokenisers/store.py`), and the
source-locked training worker reads every run's tokeniser through `get_tokeniser`. A key
in `info.json` that is not a field makes that tokeniser unreadable, and a field added to
the dataclass changes the record of every tokeniser already stored. So a new fact about
a tokeniser is kept in its own file beside `info.json`, as `received.json` does for the
fleet's "received from" mark (`tokenisers/received_mark.py`), as datasets do
(`tests/test_dataset_record_shape.py`).
"""

import json
from dataclasses import fields

import pytest

from modellab.errors import LabError
from modellab.tokenisers import store

# The keys of `TokeniserInfo`, in order, as every stored `info.json` holds them
# (`fitting_input` is left out of a record that has none: `store._stored_info`).
TOKENISER_INFO_KEYS = ("id", "type", "dataset_id", "vocab_size", "status", "created_at", "error", "fitting_input")

WHY = (
    "TokeniserInfo is serialised whole into every tokeniser's info.json and read back with "
    "TokeniserInfo(**record), also by the source-locked training worker (get_tokeniser). "
    "Adding, removing or renaming a field changes every tokeniser already stored. Keep a new "
    "fact about a tokeniser in its own file beside info.json (as received.json does for the "
    "fleet's 'received from' mark, tokenisers/received_mark.py), not in TokeniserInfo."
)


class _Bus:
    def publish(self, event: dict) -> None:
        pass


def _dataset(tmp_path):
    from modellab.datasets.sources import TextSource
    from modellab.datasets.store import create_dataset

    return create_dataset(tmp_path, "Made today", sources=[TextSource(type="text", title="One",
                                                                      text="A calm harbour at dawn. " * 40)])


def test_tokeniser_info_fields_are_pinned():
    assert tuple(field.name for field in fields(store.TokeniserInfo)) == TOKENISER_INFO_KEYS, WHY


def test_a_tokeniser_made_today_is_stored_in_the_pinned_shape(tmp_path):
    info = store.create_tokeniser(tmp_path, _Bus(), _dataset(tmp_path).id, "char", None)
    raw = json.loads((tmp_path / "tokenisers" / info.id / "info.json").read_text(encoding="utf-8"))
    assert tuple(raw) == TOKENISER_INFO_KEYS, WHY


def test_a_key_that_is_not_a_field_makes_the_tokeniser_unreadable(tmp_path):
    """Why the mark can never be a key of `info.json`."""
    info = store.create_tokeniser(tmp_path, _Bus(), _dataset(tmp_path).id, "char", None)
    path = tmp_path / "tokenisers" / info.id / "info.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "received_from": None}),
                    encoding="utf-8")
    with pytest.raises(LabError) as refused:
        store.get_tokeniser(tmp_path, info.id)
    assert refused.value.code == "tokeniser_unreadable"
    assert store.list_tokenisers(tmp_path) == []
