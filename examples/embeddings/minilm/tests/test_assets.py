import hashlib
from pathlib import Path

import pytest


def make_assets(tmp_path, monkeypatch):
    from assets import Asset, BASE
    import assets

    files = {"config.json": b"{}", "nested/tokenizer.json": b'{"test":true}'}
    specs = tuple(
        Asset(name, len(data), "git-blob-sha1", hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest())
        for name, data in files.items()
    )
    monkeypatch.setattr(assets, "BASE", BASE.__class__(BASE.repository, BASE.revision, BASE.licence, specs))
    source = tmp_path / "source"
    for name, data in files.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    store = tmp_path / "lab"
    store.mkdir()
    return source, store, files


def test_import_publishes_exact_bytes_exclusively(tmp_path, monkeypatch):
    from assets import AssetError, import_base, verify_base

    source, store, files = make_assets(tmp_path, monkeypatch)
    result = import_base(source, store)
    assert result.parent == store
    assert {name: (result / name).read_bytes() for name in files} == files
    assert verify_base(result).total_bytes == sum(map(len, files.values()))
    with pytest.raises(AssetError, match="already exists"):
        import_base(source, store)
    assert list(store.iterdir()) == [result]


@pytest.mark.parametrize("change", ["missing", "changed", "oversized", "extra", "symlink", "hardlink", "fifo", "nested-link", "root-link", "ancestor-link"])
def test_import_refuses_inexact_payload_without_publication(tmp_path, monkeypatch, change):
    from assets import AssetError, import_base

    source, store, _ = make_assets(tmp_path, monkeypatch)
    tokeniser = source / "nested/tokenizer.json"
    elsewhere = tmp_path / "elsewhere"
    if change == "missing":
        tokeniser.unlink()
    elif change == "changed":
        tokeniser.write_bytes(b'{"test":null}')
    elif change == "oversized":
        tokeniser.write_bytes(b'{"test":false}')
    elif change == "extra":
        (source / "pytorch_model.bin").touch()
    elif change == "symlink":
        tokeniser.rename(elsewhere)
        tokeniser.symlink_to(elsewhere)
    elif change == "hardlink":
        elsewhere.hardlink_to(tokeniser)
    elif change == "fifo":
        import os

        tokeniser.unlink()
        os.mkfifo(tokeniser)
    elif change == "nested-link":
        tokeniser.parent.rename(elsewhere)
        tokeniser.parent.symlink_to(elsewhere, target_is_directory=True)
    elif change == "root-link":
        source.rename(elsewhere)
        source.symlink_to(elsewhere, target_is_directory=True)
    elif change == "ancestor-link":
        alias = tmp_path / "alias"
        alias.symlink_to(source.parent, target_is_directory=True)
        source = alias / source.name

    with pytest.raises(AssetError, match="complete|plain|pinned"):
        import_base(source, store)
    assert list(store.iterdir()) == []


def test_import_refuses_linked_store(tmp_path, monkeypatch):
    from assets import AssetError, import_base

    source, store, _ = make_assets(tmp_path, monkeypatch)
    alias = tmp_path / "alias"
    alias.symlink_to(store, target_is_directory=True)
    with pytest.raises(AssetError, match="plain"):
        import_base(source, alias)
    assert not list(store.iterdir())


def test_import_preserves_an_existing_empty_destination(tmp_path, monkeypatch):
    from assets import BASE_ID, AssetError, import_base

    source, store, _ = make_assets(tmp_path, monkeypatch)
    old = store / BASE_ID
    old.mkdir()
    identity = old.stat().st_ino
    with pytest.raises(AssetError, match="already exists"):
        import_base(source, store)
    assert old.stat().st_ino == identity
    assert not list(old.iterdir())
    assert list(store.iterdir()) == [old]
