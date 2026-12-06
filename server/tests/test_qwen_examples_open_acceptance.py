"""Reopening a disposable acceptance lab's intent when the app starts in it.

The app may only prepare own Qwen examples in a separate disposable lab whose
data folder is the acceptance's own ``data`` folder (checked execution requires
the worker's data folder to be that folder). Reopening never widens the intent:
the same identity, the same folder identities, and still not production-ready.
"""
import os
import pytest

from modellab.fine_tuning import qwen_execution as e
from test_qwen_examples_execution import identity


def test_reopens_the_same_intent_for_its_own_data_folder(tmp_path):
    issued = e.issue_acceptance(tmp_path, identity(), root_opt_in=True)
    try:
        reopened = e.open_acceptance(issued.data_root, identity())
        try:
            assert reopened.record == issued.record and reopened.production_ready is False
            assert reopened.data_root == issued.data_root
        finally:
            reopened.close()
    finally:
        issued.close()


def test_a_different_identity_refuses(tmp_path):
    issued = e.issue_acceptance(tmp_path, identity(), root_opt_in=True)
    issued.close()
    with pytest.raises(ValueError):
        e.open_acceptance(issued.path / 'data', {**identity(), 'source_revision': 'f' * 64})


@pytest.mark.parametrize('damage', ['marker', 'extra', 'replaced_data', 'not_data'])
def test_a_changed_or_unexpected_lab_refuses(tmp_path, damage):
    issued = e.issue_acceptance(tmp_path, identity(), root_opt_in=True)
    issued.close()
    root = issued.path
    target = root / 'data'
    if damage == 'marker':
        marker = root / 'acceptance.json'
        marker.chmod(0o600); marker.write_bytes(marker.read_bytes().replace(b'"cpu"', b'"mps"')); marker.chmod(0o400)
    elif damage == 'extra':
        (root / 'other').mkdir()
    elif damage == 'replaced_data':
        # Make the new folder before removing the old one, then move it into
        # place. Removing first lets ext4 (GitHub's Linux runner) hand the freed
        # inode number straight back, so the "replacement" would be the same
        # (device, inode) and indistinguishable by any identity check.
        replacement = root.parent / 'replacement-data'
        replacement.mkdir(mode=0o700)
        os.rmdir(target); os.rename(replacement, target)
    else:
        target = root / 'elsewhere'
        target.mkdir(mode=0o700)
    with pytest.raises((ValueError, OSError)):
        e.open_acceptance(target, identity())


def test_an_ordinary_data_folder_refuses(tmp_path):
    data = tmp_path / 'data'
    data.mkdir(mode=0o700)
    with pytest.raises((ValueError, OSError)):
        e.open_acceptance(data, identity())
