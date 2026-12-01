"""Local ZIP preview/import uses real uploads and the usual dataset pipeline."""
import stat
import warnings
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import pytest


def zipped(entries, compression=0):
    out = BytesIO()
    with ZipFile(out, 'w', compression=compression) as archive:
        for name, data in entries:
            archive.writestr(name, data)
    return out.getvalue()


def upload(lab, data):
    response = lab.client.post('/api/uploads', files={'file': ('Notion.zip', data)})
    assert response.status_code == 200
    return response.json()['id']


def preview(lab, id):
    return lab.client.get(f'/api/uploads/{id}/archive')


def take(lab, id, members):
    return lab.client.post(f'/api/uploads/{id}/archive', json={'members': members})


def test_preview_and_selected_members_become_real_dataset(lab):
    id = upload(lab, zipped([('Notes/Radio.md', 'A radio sends signals. ' * 12),
                            ('Other/Radio.md', 'Another page.'), ('Table.csv', 'Name,Notes\nFalcon,Three servers'),
                            ('photo.png', b'png'), ('__MACOSX/._Radio.md', 'metadata'), ('nested.zip', b'zip')]))
    result = preview(lab, id)
    assert result.status_code == 200
    rows = {row['path']: row for row in result.json()['entries']}
    assert rows['Notes/Radio.md']['selectable'] and rows['Table.csv']['selectable']
    for name in ['photo.png', '__MACOSX/._Radio.md', 'nested.zip']:
        assert not rows[name]['selectable'] and rows[name]['reason']
    imported = take(lab, id, ['Notes/Radio.md', 'Other/Radio.md'])
    assert imported.status_code == 200
    sources = imported.json()['uploads']
    assert len({r['id'] for r in sources}) == 2
    made = lab.client.post('/api/datasets', json={'name': 'Notes', 'private': True,
        'sources': [{'type': 'upload', 'id': r['id']} for r in sources]})
    assert made.status_code == 200
    from modellab.datasets.store import read_dataset
    saved = read_dataset(lab.data_dir, made.json()['id'])
    assert saved.status == 'ready'
    assert saved.sources[0]['archive_name'] == 'Notion.zip'
    assert saved.sources[0]['archive_path'] == 'Notes/Radio.md'
    assert 'radio sends' in lab.client.get(f'/api/datasets/{saved.id}/data?split=train').json()['text']


@pytest.mark.parametrize('name', ['../escape.md', '/absolute.md', 'a/../b.md', 'a\\b.md', 'C:/file.md'])
def test_unsafe_paths_are_refused(lab, name):
    id = upload(lab, zipped([(name, 'no')]))
    assert preview(lab, id).status_code == 400
    assert take(lab, id, [name]).status_code == 400


def test_duplicate_names_and_links_are_refused(lab):
    link = ZipInfo('link.md'); link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    for entries in [[('a.md', 'one'), ('a.md', 'two')], [(link, '/etc/passwd')]]:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            id = upload(lab, zipped(entries))
        assert preview(lab, id).status_code == 400


def test_bounds_and_corruption_are_refused(lab, monkeypatch):
    from modellab.datasets import formats
    monkeypatch.setattr(formats, 'MAX_ENTRIES', 1)
    id = upload(lab, zipped([('a.md', 'one'), ('b.md', 'two')]))
    assert preview(lab, id).status_code == 400
    assert preview(lab, upload(lab, b'not a zip')).status_code == 400
    id = upload(lab, zipped([('bomb.md', 'a' * 100_000)], ZIP_DEFLATED))
    assert preview(lab, id).status_code == 400


@pytest.mark.parametrize('selection', [[], ['missing.md'], ['a.md', 'a.md'], ['photo.png']])
def test_invalid_selections_create_no_uploads(lab, selection):
    id = upload(lab, zipped([('a.md', 'one'), ('photo.png', b'png')]))
    before = set((lab.data_dir / 'uploads').iterdir())
    assert take(lab, id, selection).status_code in (400, 422)
    assert set((lab.data_dir / 'uploads').iterdir()) == before


def test_crc_failure_rolls_back_all_selected_uploads(lab):
    raw = bytearray(zipped([('one.md', 'first'), ('two.md', 'second')]))
    raw[raw.index(b'second')] = ord('X')
    id = upload(lab, bytes(raw))
    before = set((lab.data_dir / 'uploads').iterdir())
    assert take(lab, id, ['one.md', 'two.md']).status_code == 400
    assert set((lab.data_dir / 'uploads').iterdir()) == before


def test_empty_archive_and_missing_upload(lab):
    assert preview(lab, upload(lab, zipped([]))).json()['entries'] == []
    assert preview(lab, 'bad-id').json()['error']['code'] == 'upload_not_found'


def test_sanitised_names_keep_their_original_structured_format(lab):
    id = upload(lab, zipped([('Folder/ .csv', 'text,secret\nChosen writing,Do not include this column\n')]))
    receipt = take(lab, id, ['Folder/ .csv']).json()['uploads'][0]
    made = lab.client.post('/api/datasets', json={'name': 'CSV',
        'sources': [{'type': 'upload', 'id': receipt['id'], 'text_column': 'text'}]}).json()
    from test_datasets import wait_built
    assert wait_built(lab, made['id']).status == 'ready'
    response = lab.client.get(f'/api/datasets/{made["id"]}/data?split=train')
    assert response.status_code == 200
    page = response.json()['text']
    assert page.startswith('Chosen')
    assert 'secret' not in page and 'Do not include' not in page


def test_selection_body_is_bounded_before_decoding(lab):
    # A chunked request cannot evade the cap by omitting Content-Length.
    response = lab.client.post('/api/uploads/abcdef123456/archive',
                               content=iter([b' ' * (1024**2)] * 7),
                               headers={'Content-Type': 'application/json'})
    assert response.status_code == 413
    assert response.json()['error']['code'] == 'archive_selection_too_large'
