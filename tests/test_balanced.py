from zipfile import ZipFile

import pytest

from synapse.balanced import extract, fixed_split, notebook
from synapse.common import CLASSES


def report_fixture():
    rows = []
    for label in CLASSES:
        for index in range(40):
            rows.append(dict(path=f'{label}/Training/{index}.png', label=label,
                             group=f'{label}-{index}', excluded=False, sha256=str(index)))
        rows.append(dict(path=f'{label}/Testing/heldout.png', label=label,
                         group=f'{label}-test', excluded=False, sha256='test'))
    # A train image similar to test must be removed, not moved into test.
    rows.append(dict(path='glioma/Training/leak.png', label='glioma', group='glioma-test', excluded=False, sha256='leak'))
    # A within-training duplicate group must stay together.
    rows.append(dict(path='glioma/Training/copy.png', label='glioma', group='glioma-0', excluded=False, sha256='0'))
    return dict(rows=rows)


def test_fixed_test_and_group_isolation(tmp_path):
    original = report_fixture()
    report, manifest = fixed_split(original, tmp_path)
    assert len(manifest['parts']['test']) == 4
    assert all('/Testing/' in row['path'] for row in manifest['parts']['test'])
    assert report['exclusion_reasons'] == {'similar_to_supplied_test': 1}
    assert original['rows'][-2]['excluded'] is False
    paths = [row['path'] for rows in manifest['parts'].values() for row in rows]
    assert 'glioma/Training/leak.png' not in paths
    groups = [{row['group'] for row in rows} for rows in manifest['parts'].values()]
    assert all(not a & b for i, a in enumerate(groups) for b in groups[i+1:])
    again = fixed_split(original, tmp_path)[1]
    assert again == manifest


def test_conflicting_labels_excluded_and_reported(tmp_path):
    fixture = report_fixture()
    fixture['rows'][0]['excluded'] = True
    report, manifest = fixed_split(fixture, tmp_path)
    assert report['exclusion_reasons']['conflicting_labels'] == 1
    assert not any(row['path'] == 'glioma/Training/0.png' for rows in manifest['parts'].values() for row in rows)


def test_archive_validation_before_extraction(tmp_path):
    archive = tmp_path / 'bad.zip'
    with ZipFile(archive, 'w') as bundle:
        bundle.writestr('Training/glioma/good.png', b'image')
        bundle.writestr('Training/glioma/../../outside.png', b'bad')
    with pytest.raises(ValueError, match='Unsafe'):
        extract(archive, tmp_path / 'images')
    assert not (tmp_path / 'images').exists()


def test_extraction_preserves_source_and_refuses_changed_file(tmp_path):
    archive = tmp_path / 'ok.zip'
    with ZipFile(archive, 'w') as bundle:
        bundle.writestr('Training/glioma/example.png', b'image')
        bundle.writestr('Testing/glioma/example.png', b'test')
    root = tmp_path / 'images'
    assert extract(archive, root) == 2
    assert (root / 'glioma/Training/example.png').read_bytes() == b'image'
    assert (root / 'glioma/Testing/example.png').read_bytes() == b'test'
    assert extract(archive, root) == 2
    (root / 'glioma/Training/example.png').write_bytes(b'changed')
    with pytest.raises(ValueError, match='differs'):
        extract(archive, root)


def test_notebook_isolated_and_final_test_off():
    nb = notebook()
    cells = [''.join(cell['source']) for cell in nb['cells']]
    for index, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'cell-{index}', 'exec')
    combined = '\n'.join(cells)
    assert 'synapse-colab-data.zip' not in combined
    assert "EXPERIMENT='synapse-balanced7200-v1'" in combined
    assert 'synapse-7200-data.zip' in combined
    assert "'--validation-only'" in combined
    assert 'RUN_FINAL_TEST=False' in combined
    assert '/content/synapse_ai' not in combined

def test_dataset_root_and_source_counts(tmp_path, monkeypatch):
    from synapse import train, common
    assert common.DATA == common.ROOT / 'datasets' / 'balanced7200' / 'images'
    monkeypatch.setattr(train, 'DATA', tmp_path)
    monkeypatch.setattr(train, 'ART', tmp_path)
    parts = {k: [] for k in ('train', 'selection', 'calibration', 'threshold', 'test')}
    common.save(tmp_path / 'manifest.json', dict(protocol='supplied-testing-group-split-7200-v1',
                                                supplied_test=True, parts=parts))
    with pytest.raises(ValueError, match='7200 images'):
        train.verify_manifest()
