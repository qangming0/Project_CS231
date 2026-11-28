import hashlib

import pandas as pd
import pytest
from PIL import Image

from car_logo.leakage import candidate_pairs, snapshot_manifest, validate_manifest
from car_logo.prepare import inspect_presplit_dataset


def test_presplit_exact_policy_and_conflicts(tmp_path):
    for split in ('train', 'val', 'test'):
        for label in ('a', 'b'):
            folder = tmp_path / split / label
            folder.mkdir(parents=True)
            Image.new('RGB', (12, 12), (len(split) * 10, ord(label), 0)).save(folder / 'unique.png')
    # Exact duplicates retain test, regardless of path sort order.
    content = (tmp_path / 'test/a/unique.png').read_bytes()
    (tmp_path / 'train/a/copy.png').write_bytes(content)
    # Ambiguous content excludes both labels in all splits.
    Image.new('RGB', (7, 7), 'yellow').save(tmp_path / 'train/a/conflict.png')
    (tmp_path / 'val/b/conflict.png').write_bytes((tmp_path / 'train/a/conflict.png').read_bytes())
    df, report = inspect_presplit_dataset(tmp_path)
    assert report['conflicting_label_rows_removed'] == 2
    assert not df.sha256.duplicated().any()
    assert df.loc[df.sha256 == hashlib.sha256(content).hexdigest(), 'split'].tolist() == ['test']
    assert report['classes_missing_in_any_split'] == []


def test_exhaustive_candidates_match_bruteforce():
    rows = pd.DataFrame([
        {'path': str(i), 'label': 'a' if i < 4 else 'b',
         'split': 'train' if i % 2 else 'val', 'dhash': f'{h:016x}'}
        for i, h in enumerate([0, 1, 3, 7, 255])])
    actual = {(r[1], r[2], r[7]) for r in candidate_pairs(rows, 2)}
    expected = set()
    for i, a in rows.iterrows():
        for j, b in rows.iterrows():
            distance = (int(a.dhash, 16) ^ int(b.dhash, 16)).bit_count()
            if i < j and distance <= 2 and (a.label != b.label or a.split != b.split or a.split == b.split == 'train'):
                expected.add((a.path, b.path, distance))
    assert actual == expected


def test_snapshot_immutable_and_manifest_validation(tmp_path):
    path = tmp_path / 'manifest.csv'
    df = pd.DataFrame([{'path': s, 'label': 'a', 'split': s, 'sha256': s}
                       for s in ('train', 'val', 'test')])
    validate_manifest(df)
    df.to_csv(path, index=False)
    digest, snap = snapshot_manifest(path)
    assert snapshot_manifest(path) == (digest, snap)
    original = snap.read_bytes()
    path.write_text('changed')
    assert snapshot_manifest(path)[0] != digest
    assert snap.read_bytes() == original
    with pytest.raises(ValueError, match='Every class'):
        validate_manifest(df.iloc[:2])
    with pytest.raises(ValueError, match='Duplicate'):
        validate_manifest(pd.concat([df, df.iloc[:1]]))
