import hashlib
from pathlib import Path
import pandas as pd
import pytest
from PIL import Image
from car_logo.audit import scan_dataset
from car_logo.leakage import candidate_pairs, CANDIDATE_COLUMNS, manifest_digest
from car_logo.vlr40 import grouped_validation_split, prepare


def test_grouped_validation_preserves_original_test_and_groups():
    rows = []
    for label in ['a', 'b']:
        for i in range(12):
            rows.append(dict(path=f'{label}-{i}', label=label, split='train',
                             sha256=f'{label}-{i}', group_id=f'{label}-{i // 2}'))
        rows.append(dict(path=f'{label}-test', label=label, split='test',
                         sha256=f'{label}-test', group_id=f'{label}-test'))
    frame = pd.DataFrame(rows)
    first = grouped_validation_split(frame)
    pd.testing.assert_frame_equal(first, grouped_validation_split(frame))
    assert first.groupby('group_id').split.nunique().max() == 1
    assert set(first[first.split == 'test'].path) == {'a-test', 'b-test'}
    assert set(first[first.split == 'val'].label) == {'a', 'b'}
    with pytest.raises(ValueError, match='validation_ratio'):
        grouped_validation_split(frame, ratio=1)


def test_train_test_prepare_reproducible_and_retains_test_duplicate(tmp_path):
    raw_dir = tmp_path / 'raw'
    for label, base in [('a', 30), ('b', 170)]:
        for split, count in [('train', 8), ('test', 2)]:
            folder = raw_dir / split / label
            folder.mkdir(parents=True)
            for i in range(count):
                Image.new('RGB', (20 + i, 20 if split == 'train' else 21), (base + i, 0, 0)).save(folder / f'{i}.png')
    duplicated = raw_dir / 'train/a/copy.png'
    duplicated.write_bytes((raw_dir / 'test/a/0.png').read_bytes())
    raw, _, _ = scan_dataset(raw_dir)
    candidates = pd.DataFrame(candidate_pairs(raw, 5), columns=CANDIDATE_COLUMNS)
    indexed = raw.set_index('path')
    decisions = []
    for row in candidates.itertuples():
        ha, hb = indexed.loc[row.image_a, 'sha256'], indexed.loc[row.image_b, 'sha256']
        decisions.append(dict(pair_id=row.pair_id, path_a=str(Path(row.image_a).relative_to(raw_dir)),
                              path_b=str(Path(row.image_b).relative_to(raw_dir)), sha256_a=ha, sha256_b=hb,
                              decision='same_source' if ha == hb else 'distinct', reviewer='fixture', reason='synthetic identity'))
    review = tmp_path / 'review.csv'
    pd.DataFrame(decisions).to_csv(review, index=False)
    cfg = dict(raw_dir=str(raw_dir), processed_dir=str(tmp_path / 'processed'),
               artifact_dir=str(tmp_path / 'artifacts'), review_decisions=str(review), seed=42)
    manifest, report = prepare(cfg)
    digest = manifest_digest(tmp_path / 'processed/manifest.csv')
    assert report['test_preserved'] and report['excluded_images'] == 1
    assert len(manifest[manifest.split == 'test']) == 4
    assert str(duplicated) not in set(manifest.path)
    second, _ = prepare(cfg)
    pd.testing.assert_frame_equal(manifest, second)
    assert manifest_digest(tmp_path / 'processed/manifest.csv') == digest
    # A stale decision cannot approve changed source bytes.
    Image.new('RGB', (20, 20), 'green').save(raw_dir / 'train/a/0.png')
    with pytest.raises(ValueError, match='identity mismatch'):
        prepare(cfg)


def test_group_aware_cv_never_shares_a_family_across_folds():
    from sklearn.model_selection import StratifiedGroupKFold
    rows = []
    for label in ['a', 'b']:
        for group in range(9):
            for variant in range(2):
                rows.append(dict(label=label, group_id=f'{label}-{group}'))
    rows = pd.DataFrame(rows)
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    for train, heldout in cv.split(rows, rows.label, rows.group_id):
        assert set(rows.iloc[train].group_id).isdisjoint(rows.iloc[heldout].group_id)
        assert set(rows.iloc[train].label) == {'a', 'b'}
