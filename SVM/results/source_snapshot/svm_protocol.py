"""Locked audit-v3 manifest and fold validation. No dataset filtering is guessed here."""
from pathlib import Path, PurePosixPath
import hashlib
import io
import json

import pandas as pd
from PIL import Image, ImageOps

from shared_features import sha_file

EXPECTED_MANIFEST_SHA256 = '348c720e13c1ae63c565105053fc413db019a094d5d726dec0b4b443397bc8dd'
EXPECTED_FOLDS_SHA256 = '2450677b95191e279cd2c8ceb6bcdcdf0f0847fd8aab25abe0c16b07d125cfa2'


def checked_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def portable_relative(value):
    item = PurePosixPath(str(value))
    if item.is_absolute() or '..' in item.parts or '\\' in str(value) or ':' in str(value):
        raise ValueError(f'Unsafe relative_path: {value}')
    return item


def verify_fold_table(frame, development, expected_folds):
    required = {'relative_path', 'label', 'group_id', 'fold', 'partition'}
    if not required.issubset(frame):
        raise ValueError(f'Fold columns missing: {required-set(frame)}')
    if set(frame.fold) != set(range(expected_folds)):
        raise ValueError('Wrong fold IDs')
    lookup = development.set_index('relative_path')
    expected_paths, classes = set(lookup.index), set(development.label)
    validation_paths = []
    folds = []
    index = {p: i for i, p in enumerate(development.relative_path)}
    for fold, rows in frame.groupby('fold', sort=True):
        if rows.relative_path.duplicated().any() or set(rows.relative_path) != expected_paths:
            raise ValueError(f'Fold {fold}: missing, duplicate, or foreign images')
        if set(rows.partition) != {'train', 'validation'}:
            raise ValueError(f'Fold {fold}: invalid partitions')
        ref = lookup.loc[rows.relative_path]
        if list(rows.label) != list(ref.label) or list(rows.group_id) != list(ref.group_id):
            raise ValueError(f'Fold {fold}: image identity/group mismatch')
        train, valid = rows[rows.partition.eq('train')], rows[rows.partition.eq('validation')]
        if set(train.group_id) & set(valid.group_id):
            raise ValueError(f'Fold {fold}: group leakage')
        if set(train.label) != classes or set(valid.label) != classes:
            raise ValueError(f'Fold {fold}: missing classes')
        validation_paths.extend(valid.relative_path)
        folds.append((int(fold), [index[p] for p in train.relative_path], [index[p] for p in valid.relative_path]))
    if len(validation_paths) != len(expected_paths) or set(validation_paths) != expected_paths:
        raise ValueError('Every development image must be validation exactly once')
    return folds


def load_protocol(protocol_dir):
    protocol_dir = Path(protocol_dir)
    snapshot = checked_json(protocol_dir / 'snapshot.json')
    for filename, digest in snapshot['files'].items():
        if sha_file(protocol_dir / filename) != digest:
            raise ValueError(f'Protocol file changed: {filename}. Restore original LF bytes from the supplied notebook.')
    lock = checked_json(protocol_dir / 'selection_before_test.json')
    if lock['manifest_sha256'] != EXPECTED_MANIFEST_SHA256 or lock['folds_sha256'] != EXPECTED_FOLDS_SHA256:
        raise ValueError('This notebook is pinned to audit v3 at main 6c09bc1. Update the protocol deliberately for a new audit.')
    if sha_file(protocol_dir/'split_manifest.csv') != lock['manifest_sha256']:
        raise ValueError('Manifest does not match group lock')
    if sha_file(protocol_dir/'final_cv_folds.csv') != lock['folds_sha256']:
        raise ValueError('Final folds do not match group lock')
    manifest = pd.read_csv(protocol_dir/'split_manifest.csv', keep_default_na=False)
    raw = pd.read_csv(protocol_dir/'raw_metadata.csv', keep_default_na=False)
    for frame in [manifest, raw]:
        if frame.relative_path.duplicated().any() or frame[['relative_path','label','sha256','pixel_sha256','group_id']].isna().any().any():
            raise ValueError('Manifest has duplicate paths or missing identities')
        for path in frame.relative_path:
            portable_relative(path)
    if len(raw) != 4000 or raw.label.nunique() != 40:
        raise ValueError('Wrong original dataset')
    if manifest['split'].value_counts().to_dict() != {'test': 2000, 'development': 1970}:
        raise ValueError('Expected 1970 development and 2000 official test images')
    dev = manifest[manifest.split.eq('development')].reset_index(drop=True)
    test = manifest[manifest.split.eq('test')].reset_index(drop=True)
    if set(test.relative_path) != set(raw[raw.source_split.eq('test')].relative_path):
        raise ValueError('Official test changed')
    if dev.label.nunique() != 40 or test.label.nunique() != 40:
        raise ValueError('Expected all 40 classes')
    for column in ['sha256', 'pixel_sha256', 'family_id']:
        if set(dev[column]) & set(test[column]):
            raise ValueError(f'Development/test overlap: {column}')
    indexed = raw.set_index('relative_path').loc[manifest.relative_path]
    for column in ['label', 'sha256', 'pixel_sha256', 'group_id']:
        if list(manifest[column]) != list(indexed[column]):
            raise ValueError(f'Manifest and raw metadata disagree: {column}')
    audit = checked_json(protocol_dir/'audit_summary.json')
    excluded = raw[~raw.relative_path.isin(manifest.relative_path)]
    if excluded.exclusion_reason.value_counts().to_dict() != audit['exclusions']:
        raise ValueError('Audit exclusions do not match manifest')
    final = verify_fold_table(pd.read_csv(protocol_dir/'final_cv_folds.csv'), dev, 5)
    outer = verify_fold_table(pd.read_csv(protocol_dir/'outer_folds.csv'), dev, 5)
    inner = {}
    for fold, train, _ in outer:
        rows = dev.iloc[train].reset_index(drop=True)
        inner[fold] = verify_fold_table(pd.read_csv(protocol_dir/f'inner_folds_{fold}.csv'), rows, 3)
    return {'manifest': manifest, 'raw': raw, 'development': dev, 'test': test,
            'final_folds': final, 'outer_folds': outer, 'inner_folds': inner,
            'snapshot': snapshot, 'lock': lock, 'audit': audit}


def find_data_root(protocol, explicit=None):
    probe = protocol['raw'].relative_path.iloc[0]
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not (root / probe).is_file():
            raise FileNotFoundError(f'VLR40_ROOT/DATA_ROOT does not contain {probe}')
        return root
    candidates = []
    bases = [Path('/kaggle/input'), Path.cwd()/'Data', Path.cwd()/'data']
    for base in bases:
        if base.exists():
            for train in sorted(base.rglob('train')):
                if train.is_dir() and (train.parent/'test').is_dir() and (train.parent/probe).is_file():
                    candidates.append(train.parent.resolve())
    candidates = list(dict.fromkeys(candidates))
    if len(candidates) != 1:
        raise FileNotFoundError(f'Expected one extracted VLR-40 folder, found {len(candidates)}. Set DATA_ROOT explicitly. Candidates: {candidates}')
    return candidates[0]


def verify_images(frame, data_root, check_pixels=True, progress=True):
    failures = []
    for i, row in enumerate(frame.itertuples(index=False), 1):
        path = Path(data_root) / portable_relative(row.relative_path)
        if not path.is_file():
            failures.append({'relative_path': row.relative_path, 'reason': 'missing'})
            continue
        if sha_file(path) != row.sha256:
            failures.append({'relative_path': row.relative_path, 'reason': 'sha256_mismatch'})
            continue
        if check_pixels:
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened).convert('RGB')
                digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            if digest != row.pixel_sha256:
                failures.append({'relative_path': row.relative_path, 'reason': 'pixel_sha256_mismatch'})
        if progress and i % 1000 == 0:
            print(f'Verified image identities: {i}/{len(frame)}', flush=True)
    if failures:
        raise ValueError(f'Image identity verification failed ({len(failures)}): {failures[:10]}')
    return {'images': len(frame), 'sha256_checked': True, 'pixel_sha256_checked': check_pixels,
            'missing': 0, 'mismatches': 0}
