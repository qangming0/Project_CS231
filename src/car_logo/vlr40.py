"""Prepare the supplied train/test logo dataset, retaining source partitions.

SHA-256 and decoded-pixel equality establish exact duplicates. Reviewed perceptual
candidates establish conservative groups; uncertain pairs are grouped rather than
claimed to be duplicates. No original image is modified or deleted.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from .audit import scan_dataset
from .common import dump_json
from .leakage import (CANDIDATE_COLUMNS, candidate_pairs, manifest_digest,
                      snapshot_manifest, validate_manifest)


def grouped_validation_split(frame, ratio=.2, seed=42):
    """Stratify by class and split whole reviewed groups within original train."""
    if not 0 < ratio < 1:
        raise ValueError('validation_ratio must be between 0 and 1')
    result = frame.copy()
    if not set(result.split).issubset({'train', 'test'}):
        raise ValueError('Expected only original train and test partitions')
    for label, group in result[result.split == 'train'].groupby('label'):
        groups = sorted(group.group_id.unique())
        if len(groups) < 4:
            raise ValueError(f'Insufficient independent training groups for {label}')
        _, val_groups = train_test_split(groups, test_size=ratio, random_state=seed)
        result.loc[group[group.group_id.isin(val_groups)].index, 'split'] = 'val'
    validate_manifest(result)
    if (result.groupby('group_id').split.nunique() > 1).any():
        raise ValueError('A reviewed group crosses splits')
    return result


def prepare(cfg):
    raw_dir = Path(cfg['raw_dir']).resolve()
    if not (raw_dir / 'train').is_dir() or not (raw_dir / 'test').is_dir() or (raw_dir / 'val').exists():
        raise ValueError('train_test layout requires train/ and test/ only')
    out = Path(cfg['artifact_dir']) / 'leakage'
    dest = Path(cfg['processed_dir'])
    out.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    print('VLR-40: decoding/hashing original train and test...', flush=True)
    raw, invalid, unlabeled = scan_dataset(raw_dir)
    if raw.empty:
        raise ValueError('No valid source images')
    if set(raw[raw.split == 'train'].label) != set(raw[raw.split == 'test'].label):
        raise ValueError('Source class folders differ between train and test')
    raw.loc[:, 'source_split'] = raw.split
    pixel_hashes = []
    for path in raw.path:
        with Image.open(path) as opened:
            im = ImageOps.exif_transpose(opened).convert('RGB')
            pixel_hashes.append(hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest())
    raw.loc[:, 'pixel_sha256'] = pixel_hashes
    raw.to_csv(out / 'verified_raw_metadata.csv', index=False)
    candidates = pd.DataFrame(candidate_pairs(raw, 5), columns=CANDIDATE_COLUMNS)
    candidates.to_csv(out / 'candidates.csv', index=False)
    reviews_path = Path(cfg['review_decisions'])
    reviews = pd.read_csv(reviews_path, keep_default_na=False)
    if reviews.pair_id.duplicated().any() or set(reviews.pair_id) != set(candidates.pair_id):
        raise ValueError('Visual review must cover the complete candidate set')
    if not reviews.decision.isin(['distinct', 'same_source', 'uncertain']).all():
        raise ValueError('Invalid visual review decision')
    if (reviews[['reviewer', 'reason']].apply(lambda c: c.str.strip()) == '').any().any():
        raise ValueError('Visual decisions need reviewer and reason')
    indexed = raw.set_index('path')
    candidate_index = candidates.set_index('pair_id')
    for r in reviews.itertuples():
        pair = candidate_index.loc[r.pair_id]
        for side in ('a', 'b'):
            path = str(raw_dir / getattr(r, f'path_{side}'))
            if path != pair[f'image_{side}'] or indexed.loc[path, 'sha256'] != getattr(r, f'sha256_{side}'):
                raise ValueError('Review source identity mismatch')
    parent = {p: p for p in raw.path}
    def root(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p
    def union(a, b):
        parent[root(b)] = root(a)
    for key in ['sha256', 'pixel_sha256']:
        for _, group in raw.groupby(key):
            paths = group.path.tolist()
            for path in paths[1:]:
                union(paths[0], path)
    for row in reviews[reviews.decision != 'distinct'].itertuples():
        union(str(raw_dir / row.path_a), str(raw_dir / row.path_b))
    for row in reviews[reviews.decision == 'distinct'].itertuples():
        if root(str(raw_dir / row.path_a)) == root(str(raw_dir / row.path_b)):
            raise ValueError('Distinct decision conflicts with transitive reviewed group')
    # Group IDs are portable: depend on source hashes, not checkout path.
    raw.loc[:, 'root'] = [root(p) for p in raw.path]
    identities = raw.groupby('root').sha256.apply(lambda s: hashlib.sha256('|'.join(sorted(s)).encode()).hexdigest())
    raw.loc[:, 'group_id'] = raw.root.map(identities)
    reasons = {}
    keep = []
    for _, group in raw.groupby('group_id'):
        if group.label.nunique() > 1:
            for path in group.path:
                reasons[path] = 'Conflicting labels within exact/reviewed component; quarantine'
            continue
        # Test members stay in supplied test. Exclude train members of any component
        # touching test, including visually ambiguous shared-source families.
        has_test = (group.source_split == 'test').any()
        eligible = group[group.source_split == 'test'] if has_test else group
        for path in group.loc[~group.path.isin(eligible.path), 'path']:
            reasons[path] = 'Reviewed/exact family touches original test; retain test, exclude training counterpart'
        # Collapse exact decoded-pixel duplicates, not perceptual candidates.
        unique = eligible.sort_values('path').drop_duplicates('pixel_sha256')
        for path in eligible.loc[~eligible.path.isin(unique.path), 'path']:
            reasons[path] = 'Exact decoded-pixel duplicate within source partition'
        keep.extend(unique.path)
    clean = raw[raw.path.isin(keep)].drop(columns='root').copy()
    clean = grouped_validation_split(clean, cfg.get('validation_ratio', .2), cfg['seed'])
    clean = clean.sort_values(['split', 'label', 'path']).reset_index(drop=True)
    manifest = clean[['path', 'label', 'split', 'sha256', 'source_split', 'group_id']]
    manifest_path = dest / 'manifest.csv'
    if manifest_path.exists():
        previous = pd.read_csv(manifest_path)
        if not previous.equals(manifest):
            raise ValueError('Preparation differs from frozen VLR manifest; use new output paths')
    else:
        manifest.to_csv(manifest_path, index=False)
    digest, snapshot = snapshot_manifest(manifest_path)
    excluded = raw.loc[raw.path.isin(reasons)].copy()
    excluded.loc[:, 'reason'] = excluded.path.map(reasons)
    excluded.drop(columns='root').to_csv(dest / 'exclusions.csv', index=False)
    clean.to_csv(out / 'verified_clean_metadata.csv', index=False)
    labels = manifest[['label']].drop_duplicates().sort_values('label').copy()
    labels.loc[:, 'class_id'] = range(manifest.label.nunique())
    labels.loc[:, 'display_name'] = labels.label.map(lambda label: cfg.get('display_labels', {}).get(label, label))
    labels.to_csv(dest / 'label_mapping.csv', index=False)
    report = {
        'dataset': cfg.get('dataset', 'train_test logos'), 'manifest_sha256': digest,
        'snapshot': str(snapshot), 'raw_valid_images': len(raw), 'raw_classes': int(raw.label.nunique()),
        'raw_split_counts': raw.source_split.value_counts().to_dict(),
        'raw_exact_duplicate_groups': int((raw.groupby('sha256').size() > 1).sum()),
        'raw_cross_split_exact_groups': int((raw.groupby('sha256').source_split.nunique() > 1).sum()),
        'raw_pixel_duplicate_groups': int((raw.groupby('pixel_sha256').size() > 1).sum()),
        'raw_cross_label_exact_groups': int((raw.groupby('sha256').label.nunique() > 1).sum()),
        'invalid_files': invalid, 'unlabeled_files': unlabeled,
        'clean_images': len(manifest), 'clean_classes': int(manifest.label.nunique()),
        'split_counts': manifest.split.value_counts().to_dict(), 'excluded_images': len(reasons),
        'candidate_pairs': len(candidates), 'candidates_csv': str(out / 'candidates.csv'), 'category_counts': candidates.category.value_counts().to_dict(),
        'review_decisions': reviews.decision.value_counts().to_dict(),
        'review_sha256': manifest_digest(reviews_path),
        'test_preserved': set(manifest.loc[manifest.split == 'test', 'path']) == set(raw.loc[raw.source_split == 'test', 'path']),
        'grouping': 'same-source and uncertain visual pairs grouped; original test wins; remaining train groups split per class, seed 42',
        'limitations': f'dHash<=5 screening and representative label inspection do not prove absence of all near duplicates or annotation errors. {int((reviews.decision == "uncertain").sum())} ambiguous pairs conservatively grouped/quarantined, not claimed duplicates.'}
    dump_json(report, dest / 'dataset_report.json')
    dump_json(report, out / 'verification.json')
    dump_json({'manifest_sha256': digest, 'status': 'resolved', 'includes_within_train': True,
               'decisions_csv': str(reviews_path), 'decisions_sha256': manifest_digest(reviews_path),
               'pending_pairs': 0, 'uncertain_pairs': int((reviews.decision == 'uncertain').sum()),
               'mitigation': 'Uncertain families grouped; train counterparts of original test quarantined',
               'limitations': report['limitations']}, out / 'review_status.json')
    print(f'Prepared {len(manifest)} images: {report["split_counts"]}; excluded {len(reasons)}; original test preserved={report["test_preserved"]}', flush=True)
    return manifest, report
