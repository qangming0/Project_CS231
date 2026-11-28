"""Verify local data and produce exhaustive dHash review candidates, never deletions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from .audit import scan_dataset
from .common import dump_json, load_config

SPLITS = ('train', 'val', 'test')
CANDIDATE_COLUMNS = ['pair_id', 'image_a', 'image_b', 'label_a', 'label_b',
                     'split_a', 'split_b', 'hamming_distance', 'category', 'decision']


def manifest_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_manifest(df):
    required = {'path', 'label', 'split', 'sha256'}
    if not required.issubset(df.columns) or df.empty:
        raise ValueError('Manifest is empty or missing required columns')
    if df[list(required)].isna().any().any():
        raise ValueError('Null manifest fields')
    if not set(df.split).issubset(SPLITS):
        raise ValueError('Unknown split')
    # Optional audit columns must not silently weaken identity/group checks.
    for column in ('pixel_sha256', 'group_id', 'group'):
        if column in df and (df[column].isna().any() or df[column].astype(str).str.strip().eq('').any()):
            raise ValueError(f'Empty audit field: {column}')
    if 'pixel_sha256' in df and (df.groupby('pixel_sha256').split.nunique() > 1).any():
        raise ValueError('Exact decoded pixels cross evaluation splits')
    for alias, canonical in [('final_split', 'split'), ('group', 'group_id')]:
        if alias in df and canonical in df and not df[alias].equals(df[canonical]):
            raise ValueError(f'Conflicting manifest aliases: {alias}/{canonical}')
    if df.path.duplicated().any() or df.sha256.duplicated().any():
        raise ValueError('Duplicate paths or SHA-256 hashes in manifest')
    counts = pd.crosstab(df.label, df.split).reindex(columns=SPLITS, fill_value=0)
    if (counts == 0).any().any():
        raise ValueError('Every class must be present in each split')
    if 'group_id' in df and (df.groupby('group_id').split.nunique() > 1).any():
        raise ValueError('Reviewed duplicate group crosses splits')
    return counts


def snapshot_manifest(path):
    """Content-addressed snapshot; existing snapshots are never overwritten."""
    path = Path(path)
    digest = manifest_digest(path)
    dest = path.parent / 'snapshots' / f'manifest-{digest}.csv'
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.read_bytes() != path.read_bytes():
            raise ValueError('Snapshot content mismatch')
    else:
        with dest.open('xb') as f:
            f.write(path.read_bytes())
    return digest, dest


def candidate_pairs(metadata, max_distance=5):
    """All cross-split same-label, cross-label and within-train pairs, no cap.

    O(N²) comparisons, O(N) scratch memory. dHash is only a candidate signal;
    uniform backgrounds and simple logos can collide without shared content.
    """
    if not 0 <= max_distance <= 64:
        raise ValueError('Distance must be between 0 and 64')
    hashes = np.array([int(v, 16) for v in metadata.dhash], dtype=np.uint64)
    lookup = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    labels, splits = metadata.label.to_numpy(), metadata.split.to_numpy()
    for i in range(len(metadata) - 1):
        xor = np.bitwise_xor(hashes[i], hashes[i + 1:])
        distances = lookup[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)
        eligible = ((labels[i] != labels[i + 1:]) | (splits[i] != splits[i + 1:])
                    | ((splits[i] == 'train') & (splits[i + 1:] == 'train')))
        for offset in np.flatnonzero((distances <= max_distance) & eligible):
            j = i + 1 + int(offset)
            a, b = metadata.iloc[i], metadata.iloc[j]
            yield [f'{i}-{j}', a.path, b.path, a.label, b.label, a.split, b.split,
                   int(distances[offset]),
                   ('cross_label' if a.label != b.label else
                    'cross_split_same_label' if a.split != b.split else 'within_train_same_label'), 'pending']
        if i % 1000 == 0:
            print(f'Candidate search: {i + 1}/{len(metadata)} anchors', flush=True)


def review_sheets(candidates, out, pages=10, offset=0, category=None):
    """Bounded preview; full candidate CSV remains the review source of truth."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if pages < 1 or offset < 0:
        raise ValueError('Positive pages and nonnegative offset required')
    if category:
        candidates = candidates[candidates.category == category]
    chosen = candidates.sort_values(['hamming_distance', 'category', 'pair_id']).iloc[offset:offset + pages * 12]
    index = []
    records = chosen.to_dict('records')
    for page, start in enumerate(range(0, len(records), 12)):
        sheet = Image.new('RGB', (1000, 6 * 190), 'white')
        draw = ImageDraw.Draw(sheet)
        for cell, row in enumerate(records[start:start + 12]):
            x, y = (cell % 2) * 500, (cell // 2) * 190
            for k, side in enumerate(('a', 'b')):
                with Image.open(row[f'image_{side}']) as im:
                    thumb = ImageOps.contain(ImageOps.exif_transpose(im).convert('RGB'), (230, 140))
                    sheet.paste(thumb, (x + k * 245, y + 35))
            draw.text((x + 4, y), f"{row['pair_id']} d={row['hamming_distance']} {row['category']}", fill='black')
            draw.text((x + 4, y + 16), f"{row['label_a']} ({row['split_a']}) | {row['label_b']} ({row['split_b']})", fill='black')
            index.append({'pair_id': row['pair_id'], 'sheet': f'review-{category or "all"}-{offset + page * 12:06d}.jpg'})
        sheet.save(out / f'review-{category or "all"}-{offset + page * 12:06d}.jpg', quality=90)
    pd.DataFrame(index, columns=['pair_id', 'sheet']).to_csv(out / f'index-{category or "all"}-{offset:06d}.csv', index=False)
    return len(index)


def require_review(cfg):
    if cfg.get('input_scope') != 'verified_logo_crops':
        raise ValueError('Cropped-logo project requires verified logo crops; current whole-car data is diagnostic-only')
    manifest = Path(cfg['processed_dir']) / 'manifest.csv'
    status_path = Path(cfg['artifact_dir']) / 'leakage' / 'review_status.json'
    if not status_path.exists():
        raise ValueError('Run car_logo.leakage and complete manual review before full training')
    status = json.loads(status_path.read_text())
    if 'decisions_csv' in status and manifest_digest(status['decisions_csv']) != status.get('decisions_sha256'):
        raise ValueError('Review decisions changed since finalization')
    if not status.get('includes_within_train', False):
        raise ValueError('Audit must include within-training candidates to protect train CV')
    if status.get('manifest_sha256') != manifest_digest(manifest) or status.get('status') != 'resolved':
        raise ValueError('Leakage review unresolved or stale; only --smoke diagnostics are permitted')


def run(config, max_distance=5, pages=10):
    cfg = load_config(config)
    if cfg.get('dataset_layout') == 'train_test':
        from .vlr40 import prepare
        return prepare(cfg)
    path = Path(cfg['processed_dir']) / 'manifest.csv'
    manifest = pd.read_csv(path)
    validate_manifest(manifest)
    out = Path(cfg['artifact_dir']) / 'leakage'
    out.mkdir(parents=True, exist_ok=True)
    print('Decoding and hashing all raw files for independent verification...', flush=True)
    raw, invalid, unlabeled = scan_dataset(Path(cfg['raw_dir']))
    if raw.empty:
        raise ValueError('No raw images found')
    actual = raw.set_index('path')
    for row in manifest.itertuples(index=False):
        if row.path not in actual.index:
            raise ValueError(f'Manifest path absent from raw scan: {row.path}')
        observed = actual.loc[row.path]
        if (row.sha256, row.label, row.split) != (observed.sha256, observed.label, observed.split):
            raise ValueError(f'Manifest does not match disk: {row.path}')
    # Reproduce the current exact-clean policy without changing the user's manifest.
    conflicts = raw.groupby('sha256').label.nunique()
    conflict_hashes = conflicts[conflicts > 1].index
    expected = raw[~raw.sha256.isin(conflict_hashes)].copy()
    expected['priority'] = expected.split.map({'test': 0, 'val': 1, 'train': 2})
    expected = expected.sort_values(['priority', 'label', 'path']).drop_duplicates('sha256')
    raw.to_csv(out / 'verified_raw_metadata.csv', index=False)
    excluded = raw[~raw.path.isin(manifest.path)].copy()
    excluded['reason'] = np.where(excluded.sha256.isin(conflict_hashes),
                                  'Exact hash has conflicting labels; exclude all',
                                  'Exact duplicate; retain one (test > val > train, then path)')
    excluded.to_csv(out / 'exact_exclusions.csv', index=False)
    meta = actual.loc[manifest.path].reset_index()
    meta.to_csv(out / 'verified_clean_metadata.csv', index=False)
    digest, snapshot = snapshot_manifest(path)
    summary = {
        'manifest_sha256': digest, 'snapshot': str(snapshot),
        'raw_valid_images': len(raw), 'raw_classes': int(raw.label.nunique()),
        'raw_per_class_min': int(raw.label.value_counts().min()),
        'raw_per_class_max': int(raw.label.value_counts().max()),
        'raw_exact_duplicate_groups': int((raw.groupby('sha256').size() > 1).sum()),
        'raw_cross_split_exact_groups': int((raw.groupby('sha256').split.nunique() > 1).sum()),
        'raw_cross_label_exact_groups': len(conflict_hashes),
        'invalid_files': invalid, 'unlabeled_files': unlabeled,
        'clean_images': len(manifest), 'clean_classes': int(manifest.label.nunique()),
        'split_counts': manifest.split.value_counts().to_dict(),
        'exact_duplicate_groups_remaining': 0, 'missing_classes': [],
        'reproduces_exact_clean_policy': set(expected.path) == set(manifest.path),
        'max_dhash_distance': max_distance,
        'limitations': 'dHash candidate search is not proof of visual independence. Review all candidates; do not auto-delete.'}
    dump_json(summary, out / 'verification.json')
    candidates_path = out / f'candidates-{digest}-d{max_distance}-cv.csv'
    # Preserve any manually edited decisions: regenerated candidates have their own immutable file.
    if not candidates_path.exists():
        temp = candidates_path.with_suffix('.partial')
        with temp.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(CANDIDATE_COLUMNS)
            writer.writerows(candidate_pairs(meta, max_distance))
        temp.rename(candidates_path)
    candidates = pd.read_csv(candidates_path)
    shown = review_sheets(candidates, out / f'sheets-{digest}-d{max_distance}', pages)
    summary.update(candidate_pairs=len(candidates), category_counts=candidates.category.value_counts().to_dict(),
                   preview_pairs=shown, candidates_csv=str(candidates_path))
    dump_json(summary, out / 'verification.json')
    # This is an audit, not a manual-review approval operation.
    dump_json({'manifest_sha256': digest, 'status': 'pending' if len(candidates) else 'resolved',
               'pending_pairs': len(candidates), 'candidates_csv': str(candidates_path),
               'distance': max_distance, 'includes_within_train': True}, out / 'review_status.json')
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/baseline.yaml')
    parser.add_argument('--max-distance', type=int, default=5)
    parser.add_argument('--sheet-pages', type=int, default=10)
    parser.add_argument('--render-only', action='store_true', help='Render an existing verified candidate set without rescanning')
    parser.add_argument('--sheet-offset', type=int, default=0, help='Candidate offset within the selected sorted category')
    parser.add_argument('--category', choices=['cross_label', 'cross_split_same_label', 'within_train_same_label'])
    args = parser.parse_args()
    if args.render_only:
        cfg = load_config(args.config)
        out = Path(cfg['artifact_dir']) / 'leakage'
        summary = json.loads((out / 'verification.json').read_text())
        if summary['manifest_sha256'] != manifest_digest(Path(cfg['processed_dir']) / 'manifest.csv'):
            raise ValueError('Stale manifest')
        review_sheets(pd.read_csv(summary['candidates_csv']), out / 'additional_sheets',
                      args.sheet_pages, args.sheet_offset, args.category)
    else:
        run(args.config, args.max_distance, args.sheet_pages)


if __name__ == '__main__':
    main()
