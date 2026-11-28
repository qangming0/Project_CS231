"""Create reviewed logo crops from explicit human annotations; never modify sources.

Coordinates use EXIF-transposed image pixels and Pillow's exclusive right/bottom.
An annotation is accepted only with reviewer, label_verified=yes and logo_only=yes.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps
from .common import dump_json
from .leakage import manifest_digest, snapshot_manifest

ANNOTATION_FIELDS = ['path', 'left', 'top', 'right', 'bottom', 'reviewer',
                     'label_verified', 'logo_only', 'notes']


def template(manifest, output):
    df = pd.read_csv(manifest)
    annotations = df[['path', 'label', 'split']].copy()
    for column in ANNOTATION_FIELDS[1:]:
        annotations[column] = ''
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Will not overwrite annotations: {output}')
    annotations.to_csv(output, index=False)


def build(manifest, annotations, output):
    source = pd.read_csv(manifest).set_index('path')
    reviewed = pd.read_csv(annotations, keep_default_na=False)
    if not set(ANNOTATION_FIELDS).issubset(reviewed.columns):
        raise ValueError('Missing annotation fields')
    if reviewed.path.duplicated().any():
        raise ValueError('One annotation per source image is required')
    accepted = reviewed[(reviewed.label_verified == 'yes') & (reviewed.logo_only == 'yes')]
    if accepted.empty:
        raise ValueError('No human-verified logo crops; do not substitute whole-car images')
    out = Path(output)
    if out.exists():
        raise FileExistsError('Use a new output directory to preserve previous crop versions')
    # Validate all coordinates and identities before writing any output.
    planned = []
    for row in accepted.to_dict('records'):
        if row['path'] not in source.index or not row['reviewer'].strip():
            raise ValueError('Unknown source or missing reviewer')
        original = source.loc[row['path']]
        if hashlib.sha256(Path(row['path']).read_bytes()).hexdigest() != original.sha256:
            raise ValueError('Source image changed')
        coords = [float(row[k]) for k in ('left', 'top', 'right', 'bottom')]
        if any(not value.is_integer() for value in coords):
            raise ValueError('Crop coordinates must be integer pixels')
        box = tuple(int(value) for value in coords)
        with Image.open(row['path']) as im:
            width, height = ImageOps.exif_transpose(im).size
        l, t, r, b = box
        if not (0 <= l < r <= width and 0 <= t < b <= height):
            raise ValueError(f'Crop outside image bounds: {row["path"]}')
        planned.append((row, original, box))
    out.mkdir(parents=True)
    records = []
    for row, original, box in planned:
        identity = hashlib.sha256(f'{original.sha256}:{box}'.encode()).hexdigest()
        target = out / 'images' / original.split / original.label / f'{identity}.png'
        target.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(row['path']) as im:
            ImageOps.exif_transpose(im).convert('RGB').crop(box).save(target)
        records.append({'path': str(target.resolve()), 'label': original.label, 'split': original.split,
                        'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                        'source_path': row['path'], 'source_sha256': original.sha256,
                        'crop_box': str(box), 'reviewer': row['reviewer'], 'notes': row['notes']})
    lineage = pd.DataFrame(records)
    lineage.to_csv(out / 'lineage.csv', index=False)
    # Conflicting identical crops are quarantined; others preserve test > val > train.
    conflicts = lineage.groupby('sha256').label.nunique()
    clean = lineage[~lineage.sha256.isin(conflicts[conflicts > 1].index)].copy()
    clean.loc[:, 'priority'] = clean.split.map({'test': 0, 'val': 1, 'train': 2})
    clean = clean.sort_values(['priority', 'label', 'path']).drop_duplicates('sha256')
    clean = clean[['path', 'label', 'split', 'sha256']]
    excluded = lineage[~lineage.path.isin(clean.path)].copy()
    excluded.loc[:, 'reason'] = excluded.sha256.map(lambda h: 'Cross-label exact crop conflict' if h in set(conflicts[conflicts > 1].index) else 'Exact duplicate crop')
    excluded.to_csv(out / 'crop_exclusions.csv', index=False)
    clean.to_csv(out / 'manifest.csv', index=False)
    digest, _ = snapshot_manifest(out / 'manifest.csv')
    dump_json({'source_manifest_sha256': manifest_digest(manifest),
               'annotation_sha256': manifest_digest(annotations), 'manifest_sha256': digest,
               'verified_annotations': len(accepted), 'retained_crops': len(clean),
               'split_counts': clean.split.value_counts().to_dict(),
               'status': 'Requires class coverage validation and near-duplicate review before training'},
              out / 'crop_report.json')
    return clean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='data/processed/manifest.csv')
    parser.add_argument('--annotations', required=True)
    parser.add_argument('--output', help='New version directory, e.g. data/derived/logo-v1')
    parser.add_argument('--template', action='store_true')
    args = parser.parse_args()
    if args.template:
        template(args.manifest, args.annotations)
    elif args.output:
        build(args.manifest, args.annotations, args.output)
    else:
        parser.error('--output required when building crops')


if __name__ == '__main__':
    main()
