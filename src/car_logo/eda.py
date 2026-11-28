"""Reproducible, descriptive EDA of verified manifests; no model selection on test."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageOps
from .common import load_config, dump_json
from .leakage import manifest_digest, validate_manifest


def run(config='configs/baseline.yaml'):
    cfg = load_config(config)
    manifest = Path(cfg['processed_dir']) / 'manifest.csv'
    df = pd.read_csv(manifest)
    counts = validate_manifest(df)
    source = Path(cfg['artifact_dir']) / 'leakage'
    verification = json.loads((source / 'verification.json').read_text())
    if verification['manifest_sha256'] != manifest_digest(manifest):
        raise ValueError('EDA metadata stale: rerun leakage audit')
    meta = pd.read_csv(source / 'verified_clean_metadata.csv')
    out = Path(cfg['artifact_dir']) / 'eda_clean'
    out.mkdir(parents=True, exist_ok=True)
    counts.to_csv(out / 'class_split_counts.csv')
    fig, ax = plt.subplots(figsize=(12, 6))
    counts.plot.bar(stacked=True, ax=ax)
    ax.set(ylabel='Images', title='Exact-clean counts by brand and original split')
    fig.tight_layout(); fig.savefig(out / 'class_split_counts.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(meta.width, meta.height, s=4, alpha=.2)
    axes[0].set(xlabel='Width', ylabel='Height', xscale='log', yscale='log')
    axes[1].hist(meta.aspect_ratio, bins=60)
    axes[1].set(xlabel='Width / height', ylabel='Images')
    meta['mode'].value_counts().plot.bar(ax=axes[2], title='Image modes')
    fig.tight_layout(); fig.savefig(out / 'resolutions_modes.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(['Raw exact groups', 'Cross-split exact groups', 'Exact groups remaining'],
           [verification['raw_exact_duplicate_groups'], verification['raw_cross_split_exact_groups'], 0])
    ax.set(ylabel='Hash groups', title='Exact-duplicate audit (cross-split groups are a subset)')
    fig.tight_layout(); fig.savefig(out / 'duplicate_statistics.png', dpi=160); plt.close(fig)
    # Only training samples appear in the presentation gallery.
    samples = df[df.split == 'train'].groupby('label', group_keys=False).sample(n=1, random_state=42)
    fig, axes = plt.subplots((len(samples) + 5) // 6, 6, figsize=(12, 2 * ((len(samples) + 5) // 6)))
    for ax in axes.flat:
        ax.axis('off')
    for ax, row in zip(axes.flat, samples.itertuples()):
        with Image.open(row.path) as im:
            ax.imshow(ImageOps.exif_transpose(im).convert('RGB'))
        ax.set_title(row.label, fontsize=9)
    fig.tight_layout(); fig.savefig(out / 'training_samples.png', dpi=150); plt.close(fig)
    total = counts.sum(axis=1)
    summary = {'manifest_sha256': manifest_digest(manifest), 'images': len(df),
               'classes': len(counts), 'split_counts': df.split.value_counts().to_dict(),
               'class_count_min': int(total.min()), 'class_count_max': int(total.max()),
               'max_min_class_ratio': float(total.max() / total.min()),
               'image_modes': meta['mode'].value_counts().to_dict(),
               'resolution_summary': meta[['width', 'height', 'aspect_ratio']].describe().to_dict(),
               'raw_exact_duplicate_groups': verification['raw_exact_duplicate_groups'],
               'remaining_exact_duplicates': 0,
               'near_duplicate_candidates': verification['candidate_pairs'],
               'review_status': json.loads((source / 'review_status.json').read_text())['status'],
               'preprocessing': 'EXIF transpose; alpha on white; RGB; shrink to fit 96px square; white padding; float32 [0,1]. Small images are not upscaled.'}
    dump_json(summary, out / 'summary.json')
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/baseline.yaml')
    run(parser.parse_args().config)


if __name__ == '__main__':
    main()
