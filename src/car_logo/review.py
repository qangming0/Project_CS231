"""Apply explicit human pair decisions to a NEW manifest, preserving all images.

Copy candidates CSV to a decisions CSV. For every pair set decision to distinct,
duplicate, or uncertain, and add reviewer/reason. Uncertain blocks finalization.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
import yaml
from .common import load_config, dump_json
from .leakage import manifest_digest, snapshot_manifest, validate_manifest, CANDIDATE_COLUMNS


def resolve(config, decisions_path, output):
    cfg = load_config(config)
    folder = Path(cfg['artifact_dir']) / 'leakage'
    status = json.loads((folder / 'review_status.json').read_text())
    manifest_path = Path(cfg['processed_dir']) / 'manifest.csv'
    if status['manifest_sha256'] != manifest_digest(manifest_path):
        raise ValueError('Stale review')
    original = pd.read_csv(status['candidates_csv'], keep_default_na=False)
    decisions = pd.read_csv(decisions_path, keep_default_na=False)
    if not {'reviewer', 'reason'}.issubset(decisions.columns):
        raise ValueError('Every decision needs reviewer and reason columns')
    if decisions.pair_id.duplicated().any() or set(decisions.pair_id) != set(original.pair_id):
        raise ValueError('Decisions must cover exactly the complete candidate set')
    identity_columns = [c for c in CANDIDATE_COLUMNS if c != 'decision']
    left = original.sort_values('pair_id')[identity_columns].reset_index(drop=True)
    right = decisions.sort_values('pair_id')[identity_columns].reset_index(drop=True)
    if not left.equals(right):
        raise ValueError('Candidate identities changed')
    if not decisions.decision.isin(['distinct', 'duplicate']).all():
        raise ValueError('Pending or uncertain decisions remain')
    if (decisions[['reviewer', 'reason']].apply(lambda c: c.str.strip()) == '').any().any():
        raise ValueError('Reviewer and reason must be nonempty')
    manifest = pd.read_csv(manifest_path)
    validate_manifest(manifest)
    parents = {p: p for p in manifest.path}
    def root(p):
        while parents[p] != p:
            parents[p] = parents[parents[p]]
            p = parents[p]
        return p
    for row in decisions[decisions.decision == 'duplicate'].itertuples():
        parents[root(row.image_b)] = root(row.image_a)
    for row in decisions[decisions.decision == 'distinct'].itertuples():
        if root(row.image_a) == root(row.image_b):
            raise ValueError('Inconsistent decisions: distinct pair lies within a duplicate component')
    grouped = manifest.assign(group=[root(p) for p in manifest.path])
    reasons = {}
    keep = []
    for _, group in grouped.groupby('group'):
        if group.label.nunique() > 1:
            for p in group.path:
                reasons[p] = 'Human-confirmed duplicate component has conflicting labels; quarantine all'
        else:
            priority = group.split.map({'test': 0, 'val': 1, 'train': 2})
            selected = group.assign(priority=priority).sort_values(['priority', 'path']).iloc[0].path
            keep.append(selected)
            for p in group.path:
                if p != selected:
                    reasons[p] = 'Human-confirmed duplicate; retain one per component (test > val > train)'
    clean = manifest[manifest.path.isin(keep)]
    validate_manifest(clean)  # Do not silently accept missing classes after review.
    out = Path(output)
    if out.exists():
        raise FileExistsError('Use a new processed directory; existing manifests are preserved')
    out.mkdir(parents=True)
    clean.to_csv(out / 'manifest.csv', index=False)
    digest, _ = snapshot_manifest(out / 'manifest.csv')
    decisions.to_csv(out / 'review_decisions.csv', index=False)
    pd.DataFrame(list(reasons.items()), columns=['path', 'reason']).to_csv(out / 'exclusions.csv', index=False)
    destination = Path(cfg['artifact_dir']) / f'reviewed-{digest[:12]}'
    destination.mkdir(parents=True, exist_ok=False)
    leakage = destination / 'leakage'
    leakage.mkdir()
    dump_json({'manifest_sha256': digest, 'source_manifest_sha256': status['manifest_sha256'],
               'decisions_sha256': manifest_digest(out / 'review_decisions.csv'),
               'decisions_csv': str(out / 'review_decisions.csv'), 'status': 'resolved',
               'reviewed_pairs': len(decisions), 'pending_pairs': 0, 'distance': status['distance'],
               'includes_within_train': status.get('includes_within_train', False),
               'limitations': 'Resolved for searched dHash threshold only; not proof of complete visual independence'},
              leakage / 'review_status.json')
    dump_json({'retained_images': len(clean), 'split_counts': clean.split.value_counts().to_dict(),
               'classes': int(clean.label.nunique()), 'excluded_images': len(reasons)}, out / 'dataset_report.json')
    cfg.update(processed_dir=str(out), artifact_dir=str(destination))
    (out / 'reviewed.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f'Reviewed manifest: {out / "manifest.csv"}; config: {out / "reviewed.yaml"}')
    return clean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/baseline.yaml')
    parser.add_argument('--decisions', required=True)
    parser.add_argument('--output', required=True, help='NEW processed directory')
    args = parser.parse_args()
    resolve(args.config, args.decisions, args.output)


if __name__ == '__main__':
    main()
