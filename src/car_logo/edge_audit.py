"""Versioned audit for the CS231 edge notebook; old artifacts stay untouched."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json

import pandas as pd
from PIL import Image, ImageOps

from .vlr40 import grouped_validation_split


def write_locked(path, payload):
    """Never silently change an existing manifest or its audit inputs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f'Frozen file differs: {path}. Use a new version directory.')
    else:
        with path.open('xb') as handle:
            handle.write(payload)


def audit_and_split(project, data_root, out):
    project, data_root, out = map(Path, (project, data_root, out))
    out.mkdir(parents=True, exist_ok=True)
    prior = pd.read_csv(project / 'artifacts/vlr40/leakage/verified_raw_metadata.csv', dtype={'dhash': str})
    prior = prior.assign(relative_path=prior.path.map(lambda p: '/'.join(Path(p).parts[-3:])))
    prior = prior.assign(path=prior.relative_path.map(lambda p: str(data_root / p)))
    actual = {str(p.relative_to(data_root)) for s in ('train', 'test')
              for p in (data_root / s).rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}}
    assert actual == set(prior.relative_path)
    # Recompute both hashes from original files. Pixel hash includes decoded size.
    for row in prior.itertuples():
        assert sha256(Path(row.path).read_bytes()).hexdigest() == row.sha256
        with Image.open(row.path) as opened:
            im = ImageOps.exif_transpose(opened).convert('RGB')
            assert sha256(str(im.size).encode() + im.tobytes()).hexdigest() == row.pixel_sha256
    assert prior.groupby(['source_split', 'label']).size().eq(50).all()
    assert len(prior) == 4000 and prior.label.nunique() == 40
    indexed = prior.set_index('relative_path')
    decisions_path = project / 'configs/vlr40_edge_audit_v2.csv'
    decisions = pd.read_csv(decisions_path, keep_default_na=False)
    old = pd.read_csv(project / 'edge_knn_results/combined_review.csv')
    old_pairs = {tuple(sorted((r.relative_a, r.relative_b))) for r in old.itertuples()}
    assert old_pairs == {tuple(sorted((r.relative_a, r.relative_b))) for r in decisions.itertuples()}
    decisions = decisions.set_index(['relative_a', 'relative_b'])
    # Exact duplicates are found globally, irrespective of the dHash screen.
    exact_pairs = set()
    for col in ('sha256', 'pixel_sha256'):
        for _, g in prior.groupby(col):
            exact_pairs.update(combinations(sorted(g.relative_path), 2))
    for a, b in sorted(exact_pairs):
        if (a, b) not in decisions.index and (b, a) not in decisions.index:
            decisions.loc[(a, b), ['previous_decision', 'relation', 'reason', 'reviewer', 'evidence_page']] = ['not_screened', 'exact_duplicate',
                'Equality verified from file/pixel SHA-256.', 'automatic exact-hash verification', '']
    decisions = decisions.reset_index()
    for side in ('a', 'b'):
        for col in ('label', 'source_split', 'sha256', 'pixel_sha256', 'width', 'height'):
            decisions = decisions.assign(**{f'{col}_{side}': decisions[f'relative_{side}'].map(indexed[col])})
        if f'sha256_{side}' in pd.read_csv(decisions_path).columns:
            expected = pd.read_csv(decisions_path).set_index([f'relative_a', f'relative_b'])[f'sha256_{side}']
            for r in decisions.itertuples():
                key = (r.relative_a, r.relative_b)
                if key in expected.index:
                    assert getattr(r, f'sha256_{side}') == expected[key]
    decisions = decisions.assign(hamming_distance=[
        (int(indexed.loc[r.relative_a, 'dhash'], 16) ^ int(indexed.loc[r.relative_b, 'dhash'], 16)).bit_count()
        for r in decisions.itertuples()])
    exact = decisions.sha256_a.eq(decisions.sha256_b) | decisions.pixel_sha256_a.eq(decisions.pixel_sha256_b)
    decisions.loc[exact, 'relation'] = 'exact_duplicate'
    assert decisions.relation.isin(['exact_duplicate', 'near_duplicate', 'same_source_different_instance', 'distinct', 'uncertain']).all()
    # Two graphs: confirmed duplicate families, and development-only split groups.
    def graph():
        parent = {p: p for p in prior.relative_path}
        def root(p):
            while parent[p] != p:
                parent[p] = parent[parent[p]]
                p = parent[p]
            return p
        def union(a, b):
            a, b = root(a), root(b)
            parent[max(a, b)] = min(a, b)
        return root, union
    exact_root, exact_union = graph()
    family_root, family_union = graph()
    group_root, group_union = graph()
    for r in decisions.itertuples():
        a, b = r.relative_a, r.relative_b
        if r.relation == 'exact_duplicate':
            exact_union(a, b)
        if r.relation in ('exact_duplicate', 'near_duplicate'):
            family_union(a, b)
        # Uncertain is only a precautionary group inside development, never a deletion.
        if r.relation != 'distinct' and r.source_split_a == r.source_split_b == 'train':
            group_union(a, b)
    prior = prior.assign(exact_id=prior.relative_path.map(exact_root))
    prior = prior.assign(family_id=prior.relative_path.map(family_root))
    reasons = {}
    for _, g in prior.groupby('exact_id'):
        assert g.label.nunique() == 1, 'Conflicting exact labels require review'
        train = sorted(g.loc[g.source_split == 'train', 'relative_path'])
        remove = train if (g.source_split == 'test').any() else train[1:]
        for p in remove:
            reasons[p] = 'exact_duplicate_with_test' if (g.source_split == 'test').any() else 'exact_duplicate_in_development'
    test_families = set(prior.loc[prior.source_split == 'test', 'family_id'])
    for r in prior.query("source_split == 'train'").itertuples():
        if r.family_id in test_families and r.relative_path not in reasons:
            reasons[r.relative_path] = 'visually_confirmed_near_duplicate_with_test'
    prior = prior.assign(exclusion_reason=prior.relative_path.map(reasons).fillna(''))
    prior = prior.assign(group_id=prior.relative_path.map(group_root))
    # Test source dependencies are recorded in audit.csv, not split-group membership.
    kept = prior[prior.exclusion_reason == ''].copy()
    manifest = grouped_validation_split(kept, ratio=.2, seed=42)
    manifest = manifest.assign(final_split=manifest.split)
    manifest = manifest.assign(group=manifest.group_id)
    cols = ['path', 'relative_path', 'label', 'source_split', 'split', 'sha256', 'pixel_sha256', 'group_id', 'final_split', 'group']
    manifest = manifest[cols].sort_values(['split', 'relative_path']).reset_index(drop=True)
    for col in ('sha256', 'pixel_sha256', 'group_id'):
        assert manifest.groupby(col).split.nunique().max() == 1
    assert set(manifest.query("split == 'test'").relative_path) == set(prior.query("source_split == 'test'").relative_path)
    assert len(manifest.query("split == 'test'")) == 2000
    for r in decisions.itertuples():
        if r.source_split_a == r.source_split_b == 'train' and r.relation != 'distinct':
            left = manifest[manifest.relative_path.isin([r.relative_a, r.relative_b])]
            assert left.split.nunique() <= 1
    decisions = decisions.assign(action=[
        ('exclude_development_copy' if any(p in reasons for p in (r.relative_a, r.relative_b))
         and r.relation in ('exact_duplicate', 'near_duplicate') else
         'keep_group_development' if r.source_split_a == r.source_split_b == 'train' and r.relation != 'distinct'
         else 'keep_report_unverified_dependency' if r.relation == 'uncertain'
         else 'keep_report_source_dependency' if r.relation == 'same_source_different_instance'
         else 'keep') for r in decisions.itertuples()])
    old_path = project / 'edge_knn_results/split_manifest.csv'
    old_bytes = old_path.read_bytes()
    old_digest = sha256(old_bytes).hexdigest()
    write_locked(out / 'previous' / f'split_manifest-{old_digest}.csv', old_bytes)
    write_locked(out / 'previous' / 'split_manifest.meta.json', old_path.with_suffix('.meta.json').read_bytes())
    previous = pd.read_csv(old_path)
    joined = prior[['relative_path', 'label', 'exclusion_reason']].copy()
    joined = joined.assign(previous_split=joined.relative_path.map(previous.set_index('relative_path').split).fillna('excluded'))
    joined = joined.assign(new_split=joined.relative_path.map(manifest.set_index('relative_path').split).fillna('excluded'))
    changes = joined[joined.previous_split != joined.new_split]
    payload = manifest.to_csv(index=False).encode()
    digest = sha256(payload).hexdigest()
    report = dict(manifest_sha256=digest, previous_manifest_sha256=old_digest,
                  data_status='audit_with_unresolved_pairs', seed=42,
                  before=4000, after=len(manifest), counts=manifest.split.value_counts().to_dict(),
                  restored=int(((joined.previous_split == 'excluded') & (joined.new_split != 'excluded')).sum()),
                  exclusions=prior.loc[prior.exclusion_reason != '', 'exclusion_reason'].value_counts().to_dict(),
                  uncertain_pairs=int(decisions.relation.eq('uncertain').sum()),
                  decisions_sha256=sha256(decisions_path.read_bytes()).hexdigest(),
                  limitations='dHash candidate screening is incomplete; uncertain cross-test pairs are retained, not verified duplicates. No confirmed different-instance pair was identified in this candidate set.')
    for name, frame in [('split_manifest.csv', manifest), ('manifest.csv', manifest), ('audit.csv', decisions),
                        ('image_audit.csv', prior), ('manifest_changes.csv', changes)]:
        write_locked(out / name, frame.to_csv(index=False).encode())
    write_locked(out / 'split_manifest.meta.json', (json.dumps(report, ensure_ascii=False, indent=2)+'\n').encode())
    write_locked(out / 'audit_decisions_input.csv', decisions_path.read_bytes())
    return manifest, decisions, report
