import json
import pandas as pd
import pytest
import yaml
from car_logo.common import dump_json
from car_logo.leakage import manifest_digest, CANDIDATE_COLUMNS
from car_logo.review import resolve


def test_manual_duplicate_resolution_preserves_splits_and_logs(tmp_path):
    rows = [dict(path=f'/{label}/{split}', label=label, split=split, sha256=f'{label}-{split}')
            for label in ('a', 'b') for split in ('train', 'val', 'test')]
    rows.append(dict(path='/a/train-copy', label='a', split='train', sha256='extra'))
    manifest = tmp_path / 'manifest.csv'
    pd.DataFrame(rows).to_csv(manifest, index=False)
    candidates = tmp_path / 'candidates.csv'
    pairs = pd.DataFrame([['0-6', '/a/test', '/a/train-copy', 'a', 'a', 'test', 'train', 0,
                          'cross_split_same_label', 'pending']], columns=CANDIDATE_COLUMNS)
    pairs.to_csv(candidates, index=False)
    folder = tmp_path / 'artifacts'
    dump_json({'manifest_sha256': manifest_digest(manifest), 'candidates_csv': str(candidates),
               'status': 'pending', 'distance': 5}, folder / 'leakage/review_status.json')
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump({'processed_dir': str(tmp_path), 'artifact_dir': str(folder)}))
    decisions = tmp_path / 'decisions.csv'
    pairs['reviewer'], pairs['reason'] = 'reviewer', 'Same photo with compression change'
    pairs.to_csv(decisions, index=False)
    with pytest.raises(ValueError, match='Pending'):
        resolve(config, decisions, tmp_path / 'rejected')
    pairs['decision'] = 'duplicate'
    pairs.to_csv(decisions, index=False)
    old_bytes = manifest.read_bytes()
    clean = resolve(config, decisions, tmp_path / 'reviewed')
    assert len(clean) == 6
    assert '/a/test' in set(clean.path)
    assert '/a/train-copy' not in set(clean.path)
    assert manifest.read_bytes() == old_bytes
    assert pd.read_csv(tmp_path / 'reviewed/exclusions.csv').shape[0] == 1
    cfg = yaml.safe_load((tmp_path / 'reviewed/reviewed.yaml').read_text())
    status = json.loads((__import__('pathlib').Path(cfg['artifact_dir']) / 'leakage/review_status.json').read_text())
    assert status['manifest_sha256'] == manifest_digest(tmp_path / 'reviewed/manifest.csv')
    assert status['status'] == 'resolved'


def test_inconsistent_transitive_decisions_are_rejected(tmp_path):
    rows = [dict(path=f'/{label}/{split}', label=label, split=split, sha256=f'{label}-{split}')
            for label in ('a', 'b') for split in ('train', 'val', 'test')]
    rows += [dict(path=f'/a/copy-{i}', label='a', split='train', sha256=f'copy-{i}') for i in (1, 2)]
    manifest = tmp_path / 'manifest.csv'
    pd.DataFrame(rows).to_csv(manifest, index=False)
    triples = [('/a/test', '/a/copy-1', 'duplicate'),
               ('/a/copy-1', '/a/copy-2', 'duplicate'),
               ('/a/test', '/a/copy-2', 'distinct')]
    pairs = pd.DataFrame([[str(i), a, b, 'a', 'a', 'test' if a == '/a/test' else 'train',
                           'train', 0, 'cross_split_same_label', decision]
                          for i, (a, b, decision) in enumerate(triples)], columns=CANDIDATE_COLUMNS)
    candidates = tmp_path / 'candidates.csv'
    pairs.to_csv(candidates, index=False)
    dump_json({'manifest_sha256': manifest_digest(manifest), 'candidates_csv': str(candidates),
               'status': 'pending', 'distance': 5}, tmp_path / 'artifacts/leakage/review_status.json')
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump({'processed_dir': str(tmp_path), 'artifact_dir': str(tmp_path / 'artifacts')}))
    pairs['reviewer'], pairs['reason'] = 'r', 'visual inspection'
    decisions = tmp_path / 'decisions.csv'
    pairs.to_csv(decisions, index=False)
    with pytest.raises(ValueError, match='Inconsistent decisions'):
        resolve(config, decisions, tmp_path / 'rejected')
    assert not (tmp_path / 'rejected').exists()
