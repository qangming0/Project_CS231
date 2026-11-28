"""Synthetic integration checks; these never access the project's held-out test."""
import hashlib
import json
import sys
from pathlib import Path
import joblib
import pandas as pd
import pytest
import yaml
from PIL import Image
from car_logo import train, evaluate
from car_logo.common import dump_json
from car_logo.leakage import manifest_digest, require_review
from car_logo.predict import predict_image


def test_smoke_to_synthetic_evaluation_and_once_guard(tmp_path, monkeypatch):
    rows = []
    for split, count in [('train', 8), ('val', 3), ('test', 2)]:
        for label, base in [('red', (200, 0, 0)), ('blue', (0, 0, 200))]:
            for i in range(count):
                image = tmp_path / f'{split}-{label}-{i}.png'
                Image.new('RGB', (32 + i, {'train': 32, 'val': 33, 'test': 34}[split]), tuple(min(255, c + i) for c in base)).save(image)
                rows.append({'path': str(image), 'label': label, 'split': split,
                             'sha256': hashlib.sha256(image.read_bytes()).hexdigest()})
    manifest = tmp_path / 'manifest.csv'
    pd.DataFrame(rows).to_csv(manifest, index=False)
    cfg = {'seed': 42, 'processed_dir': str(tmp_path), 'artifact_dir': str(tmp_path / 'artifacts'),
           'input_scope': 'whole_car_diagnostic_only', 'image_size': 32, 'features': {},
           'training': {'cv_folds': 2, 'n_jobs': 1, 'scoring': 'f1_macro',
                        'experiments': [{'name': 'rgb_knn', 'feature': 'rgb', 'model': 'knn'}]}}
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match='verified logo crops'):
        require_review(cfg)
    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(config), '--smoke'])
    train.main()
    folder = tmp_path / 'artifacts/smoke'
    assert not (tmp_path / 'artifacts/selection.json').exists()
    results = pd.read_csv(folder / 'validation_results.csv')
    assert results.train_images.tolist() == [16]
    assert results.val_images.tolist() == [6]
    artifact = joblib.load(folder / 'rgb_knn.joblib')
    result = predict_image(artifact, Image.new('RGB', (32, 32), 'red'))
    assert result['prediction'] == 'red'
    assert result['score_type'] == 'probability (uncalibrated)'
    # Explicitly synthetic fixture: simulate a reviewed, finalized artifact.
    cfg.update(input_scope='verified_logo_crops', artifact_dir=str(folder))
    config.write_text(yaml.safe_dump(cfg))
    dump_json({'status': 'resolved', 'manifest_sha256': manifest_digest(manifest), 'includes_within_train': True}, folder / 'leakage/review_status.json')
    monkeypatch.setattr(sys, 'argv', ['evaluate', '--config', str(config), '--robustness'])
    with pytest.raises(ValueError, match='Smoke models'):
        evaluate.main()
    artifact['smoke'] = False
    joblib.dump(artifact, folder / 'rgb_knn.joblib')
    selection = json.loads((folder / 'selection.json').read_text())
    selection['smoke'] = False
    selection['model_sha256'] = manifest_digest(folder / 'rgb_knn.joblib')
    dump_json(selection, folder / 'selection.json')
    evaluate.main()
    metrics = json.loads((folder / 'test_rgb_knn/metrics.json').read_text())
    assert metrics['accuracy'] == 1
    assert metrics['macro_precision'] == 1
    supplementary = pd.read_csv(folder / 'test_rgb_knn/supplementary_robustness.csv')
    assert len(supplementary) == 3
    assert set(supplementary.perturbation) == {'blur_radius_1', 'brightness_0.7', 'rotate_10_degrees'}
    with pytest.raises(FileExistsError):
        evaluate.main()
    assert json.loads((folder / 'heldout_evaluation.json').read_text())['status'] == 'primary_complete'
    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(config)])
    with pytest.raises(ValueError, match='training/selection is frozen'):
        train.main()
