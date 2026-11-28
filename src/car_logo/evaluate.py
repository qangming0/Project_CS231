from __future__ import annotations
import argparse
import hashlib
import time
import json
from pathlib import Path
import joblib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance, ImageFilter
from threadpoolctl import threadpool_limits
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             accuracy_score, precision_recall_fscore_support)
from .common import load_config, dump_json
from .leakage import manifest_digest, validate_manifest, require_review


def primary_metrics(truth, predictions, labels):
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predictions, labels=labels, average='macro', zero_division=0)
    return {'accuracy': float(accuracy_score(truth, predictions)),
            'macro_precision': float(precision), 'macro_recall': float(recall), 'macro_f1': float(f1)}


def mistake_gallery(test, pred, out):
    mistakes = test.assign(pred=pred)
    mistakes = mistakes[mistakes.label != mistakes.pred]
    if not mistakes.empty:
        mistakes = mistakes.groupby('label', group_keys=False).sample(n=1, random_state=42)
        mistakes = mistakes.sample(n=min(24, len(mistakes)), random_state=42)
    if mistakes.empty:
        return
    fig, axes = plt.subplots(4, 6, figsize=(15, 10))
    for ax in axes.flat:
        ax.axis('off')
    for ax, row in zip(axes.flat, mistakes.itertuples()):
        with Image.open(row.path) as im:
            ax.imshow(im.convert('RGB'))
        ax.set_title(f'{row.label} → {row.pred}', fontsize=8)
    fig.tight_layout(); fig.savefig(out / 'mistakes.png', dpi=150); plt.close(fig)


def supplementary_robustness(artifact, test, out, conditions=None):
    """Fixed perturbations, reported separately; never used to select models."""
    transforms = {
        'blur_radius_1': lambda im: im.filter(ImageFilter.GaussianBlur(1)),
        'brightness_0.7': lambda im: ImageEnhance.Brightness(im).enhance(.7),
        'rotate_10_degrees': lambda im: im.rotate(10, fillcolor='white')}
    if conditions is not None:
        transforms = {name: transforms[name] for name in conditions}
    rows = []
    for name, transform in transforms.items():
        predictions = []
        for row in test.itertuples():
            with Image.open(row.path) as opened:
                from PIL import ImageOps
                im = transform(ImageOps.exif_transpose(opened).convert('RGB'))
                features = artifact['extractor'].transform([im])
                predictions.append(artifact['model'].predict(features)[0])
        rows.append({'perturbation': name, **primary_metrics(test.label, predictions, artifact['classes'])})
    pd.DataFrame(rows).to_csv(out / 'supplementary_robustness.csv', index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/baseline.yaml')
    ap.add_argument('--experiment', help='Must match the validation-selected final model')
    ap.add_argument('--robustness', action='store_true', help='Also run fixed supplementary tests after primary evaluation')
    args = ap.parse_args()
    cfg = load_config(args.config)
    require_review(cfg)
    folder = Path(cfg['artifact_dir'])
    selection = json.loads((folder / 'selection.json').read_text(encoding='utf-8'))
    name = selection['selected_experiment']
    if args.experiment and args.experiment != name:
        raise ValueError('Only the validation-selected model may use held-out test')
    artifact = joblib.load(folder / f'{name}.joblib')
    manifest_path = Path(cfg['processed_dir']) / 'manifest.csv'
    digest = manifest_digest(manifest_path)
    if selection.get('smoke', True) or artifact.get('smoke', True):
        raise ValueError('Smoke models cannot be evaluated on held-out test')
    if artifact.get('manifest_sha256') != digest or selection.get('manifest_sha256') != digest:
        raise ValueError('Model/selection manifest mismatch')
    if selection.get('model_sha256') and selection['model_sha256'] != manifest_digest(folder / f'{name}.joblib'):
        raise ValueError('Selected model changed since validation selection')
    if selection.get('validation_results_sha256') and selection['validation_results_sha256'] != manifest_digest(folder / 'validation_results.csv'):
        raise ValueError('Validation comparison changed after selection')
    manifest = pd.read_csv(manifest_path)
    validate_manifest(manifest)
    test = manifest[manifest.split == 'test']
    for row in test.itertuples():
        if hashlib.sha256(Path(row.path).read_bytes()).hexdigest() != row.sha256:
            raise ValueError('Test image changed since manifest verification')
    out = folder / f'test_{name}'
    # Exclusive ledger is created BEFORE reading test features. Any retry needs an
    # explicit investigation of an interrupted run, never an automatic overwrite.
    ledger_path = folder / 'heldout_evaluation.json'
    ledger = {'status': 'started', 'experiment': name, 'manifest_sha256': digest,
              'model_sha256': manifest_digest(folder / f'{name}.joblib'), 'test_images': len(test)}
    with ledger_path.open('x') as f:
        json.dump(ledger, f, indent=2)
    out.mkdir(exist_ok=False)
    try:
        start_features = time.perf_counter()
        X = artifact['extractor'].transform(test.path.to_numpy())
        feature_seconds = time.perf_counter() - start_features
        start_predict = time.perf_counter()
        with threadpool_limits(limits=1):
            pred = artifact['model'].predict(X)
        prediction_seconds = time.perf_counter() - start_predict
        labels = artifact['classes']
        pd.DataFrame({'path': test.path, 'true': test.label, 'pred': pred}).to_csv(out / 'predictions.csv', index=False)
        report = classification_report(test.label, pred, labels=labels, output_dict=True, zero_division=0)
        metrics = {'experiment': name, 'manifest_sha256': digest,
                   **primary_metrics(test.label, pred, labels), 'classification_report': report,
                   'inference_timing': {'batch_size': len(test), 'feature_seconds': feature_seconds,
                   'prediction_seconds': prediction_seconds,
                   'mean_end_to_end_ms': 1000 * (feature_seconds + prediction_seconds) / len(test),
                   'cpu_threads_for_predict': 1}}
        dump_json(metrics, out / 'metrics.json')
        pd.DataFrame({label: report[label] for label in labels}).T.rename_axis('label').to_csv(out / 'class_results.csv')
        cm = confusion_matrix(test.label, pred, labels=labels)
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(out / 'confusion_matrix.csv')
        confused = [{'true': labels[i], 'pred': labels[j], 'count': int(cm[i, j])}
                    for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j] > 0]
        pd.DataFrame(confused, columns=['true', 'pred', 'count']).sort_values('count', ascending=False).to_csv(out / 'confused_brands.csv', index=False)
        fig, ax = plt.subplots(figsize=(max(9, len(labels)*.5), max(8, len(labels)*.5)))
        ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, xticks_rotation=90,
                                                            cmap='Blues', colorbar=False, values_format='d')
        fig.tight_layout(); fig.savefig(out / 'confusion_matrix.png', dpi=180); plt.close(fig)
        mistake_gallery(test, pred, out)
        ledger['status'] = 'primary_complete'
        dump_json(ledger, ledger_path)
        if args.robustness:
            supplementary_robustness(artifact, test, out, cfg.get('robustness'))
            ledger['supplementary_robustness'] = 'complete'
            dump_json(ledger, ledger_path)
        print(f"Test accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}; saved to {out}")
    except Exception as exc:
        ledger['error'] = repr(exc)
        dump_json(ledger, ledger_path)
        raise


if __name__ == '__main__':
    main()
