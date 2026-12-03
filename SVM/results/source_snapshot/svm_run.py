"""SVM on LoG, HOG and HSV, using the existing Edge-KNN audit-v3 protocol."""
from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter
import argparse
import hashlib
import json
import os
import platform
import shutil
import zipfile

import cv2
import joblib
from joblib import Parallel, delayed
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix)
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from shared_features import (FeatureEngine, FEATURE_NAMES, PARAMETERS, PREPROCESS,
                             decode_rgb, descriptor, json_bytes, sha_file, versions)
from svm_protocol import load_protocol, find_data_root, verify_images

C_VALUES = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]
SOURCE_FILES = ['svm_run.py', 'shared_features.py', 'svm_protocol.py']


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def scores(y, pred, classes):
    return {'accuracy': float(accuracy_score(y, pred)),
            'macro_precision': float(precision_score(y, pred, labels=classes, average='macro', zero_division=0)),
            'macro_recall': float(recall_score(y, pred, labels=classes, average='macro', zero_division=0)),
            'macro_f1': float(f1_score(y, pred, labels=classes, average='macro', zero_division=0))}


def candidates(quick=False):
    return [{'C': c} for c in ([0.01] if quick else C_VALUES)]


def make_model(params):
    # Features are already normalized per image. LoG matches the friend's KNN.
    return SVC(kernel='linear', C=float(params['C']))


@dataclass
class Config:
    data_root: str | None = None
    output_dir: str = 'svm_log_hog_hsv_results'
    protocol_dir: str = str(Path(__file__).parent / 'protocol')
    n_jobs: int = 2
    quick: bool = False
    nested_cv: bool = False
    force_features: bool = True
    save_models: bool = False


class Experiment:
    def __init__(self, config):
        if config.n_jobs < 1:
            raise ValueError('n_jobs must be positive')
        self.config, self.features = config, FEATURE_NAMES.copy()
        self.status = {'status': 'created', 'quick_test_only': config.quick, 'stages': [],
                       'test_history': 'Official test was previously observed in this project.'}

    def mark(self, stage):
        self.status['stages'].append(stage)
        dump(self.out / 'run_status.json', self.status)

    def prepare(self):
        self.protocol = load_protocol(self.config.protocol_dir)
        self.data_root = find_data_root(self.protocol, self.config.data_root or os.environ.get('VLR40_ROOT'))
        self.dev, self.test = self.protocol['development'], self.protocol['test']
        self.classes = sorted(self.dev.label.unique())
        identity = {'config': {k: v for k, v in asdict(self.config).items()
                               if k not in ['data_root', 'output_dir', 'protocol_dir', 'force_features']},
                    'features': self.features, 'parameters': PARAMETERS, 'preprocess': PREPROCESS,
                    'normalization': 'global L2 per sample, same convention as the Edge-KNN reference; no StandardScaler',
                    'grids': {c: candidates(self.config.quick) for c in ('svm',)},
                    'protocol': self.protocol['snapshot'],
                    'code': {name: sha_file(Path(__file__).parent / name) for name in SOURCE_FILES},
                    'libraries': versions(), 'python': platform.python_version()}
        self.run_id = hashlib.sha256(json_bytes(identity)).hexdigest()
        self.out = Path(self.config.output_dir) / ('QUICK' if self.config.quick else 'FULL') / self.run_id[:16]
        self.out.mkdir(parents=True, exist_ok=True)
        dump(self.out / 'run_identity.json', identity)
        dump(self.out / 'environment.json', {'python': platform.python_version(),
             'platform': platform.platform(), 'cpu': platform.processor(), 'libraries': versions()})
        source = self.out / 'source_snapshot'
        source.mkdir(exist_ok=True)
        for name in SOURCE_FILES:
            shutil.copy2(Path(__file__).parent / name, source / name)
        shutil.copytree(self.config.protocol_dir, source / 'protocol', dirs_exist_ok=True)
        self.status.update(status='running', run_id=self.run_id)
        dump(self.out / 'run_status.json', self.status)
        verification = verify_images(self.protocol['raw'], self.data_root, check_pixels=True)
        verification.update(development=len(self.dev), official_test=len(self.test), classes=len(self.classes),
                            excluded=30, unresolved_audit_pairs=self.protocol['audit']['unresolved'])
        dump(self.out / 'data_verification.json', verification)
        pd.DataFrame([{'fold': f, 'train': len(tr), 'validation': len(va), 'group_overlap': 0}
                      for f, tr, va in self.protocol['final_folds']]).to_csv(self.out / 'fold_verification.csv', index=False)
        self.engine = FeatureEngine(self.data_root, self.out / 'cache', self.protocol['lock']['manifest_sha256'])
        cv2.setNumThreads(1)
        self.mark('protocol_and_4000_image_hashes_verified')
        fits = len(self.features) * 5 * sum(len(candidates(self.config.quick)) for c in ('svm',))
        print(f'Run {self.run_id[:16]} | 1970 development / 2000 test | selection CV: {fits} fits', flush=True)
        return self

    def extract_development(self):
        self.X, self.feature_keys = {}, {}
        for feature in self.features:
            self.X[feature], self.feature_keys[feature] = self.engine.get(self.dev, feature, self.config.force_features)
        dump(self.out / 'development_feature_keys.json', self.feature_keys)
        self.mark('shared_development_features_extracted')
        return self

    def _search(self, frame, arrays, folds, stage):
        folder = self.out / 'cv_runs' / stage
        folder.mkdir(parents=True, exist_ok=True)
        y = frame.label.to_numpy()
        frame_hash = hashlib.sha256(json_bytes(frame[['relative_path', 'label', 'sha256']].values.tolist())).hexdigest()

        def fit_one(feature, classifier, params, order, fold, train, valid):
            signature = {'run_id': self.run_id, 'stage': stage, 'frame': frame_hash,
                         'feature_key': self.feature_keys[feature], 'classifier': classifier,
                         'params': params, 'fold': fold, 'train': train, 'validation': valid}
            digest = hashlib.sha256(json_bytes(signature)).hexdigest()
            path = folder / f'{feature}_{classifier}_p{order:02d}_fold{fold}.json'
            if path.exists():
                try:
                    old = json.loads(path.read_text(encoding='utf-8'))
                    if (old['identity_sha256'] == digest and old['result_sha256'] ==
                            hashlib.sha256(json_bytes(old['result'])).hexdigest()):
                        return old['result']
                except (OSError, ValueError, KeyError):
                    pass
            start = perf_counter()
            fitted = make_model(params).fit(arrays[feature][train], y[train])
            fit_seconds = perf_counter() - start
            start = perf_counter()
            pred = fitted.predict(arrays[feature][valid])
            result = dict(feature=feature, classifier=classifier, params=json_bytes(params).decode(),
                          candidate_order=order, fold=fold, fit_seconds=fit_seconds,
                          predict_seconds=perf_counter()-start,
                          **scores(y[valid], pred, self.classes))
            dump(path, {'identity_sha256': digest, 'result': result,
                        'result_sha256': hashlib.sha256(json_bytes(result)).hexdigest()})
            return result

        records = []
        with threadpool_limits(limits=1):
            for feature in self.features:
                for classifier in ('svm',):
                    grid = candidates(self.config.quick)
                    print(f'{stage}: {feature} + {classifier}, {len(grid)*len(folds)} fits/checkpoints', flush=True)
                    records.extend(Parallel(n_jobs=self.config.n_jobs, backend='threading')(
                        delayed(fit_one)(feature, classifier, p, i, fold, tr, va)
                        for i, p in enumerate(grid) for fold, tr, va in folds))
        detail = pd.DataFrame(records)
        summary = detail.groupby(['feature', 'classifier', 'params', 'candidate_order'], sort=False).agg(
            folds=('fold', 'nunique'), accuracy_mean=('accuracy', 'mean'), accuracy_std=('accuracy', 'std'),
            macro_f1_mean=('macro_f1', 'mean'), macro_f1_std=('macro_f1', 'std')).reset_index()
        # For tied Macro-F1, prefer the smaller C.
        summary = summary.sort_values(['macro_f1_mean', 'candidate_order'], ascending=[False, True], kind='stable')
        return detail, summary

    def cross_validate(self):
        self.cv_detail, self.cv_summary = self._search(self.dev, self.X, self.protocol['final_folds'], 'selection')
        self.cv_detail.to_csv(self.out / 'svm_cv_per_fold.csv', index=False)
        self.cv_summary.to_csv(self.out / 'svm_cv_summary.csv', index=False)
        self.best = self.cv_summary.groupby(['feature', 'classifier'], sort=False).head(1).copy()
        self.best = self.best.sort_values(['feature', 'classifier']).reset_index(drop=True)
        self.best.to_csv(self.out / 'svm_best_per_feature.csv', index=False)
        if self.config.nested_cv:
            self._nested()
        else:
            dump(self.out / 'nested_cv_status.json', {'status': 'not_run',
                 'reason': 'Selection CV tunes parameters; it is not an unbiased post-selection estimate.'})
        self.mark('grouped_cv_complete')
        return self

    def _nested(self):
        records, predictions = [], []
        for fold, train, valid in self.protocol['outer_folds']:
            frame = self.dev.iloc[train].reset_index(drop=True)
            arrays = {name: value[train] for name, value in self.X.items()}
            detail, summary = self._search(frame, arrays, self.protocol['inner_folds'][fold], f'outer_{fold}_inner')
            detail.to_csv(self.out / f'nested_inner_{fold}.csv', index=False)
            best = summary.groupby(['feature', 'classifier'], sort=False).head(1)
            for row in best.itertuples():
                with threadpool_limits(limits=1):
                    fitted = make_model(json.loads(row.params)).fit(arrays[row.feature], frame.label)
                    pred = fitted.predict(self.X[row.feature][valid])
                validation = self.dev.iloc[valid]
                records.append(dict(fold=fold, feature=row.feature, classifier=row.classifier,
                                    params=row.params, **scores(validation.label, pred, self.classes)))
                table = validation[['relative_path', 'label', 'sha256', 'group_id']].copy()
                table['predicted'], table['fold'] = pred, fold
                table['feature'], table['classifier'], table['params'] = row.feature, row.classifier, row.params
                predictions.append(table)
        result, oof = pd.DataFrame(records), pd.concat(predictions, ignore_index=True)
        for _, rows in oof.groupby(['feature', 'classifier']):
            if len(rows) != len(self.dev) or rows.relative_path.duplicated().any():
                raise ValueError('Invalid nested OOF coverage')
        result.to_csv(self.out / 'nested_outer_results.csv', index=False)
        oof.to_csv(self.out / 'nested_oof_predictions.csv', index=False)
        result.groupby(['feature', 'classifier']).agg(
            macro_f1_mean=('macro_f1', 'mean'), macro_f1_std=('macro_f1', 'std'),
            accuracy_mean=('accuracy', 'mean'), accuracy_std=('accuracy', 'std')
        ).to_csv(self.out / 'nested_summary.csv')
        dump(self.out / 'nested_cv_status.json', {'status': 'complete', 'outer_folds': 5, 'inner_folds': 3,
             'selection_scope': 'hyperparameters within each fixed feature/classifier pair',
             'std_is_confidence_interval': False})

    def lock_selection(self):
        if not hasattr(self, 'best'):
            raise RuntimeError('Run cross_validate before lock_selection')
        self.finalists = self.best.copy()
        payload = {'run_id': self.run_id, 'manifest_sha256': self.protocol['lock']['manifest_sha256'],
                   'folds_sha256': self.protocol['lock']['folds_sha256'],
                   'cv_results_sha256': sha_file(self.out / 'svm_cv_per_fold.csv'),
                   'configurations': [{'feature': r.feature, 'classifier': r.classifier,
                                       'params': json.loads(r.params)} for r in self.finalists.itertuples()],
                   'selection': 'Tune separately within every predeclared feature/classifier pair using mean CV Macro-F1.',
                   'refit': 'all 1970 development images', 'normalization': 'shared per-sample global L2',
                   'test_history': self.status['test_history'], 'quick_test_only': self.config.quick}
        target = self.out / 'selection_before_test.json'
        if target.exists() and json.loads(target.read_text(encoding='utf-8')) != payload:
            raise ValueError('Locked selection changed. Use a new run, not an overwrite.')
        dump(target, payload)
        self.selection_sha256 = sha_file(target)
        self.mark('svm_configurations_locked_before_test')
        print('Locked configurations:', payload['configurations'], flush=True)
        return self

    def evaluate_test(self):
        lock_path = self.out / 'selection_before_test.json'
        if not hasattr(self, 'selection_sha256') or sha_file(lock_path) != self.selection_sha256:
            raise RuntimeError('Lock selection before evaluating test; do not edit the lock')
        # Extract one test matrix for each SVM representation.
        self.test_arrays, test_keys = {}, {}
        for feature in self.features:
            self.test_arrays[feature], test_keys[feature] = self.engine.get(self.test, feature, self.config.force_features)
        self.models, self.predictions = {}, {}
        results = []
        for row in self.finalists.itertuples():
            name = f'{row.feature}_{row.classifier}'
            print(f'Refit and test: {name} {row.params}', flush=True)
            with threadpool_limits(limits=1):
                start = perf_counter()
                fitted = make_model(json.loads(row.params)).fit(self.X[row.feature], self.dev.label)
                fit_seconds = perf_counter() - start
                start = perf_counter()
                pred = fitted.predict(self.test_arrays[row.feature])
                predict_seconds = perf_counter() - start
            self.models[name], self.predictions[name] = fitted, pred
            results.append(dict(model=name, feature=row.feature, classifier=row.classifier, params=row.params,
                                train_images=len(self.dev), test_images=len(self.test),
                                correct=int(np.sum(pred == self.test.label.to_numpy())),
                                feature_key=test_keys[row.feature], fit_seconds=fit_seconds,
                                predict_seconds=predict_seconds, **scores(self.test.label, pred, self.classes)))
            table = self.test[['relative_path', 'label', 'sha256', 'pixel_sha256', 'group_id', 'bootstrap_group']].copy()
            table['predicted'], table['run_id'], table['selection_sha256'] = pred, self.run_id, self.selection_sha256
            table.to_csv(self.out / f'test_predictions_{name}.csv', index=False)
            table[table.label.ne(table.predicted)].to_csv(self.out / f'errors_{name}.csv', index=False)
            report = classification_report(self.test.label, pred, labels=self.classes, output_dict=True, zero_division=0)
            pd.DataFrame(report).T.to_csv(self.out / f'per_class_{name}.csv')
            cm = confusion_matrix(self.test.label, pred, labels=self.classes)
            pd.DataFrame(cm, index=self.classes, columns=self.classes).to_csv(self.out / f'confusion_{name}.csv')
            if self.config.save_models:
                joblib.dump({'model': fitted, 'feature': row.feature, 'parameters': PARAMETERS[row.feature],
                             'preprocess': PREPROCESS, 'normalization': 'global L2 in shared_features.descriptor',
                             'classes': self.classes, 'selection_sha256': self.selection_sha256},
                            self.out / f'model_{name}.joblib')
        self.test_summary = pd.DataFrame(results)
        self.test_summary.to_csv(self.out / 'svm_test_summary.csv', index=False)
        self.test_summary.pivot(index='feature', columns='classifier', values='macro_f1').to_csv(
            self.out / 'svm_macro_f1.csv')
        self.test_summary.pivot(index='feature', columns='classifier', values='accuracy').to_csv(
            self.out / 'svm_accuracy.csv')
        # Replay each feature from original files, without reading its cache.
        replay = []
        for feature in self.features:
            fresh = self.engine.extract(self.test, feature)
            cached = self.test_arrays[feature]
            close = bool(np.allclose(fresh, cached, rtol=1e-5, atol=1e-6))
            for classifier in ('svm',):
                name = f'{feature}_{classifier}'
                with threadpool_limits(limits=1):
                    pred = self.models[name].predict(fresh)
                changed = int(np.sum(pred != self.predictions[name]))
                replay.append(dict(model=name, feature_allclose=close, changed_predictions=changed,
                                   max_absolute_difference=float(np.abs(fresh-cached).max())))
                if not close or changed:
                    dump(self.out / 'uncached_replay.json', replay)
                    raise ValueError(f'Uncached replay failed: {name}')
        dump(self.out / 'uncached_replay.json', replay)
        self.mark('test_and_uncached_replay_complete')
        return self

    def write_report(self):
        figures = self.out / 'figures'
        figures.mkdir(exist_ok=True)
        for table, title, filename in [
            (self.best, 'SVM: grouped 5-fold selection CV (mean +/- SD)', 'svm_features_cv.png'),
            (self.test_summary, 'SVM: official test (2000 images per feature)', 'svm_test.png')]:
            fig, ax = plt.subplots(figsize=(8, 4))
            for i, classifier in enumerate(('svm',)):
                rows = table[table.classifier.eq(classifier)].set_index('feature').loc[self.features]
                xs = np.arange(len(self.features)) + (i-(len(('svm',))-1)/2)*.35
                ax.bar(xs, rows['macro_f1_mean' if 'macro_f1_mean' in rows else 'macro_f1'], width=.32,
                       yerr=rows.macro_f1_std if 'macro_f1_std' in rows else None,
                       capsize=3, label=classifier.upper())
            labels = {'log': 'LoG Projection', 'hog': 'HOG', 'hsv': 'HSV Histogram'}
            ax.set(xticks=np.arange(len(self.features)), xticklabels=[labels[f] for f in self.features],
                   ylim=(0, 1), ylabel='Macro-F1', title=title)
            if self.config.quick:
                ax.set_title('QUICK CHECK - ' + ax.get_title())
            ax.legend()
            fig.tight_layout()
            fig.savefig(figures / filename, dpi=150)
            plt.close(fig)
        for row in self.test_summary.itertuples():
            pred = self.predictions[row.model]
            cm = confusion_matrix(self.test.label, pred, labels=self.classes)
            fig, ax = plt.subplots(figsize=(12, 10))
            im = ax.imshow(cm, cmap='Blues')
            ax.set(xticks=range(len(self.classes)), xticklabels=self.classes,
                   yticks=range(len(self.classes)), yticklabels=self.classes,
                   xlabel='Predicted', ylabel='True', title=f'{row.model} - official test')
            ax.tick_params(axis='x', labelrotation=90, labelsize=7)
            ax.tick_params(axis='y', labelsize=7)
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(figures / f'{row.model}_confusion.png', dpi=140)
            plt.close(fig)
            errors = np.flatnonzero(pred != self.test.label.to_numpy())[:12]
            if len(errors):
                fig, axes = plt.subplots(3, 4, figsize=(12, 8))
                for ax in axes.flat:
                    ax.axis('off')
                for ax, index in zip(axes.flat, errors):
                    sample = self.test.iloc[index]
                    ax.imshow(decode_rgb(self.data_root / sample.relative_path))
                    ax.set_title(f'True: {sample.label}\nPred: {pred[index]}', fontsize=9)
                fig.suptitle(f'{row.model}: first 12 errors in fixed manifest order')
                fig.tight_layout()
                fig.savefig(figures / f'{row.model}_errors.png', dpi=140)
                plt.close(fig)
        text = ('SVM on LoG/HOG/HSV - Edge-KNN protocol reference\n\n'
                '1970 audited development; same group-disjoint folds; 2000 official test.\n'
                'LoG: gray, sigma=1, P2, 256-D. HOG: 8100-D. HSV: 8x8x8 histogram, 512-D. Global L2.\n'
                'LoG matches the grayscale Edge-KNN feature; HOG and HSV are additional SVM studies. No StandardScaler or PCA.\n'
                'Select hyperparameters per pair using CV Macro-F1; refit on development.\n'
                'CV values are selection scores, not independent post-selection estimates.\n'
                'Official test was observed historically. Four unresolved audit pairs remain.\n'
                'This is a new experiment: do not reuse old StandardScaler SVM scores.\n'
                'Timing columns describe this run, not a controlled repeated benchmark.\n'
                f'QUICK_TEST_ONLY={self.config.quick}\n\n' +
                self.test_summary[['model', 'params', 'accuracy', 'macro_f1', 'correct']].to_csv(index=False))
        (self.out / 'REPORT.txt').write_text(text, encoding='utf-8')
        self.status['status'] = 'complete'
        self.mark('report_complete')
        return self

    def archive(self):
        if not hasattr(self, 'out'):
            raise RuntimeError('prepare did not finish; inspect DATA_ROOT and the notebook error')
        files = [p for p in self.out.rglob('*') if p.is_file() and 'cache' not in p.relative_to(self.out).parts]
        dump(self.out / 'artifact_hashes.json', {p.relative_to(self.out).as_posix(): sha_file(p)
             for p in files if p.name != 'artifact_hashes.json'})
        target = Path(self.config.output_dir) / ('svm_log_hog_hsv_QUICK_results.zip' if self.config.quick
                                                else 'svm_log_hog_hsv_results.zip')
        with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
            for p in self.out.rglob('*'):
                if p.is_file() and 'cache' not in p.relative_to(self.out).parts:
                    z.write(p, Path(self.out.name) / p.relative_to(self.out))
        with zipfile.ZipFile(target) as z:
            if z.testzip() is not None:
                raise ValueError('Result ZIP checksum failed')
        print(f'Results ZIP: {target}', flush=True)
        return target


def run_experiment(config):
    experiment = Experiment(config)
    try:
        experiment.prepare().extract_development().cross_validate().lock_selection().evaluate_test().write_report()
    except Exception as exc:
        if hasattr(experiment, 'out'):
            experiment.status.update(status='failed', error=str(exc))
            dump(experiment.out / 'run_status.json', experiment.status)
            experiment.archive()
        raise
    experiment.archive()
    return experiment


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', default='svm_log_hog_hsv_results')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--nested', action='store_true')
    parser.add_argument('--resume-features', action='store_true')
    args = parser.parse_args()
    run_experiment(Config(data_root=args.data_root, output_dir=args.output, quick=args.quick,
                          nested_cv=args.nested, force_features=not args.resume_features))
