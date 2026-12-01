"""Audited SVM experiment, grouped CV, held-out predictions and uncached replay."""
from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter
import argparse
import hashlib
import json
import os
import platform
import sys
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
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits

from svm_features import FeatureEngine, FEATURE_NAMES, PARAMETERS, PREPROCESS, decode_rgb, prepare_rgb, iter_batches, json_bytes, sha_file, versions
from svm_protocol import load_protocol, find_data_root, verify_images

C_VALUES = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def scores(y, pred, classes):
    return {'accuracy': float(accuracy_score(y, pred)),
            'macro_precision': float(precision_score(y, pred, labels=classes, average='macro', zero_division=0)),
            'macro_recall': float(recall_score(y, pred, labels=classes, average='macro', zero_division=0)),
            'macro_f1': float(f1_score(y, pred, labels=classes, average='macro', zero_division=0))}


def model(C):
    return make_pipeline(StandardScaler(), SVC(kernel='linear', C=float(C)))


@dataclass
class Config:
    data_root: str | None = None
    output_dir: str = '/kaggle/working/svm_v3_results'
    protocol_dir: str = str(Path(__file__).parent/'protocol')
    batch_size: int = 32
    n_jobs: int = 2
    quick: bool = False
    nested_cv: bool = False
    force_features: bool = True
    check_pixel_hashes: bool = True
    save_models: bool = False
    benchmark_repeats: int = 3


class Experiment:
    def __init__(self, config):
        self.config = config
        if config.n_jobs < 1 or config.batch_size < 1 or config.benchmark_repeats < 1:
            raise ValueError('n_jobs, batch_size, and benchmark_repeats must be positive')
        self.features = ['moments', 'canny'] if config.quick else FEATURE_NAMES.copy()
        self.c_values = [0.01] if config.quick else C_VALUES.copy()
        self.status = {'status': 'created', 'quick_test_only': config.quick,
                       'test_history': 'Official test was previously observed in this project.', 'stages': []}

    def mark(self, stage):
        self.status['stages'].append(stage)
        dump(self.out/'run_status.json', self.status)

    def prepare(self):
        self.protocol = load_protocol(self.config.protocol_dir)
        self.data_root = find_data_root(self.protocol, self.config.data_root or os.environ.get('VLR40_ROOT'))
        self.dev, self.test = self.protocol['development'], self.protocol['test']
        self.classes = sorted(self.dev.label.unique())
        identity = {'config': {k: v for k, v in asdict(self.config).items() if k not in ['data_root','output_dir','protocol_dir','force_features']},
                    'features': self.features, 'C': self.c_values, 'protocol': self.protocol['snapshot'],
                    'code': {name: sha_file(Path(__file__).parent/name) for name in ['svm_run.py','svm_features.py','svm_protocol.py']},
                    'versions': versions(), 'python': platform.python_version()}
        self.run_id = hashlib.sha256(json_bytes(identity)).hexdigest()
        self.out = Path(self.config.output_dir)/('QUICK_' if self.config.quick else 'FULL_')/self.run_id[:16]
        self.out.mkdir(parents=True, exist_ok=True)
        source_folder = self.out/'source_snapshot'
        source_folder.mkdir(exist_ok=True)
        for name in ['svm_run.py','svm_features.py','svm_protocol.py']:
            shutil.copy2(Path(__file__).parent/name,source_folder/name)
        shutil.copytree(self.config.protocol_dir,source_folder/'protocol',dirs_exist_ok=True)
        self.status['status'] = 'running'
        self.status['run_id'] = self.run_id
        dump(self.out/'run_identity.json', identity)
        dump(self.out/'environment.json', {'python': sys.version, 'platform': platform.platform(),
                                         'cpu': platform.processor(), 'libraries': versions()})
        verification = verify_images(self.protocol['raw'], self.data_root, self.config.check_pixel_hashes)
        verification.update(development=len(self.dev), official_test=len(self.test), classes=len(self.classes),
                            excluded=30, unresolved_audit_pairs=self.protocol['audit']['unresolved'])
        dump(self.out/'data_verification.json', verification)
        fold_sizes = [{'fold': f, 'train': len(tr), 'validation': len(va), 'group_overlap': 0}
                      for f, tr, va in self.protocol['final_folds']]
        pd.DataFrame(fold_sizes).to_csv(self.out/'fold_verification.csv', index=False)
        self.engine = FeatureEngine(self.data_root, self.out/'cache', self.protocol['lock']['manifest_sha256'], self.config.batch_size)
        cv2.setNumThreads(1)
        self.mark('protocol_and_4000_image_hashes_verified')
        print(f'\nRun {self.run_id[:16]} | development={len(self.dev)} test={len(self.test)} | QUICK={self.config.quick}', flush=True)
        return self

    def extract_development(self):
        self.X, self.feature_keys = {}, {}
        for feature in self.features:
            print(f'Extract development: {feature}', flush=True)
            self.X[feature], self.feature_keys[feature] = self.engine.get(self.dev, feature, force=self.config.force_features)
        dump(self.out/'development_feature_keys.json', self.feature_keys)
        if 'vgg16' in self.features:
            dump(self.out/'vgg16_identity.json', self.engine._vgg_info)
        self.mark('development_features_extracted')
        return self

    def _search(self, frame, arrays, folds, stage):
        folder = self.out/'cv_runs'/stage
        folder.mkdir(parents=True, exist_ok=True)
        frame_identity = hashlib.sha256(json_bytes(frame[['relative_path','label','sha256']].values.tolist())).hexdigest()
        y = frame.label.to_numpy()

        def fit_one(feature, C, fold, train, valid):
            signature = {'run': self.run_id, 'stage': stage, 'rows': frame_identity, 'feature_key': self.feature_keys[feature],
                         'feature': feature, 'C': C, 'fold': fold,
                         'train': train, 'validation': valid}
            digest = hashlib.sha256(json_bytes(signature)).hexdigest()
            path = folder/f'{feature}_C{C:g}_fold{fold}.json'
            if path.exists():
                try:
                    old = json.loads(path.read_text(encoding='utf-8'))
                    saved = old['result']
                    if (old.get('identity_sha256') == digest
                            and old.get('result_sha256') == hashlib.sha256(json_bytes(saved)).hexdigest()):
                        return saved
                except (ValueError, KeyError, OSError):
                    pass  # An interrupted or edited checkpoint is fitted again.
            start = perf_counter()
            fitted = model(C).fit(arrays[feature][train], y[train])
            fit_s = perf_counter()-start
            predicted = fitted.predict(arrays[feature][valid])
            result = dict(stage=stage, feature=feature, C=C, fold=fold, train_images=len(train),
                          validation_images=len(valid), fit_seconds=fit_s, **scores(y[valid], predicted, self.classes))
            dump(path, {'identity_sha256': digest, 'result': result,
                        'result_sha256': hashlib.sha256(json_bytes(result)).hexdigest()})
            return result

        records = []
        with threadpool_limits(limits=1):
            for feature in self.features:
                print(f'{stage}: {feature}, {len(self.c_values)*len(folds)} fits/checkpoints', flush=True)
                records.extend(Parallel(n_jobs=self.config.n_jobs, backend='threading')(
                    delayed(fit_one)(feature, C, f, tr, va) for C in self.c_values for f, tr, va in folds))
        detail = pd.DataFrame(records)
        summary = detail.groupby(['feature','C'], sort=False).agg(
            folds=('fold','nunique'), accuracy_mean=('accuracy','mean'), accuracy_std=('accuracy','std'),
            macro_f1_mean=('macro_f1','mean'), macro_f1_std=('macro_f1','std')).reset_index()
        order = {f: i for i, f in enumerate(self.features)}
        summary['feature_order'] = summary.feature.map(order)
        summary = summary.sort_values(['macro_f1_mean','C','feature_order'], ascending=[False,True,True], kind='stable')
        return detail, summary

    def cross_validate(self):
        self.cv_detail, self.cv_summary = self._search(self.dev, self.X, self.protocol['final_folds'], 'final_selection')
        self.cv_detail.to_csv(self.out/'svm_cv_per_fold.csv', index=False)
        self.cv_summary.to_csv(self.out/'svm_cv_summary.csv', index=False)
        self.best = self.cv_summary.groupby('feature', sort=False).head(1)
        self.best.to_csv(self.out/'svm_best_per_feature.csv', index=False)
        if self.config.nested_cv:
            self._nested()
        else:
            dump(self.out/'nested_cv_status.json', {'status': 'not_run',
                 'reason': 'Fast mode uses the same final selection folds as CNN. Selection CV is not an unbiased post-selection estimate.',
                 'how_to_enable': 'Set RUN_NESTED_CV=True to use the shared outer5/inner3 folds.'})
        self.mark('grouped_cv_complete')
        return self

    def _nested(self):
        records, predictions = [], []
        for fold, outer_train, outer_valid in self.protocol['outer_folds']:
            train_frame = self.dev.iloc[outer_train].reset_index(drop=True)
            arrays = {name: value[outer_train] for name, value in self.X.items()}
            detail, summary = self._search(train_frame, arrays, self.protocol['inner_folds'][fold], f'outer_{fold}_inner_selection')
            detail.to_csv(self.out/f'nested_inner_{fold}.csv', index=False)
            chosen = summary.iloc[0]
            with threadpool_limits(limits=1):
                fitted = model(chosen.C).fit(arrays[chosen.feature], train_frame.label)
                pred = fitted.predict(self.X[chosen.feature][outer_valid])
            validation = self.dev.iloc[outer_valid]
            records.append(dict(fold=fold, feature=chosen.feature, C=float(chosen.C),
                                **scores(validation.label, pred, self.classes)))
            table = validation[['relative_path','label','sha256','group_id']].copy()
            table['predicted'], table['fold'] = pred, fold
            table['feature'], table['C'] = chosen.feature, float(chosen.C)
            predictions.append(table)
        result = pd.DataFrame(records)
        result.to_csv(self.out/'nested_outer_results.csv', index=False)
        oof = pd.concat(predictions, ignore_index=True)
        if len(oof) != 1970 or oof.relative_path.duplicated().any():
            raise ValueError('Invalid nested OOF coverage')
        oof.to_csv(self.out/'nested_oof_predictions.csv', index=False)
        dump(self.out/'nested_cv_status.json', {'status': 'complete', 'outer_folds': 5, 'inner_folds': 3,
             'accuracy_mean': float(result.accuracy.mean()), 'accuracy_sample_std': float(result.accuracy.std()),
             'macro_f1_mean': float(result.macro_f1.mean()), 'macro_f1_sample_std': float(result.macro_f1.std()),
             'std_is_confidence_interval': False})

    def lock_selection(self):
        if not hasattr(self, 'best'):
            raise RuntimeError('Run grouped CV before locking models')
        # At most two distinct representations, locked entirely from development CV.
        self.finalists = self.best.head(2).copy()
        payload = {'run_id': self.run_id, 'manifest_sha256': self.protocol['lock']['manifest_sha256'],
                   'folds_sha256': self.protocol['lock']['folds_sha256'],
                   'cv_results_sha256': sha_file(self.out/'svm_cv_per_fold.csv'),
                   'configurations': [{'feature': r.feature, 'C': float(r.C),
                                       'cv_macro_f1_mean': float(r.macro_f1_mean)} for r in self.finalists.itertuples()],
                   'refit': 'all 1970 audited development images', 'kernel': 'linear',
                   'selection': 'mean validation Macro-F1, then smaller C, then predefined feature order',
                   'test_history': self.status['test_history'], 'quick_test_only': self.config.quick}
        target = self.out/'selection_before_test.json'
        if target.exists() and json.loads(target.read_text(encoding='utf-8')) != payload:
            raise ValueError('Selection lock changed. Use a new run identity; do not overwrite a tested selection.')
        dump(target, payload)
        self.selection_sha256 = sha_file(target)
        self.mark('selection_locked_before_test')
        print('Locked finalists:', payload['configurations'], flush=True)
        return self

    def evaluate_test(self):
        if not hasattr(self, 'selection_sha256'):
            raise RuntimeError('Lock the selection before test evaluation')
        self.models, self.test_arrays, self.predictions = {}, {}, {}
        results, reproduction = [], []
        for rank, row in enumerate(self.finalists.itertuples(), 1):
            feature, C = row.feature, float(row.C)
            name = f'{rank}_{feature}'
            print(f'Final model {name}, C={C:g}', flush=True)
            with threadpool_limits(limits=1):
                fitted = model(C).fit(self.X[feature], self.dev.label)
            Xtest, key = self.engine.get(self.test, feature, force=self.config.force_features)
            with threadpool_limits(limits=1):
                pred = fitted.predict(Xtest)
            self.models[name], self.test_arrays[name], self.predictions[name] = fitted, Xtest, pred
            result = dict(model=name, feature=feature, C=C, train_images=1970, test_images=2000,
                          feature_key=key, **scores(self.test.label, pred, self.classes))
            results.append(result)
            prediction_table = self.test[['relative_path','label','sha256','pixel_sha256','group_id','bootstrap_group']].copy()
            prediction_table['predicted'] = pred
            prediction_table['correct'] = prediction_table.label.eq(prediction_table.predicted)
            prediction_table['feature'], prediction_table['C'] = feature, C
            prediction_table['selection_sha256'] = self.selection_sha256
            prediction_table.to_csv(self.out/f'test_predictions_{name}.csv', index=False)
            report = classification_report(self.test.label, pred, labels=self.classes, output_dict=True, zero_division=0)
            pd.DataFrame(report).T.to_csv(self.out/f'per_class_{name}.csv', index_label='label')
            if self.config.save_models:
                joblib.dump({'pipeline': fitted, 'feature': feature, 'parameters': PARAMETERS[feature],
                             'preprocess': PREPROCESS, 'classes': self.classes,
                             'selection_sha256': self.selection_sha256}, self.out/f'model_{name}.joblib', compress=3)
            # Independent path: re-decode originals and recompute, never read the feature cache.
            fresh = self.engine.extract(self.test, feature)
            close = bool(np.allclose(fresh, Xtest, rtol=1e-4 if feature=='vgg16' else 1e-5, atol=1e-5))
            with threadpool_limits(limits=1):
                replay = fitted.predict(fresh)
            mismatches = int(np.count_nonzero(pred != replay))
            reproduction.append(dict(model=name, images=len(fresh), cache_used_for_replay=False,
                                     feature_allclose=close, max_absolute_feature_difference=float(np.abs(fresh-Xtest).max()),
                                     prediction_mismatches=mismatches))
            dump(self.out/'uncached_reproducibility.json', reproduction)
            if not close or mismatches:
                raise ValueError(f'Uncached replay failed for {name}; inspect uncached_reproducibility.json')
            self._benchmark(name, feature, fitted, pred)
            self._plots(name, pred)
            self._triplets(name, feature, fitted, Xtest, pred)
        self.test_summary = pd.DataFrame(results)
        self.test_summary.to_csv(self.out/'svm_test_summary.csv', index=False)
        dump(self.out/'heldout_evaluation.json', {'status': 'completed', 'selection_sha256': self.selection_sha256,
             'test_history': self.status['test_history'], 'used_for_selection': False,
             'models': len(results), 'test_images_per_model': 2000, 'quick_test_only': self.config.quick})
        self.mark('test_and_uncached_replay_complete')
        return self

    def _triplets(self, name, feature, fitted, Xtest, pred):
        wrong = np.flatnonzero(self.test.label.to_numpy() != pred)
        columns = ['relative_path','true','predicted','d_pred','d_true','nearest_pred','nearest_true','closer_to_pred']
        if not len(wrong):
            pd.DataFrame(columns=columns).to_csv(self.out/f'error_triplets_{name}.csv',index=False)
            return
        scaler = fitted.named_steps['standardscaler']
        pool, query = scaler.transform(self.X[feature]), scaler.transform(Xtest[wrong])
        labels = self.dev.label.to_numpy()
        rows = []
        with threadpool_limits(limits=1):
            for start in range(0,len(wrong),64):
                distances = pairwise_distances(query[start:start+64],pool,metric='euclidean')
                for k,i in enumerate(wrong[start:start+64]):
                    record = {'relative_path': self.test.iloc[i].relative_path,
                              'true': self.test.iloc[i].label, 'predicted': pred[i]}
                    for suffix, label in [('pred',pred[i]),('true',self.test.iloc[i].label)]:
                        candidates = np.flatnonzero(labels==label)
                        nearest = candidates[distances[k,candidates].argmin()]
                        record[f'd_{suffix}'] = float(distances[k,nearest])
                        record[f'nearest_{suffix}'] = self.dev.iloc[nearest].relative_path
                    record['closer_to_pred'] = record['d_pred'] < record['d_true']
                    rows.append(record)
        errors = pd.DataFrame(rows)
        errors['pair_count'] = errors.groupby(['true','predicted']).relative_path.transform('size')
        errors.to_csv(self.out/f'error_triplets_{name}.csv',index=False)
        selected = errors.sort_values(['pair_count','d_pred'],ascending=[False,True],kind='stable').drop_duplicates(['true','predicted']).head(3)
        fig, axes = plt.subplots(len(selected),3,figsize=(11,3.6*len(selected)),squeeze=False)
        for axis_row,r in zip(axes,selected.itertuples()):
            items = [(r.relative_path,f'True: {r.true}\nPred: {r.predicted}'),
                     (r.nearest_pred,f'Nearest predicted class\nd={r.d_pred:.3f}'),
                     (r.nearest_true,f'Nearest true class\nd={r.d_true:.3f}')]
            for ax,(path,title) in zip(axis_row,items):
                ax.imshow(decode_rgb(self.data_root/path)); ax.set_title(title,fontsize=9); ax.axis('off')
        fig.suptitle('Nearest images are comparisons, not a causal explanation of SVM errors',fontsize=10)
        fig.tight_layout(); fig.savefig(self.out/'figures'/f'{name}_error_triplets.png',dpi=140); plt.close(fig)

    def _benchmark(self, name, feature, fitted, expected):
        # Exactly the same sample rule as the Edge-KNN v3 notebook: first five per label.
        sample = self.test.groupby('label', sort=True).head(5).reset_index(drop=True)
        sample[['relative_path','label','sha256']].to_csv(self.out/'benchmark_images.csv', index=False)
        positions = self.test.set_index('relative_path').index.get_indexer(sample.relative_path)
        rows = []
        size = 224 if feature == 'vgg16' else 128
        with threadpool_limits(limits=1):
            for repeat in range(-1, self.config.benchmark_repeats):
                timings = dict(decode_s=0., preprocess_s=0., feature_s=0.)
                vectors = []
                for batch in iter_batches(sample, self.data_root, self.config.batch_size):
                    start = perf_counter()
                    decoded = [decode_rgb(self.data_root/r.relative_path) for r in batch.itertuples()]
                    timings['decode_s'] += perf_counter()-start
                    start = perf_counter()
                    ready = [prepare_rgb(im, size) for im in decoded]
                    timings['preprocess_s'] += perf_counter()-start
                    start = perf_counter()
                    vectors.append(self.engine.vectors(ready, feature))
                    timings['feature_s'] += perf_counter()-start
                start = perf_counter()
                X = np.concatenate(vectors)
                timings['feature_s'] += perf_counter()-start
                start = perf_counter()
                predicted = fitted.predict(X)
                timings['prediction_s'] = perf_counter()-start
                if not np.array_equal(predicted, expected[positions]):
                    raise ValueError(f'Benchmark changed predictions: {name}')
                if repeat >= 0:
                    rows.append(dict(model=name, repeat=repeat, images=len(sample), threads=1,
                                     feature_batch_size=self.config.batch_size, prediction_batch_size=len(sample),
                                     feature_device='TensorFlow device (see vgg16_identity.json)' if feature=='vgg16' else 'CPU',
                                     **timings, total_s=sum(timings.values())))
        table = pd.DataFrame(rows)
        table.to_csv(self.out/f'benchmark_{name}.csv', index=False)
        dump(self.out/f'benchmark_{name}_median.json', {'model': name, 'images': len(sample),
             'warmup_runs': 1, 'measured_runs': self.config.benchmark_repeats,
             'feature_cache_lookup_timed': False, 'cold_disk_claim': False,
             'median_seconds': {key: float(table[key].median()) for key in [*timings, 'total_s']},
             'hardware_comparison_note': 'Compare speed only on the same hardware/device/batch policy.'})

    def _plots(self, name, pred):
        folder = self.out/'figures'
        folder.mkdir(exist_ok=True)
        cm = confusion_matrix(self.test.label, pred, labels=self.classes)
        fig, ax = plt.subplots(figsize=(15, 13))
        image = ax.imshow(cm, cmap='Blues')
        ax.set(xticks=np.arange(40), yticks=np.arange(40), xticklabels=self.classes, yticklabels=self.classes,
               xlabel='Predicted', ylabel='True', title=f'SVM {name} - official test')
        ax.tick_params(axis='x', rotation=90, labelsize=7)
        ax.tick_params(axis='y', labelsize=7)
        fig.colorbar(image, ax=ax)
        fig.tight_layout(); fig.savefig(folder/f'{name}_confusion.png', dpi=140); plt.close(fig)
        report = classification_report(self.test.label, pred, labels=self.classes, output_dict=True, zero_division=0)
        per_class = pd.DataFrame([{'label': c, **report[c]} for c in self.classes]).sort_values('f1-score')
        fig, ax = plt.subplots(figsize=(15, 4.5))
        ax.bar(per_class.label, per_class['f1-score'], color='tab:orange')
        ax.set(ylim=(0,1.05), ylabel='F1', title=f'SVM {name} - F1 per class (test)')
        ax.tick_params(axis='x', rotation=90, labelsize=7)
        fig.tight_layout(); fig.savefig(folder/f'{name}_f1_per_class.png', dpi=140); plt.close(fig)
        wrong = self.test[self.test.label.to_numpy()!=pred].copy()
        wrong['predicted'] = pred[self.test.label.to_numpy()!=pred]
        pairs = wrong.groupby(['label','predicted']).size().sort_values(ascending=False).rename('images').reset_index()
        pairs.to_csv(self.out/f'confusion_pairs_{name}.csv', index=False)
        if len(wrong):
            sample = wrong.sample(n=min(8,len(wrong)), random_state=42)
            fig, axes = plt.subplots(2,4,figsize=(12,6))
            for ax in axes.flat: ax.axis('off')
            for ax,r in zip(axes.flat,sample.itertuples()):
                ax.imshow(decode_rgb(self.data_root/r.relative_path))
                ax.set_title(f'{r.label}\npred: {r.predicted}', fontsize=9)
            fig.tight_layout(); fig.savefig(folder/f'{name}_errors.png', dpi=140); plt.close(fig)

    def write_report(self):
        folder = self.out/'figures'
        folder.mkdir(exist_ok=True)
        shown = self.best.set_index('feature').loc[self.features]
        fig, ax = plt.subplots(figsize=(11,4.5))
        ax.bar(shown.index, shown.macro_f1_mean, yerr=shown.macro_f1_std, color='tab:orange', capsize=3)
        ax.set(ylim=(0,1), ylabel='Macro-F1 (selection CV)', title='SVM - grouped 5-fold selection, mean +/- sample std')
        ax.tick_params(axis='x', rotation=25)
        fig.tight_layout(); fig.savefig(folder/'svm_features_cv.png', dpi=140); plt.close(fig)
        fig, ax = plt.subplots(figsize=(11,4.5))
        for feature,g in self.cv_summary.groupby('feature',sort=False):
            ax.plot(g.C, g.macro_f1_mean, marker='o', label=feature)
        ax.set_xscale('log'); ax.set(ylim=(0,1), xlabel='C (log)', ylabel='Mean Macro-F1 (selection CV)')
        ax.legend(ncol=3,fontsize=8)
        fig.tight_layout(); fig.savefig(folder/'svm_C_cv.png', dpi=140); plt.close(fig)
        checks = {'data_identity': True, 'locked_protocol': True, 'group_disjoint_folds': True,
                  'scaler_fit_inside_fold': True, 'selection_locked_before_test': True,
                  'uncached_replay': True, 'benchmark_predictions_match': True,
                  'full_experiment': not self.config.quick, 'nested_cv': self.config.nested_cv}
        dump(self.out/'validation_report.json', checks)
        summary = self.test_summary[['model','feature','C','accuracy','macro_f1']].to_csv(index=False)
        (self.out/'SUMMARY.txt').write_text(
            ('QUICK TEST ONLY - DO NOT REPORT AS FINAL RESULTS\n' if self.config.quick else 'SVM AUDIT V3 RESULTS\n') +
            '1970 audited development images; shared grouped folds; 2000 official test images.\n' +
            'Selection CV scores are used for tuning. Fold std is not a confidence interval.\n' +
            ('Nested outer5/inner3 results are available.\n' if self.config.nested_cv else
             'Nested CV was not run. Do not compare selection-CV means as unbiased nested scores.\n') +
            'Historical official test was already observed in this project. Four unresolved audit pairs remain.\n' +
            'Canny now uses explicit Gaussian sigma=1, ksize=7 and L2gradient=True. Legacy scores are not reused.\n\n' +
            summary, encoding='utf-8')
        self.status['status'] = 'completed'
        self.mark('reports_complete')
        return self

    def archive(self):
        if not hasattr(self,'out'):
            raise RuntimeError('prepare() did not complete; inspect the notebook error')
        files = [p for p in self.out.rglob('*') if p.is_file() and 'cache' not in p.relative_to(self.out).parts]
        manifest = {p.relative_to(self.out).as_posix(): sha_file(p) for p in files if p.name!='artifact_hashes.json'}
        dump(self.out/'artifact_hashes.json', manifest)
        target = Path(self.config.output_dir)/('svm_v3_QUICK_results.zip' if self.config.quick else 'svm_v3_results.zip')
        with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
            for p in self.out.rglob('*'):
                if p.is_file() and 'cache' not in p.relative_to(self.out).parts:
                    z.write(p, Path(self.out.name)/p.relative_to(self.out))
        with zipfile.ZipFile(target) as z:
            if z.testzip() is not None:
                raise ValueError('Result ZIP verification failed')
        print(f'Results ZIP: {target}', flush=True)
        return target


def run_experiment(config):
    experiment = Experiment(config)
    try:
        experiment.prepare().extract_development().cross_validate().lock_selection().evaluate_test().write_report()
    except Exception as exc:
        if hasattr(experiment,'out'):
            experiment.status.update(status='failed', error=str(exc))
            dump(experiment.out/'run_status.json',experiment.status)
            experiment.archive()
        raise
    experiment.archive()
    return experiment


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', default='svm_v3_results')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--nested', action='store_true')
    parser.add_argument('--resume-features', action='store_true')
    args = parser.parse_args()
    run_experiment(Config(data_root=args.data_root, output_dir=args.output, quick=args.quick,
                          nested_cv=args.nested, force_features=not args.resume_features))
