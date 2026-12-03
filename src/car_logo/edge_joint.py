"""Joint Grid Search và đối chứng tuần tự trên cùng Group CV của Edge-KNN."""
import json

import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

from .edge_v3 import (DETECTORS, K_VALUES, WEIGHTS, aggregate, canonical, config,
                      load_folds, evaluate_cv, feature_matrix, folds, param_grid, save_folds, scores)
from .edge_v3_audit import write_locked

PADDINGS = ('P0', 'P1', 'P2')
JOINT_K = (*K_VALUES, 61, 81)


def finalists(summary):
    """Lấy một cấu hình mỗi detector; hòa điểm theo chuỗi cấu hình chuẩn hóa."""
    ranked = summary.sort_values(['macro_f1_mean', 'accuracy_mean', 'configuration'],
                                 ascending=[False, False, True])
    chosen = []
    seen = set()
    for row in ranked.itertuples():
        cfg = json.loads(row.configuration)
        if cfg['detector'] not in seen:
            chosen.append(dict(config=cfg, macro_f1_mean=row.macro_f1_mean,
                               accuracy_mean=row.accuracy_mean))
            seen.add(cfg['detector'])
    return chosen


def sequential_from_grid(table):
    """Tái dựng đúng thứ tự và quy tắc K mở rộng của cách chọn cũ, chỉ dùng điểm CV."""
    references = []
    for detector in DETECTORS:
        default = canonical(config(detector)['params'])
        references.append(table[table.detector.eq(detector) & table.parameters.eq(default)
                                & table.k.eq(3) & table.weights.eq('uniform')])
    padding_scores = pd.concat(references).groupby('padding')[['macro_f1', 'accuracy']].mean().reset_index()
    padding = padding_scores.sort_values(['macro_f1', 'accuracy', 'padding'],
                                         ascending=[False, False, True]).iloc[0].padding
    selected = []
    for detector in DETECTORS:
        part = table[table.padding.eq(padding) & table.detector.eq(detector)]
        params = aggregate(part[part.k.eq(3) & part.weights.eq('uniform')], ['parameters']).iloc[0].parameters
        part = part[part.parameters.eq(params)]
        base = aggregate(part[part.k.isin(K_VALUES)], ['k', 'weights'])
        candidates = part if base.iloc[0].k == max(K_VALUES) else part[part.k.isin(K_VALUES)]
        best = aggregate(candidates, ['k', 'weights']).iloc[0]
        selected.append(candidates[candidates.k.eq(best.k) & candidates.weights.eq(best.weights)])
    return finalists(aggregate(pd.concat(selected), ['configuration']))


def joint_grid(frame, split, out, manifest_sha, tag, feature_frame=None, indices=None):
    """Duyệt toàn bộ tích Descartes; không khóa padding hay tham số ở K tham chiếu."""
    assert frame.source_split.eq('train').all()
    # Đặc trưng chỉ biến đổi từng ảnh. Có thể cache toàn development rồi cắt outer-train;
    # nhãn và vector outer-validation không tham gia bất kỳ phép chọn tham số nào.
    feature_frame = frame if feature_frame is None else feature_frame
    assert feature_frame.source_split.eq('train').all()
    if indices is not None:
        assert feature_frame.iloc[indices].relative_path.tolist() == frame.relative_path.tolist()
    rows = []
    for padding in PADDINGS:
        for detector in DETECTORS:
            for params in param_grid(detector):
                cfg = config(detector, padding, params)
                X, key, _ = feature_matrix(feature_frame, cfg, out, manifest_sha)
                if indices is not None:
                    X = X[indices]
                # evaluate_cv tìm láng giềng một lần/fold đến max K, dùng lại cho mọi K/weights.
                table, _ = evaluate_cv(frame, X, split, JOINT_K, WEIGHTS)
                table = table.assign(padding=padding, detector=detector,
                                     parameters=canonical(params), feature_key=key)
                table = table.assign(configuration=[canonical(dict(cfg, k=int(k), weights=w))
                                                     for k, w in zip(table.k, table.weights)])
                rows.append(table)
    table = pd.concat(rows, ignore_index=True)
    summary = aggregate(table, ['configuration'])
    expected = len(PADDINGS) * sum(len(param_grid(d)) for d in DETECTORS) * len(JOINT_K) * len(WEIGHTS)
    assert len(summary) == expected
    assert table.groupby('configuration').size().eq(len(split)).all()
    chosen = finalists(summary)
    sequential = sequential_from_grid(table)
    local = out / tag
    local.mkdir(parents=True, exist_ok=True)
    table.to_csv(local / 'grid_folds.csv', index=False)
    summary.to_csv(local / 'grid_summary.csv', index=False)
    for name, result in [('selected.json', chosen), ('sequential_selected.json', sequential)]:
        write_locked(local / name, (json.dumps(result, indent=2) + '\n').encode())
    return table, summary, chosen, sequential


def nested_comparison(dev, out, manifest_sha):
    """Chọn cả hai quy trình trong inner CV; outer chỉ dùng dự đoán và chấm điểm."""
    outer = load_folds(dev, out / 'outer_folds.csv')
    labels = sorted(dev.label.unique())
    results, oof = [], []
    for fold, (train, val) in enumerate(outer):
        inner_frame = dev.iloc[train].reset_index(drop=True)
        inner = load_folds(
            inner_frame,
            out / f'inner_folds_{fold}.csv'
        )
        _, _, joint, sequential = joint_grid(inner_frame, inner, out, manifest_sha,
                                             f'outer_{fold}_selection', dev, train)
        for method, choices in [('joint', joint), ('sequential', sequential)]:
            cfg = choices[0]['config']
            X = feature_matrix(dev, cfg, out, manifest_sha)[0]
            model = KNeighborsClassifier(n_neighbors=cfg['k'], weights=cfg['weights'],
                                         metric='euclidean', algorithm='brute', n_jobs=1)
            with threadpool_limits(limits=1):
                pred = model.fit(X[train], dev.iloc[train].label).predict(X[val])
            results.append(dict(method=method, outer_fold=fold, configuration=canonical(cfg),
                                **scores(dev.iloc[val].label, pred, labels)))
            oof.extend(dict(method=method, relative_path=dev.iloc[i].relative_path,
                            label=dev.iloc[i].label, predicted=p, outer_fold=fold)
                       for i, p in zip(val, pred))
    results, oof = pd.DataFrame(results), pd.DataFrame(oof)
    assert oof.groupby('method').size().eq(len(dev)).all()
    assert not oof.duplicated(['method', 'relative_path']).any()
    results.to_csv(out / 'nested_comparison.csv', index=False)
    oof.to_csv(out / 'nested_oof_predictions.csv', index=False)
    metrics = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']
    summary = results.groupby('method')[metrics].agg(['mean', 'std'])
    summary.to_csv(out / 'nested_summary.csv')
    paired = results.pivot(index='outer_fold', columns='method', values=metrics)
    deltas = paired.xs('joint', level=1, axis=1) - paired.xs('sequential', level=1, axis=1)
    deltas.to_csv(out / 'nested_paired_deltas.csv')
    return results, summary, deltas
