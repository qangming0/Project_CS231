import json

import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score

from car_logo import edge_joint as joint
from car_logo import edge_v3 as edge


def sample_frame():
    return pd.DataFrame([
        dict(relative_path=f'{label}/{i}', label=label,
             group_id=f'{label}/{i // 2}', source_split='train')
        for label in ['A', 'B', 'C'] for i in range(30)
    ])


def test_joint_grid_against_independent_sklearn_search(monkeypatch, tmp_path):
    """Kiểm tra toàn tích Descartes, mọi điểm số và cấu hình thắng bằng sklearn trực tiếp."""
    frame = sample_frame()
    split = edge.folds(frame, 3)
    monkeypatch.setattr(joint, 'JOINT_K', (1, 3, 5))
    monkeypatch.setattr(joint, 'K_VALUES', (1, 3, 5))
    monkeypatch.setattr(joint, 'DETECTORS', ('sobel', 'log'))
    monkeypatch.setattr(edge, 'SIGMAS', (.5, 1.))
    rng = np.random.default_rng(19)
    matrices = {}

    def features(rows, cfg, out, manifest_sha):
        key = edge.canonical(cfg)
        if key not in matrices:
            matrices[key] = rng.normal(size=(len(frame), 7)).astype(np.float32)
        return matrices[key], key, False

    monkeypatch.setattr(joint, 'feature_matrix', features)
    table, summary, choices, sequential = joint.joint_grid(frame, split, tmp_path, 'sha', 'final')
    assert len(summary) == 3 * (1 + 2) * 3 * 2
    assert len(table) == len(summary) * len(split)
    # Mỗi cấu hình phải xuất hiện đủ ba fold, kể cả padding/σ không thắng ở K=3.
    assert table.groupby(['padding', 'detector', 'parameters', 'k', 'weights']).size().eq(3).all()
    for row in table.itertuples():
        train, val = split[row.fold]
        X = matrices[row.feature_key]
        pred = KNeighborsClassifier(n_neighbors=row.k, weights=row.weights,
                                     metric='euclidean', algorithm='brute').fit(
                                         X[train], frame.iloc[train].label).predict(X[val])
        assert row.macro_f1 == pytest.approx(f1_score(frame.iloc[val].label, pred, average='macro'))
    best = summary.iloc[0]
    assert choices[0]['config'] == json.loads(best.configuration)
    assert choices[0]['macro_f1_mean'] >= sequential[0]['macro_f1_mean']


def test_distance_query_reused_for_all_k_and_weights(monkeypatch):
    """Chỉ gọi kneighbors một lần/fold, không lặp lại khoảng cách cho từng K/weights."""
    frame = sample_frame()
    split = edge.folds(frame, 3)
    X = np.random.default_rng(42).normal(size=(len(frame), 5)).astype(np.float32)
    original = KNeighborsClassifier.kneighbors
    queries = []

    def counted(model, *args, **kwargs):
        queries.append(model.n_neighbors)
        return original(model, *args, **kwargs)

    monkeypatch.setattr(KNeighborsClassifier, 'kneighbors', counted)
    table, _ = edge.evaluate_cv(frame, X, split, (1, 3, 5), ('uniform', 'distance'))
    assert queries == [5] * 3
    assert len(table) == 3 * 3 * 2


def test_nested_selection_uses_only_outer_train(monkeypatch, tmp_path):
    """Kiểm tra phạm vi frame/split truyền vào selector và hai quy trình dùng cùng outer fold."""
    frame = sample_frame()
    outer = edge.folds(frame, 5)
    # Production reuses the saved protocol folds; prepare the same inputs here.
    edge.save_folds(frame, outer, tmp_path, 'outer_folds.csv')
    for fold, (train, _) in enumerate(outer):
        inner_frame = frame.iloc[train].reset_index(drop=True)
        edge.save_folds(inner_frame, edge.folds(inner_frame, 3), tmp_path,
                        f'inner_folds_{fold}.csv')
    X = np.random.default_rng(42).normal(size=(len(frame), 4)).astype(np.float32)
    calls = []

    def selector(inner_frame, inner, out, manifest_sha, tag, feature_frame, indices):
        fold = len(calls)
        train, val = outer[fold]
        assert np.array_equal(indices, train)
        assert inner_frame.relative_path.tolist() == frame.iloc[train].relative_path.tolist()
        assert not set(inner_frame.group_id) & set(frame.iloc[val].group_id)
        assert len(inner) == 3
        for a, b in inner:
            assert not set(inner_frame.iloc[a].group_id) & set(inner_frame.iloc[b].group_id)
        calls.append(tag)
        choice = [dict(config=dict(edge.config('sobel'), k=1, weights='uniform'))]
        return None, None, choice, choice

    monkeypatch.setattr(joint, 'joint_grid', selector)
    monkeypatch.setattr(joint, 'feature_matrix', lambda *args: (X, 'key', True))
    results, summary, deltas = joint.nested_comparison(frame, tmp_path, 'sha')
    assert len(calls) == 5 and len(results) == 10
    assert set(summary.index) == {'joint', 'sequential'}
    assert (deltas == 0).all().all()
    oof = pd.read_csv(tmp_path / 'nested_oof_predictions.csv')
    assert oof.groupby('method').size().eq(len(frame)).all()


def test_finalist_ties_are_deterministic():
    rows = [dict(configuration=edge.canonical(dict(edge.config(d, p), k=3, weights=w)),
                 macro_f1_mean=.5, accuracy_mean=.5)
            for d in ('sobel', 'log') for p in ('P2', 'P0') for w in ('uniform', 'distance')]
    table = pd.DataFrame(rows)
    expected = joint.finalists(table)
    assert joint.finalists(table.sample(frac=1, random_state=42)) == expected
