"""Integration checks for the demo notebook, frontend recovery and first-run data.

Run with local release data: python -m pytest tests/test_demo_compact.py -q
"""
import importlib.util
import io
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / 'CS231_Demo_Compact'


def launcher():
    spec = importlib.util.spec_from_file_location('demo_launcher', ROOT / 'demo.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_first_run_fills_missing_data_without_replacing_source(tmp_path, monkeypatch):
    demo = launcher()
    demo.ROOT = tmp_path
    demo.DATA_REQUIRED = ('models/example.joblib', 'protocol/manifest.csv')
    keep = tmp_path / 'data/protocol/manifest.csv'
    keep.parent.mkdir(parents=True)
    keep.write_text('preserve local data')
    source = tmp_path / 'frontend.py'
    source.write_text('preserve new code')
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('CS231_Demo_Compact/data/models/example.joblib', b'model')
        z.writestr('CS231_Demo_Compact/data/protocol/manifest.csv', b'old manifest')
        z.writestr('CS231_Demo_Compact/frontend.py', b'old code')
    raw = archive.getvalue()
    demo.DATA_SHA256 = demo.hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(demo.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(raw))
    demo.ensure_data()
    assert (tmp_path / 'data/models/example.joblib').read_bytes() == b'model'
    assert keep.read_text() == 'preserve local data'
    assert source.read_text() == 'preserve new code'
    monkeypatch.setattr(demo.urllib.request, 'urlopen', lambda *a, **k: pytest.fail('Downloaded on second launch'))
    demo.ensure_data()


def test_first_run_rejects_bad_checksum(tmp_path, monkeypatch):
    demo = launcher()
    demo.ROOT = tmp_path
    monkeypatch.setattr(demo.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(b'bad archive'))
    with pytest.raises(SystemExit, match='SHA-256'):
        demo.ensure_data()
    assert not (tmp_path / 'data').exists()


def test_first_run_rejects_archive_traversal(tmp_path, monkeypatch):
    demo = launcher()
    demo.ROOT = tmp_path
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('CS231_Demo_Compact/data/../outside.txt', b'bad')
    raw = archive.getvalue()
    demo.DATA_SHA256 = demo.hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(demo.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(raw))
    with pytest.raises(SystemExit, match='không hợp lệ'):
        demo.ensure_data()
    assert not (tmp_path / 'outside.txt').exists()


@pytest.fixture
def frontend():
    if not (ROOT / 'data/models/index.json').exists():
        pytest.skip('Run python demo.py once to download release data')
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    def make(injection=''):
        source = (ROOT / 'frontend.py').read_text()
        source = source.replace('ROOT = Path(__file__).resolve().parent', f'ROOT = Path({str(ROOT)!r})')
        if injection:
            source = source.replace('b = backend(source)', 'b = dict(backend(source))\n' + injection)
        app = AppTest.from_string(source, default_timeout=45).run()
        assert not app.exception, [e.message for e in app.exception]
        return app
    return make


def test_all_pages_and_svm_features(frontend):
    app = frontend()
    for name in ('Đặc trưng', 'Kết quả & lỗi', 'Thay tham số'):
        app.segmented_control[0].set_value(name).run()
        assert not app.exception
    app.radio[0].set_value('svm').run()
    for feature in ('log', 'hsv', 'hog'):
        next(x for x in app.selectbox if x.label == 'Đặc trưng SVM').set_value(feature).run()
        assert not app.exception
        expected = 100.0 if feature == 'hsv' else 10.0
        assert next(x for x in app.number_input if x.label.startswith('C ·')).value == expected


def test_parameter_forms_run_comparisons(frontend):
    app = frontend()
    app.segmented_control[0].set_value('Thay tham số').run()
    next(x for x in app.number_input if x.label.startswith('K ·')).set_value(3)
    app.button[0].click().run()
    assert not app.exception
    assert len(app.metric) == 2
    app.radio[0].set_value('svm').run()
    next(x for x in app.number_input if x.label.startswith('C ·')).set_value(0.1)
    app.button[0].click().run()
    assert not app.exception
    assert len(app.metric) == 2


def test_one_model_runtime_error_preserves_other_results(frontend):
    app = frontend('''
_actual_predict = b['predict_live']
def _missing_runtime(key, image):
    if key == 'edge_rgb':
        raise ImportError('simulated missing runtime')
    return _actual_predict(key, image)
b['predict_live'] = _missing_runtime
''')
    rendered = '\n'.join(x.value for x in app.markdown)
    assert 'simulated missing runtime' in rendered
    assert 'HOG + SVM' in rendered and 'Trực tiếp' in rendered
    assert 'Dự đoán đã lưu' in rendered


def test_optional_gradcam_failure_is_controlled(frontend):
    app = frontend('''
_actual_status = b['model_status']
_actual_predict = b['predict_live']
def _status(key):
    return (True, 'test-only model stub') if key == 'resnet' else _actual_status(key)
def _predict(key, image):
    if key == 'resnet':
        return dict(predicted='Toyota', seconds=0.001, neighbors=None,
                    scores=b['pd'].DataFrame({'label':['Toyota'],'score':[1.0]}), kind='TEST STUB')
    return _actual_predict(key, image)
def _broken_gradcam(*args):
    raise RuntimeError('simulated gradient failure')
b.update(model_status=_status, predict_live=_predict, gradcam=_broken_gradcam)
''')
    next(x for x in app.selectbox if x.label == 'Xem chi tiết').set_value('resnet').run()
    next(x for x in app.button if x.label == 'Tính Grad-CAM').click().run()
    assert not app.exception
    assert any('simulated gradient failure' in x.value for x in app.warning)
