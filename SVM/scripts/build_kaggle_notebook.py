"""Build a readable notebook with executable source shown in each section."""
from pathlib import Path
import base64
import hashlib
import io
import json
import lzma
import zipfile

def build(root=None):
    SOURCE = Path(root) if root else Path(__file__).resolve().parents[1]
    TARGET = SOURCE / '2_SVM.ipynb'
    cells = []


    def md(text):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.strip().splitlines(keepends=True)})


    def code(text, hidden=False):
        cells.append({'cell_type': 'code', 'metadata': {'jupyter': {'source_hidden': True}} if hidden else {},
                      'source': text.splitlines(keepends=True), 'execution_count': None, 'outputs': []})


    def write_code(filename, source, append=False):
        flag = ' -a' if append else ''
        code(f'%%writefile{flag} "{{CODE_ROOT}}/{filename}"\n' + source)


    md('''
# SVM — Phân loại logo xe

LoG, HOG và HSV; L2, SVM tuyến tính. **1.970 development · 2.000 test · 40 hãng.**
Code từng bước nằm ngay trong notebook; các ô `writefile` ghi code đó thành module để chạy.
Kaggle: thêm VLR-40, chọn CPU và **Run All**.
''')
    md('## 1. Thư viện và cấu hình')
    requirements = (SOURCE / 'requirements.txt').read_text(encoding='utf-8')
    code('''import base64
import hashlib
import importlib.util
import io
import json
import lzma
import os
import sys
import zipfile
from pathlib import Path

WORK_ROOT = Path('/kaggle/working') if Path('/kaggle').exists() else Path.cwd()
CODE_ROOT = WORK_ROOT / 'cs231_svm_inline_code'
CODE_ROOT.mkdir(parents=True, exist_ok=True)
''' + f"(CODE_ROOT / 'requirements.txt').write_text({requirements!r}, encoding='utf-8')\n" + '''
needed = ['numpy', 'pandas', 'scipy', 'PIL', 'cv2', 'skimage', 'sklearn',
          'matplotlib', 'joblib', 'threadpoolctl']
missing = [name for name in needed if importlib.util.find_spec(name) is None]
if missing:
    raise RuntimeError(f'Thiếu {missing}. Chạy: %pip install -r "{CODE_ROOT / "requirements.txt"}"')

import cv2
import numpy as np
import pandas as pd
from IPython.display import display, FileLink, Image

DATA_ROOT = None          # Thư mục chứa train/ và test/; None để tự tìm.
QUICK_TEST = False
RUN_NESTED_CV = False
FORCE_REEXTRACT = True
N_JOBS = 2
SAVE_MODELS = False
OUTPUT_DIR = str(WORK_ROOT / 'svm_log_hog_hsv_results')
''')
    md('''
## 2. Manifest và fold

Ô này chỉ chứa metadata dữ liệu đã nén; không chứa code của mô hình.
''')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_STORED) as z:
        for p in sorted((SOURCE / 'protocol').iterdir()):
            if p.is_file():
                z.writestr(zipfile.ZipInfo('protocol/' + p.name, (2026, 12, 3, 0, 0, 0)), p.read_bytes())
    data_payload = lzma.compress(buffer.getvalue(), format=lzma.FORMAT_XZ, check=lzma.CHECK_SHA256, preset=6)
    checksum = hashlib.sha256(data_payload).hexdigest()
    code('PROTOCOL_DATA = """' + base64.b64encode(data_payload).decode() + '"""\n' + f'''
protocol_bytes = base64.b64decode(PROTOCOL_DATA)
if hashlib.sha256(protocol_bytes).hexdigest() != '{checksum}':
    raise RuntimeError('Protocol checksum mismatch')
with zipfile.ZipFile(io.BytesIO(lzma.decompress(protocol_bytes))) as archive:
    for member in archive.infolist():
        if not (CODE_ROOT / member.filename).resolve().is_relative_to(CODE_ROOT.resolve()):
            raise RuntimeError('Unsafe protocol filename')
    archive.extractall(CODE_ROOT)
''', hidden=True)

    features = (SOURCE / 'shared_features.py').read_text(encoding='utf-8')
    f_points = [0, features.index('def log_feature('), features.index('def hog_feature('),
                features.index('def hsv_feature('), features.index('FEATURE_EXTRACTORS =')]
    f_chunks = [features[a:b] for a, b in zip(f_points, f_points[1:] + [len(features)])]
    md('''
## 3. Tiền xử lý ảnh

Đọc RGB, resize giữ tỉ lệ, đệm replicate và chuẩn hóa L2.
''')
    write_code('shared_features.py', f_chunks[0])
    md('''
## 4. LoG Projection — 256 chiều

LoG σ=1 trên vùng ảnh thật → đệm 0 edge map (P2) → tổng hàng/cột → L2.
''')
    write_code('shared_features.py', f_chunks[1], append=True)
    md('''
## 5. HOG — 8.100 chiều

9 hướng, cell 8×8, block 2×2, L2-Hys; sau cùng L2 toàn vector.
''')
    write_code('shared_features.py', f_chunks[2], append=True)
    md('''
## 6. HSV Histogram — 512 chiều

Histogram chung H/S/V 8×8×8; H=[0,180), S/V=[0,256), chuẩn hóa L2.
''')
    write_code('shared_features.py', f_chunks[3], append=True)
    md('''
## 7. Trích đặc trưng từng ảnh

Gọi hàm tương ứng và kiểm tra cache theo checksum.
''')
    write_code('shared_features.py', f_chunks[4], append=True)
    md('''
## 8. Kiểm tra dữ liệu và group folds

Xác minh ảnh, nhãn, group ID; giữ nguyên fold đã khóa.
''')
    protocol = (SOURCE / 'svm_protocol.py').read_text(encoding='utf-8')
    write_code('svm_protocol.py', protocol)

    runner = (SOURCE / 'svm_run.py').read_text(encoding='utf-8')
    r_points = [0, runner.index('class Experiment:'), runner.index('    def _search('),
                runner.index('    def _nested('), runner.index('    def lock_selection('),
                runner.index('    def evaluate_test('), runner.index('    def write_report('),
                runner.index('def run_experiment(')]
    r_chunks = [runner[a:b] for a, b in zip(r_points, r_points[1:] + [len(runner)])]
    headings = [
        '## 9. SVM tuyến tính và độ đo\n\nC ∈ {0.0001, 0.001, 0.01, 0.1, 1, 10, 100}.',
        '## 10. Chuẩn bị thí nghiệm\n\nNạp dữ liệu, môi trường và ma trận đặc trưng.',
        '## 11. Cross-validation và chọn C\n\n105 lượt fit; chọn C riêng theo Macro-F1, hòa điểm ưu tiên C nhỏ.',
        '## 12. Nested CV — tùy chọn\n\nOuter 5, inner 3; mặc định tắt.',
        '## 13. Chốt cấu hình\n\nLưu C đã chọn trước khi đánh giá test.',
        '## 14. Huấn luyện lại và đánh giá test\n\nXuất dự đoán, metrics và kiểm tra lại đặc trưng từ ảnh gốc.',
        '## 15. Biểu đồ, phân tích lỗi và lưu kết quả',
        '## 16. Hàm chạy thí nghiệm',
    ]
    for i, (heading, chunk) in enumerate(zip(headings, r_chunks)):
        md(heading)
        write_code('svm_run.py', chunk, append=i > 0)

    md('## 17. Chạy lần lượt các bước')
    code('''if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
for name in ['svm_run', 'svm_protocol', 'shared_features']:
    sys.modules.pop(name, None)

from svm_run import Config, Experiment, dump
from shared_features import log_feature, hog_feature, hsv_feature

if DATA_ROOT is None and not Path('/kaggle').exists():
    for candidate in [Path.cwd() / 'Data/VLR-40', Path.cwd() / 'Doan/Data/VLR-40']:
        if (candidate / 'train').is_dir() and (candidate / 'test').is_dir():
            DATA_ROOT = str(candidate.resolve())
            break

config = Config(data_root=DATA_ROOT, protocol_dir=str(CODE_ROOT / 'protocol'),
                output_dir=OUTPUT_DIR, quick=QUICK_TEST, nested_cv=RUN_NESTED_CV,
                force_features=FORCE_REEXTRACT, n_jobs=N_JOBS, save_models=SAVE_MODELS)
experiment = Experiment(config)

def run_step(method):
    try:
        return method()
    except Exception as exc:
        if hasattr(experiment, 'out'):
            experiment.status.update(status='failed', error=str(exc))
            dump(experiment.out / 'run_status.json', experiment.status)
            experiment.archive()
        raise
''')
    code('''_ = run_step(experiment.prepare)
display(pd.read_csv(experiment.out / 'fold_verification.csv'))
''')
    code('''_ = run_step(experiment.extract_development)
display({name: values.shape for name, values in experiment.X.items()})
''')
    code('''_ = run_step(experiment.cross_validate)
display(experiment.best[['feature', 'params', 'macro_f1_mean', 'macro_f1_std']].round(4))
''')
    code('''_ = run_step(experiment.lock_selection)
display(experiment.finalists[['feature', 'params']])
''')
    code('''_ = run_step(experiment.evaluate_test)
display(experiment.test_summary[['model', 'params', 'accuracy', 'macro_f1', 'correct']].round(4))
''')
    code('''_ = run_step(experiment.write_report)
display(Image(filename=str(experiment.out / 'figures/svm_features_cv.png')))
display(Image(filename=str(experiment.out / 'figures/svm_test.png')))
''')
    code('''zip_path = experiment.archive()
display(FileLink(str(zip_path)))
print('Kaggle Output:', zip_path.name)
''')

    for i, cell in enumerate(cells):
        cell['id'] = f'svm-visible-{i:02d}'

    assembled = {}
    for cell in cells:
        text = ''.join(cell['source'])
        if cell['cell_type'] == 'code' and text.startswith('%%writefile'):
            header, body = text.split('\n', 1)
            filename = header.rsplit('/', 1)[-1].rstrip('"')
            assembled[filename] = assembled.get(filename, '') + body
    for filename, source in assembled.items():
        assert source == (SOURCE / filename).read_text(encoding='utf-8'), filename

    notebook = {'cells': cells, 'nbformat': 4, 'nbformat_minor': 5, 'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.11'},
        'svm_log_hog_hsv': {'notebook_layout': 'visible-source-v1', 'executed': False,
                           'feature_names': ['log', 'hog', 'hsv'], 'classifiers': ['svm'],
                           'protocol_encoding': 'base64+xz+zip', 'protocol_sha256': checksum,
                           'code_hidden_in_payload': False}}}
    content = json.dumps(notebook, ensure_ascii=False, indent=1) + '\n'
    assert len(content.encode('utf-8')) < 1_000_000
    assert sum(len(''.join(c['source']).encode('utf-8')) for c in cells if c['cell_type'] == 'code') < 1_000_000
    TARGET.write_text(content, encoding='utf-8', newline='\n')
    print('Notebook:', TARGET)
    print('Cells:', len(cells), '| notebook bytes:', len(content.encode('utf-8')))
    print('Visible modules:', ', '.join(assembled), '| protocol-only payload:', len(data_payload), 'bytes')

if __name__ == '__main__':
    build()
