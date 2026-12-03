"""Start Car Logo Lab with: python demo.py"""
import hashlib
import importlib.metadata as metadata
import os
from pathlib import Path
import socket
import subprocess
import sys
import venv
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent


# The Git branch contains source only. Download exactly the matching release data
# on first launch; never replace source code or already present local files.
DATA_URL = 'https://github.com/qangming0/Project_CS231/releases/download/car-logo-lab-v1.1/CS231_Demo_Compact.zip'
DATA_SHA256 = 'da1e65a09c5365f2c616a3eb489ab95d65168eeb838cb8aaacadd3f30dd509cd'
DATA_REQUIRED = (
    'protocol/split_manifest.csv', 'protocol/final_cv_folds.csv',
    'models/index.json', 'models/edge_gray.joblib', 'models/edge_rgb.joblib',
    'models/log_svm.joblib', 'models/hog_svm.joblib', 'models/hsv_svm.joblib',
    'models/cnn_registry.json', 'results/official_metrics.csv',
    'results/recorded_predictions.csv', 'results/ablation.csv',
    'web100/manifest.csv', 'web100/predictions.csv', 'web100/summary.csv',
    'web100/contact_sheet.jpg', 'VLR-40/train', 'VLR-40/test', 'web100/images',
)


def ensure_data():
    if all((ROOT / 'data' / name).exists() for name in DATA_REQUIRED):
        return
    print('Đang tải dữ liệu/model demo v1.1 (~200 MB), chỉ cần ở lần đầu…', flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix='car-logo-data-') as folder:
            archive = Path(folder) / 'demo.zip'
            request = urllib.request.Request(DATA_URL, headers={'User-Agent': 'CarLogoLab/1.1'})
            with urllib.request.urlopen(request, timeout=60) as response, archive.open('wb') as target:
                while chunk := response.read(1024 * 1024):
                    target.write(chunk)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != DATA_SHA256:
                raise ValueError('SHA-256 của bản tải không khớp release v1.1')
            with zipfile.ZipFile(archive) as bundle:
                prefix = 'CS231_Demo_Compact/data/'
                for member in bundle.infolist():
                    if not member.filename.startswith(prefix) or member.is_dir():
                        continue
                    relative = Path(member.filename[len(prefix):])
                    if relative.is_absolute() or '..' in relative.parts:
                        raise ValueError('Đường dẫn dữ liệu ZIP không hợp lệ')
                    destination = ROOT / 'data' / relative
                    if not destination.exists():
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        partial = destination.with_name(destination.name + '.part')
                        partial.write_bytes(bundle.read(member))
                        partial.replace(destination)
        if not all((ROOT / 'data' / name).exists() for name in DATA_REQUIRED):
            raise ValueError('Bản ZIP thiếu dữ liệu bắt buộc')
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise SystemExit(f'Không chuẩn bị được dữ liệu: {error}. '
                         'Bạn có thể giải nén data/ từ CS231_Demo_Compact.zip v1.1 vào thư mục demo.') from error


def ready():
    try:
        import cv2, joblib, matplotlib, numpy, pandas, PIL, sklearn, skimage, streamlit, threadpoolctl
        return metadata.version('scikit-learn') == '1.6.1' and hasattr(streamlit, 'pills')
    except (ImportError, OSError):
        return False


def main():
    ensure_data()
    if not ready():
        env = ROOT / '.demo-venv'
        python = env / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        if not python.exists():
            venv.EnvBuilder(with_pip=True).create(env)
        if Path(sys.prefix).resolve() == env.resolve():
            raise SystemExit('Không nạp được thư viện. Hãy dùng Python 3.11 hoặc 3.12.')
        print('Đang chuẩn bị môi trường riêng cho demo…', flush=True)
        subprocess.check_call([str(python), '-m', 'pip', 'install', '-r', str(ROOT/'data/requirements.txt')])
        return subprocess.call([str(python), __file__])
    with socket.socket() as sock:
        try:
            sock.bind(('127.0.0.1', 8502))
        except OSError:
            sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    print(f'Car Logo Lab · http://localhost:{port}', flush=True)
    os.chdir(ROOT)
    os.execv(sys.executable, [sys.executable, '-m', 'streamlit', 'run', 'frontend.py',
                             '--server.address=127.0.0.1', f'--server.port={port}',
                             '--server.headless=false', '--browser.serverAddress=localhost'])


if __name__ == '__main__':
    sys.exit(main())
