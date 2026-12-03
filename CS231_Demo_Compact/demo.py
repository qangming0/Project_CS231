"""Start Car Logo Lab with: python demo.py"""
import importlib.metadata as metadata
import os
from pathlib import Path
import socket
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent


def ready():
    try:
        import cv2, joblib, matplotlib, numpy, pandas, PIL, sklearn, skimage, streamlit, threadpoolctl
        return metadata.version('scikit-learn') == '1.6.1' and hasattr(streamlit, 'pills')
    except (ImportError, OSError):
        return False


def main():
    os.environ['PYTHONUTF8'] = '1'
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
