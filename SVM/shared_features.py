"""Đặc trưng LoG, HOG và HSV."""
from pathlib import Path
import hashlib
import importlib.metadata
import json

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog

FEATURE_NAMES = ['log', 'hog', 'hsv']
DIMENSIONS = {'log': 256, 'hog': 8100, 'hsv': 512}
PARAMETERS = {
    'log': {'sigma': 1.0, 'gaussian_kernel': 7, 'laplacian': '4-neighbour',
            'padding': 'P2: detect real region, then zero-pad edge map',
            'projection': '128 row sums + 128 column sums', 'normalization': 'L2'},
    'hog': {'orientations': 9, 'pixels_per_cell': [8, 8],
            'cells_per_block': [2, 2], 'block_norm': 'L2-Hys',
            'padding': 'replicate RGB before HOG', 'normalization': 'global L2'},
    'hsv': {'bins': [8, 8, 8], 'ranges': [0, 180, 0, 256, 0, 256],
            'padding': 'replicate RGB before HSV', 'normalization': 'global L2'},
}
PREPROCESS = {'size': 128, 'resize': 'keep_aspect',
              'interpolation': 'area when shrinking, linear otherwise',
              'decoder': 'Pillow RGB EXIF transpose', 'version': 'svm-log-hog-hsv-v2'}
LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)


def json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def versions():
    return {name: importlib.metadata.version(name) for name in
            ['numpy', 'pandas', 'scipy', 'scikit-learn', 'scikit-image',
             'Pillow', 'opencv-python', 'matplotlib', 'joblib', 'threadpoolctl']
            if _installed(name)}


def _installed(name):
    try:
        importlib.metadata.version(name)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


def decode_rgb(path):
    with Image.open(path) as opened:
        return np.array(ImageOps.exif_transpose(opened).convert('RGB'), copy=True)


def resize_real(rgb):
    height, width = rgb.shape[:2]
    scale = 128 / max(height, width)
    return cv2.resize(rgb, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def l2(vector):
    value = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(value)
    return (value / norm if norm else value).astype(np.float32)


def pad_rgb(rgb):
    real = resize_real(rgb)
    height, width = real.shape[:2]
    top, left = (128 - height) // 2, (128 - width) // 2
    return cv2.copyMakeBorder(real, top, 128-height-top, left, 128-width-left,
                              cv2.BORDER_REPLICATE)


def log_feature(rgb):
    real = resize_real(rgb)
    height, width = real.shape[:2]
    top, left = (128 - height) // 2, (128 - width) // 2
    gray = cv2.cvtColor(real, cv2.COLOR_RGB2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (7, 7), sigmaX=1.0, sigmaY=1.0,
                              borderType=cv2.BORDER_REPLICATE)
    edge = np.abs(cv2.filter2D(smooth, cv2.CV_32F, LAPLACIAN,
                               borderType=cv2.BORDER_REPLICATE))
    square = np.zeros((128, 128), np.float32)
    square[top:top + height, left:left + width] = edge
    return l2(np.concatenate([square.sum(1, dtype=np.float64),
                              square.sum(0, dtype=np.float64)]))


def hog_feature(rgb):
    gray = cv2.cvtColor(pad_rgb(rgb), cv2.COLOR_RGB2GRAY)
    return l2(hog(gray, orientations=9, pixels_per_cell=(8, 8),
                  cells_per_block=(2, 2), block_norm='L2-Hys'))


def hsv_feature(rgb):
    hsv = cv2.cvtColor(pad_rgb(rgb), cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8],
                       [0, 180, 0, 256, 0, 256])
    return l2(hist.ravel())


FEATURE_EXTRACTORS = {'log': log_feature, 'hog': hog_feature, 'hsv': hsv_feature}


def descriptor(rgb, name):
    if name not in FEATURE_EXTRACTORS:
        raise ValueError(f'Unknown feature: {name}')
    return FEATURE_EXTRACTORS[name](rgb)


class FeatureEngine:
    def __init__(self, data_root, cache_dir, manifest_sha256):
        self.data_root, self.cache_dir = Path(data_root), Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_sha256 = manifest_sha256

    def identity(self, frame, name):
        if name not in FEATURE_NAMES:
            raise ValueError(name)
        return {'schema': 'svm-log-hog-hsv-2', 'manifest_sha256': self.manifest_sha256,
                'feature': name, 'parameters': PARAMETERS[name], 'preprocess': PREPROCESS,
                'source_sha256': sha_file(__file__), 'versions': versions(),
                'ordered_images': frame[['relative_path', 'label', 'sha256', 'pixel_sha256']].values.tolist()}

    def extract(self, frame, name, progress=True):
        value = np.empty((len(frame), DIMENSIONS[name]), dtype=np.float32)
        for i, row in enumerate(frame.itertuples(index=False)):
            value[i] = descriptor(decode_rgb(self.data_root / row.relative_path), name)
            if progress and ((i + 1) % 500 == 0 or i + 1 == len(frame)):
                print(f'  {name}: {i + 1}/{len(frame)} images', flush=True)
        if not np.isfinite(value).all():
            raise ValueError(f'Non-finite feature: {name}')
        return value

    def get(self, frame, name, force=False):
        identity = self.identity(frame, name)
        key = hashlib.sha256(json_bytes(identity)).hexdigest()
        array_path, meta_path = self.cache_dir / f'{key}.npy', self.cache_dir / f'{key}.json'
        if not force and array_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding='utf-8'))
                value = np.load(array_path, allow_pickle=False)
                if (meta['identity'] == identity and meta['sha256'] == sha_file(array_path)
                        and value.shape == (len(frame), DIMENSIONS[name])
                        and value.dtype == np.float32 and np.isfinite(value).all()):
                    print(f'Validated shared cache: {name}', flush=True)
                    return value, key
            except (OSError, ValueError, KeyError):
                pass
        value = self.extract(frame, name)
        temporary = array_path.with_suffix('.npy.tmp')
        with temporary.open('wb') as handle:
            np.save(handle, value, allow_pickle=False)
        temporary.replace(array_path)
        meta_path.write_text(json.dumps({'identity': identity, 'sha256': sha_file(array_path)},
                                        ensure_ascii=False, indent=2), encoding='utf-8')
        return value, key
